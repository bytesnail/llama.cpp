// Bit-exact reimplementation of the OpenBLAS sgemm path for ggml-cpu.
//
// Previously the ggml BLAS backend converted src0 to f32 and called
// cblas_sgemm(..., n_threads) for every mul_mat node. That call is
// deterministic but its bit pattern depends on OpenBLAS's internal thread
// partition (it uses different kernel grouping at region boundaries). To speed
// it up without changing a single bit, this file reproduces the exact sequence
// of OpenBLAS HASWELL kernel/packing calls chosen by its level3_thread driver
// for the configured thread count, but schedules the kernel calls across all
// physical cores with packed weight cache and dynamic load balancing.
//
// For shapes/configurations that do not match the replica (or on CPUs or OpenBLAS builds whose sgemm the replica does
// not reproduce, which is checked once per thread count against the real cblas_sgemm) it falls back to calling the real
// cblas_sgemm from the same library, which is trivially bit-identical.

#include "exact-blas.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <mutex>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#define GGML_EXACT_BLAS_CUSTOM_SGEMM 1
#endif

extern "C" void ggml_cpu_glu_row_f32(int glu_op, int swapped, int n, float * y, const float * x, const float * g);

// The replica drives OpenBLAS through its POSIX interface; platforms without it (or builds that define
// GGML_CPU_EXACT_BLAS_DISABLE) only get the disabled stubs at the end of this file.
#if !defined(_WIN32) && !defined(__wasi__) && !defined(__EMSCRIPTEN__) && !defined(GGML_CPU_EXACT_BLAS_DISABLE)
#define GGML_CPU_EXACT_BLAS 1
#include <dlfcn.h>
#endif


namespace {

// CPU backends that currently have the exact path switched on.
std::atomic<int> g_enabled_backends{0};
// Advanced once per graph compute; the activation cache is only reused inside one graph.
std::atomic<uint64_t> g_graph_epoch{0};

#ifdef GGML_CPU_EXACT_BLAS
typedef int  (*sgemm_kernel_fn)(long, long, long, float, float *, float *, float *, long);
typedef int  (*sgemm_copy_fn)(long, long, float *, long, float *);
typedef void (*cblas_sgemm_fn)(int, int, int, int, int, int, float,
                               const float *, int, const float *, int,
                               float, float *, int);
typedef void (*set_threads_fn)(int);
typedef int  (*get_threads_fn)(void);

// OpenBLAS 0.3.25 DYNAMIC_ARCH HASWELL runtime parameters: interface/gemm.c and
// driver/level3/level3_thread.c, with the Haswell values from the gotoblas table.
constexpr long GEMM_P = 320;
constexpr long GEMM_Q = 320;
constexpr long UNROLL_M = 8;
constexpr long UNROLL_N = 4;
constexpr long SWITCH_RATIO = 8;
// Below M*N*K = SMP_THRESHOLD_MIN * GEMM_MULTITHREAD_THRESHOLD OpenBLAS runs sgemm on a single thread with a different blocking (measured: 262144 still differs, 266240 matches).
constexpr double SMP_THRESHOLD_MIN = 65536.0;
constexpr double GEMM_MULTITHREAD_THRESHOLD = 4.0;
// level3_thread.c walks the token dimension in steps of GEMM_R * nthreads and partitions every step separately; only one step is reproduced.
constexpr long GEMM_R = 104512;
constexpr int  CBLAS_ROW_MAJOR = 101;
constexpr int  CBLAS_NO_TRANS = 111;
constexpr int  CBLAS_TRANS = 112;
constexpr int  MAX_CHUNKS = 64;
constexpr int  MAX_PART_THREADS = 64;
// Keep one group of packed activation chunks around 32 MiB so it stays close
// to the shared L3 while the output tile is accumulated across chunks.
constexpr size_t B_PACK_BUDGET = (size_t) 32 * 1024 * 1024;
// Packed activation reuse cache (q/k/v and gate/up share the same input).
// Only activations whose packed form fits comfortably are cached.
constexpr size_t ACT_CACHE_MAX_BYTES = (size_t) 128 * 1024 * 1024;

struct lib_state {
    bool               ready = false;
    bool               fast_ok = false;
    sgemm_kernel_fn    kernel = nullptr;
    sgemm_copy_fn      incopy = nullptr;
    sgemm_copy_fn      oncopy = nullptr;
    cblas_sgemm_fn     cblas_sgemm = nullptr;
    set_threads_fn     set_num_threads = nullptr;
    get_threads_fn     get_num_threads = nullptr;
};

lib_state   g_lib;
std::once_flag g_lib_once;
// openblas_set_num_threads() changes process-wide state: keep "set, sgemm, restore" indivisible across backends.
std::mutex  g_blas_mutex;

// Number of online NUMA nodes of the machine; 1 when the information is unavailable.
// System-wide, not restricted to the allowed CPU set: this is only used as a conservative safety check.
int numa_node_count() {
#if defined(__linux__)
    FILE * f = fopen("/sys/devices/system/node/online", "r");
    if (!f) return 1;
    char buf[256];
    const bool ok = fgets(buf, sizeof(buf), f) != nullptr;
    fclose(f);
    if (!ok) return 1;
    int count = 0;
    const char * p = buf;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p < '0' || *p > '9') break;
        char * end = nullptr;
        const long first = strtol(p, &end, 10);
        long last = first;
        p = end;
        if (*p == '-') {
            ++p;
            last = strtol(p, &end, 10);
            p = end;
        }
        if (last >= first) count += (int) (last - first + 1);
    }
    return count > 0 ? count : 1;
#else
    return 1;
#endif
}

void init_lib() {
    void * handle = dlopen("libopenblas.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!handle) return;
    auto get_config   = (const char * (*)(void)) dlsym(handle, "openblas_get_config");
    g_lib.cblas_sgemm     = (cblas_sgemm_fn)    dlsym(handle, "cblas_sgemm");
    g_lib.set_num_threads = (set_threads_fn)    dlsym(handle, "openblas_set_num_threads");
    g_lib.get_num_threads = (get_threads_fn)    dlsym(handle, "openblas_get_num_threads");
    const char * cfg = get_config ? get_config() : nullptr;
    // The real sgemm is called from inside the OpenMP region of ggml_graph_compute. An OpenBLAS built with USE_OPENMP
    // would nest its own OpenMP there, which is serialized or may hang: such a library is left to the BLAS backend.
    const bool omp_build = cfg && strstr(cfg, "USE_OPENMP") != nullptr;
    // Without NO_AFFINITY the library compiles in the NUMA branch of interface/gemm.c: on a multi-node machine with
    // evenly spread threads it splits sgemm across nodes via gemm_thread_mn (nthreads /= nodes), which this replica
    // does not model. Such builds leave the exact path off instead of returning non-identical low bits.
    const bool numa_split = cfg && strstr(cfg, "NO_AFFINITY") == nullptr && numa_node_count() > 1;
    // Runtime opt-out (for troubleshooting and A/B measurements) with the same effect as the compile-time GGML_CPU_EXACT_BLAS_DISABLE.
    const char * env_disable = getenv("GGML_CPU_EXACT_BLAS_DISABLE");
    const bool disabled = env_disable != nullptr && strcmp(env_disable, "0") != 0;
    // Without openblas_get_num_threads() the thread count used by the real sgemm could not be restored, so the BLAS backend keeps these ops.
    g_lib.ready = g_lib.cblas_sgemm && g_lib.set_num_threads && g_lib.get_num_threads && !omp_build && !numa_split && !disabled;
    if (!g_lib.ready) return;
    g_lib.kernel = (sgemm_kernel_fn) dlsym(handle, "sgemm_kernel_HASWELL");
    g_lib.incopy = (sgemm_copy_fn)   dlsym(handle, "sgemm_incopy_HASWELL");
    g_lib.oncopy = (sgemm_copy_fn)   dlsym(handle, "sgemm_oncopy_HASWELL");
    g_lib.fast_ok = g_lib.kernel && g_lib.incopy && g_lib.oncopy &&
                    cfg && strstr(cfg, "0.3.25") && strstr(cfg, "Haswell");
}

inline void ensure_lib() {
    std::call_once(g_lib_once, init_lib);
}

struct weight_cache_entry {
    const void *  data;
    ggml_type     type;
    int64_t       ne0;
    int64_t       ne1;
    float *       f32;
};

struct packed_weight_entry {
    const void * data;
    ggml_type    type;
    int64_t      ne0;
    int64_t      ne1;
    int          nt;
    int          ncopies;
    float *      packed[2];
    size_t       mapped[2]; // mmap length per copy; 0 means an alloc_f32() buffer
};

struct packed_weight_views {
    int     ncopies;
    float * ptr[2];
};

struct f32_buf {
    float * p;
    size_t  bytes; // mmap length; 0 for an alloc_f32() buffer
};

// One mutex guards both weight caches and the buffers retired from them.
std::mutex g_cache_mutex;
// f32 conversions, kept only for the weights the replicated driver does not serve (they run the plain cblas_sgemm).
std::vector<weight_cache_entry> g_cache;
// OpenBLAS-packed weights for the replicated driver.
std::vector<packed_weight_entry> g_packed;
// Buffers dropped from the caches while another thread may still be computing with them.
std::vector<f32_buf> g_retired;
// Calls of the exact path that are running, one unit per participating thread: a buffer dropped from the caches is freed only when this is zero.
std::atomic<int> g_inflight{0};

// Model weights are leaf tensors (no producer op). Type conversions and packed
// copies may only be cached for those; transient activations used as src0 (for
// example the transposed embedding matrix during pooling) are reused addresses
// whose contents change every graph. Graph inputs and trainable parameters keep
// their address while their content changes, so they are not cached either.
// Tensors in a compute buffer can be rewritten by the scheduler (for example the
// per-split input copies of ggml_backend_sched) while keeping their address.
inline bool is_weight_leaf(const ggml_tensor * t) {
    return t->src[0] == nullptr && !(t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) &&
           !(t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE);
}

thread_local std::vector<float> t_tmp_weight;

inline float * alloc_f32(size_t n) {
    return (float *) aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
}


inline void free_f32(float * p) {
    free(p);
}

inline void release_buf(const f32_buf & b) {
    if (!b.p) return;
#if defined(__linux__)
    if (b.bytes) {
        munmap(b.p, b.bytes);
        return;
    }
#endif
    free_f32(b.p);
}

// Two-node machines read packed weights through two node-local copies: cross-socket traffic on
// a single shared copy limits weight streaming on short token batches. Each copy is bound to its
// node with mbind() before any page is touched, so the placement does not depend on the writer.
#if defined(__linux__) && defined(SYS_mbind)
constexpr int EB_MPOL_BIND = 2;
bool numa_copies_enabled() {
    return numa_node_count() == 2;
}
inline int current_numa_node() {
    unsigned cpu = 0, node = 0;
    if (syscall(SYS_getcpu, &cpu, &node, nullptr) == 0 && node < 2) {
        return (int) node;
    }
    return 0;
}
float * alloc_f32_node(size_t n, int node, size_t * mapped) {
    *mapped = 0;
    const size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
    long ps = sysconf(_SC_PAGESIZE);
    const size_t page = (ps > 0) ? (size_t) ps : 4096;
    const size_t map_size = ((bytes + page - 1) / page) * page;
    void * p = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    unsigned long mask = 1UL << (unsigned) node;
    if (syscall(SYS_mbind, p, map_size, EB_MPOL_BIND, &mask, 64, 0) != 0) {
        munmap(p, map_size);
        return nullptr;
    }
    *mapped = map_size;
    return (float *) p;
}
#else
bool numa_copies_enabled() { return false; }
inline int current_numa_node() { return 0; }
float * alloc_f32_node(size_t n, int node, size_t * mapped) { (void) node; *mapped = 0; return alloc_f32(n); }
#endif

// Frees the retired buffers when no running call can still read one. Must not be called by a thread that holds an in-flight unit.
void free_retired_if_idle() {
    std::vector<f32_buf> dead;
    {
        // The in-flight check must happen under the cache lock: a call that starts after the check but before the swap
        // could otherwise still look up a buffer that this thread is about to release.
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (g_inflight.load(std::memory_order_acquire) != 0) return;
        dead.swap(g_retired);
    }
    for (const f32_buf & b : dead) {
        release_buf(b);
    }
}

// Moves every cached weight copy to the retired buffers: the cache keys are weight data addresses, which may be recycled once the weights are
// gone, so nothing cached so far can be trusted. Buffers a running call may still compute with are released once no call is in flight any more.
// The caller holds g_cache_mutex.
void drop_weight_caches_locked() {
    for (const auto & e : g_cache) g_retired.push_back({ e.f32, 0 });
    for (const auto & e : g_packed) {
        for (int c = 0; c < e.ncopies; ++c) g_retired.push_back({ e.packed[c], e.mapped[c] });
    }
    g_cache.clear();
    g_packed.clear();
}

float * lookup_weight_f32(const ggml_tensor * src0) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_cache) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1]) {
            return e.f32;
        }
    }
    return nullptr;
}

// a buffer whose weights are already cached stays alive in g_retired: another thread may still be computing with it
void publish_weight_f32(const ggml_tensor * src0, float * buf) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_cache) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1]) {
            g_retired.push_back({ buf, 0 });
            return;
        }
    }
    g_cache.push_back({ src0->data, src0->type, src0->ne[0], src0->ne[1], buf });
}

bool lookup_packed_weight(const ggml_tensor * src0, int nt_part, packed_weight_views & out) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_packed) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] &&
            e.ne1 == src0->ne[1] && e.nt == nt_part) {
            out.ncopies = e.ncopies;
            out.ptr[0] = e.packed[0];
            out.ptr[1] = e.packed[1];
            return true;
        }
    }
    return false;
}

void publish_packed_weight(const ggml_tensor * src0, int nt_part, int ncopies, float * buf0, size_t map0, float * buf1, size_t map1) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_packed) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] &&
            e.ne1 == src0->ne[1] && e.nt == nt_part) {
            g_retired.push_back({ buf0, map0 });
            if (ncopies > 1) g_retired.push_back({ buf1, map1 });
            return;
        }
    }
    g_packed.push_back({ src0->data, src0->type, src0->ne[0], src0->ne[1], nt_part, ncopies, { buf0, buf1 }, { map0, map1 } });
}

float * get_weight_f32_temp(const ggml_tensor * src0) {
    const ggml_to_float_t to_float = ggml_get_type_traits(src0->type)->to_float;
    const size_t n = (size_t) src0->ne[0] * (size_t) src0->ne[1];
    t_tmp_weight.resize(n);
    for (int64_t i01 = 0; i01 < src0->ne[1]; ++i01) {
        to_float((const char *) src0->data + (size_t) i01 * src0->nb[1],
                 t_tmp_weight.data() + (size_t) i01 * src0->ne[0], src0->ne[0]);
    }
    return t_tmp_weight.data();
}

struct piece_t { int region; int start; int width; long prefix_rows; };
struct ablock_t { int ci; long is; long width; long prefix_cols; };
struct eb_task_t { int abi; int r0; int rows; uint64_t tm; int b0; int nb; };
struct eb_seg_t { int start; int rows; uint64_t tm; };

struct ws_header {
    int                pack_ctr;
    int                comp_ctr;
    int                comp_ctr_s1;
    int                wpack_ctr;
    int                w_need_convert;
    int                w_need_pack;
    float *            weight_f32;
    float *            act_f32;
    float *            out_f32;
    float *            packed_w;
    float *            packed_w_hi;
    size_t             packed_w_mapped;
    size_t             packed_w_hi_mapped;
    int                n_w_copies;
    float *            act_packed;
    int                act_full_layout;
    int                act_prepacked;
    int                supported;
    int                pm;
    int                npieces;
    int                nablocks;
    int                nchunks;
    long               chunk_l[MAX_CHUNKS];
    long               chunk_pl[MAX_CHUNKS];
    int                cb[130];
    int                rb[130];
    piece_t            pieces[128];
    ablock_t           ablocks[256];
    int                custom_ok;
    int                uniform_ok;
    int                uniform_ntasks;
    eb_task_t          uniform_tasks[1024];
    int                token_m;
    int                team_hint;
    int                panel_ok;
    int                panel_nsegs[128];
    eb_seg_t           panel_segs[128][8];
    int                tasks_s0;
    int                abis_sock[256];
    int                glu_req;
    int                glu_active;
    int                glu_op;
    int                glu_swapped;
    int                glu_x_current;
    float *            glu_out;
    const float *      glu_gate;
    const struct ggml_tensor * glu_tensor;
    int                add_req;
    int                add_active;
    float *            add_out;
    const float *      add_other;
    const struct ggml_tensor * add_tensor;
};
#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM
static void eb_fill_uniform(ws_header * h);
#endif

// Per-master-thread cache of the last fully packed activation matrix. Graph
// nodes execute in order with a barrier between nodes, so adjacent matmuls
// sharing src1 can reuse the packed bytes without any extra synchronization.
struct act_cache_t {
    uint64_t     epoch = 0;
    const ggml_tensor * tensor = nullptr;
    int          M = 0;
    int          K = 0;
    int          nt = 0;
    int          nchunks = 0;
    bool         valid = false;
    bool         custom_layout = false;
    float *      buf = nullptr;
    size_t       cap = 0;

    // the cache is thread_local: release the buffer when the thread exits
    ~act_cache_t() {
        free_f32(buf);
    }

    float * ensure(size_t n) {
        if (cap < n) {
            float * nb = alloc_f32(n);
            if (!nb) return nullptr;
            free_f32(buf);
            buf = nb;
            cap = n;
        }
        return buf;
    }
};
thread_local act_cache_t t_act_cache;

inline void * align64(void * p) {
    uintptr_t v = (uintptr_t) p;
    v = (v + 63) & ~(uintptr_t) 63;
    return (void *) v;
}

int partition_m(int total, int parts, int * bounds) {
    int rem = total, done = 0;
    bounds[0] = 0;
    while (rem > 0) {
        int left = parts - done;
        int w = (rem + left - 1) / left;
        rem -= w;
        if (rem < 0) w += rem;
        done++;
        bounds[done] = bounds[done - 1] + w;
    }
    return done;
}

int partition_n(int total, int parts, int * bounds) {
    int rem = total, done = 0;
    bounds[0] = 0;
    while (rem > 0) {
        int left = parts - done;
        int w = (rem + left - 1) / left;
        if (w < SWITCH_RATIO) w = SWITCH_RATIO;
        rem -= w;
        if (rem < 0) w += rem;
        done++;
        bounds[done] = bounds[done - 1] + w;
    }
    return done;
}

int fill_chunks(int K, long * chunk_l, long * chunk_pl) {
    long ls = 0;
    int n = 0;
    while (ls < K) {
        if (n >= MAX_CHUNKS) return -1;
        long rem = K - ls;
        long min_l;
        if (rem >= GEMM_Q * 2) min_l = GEMM_Q;
        else if (rem > GEMM_Q) min_l = (rem + 1) / 2;
        else min_l = rem;
        chunk_l[n] = min_l;
        chunk_pl[n] = ls;
        ls += min_l;
        n++;
    }
    return n;
}

struct plan_cache_entry {
    int M, N, K, nt, team;
    int pm, npieces, nablocks, nchunks;
    int custom_ok, uniform_ok, uniform_ntasks, token_m, team_hint, panel_ok, tasks_s0;
    long chunk_l[MAX_CHUNKS];
    long chunk_pl[MAX_CHUNKS];
    int cb[130];
    int rb[130];
    std::vector<piece_t> pieces;
    std::vector<ablock_t> ablocks;
    std::vector<eb_task_t> tasks;
    std::vector<int> panel_nsegs;
    std::vector<int> pseg_off;
    std::vector<eb_seg_t> panel_segs;
    std::vector<int> abis_sock;
};
thread_local std::vector<plan_cache_entry> t_plan_cache;

bool plan_cache_get(int M, int N, int K, int nt, int team, ws_header * h) {
    for (const auto & e : t_plan_cache) {
        if (e.M == M && e.N == N && e.K == K && e.nt == nt && e.team == team) {
            h->pm = e.pm;
            h->npieces = e.npieces;
            h->nablocks = e.nablocks;
            h->nchunks = e.nchunks;
            h->custom_ok = e.custom_ok;
            h->uniform_ok = e.uniform_ok;
            h->uniform_ntasks = e.uniform_ntasks;
            h->token_m = e.token_m;
            h->team_hint = e.team_hint;
            h->panel_ok = e.panel_ok;
            h->tasks_s0 = e.tasks_s0;
            memcpy(h->chunk_l, e.chunk_l, sizeof(long) * (size_t) e.nchunks);
            memcpy(h->chunk_pl, e.chunk_pl, sizeof(long) * (size_t) e.nchunks);
            memcpy(h->cb, e.cb, sizeof(int) * (size_t) (e.pm + 1));
            memcpy(h->rb, e.rb, sizeof(int) * (size_t) (nt + 1));
            if (!e.pieces.empty()) {
                memcpy(h->pieces, e.pieces.data(), sizeof(piece_t) * e.pieces.size());
            }
            if (!e.ablocks.empty()) {
                memcpy(h->ablocks, e.ablocks.data(), sizeof(ablock_t) * e.ablocks.size());
            }
            if (!e.tasks.empty()) {
                memcpy(h->uniform_tasks, e.tasks.data(), sizeof(eb_task_t) * e.tasks.size());
            }
            // panel_nsegs/panel_segs hold at most 128 entries and exist only when panel_ok is set (which
            // requires nablocks <= 128); copy them only then, abis_sock covers all nablocks.
            const int npanel = e.panel_ok ? (e.nablocks < (int) (sizeof(h->panel_nsegs) / sizeof(h->panel_nsegs[0]))
                                                    ? e.nablocks
                                                    : (int) (sizeof(h->panel_nsegs) / sizeof(h->panel_nsegs[0])))
                                          : 0;
            for (int i = 0; i < npanel; ++i) {
                h->panel_nsegs[i] = e.panel_nsegs[i];
                const int n = e.panel_nsegs[i];
                const int off = e.pseg_off[i];
                for (int j = 0; j < n; ++j) h->panel_segs[i][j] = e.panel_segs[off + j];
            }
            for (int i = 0; i < e.nablocks; ++i) {
                h->abis_sock[i] = e.abis_sock[i];
            }
            return true;
        }
    }
    return false;
}

void plan_cache_put(int M, int N, int K, int nt, int team, const ws_header * h) {
    if (t_plan_cache.size() >= 128) t_plan_cache.erase(t_plan_cache.begin());
    plan_cache_entry e;
    e.M = M; e.N = N; e.K = K; e.nt = nt; e.team = team;
    e.pm = h->pm; e.npieces = h->npieces; e.nablocks = h->nablocks; e.nchunks = h->nchunks;
    e.custom_ok = h->custom_ok; e.uniform_ok = h->uniform_ok; e.uniform_ntasks = h->uniform_ntasks;
    e.token_m = h->token_m; e.team_hint = h->team_hint; e.panel_ok = h->panel_ok; e.tasks_s0 = h->tasks_s0;
    memcpy(e.chunk_l, h->chunk_l, sizeof(long) * (size_t) h->nchunks);
    memcpy(e.chunk_pl, h->chunk_pl, sizeof(long) * (size_t) h->nchunks);
    memcpy(e.cb, h->cb, sizeof(int) * (size_t) (h->pm + 1));
    memcpy(e.rb, h->rb, sizeof(int) * (size_t) (nt + 1));
    e.pieces.assign(h->pieces, h->pieces + h->npieces);
    e.ablocks.assign(h->ablocks, h->ablocks + h->nablocks);
    e.tasks.assign(h->uniform_tasks, h->uniform_tasks + (h->uniform_ok ? h->uniform_ntasks : 0));
    e.panel_nsegs.resize((size_t) h->nablocks);
    e.pseg_off.resize((size_t) h->nablocks + 1);
    e.abis_sock.resize((size_t) h->nablocks);
    int off = 0;
    for (int i = 0; i < h->nablocks; ++i) {
        const int n = h->panel_ok ? h->panel_nsegs[i] : 0;
        e.panel_nsegs[i] = n;
        e.pseg_off[i] = off;
        for (int j = 0; j < n; ++j) e.panel_segs.push_back(h->panel_segs[i][j]);
        off += n;
        e.abis_sock[i] = h->abis_sock[i];
    }
    e.pseg_off[h->nablocks] = off;
    t_plan_cache.push_back(std::move(e));
}

bool prepare_driver(ws_header * h, int M, int N, int nt_part, int team_hint) {
    const long fm = N, fn = M;
    h->token_m = M;
    h->team_hint = team_hint;
    h->panel_ok = 0;
    int nthreads_m;
    if (fm < 2 * SWITCH_RATIO) nthreads_m = 1;
    else {
        nthreads_m = nt_part;
        while (fm < (long) nthreads_m * SWITCH_RATIO) nthreads_m /= 2;
    }
    int nthreads_n;
    if (fn < (long) SWITCH_RATIO * nthreads_m) nthreads_n = 1;
    else {
        nthreads_n = (int) ((fn + (long) SWITCH_RATIO * nthreads_m - 1) / ((long) SWITCH_RATIO * nthreads_m));
        if (nthreads_m * nthreads_n > nt_part) nthreads_n = nt_part / nthreads_m;
    }
    if (nthreads_m != nt_part || nthreads_n != 1) return false;
    if (nt_part < 2 || nt_part > MAX_PART_THREADS) return false;
    // tokens beyond the first n step of the OpenBLAS driver: the plain cblas_sgemm fallback reproduces them
    if (fn > GEMM_R * (long) nt_part) return false;

    h->pm = partition_m(N, nthreads_m, h->cb);
    {
        const int nr = partition_n(M, nt_part, h->rb);
        for (int j = nr; j <= nt_part; ++j) h->rb[j] = M;
    }

    int np = 0;
    for (int j = 0; j < nt_part; ++j) {
        int r0 = h->rb[j], r1 = h->rb[j + 1];
        if (r1 > r0) {
            int w = r1 - r0;
            int div_n = (w + 2 - 1) / 2;
            for (int js = r0; js < r1; js += div_n) {
                int pw = (js + div_n < r1) ? div_n : (r1 - js);
                if (np >= (int) (sizeof(h->pieces) / sizeof(h->pieces[0]))) return false;
                h->pieces[np] = { j, js, pw, 0 };
                np++;
            }
        }
    }
    h->npieces = np;
    long prefix = 0;
    for (int p = 0; p < np; ++p) {
        h->pieces[p].prefix_rows = prefix;
        prefix += h->pieces[p].width;
    }

    int na = 0;
    long pc = 0;
    for (int ci = 0; ci < h->pm; ++ci) {
        long m_from = h->cb[ci], m_to = h->cb[ci + 1], is = m_from;
        long cur = m_to - m_from;
        if (cur >= 2 * GEMM_P) cur = GEMM_P;
        else if (cur > GEMM_P) cur = ((cur / 2 + UNROLL_M - 1) / UNROLL_M) * UNROLL_M;
        while (is < m_to) {
            if (na >= (int) (sizeof(h->ablocks) / sizeof(h->ablocks[0]))) return false;
            h->ablocks[na] = { ci, is, cur, pc };
            na++;
            pc += cur;
            is += cur;
            if (is >= m_to) break;
            long rem = m_to - is;
            if (rem >= GEMM_P * 2) cur = GEMM_P;
            else if (rem > GEMM_P) cur = (((rem + 1) / 2 + UNROLL_M - 1) / UNROLL_M) * UNROLL_M;
            else cur = rem;
        }
    }
    h->nablocks = na;
#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM
    h->custom_ok = na > 0;
    for (int i = 0; i < na && h->custom_ok; ++i) {
        const long w = h->ablocks[i].width;
        if (w < 16 || (w & 7) != 0 || w > 512) h->custom_ok = 0;
    }
#else
    h->custom_ok = 0;
#endif
#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM
    eb_fill_uniform(h);
#else
    h->uniform_ok = 0;
#endif
    return true;
}

inline bool next_task(int * counter, int end, int & out) {
    int v = __atomic_load_n(counter, __ATOMIC_RELAXED);
    for (;;) {
        if (v >= end) return false;
        if (__atomic_compare_exchange_n(counter, &v, v + 1, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            out = v;
            return true;
        }
    }
}

// without a threadpool the driver runs on the calling thread only (used by the self-check), so there is nothing to wait for
inline void driver_barrier(const ggml_compute_params * params) {
    if (params->threadpool) {
        ggml_barrier_spin(params->threadpool);
    }
}

// the OpenBLAS kernel and copy entry points take non-const pointers, so the buffers stay non-const here
void run_driver_legacy(ws_header * h, const ggml_compute_params * params, int M, int N, int K,
                float * A, float * C, float * packed_w, float * bbuf,
                float * act_packed, bool full_layout, bool prepacked) {
    const int nchunks = h->nchunks;
    const int npieces = h->npieces;
    const int nablocks = h->nablocks;
    int * pack_ctr = (int *) &h->pack_ctr;
    int * comp_ctr = (int *) &h->comp_ctr;
    // Task order decides what the workers that run at the same time read (it does not change a single result: every output tile has one owner).
    // Consecutive tasks either differ in the weight block and share the rows, or the other way round. A packed weight matrix up to the
    // activation budget stays in the shared cache while all row pieces use it, and the first order is the faster one there. A larger matrix
    // would be streamed from memory once per row piece in that order, so consecutive tasks then share one weight block instead.
    const bool share_weight_block = (size_t) N * (size_t) K * sizeof(float) > B_PACK_BUDGET;
    (void) K;

    int pack_base = 0;
    int comp_base = 0;
    int g0 = 0;
    while (g0 < nchunks) {
        int g1 = g0;
        size_t bytes = 0;
        long boff = 0;
        long b_off[MAX_CHUNKS];
        while (g1 < nchunks) {
            const size_t cbytes = (size_t) h->chunk_l[g1] * (size_t) M * sizeof(float);
            if (g1 > g0 && bytes + cbytes > B_PACK_BUDGET) break;
            b_off[g1 - g0] = boff;
            boff += h->chunk_l[g1] * (long) M;
            bytes += cbytes;
            g1++;
        }
        const int group_chunks = g1 - g0;

        int task;
        if (!prepacked) {
            // pack activations for this group of K chunks
            const int pack_tasks = group_chunks * npieces;
            const int pack_end = pack_base + pack_tasks;
            while (next_task(pack_ctr, pack_end, task)) {
                const int t = task - pack_base;
                const int ci = t / npieces;
                const int pi = t - ci * npieces;
                const piece_t * pc = &h->pieces[pi];
                const int cidx = g0 + ci;
                const long min_l = h->chunk_l[cidx];
                const long ls = h->chunk_pl[cidx];
                float * src = A + (size_t) ls + (size_t) pc->start * (size_t) K;
                float * dst = full_layout
                    ? act_packed + (size_t) ls * (size_t) M + (size_t) min_l * (size_t) pc->prefix_rows
                    : bbuf + b_off[ci] + (size_t) min_l * (size_t) pc->prefix_rows;
                g_lib.oncopy(min_l, pc->width, src, K, dst);
            }
            pack_base = pack_end;
            driver_barrier(params);
        }

        // compute tasks: each task owns one (ablock, row piece) output tile
        // across all chunks of the group; more tasks than regions gives
        // finer load balancing while keeping the exact kernel call shapes.
        const int comp_tasks = nablocks * npieces;
        const int comp_end = comp_base + comp_tasks;
        while (next_task(comp_ctr, comp_end, task)) {
            const int t = task - comp_base;
            const int abi = share_weight_block ? t / npieces : t % nablocks;
            const int psi = share_weight_block ? t % npieces : t / nablocks;
            const ablock_t * ab = &h->ablocks[abi];
            const piece_t * pc = &h->pieces[psi];
            const int rj = pc->region;
            const int ci_col = ab->ci;
            const long is = ab->is;
            const long cur = ab->width;
            const long ldc = N;
            const bool own = (rj == ci_col && ab->is == h->cb[ci_col]);

            if (g0 == 0) {
                for (long row = pc->start; row < (long) pc->start + pc->width; ++row) {
                    float * dst = C + (size_t) row * (size_t) ldc + (size_t) is;
                    long c = 0;
#if defined(__AVX2__)
                    for (; c + 8 <= cur; c += 8) {
                        _mm256_storeu_ps(dst + c, _mm256_setzero_ps());
                    }
#endif
                    for (; c < cur; ++c) dst[c] = 0.0f;
                }
            }

            for (int gi = 0; gi < group_chunks; ++gi) {
                const int cidx = g0 + gi;
                const long min_l = h->chunk_l[cidx];
                const long ls = h->chunk_pl[cidx];
                float * sa = packed_w + (size_t) ls * (size_t) N +
                             (size_t) min_l * (size_t) ab->prefix_cols;
                float * bbase = full_layout
                    ? act_packed + (size_t) ls * (size_t) M
                    : bbuf + b_off[gi];
                if (own) {
                    long jjs = pc->start;
                    const long end = pc->start + pc->width;
                    while (jjs < end) {
                        const long r = end - jjs;
                        long min_jj;
                        if (r >= 3 * UNROLL_N) min_jj = 3 * UNROLL_N;
                        else if (r > UNROLL_N) min_jj = UNROLL_N;
                        else min_jj = r;
                        float * bptr = bbase + (size_t) min_l * (size_t) pc->prefix_rows +
                                       (size_t) min_l * (size_t) (jjs - pc->start);
                        g_lib.kernel(cur, min_jj, min_l, 1.0f, sa, bptr,
                                     C + (size_t) is + (size_t) jjs * (size_t) ldc, ldc);
                        jjs += min_jj;
                    }
                } else {
                    float * bptr = bbase + (size_t) min_l * (size_t) pc->prefix_rows;
                    g_lib.kernel(cur, pc->width, min_l, 1.0f, sa, bptr,
                                 C + (size_t) is + (size_t) pc->start * (size_t) ldc, ldc);
                }
            }
        }
        comp_base = comp_end;
        if (g1 < nchunks) {
            driver_barrier(params);
        }
        g0 = g1;
    }
}

#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM

static inline void eb_copy_f32(float * dst, const float * src, size_t n) {
#if defined(__AVX2__)
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = _mm256_loadu_ps(src + i);
        const __m256 b = _mm256_loadu_ps(src + i + 8);
        _mm256_storeu_ps(dst + i, a);
        _mm256_storeu_ps(dst + i + 8, b);
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
    }
#else
    size_t i = 0;
#endif
    for (; i < n; ++i) dst[i] = src[i];
}

static inline void eb_zero_f32(float * dst, size_t n) {
#if defined(__AVX2__)
    const __m256 z = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, z);
#else
    size_t i = 0;
#endif
    for (; i < n; ++i) dst[i] = 0.0f;
}

// ---------------------------------------------------------------------------
// Custom bit-exact executor for the replicated OpenBLAS Haswell sgemm driver.
//
// The OpenBLAS Haswell 8x4 kernel computes every output element with one of
// two fixed accumulation schemes (S: one sequential FMA chain; T: even/odd
// split over the aligned part of each chunk). The schemes depend only on the
// driver's (m, kernel-call rows) decomposition, which prepare_driver()
// reproduces in tasks / groups below. The microkernels therefore preserve the
// exact FMA order while avoiding OpenBLAS's per-call packing and cache
// traffic.
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) __m256 eb_load_w(const float * p) {
    return _mm256_loadu_ps(p);
}

template <int RM, int FN, typename WT>
static inline __attribute__((always_inline)) void eb_fast_s_tile(const WT * const * wp, const float * A, long lda, int k, float * C, long ldc, bool accum) {
    __m256 acc[RM][FN];
    const float * ap[RM];
    #pragma GCC unroll 16
    for (int r = 0; r < RM; ++r) {
        ap[r] = A + (size_t) r * (size_t) lda;
        #pragma GCC unroll 8
        for (int f = 0; f < FN; ++f) acc[r][f] = _mm256_setzero_ps();
    }
    #pragma GCC unroll 4
    for (int kk = 0; kk < k; ++kk) {
        __m256 wv[FN];
        #pragma GCC unroll 8
        for (int f = 0; f < FN; ++f) wv[f] = eb_load_w(wp[f] + (size_t) kk * 8);
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            __m256 b = _mm256_broadcast_ss(ap[r] + kk);
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) acc[r][f] = _mm256_fmadd_ps(wv[f], b, acc[r][f]);
        }
    }
    if (accum) {
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 c = _mm256_loadu_ps(cp + f * 8);
                c = _mm256_add_ps(c, acc[r][f]);
                _mm256_storeu_ps(cp + f * 8, c);
            }
        }
    } else {
        const __m256 zero = _mm256_setzero_ps();
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                _mm256_storeu_ps(cp + f * 8, _mm256_add_ps(zero, acc[r][f]));
            }
        }
    }
}

template <int RM, int FN, typename WT>
static inline __attribute__((always_inline)) void eb_fast_t_tile(const WT * const * wp, const float * A, long lda, int k, float * C, long ldc, bool accum) {
    __m256 e[RM][FN], o[RM][FN];
    const float * ap[RM];
    #pragma GCC unroll 16
    for (int r = 0; r < RM; ++r) {
        ap[r] = A + (size_t) r * (size_t) lda;
        #pragma GCC unroll 8
        for (int f = 0; f < FN; ++f) { e[r][f] = _mm256_setzero_ps(); o[r][f] = _mm256_setzero_ps(); }
    }
    const int B = k & ~7;
    int kk = 0;
    #pragma GCC unroll 4
    for (; kk < B; kk += 2) {
        {
            __m256 wv[FN];
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) wv[f] = eb_load_w(wp[f] + (size_t) kk * 8);
            #pragma GCC unroll 16
            for (int r = 0; r < RM; ++r) {
                __m256 b = _mm256_broadcast_ss(ap[r] + kk);
                #pragma GCC unroll 8
                for (int f = 0; f < FN; ++f) e[r][f] = _mm256_fmadd_ps(wv[f], b, e[r][f]);
            }
        }
        {
            __m256 wv[FN];
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) wv[f] = eb_load_w(wp[f] + (size_t) (kk + 1) * 8);
            #pragma GCC unroll 16
            for (int r = 0; r < RM; ++r) {
                __m256 b = _mm256_broadcast_ss(ap[r] + kk + 1);
                #pragma GCC unroll 8
                for (int f = 0; f < FN; ++f) o[r][f] = _mm256_fmadd_ps(wv[f], b, o[r][f]);
            }
        }
    }
    for (; kk < k; ++kk) {
        __m256 wv[FN];
        #pragma GCC unroll 8
        for (int f = 0; f < FN; ++f) wv[f] = eb_load_w(wp[f] + (size_t) kk * 8);
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            __m256 b = _mm256_broadcast_ss(ap[r] + kk);
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) e[r][f] = _mm256_fmadd_ps(wv[f], b, e[r][f]);
        }
    }
    if (accum) {
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 res = _mm256_add_ps(e[r][f], o[r][f]);
                __m256 c = _mm256_loadu_ps(cp + f * 8);
                c = _mm256_add_ps(c, res);
                _mm256_storeu_ps(cp + f * 8, c);
            }
        }
    } else {
        const __m256 zero = _mm256_setzero_ps();
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 res = _mm256_add_ps(e[r][f], o[r][f]);
                _mm256_storeu_ps(cp + f * 8, _mm256_add_ps(zero, res));
            }
        }
    }
}

// Which 8-column blocks of the first six rows of a 12-row kernel call use the T scheme.
static void eb_sim12(long m, uint64_t & t0, uint64_t & t1) {
    t0 = m >= 16 ? 1ULL : 0ULL;
    t1 = 0;
    if (m < 16) return;
    long cursor = 0, rem = m;
    for (;;) {
        cursor += 8; rem -= 8;
        if (rem < 16) { t0 |= 1ULL << (cursor / 8); cursor += 8; rem -= 8; break; }
        cursor += 8; rem -= 8;
        if (rem >= 16) continue;
        t1 |= 1ULL << (cursor / 8);
        cursor += 8; rem -= 8; break;
    }
}

struct eb_row_group { int r0; int nr; uint64_t tmask; };

static void eb_build_groups_call(long m, long ncall, int roff, std::vector<eb_row_group> & out) {
    long r = 0, rem = ncall;
    const long mb = m / 8;
    const uint64_t allm = mb >= 64 ? ~0ULL : ((1ULL << mb) - 1);
    while (rem > 11) {
        if (m < 16) {
            out.push_back({ roff + (int) r, 12, 0 });
        } else {
            uint64_t t0, t1;
            eb_sim12(m, t0, t1);
            out.push_back({ roff + (int) r, 6, t0 });
            out.push_back({ roff + (int) r + 6, 6, t1 });
        }
        r += 12; rem -= 12;
    }
    if (rem > 7) { out.push_back({ roff + (int) r, 8, 0 }); r += 8; rem -= 8; }
    if (rem > 3) { out.push_back({ roff + (int) r, 4, allm }); r += 4; rem -= 4; }
    if (rem > 1) { out.push_back({ roff + (int) r, 2, 0 }); r += 2; rem -= 2; }
    if (rem > 0) { out.push_back({ roff + (int) r, 1, 0 }); r += 1; rem -= 1; }
}

static void eb_build_task_rows(long m, long piece_width, bool own, std::vector<eb_row_group> & groups) {
    if (own) {
        long jjs = 0;
        while (jjs < piece_width) {
            const long r = piece_width - jjs;
            long min_jj;
            if (r >= 3 * UNROLL_N) min_jj = 3 * UNROLL_N;
            else if (r > UNROLL_N) min_jj = UNROLL_N;
            else min_jj = r;
            eb_build_groups_call(m, min_jj, (int) jjs, groups);
            jjs += min_jj;
        }
    } else {
        eb_build_groups_call(m, piece_width, 0, groups);
    }
}

static void eb_fill_uniform(ws_header * h) {
    h->uniform_ok = 0;
    h->uniform_ntasks = 0;
    if (!h->custom_ok || h->nablocks <= 0 || h->npieces <= 0) return;
    std::vector<int> piece_order(h->npieces);
    for (int i = 0; i < h->npieces; ++i) piece_order[i] = i;
    std::sort(piece_order.begin(), piece_order.end(), [h](int a, int b) {
        return h->pieces[a].start < h->pieces[b].start;
    });
    std::vector<eb_task_t> segs;
    segs.reserve(h->nablocks * 4);
    std::vector<eb_row_group> groups;
    for (int abi = 0; abi < h->nablocks; ++abi) {
        const ablock_t * ab = &h->ablocks[abi];
        for (int pidx = 0; pidx < h->npieces; ++pidx) {
            const int pci = piece_order[pidx];
            const piece_t * pc = &h->pieces[pci];
            const bool own = (pc->region == ab->ci && ab->is == h->cb[ab->ci]);
            groups.clear();
            eb_build_task_rows(ab->width, pc->width, own, groups);
            for (const auto & g : groups) {
                const int start = (int) pc->start + g.r0;
                const int rows = g.nr;
                const uint64_t tm = g.tmask;
                // rows of an 8-row kernel call are all S; a merged segment is
                // valid because the arithmetic of a row only depends on tm.
                if (!segs.empty() && segs.back().abi == abi && segs.back().r0 + segs.back().rows == start &&
                    segs.back().tm == tm) {
                    segs.back().rows += rows;
                } else {
                    segs.push_back({ abi, start, rows, tm });
                }
            }
        }
    }
    std::vector<eb_task_t> tasks;
    tasks.reserve(segs.size() * 4);
    bool panel_done = false;
    if (h->token_m > 0 && h->token_m <= 256 && h->team_hint > 0 && h->nablocks <= 128) {
        bool ok = true;
        for (int i = 0; i < h->nablocks; ++i) h->panel_nsegs[i] = 0;
        for (const auto & sg : segs) {
            if (sg.abi < 0 || sg.abi >= h->nablocks) { ok = false; break; }
            const int ns = h->panel_nsegs[sg.abi];
            if (ns >= 8) { ok = false; break; }
            h->panel_segs[sg.abi][ns] = { sg.r0, sg.rows, sg.tm };
            h->panel_nsegs[sg.abi] = ns + 1;
        }
        // More row parts let a core keep its activation rows in L2 while the
        // same row part runs across the column blocks of a socket; matrices
        // with few column blocks lose more weight locality than they gain.
        const int rparts = h->nablocks >= 16 ? 4 : 2;
        const int cparts = 4;
        if (ok && rparts <= 64 && cparts <= 64) {
            int rbounds[65];
            const int nrp = partition_m(h->token_m, rparts, rbounds);
            const int task_cap = 1024;
            for (int abi = 0; abi < h->nablocks && ok; ++abi) {
                if (h->panel_nsegs[abi] <= 0) { ok = false; break; }
                const ablock_t * ab = &h->ablocks[abi];
                const int mb = (int) (ab->width / 8);
                if (mb <= 0) { ok = false; break; }
                int cbounds[65];
                const int ncp = partition_m(mb, cparts, cbounds);
                for (int j = 0; j < nrp; ++j) {
                    const int r0 = rbounds[j], rows = rbounds[j+1] - rbounds[j];
                    if (rows <= 0) continue;
                    for (int q = 0; q < ncp; ++q) {
                        const int b0 = cbounds[q], nb = cbounds[q+1] - cbounds[q];
                        if (nb <= 0) continue;
                        if (tasks.size() >= (size_t) task_cap) { ok = false; break; }
                        tasks.push_back({ abi, r0, rows, 0, b0, nb });
                    }
                    if (!ok) break;
                }
            }
        }
        if (ok && !tasks.empty()) panel_done = true;
        else tasks.clear();
    }
    if (panel_done) {
        h->panel_ok = 1;
    } else {
        // Split long segments so the task list is fine-grained enough for load balancing:
        // about 36 rows per task balances the tail wait under background load while keeping
        // the packed weight slice hot in L1/L2 across the 6-row tiles of a task.
        const int TASK_ROWS = 36;
        for (const auto & sg : segs) {
            int r0 = sg.r0;
            int left = sg.rows;
            while (left > 0) {
                int rows = left > TASK_ROWS ? TASK_ROWS : left;
                // keep the final fragment together with the previous chunk when it is tiny
                if (left <= TASK_ROWS && rows < 12 && !tasks.empty() && tasks.back().abi == sg.abi &&
                    tasks.back().r0 + tasks.back().rows == r0 && tasks.back().tm == sg.tm) {
                    tasks.back().rows += rows;
                    break;
                }
                tasks.push_back({ sg.abi, r0, rows, sg.tm, 0, 0 });
                if (tasks.size() >= 1024) return;
                r0 += rows;
                left -= rows;
            }
        }
    }
    // Largest work first (LPT order for the dynamic task counter).
    std::sort(tasks.begin(), tasks.end(), [h](const eb_task_t & a, const eb_task_t & b) {
        const long wa = a.nb > 0 ? (long) a.nb * 8 : h->ablocks[a.abi].width;
        const long wb = b.nb > 0 ? (long) b.nb * 8 : h->ablocks[b.abi].width;
        const long ca = (long) a.rows * wa;
        const long cb = (long) b.rows * wb;
        if (ca != cb) return ca > cb;
        if (a.abi != b.abi) return a.abi < b.abi;
        if (a.b0 != b.b0) return a.b0 < b.b0;
        return a.r0 < b.r0;
    });
    // Balance column blocks between the two NUMA sockets so each socket reads only its own half of the
    // packed weight copies, halving the total DRAM weight traffic of a request.
    h->tasks_s0 = 0;
    for (int i = 0; i < h->nablocks && i < 256; ++i) h->abis_sock[i] = 0;
    {
        long long abi_work[256] = {};
        for (const auto & t : tasks) {
            const long w = t.nb > 0 ? (long) t.nb * 8 : h->ablocks[t.abi].width;
            if (t.abi >= 0 && t.abi < 256) abi_work[t.abi] += (long long) t.rows * w;
        }
        int order[256];
        const int na = h->nablocks < 256 ? h->nablocks : 256;
        for (int i = 0; i < na; ++i) order[i] = i;
        std::sort(order, order + na, [&](int a, int b) { return abi_work[a] > abi_work[b]; });
        long long load[2] = { 0, 0 };
        for (int q = 0; q < na; ++q) {
            const int abi = order[q];
            const int sock = load[0] <= load[1] ? 0 : 1;
            h->abis_sock[abi] = sock;
            load[sock] += abi_work[abi];
        }
        std::vector<eb_task_t> split;
        split.reserve(tasks.size());
        for (const auto & t : tasks) if (h->abis_sock[t.abi] == 0) split.push_back(t);
        h->tasks_s0 = (int) split.size();
        for (const auto & t : tasks) if (h->abis_sock[t.abi] == 1) split.push_back(t);
        tasks.swap(split);
        // Group tasks by row range inside each socket so the cores of one
        // socket consume the same activation rows together (L2/L3 reuse)
        // while each socket still reads its own packed weight copy.
        {
            auto cmp = [](const eb_task_t & a, const eb_task_t & b) {
                if (a.r0 != b.r0) return a.r0 < b.r0;
                if (a.abi != b.abi) return a.abi < b.abi;
                return a.b0 < b.b0;
            };
            std::sort(tasks.begin(), tasks.begin() + h->tasks_s0, cmp);
            std::sort(tasks.begin() + h->tasks_s0, tasks.end(), cmp);
        }
    }
    h->uniform_ntasks = (int) tasks.size();
    for (int i = 0; i < h->uniform_ntasks; ++i) h->uniform_tasks[i] = tasks[i];
    h->uniform_ok = h->uniform_ntasks > 0 && h->uniform_ntasks <= 1024;

}

template <int NR, typename WT>
static inline __attribute__((always_inline)) void eb_run_s_col(const WT * sa_ci, int wb0, int cb0, int fn, int kc, long lda, long ldcC,
        const float * A_ci, float * Cbase, int arow_idx, int crow_idx, bool accum) {
    const float * Arow = A_ci + (size_t) arow_idx * (size_t) lda;
    float * Crow = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb0 * 8;
    const WT * wp[6];
    for (int f = 0; f < fn; ++f) wp[f] = sa_ci + (size_t) (wb0 + f) * (size_t) kc * 8;
    if (NR == 6) {
        if (fn == 2) eb_fast_s_tile<6, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else eb_fast_s_tile<6, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else if (NR == 4) {
        if (fn == 2) eb_fast_s_tile<4, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else eb_fast_s_tile<4, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else if (NR == 2) {
        if (fn == 4) eb_fast_s_tile<2, 4, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else if (fn == 2) eb_fast_s_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else eb_fast_s_tile<2, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else {
        if (fn == 6) eb_fast_s_tile<1, 6, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else if (fn == 2) eb_fast_s_tile<1, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else eb_fast_s_tile<1, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    }
}

template <int NR, typename WT>
static inline __attribute__((always_inline)) void eb_run_t_col(const WT * sa_ci, int wb0, int cb0, int fn, int kc, long lda, long ldcC,
        const float * A_ci, float * Cbase, int arow_idx, int crow_idx, bool accum) {
    const float * Arow = A_ci + (size_t) arow_idx * (size_t) lda;
    float * Crow = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb0 * 8;
    const WT * wp[3];
    for (int f = 0; f < fn; ++f) wp[f] = sa_ci + (size_t) (wb0 + f) * (size_t) kc * 8;
    if (NR == 6) {
        if (fn == 2) {
            eb_fast_t_tile<3, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
            eb_fast_t_tile<3, 2, WT>(wp, Arow + 3 * lda, lda, kc, Crow + 3 * ldcC, ldcC, accum);
        } else eb_fast_t_tile<6, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else if (NR == 4) {
        if (fn == 3) {
            eb_fast_t_tile<2, 3, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
            eb_fast_t_tile<2, 3, WT>(wp, Arow + 2 * lda, lda, kc, Crow + 2 * ldcC, ldcC, accum);
        } else if (fn == 2) {
            eb_fast_t_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
            eb_fast_t_tile<2, 2, WT>(wp, Arow + 2 * lda, lda, kc, Crow + 2 * ldcC, ldcC, accum);
        } else eb_fast_t_tile<4, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else if (NR == 2) {
        if (fn == 3) eb_fast_t_tile<2, 3, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else if (fn == 2) eb_fast_t_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
        else eb_fast_t_tile<2, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    } else {
        eb_fast_t_tile<1, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum);
    }
}

template <int NR, typename WT>
static void eb_run_class(const WT * sa_ci, uint64_t tm, const std::vector<eb_row_group> & groups, int rb_start, int rb_end,
        int mb, int kc, long lda, long ldcC, const float * A_ci, float * Cbase, int a_off, int c_off, bool accum,
        int bit_off, int cb_off) {
    int tiles[1024];
    int ntiles = 0;
    for (int j = rb_start; j < rb_end; ++j) {
        const eb_row_group & g = groups[j];
        if (g.tmask != tm) continue;
        int gnr = g.nr;
        if (gnr == 8) gnr = 4;
        if (gnr != NR) continue;
        if (NR == 4 && g.nr == 8) {
            if (ntiles + 2 > 1024) break;
            tiles[ntiles++] = g.r0;
            tiles[ntiles++] = g.r0 + 4;
        } else {
            if (ntiles + 1 > 1024) break;
            tiles[ntiles++] = g.r0;
        }
    }
    if (ntiles == 0) return;
    int b = 0;
    while (b < mb) {
        const bool isT = ((tm >> (bit_off + b)) & 1ULL) != 0;
        int len = 0;
        while (b + len < mb && (((tm >> (bit_off + b + len)) & 1ULL) != 0) == isT) len++;
        int maxfn;
        if (!isT) maxfn = (NR >= 4) ? 2 : (NR == 2 ? 4 : 6);
        else maxfn = (NR == 6) ? 2 : (NR == 4 ? 3 : (NR == 2 ? 3 : 1));
        int b0 = b;
        while (b0 < b + len) {
            const int rem = (b + len) - b0;
            int fn = rem >= maxfn ? maxfn : rem;
            if (!isT && NR == 1) { if (rem >= 6) fn = 6; else if (rem >= 2) fn = 2; else fn = 1; }
            if (!isT && NR == 2) { if (rem >= 4) fn = 4; else if (rem >= 2) fn = 2; else fn = 1; }
            if (!isT && NR >= 4) { fn = rem >= 2 ? 2 : 1; }
            if (isT && NR == 6) { fn = rem >= 2 ? 2 : 1; }
            if (isT && NR == 4) { fn = rem >= 3 ? 3 : (rem == 2 ? 2 : 1); }
            if (isT && NR == 2) { fn = rem >= 3 ? 3 : (rem == 2 ? 2 : 1); }
            for (int ti = 0; ti < ntiles; ++ti) {
                const int arow = tiles[ti] - a_off;
                const int crow = tiles[ti] - c_off;
                if (isT) eb_run_t_col<NR, WT>(sa_ci, b0, cb_off + b0, fn, kc, lda, ldcC, A_ci, Cbase, arow, crow, accum);
                else     eb_run_s_col<NR, WT>(sa_ci, b0, cb_off + b0, fn, kc, lda, ldcC, A_ci, Cbase, arow, crow, accum);
            }
            b0 += fn;
        }
        b += len;
    }
}

template <typename WT>
static void eb_dispatch_class(const WT * sa_ci, uint64_t tm, const std::vector<eb_row_group> & groups, int rb_start, int rb_end,
        int mb, int kc, long lda, long ldcC, const float * A_ci, float * Cbase, int a_off, int c_off, int nr, bool accum,
        int bit_off = 0, int cb_off = 0) {
    switch (nr) {
        case 6: eb_run_class<6, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off); break;
        case 4: eb_run_class<4, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off); break;
        case 2: eb_run_class<2, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off); break;
        default: eb_run_class<1, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off); break;
    }
}

static inline void eb_glu_store_row(const ws_header * h, long row, long col, int n,
        const float * uprow, long N) {
    if (h->add_active) {
        const float * o = h->add_other + (size_t) row * (size_t) N + (size_t) col;
        float * out = h->add_out + (size_t) row * (size_t) N + (size_t) col;
        int i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(uprow + i), _mm256_loadu_ps(o + i)));
        }
#endif
        for (; i < n; ++i) out[i] = uprow[i] + o[i];
        return;
    }
    const float * gate = h->glu_gate + (size_t) row * (size_t) N + (size_t) col;
    float * out = h->glu_out + (size_t) row * (size_t) N + (size_t) col;
    const float * x = h->glu_x_current ? uprow : gate;
    const float * g = h->glu_x_current ? gate : uprow;
    ggml_cpu_glu_row_f32(h->glu_op, h->glu_swapped, n, out, x, g);
}

// Generalized short-batch task: rows [row_start,row_start+row_count) across all
// panels of one ablock, grouping rows by their original tmask.
template <typename WT>
static void eb_run_panel_task(const ws_header * h, int abi, int row_start, int row_count, int b0, int nb,
        long N, long K, const float * A_src, float * C, const WT * packed_w) {
    const ablock_t * ab = &h->ablocks[abi];
    const int row_end = row_start + row_count;
    const int subw = nb * 8;
    const uint64_t mask = nb >= 64 ? ~0ULL : ((1ULL << nb) - 1ULL);
    static thread_local std::vector<eb_row_group> groups;
    static thread_local std::vector<float> t_cscratch;
    groups.clear();
    uint64_t uniq[16];
    int nuniq = 0;
    for (int si = 0; si < h->panel_nsegs[abi]; ++si) {
        const eb_seg_t & sg = h->panel_segs[abi][si];
        const int s0 = sg.start > row_start ? sg.start : row_start;
        const int s1 = sg.start + sg.rows < row_end ? sg.start + sg.rows : row_end;
        if (s1 <= s0) continue;
        const uint64_t tm = (sg.tm >> b0) & mask;
        int r = s0 - row_start, rem = s1 - s0;
        while (rem >= 6) { groups.push_back({ r, 6, tm }); r += 6; rem -= 6; }
        if (rem > 3) { groups.push_back({ r, 4, tm }); r += 4; rem -= 4; }
        if (rem > 1) { groups.push_back({ r, 2, tm }); r += 2; rem -= 2; }
        if (rem > 0) { groups.push_back({ r, 1, tm }); r += 1; rem -= 1; }
    }
    unsigned has_nr = 0;
    for (const auto & g : groups) {
        bool found = false;
        for (int q = 0; q < nuniq; ++q) if (uniq[q] == g.tmask) { found = true; break; }
        if (!found && nuniq < 16) uniq[nuniq++] = g.tmask;
        has_nr |= 1u << (g.nr == 8 ? 4 : g.nr);
    }
    t_cscratch.resize((size_t) row_count * (size_t) subw);
    for (int cidx = 0; cidx < h->nchunks; ++cidx) {
        const int kc = (int) h->chunk_l[cidx];
        const long ls = h->chunk_pl[cidx];
        const WT * sa = packed_w + (size_t) ls * (size_t) N + (size_t) kc * (size_t) ab->prefix_cols
                         + (size_t) b0 * (size_t) kc * 8;
        const float * A_ci = A_src + (size_t) row_start * (size_t) K + (size_t) ls;
        for (int qi = 0; qi < nuniq; ++qi) {
            const uint64_t tm = uniq[qi];
            for (int nr : { 6, 4, 2, 1 }) {
                if (!(has_nr & (1u << nr))) continue;
                eb_dispatch_class<WT>(sa, tm, groups, 0, (int) groups.size(), nb, kc, K, subw,
                                  A_ci, t_cscratch.data(), 0, 0, nr, cidx > 0);
            }
        }
    }
    const long col = ab->is + (long) b0 * 8;
    if (h->glu_active || h->add_active) {
        for (int r = 0; r < row_count; ++r) {
            eb_glu_store_row(h, row_start + r, col, subw, t_cscratch.data() + (size_t) r * (size_t) subw, N);
        }
    } else {
        for (int r = 0; r < row_count; ++r) {
            eb_copy_f32(C + (size_t) (row_start + r) * (size_t) N + (size_t) col,
                        t_cscratch.data() + (size_t) r * (size_t) subw, (size_t) subw);
        }
    }
}

// Uniform-tmask executor: when every row of an ablock uses the same S/T scheme,
// rows from all original OpenBLAS pieces can be processed together, which
// removes the per-piece weight reload (important for short token counts).
template <typename WT>
static void eb_run_uniform_task(const ws_header * h, int abi, int row_start, int row_count, uint64_t tm,
        long N, long K, const float * A_src, float * C, const WT * packed_w) {
    static constexpr int ROWBLOCK_ROWS = 96;
    const ablock_t * ab = &h->ablocks[abi];
    const int m = (int) ab->width;
    const int mb = m / 8;
    float * Cbase = C + (size_t) row_start * (size_t) N + (size_t) ab->is;
    static thread_local std::vector<eb_row_group> groups;
    groups.clear();
    int r = 0, rem = row_count;
    while (rem >= 6) { groups.push_back({ r, 6, tm }); r += 6; rem -= 6; }
    if (rem > 3) { groups.push_back({ r, 4, tm }); r += 4; rem -= 4; }
    if (rem > 1) { groups.push_back({ r, 2, tm }); r += 2; rem -= 2; }
    if (rem > 0) { groups.push_back({ r, 1, tm }); r += 1; rem -= 1; }
    static thread_local std::vector<float> t_cscratch;
    const int ng = (int) groups.size();
    int gi = 0;
    while (gi < ng) {
        const int rb_start = gi;
        int rows_acc = 0;
        while (gi < ng && (rows_acc == 0 || rows_acc + groups[gi].nr <= ROWBLOCK_ROWS)) {
            rows_acc += groups[gi].nr;
            gi++;
        }
        const int rb_end = gi;
        const int rstart = groups[rb_start].r0;
        const int rend = groups[rb_end - 1].r0 + groups[rb_end - 1].nr;
        const int nrows = rend - rstart;
        t_cscratch.resize((size_t) nrows * (size_t) m);
        for (int cidx = 0; cidx < h->nchunks; ++cidx) {
            const int kc = (int) h->chunk_l[cidx];
            const long ls = h->chunk_pl[cidx];
            const WT * sa_ci = packed_w + (size_t) ls * (size_t) N + (size_t) kc * (size_t) ab->prefix_cols;
            const float * A_ci = A_src + (size_t) (row_start + rstart) * (size_t) K + (size_t) ls;
            for (int nr : { 6, 4, 2, 1 }) {
                eb_dispatch_class<WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, K, m, A_ci,
                                  t_cscratch.data(), rstart, rstart, nr, cidx > 0);
            }
        }
        if (h->glu_active || h->add_active) {
            for (int rr = 0; rr < nrows; ++rr) {
                eb_glu_store_row(h, row_start + rstart + rr, ab->is, m,
                                 t_cscratch.data() + (size_t) rr * (size_t) m, N);
            }
        } else {
            for (int rr = 0; rr < nrows; ++rr) {
                eb_copy_f32(Cbase + (size_t) (rstart + rr) * (size_t) N,
                            t_cscratch.data() + (size_t) rr * (size_t) m, (size_t) m);
            }
        }
    }
}

// One task: one (ablock, row piece) output tile for the chunks [g0, g1).
template <typename WT>
static void eb_run_task(const ws_header * h, int abi, int pci, bool own, long K, long N,
        const float * A_src, float * C, const WT * packed_w) {
    static constexpr int ROWBLOCK_ROWS = 96;
    const ablock_t * ab = &h->ablocks[abi];
    const piece_t * pc = &h->pieces[pci];
    const int m = (int) ab->width;
    const int mb = m / 8;
    float * Cbase = C + (size_t) pc->start * (size_t) N + (size_t) ab->is;
    static thread_local std::vector<eb_row_group> groups;
    groups.clear();
    eb_build_task_rows((long) m, pc->width, own, groups);
    static thread_local std::vector<float> t_cscratch;
    const int ng = (int) groups.size();
    int gi = 0;
    while (gi < ng) {
        const int rb_start = gi;
        int rows_acc = 0;
        while (gi < ng && (rows_acc == 0 || rows_acc + groups[gi].nr <= ROWBLOCK_ROWS)) {
            rows_acc += groups[gi].nr;
            gi++;
        }
        const int rb_end = gi;
        const int rstart = groups[rb_start].r0;
        const int rend = groups[rb_end - 1].r0 + groups[rb_end - 1].nr;
        const int nrows = rend - rstart;
        t_cscratch.resize((size_t) nrows * (size_t) m);
        uint64_t keys_tm[128];
        int keys_nr[128];
        int nk = 0;
        for (int j = rb_start; j < rb_end; ++j) {
            int nr = groups[j].nr;
            const uint64_t tm = groups[j].tmask;
            if (nr == 8) nr = 4;
            bool found = false;
            for (int q = 0; q < nk; ++q) {
                if (keys_tm[q] == tm && keys_nr[q] == nr) { found = true; break; }
            }
            if (!found) {
                if (nk >= 128) break;
                keys_tm[nk] = tm;
                keys_nr[nk] = nr;
                nk++;
            }
        }
        for (int cidx = 0; cidx < h->nchunks; ++cidx) {
            const int kc = (int) h->chunk_l[cidx];
            const long ls = h->chunk_pl[cidx];
            const WT * sa_ci = packed_w + (size_t) ls * (size_t) N + (size_t) kc * (size_t) ab->prefix_cols;
            const float * A_ci = A_src + (size_t) (pc->start + rstart) * (size_t) K + (size_t) ls;
            for (int q = 0; q < nk; ++q) {
                eb_dispatch_class<WT>(sa_ci, keys_tm[q], groups, rb_start, rb_end, mb, kc, K, m, A_ci,
                                  t_cscratch.data(), rstart, rstart, keys_nr[q], cidx > 0);
            }
        }
        for (int r = 0; r < nrows; ++r) {
            eb_copy_f32(Cbase + (size_t) (rstart + r) * (size_t) N,
                        t_cscratch.data() + (size_t) r * (size_t) m, (size_t) m);
        }
    }
}

template <typename WT>
void run_driver_custom(ws_header * h, const ggml_compute_params * params, int M, int N, int K,
                float * A, float * C, const WT * packed_w, float * bbuf,
                float * act_packed, bool full_layout, bool prepacked) {
    (void) params; (void) bbuf; (void) act_packed; (void) full_layout; (void) prepacked;
    const int nablocks = h->nablocks;
    const int npieces = h->npieces;
    int * comp_ctr = (int *) &h->comp_ctr;
    const int comp_tasks = h->uniform_ok ? h->uniform_ntasks : nablocks * npieces;
    int task = 0;
    if (h->uniform_ok && h->n_w_copies == 2 && h->tasks_s0 > 0 && h->tasks_s0 < h->uniform_ntasks) {
        // The task list is split into the two sockets' halves so each socket reads only its own half of the packed
        // weight copies. Prefer the own half, but drain the other half as well: a team whose threads all run on one
        // socket (CPU affinity/cpuset) or that woke up on one socket before the others arrived must still finish
        // every task. Both packed copies hold the same weights, so cross-socket work only costs some locality.
        const int n0 = h->tasks_s0;
        const int n1 = h->uniform_ntasks - h->tasks_s0;
        const bool s1 = current_numa_node() == 1;
        const int bases[2] = { s1 ? n0 : 0, s1 ? 0 : n0 };
        const int ends[2]  = { s1 ? n1 : n0, s1 ? n0 : n1 };
        int * const ctrs[2] = { s1 ? &h->comp_ctr_s1 : comp_ctr, s1 ? comp_ctr : &h->comp_ctr_s1 };
        for (int pass = 0; pass < 2; ++pass) {
            while (next_task(ctrs[pass], ends[pass], task)) {
                const eb_task_t & ut = h->uniform_tasks[bases[pass] + task];
                if (ut.nb > 0) eb_run_panel_task(h, ut.abi, ut.r0, ut.rows, ut.b0, ut.nb, N, K, A, C, packed_w);
                else eb_run_uniform_task(h, ut.abi, ut.r0, ut.rows, ut.tm, N, K, A, C, packed_w);
            }
        }
        return;
    }
    while (next_task(comp_ctr, comp_tasks, task)) {
        if (h->uniform_ok) {
            const eb_task_t & ut = h->uniform_tasks[task];
            if (ut.nb > 0) eb_run_panel_task(h, ut.abi, ut.r0, ut.rows, ut.b0, ut.nb, N, K, A, C, packed_w);
            else eb_run_uniform_task(h, ut.abi, ut.r0, ut.rows, ut.tm, N, K, A, C, packed_w);
        } else {
            const int abi = task % nablocks;
            const int psi = task / nablocks;
            const ablock_t * ab = &h->ablocks[abi];
            const piece_t * pc = &h->pieces[psi];
            const bool own = (pc->region == ab->ci && ab->is == h->cb[ab->ci]);
            eb_run_task(h, abi, psi, own, K, N, A, C, packed_w);
        }
    }
}

#endif // GGML_EXACT_BLAS_CUSTOM_SGEMM

void run_driver(ws_header * h, const ggml_compute_params * params, int M, int N, int K,
                float * A, float * C, float * packed_w, float * bbuf,
                float * act_packed, bool full_layout, bool prepacked) {
#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM
    if (h->custom_ok) {
        run_driver_custom(h, params, M, N, K, A, C, packed_w, bbuf, act_packed, full_layout, prepacked);
        return;
    }
#endif
    run_driver_legacy(h, params, M, N, K, A, C, packed_w, bbuf, act_packed, full_layout, prepacked);
}

// Packs the f32 weights (N x K) into `pbuf` with OpenBLAS's incopy, one task per (K chunk, ablock). Every thread of the team calls it.
void pack_weight_tasks(ws_header * h, float * w, float * pbuf, float * pbuf2, int N, int K) {
    const int total_tasks = h->nchunks * h->nablocks;
    int task;
    while (next_task(&h->wpack_ctr, total_tasks, task)) {
        const int ci = task / h->nablocks;
        const int abi = task - ci * h->nablocks;
        const long min_l = h->chunk_l[ci];
        const long ls = h->chunk_pl[ci];
        const ablock_t * ab = &h->ablocks[abi];
        const size_t dst_off = (size_t) ls * (size_t) N + (size_t) min_l * (size_t) ab->prefix_cols;
        float * src = w + (size_t) ls + (size_t) ab->is * (size_t) K;
        g_lib.incopy(min_l, ab->width, src, K, pbuf + dst_off);
        if (pbuf2) {
            g_lib.incopy(min_l, ab->width, src, K, pbuf2 + dst_off);
        }
    }
}

// Largest number of packed activation floats one group of K chunks needs (the same grouping as run_driver).
size_t max_group_floats(const long * chunk_l, int nchunks, size_t M) {
    size_t max_group = 0;
    int g0 = 0;
    while (g0 < nchunks) {
        int g1 = g0;
        size_t bytes = 0;
        size_t floats = 0;
        while (g1 < nchunks) {
            const size_t cbytes = (size_t) chunk_l[g1] * M * sizeof(float);
            if (g1 > g0 && bytes + cbytes > B_PACK_BUDGET) break;
            bytes += cbytes;
            floats += (size_t) chunk_l[g1] * M;
            g1++;
        }
        if (floats > max_group) max_group = floats;
        g0 = g1;
    }
    return max_group;
}

// openblas_set_num_threads() changes process-wide state: call "set, sgemm, restore" under g_blas_mutex, never leave the new value behind.
inline int blas_threads_set(int threads) {
    const int prev = g_lib.get_num_threads ? g_lib.get_num_threads() : threads;
    if (prev != threads) {
        g_lib.set_num_threads(threads);
    }
    return prev;
}

inline void blas_threads_restore(int prev, int threads) {
    if (prev != threads) {
        g_lib.set_num_threads(prev);
    }
}

// Self-check of the replicated driver, once per logical thread count: 0 not run yet, 1 bit-identical to cblas_sgemm, -1 differs.
std::atomic<int> g_verified[MAX_PART_THREADS + 1];
std::mutex      g_verify_mutex;

// Runs the replicated driver for `nt` threads on the calling thread and compares it with the real cblas_sgemm of the loaded library.
// Returns the number of differing result elements, or -1 when the comparison could not be run.
long verify_replica(int nt) {
    // 20 tokens per thread plus one: the thread partitions of the known OpenBLAS variants (partition widths rounded to 1, 8 or 16) differ for it.
    // 128 tokens additionally exercises the uniform-row custom executor used by real short-sequence batches.
    const int shapes[] = { 20 * nt + 1, 128 };
    const int N = 1024;
    const int K = 1024;

    std::vector<unsigned char> hmem(sizeof(ws_header));
    ws_header * h = (ws_header *) hmem.data();

    // the replica is not used when the comparison cannot be made
    auto give_up = [nt]() -> long {
        GGML_LOG_WARN("exact_blas: cannot compare the replicated OpenBLAS sgemm driver with cblas_sgemm for %d threads, using cblas_sgemm\n", nt);
        return -1;
    };

    const int nchunks = fill_chunks(K, h->chunk_l, h->chunk_pl);
    if (nchunks <= 0) return give_up();
    h->nchunks = nchunks;

    long total_differ = 0;
    double total_ms = 0.0;
    for (int si = 0; si < 2; ++si) {
        const int M = shapes[si];
        if (!prepare_driver(h, M, N, nt, nt)) return give_up();

        const size_t n_w = (size_t) N * (size_t) K;
        const size_t n_a = (size_t) M * (size_t) K;
        const size_t n_c = (size_t) M * (size_t) N;
        const size_t n_b = max_group_floats(h->chunk_l, nchunks, (size_t) M);

        float * w      = alloc_f32(n_w);
        float * packed = alloc_f32(n_w);
        float * a      = alloc_f32(n_a);
        float * c_rep  = alloc_f32(n_c);
        float * c_ref  = alloc_f32(n_c);
        float * bbuf   = alloc_f32(n_b);
        if (!w || !packed || !a || !c_rep || !c_ref || !bbuf) {
            free_f32(w); free_f32(packed); free_f32(a); free_f32(c_rep); free_f32(c_ref); free_f32(bbuf);
            return give_up();
        }

        // deterministic pseudo random inputs in [-1, 1): plain values, so that the comparison only sees the summation order
        uint32_t x = 0x9e3779b9u;
        auto next_float = [&x]() -> float {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            return (float) (x >> 8) * (1.0f / 8388608.0f) - 1.0f;
        };
        for (size_t i = 0; i < n_w; ++i) w[i] = next_float();
        for (size_t i = 0; i < n_a; ++i) a[i] = next_float();

        const auto t0 = std::chrono::steady_clock::now();

        h->wpack_ctr = 0;
        pack_weight_tasks(h, w, packed, nullptr, N, K);

        ggml_compute_params solo = {};
        solo.nth = 1;
        solo.nth_logical = nt;
        h->pack_ctr = 0;
        h->comp_ctr = 0;
        run_driver(h, &solo, M, N, K, a, c_rep, packed, bbuf, nullptr, false, false);

        {
            std::lock_guard<std::mutex> lock(g_blas_mutex);
            const int prev = blas_threads_set(nt);
            g_lib.cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, M, N, K, 1.0f, a, K, w, K, 0.0f, c_ref, N);
            blas_threads_restore(prev, nt);
        }

        long n_differ = 0;
        for (size_t i = 0; i < n_c; ++i) {
            if (memcmp(&c_rep[i], &c_ref[i], sizeof(float)) != 0) n_differ++;
        }
        total_differ += n_differ;
        total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        free_f32(w); free_f32(packed); free_f32(a); free_f32(c_rep); free_f32(c_ref); free_f32(bbuf);
    }

    if (total_differ == 0) {
        GGML_LOG_INFO("exact_blas: replicated OpenBLAS sgemm driver verified bit-exact for %d threads (%.1f ms)\n", nt, total_ms);
    } else {
        GGML_LOG_WARN("exact_blas: replicated OpenBLAS sgemm driver differs from cblas_sgemm for %d threads (%ld mismatching elements), using cblas_sgemm\n",
                      nt, total_differ);
    }
    return total_differ;
}

// True when the replicated driver reproduces cblas_sgemm of the loaded library for `nt` threads. The first call for a thread count runs the
// comparison: build options that openblas_get_config() does not show (for example GEMM_PREFERED_SIZE, which rounds the thread partition) and
// MAX_THREADS change the partition, and a mismatch would only be visible in the low bits of every result.
bool replica_verified(int nt) {
    if (!g_lib.fast_ok || nt < 2 || nt > MAX_PART_THREADS) return false;
    int state = g_verified[nt].load(std::memory_order_relaxed);
    if (state == 0) {
        std::lock_guard<std::mutex> lock(g_verify_mutex);
        state = g_verified[nt].load(std::memory_order_relaxed);
        if (state == 0) {
            state = verify_replica(nt) == 0 ? 1 : -1;
            g_verified[nt].store(state, std::memory_order_relaxed);
        }
    }
    return state > 0;
}

#endif // GGML_CPU_EXACT_BLAS

} // namespace

extern "C" {

bool ggml_cpu_exact_blas_is_enabled(void) {
    if (g_enabled_backends.load(std::memory_order_acquire) <= 0) return false;
#ifdef GGML_CPU_EXACT_BLAS
    ensure_lib();
    return g_lib.fast_ok;
#else
    return false;
#endif
}

void ggml_cpu_exact_blas_backend_notify(int enabled) {
#ifdef GGML_CPU_EXACT_BLAS
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (enabled) {
            ++g_enabled_backends;
            return;
        }
        if (g_enabled_backends > 0) {
            --g_enabled_backends;
        }
        drop_weight_caches_locked();
    }
    free_retired_if_idle();
#else
    GGML_UNUSED(enabled);
#endif
}

void ggml_cpu_exact_blas_drop_weights(void) {
#ifdef GGML_CPU_EXACT_BLAS
    {
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        drop_weight_caches_locked();
    }
    free_retired_if_idle();
#endif
}

// Locks g_blas_mutex for the ggml-blas backend, whose cblas_sgemm calls also change the process-wide OpenBLAS thread count.
void ggml_cpu_exact_blas_blas_thread_lock(int locked) {
#ifdef GGML_CPU_EXACT_BLAS
    if (locked) {
        g_blas_mutex.lock();
    } else {
        g_blas_mutex.unlock();
    }
#else
    GGML_UNUSED(locked);
#endif
}

bool ggml_cpu_exact_blas_eligible(const struct ggml_tensor * dst) {
    if (g_enabled_backends.load(std::memory_order_relaxed) <= 0) return false;
#ifdef GGML_CPU_EXACT_BLAS
    if (!dst || dst->op != GGML_OP_MUL_MAT) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1) return false;
    if (ggml_get_src_scale(dst, 0)) return false;
    if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
    if (dst->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return false;
    if (src1->type != GGML_TYPE_F32) return false;
    if (src0->type != GGML_TYPE_F32 && ggml_get_type_traits(src0->type)->to_float == NULL) return false;
    // The BLAS backend only took weights in host memory: an extra buffer type (for example weights repacked for another engine) is not the native layout.
    if (src0->buffer && !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src0->buffer))) return false;
    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t min_batch = 32;
    if (!(ne0 >= min_batch && ne1 >= min_batch && ne10 >= min_batch)) return false;
    ensure_lib();
    return g_lib.ready;
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

size_t ggml_cpu_exact_blas_workspace_size(const struct ggml_tensor * dst) {
    if (!ggml_cpu_exact_blas_eligible(dst)) return 0;
#ifdef GGML_CPU_EXACT_BLAS
    const size_t M = (size_t) dst->ne[1];
    const int K = (int) dst->src[0]->ne[0];
    long chunk_l[MAX_CHUNKS], chunk_pl[MAX_CHUNKS];
    const int nchunks = fill_chunks(K, chunk_l, chunk_pl);
    if (nchunks < 0) return sizeof(ws_header) + 128;
    return sizeof(ws_header) + 128 + max_group_floats(chunk_l, nchunks, M) * sizeof(float) + 64;
#else
    return 0;
#endif
}

static void exact_mul_mat_impl(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * glu) {
#ifdef GGML_CPU_EXACT_BLAS
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const int M = (int) src1->ne[1]; // rows (tokens)
    const int N = (int) dst->ne[0];  // cols (output features)
    const int K = (int) src0->ne[0];
    const int team = params->nth;
    const int logical = params->nth_logical > 0 ? params->nth_logical : team;
    const int ith = params->ith;

    ws_header * h = (ws_header *) align64(params->wdata);
    float * bbuf = (float *) align64((uint8_t *) h + sizeof(ws_header));

    // Multi-plane / broadcast matmuls: reproduce the BLAS backend's per-plane
    // conversion and cblas_sgemm loop bit-for-bit.
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        if (ith == 0) {
            const int64_t ne00 = src0->ne[0];
            const int64_t ne01 = src0->ne[1];
            const int64_t ne02 = src0->ne[2];
            const int64_t ne03 = src0->ne[3];
            const int64_t ne10 = src1->ne[0];
            const int64_t ne12 = src1->ne[2];
            const int64_t ne13 = src1->ne[3];
            const int64_t ne_plane = ne00 * ne01;
            const int64_t r2 = ne12 / ne02;
            const int64_t r3 = ne13 / ne03;
            thread_local std::vector<float> t_plane_w;
            const float * wsrc = nullptr;
            if (src0->type == GGML_TYPE_F32) {
                wsrc = (const float *) src0->data;
            } else {
                t_plane_w.resize((size_t) (ne02 * ne03 * ne_plane));
                const ggml_to_float_t to_float = ggml_get_type_traits(src0->type)->to_float;
                for (int64_t i03 = 0; i03 < ne03; ++i03) {
                    for (int64_t i02 = 0; i02 < ne02; ++i02) {
                        const char * x = (const char *) src0->data + i02 * src0->nb[2] + i03 * src0->nb[3];
                        float * wplane = t_plane_w.data() + (i02 + i03 * ne02) * ne_plane;
                        for (int64_t i01 = 0; i01 < ne01; ++i01) {
                            to_float(x + i01 * src0->nb[1], wplane + i01 * ne00, ne00);
                        }
                    }
                }
                wsrc = t_plane_w.data();
            }
            std::lock_guard<std::mutex> lock(g_blas_mutex);
            const int prev_threads = blas_threads_set(logical);
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i03 = i13 / r3;
                    const int64_t i02 = i12 / r2;
                    const float * x = (src0->type == GGML_TYPE_F32)
                        ? (const float *) ((const char *) src0->data + i02 * src0->nb[2] + i03 * src0->nb[3])
                        : (wsrc + (i02 + i03 * ne02) * ne_plane);
                    const float * y = (const float *) ((const char *) src1->data + i12 * src1->nb[2] + i13 * src1->nb[3]);
                    float * d = (float *) ((char *) dst->data + i12 * dst->nb[2] + i13 * dst->nb[3]);
                    g_lib.cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                        M, (int) ne01, (int) ne10, 1.0f, y, (int) ne10, x, (int) ne00,
                        0.0f, d, (int) ne01);
                }
            }
            blas_threads_restore(prev_threads, logical);
        }
        // Fallback branch: only thread 0 works, so use the regular barrier and let OpenMP waiters sleep.
        ggml_barrier(params->threadpool);
        return;
    }

    // From here on the call reads cached weight copies: it holds one in-flight unit until it ends, see free_retired_if_idle().
    g_inflight.fetch_add(1, std::memory_order_acq_rel);

    // Thread 0 converts a non-f32 weight by itself before the setup barrier in these fallback cases; let the
    // waiting threads sleep there. Replica preparation only does short lookups/allocations, so it keeps spinning
    // (once per process and thread count the first preparation also runs the comparison with cblas_sgemm).
    const bool setup_converts_on_thread0 =
        src0->type != GGML_TYPE_F32 && (!is_weight_leaf(src0) || !g_lib.fast_ok);

    if (ith == 0) {
        h->pack_ctr = 0;
        h->comp_ctr = 0;
        h->comp_ctr_s1 = 0;
        h->wpack_ctr = 0;
        h->w_need_convert = 0;
        h->w_need_pack = 0;
        h->weight_f32 = nullptr;
        h->act_f32 = nullptr;
        h->out_f32 = nullptr;
        h->packed_w = nullptr;
        h->packed_w_hi = nullptr;
        h->packed_w_mapped = 0;
        h->packed_w_hi_mapped = 0;
        h->n_w_copies = 0;
        h->act_packed = nullptr;
        h->act_full_layout = 0;
        h->act_prepacked = 0;
        h->supported = 0;
        h->nchunks = 0;
        h->custom_ok = 0;
        h->uniform_ok = 0;
        h->glu_req = 0;
        h->glu_active = 0;
        h->add_req = 0;
        h->add_active = 0;

        const bool weight_leaf = is_weight_leaf(src0);
        float * w = nullptr;
        // Only thread 0 decides: the first call for a logical thread count also runs the comparison with cblas_sgemm.
        const bool fast_ok = replica_verified(logical);

        // Small products never reach OpenBLAS's multi-thread driver: the plain cblas_sgemm fallback reproduces them.
        const bool small_product = (double) M * (double) N * (double) K <= SMP_THRESHOLD_MIN * GEMM_MULTITHREAD_THRESHOLD;
        bool plan_ok = false;
        // A cached packed copy makes any f32 conversion of this call unnecessary.
        if (weight_leaf && fast_ok && !small_product) {
            long cl[MAX_CHUNKS], cp[MAX_CHUNKS];
            const int nchunks = fill_chunks(K, cl, cp);
            if (nchunks > 0) {
                if (plan_cache_get(M, N, K, logical, team, h)) {
                    plan_ok = true;
                } else {
                    h->nchunks = nchunks;
                    memcpy(h->chunk_l, cl, sizeof(long) * (size_t) nchunks);
                    memcpy(h->chunk_pl, cp, sizeof(long) * (size_t) nchunks);
                    if (prepare_driver(h, M, N, logical, team)) {
                        plan_cache_put(M, N, K, logical, team, h);
                        plan_ok = true;
                    }
                }
            }
            if (plan_ok) {
                h->nchunks = nchunks;
                packed_weight_views pv;
                if (lookup_packed_weight(src0, logical, pv)) {
                    h->packed_w = pv.ptr[0];
                    h->packed_w_hi = pv.ncopies > 1 ? pv.ptr[1] : nullptr;
                    h->n_w_copies = pv.ncopies;
                    h->supported = 1;
                }
            }
        }

        if (!h->supported) {
            if (src0->type == GGML_TYPE_F32) {
                w = (float *) src0->data;
            } else if (!weight_leaf) {
                w = get_weight_f32_temp(src0);
            } else if (g_lib.fast_ok) {
                w = lookup_weight_f32(src0);
                if (!w) {
                    float * buf = alloc_f32((size_t) src0->ne[0] * (size_t) src0->ne[1]);
                    if (buf) {
                        w = buf;
                        h->w_need_convert = 1;
                    } else {
                        // the cache is optional: convert into the per-thread scratch instead of giving up
                        w = get_weight_f32_temp(src0);
                    }
                }
            } else {
                w = get_weight_f32_temp(src0);
            }

            // The replicated driver is prepared above: pack the weights for it as soon as their f32 form exists.
            // Without a valid plan h->pieces/ablocks/nablocks may be stale from an earlier call, so packing needs plan_ok.
            if (w && plan_ok && weight_leaf && fast_ok && h->nchunks > 0) {
                const size_t n_w = (size_t) N * (size_t) K;
                float * pb0 = nullptr;
                float * pb1 = nullptr;
                size_t map0 = 0, map1 = 0;
#if defined(__linux__) && defined(SYS_mbind)
                if (numa_copies_enabled()) {
                    pb0 = alloc_f32_node(n_w, 0, &map0);
                    if (pb0) pb1 = alloc_f32_node(n_w, 1, &map1);
                    if (!pb0 || !pb1) {
                        if (pb0) { munmap(pb0, map0); pb0 = nullptr; map0 = 0; }
                        if (pb1) { munmap(pb1, map1); pb1 = nullptr; map1 = 0; }
                    }
                }
#endif
                if (!pb0) {
                    pb0 = alloc_f32(n_w);
                    map0 = 0;
                    pb1 = nullptr;
                    map1 = 0;
                }
                if (pb0) {
                    h->packed_w = pb0;
                    h->packed_w_hi = pb1;
                    h->packed_w_mapped = map0;
                    h->packed_w_hi_mapped = map1;
                    h->n_w_copies = pb1 ? 2 : 1;
                    h->w_need_pack = 1;
                    h->supported = 1;
                }
            }
        }
        if (h->supported && h->custom_ok) {
            h->act_packed = nullptr;
            h->act_full_layout = 0;
            h->act_prepacked = 0;
        } else if (h->supported) {
            const size_t act_floats = (size_t) M * (size_t) K;
            if (act_floats * sizeof(float) <= ACT_CACHE_MAX_BYTES) {
                act_cache_t & c = t_act_cache;
                const uint64_t epoch = g_graph_epoch.load(std::memory_order_relaxed);
                const bool custom_layout = h->custom_ok != 0;
                if (c.valid && c.epoch == epoch && c.tensor == src1 && c.M == M && c.K == K &&
                    c.nt == logical && c.nchunks == h->nchunks && c.custom_layout == custom_layout) {
                    h->act_packed = c.buf;
                    h->act_full_layout = 1;
                    h->act_prepacked = 1;
                } else {
                    float * b = c.ensure(act_floats);
                    if (b) {
                        c.epoch = epoch;
                        c.tensor = src1;
                        c.M = M;
                        c.K = K;
                        c.nt = logical;
                        c.nchunks = h->nchunks;
                        c.custom_layout = custom_layout;
                        c.valid = false;
                        h->act_packed = b;
                        h->act_full_layout = 1;
                    }
                }
            } else {
                t_act_cache.valid = false;
            }
        } else {
            t_act_cache.valid = false;
        }
        if (glu && glu->op == GGML_OP_GLU) {
            h->glu_req = 1;
            const struct ggml_tensor * s0 = glu->src[0];
            const struct ggml_tensor * s1 = glu->src[1];
            const bool xcur = (s0 == dst);
            const struct ggml_tensor * other = xcur ? s1 : s0;
            h->glu_x_current = xcur ? 1 : 0;
            h->glu_gate = (const float *) other->data;
            h->glu_out = (float *) glu->data;
            h->glu_op = (int) ggml_get_glu_op(glu);
            h->glu_swapped = ggml_get_op_params_i32(glu, 1);
            h->glu_tensor = glu;
            if (h->supported && h->custom_ok && h->uniform_ok) h->glu_active = 1;
        } else if (glu && glu->op == GGML_OP_ADD) {
            h->add_req = 1;
            const struct ggml_tensor * s0 = glu->src[0];
            const struct ggml_tensor * s1 = glu->src[1];
            const struct ggml_tensor * other = (s0 == dst) ? s1 : s0;
            h->add_other = (const float *) other->data;
            h->add_out = (float *) glu->data;
            h->add_tensor = glu;
            if (h->supported && h->custom_ok && h->uniform_ok) h->add_active = 1;
        }
        h->weight_f32 = w;
        h->act_f32 = (float *) src1->data;
        h->out_f32 = (float *) dst->data;
    }
    if (setup_converts_on_thread0) {
        ggml_barrier(params->threadpool);
    } else {
        ggml_barrier_spin(params->threadpool);
    }

    float * w = h->weight_f32;
    float * A = h->act_f32;
    float * C = h->out_f32;


    if (!h->supported && !w) {
        GGML_ABORT("exact_blas: failed to convert weights to f32");
    }

    float * wbuf = nullptr; // f32 conversion made by this call; the cache owns it only once it was published
    if (h->w_need_convert) {
        const ggml_to_float_t to_float = ggml_get_type_traits(src0->type)->to_float;
        wbuf = h->weight_f32;
        for (int64_t i01 = ith; i01 < src0->ne[1]; i01 += team) {
            to_float((const char *) src0->data + (size_t) i01 * src0->nb[1],
                     wbuf + (size_t) i01 * src0->ne[0], src0->ne[0]);
        }
        ggml_barrier_spin(params->threadpool);
        // The conversion stays cached only for the weights that run the plain cblas_sgemm; the packed copy replaces it otherwise.
        if (ith == 0 && !h->w_need_pack) {
            publish_weight_f32(src0, wbuf);
            wbuf = nullptr;
        }
    }

    if (h->w_need_pack) {
        pack_weight_tasks(h, w, h->packed_w, h->packed_w_hi, N, K);
        ggml_barrier_spin(params->threadpool);
        if (ith == 0) {
            publish_packed_weight(src0, logical, h->n_w_copies, h->packed_w, h->packed_w_mapped,
                                  h->packed_w_hi, h->packed_w_hi_mapped);
            if (wbuf) {
                // Never published and no thread reads it any more: the packed copy takes its place.
                free_f32(wbuf);
                wbuf = nullptr;
            }
        }
    }

    if (h->supported) {
        float * packed_w = h->packed_w;
        if (h->n_w_copies == 2 && current_numa_node() == 1) {
            packed_w = h->packed_w_hi;
        }
        run_driver(h, params, M, N, K, A, C, packed_w, bbuf,
                   h->act_packed, h->act_full_layout != 0, h->act_prepacked != 0);
        if (ith == 0 && h->act_full_layout && !h->act_prepacked) {
            t_act_cache.valid = true;
        }
    } else {
        if (ith == 0) {
            std::lock_guard<std::mutex> lock(g_blas_mutex);
            const int prev_threads = blas_threads_set(logical);
            g_lib.cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                              M, N, K, 1.0f, A, K, w, K, 0.0f, C, N);
            blas_threads_restore(prev_threads, logical);
        }
        // Fallback branch: thread 0 calls the real OpenBLAS driver, so waiting threads sleep instead of spinning.
        ggml_barrier(params->threadpool);
    }

    if ((h->glu_req && !h->glu_active) || (h->add_req && !h->add_active)) {
        ggml_barrier_spin(params->threadpool);
        const long nr = dst->ne[1];
        const long nc = dst->ne[0];
        const float * up = (const float *) dst->data;
        if (h->add_req) {
            const struct ggml_tensor * a = h->add_tensor;
            const struct ggml_tensor * s0 = a->src[0];
            const struct ggml_tensor * s1 = a->src[1];
            const float * other = (const float *) ((s0 == dst) ? s1->data : s0->data);
            float * out = (float *) a->data;
            for (long r = ith; r < nr; r += team) {
                const float * upr = up + r * nc;
                const float * oth = other + r * nc;
                float * o = out + r * nc;
                int c = 0;
#if defined(__AVX2__)
                for (; c + 8 <= nc; c += 8) {
                    _mm256_storeu_ps(o + c, _mm256_add_ps(_mm256_loadu_ps(upr + c), _mm256_loadu_ps(oth + c)));
                }
#endif
                for (; c < nc; ++c) o[c] = upr[c] + oth[c];
            }
        } else {
            const struct ggml_tensor * g = h->glu_tensor;
            const struct ggml_tensor * s0 = g->src[0];
            const struct ggml_tensor * s1 = g->src[1];
            const bool xcur = h->glu_x_current != 0;
            const float * other = (const float *) ((xcur ? s1 : s0)->data);
            float * out = (float *) g->data;
            for (long r = ith; r < nr; r += team) {
                const float * xp = xcur ? up + r * nc : other + r * nc;
                const float * gp = xcur ? other + r * nc : up + r * nc;
                ggml_cpu_glu_row_f32(h->glu_op, h->glu_swapped, (int) nc, out + r * nc, xp, gp);
            }
        }
    }

    // The last thread of the last running call releases the buffers that were dropped from the caches meanwhile.
    if (g_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        free_retired_if_idle();
    }
#else
    GGML_UNUSED(params);
    GGML_UNUSED(dst);
    GGML_UNUSED(glu);
#endif
}

void ggml_cpu_exact_blas_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    exact_mul_mat_impl(params, dst, nullptr);
}

void ggml_cpu_exact_blas_mul_mat_epi(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi) {
    exact_mul_mat_impl(params, dst, epi);
}

void ggml_cpu_exact_blas_epoch_advance(void) {
    g_graph_epoch.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cpu_exact_blas_invalidate_activation_cache(void) {
#ifdef GGML_CPU_EXACT_BLAS
    t_act_cache.valid = false;
#else
    // no activation cache on this platform
#endif
}

} // extern "C"
