// Bit-exact reimplementation of the OpenBLAS sgemm path for ggml-cpu.
//
// Previously the ggml BLAS backend converted src0 to f32 and called cblas_sgemm(..., n_threads) for every mul_mat node. That call is deterministic but its bit pattern depends on OpenBLAS's internal thread partition (it uses different kernel grouping at region boundaries). To speed it up without changing a single bit, this file reproduces the exact sequence of OpenBLAS HASWELL kernel/packing calls chosen by its level3_thread driver for the configured thread count, but schedules the kernel calls across all physical cores with packed weight cache and dynamic load balancing.
//
// For shapes/configurations that do not match the replica (or on CPUs or OpenBLAS builds whose sgemm the replica does not reproduce, which is checked once per thread count against the real cblas_sgemm) it falls back to calling the real cblas_sgemm from the same library, which is trivially bit-identical.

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
#include <memory>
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
extern "C" void ggml_cpu_gelu_row_f32(int n, float * y, const float * x);
extern "C" void ggml_cpu_glu_rows_f32(int glu_op, int swapped, int nrows, int width, float * out, long out_stride,
        const float * up, long up_stride, const float * gate, long gate_stride, int xcur);
extern "C" void ggml_cpu_gelu_rows_f32(int nrows, int width, float * out, long out_stride,
        const float * up, long up_stride, const float * gate, long gate_stride);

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

// OpenBLAS 0.3.25 DYNAMIC_ARCH HASWELL runtime parameters: interface/gemm.c and driver/level3/level3_thread.c, with the Haswell values from the gotoblas table.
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
// Padding between 8-column weight blocks of a K chunk. Chunks whose packed block stride is a multiple of 4 KiB alias in L1 sets for the two weight streams.
constexpr long GEMM_WPAD = 16;
static inline long eb_chunk_pad(long kc) { return ((kc & 127) == 0) ? GEMM_WPAD : 0; }
static inline long eb_wstride(long kc) { return kc * 8 + eb_chunk_pad(kc); }
// Keep one group of packed activation chunks around 32 MiB so it stays close to the shared L3 while the output tile is accumulated across chunks.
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
    // The real sgemm is called from inside the OpenMP region of ggml_graph_compute. An OpenBLAS built with USE_OPENMP would nest its own OpenMP there, which is serialized or may hang: such a library is left to the BLAS backend.
    const bool omp_build = cfg && strstr(cfg, "USE_OPENMP") != nullptr;
    // Without NO_AFFINITY the library compiles in the NUMA branch of interface/gemm.c: on a multi-node machine with evenly spread threads it splits sgemm across nodes via gemm_thread_mn (nthreads /= nodes), which this replica does not model. Such builds leave the exact path off instead of returning non-identical low bits.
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

// Model weights are leaf tensors (no producer op). Type conversions and packed copies may only be cached for those; transient activations used as src0 (for example the transposed embedding matrix during pooling) are reused addresses whose contents change every graph. Graph inputs and trainable parameters keep their address while their content changes, so they are not cached either.
// Tensors in a compute buffer can be rewritten by the scheduler (for example the per-split input copies of ggml_backend_sched) while keeping their address.
inline bool is_weight_leaf(const ggml_tensor * t) {
    return t->src[0] == nullptr && !(t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) &&
           !(t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE);
}

thread_local std::vector<float> t_tmp_weight;
thread_local std::vector<float> t_temp_packed;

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

// Two-node machines read packed weights through two node-local copies: cross-socket traffic on a single shared copy limits weight streaming on short token batches. Each copy is bound to its node with mbind() before any page is touched, so the placement does not depend on the writer.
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
    const size_t huge = (size_t) 2 * 1024 * 1024;
    const size_t map_size = ((bytes + page - 1) / page) * page;
    const size_t raw_len = ((map_size + huge - 1) / huge) * huge + huge;
    void * p = mmap(nullptr, raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    uintptr_t base = ((uintptr_t) p + huge - 1) & ~(uintptr_t) (huge - 1);
    if (base != (uintptr_t) p) munmap(p, base - (uintptr_t) p);
    const size_t body = ((map_size + huge - 1) / huge) * huge;
    if (base + body < (uintptr_t) p + raw_len) {
        munmap((void *) (base + body), (uintptr_t) p + raw_len - (base + body));
    }
    void * aligned = (void *) base;
#if defined(MADV_HUGEPAGE)
    madvise(aligned, body, MADV_HUGEPAGE);
#endif
    unsigned long mask = 1UL << (unsigned) node;
    if (syscall(SYS_mbind, aligned, body, EB_MPOL_BIND, &mask, 64, 0) != 0) {
        munmap(aligned, body);
        return nullptr;
    }
    *mapped = body;
    return (float *) aligned;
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
        // The in-flight check must happen under the cache lock: a call that starts after the check but before the swap could otherwise still look up a buffer that this thread is about to release.
        std::lock_guard<std::mutex> lock(g_cache_mutex);
        if (g_inflight.load(std::memory_order_acquire) != 0) return;
        dead.swap(g_retired);
    }
    for (const f32_buf & b : dead) {
        release_buf(b);
    }
}

// Moves every cached weight copy to the retired buffers: the cache keys are weight data addresses, which may be recycled once the weights are gone, so nothing cached so far can be trusted. Buffers a running call may still compute with are released once no call is in flight any more.
// The caller holds g_cache_mutex.
void drop_weight_caches_locked() {
    for (const auto & e : g_cache) g_retired.push_back({ e.f32, 0 });
    for (const auto & e : g_packed) {
        for (int c = 0; c < e.ncopies; ++c) g_retired.push_back({ e.packed[c], e.mapped[c] });
    }
    g_cache.clear();
    g_packed.clear();
}

// Moves only cached entries whose source weight data lies inside one of the given buffer ranges to retired buffers.
// The caller holds g_cache_mutex.
void drop_weight_ranges_locked(const void * const * bases, const size_t * sizes, size_t n_ranges) {
    auto in_ranges = [&](const void * p) {
        const uintptr_t addr = (uintptr_t) p;
        for (size_t r = 0; r < n_ranges; ++r) {
            const uintptr_t lo = (uintptr_t) bases[r];
            if (addr >= lo && addr - lo < sizes[r]) return true;
        }
        return false;
    };
    std::vector<weight_cache_entry> keep_w;
    keep_w.reserve(g_cache.size());
    for (const auto & e : g_cache) {
        if (in_ranges(e.data)) {
            g_retired.push_back({ e.f32, 0 });
        } else {
            keep_w.push_back(e);
        }
    }
    g_cache.swap(keep_w);
    std::vector<packed_weight_entry> keep_p;
    keep_p.reserve(g_packed.size());
    for (const auto & e : g_packed) {
        if (in_ranges(e.data)) {
            for (int c = 0; c < e.ncopies; ++c) g_retired.push_back({ e.packed[c], e.mapped[c] });
        } else {
            keep_p.push_back(e);
        }
    }
    g_packed.swap(keep_p);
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
    int                panel_rparts;
    int                grp_ctr[2];
    int                grp_next[1024];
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
    int                add_direct;
    long               add_delta;
    float *            add_out;
    const float *      add_other;
    const struct ggml_tensor * add_tensor;
    int                gelu_req;
    int                gelu_active;
    float *            gelu_out;
    const float *      gelu_gate;
    const struct ggml_tensor * gelu_tensor;
    const struct ggml_tensor * gelu_mul_tensor;
    int                multi_ok;
    int                temp_nonleaf;
    int                scale_req;
    int                scale_active;
    float              scale_factor;
    float *            scale_out;
    const struct ggml_tensor * scale_tensor;
    int                pair_enabled;
    struct pair_plan_t * pair_cur;
};
#ifdef GGML_EXACT_BLAS_CUSTOM_SGEMM
static void eb_fill_uniform(ws_header * h);
#endif

// Per-master-thread cache of the last fully packed activation matrix. Graph nodes execute in order with a barrier between nodes, so adjacent matmuls sharing src1 can reuse the packed bytes without any extra synchronization.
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
inline ws_header * eb_header_at(void * wdata, int idx) {
    uint8_t * p = (uint8_t *) align64(wdata);
    for (int i = 0; i < idx; ++i) {
        p = (uint8_t *) align64(p + sizeof(ws_header));
    }
    return (ws_header *) p;
}
inline float * eb_bbuf_after_headers(void * wdata) {
    return (float *) align64((uint8_t *) eb_header_at(wdata, 3));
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

struct pair_plan_t {
    std::vector<eb_task_t> tasks;
    int tasks_s0 = 0;
    int rparts = 0;
    int M = 0, N = 0, K = 0, logical = 0, team = 0;
};

static std::mutex g_pair_plan_mutex;
static std::vector<std::unique_ptr<pair_plan_t>> g_pair_plans;

struct plan_cache_entry {
    int M, N, K, nt, team;
    int pm, npieces, nablocks, nchunks;
    int custom_ok, uniform_ok, uniform_ntasks, token_m, team_hint, panel_ok, panel_rparts, tasks_s0;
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
            h->panel_rparts = e.panel_rparts;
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
            // panel_nsegs/panel_segs hold at most 128 entries and exist only when panel_ok is set (which requires nablocks <= 128); copy them only then, abis_sock covers all nablocks.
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
    e.token_m = h->token_m; e.team_hint = h->team_hint; e.panel_ok = h->panel_ok; e.panel_rparts = h->panel_rparts; e.tasks_s0 = h->tasks_s0;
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
    // The panel/task layout depends on the logical partition thread count (nt_part), not on the wider physical team executing the graph; the plan cache still keys on both logical and team.
    h->team_hint = nt_part;
    GGML_UNUSED(team_hint);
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
    // Consecutive tasks either differ in the weight block and share the rows, or the other way round. A packed weight matrix up to the activation budget stays in the shared cache while all row pieces use it, and the first order is the faster one there. A larger matrix would be streamed from memory once per row piece in that order, so consecutive tasks then share one weight block instead.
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

        // compute tasks: each task owns one (ablock, row piece) output tile across all chunks of the group; more tasks than regions gives finer load balancing while keeping the exact kernel call shapes.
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

// Direct final-chunk ADD epilogue: F points into the ADD output tensor and the other ADD input is at a constant byte offset from the same element in the contiguous output tensor.
#define EB_TLS __attribute__((tls_model("initial-exec")))
static thread_local EB_TLS int  t_epi_add = 0;
static thread_local EB_TLS long t_epi_delta = 0;
static thread_local EB_TLS float t_epi_mul = 1.0f;

// ---------------------------------------------------------------------------
// Custom bit-exact executor for the replicated OpenBLAS Haswell sgemm driver.
//
// The OpenBLAS Haswell 8x4 kernel computes every output element with one of two fixed accumulation schemes (S: one sequential FMA chain; T: even/odd split over the aligned part of each chunk). The schemes depend only on the driver's (m, kernel-call rows) decomposition, which prepare_driver() reproduces in tasks / groups below. The microkernels therefore preserve the exact FMA order while avoiding OpenBLAS's per-call packing and cache traffic.
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) __m256 eb_load_w(const float * p) {
    return _mm256_loadu_ps(p);
}

template <int RM, int FN, typename WT>
static inline __attribute__((always_inline)) void eb_fast_s_tile(const WT * const * wp, const float * A, long lda, int k, float * C, long ldc, bool accum, float * F, long ldF) {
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
    const bool add_epi = t_epi_add != 0 && F != nullptr;
    const long epi_delta = t_epi_delta;
    const bool mul_epi = t_epi_mul != 1.0f && F != nullptr;
    const __m256 vmul = _mm256_set1_ps(t_epi_mul);
    if (accum) {
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            float * dp = F ? F + (size_t) r * (size_t) ldF : cp;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 c = _mm256_loadu_ps(cp + f * 8);
                c = _mm256_add_ps(c, acc[r][f]);
                if (add_epi) {
                    const float * o = (const float *) ((const char *) (dp + f * 8) + epi_delta);
                    c = _mm256_add_ps(c, _mm256_loadu_ps(o));
                }
                if (mul_epi) c = _mm256_mul_ps(c, vmul);
                _mm256_storeu_ps(dp + f * 8, c);
            }
        }
    } else {
        const __m256 zero = _mm256_setzero_ps();
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * dp = F ? F + (size_t) r * (size_t) ldF : C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 c = _mm256_add_ps(zero, acc[r][f]);
                if (add_epi) {
                    const float * o = (const float *) ((const char *) (dp + f * 8) + epi_delta);
                    c = _mm256_add_ps(c, _mm256_loadu_ps(o));
                }
                if (mul_epi) c = _mm256_mul_ps(c, vmul);
                _mm256_storeu_ps(dp + f * 8, c);
            }
        }
    }
}

template <int RM, int FN, typename WT>
static inline __attribute__((always_inline)) void eb_fast_t_tile(const WT * const * wp, const float * A, long lda, int k, float * C, long ldc, bool accum, float * F, long ldF) {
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
    const bool add_epi = t_epi_add != 0 && F != nullptr;
    const long epi_delta = t_epi_delta;
    const bool mul_epi = t_epi_mul != 1.0f && F != nullptr;
    const __m256 vmul = _mm256_set1_ps(t_epi_mul);
    if (accum) {
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp = C + (size_t) r * (size_t) ldc;
            float * dp = F ? F + (size_t) r * (size_t) ldF : cp;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 res = _mm256_add_ps(e[r][f], o[r][f]);
                __m256 c = _mm256_loadu_ps(cp + f * 8);
                c = _mm256_add_ps(c, res);
                if (add_epi) {
                    const float * oth = (const float *) ((const char *) (dp + f * 8) + epi_delta);
                    c = _mm256_add_ps(c, _mm256_loadu_ps(oth));
                }
                if (mul_epi) c = _mm256_mul_ps(c, vmul);
                _mm256_storeu_ps(dp + f * 8, c);
            }
        }
    } else {
        const __m256 zero = _mm256_setzero_ps();
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * dp = F ? F + (size_t) r * (size_t) ldF : C + (size_t) r * (size_t) ldc;
            #pragma GCC unroll 8
            for (int f = 0; f < FN; ++f) {
                __m256 res = _mm256_add_ps(e[r][f], o[r][f]);
                __m256 c = _mm256_add_ps(zero, res);
                if (add_epi) {
                    const float * oth = (const float *) ((const char *) (dp + f * 8) + epi_delta);
                    c = _mm256_add_ps(c, _mm256_loadu_ps(oth));
                }
                if (mul_epi) c = _mm256_mul_ps(c, vmul);
                _mm256_storeu_ps(dp + f * 8, c);
            }
        }
    }
}

template <int RM, typename WT>
static inline __attribute__((always_inline)) void eb_fast_t_tile2(const WT * w0, const WT * w1, const float * A, long lda, int k,
        float * C0, float * C1, long ldc, bool accum, float * F0, float * F1, long ldF) {
    __m256 e[RM][2], o[RM][2];
    const float * ap[RM];
    #pragma GCC unroll 16
    for (int r = 0; r < RM; ++r) {
        ap[r] = A + (size_t) r * (size_t) lda;
        e[r][0] = _mm256_setzero_ps(); e[r][1] = _mm256_setzero_ps();
        o[r][0] = _mm256_setzero_ps(); o[r][1] = _mm256_setzero_ps();
    }
    const int B = k & ~7;
    int kk = 0;
    #pragma GCC unroll 4
    for (; kk < B; kk += 2) {
        {
            const __m256 wv0 = _mm256_loadu_ps(w0 + (size_t) kk * 8);
            const __m256 wv1 = _mm256_loadu_ps(w1 + (size_t) kk * 8);
            #pragma GCC unroll 16
            for (int r = 0; r < RM; ++r) {
                const __m256 b = _mm256_broadcast_ss(ap[r] + kk);
                e[r][0] = _mm256_fmadd_ps(wv0, b, e[r][0]);
                e[r][1] = _mm256_fmadd_ps(wv1, b, e[r][1]);
            }
        }
        {
            const __m256 wv0 = _mm256_loadu_ps(w0 + (size_t) (kk + 1) * 8);
            const __m256 wv1 = _mm256_loadu_ps(w1 + (size_t) (kk + 1) * 8);
            #pragma GCC unroll 16
            for (int r = 0; r < RM; ++r) {
                const __m256 b = _mm256_broadcast_ss(ap[r] + kk + 1);
                o[r][0] = _mm256_fmadd_ps(wv0, b, o[r][0]);
                o[r][1] = _mm256_fmadd_ps(wv1, b, o[r][1]);
            }
        }
    }
    for (; kk < k; ++kk) {
        const __m256 wv0 = _mm256_loadu_ps(w0 + (size_t) kk * 8);
        const __m256 wv1 = _mm256_loadu_ps(w1 + (size_t) kk * 8);
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            const __m256 b = _mm256_broadcast_ss(ap[r] + kk);
            e[r][0] = _mm256_fmadd_ps(wv0, b, e[r][0]);
            e[r][1] = _mm256_fmadd_ps(wv1, b, e[r][1]);
        }
    }
    const bool add_epi = t_epi_add != 0 && F0 != nullptr;
    const long epi_delta = t_epi_delta;
    const bool mul_epi = t_epi_mul != 1.0f && F0 != nullptr;
    const __m256 vmul = _mm256_set1_ps(t_epi_mul);
    if (accum) {
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * cp0 = C0 + (size_t) r * (size_t) ldc;
            float * cp1 = C1 + (size_t) r * (size_t) ldc;
            float * dp0 = F0 ? F0 + (size_t) r * (size_t) ldF : cp0;
            float * dp1 = F1 ? F1 + (size_t) r * (size_t) ldF : cp1;
            __m256 res0 = _mm256_add_ps(e[r][0], o[r][0]);
            __m256 c0 = _mm256_loadu_ps(cp0);
            c0 = _mm256_add_ps(c0, res0);
            if (add_epi) {
                const float * oth0 = (const float *) ((const char *) dp0 + epi_delta);
                c0 = _mm256_add_ps(c0, _mm256_loadu_ps(oth0));
            }
            if (mul_epi) c0 = _mm256_mul_ps(c0, vmul);
            _mm256_storeu_ps(dp0, c0);
            __m256 res1 = _mm256_add_ps(e[r][1], o[r][1]);
            __m256 c1 = _mm256_loadu_ps(cp1);
            c1 = _mm256_add_ps(c1, res1);
            if (add_epi) {
                const float * oth1 = (const float *) ((const char *) dp1 + epi_delta);
                c1 = _mm256_add_ps(c1, _mm256_loadu_ps(oth1));
            }
            if (mul_epi) c1 = _mm256_mul_ps(c1, vmul);
            _mm256_storeu_ps(dp1, c1);
        }
    } else {
        const __m256 zero = _mm256_setzero_ps();
        #pragma GCC unroll 16
        for (int r = 0; r < RM; ++r) {
            float * dp0 = F0 ? F0 + (size_t) r * (size_t) ldF : C0 + (size_t) r * (size_t) ldc;
            float * dp1 = F1 ? F1 + (size_t) r * (size_t) ldF : C1 + (size_t) r * (size_t) ldc;
            __m256 res0 = _mm256_add_ps(e[r][0], o[r][0]);
            __m256 c0 = _mm256_add_ps(zero, res0);
            if (add_epi) {
                const float * oth0 = (const float *) ((const char *) dp0 + epi_delta);
                c0 = _mm256_add_ps(c0, _mm256_loadu_ps(oth0));
            }
            if (mul_epi) c0 = _mm256_mul_ps(c0, vmul);
            _mm256_storeu_ps(dp0, c0);
            __m256 res1 = _mm256_add_ps(e[r][1], o[r][1]);
            __m256 c1 = _mm256_add_ps(zero, res1);
            if (add_epi) {
                const float * oth1 = (const float *) ((const char *) dp1 + epi_delta);
                c1 = _mm256_add_ps(c1, _mm256_loadu_ps(oth1));
            }
            if (mul_epi) c1 = _mm256_mul_ps(c1, vmul);
            _mm256_storeu_ps(dp1, c1);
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

// Per-ablock row bounds for the 8-thread token layout: own T pieces occupy the
// 16 rows starting at h->rb[ab->ci], while all other rows use the S scheme.
// Splitting each S side into multiples of 6 plus a single remainder chunk keeps
// 6-row kernel tiles intact; when an ablock owns T rows its interval is one
// 16-row part (6+6+4). All ablocks get the same number of row parts so the group scheduler can keep a column panel on one thread.
static bool eb_a16_abi_bounds(const ws_header * h, int abi, int nparts, int * out) {
    const ablock_t * ab = &h->ablocks[abi];
    int chunks[32];
    int n = 0;
    auto add_side = [&](int len) {
        while (len > 24) { chunks[n++] = 24; len -= 24; }
        if (len > 0) chunks[n++] = len;
    };
    const bool own = ab->ci >= 0 && ab->ci < h->team_hint && ab->is == h->cb[ab->ci];
    if (own) {
        const int t0 = h->rb[ab->ci], t1 = h->rb[ab->ci + 1];
        if (t1 - t0 != 16) return false;
        add_side(t0);
        chunks[n++] = 16;
        add_side(128 - t1);
    } else {
        add_side(128);
    }
    if (n > nparts) return false;
    while (n < nparts) {
        int split = -1;
        for (int k = 0; k < n && split < 0; ++k) if (chunks[k] >= 24) split = k;
        for (int k = 0; k < n && split < 0; ++k)
            if (chunks[k] >= 12 && chunks[k] % 6 == 0) split = k;
        if (split < 0) return false;
        const int v = chunks[split];
        int a = (v / 2 / 6) * 6;
        if (a < 6) a = 6;
        if (v - a < 6) return false;
        for (int k = n; k > split + 1; --k) chunks[k] = chunks[k - 1];
        chunks[split] = a;
        chunks[split + 1] = v - a;
        ++n;
    }
    int acc = 0;
    out[0] = 0;
    for (int k = 0; k < nparts; ++k) {
        acc += chunks[k];
        out[k + 1] = acc;
    }
    return acc == 128;
}

static void eb_fill_uniform(ws_header * h) {
    h->uniform_ok = 0;
    h->uniform_ntasks = 0;
    h->panel_ok = 0;
    h->panel_rparts = 0;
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
                // rows of an 8-row kernel call are all S; a merged segment is valid because the arithmetic of a row only depends on tm.
                if (!segs.empty() && segs.back().abi == abi && segs.back().r0 + segs.back().rows == start &&
                    segs.back().tm == tm) {
                    segs.back().rows += rows;
                } else {
                    segs.push_back({ abi, start, rows, tm, 0, 0 });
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
        // More row parts let a core keep its activation rows in L2 while the same row part runs across the column blocks of a socket; matrices with few column blocks lose more weight locality than they gain.
        int rparts = h->nablocks >= 16 ? 4 : 2;
        int cparts = 4;
        bool special_all64 = false;
        if (h->nablocks <= 8 && h->token_m >= 96) {
            bool all64 = true;
            for (int abi = 0; abi < h->nablocks; ++abi) {
                if (h->ablocks[abi].width != 64) { all64 = false; break; }
            }
            if (all64) { rparts = 4; cparts = 2; special_all64 = true; }
        }
        if (!special_all64 && h->nablocks > 0) {
            // Keep about four 8-column blocks (32 columns) per panel task: this balances activation rereads, weight-slice cache pressure and task tail.
            const int mb0 = (int) (h->ablocks[0].width / 8);
            if (mb0 > 4 && (mb0 % 4) == 0) {
                const int cp = mb0 / 4;
                const bool a16_abi = h->token_m == 128 && h->team_hint == 8;
                const long rp_eff = a16_abi ? 7 :
                    ((h->token_m == 128 && (long) h->nablocks * (long) cp * 6 <= 1024) ? 6 : (long) rparts);
                if (cp <= 64 && (long) h->nablocks * (long) cp * rp_eff <= 1024) {
                    cparts = cp;
                }
            }
        }
        if (ok && rparts <= 64 && cparts <= 64) {
            int rbounds[65];
            int nrp;
            // For 128-token batches the default split uses six row parts aligned to 6-row kernel tiles: rows = 24,24,24,20,18,18 (only the fourth part carries the 2-token remainder and the last part is a full 18 rows). With 8 logical threads the OpenBLAS row pieces are 8 tokens wide and an owned column block has a 16-row T-scheme piece at rows h->rb[ab->ci]..h->rb[ab->ci]+16; per-ablock bounds then place that piece in its own
            // 16-row part (6+6+4) and split each S side into multiples of 6 plus one remainder chunk (7 parts per ablock), which leaves only the unavoidable 8 remainder rows per ablock. The group scheduler keeps each weight slice on one thread in both cases.
            const bool a16_abi = h->token_m == 128 && h->nablocks > 0 && cparts > 0 && h->team_hint == 8;
            const int need_rparts = a16_abi ? 7 : 6;
            const bool use_r6 = h->token_m == 128 && h->nablocks > 0 && cparts > 0 &&
                (long) h->nablocks * (long) cparts * need_rparts <= 1024;
            if (use_r6) {
                static const int bounds[7] = { 0, 24, 48, 72, 92, 110, 128 };
                if (a16_abi) {
                    nrp = partition_m(128, 7, rbounds);
                    rparts = 7;
                } else {
                    memcpy(rbounds, bounds, sizeof(bounds));
                    nrp = 6;
                    rparts = 6;
                }
            } else {
                nrp = partition_m(h->token_m, rparts, rbounds);
            }
            const int task_cap = 1024;
            for (int abi = 0; abi < h->nablocks && ok; ++abi) {
                if (h->panel_nsegs[abi] <= 0) { ok = false; break; }
                const ablock_t * ab = &h->ablocks[abi];
                const int mb = (int) (ab->width / 8);
                if (mb <= 0) { ok = false; break; }
                int ab_bounds[65];
                const int * ruse = rbounds;
                if (use_r6 && a16_abi) {
                    if (!eb_a16_abi_bounds(h, abi, rparts, ab_bounds)) { ok = false; break; }
                    ruse = ab_bounds;
                }
                int cbounds[65];
                const int ncp = partition_m(mb, cparts, cbounds);
                for (int j = 0; j < nrp; ++j) {
                    const int r0 = ruse[j], rows = ruse[j+1] - ruse[j];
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
        if (ok && !tasks.empty()) { panel_done = true; h->panel_rparts = (rparts < h->token_m ? rparts : h->token_m); }
        else { panel_done = false; h->panel_rparts = 0; tasks.clear(); }
    }
    if (panel_done) {
        h->panel_ok = 1;
    } else {
        bool slice_done = false;
        if (h->token_m > 256 && (h->team_hint == 8 || h->team_hint == 16) &&
            h->nablocks > 0 && h->npieces > 0 &&
            (long) h->nablocks * (long) h->npieces <= 1024) {
            // Large batches: split each (ablock, piece) task into row slices so the dynamic scheduler can balance remainder work and keep each socket's packed copy local. Slice starts are multiples of 12 rows, which match the 6+6 kernel-call pattern and never cut a group boundary. Pieces of at most 96 rows are left on the legacy segment path.
            const int base_tasks = h->nablocks * h->npieces;
            const int max_slices = 1024 / base_tasks;
            bool slice_ok = max_slices > 1;
            bool any_split = false;
            for (int pidx = 0; pidx < h->npieces; ++pidx) {
                if (h->pieces[pidx].width > 96) { any_split = true; break; }
            }
            if (!any_split) slice_ok = false;
            for (int abi = 0; abi < h->nablocks && slice_ok; ++abi) {
                for (int pidx = 0; pidx < h->npieces; ++pidx) {
                    const int w = h->pieces[pidx].width;
                    if (w <= 0) continue;
                    const int need = (w + 95) / 96;
                    const int ns = need < max_slices ? need : max_slices;
                    int target = (w + ns - 1) / ns;
                    target = ((target + 11) / 12) * 12;
                    if (target < 12) target = 12;
                    for (int off = 0; off < w; off += target) {
                        int rows = w - off;
                        if (rows > target) rows = target;
                        if (tasks.size() >= 1024) { slice_ok = false; break; }
                        tasks.push_back({ abi, h->pieces[pidx].start + off, rows,
                                          (uint64_t) (uint32_t) pidx, -1, 0 });
                    }
                    if (!slice_ok) break;
                }
            }
            if (slice_ok) slice_done = true;
            else tasks.clear();
        }
        if (!slice_done) {
        // Split long segments so the task list is fine-grained enough for load balancing:
        // about 36 rows per task balances the tail wait under background load while keeping the packed weight slice hot in L1/L2 across the 6-row tiles of a task.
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
    // Balance column blocks between the two NUMA sockets so each socket reads only its own half of the packed weight copies, halving the total DRAM weight traffic of a request.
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
        // Group tasks by row range inside each socket so the cores of one socket consume the same activation rows together (L2/L3 reuse) while each socket still reads its own packed weight copy.
        {
            auto cmp = [h](const eb_task_t & a, const eb_task_t & b) {
                if (h->panel_ok) {
                    if (a.abi != b.abi) return a.abi < b.abi;
                    if (a.b0 != b.b0) return a.b0 < b.b0;
                    return a.r0 < b.r0;
                }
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
        const float * A_ci, float * Cbase, int arow_idx, int crow_idx, bool accum, float * Fbase, long ldF) {
    const float * Arow = A_ci + (size_t) arow_idx * (size_t) lda;
    float * Crow = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb0 * 8;
    float * Frow = Fbase ? Fbase + (size_t) crow_idx * (size_t) ldF + (size_t) cb0 * 8 : nullptr;
    const WT * wp[6];
    for (int f = 0; f < fn; ++f) wp[f] = sa_ci + (size_t) (wb0 + f) * (size_t) eb_wstride(kc);
    if (NR == 6) {
        if (fn == 2) eb_fast_s_tile<6, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else eb_fast_s_tile<6, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else if (NR == 4) {
        if (fn == 2) eb_fast_s_tile<4, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else eb_fast_s_tile<4, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else if (NR == 2) {
        if (fn == 4) eb_fast_s_tile<2, 4, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else if (fn == 2) eb_fast_s_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else eb_fast_s_tile<2, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else {
        if (fn == 6) eb_fast_s_tile<1, 6, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else if (fn == 2) eb_fast_s_tile<1, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else eb_fast_s_tile<1, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    }
}

template <int NR, typename WT>
static inline __attribute__((always_inline)) void eb_run_t_col(const WT * sa_ci, int wb0, int cb0, int fn, int kc, long lda, long ldcC,
        const float * A_ci, float * Cbase, int arow_idx, int crow_idx, bool accum, float * Fbase, long ldF) {
    const float * Arow = A_ci + (size_t) arow_idx * (size_t) lda;
    float * Crow = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb0 * 8;
    float * Frow = Fbase ? Fbase + (size_t) crow_idx * (size_t) ldF + (size_t) cb0 * 8 : nullptr;
    const WT * wp[3];
    for (int f = 0; f < fn; ++f) wp[f] = sa_ci + (size_t) (wb0 + f) * (size_t) eb_wstride(kc);
    if (NR == 6) {
        if (fn == 2) {
            eb_fast_t_tile<3, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
            eb_fast_t_tile<3, 2, WT>(wp, Arow + 3 * lda, lda, kc, Crow + 3 * ldcC, ldcC, accum, Frow ? Frow + 3 * ldF : nullptr, ldF);
        } else eb_fast_t_tile<6, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else if (NR == 4) {
        if (fn == 3) {
            eb_fast_t_tile<2, 3, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
            eb_fast_t_tile<2, 3, WT>(wp, Arow + 2 * lda, lda, kc, Crow + 2 * ldcC, ldcC, accum, Frow ? Frow + 2 * ldF : nullptr, ldF);
        } else if (fn == 2) {
            eb_fast_t_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
            eb_fast_t_tile<2, 2, WT>(wp, Arow + 2 * lda, lda, kc, Crow + 2 * ldcC, ldcC, accum, Frow ? Frow + 2 * ldF : nullptr, ldF);
        } else eb_fast_t_tile<4, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else if (NR == 2) {
        if (fn == 3) eb_fast_t_tile<2, 3, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else if (fn == 2) eb_fast_t_tile<2, 2, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
        else eb_fast_t_tile<2, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    } else {
        eb_fast_t_tile<1, 1, WT>(wp, Arow, lda, kc, Crow, ldcC, accum, Frow, ldF);
    }
}

template <int NR, typename WT>
static inline __attribute__((always_inline)) void eb_run_t_pair(const WT * sa_ci, int wb0, int wb1, int cb0, int cb1, int kc,
        long lda, long ldcC, const float * A_ci, float * Cbase, int arow_idx, int crow_idx, bool accum, float * Fbase, long ldF) {
    static_assert(NR == 6, "paired T blocks are only used for 6-row groups");
    const float * Arow = A_ci + (size_t) arow_idx * (size_t) lda;
    float * C0 = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb0 * 8;
    float * C1 = Cbase + (size_t) crow_idx * (size_t) ldcC + (size_t) cb1 * 8;
    float * F0 = Fbase ? Fbase + (size_t) crow_idx * (size_t) ldF + (size_t) cb0 * 8 : nullptr;
    float * F1 = Fbase ? Fbase + (size_t) crow_idx * (size_t) ldF + (size_t) cb1 * 8 : nullptr;
    const WT * w0 = sa_ci + (size_t) wb0 * (size_t) eb_wstride(kc);
    const WT * w1 = sa_ci + (size_t) wb1 * (size_t) eb_wstride(kc);
    eb_fast_t_tile2<3, WT>(w0, w1, Arow, lda, kc, C0, C1, ldcC, accum, F0, F1, ldF);
    eb_fast_t_tile2<3, WT>(w0, w1, Arow + 3 * lda, lda, kc, C0 + 3 * ldcC, C1 + 3 * ldcC, ldcC, accum,
                           F0 ? F0 + 3 * ldF : nullptr, F1 ? F1 + 3 * ldF : nullptr, ldF);
}

template <int NR, typename WT>
__attribute__((aligned(4096)))
static void eb_run_class(const WT * sa_ci, uint64_t tm, const std::vector<eb_row_group> & groups, int rb_start, int rb_end,
        int mb, int kc, long lda, long ldcC, const float * A_ci, float * Cbase, int a_off, int c_off, bool accum,
        int bit_off, int cb_off, float * Fbase, long ldF) {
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
    if (NR == 6) {
        int tlist[64];
        int nt = 0;
        for (int bb = 0; bb < mb; ++bb) {
            if (((tm >> (bit_off + bb)) & 1ULL) != 0) {
                if (nt < 64) tlist[nt++] = bb;
            }
        }
        for (int pi = 0; pi < nt; pi += 2) {
            for (int ti = 0; ti < ntiles; ++ti) {
                const int arow = tiles[ti] - a_off;
                const int crow = tiles[ti] - c_off;
                if (pi + 1 < nt) {
                    eb_run_t_pair<6, WT>(sa_ci, tlist[pi], tlist[pi + 1], cb_off + tlist[pi], cb_off + tlist[pi + 1],
                                         kc, lda, ldcC, A_ci, Cbase, arow, crow, accum, Fbase, ldF);
                } else {
                    eb_run_t_col<6, WT>(sa_ci, tlist[pi], cb_off + tlist[pi], 1, kc, lda, ldcC, A_ci, Cbase, arow, crow,
                                        accum, Fbase, ldF);
                }
            }
        }
        int b = 0;
        while (b < mb) {
            while (b < mb && (((tm >> (bit_off + b)) & 1ULL) != 0)) ++b;
            int len = 0;
            while (b + len < mb && (((tm >> (bit_off + b + len)) & 1ULL) == 0)) ++len;
            if (len <= 0) break;
            for (int b0 = b; b0 < b + len; ) {
                const int rem = (b + len) - b0;
                const int fn = rem >= 2 ? 2 : 1;
                for (int ti = 0; ti < ntiles; ++ti) {
                    const int arow = tiles[ti] - a_off;
                    const int crow = tiles[ti] - c_off;
                    eb_run_s_col<6, WT>(sa_ci, b0, cb_off + b0, fn, kc, lda, ldcC, A_ci, Cbase, arow, crow, accum, Fbase, ldF);
                }
                b0 += fn;
            }
            b += len;
        }
        return;
    }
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
            if (isT && NR == 4) { fn = rem == 4 ? 2 : (rem >= 3 ? 3 : (rem == 2 ? 2 : 1)); }
            if (isT && NR == 2) { fn = rem >= 3 ? 3 : (rem == 2 ? 2 : 1); }
            for (int ti = 0; ti < ntiles; ++ti) {
                const int arow = tiles[ti] - a_off;
                const int crow = tiles[ti] - c_off;
                if (isT) eb_run_t_col<NR, WT>(sa_ci, b0, cb_off + b0, fn, kc, lda, ldcC, A_ci, Cbase, arow, crow, accum, Fbase, ldF);
                else     eb_run_s_col<NR, WT>(sa_ci, b0, cb_off + b0, fn, kc, lda, ldcC, A_ci, Cbase, arow, crow, accum, Fbase, ldF);
            }
            b0 += fn;
        }
        b += len;
    }
}

template <typename WT>
static void eb_dispatch_class(const WT * sa_ci, uint64_t tm, const std::vector<eb_row_group> & groups, int rb_start, int rb_end,
        int mb, int kc, long lda, long ldcC, const float * A_ci, float * Cbase, int a_off, int c_off, int nr, bool accum,
        int bit_off = 0, int cb_off = 0, float * Fbase = nullptr, long ldF = 0) {
    switch (nr) {
        case 6: eb_run_class<6, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off, Fbase, ldF); break;
        case 4: eb_run_class<4, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off, Fbase, ldF); break;
        case 2: eb_run_class<2, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off, Fbase, ldF); break;
        default: eb_run_class<1, WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, ldcC, A_ci, Cbase, a_off, c_off, accum, bit_off, cb_off, Fbase, ldF); break;
    }
}

static inline void eb_glu_store_row(const ws_header * h, long row, long col, int n,
        const float * uprow, long N) {
    if (h->gelu_active) {
        float * out = h->gelu_out + (size_t) row * (size_t) N + (size_t) col;
        ggml_cpu_gelu_row_f32(n, out, uprow);
        if (h->gelu_gate) {
            const float * g = h->gelu_gate + (size_t) row * (size_t) N + (size_t) col;
            int i = 0;
#if defined(__AVX2__)
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), _mm256_loadu_ps(g + i)));
            }
#endif
            for (; i < n; ++i) out[i] = out[i] * g[i];
        }
        return;
    }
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

// Generalized short-batch task: rows [row_start,row_start+row_count) across all panels of one ablock, grouping rows by their original tmask.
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
    const long lda = (long) K;
    const long col = ab->is + (long) b0 * 8;
    const bool add_direct = h->add_active && h->add_direct;
    const bool scale_direct = h->scale_active && !h->add_active && !h->glu_active && !h->gelu_active;
    const bool fuse_out = !(h->glu_active || h->add_active || h->gelu_active || h->scale_active);
    const bool direct_out = fuse_out || add_direct || scale_direct;
    float * const out_base = add_direct ? h->add_out : (scale_direct ? h->scale_out : C);
    float * const Fbase = direct_out ? out_base + (size_t) row_start * (size_t) N + (size_t) col : nullptr;
    long pad_off = 0;
    for (int cidx = 0; cidx < h->nchunks; ++cidx) {
        const int kc = (int) h->chunk_l[cidx];
        const long ls = h->chunk_pl[cidx];
        const long wstride = eb_wstride(kc);
        const WT * sa = packed_w + (size_t) ls * (size_t) N + (size_t) pad_off * (size_t) (N / 8)
                         + (size_t) (ab->prefix_cols / 8) * (size_t) wstride + (size_t) b0 * (size_t) wstride;
        pad_off += eb_chunk_pad(kc);
        const float * A_ci = A_src + (size_t) row_start * (size_t) lda + (size_t) ls;
        float * const Fcur = (direct_out && cidx == h->nchunks - 1) ? Fbase : nullptr;
        for (int qi = 0; qi < nuniq; ++qi) {
            const uint64_t tm = uniq[qi];
            for (int nr : { 6, 4, 2, 1 }) {
                if (!(has_nr & (1u << nr))) continue;
                eb_dispatch_class<WT>(sa, tm, groups, 0, (int) groups.size(), nb, kc, lda, subw,
                                  A_ci, t_cscratch.data(), 0, 0, nr, cidx > 0, 0, 0, Fcur, N);
            }
        }
    }
    if (direct_out) return;
    if (h->glu_active) {
        ggml_cpu_glu_rows_f32(h->glu_op, h->glu_swapped, row_count, subw,
            h->glu_out + (size_t) row_start * (size_t) N + (size_t) col, N,
            t_cscratch.data(), subw,
            h->glu_gate + (size_t) row_start * (size_t) N + (size_t) col, N, h->glu_x_current);
        return;
    }
    if (h->gelu_active) {
        ggml_cpu_gelu_rows_f32(row_count, subw,
            h->gelu_out + (size_t) row_start * (size_t) N + (size_t) col, N,
            t_cscratch.data(), subw,
            h->gelu_gate ? h->gelu_gate + (size_t) row_start * (size_t) N + (size_t) col : nullptr, N);
        return;
    }
    for (int r = 0; r < row_count; ++r) {
        eb_glu_store_row(h, row_start + r, col, subw, t_cscratch.data() + (size_t) r * (size_t) subw, N);
    }
}

// Fused gate/up panel task: computes the same output tile for the two matrices that feed a GLU epilogue using half-width column panels, then applies GLU directly on the two resident scratch tiles (the intermediate gate tensor is never written).
static void eb_run_panel_task_pair_glu(const ws_header * h, const ws_header * h1, int abi,
        int row_start, int row_count, int b0, int nb, long N, long K,
        const float * A_src, const float * packed0, const float * packed1) {
    const ablock_t * ab = &h->ablocks[abi];
    const int row_end = row_start + row_count;
    const int subw = nb * 8;
    const uint64_t mask = nb >= 64 ? ~0ULL : ((1ULL << nb) - 1ULL);
    static thread_local std::vector<eb_row_group> groups;
    static thread_local std::vector<float> t_cscratch0, t_cscratch1;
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
    t_cscratch0.resize((size_t) row_count * (size_t) subw);
    t_cscratch1.resize((size_t) row_count * (size_t) subw);
    const long lda = (long) K;
    const long col = ab->is + (long) b0 * 8;
    long pad_off = 0;
    for (int cidx = 0; cidx < h->nchunks; ++cidx) {
        const int kc = (int) h->chunk_l[cidx];
        const long ls = h->chunk_pl[cidx];
        const long wstride = eb_wstride(kc);
        const size_t slice_off = (size_t) ls * (size_t) N + (size_t) pad_off * (size_t) (N / 8)
                               + (size_t) (ab->prefix_cols / 8) * (size_t) wstride + (size_t) b0 * (size_t) wstride;
        pad_off += eb_chunk_pad(kc);
        const float * sa0 = packed0 + slice_off;
        const float * sa1 = packed1 + slice_off;
        const float * A_ci = A_src + (size_t) row_start * (size_t) lda + (size_t) ls;
        for (int qi = 0; qi < nuniq; ++qi) {
            const uint64_t tm = uniq[qi];
            for (int nr : { 6, 4, 2, 1 }) {
                if (!(has_nr & (1u << nr))) continue;
                eb_dispatch_class<float>(sa0, tm, groups, 0, (int) groups.size(), nb, kc, lda, subw,
                                  A_ci, t_cscratch0.data(), 0, 0, nr, cidx > 0, 0, 0, nullptr, 0);
                eb_dispatch_class<float>(sa1, tm, groups, 0, (int) groups.size(), nb, kc, lda, subw,
                                  A_ci, t_cscratch1.data(), 0, 0, nr, cidx > 0, 0, 0, nullptr, 0);
            }
        }
    }
    ggml_cpu_glu_rows_f32(h1->glu_op, h1->glu_swapped, row_count, subw,
        h1->glu_out + (size_t) row_start * (size_t) N + (size_t) col, N,
        t_cscratch1.data(), subw,
        t_cscratch0.data(), subw, h1->glu_x_current);
}

// Uniform-tmask executor: when every row of an ablock uses the same S/T scheme, rows from all original OpenBLAS pieces can be processed together, which removes the per-piece weight reload (important for short token counts).
template <typename WT>
static void eb_run_uniform_task(const ws_header * h, int abi, int row_start, int row_count, uint64_t tm,
        long N, long K, const float * A_src, float * C, const WT * packed_w) {
    static constexpr int ROWBLOCK_ROWS = 96;
    const ablock_t * ab = &h->ablocks[abi];
    const int m = (int) ab->width;
    const int mb = m / 8;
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
        const long lda = (long) K;
        const bool add_direct = h->add_active && h->add_direct;
        const bool scale_direct = h->scale_active && !h->add_active && !h->glu_active && !h->gelu_active;
        const bool fuse_out = !(h->glu_active || h->add_active || h->gelu_active || h->scale_active);
        const bool direct_out = fuse_out || add_direct || scale_direct;
        float * const out_base = add_direct ? h->add_out : (scale_direct ? h->scale_out : C);
        float * const Fbase = direct_out ? out_base + (size_t) (row_start + rstart) * (size_t) N + (size_t) ab->is : nullptr;
        long pad_off = 0;
        for (int cidx = 0; cidx < h->nchunks; ++cidx) {
            const int kc = (int) h->chunk_l[cidx];
            const long ls = h->chunk_pl[cidx];
            const long wstride = eb_wstride(kc);
            const WT * sa_ci = packed_w + (size_t) ls * (size_t) N + (size_t) pad_off * (size_t) (N / 8)
                               + (size_t) (ab->prefix_cols / 8) * (size_t) wstride;
            pad_off += eb_chunk_pad(kc);
            const float * A_ci = A_src + (size_t) (row_start + rstart) * (size_t) lda + (size_t) ls;
            float * const Fcur = (direct_out && cidx == h->nchunks - 1) ? Fbase : nullptr;
            for (int nr : { 6, 4, 2, 1 }) {
                eb_dispatch_class<WT>(sa_ci, tm, groups, rb_start, rb_end, mb, kc, lda, m, A_ci,
                                  t_cscratch.data(), rstart, rstart, nr, cidx > 0, 0, 0, Fcur, N);
            }
        }
        if (direct_out) continue;
        if (h->glu_active) {
            ggml_cpu_glu_rows_f32(h->glu_op, h->glu_swapped, nrows, m,
                h->glu_out + (size_t) (row_start + rstart) * (size_t) N + (size_t) ab->is, N,
                t_cscratch.data(), m,
                h->glu_gate + (size_t) (row_start + rstart) * (size_t) N + (size_t) ab->is, N, h->glu_x_current);
            continue;
        }
        if (h->gelu_active) {
            ggml_cpu_gelu_rows_f32(nrows, m,
                h->gelu_out + (size_t) (row_start + rstart) * (size_t) N + (size_t) ab->is, N,
                t_cscratch.data(), m,
                h->gelu_gate ? h->gelu_gate + (size_t) (row_start + rstart) * (size_t) N + (size_t) ab->is : nullptr, N);
            continue;
        }
        for (int rr = 0; rr < nrows; ++rr) {
            eb_glu_store_row(h, row_start + rstart + rr, ab->is, m,
                             t_cscratch.data() + (size_t) rr * (size_t) m, N);
        }
    }
}

// One task: one (ablock, row piece) output tile for the chunks [g0, g1).
template <typename WT>
static void eb_run_task(const ws_header * h, int abi, int pci, bool own, long K, long N,
        const float * A_src, float * C, const WT * packed_w, int slice_start = 0, int slice_rows = 0) {
    static constexpr int ROWBLOCK_ROWS = 96;
    const ablock_t * ab = &h->ablocks[abi];
    const piece_t * pc = &h->pieces[pci];
    const int m = (int) ab->width;
    const int mb = m / 8;
    static thread_local std::vector<eb_row_group> groups;
    groups.clear();
    eb_build_task_rows((long) m, pc->width, own, groups);
    int row_base = pc->start;
    if (slice_rows > 0 && (slice_start > 0 || slice_rows < pc->width)) {
        static thread_local std::vector<eb_row_group> filtered;
        filtered.clear();
        filtered.reserve(groups.size() + 4);
        const int s0 = slice_start;
        const int s1 = slice_start + slice_rows;
        for (const auto & g0 : groups) {
            const int gs = g0.r0, ge = g0.r0 + g0.nr;
            const int a = gs > s0 ? gs : s0;
            const int b = ge < s1 ? ge : s1;
            if (b <= a) continue;
            int rel = a - s0, left = b - a;
            const uint64_t tm = g0.tmask;
            while (left >= 6) { filtered.push_back({ rel, 6, tm }); rel += 6; left -= 6; }
            if (left > 3) { filtered.push_back({ rel, 4, tm }); rel += 4; left -= 4; }
            if (left > 1) { filtered.push_back({ rel, 2, tm }); rel += 2; left -= 2; }
            if (left > 0) { filtered.push_back({ rel, 1, tm }); rel += 1; left -= 1; }
        }
        groups.swap(filtered);
        row_base += s0;
    }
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
        const long lda = (long) K;
        const bool add_direct = h->add_active && h->add_direct;
        const bool scale_direct = h->scale_active && !h->add_active && !h->glu_active && !h->gelu_active;
        const bool fuse_out = !(h->glu_active || h->add_active || h->gelu_active || h->scale_active);
        const bool direct_out = fuse_out || add_direct || scale_direct;
        float * const out_base = add_direct ? h->add_out : (scale_direct ? h->scale_out : C);
        float * const Fbase = direct_out ? out_base + (size_t) (row_base + rstart) * (size_t) N + (size_t) ab->is : nullptr;
        long pad_off = 0;
        for (int cidx = 0; cidx < h->nchunks; ++cidx) {
            const int kc = (int) h->chunk_l[cidx];
            const long ls = h->chunk_pl[cidx];
            const long wstride = eb_wstride(kc);
            const WT * sa_ci = packed_w + (size_t) ls * (size_t) N + (size_t) pad_off * (size_t) (N / 8)
                               + (size_t) (ab->prefix_cols / 8) * (size_t) wstride;
            pad_off += eb_chunk_pad(kc);
            const float * A_ci = A_src + (size_t) (row_base + rstart) * (size_t) lda + (size_t) ls;
            float * const Fcur = (direct_out && cidx == h->nchunks - 1) ? Fbase : nullptr;
            for (int q = 0; q < nk; ++q) {
                eb_dispatch_class<WT>(sa_ci, keys_tm[q], groups, rb_start, rb_end, mb, kc, lda, m, A_ci,
                                  t_cscratch.data(), rstart, rstart, keys_nr[q], cidx > 0, 0, 0, Fcur, N);
            }
        }
        if (direct_out) continue;
        if (h->glu_active) {
            ggml_cpu_glu_rows_f32(h->glu_op, h->glu_swapped, nrows, m,
                h->glu_out + (size_t) (row_base + rstart) * (size_t) N + (size_t) ab->is, N,
                t_cscratch.data(), m,
                h->glu_gate + (size_t) (row_base + rstart) * (size_t) N + (size_t) ab->is, N, h->glu_x_current);
            continue;
        }
        if (h->gelu_active) {
            ggml_cpu_gelu_rows_f32(nrows, m,
                h->gelu_out + (size_t) (row_base + rstart) * (size_t) N + (size_t) ab->is, N,
                t_cscratch.data(), m,
                h->gelu_gate ? h->gelu_gate + (size_t) (row_base + rstart) * (size_t) N + (size_t) ab->is : nullptr, N);
            continue;
        }
        for (int r = 0; r < nrows; ++r) {
            eb_glu_store_row(h, row_base + rstart + r, ab->is, m,
                             t_cscratch.data() + (size_t) r * (size_t) m, N);
        }
    }
}

static bool eb_pair_compatible(const ws_header * a, const ws_header * b) {
    if (!a->supported || !b->supported || !a->custom_ok || !b->custom_ok || !a->panel_ok || !b->panel_ok ||
        !a->uniform_ok || !b->uniform_ok) return false;
    if (a->token_m != b->token_m || a->nablocks != b->nablocks || a->nchunks != b->nchunks ||
        a->uniform_ntasks != b->uniform_ntasks || a->panel_rparts != b->panel_rparts ||
        a->tasks_s0 != b->tasks_s0) return false;
    if (a->n_w_copies != b->n_w_copies) return false;
    if (memcmp(a->chunk_l, b->chunk_l, sizeof(long) * (size_t) a->nchunks) != 0) return false;
    if (memcmp(a->chunk_pl, b->chunk_pl, sizeof(long) * (size_t) a->nchunks) != 0) return false;
    for (int i = 0; i < a->nablocks; ++i) {
        if (a->ablocks[i].ci != b->ablocks[i].ci || a->ablocks[i].is != b->ablocks[i].is ||
            a->ablocks[i].width != b->ablocks[i].width || a->ablocks[i].prefix_cols != b->ablocks[i].prefix_cols) return false;
    }
    for (int i = 0; i < a->nablocks; ++i) {
        if (a->panel_nsegs[i] != b->panel_nsegs[i]) return false;
        if (memcmp(a->panel_segs[i], b->panel_segs[i], sizeof(eb_seg_t) * (size_t) a->panel_nsegs[i]) != 0) return false;
    }
    return true;
}

static pair_plan_t * eb_get_pair_plan(ws_header * h, int M, int N, int K, int logical, int team) {
    const int R = h->panel_rparts;
    if (!h->panel_ok || !h->uniform_ok || !h->custom_ok || R <= 0) return nullptr;
    const int nt = h->uniform_ntasks;
    if (nt <= 0 || (nt % R) != 0 || (h->tasks_s0 % R) != 0 || ((nt - h->tasks_s0) % R) != 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_pair_plan_mutex);
    for (const auto & up : g_pair_plans) {
        const pair_plan_t * e = up.get();
        if (e->M == M && e->N == N && e->K == K && e->logical == logical && e->team == team &&
            e->rparts == R && (int) e->tasks.size() == nt * 2 && e->tasks_s0 == h->tasks_s0 * 2) {
            return const_cast<pair_plan_t *>(e);
        }
    }
    const int G2 = (nt * 2) / R;
    if (G2 > 1024) return nullptr;
    auto pp = std::make_unique<pair_plan_t>();
    pp->M = M; pp->N = N; pp->K = K; pp->logical = logical; pp->team = team;
    pp->rparts = R;
    pp->tasks.reserve((size_t) nt * 2);
    const int halves[2][2] = { { 0, h->tasks_s0 }, { h->tasks_s0, nt } };
    for (int hf = 0; hf < 2; ++hf) {
        const int base = halves[hf][0];
        const int len = halves[hf][1] - base;
        for (int off = 0; off < len; off += R) {
            if (off + R > len) return nullptr;
            const eb_task_t & t0 = h->uniform_tasks[base + off];
            if (t0.nb != 4) return nullptr;
            for (int j = 0; j < R; ++j) {
                const eb_task_t & t = h->uniform_tasks[base + off + j];
                if (t.abi != t0.abi || t.b0 != t0.b0 || t.nb != 4) return nullptr;
            }
            for (int half = 0; half < 2; ++half) {
                for (int j = 0; j < R; ++j) {
                    eb_task_t t = h->uniform_tasks[base + off + j];
                    t.b0 += half * 2;
                    t.nb = 2;
                    pp->tasks.push_back(t);
                }
            }
        }
    }
    pp->tasks_s0 = h->tasks_s0 * 2;
    g_pair_plans.push_back(std::move(pp));
    return g_pair_plans.back().get();
}

template <typename WT>
void run_driver_custom(ws_header * h, const ggml_compute_params * params, int M, int N, int K,
                float * A, float * C, const WT * packed_w, float * bbuf,
                float * act_packed, bool full_layout, bool prepacked) {
    (void) M; (void) params; (void) bbuf; (void) act_packed; (void) full_layout; (void) prepacked;
    t_epi_add = h->add_direct;
    t_epi_delta = h->add_delta;
    t_epi_mul = h->scale_active ? h->scale_factor : 1.0f;
    const int nablocks = h->nablocks;
    const int npieces = h->npieces;
    int * comp_ctr = (int *) &h->comp_ctr;
    const int comp_tasks = h->uniform_ok ? h->uniform_ntasks : nablocks * npieces;
    int task = 0;
    const bool use_group_sched = h->uniform_ok && h->panel_ok && h->panel_rparts > 0 && params->nth > 1 &&
                                 (h->uniform_ntasks % h->panel_rparts) == 0;
    auto run_uniform_task = [&](const eb_task_t & ut) {
        if (ut.nb > 0) {
            eb_run_panel_task(h, ut.abi, ut.r0, ut.rows, ut.b0, ut.nb, N, K, A, C, packed_w);
        } else if (ut.b0 < 0) {
            const int pidx = (int) ut.tm;
            const piece_t * pc = &h->pieces[pidx];
            const ablock_t * ab = &h->ablocks[ut.abi];
            const bool own = (pc->region == ab->ci && ab->is == h->cb[ab->ci]);
            eb_run_task(h, ut.abi, pidx, own, K, N, A, C, packed_w, ut.r0 - pc->start, ut.rows);
        } else {
            eb_run_uniform_task(h, ut.abi, ut.r0, ut.rows, ut.tm, N, K, A, C, packed_w);
        }
    };
    auto run_half_groups = [&](int half, int base_task, int n_tasks) {
        if (n_tasks <= 0) return;
        const int R = h->panel_rparts;
        const int G = n_tasks / R;
        const int gbase = base_task / R;
        for (;;) {
            const int g = __atomic_fetch_add(&h->grp_ctr[half], 1, __ATOMIC_RELAXED);
            if (g >= G) break;
            const int gi = gbase + g;
            const int base = base_task + g * R;
            for (;;) {
                const int j = __atomic_fetch_add(&h->grp_next[gi], 1, __ATOMIC_RELAXED);
                if (j >= R) break;
                run_uniform_task(h->uniform_tasks[base + j]);
            }
        }
        for (int g = 0; g < G; ++g) {
            const int gi = gbase + g;
            if (__atomic_load_n(&h->grp_next[gi], __ATOMIC_RELAXED) >= R) continue;
            const int base = base_task + g * R;
            for (;;) {
                const int j = __atomic_fetch_add(&h->grp_next[gi], 1, __ATOMIC_RELAXED);
                if (j >= R) break;
                run_uniform_task(h->uniform_tasks[base + j]);
            }
        }
    };
    if (use_group_sched && h->n_w_copies == 2 && h->tasks_s0 > 0 && h->tasks_s0 < h->uniform_ntasks) {
        const int n0 = h->tasks_s0;
        const int n1 = h->uniform_ntasks - h->tasks_s0;
        const bool s1 = current_numa_node() == 1;
        const int own_half = s1 ? 1 : 0;
        const int oth_half = 1 - own_half;
        run_half_groups(own_half, own_half == 0 ? 0 : n0, own_half == 0 ? n0 : n1);
        run_half_groups(oth_half, oth_half == 0 ? 0 : n0, oth_half == 0 ? n0 : n1);
        return;
    }
    if (use_group_sched) {
        run_half_groups(0, 0, h->uniform_ntasks);
        return;
    }
    if (h->uniform_ok && h->n_w_copies == 2 && h->tasks_s0 > 0 && h->tasks_s0 < h->uniform_ntasks) {
        // The task list is split into the two sockets' halves so each socket reads only its own half of the packed weight copies. Prefer the own half, but drain the other half as well: a team whose threads all run on one socket (CPU affinity/cpuset) or that woke up on one socket before the others arrived must still finish every task. Both packed copies hold the same weights, so cross-socket work only costs some locality.
        const int n0 = h->tasks_s0;
        const int n1 = h->uniform_ntasks - h->tasks_s0;
        const bool s1 = current_numa_node() == 1;
        const int bases[2] = { s1 ? n0 : 0, s1 ? 0 : n0 };
        const int ends[2]  = { s1 ? n1 : n0, s1 ? n0 : n1 };
        int * const ctrs[2] = { s1 ? &h->comp_ctr_s1 : comp_ctr, s1 ? comp_ctr : &h->comp_ctr_s1 };
        for (int pass = 0; pass < 2; ++pass) {
            while (next_task(ctrs[pass], ends[pass], task)) {
                run_uniform_task(h->uniform_tasks[bases[pass] + task]);
            }
        }
        return;
    }
    while (next_task(comp_ctr, comp_tasks, task)) {
        if (h->uniform_ok) {
            run_uniform_task(h->uniform_tasks[task]);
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

static void run_driver_pair_glu(ws_header * h, const ws_header * h1, const ggml_compute_params * params,
        int M, int N, int K, const float * A, const float * pw0, const float * pw1, const pair_plan_t * pp) {
    (void) params; (void) M; (void) K;
    const int R = h->panel_rparts;
    const int pnt = (int) pp->tasks.size();
    const int ts0 = pp->tasks_s0;
    auto run_task = [&](const eb_task_t & ut) {
        eb_run_panel_task_pair_glu(h, h1, ut.abi, ut.r0, ut.rows, ut.b0, ut.nb, N, K, A, pw0, pw1);
    };
    auto run_half = [&](int half, int base_task, int n_tasks) {
        if (n_tasks <= 0) return;
        const int G = n_tasks / R;
        for (;;) {
            const int g = __atomic_fetch_add(&h->grp_ctr[half], 1, __ATOMIC_RELAXED);
            if (g >= G) break;
            const int base = base_task + g * R;
            for (;;) {
                const int j = __atomic_fetch_add(&h->grp_next[base / R], 1, __ATOMIC_RELAXED);
                if (j >= R) break;
                run_task(pp->tasks[base + j]);
            }
        }
        for (int g = 0; g < G; ++g) {
            const int gi = (base_task / R) + g;
            if (__atomic_load_n(&h->grp_next[gi], __ATOMIC_RELAXED) >= R) continue;
            const int base = base_task + g * R;
            for (;;) {
                const int j = __atomic_fetch_add(&h->grp_next[gi], 1, __ATOMIC_RELAXED);
                if (j >= R) break;
                run_task(pp->tasks[base + j]);
            }
        }
    };
    if (h->n_w_copies == 2 && ts0 > 0 && ts0 < pnt) {
        const int n0 = ts0;
        const int n1 = pnt - ts0;
        const bool s1 = current_numa_node() == 1;
        const int own_half = s1 ? 1 : 0;
        const int oth_half = 1 - own_half;
        run_half(own_half, own_half == 0 ? 0 : n0, own_half == 0 ? n0 : n1);
        run_half(oth_half, oth_half == 0 ? 0 : n0, oth_half == 0 ? n0 : n1);
        return;
    }
    run_half(0, 0, pnt);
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
static inline size_t eb_packed_floats(const ws_header * h, long N, long K) {
    size_t extra = 0;
    if (h->custom_ok && (N & 7) == 0) {
        for (int i = 0; i < h->nchunks; ++i) extra += (size_t) eb_chunk_pad(h->chunk_l[i]);
        extra *= (size_t) (N / 8);
    }
    return (size_t) N * (size_t) K + extra;
}

void pack_weight_tasks(ws_header * h, float * w, float * pbuf, float * pbuf2, int N, int K) {
    const int total_tasks = h->nchunks * h->nablocks;
    const bool pad = h->custom_ok && (N & 7) == 0;
    int task;
    while (next_task(&h->wpack_ctr, total_tasks, task)) {
        const int ci = task / h->nablocks;
        const int abi = task - ci * h->nablocks;
        const long min_l = h->chunk_l[ci];
        const long ls = h->chunk_pl[ci];
        const ablock_t * ab = &h->ablocks[abi];
        if (!pad) {
            const size_t dst_off = (size_t) ls * (size_t) N + (size_t) min_l * (size_t) ab->prefix_cols;
            float * src = w + (size_t) ls + (size_t) ab->is * (size_t) K;
            g_lib.incopy(min_l, ab->width, src, K, pbuf + dst_off);
            if (pbuf2) {
                g_lib.incopy(min_l, ab->width, src, K, pbuf2 + dst_off);
            }
        } else {
            long pad_off = 0;
            for (int i = 0; i < ci; ++i) pad_off += eb_chunk_pad(h->chunk_l[i]);
            const long wstride = eb_wstride(min_l);
            const size_t base = (size_t) ls * (size_t) N + (size_t) pad_off * (size_t) (N / 8)
                              + (size_t) (ab->prefix_cols / 8) * (size_t) wstride;
            const int nblk = (int) (ab->width / 8);
            for (int b = 0; b < nblk; ++b) {
                float * src = w + (size_t) ls + (size_t) (ab->is + (long) b * 8) * (size_t) K;
                const size_t dst_off = base + (size_t) b * (size_t) wstride;
                g_lib.incopy(min_l, 8, src, K, pbuf + dst_off);
                if (pbuf2) {
                    g_lib.incopy(min_l, 8, src, K, pbuf2 + dst_off);
                }
            }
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
    // 128 tokens additionally exercises the uniform-row custom executor used by real short-sequence batches;
    // 64x768x128 is the mean-pooling projection shape that runs the transient-weight path in Gemma.
    struct verify_shape { int M, N, K; };
    const verify_shape shapes[] = {
        { 20 * nt + 1, 1024, 1024 },
        { 128,         1024, 1024 },
        { 64,           768,  128 },
    };

    std::vector<unsigned char> hmem(sizeof(ws_header));
    ws_header * h = (ws_header *) hmem.data();

    // the replica is not used when the comparison cannot be made
    auto give_up = [nt]() -> long {
        GGML_LOG_WARN("exact_blas: cannot compare the replicated OpenBLAS sgemm driver with cblas_sgemm for %d threads, using cblas_sgemm\n", nt);
        return -1;
    };

    long total_differ = 0;
    double total_ms = 0.0;
    for (int si = 0; si < (int) (sizeof(shapes) / sizeof(shapes[0])); ++si) {
        const int M = shapes[si].M;
        const int N = shapes[si].N;
        const int K = shapes[si].K;
        const int nchunks = fill_chunks(K, h->chunk_l, h->chunk_pl);
        if (nchunks <= 0) return give_up();
        h->nchunks = nchunks;
        if (!prepare_driver(h, M, N, nt, nt)) return give_up();

        const size_t n_w = (size_t) N * (size_t) K;
        const size_t n_packed = eb_packed_floats(h, N, K);
        const size_t n_a = (size_t) M * (size_t) K;
        const size_t n_c = (size_t) M * (size_t) N;
        const size_t n_b = max_group_floats(h->chunk_l, nchunks, (size_t) M);

        float * w      = alloc_f32(n_w);
        float * packed = alloc_f32(n_packed);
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

// True when the replicated driver reproduces cblas_sgemm of the loaded library for `nt` threads. The first call for a thread count runs the comparison: build options that openblas_get_config() does not show (for example GEMM_PREFERED_SIZE, which rounds the thread partition) and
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
        if (g_enabled_backends == 0) {
            drop_weight_caches_locked();
        }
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

void ggml_cpu_exact_blas_drop_weight_ranges(const void * const * bases, const size_t * sizes, size_t n_ranges) {
#ifdef GGML_CPU_EXACT_BLAS
    if (bases && sizes && n_ranges > 0) {
        {
            std::lock_guard<std::mutex> lock(g_cache_mutex);
            drop_weight_ranges_locked(bases, sizes, n_ranges);
        }
        free_retired_if_idle();
    }
#else
    GGML_UNUSED(bases); GGML_UNUSED(sizes); GGML_UNUSED(n_ranges);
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
    const size_t hdrs = 3 * (sizeof(ws_header) + 128);
    if (nchunks < 0) return hdrs;
    return hdrs + max_group_floats(chunk_l, nchunks, M) * sizeof(float) + 64;
#else
    return 0;
#endif
}


// Fast-path setup for a plain (no epilogue) model weight matmul that shares src1 with other matmuls. Returns true only when every mutating step is unnecessary and the packed weight is already cached, so several such nodes can be driven from one setup barrier.
static bool eb_setup_plain_fast(const ggml_compute_params * params, ggml_tensor * dst, ggml_tensor * epi, ws_header * h) {
#ifdef GGML_CPU_EXACT_BLAS
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int M = (int) src1->ne[1];
    const int N = (int) dst->ne[0];
    const int K = (int) src0->ne[0];
    const int team = params->nth;
    const int logical = params->nth_logical > 0 ? params->nth_logical : team;
    const bool small_product = (double) M * (double) N * (double) K <= SMP_THRESHOLD_MIN * GEMM_MULTITHREAD_THRESHOLD;
    if (small_product || !is_weight_leaf(src0) || !replica_verified(logical)) return false;
    long cl[MAX_CHUNKS], cp[MAX_CHUNKS];
    const int nchunks = fill_chunks(K, cl, cp);
    if (nchunks <= 0) return false;
    bool plan_ok = false;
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
    if (!plan_ok) return false;
    h->nchunks = nchunks;
    packed_weight_views pv;
    if (!lookup_packed_weight(src0, logical, pv)) return false;
    if (!h->custom_ok || !h->uniform_ok || !h->panel_ok || h->panel_rparts <= 1) return false;
    h->pack_ctr = 0; h->comp_ctr = 0; h->comp_ctr_s1 = 0; h->wpack_ctr = 0;
    h->w_need_convert = 0; h->w_need_pack = 0;
    h->weight_f32 = nullptr; h->act_f32 = (float *) src1->data; h->out_f32 = (float *) dst->data;
    h->packed_w = pv.ptr[0]; h->packed_w_hi = pv.ncopies > 1 ? pv.ptr[1] : nullptr;
    h->packed_w_mapped = 0; h->packed_w_hi_mapped = 0; h->n_w_copies = pv.ncopies;
    h->act_packed = nullptr; h->act_full_layout = 0; h->act_prepacked = 0;
    h->supported = 1;
    h->glu_req = 0; h->glu_active = 0; h->glu_op = 0; h->glu_swapped = 0; h->glu_x_current = 0;
    h->glu_out = nullptr; h->glu_gate = nullptr; h->glu_tensor = nullptr;
    h->add_req = 0; h->add_active = 0; h->add_direct = 0; h->add_delta = 0;
    h->add_out = nullptr; h->add_other = nullptr; h->add_tensor = nullptr;
    h->gelu_req = 0; h->gelu_active = 0; h->gelu_out = nullptr; h->gelu_gate = nullptr;
    h->gelu_tensor = nullptr; h->gelu_mul_tensor = nullptr;
    h->temp_nonleaf = 0;
    h->pair_enabled = 0; h->pair_cur = nullptr;
    h->scale_req = 0; h->scale_active = 0; h->scale_factor = 1.0f;
    h->scale_out = nullptr; h->scale_tensor = nullptr;
    if (epi != nullptr) {
        if (epi->op == GGML_OP_GLU) {
            h->glu_req = 1;
            const ggml_tensor * s0 = epi->src[0];
            const ggml_tensor * s1 = epi->src[1];
            const bool xcur = (s0 == dst);
            const ggml_tensor * other = xcur ? s1 : s0;
            h->glu_x_current = xcur ? 1 : 0;
            h->glu_gate = (const float *) other->data;
            h->glu_out = (float *) epi->data;
            h->glu_op = (int) ggml_get_glu_op(epi);
            h->glu_swapped = ggml_get_op_params_i32(epi, 1);
            h->glu_tensor = epi;
            if (h->custom_ok) h->glu_active = 1;
        } else {
            return false;
        }
    }
    const int G = h->uniform_ntasks / h->panel_rparts;
    if (G <= 0 || G > 1024) return false;
    memset(h->grp_next, 0, sizeof(int) * (size_t) G);
    h->grp_ctr[0] = 0;
    h->grp_ctr[1] = 0;
    return true;
#else
    GGML_UNUSED(params); GGML_UNUSED(dst); GGML_UNUSED(epi); GGML_UNUSED(h);
    return false;
#endif
}

static void exact_mul_mat_impl(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * glu, struct ggml_tensor * glu2) {
#ifdef GGML_CPU_EXACT_BLAS
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const int M = (int) src1->ne[1]; // rows (tokens)
    const int N = (int) dst->ne[0];  // cols (output features)
    const int K = (int) src0->ne[0];
    const int team = params->nth;
    const int logical = params->nth_logical > 0 ? params->nth_logical : team;
    const int ith = params->ith;

    ws_header * h = eb_header_at(params->wdata, 0);
    float * bbuf = eb_bbuf_after_headers(params->wdata);

    // Multi-plane / broadcast matmuls: reproduce the BLAS backend's per-plane conversion and cblas_sgemm loop bit-for-bit.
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

    // Thread 0 converts a non-f32 weight by itself before the setup barrier in these fallback cases; let the waiting threads sleep there. Replica preparation only does short lookups/allocations, so it keeps spinning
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
        h->temp_nonleaf = 0;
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
        h->add_direct = 0;
        h->add_delta = 0;
        h->gelu_req = 0;
        h->gelu_active = 0;
        h->gelu_out = nullptr;
        h->gelu_gate = nullptr;
        h->gelu_tensor = nullptr;
        h->gelu_mul_tensor = nullptr;
        h->scale_req = 0;
        h->scale_active = 0;
        h->scale_factor = 1.0f;
        h->scale_out = nullptr;
        h->scale_tensor = nullptr;

        const bool weight_leaf = is_weight_leaf(src0);
        float * w = nullptr;
        // Only thread 0 decides: the first call for a logical thread count also runs the comparison with cblas_sgemm.
        const bool fast_ok = replica_verified(logical);

        // Small products never reach OpenBLAS's multi-thread driver: the plain cblas_sgemm fallback reproduces them.
        const bool small_product = (double) M * (double) N * (double) K <= SMP_THRESHOLD_MIN * GEMM_MULTITHREAD_THRESHOLD;
        bool plan_ok = false;
        // Non-leaf contiguous f32 matrices (mean pooling projection) can run the replicated driver too by packing into a transient buffer each call; this keeps OpenBLAS's own thread pool asleep.
        const bool temp_nonleaf_ok = !weight_leaf && src0->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(src0) && src0->nb[0] == sizeof(float);
        // A cached packed copy makes any f32 conversion of this call unnecessary.
        if ((weight_leaf || temp_nonleaf_ok) && fast_ok && !small_product) {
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
            if (plan_ok && weight_leaf) {
                h->nchunks = nchunks;
                packed_weight_views pv;
                if (lookup_packed_weight(src0, logical, pv)) {
                    h->packed_w = pv.ptr[0];
                    h->packed_w_hi = pv.ncopies > 1 ? pv.ptr[1] : nullptr;
                    h->n_w_copies = pv.ncopies;
                    h->supported = 1;
                }
            } else if (plan_ok && temp_nonleaf_ok) {
                h->nchunks = nchunks;
                // Thread 0's thread_local vector backs the transient packing; all team threads write it during pack_weight_tasks before the barrier.
                t_temp_packed.resize(eb_packed_floats(h, N, K));
                h->packed_w = t_temp_packed.data();
                h->packed_w_hi = nullptr;
                h->packed_w_mapped = 0;
                h->packed_w_hi_mapped = 0;
                h->n_w_copies = 1;
                h->w_need_pack = 1;
                h->temp_nonleaf = 1;
                h->supported = 1;
                w = (float *) src0->data;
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
                const size_t n_w = eb_packed_floats(h, N, K);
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
            if (h->supported && h->custom_ok) h->glu_active = 1;
        } else if (glu && glu->op == GGML_OP_ADD) {
            h->add_req = 1;
            const struct ggml_tensor * s0 = glu->src[0];
            const struct ggml_tensor * s1 = glu->src[1];
            const struct ggml_tensor * other = (s0 == dst) ? s1 : s0;
            h->add_other = (const float *) other->data;
            h->add_out = (float *) glu->data;
            h->add_tensor = glu;
            if (h->supported && h->custom_ok) {
                h->add_active = 1;
                if (glu->type == GGML_TYPE_F32 && other != nullptr && other->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(glu) && ggml_is_contiguous(other) &&
                        ggml_are_same_shape(glu, dst) && ggml_are_same_shape(other, glu) &&
                        other->data != nullptr && glu->data != nullptr) {
                    h->add_direct = 1;
                    h->add_delta = (long) ((const char *) h->add_other - (const char *) h->add_out);
                }
            }
        } else if (glu && glu->op == GGML_OP_UNARY) {
            h->gelu_req = 1;
            h->gelu_out = (float *) glu->data;
            h->gelu_tensor = glu;
            if (glu2 && glu2->op == GGML_OP_MUL) {
                const struct ggml_tensor * s0 = glu2->src[0];
                const struct ggml_tensor * s1 = glu2->src[1];
                const struct ggml_tensor * other = (s0 == glu) ? s1 : s0;
                if ((s0 == glu || s1 == glu) && other != nullptr) {
                    h->gelu_out = (float *) glu2->data;
                    h->gelu_gate = (const float *) other->data;
                    h->gelu_mul_tensor = glu2;
                }
            }
            if (h->supported && h->custom_ok) h->gelu_active = 1;
        } else if (glu && glu->op == GGML_OP_SCALE) {
            h->scale_req = 1;
            h->scale_tensor = glu;
            h->scale_out = (float *) glu->data;
            float sc = 0.0f, sb = 0.0f;
            memcpy(&sc, glu->op_params, sizeof(float));
            memcpy(&sb, (const float *) glu->op_params + 1, sizeof(float));
            h->scale_factor = sc;
            if (sb == 0.0f && h->supported && h->custom_ok &&
                glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
                ggml_are_same_shape(glu, dst) && glu->src[0] == dst) {
                h->scale_active = 1;
            }
        }
        if (h->supported && h->uniform_ok && h->panel_ok && h->panel_rparts > 0) {
            const int G = h->uniform_ntasks / h->panel_rparts;
            memset(h->grp_next, 0, sizeof(int) * (size_t) G);
            h->grp_ctr[0] = 0;
            h->grp_ctr[1] = 0;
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
            if (!h->temp_nonleaf) {
                publish_packed_weight(src0, logical, h->n_w_copies, h->packed_w, h->packed_w_mapped,
                                      h->packed_w_hi, h->packed_w_hi_mapped);
            }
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

    if ((h->glu_req && !h->glu_active) || (h->add_req && !h->add_active) || (h->gelu_req && !h->gelu_active) || (h->scale_req && !h->scale_active)) {
        ggml_barrier_spin(params->threadpool);
        const long nr = dst->ne[1];
        const long nc = dst->ne[0];
        const float * up = (const float *) dst->data;
        if (h->scale_req) {
            float * out = h->scale_out;
            const float sf = h->scale_factor;
            for (long r = ith; r < nr; r += team) {
                const float * upr = up + r * nc;
                float * o = out + r * nc;
                long c = 0;
#if defined(__AVX2__)
                const __m256 vsf = _mm256_set1_ps(sf);
                for (; c + 8 <= nc; c += 8) {
                    _mm256_storeu_ps(o + c, _mm256_mul_ps(_mm256_loadu_ps(upr + c), vsf));
                }
#endif
                for (; c < nc; ++c) o[c] = upr[c] * sf;
            }
        } else if (h->add_req) {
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
        } else if (h->glu_req) {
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
        } else {
            const struct ggml_tensor * g = h->gelu_tensor;
            const struct ggml_tensor * mt = h->gelu_mul_tensor;
            float * out = (float *) ((mt ? mt : g)->data);
            for (long r = ith; r < nr; r += team) {
                ggml_cpu_gelu_row_f32((int) nc, out + r * nc, up + r * nc);
                if (h->gelu_gate) {
                    const float * gp = h->gelu_gate + r * nc;
                    float * o = out + r * nc;
                    int c = 0;
#if defined(__AVX2__)
                    for (; c + 8 <= nc; c += 8) {
                        _mm256_storeu_ps(o + c, _mm256_mul_ps(_mm256_loadu_ps(o + c), _mm256_loadu_ps(gp + c)));
                    }
#endif
                    for (; c < nc; ++c) o[c] = o[c] * gp[c];
                }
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
    exact_mul_mat_impl(params, dst, nullptr, nullptr);
}

void ggml_cpu_exact_blas_mul_mat_epi(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi) {
    exact_mul_mat_impl(params, dst, epi, nullptr);
}

void ggml_cpu_exact_blas_mul_mat_epi2(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi, struct ggml_tensor * epi2) {
    exact_mul_mat_impl(params, dst, epi, epi2);
}

int ggml_cpu_exact_blas_mul_mat_multi(const struct ggml_compute_params * params, struct ggml_tensor ** dsts,
                                     struct ggml_tensor ** epis, unsigned wait_mask, int n) {
#ifdef GGML_CPU_EXACT_BLAS
    if (n <= 0 || n > 3) return 0;
    ws_header * hs[3];
    for (int i = 0; i < n; ++i) hs[i] = eb_header_at(params->wdata, i);
    float * bbuf = eb_bbuf_after_headers(params->wdata);
    g_inflight.fetch_add(1, std::memory_order_acq_rel);
    if (params->ith == 0) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (!eb_setup_plain_fast(params, dsts[i], epis ? epis[i] : nullptr, hs[i])) { ok = false; break; }
        }
        hs[0]->multi_ok = ok ? 1 : 0;
        hs[0]->pair_enabled = 0;
        hs[0]->pair_cur = nullptr;
        if (ok && n == 2 && (wait_mask & 2u) && hs[1]->glu_req && hs[1]->glu_active &&
            !hs[0]->glu_req && !hs[0]->add_req && !hs[1]->add_req &&
            !hs[0]->scale_req && !hs[1]->scale_req && !hs[0]->gelu_req && !hs[1]->gelu_req &&
            dsts[0]->src[1] == dsts[1]->src[1] && hs[0]->act_f32 == hs[1]->act_f32 &&
            dsts[0]->ne[0] == dsts[1]->ne[0] && dsts[0]->ne[1] == dsts[1]->ne[1] &&
            dsts[0]->src[0]->ne[0] == dsts[1]->src[0]->ne[0] &&
            eb_pair_compatible(hs[0], hs[1])) {
            const int M = (int) dsts[0]->src[1]->ne[1];
            const int N = (int) dsts[0]->ne[0];
            const int K = (int) dsts[0]->src[0]->ne[0];
            const int logical = params->nth_logical > 0 ? params->nth_logical : params->nth;
            pair_plan_t * pp = eb_get_pair_plan(hs[0], M, N, K, logical, params->nth);
            if (pp) {
                const int R = hs[0]->panel_rparts;
                const int G = ((int) pp->tasks.size()) / R;
                memset(hs[0]->grp_next, 0, sizeof(int) * (size_t) G);
                hs[0]->grp_ctr[0] = 0;
                hs[0]->grp_ctr[1] = 0;
                hs[0]->pair_enabled = 1;
                hs[0]->pair_cur = pp;
            }
        }
    }
    ggml_barrier_spin(params->threadpool);
    if (hs[0]->multi_ok) {
        if (n == 2 && hs[0]->pair_enabled && hs[0]->pair_cur) {
            ws_header * h0 = hs[0];
            ws_header * h1 = hs[1];
            const ggml_tensor * src0 = dsts[0]->src[0];
            const ggml_tensor * src1 = dsts[0]->src[1];
            const int M = (int) src1->ne[1];
            const int N = (int) dsts[0]->ne[0];
            const int K = (int) src0->ne[0];
            const float * pw0 = h0->packed_w;
            const float * pw1 = h1->packed_w;
            if (current_numa_node() == 1) {
                if (h0->n_w_copies == 2) pw0 = h0->packed_w_hi;
                if (h1->n_w_copies == 2) pw1 = h1->packed_w_hi;
            }
            run_driver_pair_glu(h0, h1, params, M, N, K, h0->act_f32, pw0, pw1, h0->pair_cur);
        } else {
        for (int i = 0; i < n; ++i) {
            if (i > 0 && (wait_mask & (1u << i))) ggml_barrier_spin(params->threadpool);
            ggml_tensor * dst = dsts[i];
            const ggml_tensor * src0 = dst->src[0];
            const ggml_tensor * src1 = dst->src[1];
            const int M = (int) src1->ne[1];
            const int N = (int) dst->ne[0];
            const int K = (int) src0->ne[0];
            ws_header * h = hs[i];
            float * packed_w = h->packed_w;
            if (h->n_w_copies == 2 && current_numa_node() == 1) packed_w = h->packed_w_hi;
            run_driver(h, params, M, N, K, h->act_f32, h->out_f32, packed_w, bbuf, nullptr, false, false);
        }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            exact_mul_mat_impl(params, dsts[i], epis ? epis[i] : nullptr, nullptr);
            if (i + 1 < n) ggml_barrier_spin(params->threadpool);
        }
    }
    if (g_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        free_retired_if_idle();
    }
    return n;
#else
    GGML_UNUSED(params); GGML_UNUSED(dsts); GGML_UNUSED(epis); GGML_UNUSED(wait_mask); GGML_UNUSED(n);
    return 0;
#endif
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
