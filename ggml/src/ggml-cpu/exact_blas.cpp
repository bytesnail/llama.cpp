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
// For shapes/configurations that do not match the replica (or on CPUs where
// the OpenBLAS HASWELL symbols are unavailable) it falls back to calling the
// real cblas_sgemm from the same library, which is trivially bit-identical.

#include "exact_blas.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <mutex>
#include <vector>

namespace {

typedef int  (*sgemm_kernel_fn)(long, long, long, float, float *, float *, float *, long);
typedef int  (*sgemm_copy_fn)(long, long, float *, long, float *);
typedef void (*cblas_sgemm_fn)(int, int, int, int, int, int, float,
                               const float *, int, const float *, int,
                               float, float *, int);
typedef void (*set_threads_fn)(int);

// OpenBLAS 0.3.25 DYNAMIC_ARCH HASWELL runtime parameters (verified against
// the library's gotoblas table on this machine).
constexpr long GEMM_P = 320;
constexpr long GEMM_Q = 320;
constexpr long UNROLL_M = 8;
constexpr long UNROLL_N = 4;
constexpr long SWITCH_RATIO = 8;
constexpr int  CBLAS_ROW_MAJOR = 101;
constexpr int  CBLAS_NO_TRANS = 111;
constexpr int  CBLAS_TRANS = 112;
constexpr int  MAX_CHUNKS = 64;
// Keep one group of packed activation chunks around 32 MiB so it stays close
// to the shared L3 while the output tile is accumulated across chunks.
constexpr size_t B_PACK_BUDGET = (size_t) 32 * 1024 * 1024;
// Packed activation reuse cache (q/k/v and gate/up share the same input).
// Only activations whose packed form fits comfortably are cached.
constexpr size_t ACT_CACHE_MAX_BYTES = (size_t) 24 * 1024 * 1024;
std::atomic<uint64_t> g_graph_epoch{0};

struct lib_state {
    bool               ready = false;
    bool               fast_ok = false;
    sgemm_kernel_fn    kernel = nullptr;
    sgemm_copy_fn      incopy = nullptr;
    sgemm_copy_fn      oncopy = nullptr;
    cblas_sgemm_fn     cblas_sgemm = nullptr;
    set_threads_fn     set_num_threads = nullptr;
};

lib_state   g_lib;
std::once_flag g_lib_once;

void init_lib() {
    const char * candidates[] = {
        "libopenblas.so.0",
        "/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblasp-r0.3.25.so",
        "/lib/x86_64-linux-gnu/openblas.so.0",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
    };
    void * handle = nullptr;
    for (const char * name : candidates) {
        handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (handle) break;
    }
    if (!handle) return;
    auto get_config   = (const char * (*)(void)) dlsym(handle, "openblas_get_config");
    g_lib.cblas_sgemm     = (cblas_sgemm_fn)    dlsym(handle, "cblas_sgemm");
    g_lib.set_num_threads = (set_threads_fn)    dlsym(handle, "openblas_set_num_threads");
    g_lib.ready = g_lib.cblas_sgemm && g_lib.set_num_threads;
    if (!g_lib.ready) return;
    g_lib.kernel = (sgemm_kernel_fn) dlsym(handle, "sgemm_kernel_HASWELL");
    g_lib.incopy = (sgemm_copy_fn)   dlsym(handle, "sgemm_incopy_HASWELL");
    g_lib.oncopy = (sgemm_copy_fn)   dlsym(handle, "sgemm_oncopy_HASWELL");
    const char * cfg = get_config ? get_config() : nullptr;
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

std::mutex g_cache_mutex;
std::vector<weight_cache_entry> g_cache;

// Model weights are leaf tensors (no producer op). Type conversions and packed
// copies may only be cached for those; transient activations used as src0 (for
// example the transposed embedding matrix during pooling) are reused addresses
// whose contents change every graph.
inline bool is_weight_leaf(const ggml_tensor * t) {
    return t->src[0] == nullptr;
}

thread_local std::vector<float> t_tmp_weight;

const float * lookup_weight_f32(const ggml_tensor * src0) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_cache) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1]) {
            return e.f32;
        }
    }
    return nullptr;
}

void publish_weight_f32(const ggml_tensor * src0, float * buf) {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    for (const auto & e : g_cache) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1]) {
            return;
        }
    }
    g_cache.push_back({ src0->data, src0->type, src0->ne[0], src0->ne[1], buf });
}

const float * get_weight_f32_temp(const ggml_tensor * src0) {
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

struct ws_header {
    int                pack_ctr;
    int                comp_ctr;
    int                wpack_ctr;
    int                w_need_convert;
    int                w_need_pack;
    const float *      weight_f32;
    const float *      act_f32;
    float *            out_f32;
    const float *      packed_w;
    const float *      act_packed;
    int                act_full_layout;
    int                act_prepacked;
    int                supported;
    int                nt_part;
    int                pm;
    int                nregions;
    int                npieces;
    int                nablocks;
    int                nchunks;
    long               chunk_l[MAX_CHUNKS];
    long               chunk_pl[MAX_CHUNKS];
    int                cb[130];
    int                rb[130];
    int                region_piece_start[130];
    int                region_piece_count[130];
    piece_t            pieces[128];
    ablock_t           ablocks[256];
};

struct packed_weight_entry {
    const void * data;
    ggml_type    type;
    int64_t      ne0;
    int64_t      ne1;
    int          nt;
    float *      packed;
};

std::mutex g_packed_mutex;
std::vector<packed_weight_entry> g_packed;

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
    float *      buf = nullptr;
    size_t       cap = 0;

    float * ensure(size_t n) {
        if (cap < n) {
            float * nb = (float *) aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
            if (!nb) return nullptr;
            free(buf);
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

bool prepare_driver(ws_header * h, int M, int N, int nt_part) {
    const long fm = N, fn = M;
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
    if (nt_part < 2 || nt_part > 64) return false;

    h->nt_part = nt_part;
    h->pm = partition_m(N, nthreads_m, h->cb);
    h->nregions = nt_part;
    {
        const int nr = partition_n(M, nt_part, h->rb);
        for (int j = nr; j <= nt_part; ++j) h->rb[j] = M;
    }

    int np = 0;
    for (int j = 0; j < nt_part; ++j) {
        int r0 = h->rb[j], r1 = h->rb[j + 1];
        h->region_piece_start[j] = np;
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
        h->region_piece_count[j] = np - h->region_piece_start[j];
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
    return true;
}

const float * lookup_packed_weight(const ggml_tensor * src0, int nt_part) {
    std::lock_guard<std::mutex> lock(g_packed_mutex);
    for (const auto & e : g_packed) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] &&
            e.ne1 == src0->ne[1] && e.nt == nt_part) {
            return e.packed;
        }
    }
    return nullptr;
}

void publish_packed_weight(const ggml_tensor * src0, int nt_part, float * buf) {
    std::lock_guard<std::mutex> lock(g_packed_mutex);
    for (const auto & e : g_packed) {
        if (e.data == src0->data && e.type == src0->type && e.ne0 == src0->ne[0] &&
            e.ne1 == src0->ne[1] && e.nt == nt_part) {
            return;
        }
    }
    g_packed.push_back({ src0->data, src0->type, src0->ne[0], src0->ne[1], nt_part, buf });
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

void run_driver(ws_header * h, const ggml_compute_params * params, int M, int N, int K,
                const float * A, float * C, const float * packed_w, float * bbuf,
                const float * act_packed, bool full_layout, bool prepacked) {
    const int nchunks = h->nchunks;
    const int nregions = h->nregions;
    const int npieces = h->npieces;
    const int nablocks = h->nablocks;
    int * pack_ctr = (int *) &h->pack_ctr;
    int * comp_ctr = (int *) &h->comp_ctr;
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
                const float * src = A + (size_t) ls + (size_t) pc->start * (size_t) K;
                float * dst = full_layout
                    ? (float *) act_packed + (size_t) ls * (size_t) M + (size_t) min_l * (size_t) pc->prefix_rows
                    : bbuf + b_off[ci] + (size_t) min_l * (size_t) pc->prefix_rows;
                g_lib.oncopy(min_l, pc->width, (float *) src, K, dst);
            }
            pack_base = pack_end;
            ggml_barrier(params->threadpool);
        }

        // compute tasks: each task owns one (ablock, row piece) output tile
        // across all chunks of the group; more tasks than regions gives
        // finer load balancing while keeping the exact kernel call shapes.
        const int comp_tasks = nablocks * npieces;
        const int comp_end = comp_base + comp_tasks;
        while (next_task(comp_ctr, comp_end, task)) {
            const int t = task - comp_base;
            const int abi = t % nablocks;
            const int psi = t / nablocks;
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
                const float * sa = packed_w + (size_t) ls * (size_t) N +
                                   (size_t) min_l * (size_t) ab->prefix_cols;
                const float * bbase = full_layout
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
                        const float * bptr = bbase + (size_t) min_l * (size_t) pc->prefix_rows +
                                             (size_t) min_l * (size_t) (jjs - pc->start);
                        g_lib.kernel(cur, min_jj, min_l, 1.0f, (float *) sa, (float *) bptr,
                                     C + (size_t) is + (size_t) jjs * (size_t) ldc, ldc);
                        jjs += min_jj;
                    }
                } else {
                    const float * bptr = bbase + (size_t) min_l * (size_t) pc->prefix_rows;
                    g_lib.kernel(cur, pc->width, min_l, 1.0f, (float *) sa, (float *) bptr,
                                 C + (size_t) is + (size_t) pc->start * (size_t) ldc, ldc);
                }
            }
        }
        comp_base = comp_end;
        if (g1 < nchunks) {
            ggml_barrier(params->threadpool);
        }
        g0 = g1;
    }
}

} // namespace

extern "C" {

bool ggml_cpu_exact_blas_eligible(const struct ggml_tensor * dst) {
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
    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t min_batch = 32;
    if (!(ne0 >= min_batch && ne1 >= min_batch && ne10 >= min_batch)) return false;
    ensure_lib();
    return g_lib.ready;
}

size_t ggml_cpu_exact_blas_workspace_size(const struct ggml_tensor * dst) {
    if (!ggml_cpu_exact_blas_eligible(dst)) return 0;
    const size_t N = (size_t) dst->ne[0];
    const size_t M = (size_t) dst->ne[1];
    const int K = (int) dst->src[0]->ne[0];
    long chunk_l[MAX_CHUNKS], chunk_pl[MAX_CHUNKS];
    const int nchunks = fill_chunks(K, chunk_l, chunk_pl);
    if (nchunks < 0) return sizeof(ws_header) + 128;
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
    return sizeof(ws_header) + 128 + max_group * sizeof(float) + 64;
}

void ggml_cpu_exact_blas_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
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
            g_lib.set_num_threads(logical);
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
        }
        ggml_barrier(params->threadpool);
        return;
    }

    if (ith == 0) {
        h->pack_ctr = 0;
        h->comp_ctr = 0;
        h->wpack_ctr = 0;
        h->w_need_convert = 0;
        h->w_need_pack = 0;
        h->weight_f32 = nullptr;
        h->act_f32 = nullptr;
        h->out_f32 = nullptr;
        h->packed_w = nullptr;
        h->act_packed = nullptr;
        h->act_full_layout = 0;
        h->act_prepacked = 0;
        h->supported = 0;
        h->nchunks = 0;

        const bool weight_leaf = is_weight_leaf(src0);
        const float * w = nullptr;
        if (src0->type == GGML_TYPE_F32) {
            w = (const float *) src0->data;
        } else if (!weight_leaf) {
            w = get_weight_f32_temp(src0);
        } else if (g_lib.fast_ok) {
            w = lookup_weight_f32(src0);
            if (!w) {
                const size_t n = (size_t) src0->ne[0] * (size_t) src0->ne[1];
                float * buf = (float *) aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
                if (buf) {
                    w = buf;
                    h->w_need_convert = 1;
                }
            }
        } else {
            w = get_weight_f32_temp(src0);
        }

        if (w && weight_leaf && g_lib.fast_ok) {
            const int nchunks = fill_chunks(K, h->chunk_l, h->chunk_pl);
            if (nchunks > 0 && prepare_driver(h, M, N, logical)) {
                h->nchunks = nchunks;
                const float * pw = lookup_packed_weight(src0, logical);
                if (pw) {
                    h->packed_w = pw;
                    h->supported = 1;
                } else {
                    const size_t total = (size_t) N * (size_t) K;
                    float * pb = (float *) aligned_alloc(64, ((total * sizeof(float) + 63) / 64) * 64);
                    if (pb) {
                        h->packed_w = pb;
                        h->w_need_pack = 1;
                        h->supported = 1;
                    }
                }
            }
        }
        if (h->supported) {
            const size_t act_floats = (size_t) M * (size_t) K;
            if (act_floats * sizeof(float) <= ACT_CACHE_MAX_BYTES) {
                act_cache_t & c = t_act_cache;
                const uint64_t epoch = g_graph_epoch.load(std::memory_order_relaxed);
                if (c.valid && c.epoch == epoch && c.tensor == src1 && c.M == M && c.K == K &&
                    c.nt == logical && c.nchunks == h->nchunks) {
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
        h->weight_f32 = w;
        h->act_f32 = (const float *) src1->data;
        h->out_f32 = (float *) dst->data;
    }
    ggml_barrier(params->threadpool);

    const float * w = h->weight_f32;
    const float * A = h->act_f32;
    float * C = h->out_f32;

    if (!w) {
        GGML_ABORT("exact_blas: failed to convert weights to f32");
    }

    if (h->w_need_convert) {
        const ggml_to_float_t to_float = ggml_get_type_traits(src0->type)->to_float;
        float * wbuf = (float *) h->weight_f32;
        for (int64_t i01 = ith; i01 < src0->ne[1]; i01 += team) {
            to_float((const char *) src0->data + (size_t) i01 * src0->nb[1],
                     wbuf + (size_t) i01 * src0->ne[0], src0->ne[0]);
        }
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            publish_weight_f32(src0, wbuf);
        }
    }

    if (h->w_need_pack) {
        const int total_tasks = h->nchunks * h->nablocks;
        int task;
        float * pbuf = (float *) h->packed_w;
        while (next_task(&h->wpack_ctr, total_tasks, task)) {
            const int ci = task / h->nablocks;
            const int abi = task - ci * h->nablocks;
            const long min_l = h->chunk_l[ci];
            const long ls = h->chunk_pl[ci];
            const ablock_t * ab = &h->ablocks[abi];
            g_lib.incopy(min_l, ab->width,
                (float *) (w + (size_t) ls + (size_t) ab->is * (size_t) K), K,
                pbuf + (size_t) ls * (size_t) N + (size_t) min_l * (size_t) ab->prefix_cols);
        }
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            publish_packed_weight(src0, logical, pbuf);
        }
    }

    if (h->supported) {
        run_driver(h, params, M, N, K, A, C, h->packed_w, bbuf,
                   h->act_packed, h->act_full_layout != 0, h->act_prepacked != 0);
        if (ith == 0 && h->act_full_layout && !h->act_prepacked) {
            t_act_cache.valid = true;
        }
    } else {
        if (ith == 0) {
            g_lib.set_num_threads(logical);
            g_lib.cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                              M, N, K, 1.0f, A, K, w, K, 0.0f, C, N);
        }
        ggml_barrier(params->threadpool);
    }
}

void ggml_cpu_exact_blas_epoch_advance(void) {
    g_graph_epoch.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cpu_exact_blas_invalidate_activation_cache(void) {
    t_act_cache.valid = false;
}

} // extern "C"
