// Regression test for the ggml-cpu bit-exact OpenBLAS mul_mat path.
//
// Compares the exact path with cblas_sgemm from OpenBLAS bit for bit: replica shapes, small-product and
// multi-plane fallbacks, shared activation cache, weight caches dropped after a backend is freed or on request,
// and graph inputs / parameters that are rewritten in place. Also checks that flash attention on the tiled
// CPU path gives the same bits for every thread count (that part needs no OpenBLAS and runs everywhere).
// The OpenBLAS comparisons are skipped (exit 0) when the exact path is unavailable (no OpenBLAS 0.3.25 Haswell runtime).
//
// Usage: test-exact-blas [n_threads]   (default 8)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32) && !defined(__wasi__) && !defined(__EMSCRIPTEN__)
#define TEST_EXACT_HAVE_DLOPEN 1
#include <dlfcn.h>
#endif

typedef void (* cblas_sgemm_fn_t)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
typedef void (* set_threads_fn_t)(int);

static const int CBLAS_ROW_MAJOR = 101;
static const int CBLAS_NO_TRANS  = 111;
static const int CBLAS_TRANS     = 112;

static cblas_sgemm_fn_t g_sgemm       = nullptr;
static set_threads_fn_t g_set_threads = nullptr;
static int              g_failures    = 0;
static std::string      g_log_text;

// Collects the log lines of ggml: the self-check of the replicated driver reports itself there. Warnings stay visible.
static void test_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) {
        fputs(text, stderr);
    }
    *static_cast<std::string *>(user_data) += text;
}

static bool load_openblas() {
#ifdef TEST_EXACT_HAVE_DLOPEN
    void * handle = dlopen("libopenblas.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        return false;
    }
    g_sgemm       = (cblas_sgemm_fn_t) dlsym(handle, "cblas_sgemm");
    g_set_threads = (set_threads_fn_t) dlsym(handle, "openblas_set_num_threads");
    return g_sgemm != nullptr && g_set_threads != nullptr;
#else
    return false;
#endif
}

static void fill_f32(std::mt19937 & rng, float * p, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (size_t i = 0; i < n; ++i) {
        p[i] = d(rng);
    }
}

struct CaseMM {
    int64_t M;
    int64_t N;
    int64_t K;
    enum ggml_type type;
    int64_t ne02;
    int64_t ne12;
};

// One mul_mat (or two sharing the same activation) through the backend, repeated to hit the caches.
static void run_mm_case(ggml_backend_t backend, const CaseMM & c, int nthreads_logical, std::mt19937 & rng, bool shared_x) {
    struct ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * a  = ggml_new_tensor_4d(ctx, c.type, c.K, c.N, c.ne02, 1);
    struct ggml_tensor * a2 = shared_x ? ggml_new_tensor_4d(ctx, c.type, c.K, c.N / 2, c.ne02, 1) : nullptr;
    struct ggml_tensor * x  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.M, c.ne12, 1);
    struct ggml_tensor * y  = ggml_mul_mat(ctx, a, x);
    struct ggml_tensor * y2 = shared_x ? ggml_mul_mat(ctx, a2, x) : nullptr;

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    if (y2) {
        ggml_build_forward_expand(gf, y2);
    }

    const size_t nk = (size_t) c.K * c.N * c.ne02;
    std::vector<float> af(nk);
    fill_f32(rng, af.data(), nk, -1.0f, 1.0f);

    auto init_weight = [&](struct ggml_tensor * t, const float * src) {
        const size_t n = (size_t) t->ne[0] * t->ne[1] * t->ne[2];
        if (c.type == GGML_TYPE_F32) {
            memcpy(t->data, src, n * sizeof(float));
        } else if (c.type == GGML_TYPE_F16) {
            ggml_cpu_fp32_to_fp16(src, (ggml_fp16_t *) t->data, n);
        } else if (c.type == GGML_TYPE_BF16) {
            ggml_cpu_fp32_to_bf16(src, (ggml_bf16_t *) t->data, n);
        } else {
            ggml_quantize_chunk(c.type, src, t->data, 0, n / t->ne[0], t->ne[0], nullptr);
        }
    };

    init_weight(a, af.data());
    if (a2) {
        std::vector<float> af2((size_t) c.K * (c.N / 2) * c.ne02);
        fill_f32(rng, af2.data(), af2.size(), -1.0f, 1.0f);
        init_weight(a2, af2.data());
    }

    std::vector<float> xf((size_t) c.K * c.M * c.ne12);
    fill_f32(rng, xf.data(), xf.size(), -1.0f, 1.0f);
    memcpy(x->data, xf.data(), xf.size() * sizeof(float));

    for (int rep = 0; rep < 3; ++rep) {
        memset(y->data, 0xAA, ggml_nbytes(y));
        if (y2) {
            memset(y2->data, 0xAA, ggml_nbytes(y2));
        }
        ggml_backend_graph_compute(backend, gf);
    }

    // Reference: per plane cblas_sgemm with the same logical thread count, like the old BLAS backend did.
    g_set_threads(nthreads_logical);

    auto check = [&](struct ggml_tensor * w, struct ggml_tensor * out) {
        const int64_t nw = w->ne[1];
        const int64_t r2 = c.ne12 / c.ne02;
        const size_t n_w = (size_t) c.K * nw * c.ne02;
        std::vector<float> wf(n_w);
        if (c.type == GGML_TYPE_F32) {
            memcpy(wf.data(), w->data, n_w * sizeof(float));
        } else {
            ggml_get_type_traits(c.type)->to_float((const char *) w->data, wf.data(), n_w);
        }
        std::vector<float> ref(ggml_nelements(out), 0.0f);
        for (int64_t i12 = 0; i12 < c.ne12; ++i12) {
            g_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                    (int) c.M, (int) nw, (int) c.K,
                    1.0f, xf.data() + (size_t) i12 * c.K * c.M, (int) c.K,
                          wf.data() + (size_t) (i12 / r2) * c.K * nw, (int) c.K,
                    0.0f, ref.data() + (size_t) i12 * c.M * nw, (int) nw);
        }
        const size_t n = ggml_nelements(out);
        const float * got = (const float *) out->data;
        size_t nbad = 0;
        double maxdiff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
                ++nbad;
                maxdiff = std::max(maxdiff, (double) fabs((double) got[i] - (double) ref[i]));
            }
        }
        printf("  %-5s M=%-5lld N=%-5lld K=%-5lld %-6s ne02=%lld ne12=%lld threads=%-2d : %s (%zu/%zu differ, maxabs=%.3e)\n",
               "MUL_MAT", (long long) c.M, (long long) nw, (long long) c.K, ggml_type_name(c.type),
               (long long) c.ne02, (long long) c.ne12, nthreads_logical,
               nbad == 0 ? "BIT-EXACT" : "MISMATCH", nbad, n, maxdiff);
        if (nbad != 0) {
            ++g_failures;
        }
    };

    check(a, y);
    if (y2) {
        check(a2, y2);
    }

    ggml_free(ctx);
}

// One mul_mat with caller-owned weight storage; the result is compared bit for bit with cblas_sgemm.
static bool run_mm_owned(ggml_backend_t backend, enum ggml_type type, int64_t M, int64_t N, int64_t K,
                         void * wstorage, const float * wf, const float * xf, int nthreads_logical, const char * label) {
    struct ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_4d(ctx, type, K, N, 1, 1);
    struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, M, 1, 1);
    a->data = wstorage;
    memcpy(x->data, xf, (size_t) K * M * sizeof(float));
    const size_t n = (size_t) K * N;
    if (type == GGML_TYPE_F16) {
        ggml_cpu_fp32_to_fp16(wf, (ggml_fp16_t *) a->data, n);
    } else {
        ggml_quantize_chunk(type, wf, a->data, 0, n / K, K, nullptr);
    }
    struct ggml_tensor * y = ggml_mul_mat(ctx, a, x);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    memset(y->data, 0xAA, ggml_nbytes(y));
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> ref((size_t) M * N);
    std::vector<float> wq((size_t) N * K);
    if (type == GGML_TYPE_F16) {
        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) a->data, wq.data(), wq.size());
    } else {
        ggml_get_type_traits(type)->to_float((const char *) a->data, wq.data(), wq.size());
    }
    g_set_threads(nthreads_logical);
    g_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, (int) M, (int) N, (int) K,
            1.0f, xf, (int) K, wq.data(), (int) K, 0.0f, ref.data(), (int) N);
    const float * got = (const float *) y->data;
    size_t nbad = 0;
    double maxdiff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            ++nbad;
            maxdiff = std::max(maxdiff, (double) fabs((double) got[i] - (double) ref[i]));
        }
    }
    printf("  %-10s %s: %s (%zu/%zu differ, maxabs=%.3e)\n", "MODEL-SWAP", label,
           nbad == 0 ? "BIT-EXACT" : "STALE/WRONG", nbad, ref.size(), maxdiff);
    ggml_free(ctx);
    return nbad == 0;
}

// A model is used, its backend is freed, the weight memory is reused for another model and a new backend runs with it:
// the second result must come from the new weights.
static void run_model_swap_case(int nthreads, std::mt19937 & rng) {
    const int64_t M = 64, N = 1024, K = 1024;
    const enum ggml_type type = GGML_TYPE_Q8_0;
    const size_t bytes = ggml_row_size(type, K) * N;
    std::vector<float> w1((size_t) N * K), w2((size_t) N * K), xf((size_t) M * K);
    fill_f32(rng, w1.data(), w1.size(), -1.0f, 1.0f);
    fill_f32(rng, w2.data(), w2.size(), -1.0f, 1.0f);
    fill_f32(rng, xf.data(), xf.size(), -1.0f, 1.0f);

    void * p1 = malloc(bytes);
    ggml_backend_t first = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(first, nthreads);
    ggml_backend_cpu_set_exact_blas(first, 1);
    const bool ok1 = run_mm_owned(first, type, M, N, K, p1, w1.data(), xf.data(), nthreads, "first model (weights A)");
    ggml_backend_free(first);

    void * p2 = p1;
    ggml_backend_t second = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(second, nthreads);
    ggml_backend_cpu_set_exact_blas(second, 1);
    printf("  %-10s weight storage address reused by the second model: %s\n", "MODEL-SWAP", p1 == p2 ? "yes" : "no");
    const bool ok2 = run_mm_owned(second, type, M, N, K, p2, w2.data(), xf.data(), nthreads, "second model (weights B)");
    ggml_backend_free(second);
    free(p2);

    if (!ok1 || !ok2) {
        ++g_failures;
    }
}

// A leaf weight is rewritten in place, at the same address, while the backend stays enabled: every version must give the result of its own values.
// Graph inputs and parameters are never cached; any other weight needs ggml_backend_cpu_exact_blas_drop_weights() in between.
// The case without flags and without that call is informational only (it shows the stale result that the call prevents).
static bool run_inplace_weight_case(ggml_backend_t backend, int flags, bool drop, const char * label, int nthreads_logical, std::mt19937 & rng) {
    const int64_t M = 64, N = 1024, K = 1024;
    const enum ggml_type type = GGML_TYPE_Q8_0;
    struct ggml_init_params ip = { 64u * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_4d(ctx, type, K, N, 1, 1);
    struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, K, M, 1, 1);
    if (flags & GGML_TENSOR_FLAG_INPUT) {
        ggml_set_input(a);
    }
    if (flags & GGML_TENSOR_FLAG_PARAM) {
        ggml_set_param(a);
    }
    struct ggml_tensor * y = ggml_mul_mat(ctx, a, x);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    std::vector<float> xf((size_t) K * M);
    fill_f32(rng, xf.data(), xf.size(), -1.0f, 1.0f);
    memcpy(x->data, xf.data(), xf.size() * sizeof(float));

    const bool must_follow = drop || flags != 0;
    bool ok = true;
    // the context memory of the previous case may be reused here: start with empty caches
    ggml_backend_cpu_exact_blas_drop_weights(backend);
    for (int version = 0; version < 2; ++version) {
        std::vector<float> wf((size_t) N * K);
        fill_f32(rng, wf.data(), wf.size(), -1.0f, 1.0f);
        ggml_quantize_chunk(type, wf.data(), a->data, 0, N, K, nullptr);
        if (version == 1 && drop) {
            ggml_backend_cpu_exact_blas_drop_weights(backend);
        }
        memset(y->data, 0xAA, ggml_nbytes(y));
        ggml_backend_graph_compute(backend, gf);

        std::vector<float> wq((size_t) N * K);
        ggml_get_type_traits(type)->to_float((const char *) a->data, wq.data(), wq.size());
        std::vector<float> ref((size_t) M * N);
        g_set_threads(nthreads_logical);
        g_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, (int) M, (int) N, (int) K,
                1.0f, xf.data(), (int) K, wq.data(), (int) K, 0.0f, ref.data(), (int) N);
        const float * got = (const float *) y->data;
        size_t nbad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
                ++nbad;
            }
        }
        printf("  %-10s %s, values %d: %s (%zu/%zu differ)%s\n", "IN-PLACE", label, version,
               nbad == 0 ? "BIT-EXACT" : "STALE", nbad, ref.size(), must_follow ? "" : " (informational)");
        if (must_follow && nbad != 0) {
            ok = false;
        }
    }
    ggml_free(ctx);
    return ok;
}

// Flash attention on the tiled CPU path (prefill sizes): every query row accumulates its K/V range on its own, so the
// result must be identical for every thread count. The causal mask takes the mask-interval fast path of the CPU backend,
// the sparse mask with finite values takes the generic one. n_kv = 1024 (a multiple of the 64-row KV tile) additionally
// enables the head-shared prepacked path for multi-thread runs; n_kv = 1000 exercises a padded mask.
static bool run_flash_attn_case(int nthreads, std::mt19937 & rng, int64_t n_kv) {
    const int64_t n_q = 200, DK = 128, DV = 128, n_head = 4, n_head_kv = 2;
    const int64_t n_kv_pad = (n_kv + 63) / 64 * 64; // llama.cpp pads the mask rows like this
    struct ggml_init_params ip = { 128u * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  DK,        n_q,      n_head,    1);
    struct ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  DK,        n_kv,     n_head_kv, 1);
    struct ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  DV,        n_kv,     n_head_kv, 1);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  n_kv_pad,  n_q,      1,         1);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    auto to_fp16 = [](float x) {
        ggml_fp16_t h;
        ggml_fp32_to_fp16_row(&x, &h, 1);
        return h;
    };
    for (int64_t i = 0; i < ggml_nelements(q); ++i) {
        ((float *) q->data)[i] = d(rng);
    }
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        ((ggml_fp16_t *) k->data)[i] = to_fp16(d(rng));
    }
    for (int64_t i = 0; i < ggml_nelements(v); ++i) {
        ((ggml_fp16_t *) v->data)[i] = to_fp16(d(rng));
    }
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.088f, 0.0f, 0.0f);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_fp16_t * m = (ggml_fp16_t *) mask->data;
    auto fill_mask = [&](int variant) {
        for (int64_t i = 0; i < n_q; ++i) {
            for (int64_t j = 0; j < n_kv_pad; ++j) {
                float val = -INFINITY;
                if (j < n_kv) {
                    if (variant == 0) {
                        val = j <= i ? 0.0f : -INFINITY;
                    } else if ((7 * j + 3 * i) % 5 != 0) {
                        val = 0.25f * (float) (j % 13 - 6);
                    }
                }
                m[i * n_kv_pad + j] = to_fp16(val);
            }
        }
    };

    bool ok = true;
    for (int variant = 0; variant < 2; ++variant) {
        fill_mask(variant);
        std::vector<float> ref;
        for (int t : { 1, 4, nthreads }) {
            ggml_backend_t b = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(b, t);
            memset(out->data, 0xAA, ggml_nbytes(out));
            ggml_backend_graph_compute(b, gf);
            ggml_backend_free(b);
            const float * got = (const float *) out->data;
            if (t == 1) {
                ref.assign(got, got + ggml_nelements(out));
                continue;
            }
            size_t nbad = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
                    nbad++;
                }
            }
            printf("  %-10s %s mask, %d threads vs 1 thread: %s (%zu/%zu differ)\n", "FLASH-ATTN",
                   variant == 0 ? "causal" : "sparse", t, nbad == 0 ? "IDENTICAL" : "DIFFERENT", nbad, ref.size());
            if (nbad != 0) {
                ok = false;
            }
        }
    }
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    const int nthreads = argc > 1 ? atoi(argv[1]) : 8;

    ggml_log_set(test_log_callback, &g_log_text);

    printf("cpu: avx2=%d fma=%d f16c=%d avx512=%d\n",
           ggml_cpu_has_avx2(), ggml_cpu_has_fma(), ggml_cpu_has_f16c(), ggml_cpu_has_avx512());
    std::mt19937 rng(12345);

    // needs no OpenBLAS: runs on every machine
    printf("--- flash attention on the tiled CPU path\n");
    if (!run_flash_attn_case(nthreads, rng, 1024) || !run_flash_attn_case(nthreads, rng, 1000)) {
        ++g_failures;
    }

    {
        ggml_backend_t probe = ggml_backend_cpu_init();
        if (!probe) {
            printf("cannot initialize the CPU backend\n");
            return 1;
        }
        ggml_backend_cpu_set_exact_blas(probe, 1);
        const bool enabled = ggml_backend_cpu_exact_blas_enabled();
        ggml_backend_free(probe);
        if (!enabled || !load_openblas()) {
            printf("exact BLAS path unavailable on this machine (needs OpenBLAS 0.3.25 Haswell), skipping\n");
            return g_failures == 0 ? 0 : 1;
        }
    }

    printf("exact BLAS path: n_threads=%d\n", nthreads);

    // A fresh backend per case: the ggml context of every case reuses the same memory, and a freed backend drops the
    // weight caches (without that, the next case would serve weights cached for the previous one).
    auto run_fresh = [&](const CaseMM & c, bool shared_x = false) {
        ggml_backend_t b = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(b, nthreads);
        ggml_backend_cpu_set_exact_blas(b, 1);
        run_mm_case(b, c, nthreads, rng, shared_x);
        ggml_backend_free(b);
    };

    printf("--- replica shapes (exact path vs cblas_sgemm)\n");
    for (enum ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        run_fresh({ 64, 256, 256, t, 1, 1 });
    }
    run_fresh({ 256, 1024, 1024, GGML_TYPE_Q8_0, 1, 1 });
    run_fresh({ 33, 1024, 1024, GGML_TYPE_Q4_K, 1, 1 });
    run_fresh({ 128, 1024, 1024, GGML_TYPE_Q8_0, 1, 1 }, true);  // two weights share one activation
    run_fresh({ 321, 1024, 1024, GGML_TYPE_F32, 1, 1 });  // token count that no thread partition width divides
    run_fresh({ 330, 1024, 1024, GGML_TYPE_Q8_0, 1, 1 });

    // With one thread every mul_mat takes the cblas_sgemm fallback (the replica needs at least two partitions). With more threads the
    // first replica-shaped mul_mat compares the replica with cblas_sgemm for that thread count and reports it in the log.
    if (nthreads >= 2) {
        const std::string expected = "verified bit-exact for " + std::to_string(nthreads) + " threads";
        const bool verified = g_log_text.find(expected) != std::string::npos;
        printf("  %-10s self-check of the replica ran and passed for %d threads: %s\n", "SELF-CHECK", nthreads, verified ? "YES" : "NO");
        if (!verified) {
            ++g_failures;
        }
    }

    printf("--- fallback shapes (exact path vs cblas_sgemm)\n");
    run_fresh({ 32, 64, 64, GGML_TYPE_F32, 1, 1 });     // small product: real sgemm fallback
    run_fresh({ 32, 64, 64, GGML_TYPE_Q8_0, 1, 1 });
    run_fresh({ 64, 64, 64, GGML_TYPE_F32, 1, 1 });     // M*N*K at the multi-thread threshold
    run_fresh({ 40, 48, 4096, GGML_TYPE_Q8_0, 1, 1 });  // N too small for the replica at 8 threads
    run_fresh({ 32, 128, 20992, GGML_TYPE_Q8_0, 1, 1 }); // K above MAX_CHUNKS * GEMM_Q
    run_fresh({ 48, 2000, 512, GGML_TYPE_F16, 1, 2 });  // multi-plane / broadcast
    run_fresh({ 48, 2000, 512, GGML_TYPE_F16, 2, 2 });
    run_fresh({ 48, 2000, 512, GGML_TYPE_F32, 2, 4 });

    printf("--- model swap inside one process (stale weight cache check)\n");
    run_model_swap_case(nthreads, rng);

    printf("--- weights rewritten in place inside one backend\n");
    {
        ggml_backend_t b = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(b, nthreads);
        ggml_backend_cpu_set_exact_blas(b, 1);
        bool ok = true;
        ok &= run_inplace_weight_case(b, GGML_TENSOR_FLAG_INPUT, false, "graph input", nthreads, rng);
        ok &= run_inplace_weight_case(b, GGML_TENSOR_FLAG_PARAM, false, "parameter", nthreads, rng);
        ok &= run_inplace_weight_case(b, 0, true, "weight, caches dropped before the second pass", nthreads, rng);
        run_inplace_weight_case(b, 0, false, "weight, caches kept", nthreads, rng);
        if (!ok) {
            ++g_failures;
        }
        ggml_backend_free(b);
    }

    printf("failures: %d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
