#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_compute_params;

// A CPU backend switched the exact path on (enabled != 0) or off.
// Cached copies are dropped when the last CPU backend switches the path off. Model and LoRA adapters drop their own cached copies by buffer range on destruction, so buffers freed while another exact backend is live are not reused with stale entries.
void ggml_cpu_exact_blas_backend_notify(int enabled);

// Drops every cached weight copy while the path stays enabled (see above).
void ggml_cpu_exact_blas_drop_weights(void);

// Drops only the cached weight copies whose source data address falls inside [bases[r], bases[r] + sizes[r]).
void ggml_cpu_exact_blas_drop_weight_ranges(const void * const * bases, const size_t * sizes, size_t n_ranges);

// Locks (locked != 0) or unlocks the mutex that guards the process-wide OpenBLAS thread count, shared with the ggml-blas backend so its cblas_sgemm calls cannot interleave with the exact path's set/sgemm/restore.
void ggml_cpu_exact_blas_blas_thread_lock(int locked);

// True when a CPU backend has the exact path switched on and the OpenBLAS runtime it needs is available on this machine.
// The replicated driver is compared with the real cblas_sgemm once per thread count before its first use; on a difference the real call is used.
bool ggml_cpu_exact_blas_is_enabled(void);

// Bit-exact OpenBLAS sgemm orchestration for large f32-output mul_mat ops.
// Returns true when a CPU backend enabled the path and the op would have been claimed by the BLAS backend.
bool ggml_cpu_exact_blas_eligible(const struct ggml_tensor * dst);

// Extra per-graph work buffer bytes required by the exact BLAS path (0 while no CPU backend enabled it).
size_t ggml_cpu_exact_blas_workspace_size(const struct ggml_tensor * dst);

// Cooperative (all threads must call) mul_mat implementation. Reproduces the exact floating-point operation sequence of the system OpenBLAS sgemm call that the BLAS backend used to perform for this shape.
void ggml_cpu_exact_blas_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// Same as above, but fuses the following elementwise node (GLU or ADD) into this GEMM epilogue when this node is one of its inputs and the other input is already computed: the elementwise output is written directly instead of the current mul_mat output tensor. Cooperative (all threads call).
void ggml_cpu_exact_blas_mul_mat_epi(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi);

// Same as above with an additional elementwise MUL consumer of `epi` fused into the epilogue.
void ggml_cpu_exact_blas_mul_mat_epi2(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi, struct ggml_tensor * epi2);

// Runs up to 3 independent plain mul_mat nodes that share the same src1 activation tensor in one cooperative call: one setup barrier, one graph barrier, and their task tails overlap. Falls back to the normal per-node path on the first (warmup) call when weights are not packed yet.
int ggml_cpu_exact_blas_mul_mat_multi(const struct ggml_compute_params * params, struct ggml_tensor ** dsts,
                                     struct ggml_tensor ** epis, unsigned wait_mask, int n);

// Advances the per-graph epoch used to invalidate cached packed activations.
void ggml_cpu_exact_blas_epoch_advance(void);

// Invalidates the packed activation cache after any op that may write the memory a later mul_mat reads.
void ggml_cpu_exact_blas_invalidate_activation_cache(void);

#ifdef __cplusplus
}
#endif
