#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_compute_params;

// A CPU backend switched the exact path on (enabled != 0) or off.
// Switching it off drops every cached weight copy: the cache keys are data addresses, which may be recycled once the weights are gone.
// Only leaf tensors that are neither graph inputs nor parameters are cached. Callers that free or replace such weights while a backend keeps
// the path on must call ggml_cpu_exact_blas_drop_weights, otherwise the stale copies keep being used.
void ggml_cpu_exact_blas_backend_notify(int enabled);

// Drops every cached weight copy while the path stays enabled (see above).
void ggml_cpu_exact_blas_drop_weights(void);

// Locks (locked != 0) or unlocks the mutex that guards the process-wide OpenBLAS thread count, shared with the
// ggml-blas backend so its cblas_sgemm calls cannot interleave with the exact path's set/sgemm/restore.
void ggml_cpu_exact_blas_blas_thread_lock(int locked);

// True when a CPU backend has the exact path switched on and the OpenBLAS runtime it needs is available on this machine.
// The replicated driver is compared with the real cblas_sgemm once per thread count before its first use; on a difference the real call is used.
bool ggml_cpu_exact_blas_is_enabled(void);

// Bit-exact OpenBLAS sgemm orchestration for large f32-output mul_mat ops.
// Returns true when a CPU backend enabled the path and the op would have been claimed by the BLAS backend.
bool ggml_cpu_exact_blas_eligible(const struct ggml_tensor * dst);

// Extra per-graph work buffer bytes required by the exact BLAS path (0 while no CPU backend enabled it).
size_t ggml_cpu_exact_blas_workspace_size(const struct ggml_tensor * dst);

// Cooperative (all threads must call) mul_mat implementation. Reproduces the
// exact floating-point operation sequence of the system OpenBLAS sgemm call
// that the BLAS backend used to perform for this shape.
void ggml_cpu_exact_blas_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// Same as above, but fuses the following elementwise node (GLU or ADD) into this GEMM epilogue when
// this node is one of its inputs and the other input is already computed: the elementwise output
// is written directly instead of the current mul_mat output tensor. Cooperative (all threads call).
void ggml_cpu_exact_blas_mul_mat_epi(const struct ggml_compute_params * params, struct ggml_tensor * dst, struct ggml_tensor * epi);

// Advances the per-graph epoch used to invalidate cached packed activations.
void ggml_cpu_exact_blas_epoch_advance(void);

// Invalidates the packed activation cache after any op that may write the memory a later mul_mat reads.
void ggml_cpu_exact_blas_invalidate_activation_cache(void);

#ifdef __cplusplus
}
#endif
