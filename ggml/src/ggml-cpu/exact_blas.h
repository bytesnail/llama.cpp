#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_compute_params;

// Bit-exact OpenBLAS sgemm orchestration for large f32-output mul_mat ops.
// Returns true when the op would have been claimed by the BLAS backend.
bool ggml_cpu_exact_blas_eligible(const struct ggml_tensor * dst);

// Extra per-graph work buffer bytes required by the exact BLAS path.
size_t ggml_cpu_exact_blas_workspace_size(const struct ggml_tensor * dst);

// Cooperative (all threads must call) mul_mat implementation. Reproduces the
// exact floating-point operation sequence of the system OpenBLAS sgemm call
// that the BLAS backend used to perform for this shape.
void ggml_cpu_exact_blas_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// Advances the per-graph epoch used to invalidate cached packed activations.
void ggml_cpu_exact_blas_epoch_advance(void);

// Invalidates the packed activation cache after a non-matching mul_mat op.
void ggml_cpu_exact_blas_invalidate_activation_cache(void);

#ifdef __cplusplus
}
#endif
