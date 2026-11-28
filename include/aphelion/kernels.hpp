#pragma once

#include "aphelion/cuda_utils.hpp"
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace aphelion {

struct BlasContext {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;

    void init(void* workspace_ptr, size_t bytes);
    void destroy();
};

// RMSNorm: out [N, C], rstd [N] (FP32), x [N, C], w [C]
void rmsnorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                     const scalar_t* w, int64_t N, int64_t C, float eps,
                     cudaStream_t stream = nullptr);

void rmsnorm_backward(scalar_t* dx, float* dw, const scalar_t* dy,
                      const scalar_t* x, const scalar_t* w, const float* rstd,
                      int64_t N, int64_t C, cudaStream_t stream = nullptr);

// Row-major Linear GEMM: Y [M, N] = X [M, K] @ W^T [K, N], where W is [N, K]
void gemm_forward(const BlasContext& ctx, scalar_t* y, const scalar_t* x,
                  const scalar_t* w, int64_t M, int64_t N, int64_t K,
                  cudaStream_t stream = nullptr);

// dX [M, K] = dY [M, N] @ W [N, K]; dW [N, K] = dY^T [N, M] @ X [M, K]
void gemm_backward(const BlasContext& ctx, scalar_t* dx, scalar_t* dw,
                   const scalar_t* dy, const scalar_t* x, const scalar_t* w,
                   int64_t M, int64_t N, int64_t K, bool accum_dw = false,
                   cudaStream_t stream = nullptr);

// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_forward(scalar_t* out, const scalar_t* gate, const scalar_t* up,
                    int64_t numel, cudaStream_t stream = nullptr);

void swiglu_backward(scalar_t* d_gate, scalar_t* d_up, const scalar_t* d_out,
                     const scalar_t* gate, const scalar_t* up, int64_t numel,
                     cudaStream_t stream = nullptr);

} // namespace aphelion