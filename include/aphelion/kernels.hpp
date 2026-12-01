#pragma once

#include "aphelion/cuda_utils.hpp"
#include "aphelion/precision.hpp"
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace aphelion {

struct BlasPlanCache;

struct BlasContext {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    BlasPlanCache* cache = nullptr;

    void init(void* workspace_ptr, size_t bytes);
    void destroy();
};

void rmsnorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                     const scalar_t* w, int64_t N, int64_t C, float eps,
                     cudaStream_t stream = nullptr);

void rmsnorm_residual_forward(scalar_t* out, scalar_t* residual_out, float* rstd,
                              const scalar_t* a, const scalar_t* b,
                              const scalar_t* w, int64_t N, int64_t C, float eps,
                              cudaStream_t stream = nullptr);

void rmsnorm_backward(scalar_t* dx, float* dw, const scalar_t* dy,
                      const scalar_t* x, const scalar_t* w, const float* rstd,
                      int64_t N, int64_t C, cudaStream_t stream = nullptr);

void gemm_forward(const BlasContext& ctx, scalar_t* y, const scalar_t* x,
                  const scalar_t* w, int64_t M, int64_t N, int64_t K,
                  cudaStream_t stream = nullptr);

void gemm_backward(const BlasContext& ctx, scalar_t* dx, float* dw,
                   const scalar_t* dy, const scalar_t* x, const scalar_t* w,
                   int64_t M, int64_t N, int64_t K, bool accum_dw = false,
                   cudaStream_t stream = nullptr);

void swiglu_forward(scalar_t* out, const scalar_t* gate, const scalar_t* up,
                    int64_t numel, cudaStream_t stream = nullptr);

void swiglu_backward(scalar_t* d_gate, scalar_t* d_up, const scalar_t* d_out,
                     const scalar_t* gate, const scalar_t* up, int64_t numel,
                     cudaStream_t stream = nullptr);

void rope_precompute_cos_sin(float* cos_tbl, float* sin_tbl,
                             int64_t max_t, int64_t D, float theta,
                             cudaStream_t stream = nullptr);

void rope_qknorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                         const scalar_t* w, int64_t B, int64_t T, int64_t H,
                         int64_t D, float eps, float theta,
                         cudaStream_t stream = nullptr,
                         const float* cos_tbl = nullptr,
                         const float* sin_tbl = nullptr);

void rope_qknorm_backward(scalar_t* dx, float* dw, const scalar_t* dout,
                          const scalar_t* x, const scalar_t* w, const float* rstd,
                          int64_t B, int64_t T, int64_t H, int64_t D, float theta,
                          cudaStream_t stream = nullptr,
                          const float* cos_tbl = nullptr,
                          const float* sin_tbl = nullptr);

void attention_forward(scalar_t* out, float* lse, const scalar_t* q,
                       const scalar_t* k, const scalar_t* v, int64_t B, int64_t T,
                       int64_t H_q, int64_t H_kv, int64_t D, int64_t prefix_len,
                       int64_t window_size = 0, cudaStream_t stream = nullptr);

void attention_backward(scalar_t* dq, scalar_t* dk, scalar_t* dv, float* delta_buf,
                        const scalar_t* dout, const scalar_t* out, const scalar_t* q,
                        const scalar_t* k, const scalar_t* v, const float* lse,
                        int64_t B, int64_t T, int64_t H_q, int64_t H_kv, int64_t D,
                        int64_t prefix_len, int64_t window_size = 0,
                        cudaStream_t stream = nullptr);

void chunked_ce_forward_only(const BlasContext& ctx, float* loss_out,
                             scalar_t* logits_scratch,
                             const scalar_t* h, const scalar_t* w_emb,
                             const int32_t* targets, int64_t N, int64_t D,
                             int64_t V, int64_t chunk_rows,
                             cudaStream_t stream = nullptr);

void chunked_ce_forward_backward(const BlasContext& ctx, float* loss_out,
                                 scalar_t* d_h, float* d_w_emb,
                                 scalar_t* logits_scratch, float* d_w_scratch,
                                 const scalar_t* h, const scalar_t* w_emb,
                                 const int32_t* targets, int64_t N, int64_t D,
                                 int64_t V, int64_t chunk_rows,
                                 cudaStream_t stream = nullptr,
                                 bool accum_dw = false,
                                 float loss_scale = 1.0f);

void adamw_step(float* param, float* m, float* v, const float* grad,
                int64_t numel, float lr, float beta1, float beta2,
                float eps, float weight_decay, int step,
                cudaStream_t stream = nullptr);

void grad_norm_sq_accum(float* d_norm_sq, const float* grad, int64_t numel,
                        cudaStream_t stream = nullptr);

void grad_scale(float* grad, int64_t numel, float scale,
                cudaStream_t stream = nullptr);

} // namespace aphelion
