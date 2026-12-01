#include "aphelion/kernels.hpp"
#include <cmath>

namespace aphelion {
namespace {

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) shared[0] = val;
    __syncthreads();
    return shared[0];
}

__global__ void rmsnorm_forward_kernel(scalar_t* __restrict__ out,
                                       float* __restrict__ rstd,
                                       const scalar_t* __restrict__ x,
                                       const scalar_t* __restrict__ w,
                                       int64_t C, float eps) {
    int64_t row = blockIdx.x;
    const scalar_t* x_row = x + row * C;
    scalar_t* out_row     = out + row * C;

    float sum_sq = 0.0f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float v = to_f32(x_row[c]);
        sum_sq += v * v;
    }

    float total_sq = block_reduce_sum(sum_sq);
    float inv_rms  = rsqrtf(total_sq / static_cast<float>(C) + eps);
    if (threadIdx.x == 0) rstd[row] = inv_rms;

    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float y = to_f32(x_row[c]) * inv_rms * to_f32(w[c]);
        out_row[c] = from_f32<scalar_t>(y);
    }
}

__global__ void rmsnorm_residual_forward_kernel(scalar_t* __restrict__ out,
                                                scalar_t* __restrict__ residual_out,
                                                float* __restrict__ rstd,
                                                const scalar_t* __restrict__ a,
                                                const scalar_t* __restrict__ b,
                                                const scalar_t* __restrict__ w,
                                                int64_t C, float eps) {
    int64_t row = blockIdx.x;
    const scalar_t* a_row = a + row * C;
    const scalar_t* b_row = b + row * C;
    scalar_t* res_row     = residual_out + row * C;
    scalar_t* out_row     = out + row * C;

    float sum_sq = 0.0f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float r = to_f32(a_row[c]) + to_f32(b_row[c]);
        res_row[c] = from_f32<scalar_t>(r);
        sum_sq += r * r;
    }

    float total_sq = block_reduce_sum(sum_sq);
    float inv_rms  = rsqrtf(total_sq / static_cast<float>(C) + eps);
    if (threadIdx.x == 0) rstd[row] = inv_rms;

    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float y = to_f32(res_row[c]) * inv_rms * to_f32(w[c]);
        out_row[c] = from_f32<scalar_t>(y);
    }
}

__global__ void rmsnorm_backward_kernel(scalar_t* __restrict__ dx,
                                        float* __restrict__ dw,
                                        const scalar_t* __restrict__ dy,
                                        const scalar_t* __restrict__ x,
                                        const scalar_t* __restrict__ w,
                                        const float* __restrict__ rstd,
                                        int64_t C) {
    int64_t row = blockIdx.x;
    const scalar_t* dy_row = dy + row * C;
    const scalar_t* x_row  = x + row * C;
    scalar_t* dx_row       = dx + row * C;
    float inv_rms          = rstd[row];

    float dot = 0.0f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        dot += to_f32(dy_row[c]) * to_f32(w[c]) * to_f32(x_row[c]);
    }

    float mean_dot = block_reduce_sum(dot) * inv_rms / static_cast<float>(C);

    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float dy_v  = to_f32(dy_row[c]);
        float x_v   = to_f32(x_row[c]);
        float w_v   = to_f32(w[c]);
        float x_hat = x_v * inv_rms;

        dx_row[c] = from_f32<scalar_t>(inv_rms * (dy_v * w_v - x_hat * mean_dot));
        atomicAdd(&dw[c], dy_v * x_hat);
    }
}

} // namespace

void rmsnorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                     const scalar_t* w, int64_t N, int64_t C, float eps,
                     cudaStream_t stream) {
    if (N <= 0 || C <= 0) return;
    rmsnorm_forward_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
        out, rstd, x, w, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_residual_forward(scalar_t* out, scalar_t* residual_out, float* rstd,
                              const scalar_t* a, const scalar_t* b,
                              const scalar_t* w, int64_t N, int64_t C, float eps,
                              cudaStream_t stream) {
    if (N <= 0 || C <= 0) return;
    rmsnorm_residual_forward_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
        out, residual_out, rstd, a, b, w, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_backward(scalar_t* dx, float* dw, const scalar_t* dy,
                      const scalar_t* x, const scalar_t* w, const float* rstd,
                      int64_t N, int64_t C, cudaStream_t stream) {
    if (N <= 0 || C <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(dw, 0, static_cast<size_t>(C) * sizeof(float), stream));
    rmsnorm_backward_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
        dx, dw, dy, x, w, rstd, C);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion
