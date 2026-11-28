#include "aphelion/kernels.hpp"
#include <cmath>

namespace aphelion {
namespace {

__device__ __forceinline__ float to_f32(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

#ifdef APHELION_BF16
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
#endif

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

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

    // Accumulate sum of squares in FP32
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

    // Compute row dot product: sum_c (dy_c * w_c * x_c)
    float dot = 0.0f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float dy_v = to_f32(dy_row[c]);
        float x_v  = to_f32(x_row[c]);
        float w_v  = to_f32(w[c]);
        dot += dy_v * w_v * x_v;
    }

    float mean_dot = block_reduce_sum(dot) * inv_rms / static_cast<float>(C);

    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float dy_v = to_f32(dy_row[c]);
        float x_v  = to_f32(x_row[c]);
        float w_v  = to_f32(w[c]);
        float x_hat = x_v * inv_rms;

        float dx_v = inv_rms * (dy_v * w_v - x_hat * mean_dot);
        dx_row[c]  = from_f32<scalar_t>(dx_v);

        atomicAdd(&dw[c], dy_v * x_hat);
    }
}

} // namespace

void rmsnorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                     const scalar_t* w, int64_t N, int64_t C, float eps,
                     cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    rmsnorm_forward_kernel<<<static_cast<unsigned int>(N), kBlockSize, 0, stream>>>(
        out, rstd, x, w, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_backward(scalar_t* dx, float* dw, const scalar_t* dy,
                      const scalar_t* x, const scalar_t* w, const float* rstd,
                      int64_t N, int64_t C, cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    CUDA_CHECK(cudaMemsetAsync(dw, 0, static_cast<size_t>(C) * sizeof(float), stream));
    rmsnorm_backward_kernel<<<static_cast<unsigned int>(N), kBlockSize, 0, stream>>>(
        dx, dw, dy, x, w, rstd, C);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion