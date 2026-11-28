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
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// One warp (32 threads) per (b, t, h) slice
__global__ void rope_qknorm_forward_kernel(scalar_t* __restrict__ out,
                                           float* __restrict__ rstd,
                                           const scalar_t* __restrict__ x,
                                           const scalar_t* __restrict__ w,
                                           int64_t T, int64_t H, int64_t D,
                                           float eps, float theta) {
    int64_t row = blockIdx.x;
    int64_t t = (row / H) % T;
    int64_t half = D >> 1;

    const scalar_t* x_row = x + row * D;
    scalar_t* out_row = out + row * D;

    float sum_sq = 0.0f;
    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float x0 = to_f32(x_row[i]);
        float x1 = to_f32(x_row[i + half]);
        sum_sq += x0 * x0 + x1 * x1;
    }

    float total_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);
    if (threadIdx.x == 0) rstd[row] = inv_rms;

    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float x0 = to_f32(x_row[i]) * inv_rms * to_f32(w[i]);
        float x1 = to_f32(x_row[i + half]) * inv_rms * to_f32(w[i + half]);

        float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(D));
        float angle = static_cast<float>(t) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        out_row[i] = from_f32<scalar_t>(x0 * c - x1 * s);
        out_row[i + half] = from_f32<scalar_t>(x0 * s + x1 * c);
    }
}

__global__ void rope_qknorm_backward_kernel(scalar_t* __restrict__ dx,
                                            float* __restrict__ dw,
                                            const scalar_t* __restrict__ dout,
                                            const scalar_t* __restrict__ x,
                                            const scalar_t* __restrict__ w,
                                            const float* __restrict__ rstd,
                                            int64_t T, int64_t H, int64_t D,
                                            float theta) {
    int64_t row = blockIdx.x;
    int64_t t = (row / H) % T;
    int64_t half = D >> 1;

    const scalar_t* dout_row = dout + row * D;
    const scalar_t* x_row = x + row * D;
    scalar_t* dx_row = dx + row * D;
    float inv_rms = rstd[row];

    // Pass 1: inverse RoPE on dout and compute dot(dy_norm * w, x)
    float dot = 0.0f;
    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(D));
        float angle = static_cast<float>(t) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        float do0 = to_f32(dout_row[i]);
        float do1 = to_f32(dout_row[i + half]);
        float dy0 = do0 * c + do1 * s;
        float dy1 = -do0 * s + do1 * c;

        dot += dy0 * to_f32(w[i]) * to_f32(x_row[i]);
        dot += dy1 * to_f32(w[i + half]) * to_f32(x_row[i + half]);
    }

    float mean_dot = warp_reduce_sum(dot) * inv_rms / static_cast<float>(D);

    // Pass 2: compute dx and accumulate dw
    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(D));
        float angle = static_cast<float>(t) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        float do0 = to_f32(dout_row[i]);
        float do1 = to_f32(dout_row[i + half]);
        float dy0 = do0 * c + do1 * s;
        float dy1 = -do0 * s + do1 * c;

        float xh0 = to_f32(x_row[i]) * inv_rms;
        float xh1 = to_f32(x_row[i + half]) * inv_rms;

        dx_row[i] = from_f32<scalar_t>(inv_rms * (dy0 * to_f32(w[i]) - xh0 * mean_dot));
        dx_row[i + half] = from_f32<scalar_t>(inv_rms * (dy1 * to_f32(w[i + half]) - xh1 * mean_dot));

        atomicAdd(&dw[i], dy0 * xh0);
        atomicAdd(&dw[i + half], dy1 * xh1);
    }
}

} // namespace

void rope_qknorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                         const scalar_t* w, int64_t B, int64_t T, int64_t H,
                         int64_t D, float eps, float theta,
                         cudaStream_t stream) {
    unsigned int grid = static_cast<unsigned int>(B * T * H);
    rope_qknorm_forward_kernel<<<grid, 32, 0, stream>>>(
        out, rstd, x, w, T, H, D, eps, theta);
    CUDA_CHECK(cudaGetLastError());
}

void rope_qknorm_backward(scalar_t* dx, float* dw, const scalar_t* dout,
                          const scalar_t* x, const scalar_t* w, const float* rstd,
                          int64_t B, int64_t T, int64_t H, int64_t D, float theta,
                          cudaStream_t stream) {
    unsigned int grid = static_cast<unsigned int>(B * T * H);
    CUDA_CHECK(cudaMemsetAsync(dw, 0, static_cast<size_t>(D) * sizeof(float), stream));
    rope_qknorm_backward_kernel<<<grid, 32, 0, stream>>>(
        dx, dw, dout, x, w, rstd, T, H, D, theta);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion