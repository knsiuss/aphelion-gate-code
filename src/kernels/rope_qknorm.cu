#include "aphelion/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace aphelion {
namespace {

void check_rope_dim(int64_t D) {
    if (D <= 0 || D > 128 || (D & 1) != 0) {
        std::fprintf(stderr, "[RoPE ERROR] Unsupported head_dim=%lld (must be even and <= 128)\n",
                     static_cast<long long>(D));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void rope_precompute_kernel(float* __restrict__ cos_tbl,
                                       float* __restrict__ sin_tbl,
                                       int64_t max_t, int64_t D, float theta) {
    int64_t half = D >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= max_t * half) return;
    int64_t t = idx / half;
    int64_t i = idx % half;
    float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(D));
    float angle = static_cast<float>(t) * freq;
    cos_tbl[idx] = cosf(angle);
    sin_tbl[idx] = sinf(angle);
}

__device__ __forceinline__ void load_cos_sin(const float* __restrict__ cos_tbl,
                                             const float* __restrict__ sin_tbl,
                                             int64_t t, int64_t i, int64_t half,
                                             int64_t D, float theta,
                                             float& c, float& s) {
    if (cos_tbl != nullptr && sin_tbl != nullptr) {
        int64_t off = t * half + i;
        c = cos_tbl[off];
        s = sin_tbl[off];
    } else {
        float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(D));
        float angle = static_cast<float>(t) * freq;
        c = cosf(angle);
        s = sinf(angle);
    }
}

__global__ void rope_qknorm_forward_kernel(scalar_t* __restrict__ out,
                                           float* __restrict__ rstd,
                                           const scalar_t* __restrict__ x,
                                           const scalar_t* __restrict__ w,
                                           const float* __restrict__ cos_tbl,
                                           const float* __restrict__ sin_tbl,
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
        float c = 0.0f, s = 0.0f;
        load_cos_sin(cos_tbl, sin_tbl, t, i, half, D, theta, c, s);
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
                                            const float* __restrict__ cos_tbl,
                                            const float* __restrict__ sin_tbl,
                                            int64_t T, int64_t H, int64_t D,
                                            float theta) {
    int64_t row = blockIdx.x;
    int64_t t = (row / H) % T;
    int64_t half = D >> 1;

    const scalar_t* dout_row = dout + row * D;
    const scalar_t* x_row = x + row * D;
    scalar_t* dx_row = dx + row * D;
    float inv_rms = rstd[row];

    float dot = 0.0f;
    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float c = 0.0f, s = 0.0f;
        load_cos_sin(cos_tbl, sin_tbl, t, i, half, D, theta, c, s);

        float do0 = to_f32(dout_row[i]);
        float do1 = to_f32(dout_row[i + half]);
        float dy0 = do0 * c + do1 * s;
        float dy1 = -do0 * s + do1 * c;

        dot += dy0 * to_f32(w[i]) * to_f32(x_row[i]);
        dot += dy1 * to_f32(w[i + half]) * to_f32(x_row[i + half]);
    }

    float mean_dot = warp_reduce_sum(dot) * inv_rms / static_cast<float>(D);

    for (int64_t i = threadIdx.x; i < half; i += 32) {
        float c = 0.0f, s = 0.0f;
        load_cos_sin(cos_tbl, sin_tbl, t, i, half, D, theta, c, s);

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

void rope_precompute_cos_sin(float* cos_tbl, float* sin_tbl,
                             int64_t max_t, int64_t D, float theta,
                             cudaStream_t stream) {
    check_rope_dim(D);
    if (max_t <= 0) return;
    int64_t total = max_t * (D >> 1);
    unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    rope_precompute_kernel<<<grid, 256, 0, stream>>>(cos_tbl, sin_tbl, max_t, D, theta);
    CUDA_CHECK(cudaGetLastError());
}

void rope_qknorm_forward(scalar_t* out, float* rstd, const scalar_t* x,
                         const scalar_t* w, int64_t B, int64_t T, int64_t H,
                         int64_t D, float eps, float theta,
                         cudaStream_t stream,
                         const float* cos_tbl, const float* sin_tbl) {
    check_rope_dim(D);
    unsigned int grid = static_cast<unsigned int>(B * T * H);
    rope_qknorm_forward_kernel<<<grid, 32, 0, stream>>>(
        out, rstd, x, w, cos_tbl, sin_tbl, T, H, D, eps, theta);
    CUDA_CHECK(cudaGetLastError());
}

void rope_qknorm_backward(scalar_t* dx, float* dw, const scalar_t* dout,
                          const scalar_t* x, const scalar_t* w, const float* rstd,
                          int64_t B, int64_t T, int64_t H, int64_t D, float theta,
                          cudaStream_t stream,
                          const float* cos_tbl, const float* sin_tbl) {
    check_rope_dim(D);
    unsigned int grid = static_cast<unsigned int>(B * T * H);
    CUDA_CHECK(cudaMemsetAsync(dw, 0, static_cast<size_t>(D) * sizeof(float), stream));
    rope_qknorm_backward_kernel<<<grid, 32, 0, stream>>>(
        dx, dw, dout, x, w, rstd, cos_tbl, sin_tbl, T, H, D, theta);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion
