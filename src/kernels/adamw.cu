#include "aphelion/kernels.hpp"
#include <cmath>

namespace aphelion {
namespace {

__global__ void adamw_kernel(float* __restrict__ param,
                             float* __restrict__ m,
                             float* __restrict__ v,
                             const float* __restrict__ grad,
                             int64_t numel, float lr, float beta1,
                             float beta2, float eps, float weight_decay,
                             float inv_bc1, float inv_bc2) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;

    float g = grad[i];
    float m_new = beta1 * m[i] + (1.0f - beta1) * g;
    float v_new = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = m_new;
    v[i] = v_new;

    float m_hat = m_new * inv_bc1;
    float v_hat = v_new * inv_bc2;

    float p = param[i];
    p = p - lr * weight_decay * p;
    p = p - lr * (m_hat / (sqrtf(v_hat) + eps));
    param[i] = p;
}

} // namespace

void adamw_step(float* param, float* m, float* v, const float* grad,
                int64_t numel, float lr, float beta1, float beta2,
                float eps, float weight_decay, int step,
                cudaStream_t stream) {
    if (numel <= 0) return;
    if (step < 1) step = 1;
    constexpr int kBlockSize = 256;
    unsigned int grid = static_cast<unsigned int>((numel + kBlockSize - 1) / kBlockSize);
    float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, step));
    float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, step));
    adamw_kernel<<<grid, kBlockSize, 0, stream>>>(
        param, m, v, grad, numel, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_bc2);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion