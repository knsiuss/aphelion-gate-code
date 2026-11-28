#include "aphelion/kernels.hpp"

namespace aphelion {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void grad_norm_sq_kernel(float* __restrict__ norm_sq,
                                    const float* __restrict__ grad,
                                    int64_t numel) {
    __shared__ float s_sum[32];
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    float local = 0.0f;
    for (int64_t i = idx; i < numel; i += stride) {
        float v = grad[i];
        local += v * v;
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    local = warp_reduce_sum(local);
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();

    if (wid == 0) {
        float val = (lane < nwarps) ? s_sum[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) atomicAdd(norm_sq, val);
    }
}

__global__ void grad_scale_kernel(float* __restrict__ grad, int64_t numel, float scale) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) grad[i] *= scale;
}

} // namespace

void grad_norm_sq_accum(float* d_norm_sq, const float* grad, int64_t numel,
                        cudaStream_t stream) {
    int64_t blocks = (numel + 255) / 256;
    if (blocks > 1024) blocks = 1024;
    grad_norm_sq_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        d_norm_sq, grad, numel);
    CUDA_CHECK(cudaGetLastError());
}

void grad_scale(float* grad, int64_t numel, float scale, cudaStream_t stream) {
    unsigned int blocks = static_cast<unsigned int>((numel + 255) / 256);
    grad_scale_kernel<<<blocks, 256, 0, stream>>>(grad, numel, scale);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion