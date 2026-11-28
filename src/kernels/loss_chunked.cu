#include "aphelion/kernels.hpp"
#include <cfloat>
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

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void ce_loss_and_dlogits_kernel(scalar_t* __restrict__ logits,
                                           float* __restrict__ loss_acc,
                                           const int32_t* __restrict__ targets,
                                           int64_t row_start, int64_t rows,
                                           int64_t V, float inv_total_rows) {
    __shared__ float s_buf[32];
    int64_t r = blockIdx.x;
    if (r >= rows) return;

    scalar_t* row_logits = logits + r * V;
    int32_t tgt = targets[row_start + r];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float local_max = -FLT_MAX;
    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, to_f32(row_logits[v]));
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();

    float max_val = -FLT_MAX;
    if (wid == 0) {
        float m = (lane < nwarps) ? s_buf[lane] : -FLT_MAX;
        max_val = warp_reduce_max(m);
        if (lane == 0) s_buf[0] = max_val;
    }
    __syncthreads();
    max_val = s_buf[0];

    float local_sum = 0.0f;
    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        local_sum += expf(to_f32(row_logits[v]) - max_val);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_buf[wid] = local_sum;
    __syncthreads();

    float sum_exp = 0.0f;
    if (wid == 0) {
        float s = (lane < nwarps) ? s_buf[lane] : 0.0f;
        sum_exp = warp_reduce_sum(s);
        if (lane == 0) s_buf[0] = sum_exp;
    }
    __syncthreads();
    sum_exp = s_buf[0];

    float inv_sum = 1.0f / sum_exp;
    float log_prob_tgt = (to_f32(row_logits[tgt]) - max_val) - logf(sum_exp);
    if (threadIdx.x == 0) {
        atomicAdd(loss_acc, -log_prob_tgt * inv_total_rows);
    }

    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(to_f32(row_logits[v]) - max_val) * inv_sum;
        float grad = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_total_rows;
        row_logits[v] = from_f32<scalar_t>(grad);
    }
}

__global__ void accum_d_w_kernel(scalar_t* __restrict__ dst,
                                 const scalar_t* __restrict__ add,
                                 int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        dst[i] = from_f32<scalar_t>(to_f32(dst[i]) + to_f32(add[i]));
    }
}

} // namespace

void chunked_ce_forward_backward(const BlasContext& ctx, float* loss_out,
                                 scalar_t* d_h, scalar_t* d_w_emb,
                                 scalar_t* logits_scratch, scalar_t* d_w_scratch,
                                 const scalar_t* h, const scalar_t* w_emb,
                                 const int32_t* targets, int64_t N, int64_t D,
                                 int64_t V, int64_t chunk_rows,
                                 cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_w_emb, 0, static_cast<size_t>(V * D) * sizeof(scalar_t), stream));

    float inv_n = 1.0f / static_cast<float>(N);
    unsigned int dw_grid = static_cast<unsigned int>((V * D + 255) / 256);

    for (int64_t start = 0; start < N; start += chunk_rows) {
        int64_t rows = (start + chunk_rows <= N) ? chunk_rows : (N - start);
        const scalar_t* h_chunk = h + start * D;
        scalar_t* dh_chunk = d_h + start * D;

        // Compute chunk logits [rows, V] = h_chunk [rows, D] @ w_emb [V, D]^T
        gemm_forward(ctx, logits_scratch, h_chunk, w_emb, rows, V, D, stream);

        // Compute cross-entropy loss and overwrite logits_scratch with d_logits [rows, V]
        ce_loss_and_dlogits_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
            logits_scratch, loss_out, targets, start, rows, V, inv_n);
        CUDA_CHECK(cudaGetLastError());

        // Compute d_h_chunk [rows, D] and chunk d_w_scratch [V, D] via GEMM
        gemm_backward(ctx, dh_chunk, d_w_scratch, logits_scratch, h_chunk, w_emb,
                      rows, V, D, false, stream);

        // Accumulate chunk weight gradients into d_w_emb
        accum_d_w_kernel<<<dw_grid, 256, 0, stream>>>(d_w_emb, d_w_scratch, V * D);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace aphelion