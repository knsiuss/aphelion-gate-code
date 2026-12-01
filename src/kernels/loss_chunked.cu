#include "aphelion/kernels.hpp"
#include <cfloat>
#include <cmath>

namespace aphelion {
namespace {

__global__ void ce_loss_only_kernel(const scalar_t* __restrict__ logits,
                                    float* __restrict__ loss_acc,
                                    const int32_t* __restrict__ targets,
                                    int64_t row_start, int64_t rows,
                                    int64_t V, float inv_total_rows) {
    __shared__ float s_buf[32];
    int64_t r = blockIdx.x;
    if (r >= rows) return;

    int32_t tgt = targets[row_start + r];
    if (tgt < 0 || tgt >= V) return;

    const scalar_t* row_logits = logits + r * V;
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

    if (threadIdx.x == 0) {
        float log_prob_tgt = (to_f32(row_logits[tgt]) - max_val) - logf(sum_exp);
        atomicAdd(loss_acc, -log_prob_tgt * inv_total_rows);
    }
}

__global__ void ce_loss_and_dlogits_kernel(scalar_t* __restrict__ logits,
                                           float* __restrict__ loss_acc,
                                           const int32_t* __restrict__ targets,
                                           int64_t row_start, int64_t rows,
                                           int64_t V, float inv_total_rows,
                                           float grad_scale_val) {
    __shared__ float s_buf[32];
    int64_t r = blockIdx.x;
    if (r >= rows) return;

    int32_t tgt = targets[row_start + r];
    if (tgt < 0 || tgt >= V) return;

    scalar_t* row_logits = logits + r * V;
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

    float eff_scale = inv_total_rows * grad_scale_val;
    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(to_f32(row_logits[v]) - max_val) * inv_sum;
        float grad = (p - ((v == tgt) ? 1.0f : 0.0f)) * eff_scale;
        row_logits[v] = from_f32<scalar_t>(grad);
    }
}

} // namespace

void chunked_ce_forward_only(const BlasContext& ctx, float* loss_out,
                             scalar_t* logits_scratch,
                             const scalar_t* h, const scalar_t* w_emb,
                             const int32_t* targets, int64_t N, int64_t D,
                             int64_t V, int64_t chunk_rows,
                             cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
    float inv_n = 1.0f / static_cast<float>(N);

    for (int64_t start = 0; start < N; start += chunk_rows) {
        int64_t rows = (start + chunk_rows <= N) ? chunk_rows : (N - start);
        const scalar_t* h_chunk = h + start * D;
        gemm_forward(ctx, logits_scratch, h_chunk, w_emb, rows, V, D, stream);
        ce_loss_only_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
            logits_scratch, loss_out, targets, start, rows, V, inv_n);
        CUDA_CHECK(cudaGetLastError());
    }
}

void chunked_ce_forward_backward(const BlasContext& ctx, float* loss_out,
                                 scalar_t* d_h, float* d_w_emb,
                                 scalar_t* logits_scratch, float* /*d_w_scratch*/,
                                 const scalar_t* h, const scalar_t* w_emb,
                                 const int32_t* targets, int64_t N, int64_t D,
                                 int64_t V, int64_t chunk_rows,
                                 cudaStream_t stream,
                                 bool accum_dw,
                                 float loss_scale) {
    CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
    if (!accum_dw) {
        CUDA_CHECK(cudaMemsetAsync(d_w_emb, 0, static_cast<size_t>(V * D) * sizeof(float), stream));
    }

    float inv_n = 1.0f / static_cast<float>(N);
    for (int64_t start = 0; start < N; start += chunk_rows) {
        int64_t rows = (start + chunk_rows <= N) ? chunk_rows : (N - start);
        const scalar_t* h_chunk = h + start * D;
        scalar_t* dh_chunk = d_h + start * D;

        gemm_forward(ctx, logits_scratch, h_chunk, w_emb, rows, V, D, stream);
        ce_loss_and_dlogits_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
            logits_scratch, loss_out, targets, start, rows, V, inv_n, loss_scale);
        CUDA_CHECK(cudaGetLastError());

        // Accumulate d_w_emb directly in-place into d_w_emb (saves 201 MiB on 200M)
        bool chunk_accum = accum_dw || (start > 0);
        gemm_backward(ctx, dh_chunk, d_w_emb, logits_scratch, h_chunk, w_emb,
                      rows, V, D, chunk_accum, stream);
    }
}

} // namespace aphelion
