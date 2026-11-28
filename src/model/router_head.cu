#include "aphelion/router_head.hpp"
#include <cmath>

namespace aphelion {
namespace {

__global__ void add_res_kernel(scalar_t* dst, const scalar_t* a, const scalar_t* b, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = from_f32<scalar_t>(to_f32(a[i]) + to_f32(b[i]));
}

__global__ void init_norm_k(float* dst, int64_t n, float std, uint64_t seed) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = seed + static_cast<uint64_t>(i) * 2685821657736338717ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    float u1 = ((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    float u2 = ((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    dst[i] = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * cosf(6.2831853f * u2) * std;
}

__global__ void fill_k(float* dst, int64_t n, float val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void pointer_logits_kernel(float* __restrict__ logits,
                                      const scalar_t* __restrict__ q_proj,
                                      const scalar_t* __restrict__ k_proj,
                                      int64_t B, int64_t K, int64_t D, float scale) {
    int64_t bk = blockIdx.x;
    int64_t b = bk / K;
    if (b >= B) return;

    const scalar_t* qp = q_proj + b * D;
    const scalar_t* kp = k_proj + bk * D;
    float acc = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) acc += to_f32(qp[d]) * to_f32(kp[d]);

    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) logits[bk] = smem[0] * scale;
}

__global__ void pointer_ce_bwd_kernel(float* __restrict__ loss_out,
                                      float* __restrict__ d_logits,
                                      const float* __restrict__ logits,
                                      const int32_t* __restrict__ targets,
                                      int64_t B, int64_t K) {
    int64_t b = blockIdx.x;
    if (b >= B || threadIdx.x > 0) return;
    const float* row = logits + b * K;
    float* drow = d_logits + b * K;
    int32_t tgt = targets[b];

    float max_v = row[0];
    for (int64_t k = 1; k < K; ++k) max_v = fmaxf(max_v, row[k]);
    float sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) sum += expf(row[k] - max_v);
    float inv_sum = 1.0f / sum;
    float inv_b = 1.0f / static_cast<float>(B);

    float loss_b = -(row[tgt] - max_v - logf(sum)) * inv_b;
    atomicAdd(loss_out, loss_b);
    for (int64_t k = 0; k < K; ++k) {
        float p = expf(row[k] - max_v) * inv_sum;
        drow[k] = (p - (k == tgt ? 1.0f : 0.0f)) * inv_b;
    }
}

__global__ void pointer_grad_k_kernel(scalar_t* __restrict__ d_k_proj,
                                      const float* __restrict__ d_logits,
                                      const scalar_t* __restrict__ q_proj,
                                      int64_t B, int64_t K, int64_t D, float scale) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * K * D) return;
    int64_t d = idx % D;
    int64_t bk = idx / D;
    int64_t b = bk / K;
    d_k_proj[idx] = from_f32<scalar_t>(d_logits[bk] * scale * to_f32(q_proj[b * D + d]));
}

__global__ void pointer_grad_q_kernel(scalar_t* __restrict__ d_q_proj,
                                      const float* __restrict__ d_logits,
                                      const scalar_t* __restrict__ k_proj,
                                      int64_t B, int64_t K, int64_t D, float scale) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int64_t b = idx / D;
    int64_t d = idx % D;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        acc += d_logits[b * K + k] * to_f32(k_proj[(b * K + k) * D + d]);
    }
    d_q_proj[idx] = from_f32<scalar_t>(acc * scale);
}

void run_interactor_layer(const BlasContext& blas, const RouterConfig& cfg,
                          const RouterWeights& w, RouterScratch& s,
                          const scalar_t* in_x, scalar_t* out_x,
                          int64_t l, int64_t B, int64_t K, cudaStream_t stream) {
    int64_t D = cfg.d_model, D_ff = cfg.d_ff, bk = B * K;
    unsigned int g = static_cast<unsigned int>((bk * D + 255) / 256);

    rmsnorm_forward(s.norm_out, s.rstd_ln, in_x, w.cw.attn_norm + l * D, bk, D, cfg.rms_eps, stream);
    gemm_forward(blas, s.q, s.norm_out, w.cw.wq + l * D * D, bk, D, D, stream);
    gemm_forward(blas, s.k, s.norm_out, w.cw.wk + l * D * D, bk, D, D, stream);
    gemm_forward(blas, s.v, s.norm_out, w.cw.wv + l * D * D, bk, D, D, stream);

    // Full bidirectional attention without positional encoding (prefix_len = K, window = 0)
    attention_forward(s.attn_out, s.lse, s.q, s.k, s.v, B, K, cfg.n_heads, cfg.n_heads, cfg.d_head, K, 0, stream);
    gemm_forward(blas, s.proj_out, s.attn_out, w.cw.wo + l * D * D, bk, D, D, stream);
    add_res_kernel<<<g, 256, 0, stream>>>(s.saved_ffn_in, in_x, s.proj_out, bk * D);

    rmsnorm_forward(s.norm_out, s.rstd_ln + bk, s.saved_ffn_in, w.cw.ffn_norm + l * D, bk, D, cfg.rms_eps, stream);
    gemm_forward(blas, s.gate, s.norm_out, w.cw.w_gate + l * D_ff * D, bk, D_ff, D, stream);
    gemm_forward(blas, s.up, s.norm_out, w.cw.w_up + l * D_ff * D, bk, D_ff, D, stream);
    swiglu_forward(s.swiglu_out, s.gate, s.up, bk * D_ff, stream);
    gemm_forward(blas, s.proj_out, s.swiglu_out, w.cw.w_down + l * D * D_ff, bk, D, D_ff, stream);
    add_res_kernel<<<g, 256, 0, stream>>>(out_x, s.saved_ffn_in, s.proj_out, bk * D);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

size_t RouterWeights::total_floats(const RouterConfig& cfg) const {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    return static_cast<size_t>(L * (2 * D + 4 * D * D + 3 * D_ff * D) + 2 * D + 2 * D * D);
}

void RouterGrads::zero(const RouterConfig& cfg, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    CUDA_CHECK(cudaMemsetAsync(attn_norm, 0, L * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wq, 0, L * D * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wk, 0, L * D * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wv, 0, L * D * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wo, 0, L * D * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(ffn_norm, 0, L * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_gate, 0, L * D_ff * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_up, 0, L * D_ff * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_down, 0, L * D * D_ff * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(ptr_q_norm, 0, D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(ptr_k_norm, 0, D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_ptr_q, 0, D * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_ptr_k, 0, D * D * sizeof(float), stream));
}

void router_init_weights_and_grads(GpuArena& arena, const RouterConfig& cfg,
                                   RouterWeights& w, RouterGrads& g) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    auto alloc_pair = [&](int64_t n, float*& wp, float*& gp) {
        wp = arena.alloc<float>({n}).data;
        gp = arena.alloc<float>({n}).data;
    };
    alloc_pair(L * D, w.attn_norm, g.attn_norm); alloc_pair(L * D * D, w.wq, g.wq);
    alloc_pair(L * D * D, w.wk, g.wk); alloc_pair(L * D * D, w.wv, g.wv);
    alloc_pair(L * D * D, w.wo, g.wo); alloc_pair(L * D, w.ffn_norm, g.ffn_norm);
    alloc_pair(L * D_ff * D, w.w_gate, g.w_gate); alloc_pair(L * D_ff * D, w.w_up, g.w_up);
    alloc_pair(L * D * D_ff, w.w_down, g.w_down); alloc_pair(D, w.ptr_q_norm, g.ptr_q_norm);
    alloc_pair(D, w.ptr_k_norm, g.ptr_k_norm); alloc_pair(D * D, w.w_ptr_q, g.w_ptr_q);
    alloc_pair(D * D, w.w_ptr_k, g.w_ptr_k);

    auto init_n = [](float* p, int64_t n, float s, uint64_t seed) {
        init_norm_k<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(p, n, s, seed);
    };
    auto fill_1 = [](float* p, int64_t n) {
        fill_k<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(p, n, 1.0f);
    };
    fill_1(w.attn_norm, L * D); fill_1(w.ffn_norm, L * D);
    fill_1(w.ptr_q_norm, D); fill_1(w.ptr_k_norm, D);
    init_n(w.wq, L * D * D, 0.02f, 201); init_n(w.wk, L * D * D, 0.02f, 202);
    init_n(w.wv, L * D * D, 0.02f, 203); init_n(w.wo, L * D * D, 0.014f, 204);
    init_n(w.w_gate, L * D_ff * D, 0.02f, 205); init_n(w.w_up, L * D_ff * D, 0.02f, 206);
    init_n(w.w_down, L * D * D_ff, 0.014f, 207);
    init_n(w.w_ptr_q, D * D, 0.02f, 208); init_n(w.w_ptr_k, D * D, 0.02f, 209);
    CUDA_CHECK(cudaGetLastError());

    router_alloc_compute_weights(arena, cfg, w, w.cw);
}

void router_alloc_compute_weights(GpuArena& arena, const RouterConfig& cfg,
                                  const RouterWeights& master, RouterComputeWeights& cw) {
    if constexpr (!kUseBf16) {
        // FP32 build: the compute view is the master storage, retyped so the
        // bf16 branch below still type-checks when it is discarded.
        cw.attn_norm = reinterpret_cast<scalar_t*>(master.attn_norm);
        cw.wq = reinterpret_cast<scalar_t*>(master.wq);
        cw.wk = reinterpret_cast<scalar_t*>(master.wk);
        cw.wv = reinterpret_cast<scalar_t*>(master.wv);
        cw.wo = reinterpret_cast<scalar_t*>(master.wo);
        cw.ffn_norm = reinterpret_cast<scalar_t*>(master.ffn_norm);
        cw.w_gate = reinterpret_cast<scalar_t*>(master.w_gate);
        cw.w_up = reinterpret_cast<scalar_t*>(master.w_up);
        cw.w_down = reinterpret_cast<scalar_t*>(master.w_down);
        cw.ptr_q_norm = reinterpret_cast<scalar_t*>(master.ptr_q_norm);
        cw.ptr_k_norm = reinterpret_cast<scalar_t*>(master.ptr_k_norm);
        cw.w_ptr_q = reinterpret_cast<scalar_t*>(master.w_ptr_q);
        cw.w_ptr_k = reinterpret_cast<scalar_t*>(master.w_ptr_k);
    } else {
        int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
        cw.attn_norm = arena.alloc<scalar_t>({L * D}).data;
        cw.wq = arena.alloc<scalar_t>({L * D * D}).data;
        cw.wk = arena.alloc<scalar_t>({L * D * D}).data;
        cw.wv = arena.alloc<scalar_t>({L * D * D}).data;
        cw.wo = arena.alloc<scalar_t>({L * D * D}).data;
        cw.ffn_norm = arena.alloc<scalar_t>({L * D}).data;
        cw.w_gate = arena.alloc<scalar_t>({L * D_ff * D}).data;
        cw.w_up = arena.alloc<scalar_t>({L * D_ff * D}).data;
        cw.w_down = arena.alloc<scalar_t>({L * D * D_ff}).data;
        cw.ptr_q_norm = arena.alloc<scalar_t>({D}).data;
        cw.ptr_k_norm = arena.alloc<scalar_t>({D}).data;
        cw.w_ptr_q = arena.alloc<scalar_t>({D * D}).data;
        cw.w_ptr_k = arena.alloc<scalar_t>({D * D}).data;
        router_sync_compute_weights(cfg, master, cw);
    }
}

void router_sync_compute_weights(const RouterConfig& cfg, const RouterWeights& master,
                                 RouterComputeWeights& cw, cudaStream_t stream) {
    if constexpr (!kUseBf16) return;
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    cast_f32_to_scalar(cw.attn_norm, master.attn_norm, L * D, stream);
    cast_f32_to_scalar(cw.wq, master.wq, L * D * D, stream);
    cast_f32_to_scalar(cw.wk, master.wk, L * D * D, stream);
    cast_f32_to_scalar(cw.wv, master.wv, L * D * D, stream);
    cast_f32_to_scalar(cw.wo, master.wo, L * D * D, stream);
    cast_f32_to_scalar(cw.ffn_norm, master.ffn_norm, L * D, stream);
    cast_f32_to_scalar(cw.w_gate, master.w_gate, L * D_ff * D, stream);
    cast_f32_to_scalar(cw.w_up, master.w_up, L * D_ff * D, stream);
    cast_f32_to_scalar(cw.w_down, master.w_down, L * D * D_ff, stream);
    cast_f32_to_scalar(cw.ptr_q_norm, master.ptr_q_norm, D, stream);
    cast_f32_to_scalar(cw.ptr_k_norm, master.ptr_k_norm, D, stream);
    cast_f32_to_scalar(cw.w_ptr_q, master.w_ptr_q, D * D, stream);
    cast_f32_to_scalar(cw.w_ptr_k, master.w_ptr_k, D * D, stream);
}

void router_alloc_scratch(GpuArena& arena, const RouterConfig& cfg,
                          int64_t B, int64_t K, RouterScratch& s) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff, bk = B * K;
    s.x_cur = arena.alloc<scalar_t>({bk, D}).data; s.x_next = arena.alloc<scalar_t>({bk, D}).data;
    s.saved_in = arena.alloc<scalar_t>({L, bk, D}).data; s.saved_ffn_in = arena.alloc<scalar_t>({bk, D}).data;
    s.norm_out = arena.alloc<scalar_t>({bk, D}).data; s.rstd_ln = arena.alloc<float>({2 * bk}).data;
    s.q = arena.alloc<scalar_t>({bk, D}).data; s.k = arena.alloc<scalar_t>({bk, D}).data;
    s.v = arena.alloc<scalar_t>({bk, D}).data; s.attn_out = arena.alloc<scalar_t>({bk, D}).data;
    s.lse = arena.alloc<float>({B * cfg.n_heads * K}).data; s.proj_out = arena.alloc<scalar_t>({bk, D}).data;
    s.gate = arena.alloc<scalar_t>({bk, D_ff}).data; s.up = arena.alloc<scalar_t>({bk, D_ff}).data;
    s.swiglu_out = arena.alloc<scalar_t>({bk, D_ff}).data;

    s.q_norm_out = arena.alloc<scalar_t>({B, D}).data; s.rstd_ptr_q = arena.alloc<float>({B}).data;
    s.k_norm_out = arena.alloc<scalar_t>({bk, D}).data; s.rstd_ptr_k = arena.alloc<float>({bk}).data;
    s.q_proj = arena.alloc<scalar_t>({B, D}).data; s.k_proj = arena.alloc<scalar_t>({bk, D}).data;
    s.logits = arena.alloc<float>({B, K}).data; s.d_logits = arena.alloc<float>({B, K}).data;
    s.loss_val = arena.alloc<float>({1}).data;

    s.d_x = arena.alloc<scalar_t>({bk, D}).data; s.d_norm = arena.alloc<scalar_t>({bk, D}).data;
    s.d_q = arena.alloc<scalar_t>({bk, D}).data; s.d_k = arena.alloc<scalar_t>({bk, D}).data;
    s.d_v = arena.alloc<scalar_t>({bk, D}).data; s.d_attn_out = arena.alloc<scalar_t>({bk, D}).data;
    s.d_gate = arena.alloc<scalar_t>({bk, D_ff}).data; s.d_up = arena.alloc<scalar_t>({bk, D_ff}).data;
    s.d_swiglu = arena.alloc<scalar_t>({bk, D_ff}).data; s.delta_buf = arena.alloc<float>({B * cfg.n_heads * K}).data;
    s.d_q_proj = arena.alloc<scalar_t>({B, D}).data; s.d_k_proj = arena.alloc<scalar_t>({bk, D}).data;
    s.d_q_state = arena.alloc<scalar_t>({B, D}).data;
}

void router_forward(const BlasContext& blas, const RouterConfig& cfg,
                    const RouterWeights& w, RouterScratch& s,
                    const scalar_t* q_state, const scalar_t* opt_embs,
                    int64_t B, int64_t K, cudaStream_t stream) {
    int64_t D = cfg.d_model, bk = B * K;
    CUDA_CHECK(cudaMemcpyAsync(s.x_cur, opt_embs, bk * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(s.saved_in + l * bk * D, s.x_cur, bk * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        run_interactor_layer(blas, cfg, w, s, s.x_cur, s.x_cur, l, B, K, stream);
    }
    rmsnorm_forward(s.q_norm_out, s.rstd_ptr_q, q_state, w.cw.ptr_q_norm, B, D, cfg.rms_eps, stream);
    rmsnorm_forward(s.k_norm_out, s.rstd_ptr_k, s.x_cur, w.cw.ptr_k_norm, bk, D, cfg.rms_eps, stream);
    gemm_forward(blas, s.q_proj, s.q_norm_out, w.cw.w_ptr_q, B, D, D, stream);
    gemm_forward(blas, s.k_proj, s.k_norm_out, w.cw.w_ptr_k, bk, D, D, stream);

    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    pointer_logits_kernel<<<static_cast<unsigned int>(bk), 256, 0, stream>>>(s.logits, s.q_proj, s.k_proj, B, K, D, scale);
    CUDA_CHECK(cudaGetLastError());
}

void router_forward_backward(const BlasContext& blas, const RouterConfig& cfg,
                             const RouterWeights& w, RouterGrads& g, RouterScratch& s,
                             const scalar_t* q_state, const scalar_t* opt_embs,
                             const int32_t* targets, int64_t B, int64_t K,
                             float* host_loss, cudaStream_t stream) {
    int64_t D = cfg.d_model, D_ff = cfg.d_ff, bk = B * K;
    float scale = 1.0f / std::sqrt(static_cast<float>(D));
    unsigned int g_bkd = static_cast<unsigned int>((bk * D + 255) / 256);

    g.zero(cfg, stream);
    router_forward(blas, cfg, w, s, q_state, opt_embs, B, K, stream);

    CUDA_CHECK(cudaMemsetAsync(s.loss_val, 0, sizeof(float), stream));
    pointer_ce_bwd_kernel<<<static_cast<unsigned int>(B), 1, 0, stream>>>(s.loss_val, s.d_logits, s.logits, targets, B, K);
    CUDA_CHECK(cudaMemcpyAsync(host_loss, s.loss_val, sizeof(float), cudaMemcpyDeviceToHost, stream));

    pointer_grad_k_kernel<<<g_bkd, 256, 0, stream>>>(s.d_k_proj, s.d_logits, s.q_proj, B, K, D, scale);
    pointer_grad_q_kernel<<<static_cast<unsigned int>((B * D + 255) / 256), 256, 0, stream>>>(s.d_q_proj, s.d_logits, s.k_proj, B, K, D, scale);

    gemm_backward(blas, s.d_norm, g.w_ptr_q, s.d_q_proj, s.q_norm_out, w.cw.w_ptr_q, B, D, D, false, stream);
    rmsnorm_backward(s.d_q_state, g.ptr_q_norm, s.d_norm, q_state, w.cw.ptr_q_norm, s.rstd_ptr_q, B, D, stream);
    gemm_backward(blas, s.d_norm, g.w_ptr_k, s.d_k_proj, s.k_norm_out, w.cw.w_ptr_k, bk, D, D, false, stream);
    rmsnorm_backward(s.d_x, g.ptr_k_norm, s.d_norm, s.x_cur, w.cw.ptr_k_norm, s.rstd_ptr_k, bk, D, stream);

    for (int64_t l = cfg.n_layers - 1; l >= 0; --l) {
        const scalar_t* lin = s.saved_in + l * bk * D;
        run_interactor_layer(blas, cfg, w, s, lin, s.x_cur, l, B, K, stream);

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bk * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        gemm_backward(blas, s.d_swiglu, g.w_down + l * D * D_ff, s.d_x, s.swiglu_out, w.cw.w_down + l * D * D_ff, bk, D, D_ff, false, stream);
        swiglu_backward(s.d_gate, s.d_up, s.d_swiglu, s.gate, s.up, bk * D_ff, stream);
        gemm_backward(blas, s.d_norm, g.w_gate + l * D_ff * D, s.d_gate, s.norm_out, w.cw.w_gate + l * D_ff * D, bk, D_ff, D, false, stream);
        gemm_backward(blas, s.proj_out, g.w_up + l * D_ff * D, s.d_up, s.norm_out, w.cw.w_up + l * D_ff * D, bk, D_ff, D, false, stream);
        add_res_kernel<<<g_bkd, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bk * D);
        rmsnorm_backward(s.d_x, g.ffn_norm + l * D, s.d_norm, s.saved_ffn_in, w.cw.ffn_norm + l * D, s.rstd_ln + bk, bk, D, stream);
        add_res_kernel<<<g_bkd, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bk * D);

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bk * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        gemm_backward(blas, s.d_attn_out, g.wo + l * D * D, s.d_x, s.attn_out, w.cw.wo + l * D * D, bk, D, D, false, stream);
        attention_backward(s.d_q, s.d_k, s.d_v, s.delta_buf, s.d_attn_out, s.attn_out, s.q, s.k, s.v,
                           s.lse, B, K, cfg.n_heads, cfg.n_heads, cfg.d_head, K, 0, stream);
        rmsnorm_forward(s.norm_out, s.rstd_ln, lin, w.cw.attn_norm + l * D, bk, D, cfg.rms_eps, stream);
        gemm_backward(blas, s.d_norm, g.wq + l * D * D, s.d_q, s.norm_out, w.cw.wq + l * D * D, bk, D, D, false, stream);
        gemm_backward(blas, s.proj_out, g.wk + l * D * D, s.d_k, s.norm_out, w.cw.wk + l * D * D, bk, D, D, false, stream);
        add_res_kernel<<<g_bkd, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bk * D);
        gemm_backward(blas, s.swiglu_out, g.wv + l * D * D, s.d_v, s.norm_out, w.cw.wv + l * D * D, bk, D, D, false, stream);
        add_res_kernel<<<g_bkd, 256, 0, stream>>>(s.d_norm, s.d_norm, s.swiglu_out, bk * D);
        rmsnorm_backward(s.d_x, g.attn_norm + l * D, s.d_norm, lin, w.cw.attn_norm + l * D, s.rstd_ln, bk, D, stream);
        add_res_kernel<<<g_bkd, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bk * D);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion