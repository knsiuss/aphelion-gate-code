#pragma once

#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/precision.hpp"
#include <cstdint>

namespace aphelion {

struct RouterConfig {
    int64_t n_layers = 2;
    int64_t d_model  = 256;
    int64_t d_ff     = 512;
    int64_t n_heads  = 4;
    int64_t d_head   = 64;
    int64_t n_think_steps = 1; // Recurrent latent-CoT iterations over shared router weights
    float   rms_eps  = 1e-6f;
};

struct RouterComputeWeights {
    scalar_t* attn_norm = nullptr;
    scalar_t* wq = nullptr;
    scalar_t* wk = nullptr;
    scalar_t* wv = nullptr;
    scalar_t* wo = nullptr;
    scalar_t* ffn_norm = nullptr;
    scalar_t* w_gate = nullptr;
    scalar_t* w_up = nullptr;
    scalar_t* w_down = nullptr;
    scalar_t* ptr_q_norm = nullptr;
    scalar_t* ptr_k_norm = nullptr;
    scalar_t* w_ptr_q = nullptr;
    scalar_t* w_ptr_k = nullptr;
};

struct RouterWeights {
    float* attn_norm = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* ffn_norm = nullptr;
    float* w_gate = nullptr;
    float* w_up = nullptr;
    float* w_down = nullptr;
    float* ptr_q_norm = nullptr;
    float* ptr_k_norm = nullptr;
    float* w_ptr_q = nullptr;
    float* w_ptr_k = nullptr;

    RouterComputeWeights cw;

    size_t total_floats(const RouterConfig& cfg) const;
};

struct RouterGrads {
    float* attn_norm = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* ffn_norm = nullptr;
    float* w_gate = nullptr;
    float* w_up = nullptr;
    float* w_down = nullptr;
    float* ptr_q_norm = nullptr;
    float* ptr_k_norm = nullptr;
    float* w_ptr_q = nullptr;
    float* w_ptr_k = nullptr;

    void zero(const RouterConfig& cfg, cudaStream_t stream = nullptr);
};

template <typename W, typename Fn>
inline void for_each_router_weight(const RouterConfig& cfg, W& w, Fn&& fn) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    fn(w.attn_norm, L * D);
    fn(w.wq, L * D * D);
    fn(w.wk, L * D * D);
    fn(w.wv, L * D * D);
    fn(w.wo, L * D * D);
    fn(w.ffn_norm, L * D);
    fn(w.w_gate, L * D_ff * D);
    fn(w.w_up, L * D_ff * D);
    fn(w.w_down, L * D * D_ff);
    fn(w.ptr_q_norm, D);
    fn(w.ptr_k_norm, D);
    fn(w.w_ptr_q, D * D);
    fn(w.w_ptr_k, D * D);
}

template <typename Fn>
inline void for_each_router_param(const RouterConfig& cfg, RouterWeights& w, RouterGrads& g, Fn&& fn) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    fn(w.attn_norm, g.attn_norm, L * D);
    fn(w.wq, g.wq, L * D * D);
    fn(w.wk, g.wk, L * D * D);
    fn(w.wv, g.wv, L * D * D);
    fn(w.wo, g.wo, L * D * D);
    fn(w.ffn_norm, g.ffn_norm, L * D);
    fn(w.w_gate, g.w_gate, L * D_ff * D);
    fn(w.w_up, g.w_up, L * D_ff * D);
    fn(w.w_down, g.w_down, L * D * D_ff);
    fn(w.ptr_q_norm, g.ptr_q_norm, D);
    fn(w.ptr_k_norm, g.ptr_k_norm, D);
    fn(w.w_ptr_q, g.w_ptr_q, D * D);
    fn(w.w_ptr_k, g.w_ptr_k, D * D);
}

void router_alloc_compute_weights(GpuArena& arena, const RouterConfig& cfg,
                                  const RouterWeights& master, RouterComputeWeights& cw);

void router_sync_compute_weights(const RouterConfig& cfg, const RouterWeights& master,
                                 RouterComputeWeights& cw, cudaStream_t stream = nullptr);

struct RouterScratch {
    scalar_t* x_cur = nullptr;
    scalar_t* x_next = nullptr;
    scalar_t* saved_in = nullptr;
    scalar_t* saved_ffn_in = nullptr;
    scalar_t* norm_out = nullptr;
    float* rstd_ln = nullptr;
    scalar_t* q = nullptr;
    scalar_t* k = nullptr;
    scalar_t* v = nullptr;
    scalar_t* attn_out = nullptr;
    float* lse = nullptr;
    scalar_t* proj_out = nullptr;
    scalar_t* gate = nullptr;
    scalar_t* up = nullptr;
    scalar_t* swiglu_out = nullptr;

    scalar_t* q_norm_out = nullptr;
    float* rstd_ptr_q = nullptr;
    scalar_t* k_norm_out = nullptr;
    float* rstd_ptr_k = nullptr;
    scalar_t* q_proj = nullptr;
    scalar_t* k_proj = nullptr;
    float* logits = nullptr;
    float* d_logits = nullptr;
    float* loss_val = nullptr;
    scalar_t* q_state = nullptr;

    scalar_t* d_x = nullptr;
    scalar_t* d_norm = nullptr;
    scalar_t* d_q = nullptr;
    scalar_t* d_k = nullptr;
    scalar_t* d_v = nullptr;
    scalar_t* d_attn_out = nullptr;
    scalar_t* d_gate = nullptr;
    scalar_t* d_up = nullptr;
    scalar_t* d_swiglu = nullptr;
    float* delta_buf = nullptr;
    scalar_t* d_q_proj = nullptr;
    scalar_t* d_k_proj = nullptr;
    scalar_t* d_q_state = nullptr;
};

void router_init_weights_and_grads(GpuArena& arena, const RouterConfig& cfg,
                                   RouterWeights& w, RouterGrads& g,
                                   bool alloc_grads = true);

void router_alloc_scratch(GpuArena& arena, const RouterConfig& cfg,
                          int64_t B, int64_t K, RouterScratch& s,
                          bool training = true);

inline size_t estimate_router_arena_bytes(const RouterConfig& cfg, int64_t B, int64_t K, bool training = true) {
    RouterWeights tmp{};
    const size_t n_params = tmp.total_floats(cfg);
    const size_t weight_bytes = n_params * ((training ? 4ULL : 1ULL) * sizeof(float) +
        (kUseLowPrec ? sizeof(scalar_t) : 0ULL));
    const size_t bk = static_cast<size_t>(std::max<int64_t>(1, B * K));
    const size_t D = static_cast<size_t>(cfg.d_model);
    const size_t R = static_cast<size_t>(std::max<int64_t>(1, cfg.n_think_steps));
    const size_t act_bytes = (training ? R * static_cast<size_t>(cfg.n_layers) : 1ULL) * bk * D * sizeof(scalar_t) * 8ULL
        + bk * static_cast<size_t>(cfg.d_ff) * sizeof(scalar_t) * 6ULL;
    return align_up(weight_bytes + act_bytes + (training ? 64ULL : 16ULL) * 1024 * 1024);
}

void router_step_and_score(const BlasContext& blas, const RouterConfig& cfg,
                           const RouterWeights& w, RouterScratch& s,
                           const scalar_t* q_state, const scalar_t* opt_embs,
                           int64_t B, int64_t K, bool first_step,
                           cudaStream_t stream = nullptr);

void router_forward(const BlasContext& blas, const RouterConfig& cfg,
                    const RouterWeights& w, RouterScratch& s,
                    const scalar_t* q_state, const scalar_t* opt_embs,
                    int64_t B, int64_t K, cudaStream_t stream = nullptr);

void router_forward_backward(const BlasContext& blas, const RouterConfig& cfg,
                             const RouterWeights& w, RouterGrads& g, RouterScratch& s,
                             const scalar_t* q_state, const scalar_t* opt_embs,
                             const int32_t* targets, int64_t B, int64_t K,
                             float* host_loss, cudaStream_t stream = nullptr);

} // namespace aphelion
