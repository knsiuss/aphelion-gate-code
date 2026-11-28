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

    // Compute view of the master weights: typed aliases in FP32, dedicated
    // BF16 shadows that need a router_sync_compute_weights() after every update.
    RouterComputeWeights cw;

    size_t total_floats(const RouterConfig& cfg) const;
};

void router_alloc_compute_weights(GpuArena& arena, const RouterConfig& cfg,
                                  const RouterWeights& master, RouterComputeWeights& cw);

void router_sync_compute_weights(const RouterConfig& cfg, const RouterWeights& master,
                                 RouterComputeWeights& cw, cudaStream_t stream = nullptr);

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
                                   RouterWeights& w, RouterGrads& g);

void router_alloc_scratch(GpuArena& arena, const RouterConfig& cfg,
                          int64_t B, int64_t K, RouterScratch& s);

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