#pragma once

#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include <cstdint>

namespace aphelion {

struct V0Config {
    int64_t n_layers    = 6;
    int64_t d_model     = 256;
    int64_t d_ff        = 768;
    int64_t n_q_heads   = 4;
    int64_t n_kv_heads  = 2;
    int64_t d_head      = 64;
    int64_t vocab_size  = 32768;
    int64_t max_seq_len = 512;
    int64_t prefix_len  = 0;
    float   rms_eps     = 1e-6f;
    float   rope_theta  = 10000.0f;
};

struct V0Weights {
    float* tok_emb = nullptr; // [V, D]
    float* final_norm = nullptr; // [D]

    // Per-layer pointers stored flat as [L, ...]
    float* attn_norm = nullptr; // [L, D]
    float* wq = nullptr; // [L, H_q * D_h, D]
    float* wk = nullptr; // [L, H_kv * D_h, D]
    float* wv = nullptr; // [L, H_kv * D_h, D]
    float* wo = nullptr; // [L, D, H_q * D_h]
    float* q_norm = nullptr; // [L, D_h]
    float* k_norm = nullptr; // [L, D_h]
    float* ffn_norm = nullptr; // [L, D]
    float* w_gate = nullptr; // [L, D_ff, D]
    float* w_up = nullptr; // [L, D_ff, D]
    float* w_down = nullptr; // [L, D, D_ff]

    size_t total_floats() const;
};

struct V0Grads {
    float* tok_emb = nullptr;
    float* final_norm = nullptr;
    float* attn_norm = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* w_gate = nullptr;
    float* w_up = nullptr;
    float* w_down = nullptr;

    void zero(cudaStream_t stream = nullptr);
};

struct V0Scratch {
    scalar_t* x_cur = nullptr; // [B, T, D]
    scalar_t* x_next = nullptr; // [B, T, D]
    scalar_t* norm_out = nullptr; // [B, T, D]
    float* rstd_ln = nullptr; // [L * 2 * B * T]
    scalar_t* q_raw = nullptr; // [B, T, H_q * D_h]
    scalar_t* k_raw = nullptr; // [B, T, H_kv * D_h]
    scalar_t* v_raw = nullptr; // [B, T, H_kv * D_h]
    scalar_t* q_rot = nullptr; // [B, T, H_q * D_h]
    scalar_t* k_rot = nullptr; // [B, T, H_kv * D_h]
    float* rstd_q = nullptr; // [L * B * T * H_q]
    float* rstd_k = nullptr; // [L * B * T * H_kv]
    scalar_t* attn_out = nullptr; // [B, T, H_q * D_h]
    float* lse = nullptr; // [L * B * H_q * T]
    scalar_t* proj_out = nullptr; // [B, T, D]
    scalar_t* gate = nullptr; // [B, T, D_ff]
    scalar_t* up = nullptr; // [B, T, D_ff]
    scalar_t* swiglu_out = nullptr; // [B, T, D_ff]

    // Saved activations across layers [L, B, T, ...]
    scalar_t* saved_attn_in = nullptr;
    scalar_t* saved_q_rot = nullptr;
    scalar_t* saved_k_rot = nullptr;
    scalar_t* saved_v = nullptr;
    scalar_t* saved_attn_out = nullptr;
    scalar_t* saved_ffn_in = nullptr;
    scalar_t* saved_gate = nullptr;
    scalar_t* saved_up = nullptr;

    // Backward buffers
    scalar_t* d_x = nullptr;
    scalar_t* d_norm = nullptr;
    scalar_t* d_q = nullptr;
    scalar_t* d_k = nullptr;
    scalar_t* d_v = nullptr;
    scalar_t* d_attn_out = nullptr;
    scalar_t* d_gate = nullptr;
    scalar_t* d_up = nullptr;
    scalar_t* d_swiglu = nullptr;
    float* delta_buf = nullptr; // [B, H_q, T]
    float* ce_logits = nullptr; // [chunk_rows, V]
    float* loss_val = nullptr; // [1]
};

void v0_init_weights_and_grads(GpuArena& arena, const V0Config& cfg,
                               V0Weights& w, V0Grads& g);

void v0_alloc_scratch(GpuArena& arena, const V0Config& cfg, int64_t B, int64_t T,
                      int64_t chunk_rows, V0Scratch& s);

void v0_forward_backward(const BlasContext& blas, const V0Config& cfg,
                       const V0Weights& w, V0Grads& g, V0Scratch& s,
                       const int32_t* input_tokens, const int32_t* target_tokens,
                       int64_t B, int64_t T, int64_t chunk_rows,
                       float* host_loss, cudaStream_t stream = nullptr);

} // namespace aphelion