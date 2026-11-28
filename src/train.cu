#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void step_adamw_v0(const aphelion::V0Config& cfg, aphelion::V0Weights& w,
                   const aphelion::V0Grads& g, float* m_ptr, float* v_ptr,
                   float lr, int step) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t vd = cfg.vocab_size * D;

    auto apply = [&](float* p, float* gr, int64_t n, float wd) {
        aphelion::adamw_step(p, m_ptr, v_ptr, gr, n, lr, 0.9f, 0.999f, 1e-8f, wd, step);
        m_ptr += n;
        v_ptr += n;
    };

    apply(w.tok_emb, g.tok_emb, vd, 0.0f);
    apply(w.final_norm, g.final_norm, D, 0.0f);
    apply(w.attn_norm, g.attn_norm, L * D, 0.0f);
    apply(w.wq, g.wq, L * q_dim * D, 0.01f);
    apply(w.wk, g.wk, L * kv_dim * D, 0.01f);
    apply(w.wv, g.wv, L * kv_dim * D, 0.01f);
    apply(w.wo, g.wo, L * D * q_dim, 0.01f);
    apply(w.q_norm, g.q_norm, L * cfg.d_head, 0.0f);
    apply(w.k_norm, g.k_norm, L * cfg.d_head, 0.0f);
    apply(w.ffn_norm, g.ffn_norm, L * D, 0.0f);
    apply(w.w_gate, g.w_gate, L * D_ff * D, 0.01f);
    apply(w.w_up, g.w_up, L * D_ff * D, 0.01f);
    apply(w.w_down, g.w_down, L * D * D_ff, 0.01f);
}

int64_t count_v0_params(const aphelion::V0Config& cfg) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    return cfg.vocab_size * D + D +
           L * (2 * D + q_dim * D + 2 * kv_dim * D + D * q_dim + 2 * cfg.d_head + 2 * D_ff * D + D * D_ff);
}

} // namespace

int main(int argc, char** argv) {
    static_assert(!aphelion::kUseBf16, "Gate 0 overfit harness runs in FP32");
    int steps = (argc > 1) ? std::atoi(argv[1]) : 150;
    float lr = (argc > 2) ? std::strtof(argv[2], nullptr) : 3e-4f;

    aphelion::V0Config cfg;
    const int64_t B = 2, T = 32, chunk_rows = 8;
    int64_t n_params = count_v0_params(cfg);

    aphelion::GpuArena arena;
    arena.init(1024ULL * 1024 * 1024);

    size_t ws_bytes = 8ULL * 1024 * 1024;
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(ws_bytes), ws_bytes);

    aphelion::V0Weights weights;
    aphelion::V0Grads grads;
    aphelion::v0_init_weights_and_grads(arena, cfg, weights, grads);

    float* d_m = arena.alloc<float>({n_params}).data;
    float* d_v = arena.alloc<float>({n_params}).data;
    auto d_in = arena.alloc<int32_t>({B * T});
    auto d_tgt = arena.alloc<int32_t>({B * T});

    aphelion::V0Scratch scratch;
    aphelion::v0_alloc_scratch(arena, cfg, B, T, chunk_rows, scratch);

    std::vector<int32_t> h_in(B * T), h_tgt(B * T);
    for (int64_t i = 0; i < B * T; ++i) {
        h_in[i] = static_cast<int32_t>((i * 37 + 11) % cfg.vocab_size);
        h_tgt[i] = static_cast<int32_t>(((i + 1) * 37 + 11) % cfg.vocab_size);
    }
    CUDA_CHECK(cudaMemcpy(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

    float loss = 0.0f;
    for (int s = 1; s <= steps; ++s) {
        aphelion::v0_forward_backward(blas, cfg, weights, grads, scratch,
                                      d_in.data, d_tgt.data, B, T, chunk_rows, &loss);
        CUDA_CHECK(cudaDeviceSynchronize());
        step_adamw_v0(cfg, weights, grads, d_m, d_v, lr, s);
        CUDA_CHECK(cudaDeviceSynchronize());

        if (s == 1 || s % 15 == 0 || s == steps) {
            std::printf("[step %4d/%4d] loss = %.6f (arena=%zu MiB)\n",
                        s, steps, loss, arena.used_bytes() / (1024 * 1024));
        }
    }

    blas.destroy();
    return EXIT_SUCCESS;
}