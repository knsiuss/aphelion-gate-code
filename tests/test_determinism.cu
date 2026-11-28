#include "aphelion/arena.hpp"
#include "aphelion/checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int64_t count_params(const aphelion::V0Config& cfg) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    return cfg.vocab_size * D + D +
           L * (2 * D + q_dim * D + 2 * kv_dim * D + D * q_dim +
                2 * cfg.d_head + 2 * D_ff * D + D * D_ff);
}

void adamw_all(const aphelion::V0Config& cfg, aphelion::V0Weights& w,
               const aphelion::V0Grads& g, float* m, float* v, float lr, int step) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    auto run = [&](float* p, float* gr, int64_t n, float wd) {
        aphelion::adamw_step(p, m, v, gr, n, lr, 0.9f, 0.999f, 1e-8f, wd, step);
        m += n; v += n;
    };
    run(w.tok_emb, g.tok_emb, cfg.vocab_size * D, 0.0f);
    run(w.final_norm, g.final_norm, D, 0.0f);
    run(w.attn_norm, g.attn_norm, L * D, 0.0f);
    run(w.wq, g.wq, L * q_dim * D, 0.01f);
    run(w.wk, g.wk, L * kv_dim * D, 0.01f);
    run(w.wv, g.wv, L * kv_dim * D, 0.01f);
    run(w.wo, g.wo, L * D * q_dim, 0.01f);
    run(w.q_norm, g.q_norm, L * cfg.d_head, 0.0f);
    run(w.k_norm, g.k_norm, L * cfg.d_head, 0.0f);
    run(w.ffn_norm, g.ffn_norm, L * D, 0.0f);
    run(w.w_gate, g.w_gate, L * D_ff * D, 0.01f);
    run(w.w_up, g.w_up, L * D_ff * D, 0.01f);
    run(w.w_down, g.w_down, L * D * D_ff, 0.01f);
}

} // namespace

int main() {
    static_assert(!aphelion::kUseBf16, "Determinism test runs in FP32");
    aphelion::V0Config cfg;
    const int64_t B = 2, T = 16, chunk_rows = 8;
    const float lr = 3e-4f;
    int64_t n_params = count_params(cfg);
    const char* ckpt_path = "/tmp/aphelion_step5.bin";

    std::vector<int32_t> h_in(B * T), h_tgt(B * T);
    for (int64_t i = 0; i < B * T; ++i) {
        h_in[i] = static_cast<int32_t>((i * 29 + 7) % cfg.vocab_size);
        h_tgt[i] = static_cast<int32_t>(((i + 1) * 29 + 7) % cfg.vocab_size);
    }

    // Run 1: steps 1..6 uninterrupted, saving checkpoint after step 5
    float loss_step6_ref = 0.0f;
    {
        aphelion::GpuArena arena;
        arena.init(1024ULL * 1024 * 1024);
        size_t ws_bytes = 8ULL * 1024 * 1024;
        aphelion::BlasContext blas;
        blas.init(arena.alloc_raw(ws_bytes), ws_bytes);

        aphelion::V0Weights w; aphelion::V0Grads g;
        aphelion::v0_init_weights_and_grads(arena, cfg, w, g);
        float* d_m = arena.alloc<float>({n_params}).data;
        float* d_v = arena.alloc<float>({n_params}).data;
        auto d_in = arena.alloc<int32_t>({B * T});
        auto d_tgt = arena.alloc<int32_t>({B * T});
        aphelion::V0Scratch s;
        aphelion::v0_alloc_scratch(arena, cfg, B, T, chunk_rows, s);

        CUDA_CHECK(cudaMemcpy(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

        aphelion::TrainStateMeta meta{0, 42, lr, n_params};
        for (int step = 1; step <= 6; ++step) {
            aphelion::v0_forward_backward(blas, cfg, w, g, s, d_in.data, d_tgt.data,
                                          B, T, chunk_rows, &loss_step6_ref);
            CUDA_CHECK(cudaDeviceSynchronize());
            adamw_all(cfg, w, g, d_m, d_v, lr, step);
            CUDA_CHECK(cudaDeviceSynchronize());
            meta.step = step;
            if (step == 5) {
                aphelion::save_checkpoint(ckpt_path, cfg, w, d_m, d_v, meta);
            }
        }
        blas.destroy();
    }

    // Run 2: fresh arena, resume from step-5 checkpoint, run step 6
    float loss_step6_resumed = 0.0f;
    {
        aphelion::GpuArena arena;
        arena.init(1024ULL * 1024 * 1024);
        size_t ws_bytes = 8ULL * 1024 * 1024;
        aphelion::BlasContext blas;
        blas.init(arena.alloc_raw(ws_bytes), ws_bytes);

        aphelion::V0Weights w; aphelion::V0Grads g;
        aphelion::v0_init_weights_and_grads(arena, cfg, w, g);
        float* d_m = arena.alloc<float>({n_params}).data;
        float* d_v = arena.alloc<float>({n_params}).data;
        auto d_in = arena.alloc<int32_t>({B * T});
        auto d_tgt = arena.alloc<int32_t>({B * T});
        aphelion::V0Scratch s;
        aphelion::v0_alloc_scratch(arena, cfg, B, T, chunk_rows, s);

        aphelion::TrainStateMeta meta{};
        aphelion::load_checkpoint(ckpt_path, cfg, w, d_m, d_v, meta);

        CUDA_CHECK(cudaMemcpy(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

        int next_step = meta.step + 1;
        aphelion::v0_forward_backward(blas, cfg, w, g, s, d_in.data, d_tgt.data,
                                      B, T, chunk_rows, &loss_step6_resumed);
        CUDA_CHECK(cudaDeviceSynchronize());
        adamw_all(cfg, w, g, d_m, d_v, meta.lr, next_step);
        CUDA_CHECK(cudaDeviceSynchronize());

        blas.destroy();
    }

    float diff = std::fabs(loss_step6_ref - loss_step6_resumed);
    bool pass = (diff == 0.0f);
    std::printf("[%s] step6_ref = %.8f, step6_resumed = %.8f, diff = %.3e\n",
                pass ? "PASS" : "FAIL", loss_step6_ref, loss_step6_resumed, diff);
    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}