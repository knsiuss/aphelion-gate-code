#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/model_v0.hpp"
#include "aphelion/router_checkpoint.hpp"
#include "aphelion/router_head.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    aphelion::V0Config vcfg{};
    vcfg.n_layers = 2; vcfg.d_model = 128; vcfg.d_ff = 352;
    vcfg.n_q_heads = 4; vcfg.n_kv_heads = 2; vcfg.d_head = 32; vcfg.vocab_size = 256;

    aphelion::RouterConfig rcfg{};
    rcfg.n_layers = 2; rcfg.d_model = 128; rcfg.d_ff = 352; rcfg.n_heads = 4;

    const int64_t B = 2, T = 16, K = 4;
    aphelion::GpuArena arena;
    arena.init(256ULL * 1024 * 1024);
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(8ULL * 1024 * 1024), 8ULL * 1024 * 1024);

    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 8, vs);

    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg);
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs);

    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    auto d_tgt = arena.alloc<int32_t>({B});

    std::vector<int32_t> h_tok(B * T, 7), h_dec = {15, 15}, h_opt = {2, 5, 8, 11, 2, 5, 8, 11}, h_tgt = {1, 3};
    CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

    float loss1 = 0.0f, loss2 = 0.0f;
    std::vector<float> l1(B * K), l2(B * K);

    aphelion::v0_router_forward_backward(blas, vcfg, vw, vg, vs, rcfg, rw, rg, rs,
                                         d_tok.data, d_dec.data, d_opt.data, d_tgt.data, B, T, K, &loss1);
    CUDA_CHECK(cudaMemcpy(l1.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    const std::string path = "/tmp/test_router.rckpt";
    aphelion::save_router_checkpoint(path, vcfg, vw, rcfg, rw, 2.75f, 42);

    // Nolkan bobot utama lalu load ulang
    CUDA_CHECK(cudaMemset(vw.tok_emb, 0, static_cast<size_t>(vcfg.vocab_size * vcfg.d_model) * sizeof(float)));
    CUDA_CHECK(cudaMemset(rw.w_ptr_q, 0, static_cast<size_t>(rcfg.d_model * rcfg.d_model) * sizeof(float)));

    float loaded_T = 0.0f;
    uint64_t loaded_step = 0;
    aphelion::load_router_checkpoint(path, vcfg, vw, rcfg, rw, loaded_T, loaded_step);

    aphelion::v0_router_forward_backward(blas, vcfg, vw, vg, vs, rcfg, rw, rg, rs,
                                         d_tok.data, d_dec.data, d_opt.data, d_tgt.data, B, T, K, &loss2);
    CUDA_CHECK(cudaMemcpy(l2.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int64_t i = 0; i < B * K; ++i) max_diff = std::fmax(max_diff, std::fabs(l1[i] - l2[i]));
    bool ok = (max_diff == 0.0f) && (loaded_T == 2.75f) && (loaded_step == 42);

    std::printf("[%s] RouterCheckpoint roundtrip: max_diff=%.3e | T=%.2f | step=%llu\n",
                ok ? "PASS" : "FAIL", max_diff, loaded_T, static_cast<unsigned long long>(loaded_step));
    blas.destroy();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}