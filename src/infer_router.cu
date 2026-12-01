#include "aphelion/arena.hpp"
#include "aphelion/calibration.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/model_v0.hpp"
#include "aphelion/router_checkpoint.hpp"
#include "aphelion/router_dataloader.hpp"
#include "aphelion/router_head.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct InferRouterArgs {
    std::string ckpt_path;
    std::string data_path;
    int64_t batch_size = 8;
    int64_t show = 5;
    float temp_override = -1.0f;
    int64_t think_steps = 0; // 0 = use checkpoint r_n_think_steps (or 1)
    float halt_threshold = 0.0f;
    float escalate_threshold = 0.0f;
};

InferRouterArgs parse_args(int argc, char** argv) {
    InferRouterArgs a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        std::string v = argv[i + 1];
        if (k == "--ckpt") a.ckpt_path = v;
        else if (k == "--data") a.data_path = v;
        else if (k == "--batch") a.batch_size = std::stoll(v);
        else if (k == "--show") a.show = std::stoll(v);
        else if (k == "--temp") a.temp_override = std::stof(v);
        else if (k == "--think-steps") a.think_steps = std::max<int64_t>(1, std::stoll(v));
        else if (k == "--halt-threshold") a.halt_threshold = std::stof(v);
        else if (k == "--escalate-threshold") a.escalate_threshold = std::stof(v);
    }
    return a;
}

void softmax_scaled(const float* logits, float* probs, int64_t K, float inv_t) {
    float max_v = logits[0] * inv_t;
    for (int64_t k = 1; k < K; ++k) max_v = std::fmax(max_v, logits[k] * inv_t);
    double sum = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        double e = std::exp(static_cast<double>(logits[k] * inv_t - max_v));
        probs[k] = static_cast<float>(e);
        sum += e;
    }
    for (int64_t k = 0; k < K; ++k) probs[k] = static_cast<float>(probs[k] / sum);
}

} // namespace

int main(int argc, char** argv) {
    auto args = parse_args(argc, argv);
    if (args.ckpt_path.empty() || args.data_path.empty()) {
        std::fprintf(stderr, "Usage: aphelion_infer_router --ckpt <model.rckpt> --data <eval.rbin> [--batch 8] [--show 5] [--temp T]\n");
        return EXIT_FAILURE;
    }

    auto hdr = aphelion::read_router_checkpoint_header(args.ckpt_path);

    aphelion::V0Config vcfg{};
    vcfg.n_layers   = hdr.v0_n_layers;
    vcfg.d_model    = hdr.v0_d_model;
    vcfg.d_ff       = hdr.v0_d_ff;
    vcfg.n_q_heads  = hdr.v0_n_q_heads;
    vcfg.n_kv_heads = hdr.v0_n_kv_heads;
    vcfg.d_head     = hdr.v0_d_head;
    vcfg.vocab_size = hdr.v0_vocab_size;

    aphelion::RouterConfig rcfg{};
    rcfg.n_layers = hdr.r_n_layers;
    rcfg.d_model  = hdr.r_d_model;
    rcfg.d_ff     = hdr.r_d_ff;
    rcfg.n_heads  = hdr.r_n_heads;
    rcfg.n_think_steps = (args.think_steps > 0)
        ? args.think_steps
        : (hdr.r_n_think_steps > 0 ? static_cast<int64_t>(hdr.r_n_think_steps) : 1);

    aphelion::RouterDataLoader dl;
    dl.open(args.data_path, 0, false, static_cast<uint32_t>(vcfg.vocab_size));
    const int64_t N = static_cast<int64_t>(dl.n_samples());
    const int64_t T = dl.seq_len();
    const int64_t K = dl.n_options();
    const int64_t B = std::min(args.batch_size, N);

    aphelion::GpuArena arena;
    arena.init(aphelion::estimate_v0_arena_bytes(vcfg, B, T, 8, /*training=*/false, /*alloc_optim=*/false) +
               aphelion::estimate_router_arena_bytes(rcfg, B, K, /*training=*/false));
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(16ULL * 1024 * 1024), 16ULL * 1024 * 1024);

    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg, /*alloc_grads=*/false);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 8, vs, /*training=*/false);

    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg, /*alloc_grads=*/false);
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs, /*training=*/false);

    float ckpt_temp = 1.0f;
    uint64_t ckpt_step = 0;
    aphelion::load_router_checkpoint(args.ckpt_path, vcfg, vw, rcfg, rw, ckpt_temp, ckpt_step);
    float temp = (args.temp_override > 0.0f) ? args.temp_override : ckpt_temp;

    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    auto d_tgt = arena.alloc<int32_t>({B});

    std::vector<int32_t> h_tok(B * T), h_dec(B), h_opt(B * K), h_tgt(B);
    std::vector<float> batch_logits(static_cast<size_t>(B * K));
    std::vector<float> all_logits;
    std::vector<int32_t> all_targets;
    all_logits.reserve(static_cast<size_t>(N * K));
    all_targets.reserve(static_cast<size_t>(N));

    int64_t n_batches = (N + B - 1) / B;
    double total_think_steps = 0.0;
    const float inv_t_halt = 1.0f / std::fmax(temp, 1e-6f);
    std::vector<float> tmp_probs(static_cast<size_t>(K));
    for (int64_t bi = 0; bi < n_batches; ++bi) {
        dl.next_batch(B, h_tok.data(), h_dec.data(), h_opt.data(), h_tgt.data());
        CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));

        int64_t used_step = rcfg.n_think_steps;
        if (args.halt_threshold > 0.0f && rcfg.n_think_steps > 1) {
            // V-10 fix: execute 28-layer backbone ONCE per batch; iterate only 2-layer router head
            aphelion::v0_router_prepare_inputs(
                blas, vcfg, vw, vs, d_tok.data, d_dec.data, d_opt.data,
                rs.q_state, rs.x_cur, B, T, K);
            for (int64_t st = 1; st <= rcfg.n_think_steps; ++st) {
                aphelion::router_step_and_score(
                    blas, rcfg, rw, rs, rs.q_state, rs.x_cur, B, K, /*first_step=*/(st == 1));
                CUDA_CHECK(cudaMemcpy(batch_logits.data(), rs.logits,
                                      static_cast<size_t>(B * K) * sizeof(float), cudaMemcpyDeviceToHost));
                float min_conf = 1.0f;
                int64_t take_b = std::min(B, N - bi * B);
                for (int64_t i = 0; i < take_b; ++i) {
                    softmax_scaled(batch_logits.data() + i * K, tmp_probs.data(), K, inv_t_halt);
                    float mp = 0.0f;
                    for (int64_t k = 0; k < K; ++k) mp = std::fmax(mp, tmp_probs[static_cast<size_t>(k)]);
                    min_conf = std::fmin(min_conf, mp);
                }
                used_step = st;
                if (min_conf >= args.halt_threshold) break;
            }
        } else {
            aphelion::v0_router_forward(
                blas, vcfg, vw, vs, rcfg, rw, rs,
                d_tok.data, d_dec.data, d_opt.data,
                B, T, K);
            CUDA_CHECK(cudaMemcpy(batch_logits.data(), rs.logits,
                                  static_cast<size_t>(B * K) * sizeof(float), cudaMemcpyDeviceToHost));
        }
        total_think_steps += static_cast<double>(used_step);

        int64_t take = std::min(B, N - bi * B);
        for (int64_t i = 0; i < take; ++i) {
            all_targets.push_back(h_tgt[i]);
            for (int64_t k = 0; k < K; ++k) {
                all_logits.push_back(batch_logits[static_cast<size_t>(i * K + k)]);
            }
        }
    }
    if (args.halt_threshold > 0.0f && n_batches > 0) {
        std::printf("[AdaptiveCoT] avg_think_steps=%.2f / %lld (halt=%.2f)\n",
                    total_think_steps / static_cast<double>(n_batches),
                    static_cast<long long>(rcfg.n_think_steps), args.halt_threshold);
    }

    std::printf("[RouterInfer] ckpt=%s (step=%llu, T=%.3f) | data=%s (N=%lld, K=%lld)\n",
                args.ckpt_path.c_str(), static_cast<unsigned long long>(ckpt_step), temp,
                args.data_path.c_str(), static_cast<long long>(N), static_cast<long long>(K));

    const float inv_t = 1.0f / std::fmax(temp, 1e-6f);
    std::vector<float> probs(static_cast<size_t>(K));
    int64_t n_show = std::min(args.show, N);
    for (int64_t i = 0; i < n_show; ++i) {
        softmax_scaled(all_logits.data() + i * K, probs.data(), K, inv_t);
        int64_t pred = 0;
        for (int64_t k = 1; k < K; ++k) if (probs[k] > probs[pred]) pred = k;
        std::printf("  sample %2lld | pred=%lld (p=%.3f) | tgt=%d | probs=[",
                    static_cast<long long>(i), static_cast<long long>(pred),
                    probs[pred], all_targets[i]);
        for (int64_t k = 0; k < K; ++k) std::printf("%s%.3f", (k ? ", " : ""), probs[k]);
        std::printf("]\n");
    }

    auto m = aphelion::eval_calibration(all_logits.data(), all_targets.data(), N, K, temp);
    std::printf("[Eval] T=%.3f | Acc=%.2f%% | NLL=%.4f | Brier=%.4f | ECE=%.4f\n",
                m.temperature, m.accuracy * 100.0f, m.nll, m.brier_score, m.ece);
    if (args.escalate_threshold > 0.0f && N > 0) {
        int64_t escalated = 0;
        for (int64_t i = 0; i < N; ++i) {
            softmax_scaled(all_logits.data() + i * K, probs.data(), K, inv_t);
            float mp = *std::max_element(probs.begin(), probs.end());
            if (mp < args.escalate_threshold) ++escalated;
        }
        std::printf("[Cascade] escalate_threshold=%.2f | local=%.1f%% (%lld/%lld) | escalated=%.1f%%\n",
                    args.escalate_threshold, 100.0 * static_cast<double>(N - escalated) / static_cast<double>(N),
                    static_cast<long long>(N - escalated), static_cast<long long>(N),
                    100.0 * static_cast<double>(escalated) / static_cast<double>(N));
    }

    blas.destroy();
    return EXIT_SUCCESS;
}