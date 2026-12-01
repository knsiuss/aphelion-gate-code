#include "aphelion/arena.hpp"
#include "aphelion/checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int32_t sample_top_k(std::vector<float>& logits, int top_k, float temp, std::mt19937& rng) {
    int V = static_cast<int>(logits.size());
    if (temp <= 1e-5f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    float max_l = logits[idx[0]] / temp;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits[idx[i]] / temp) - max_l);
        sum += probs[i];
    }
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < k; ++i) {
        acc += probs[i];
        if (acc >= r) return static_cast<int32_t>(idx[i]);
    }
    return static_cast<int32_t>(idx[k - 1]);
}

} // namespace

int main(int argc, char** argv) {
    std::string ckpt_path;
    std::string prompt_ids_str = "1"; // default <|bos|>
    std::string arch = "15m";
    int max_new = 64, top_k = 40;
    float temp = 0.8f;
    uint32_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (std::strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (std::strcmp(argv[i], "--arch") == 0 && i + 1 < argc) arch = argv[++i];
        else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    if (ckpt_path.empty()) {
        std::fprintf(stderr, "Usage: aphelion_generate --ckpt <path> [--arch 15m|200m] [--prompt-ids 1,2,3] [--max-new 64]\n");
        return EXIT_FAILURE;
    }

    std::vector<int32_t> tokens;
    std::stringstream ss(prompt_ids_str);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) tokens.push_back(std::atoi(item.c_str()));
    }

    aphelion::V0Config cfg = (arch == "200m")
        ? aphelion::V0Config::gatecore_200m()
        : aphelion::V0Config::proxy_15m();
    int64_t max_t = std::min<int64_t>(cfg.max_seq_len, static_cast<int64_t>(tokens.size()) + max_new);

    aphelion::GpuArena arena;
    arena.init(aphelion::estimate_v0_arena_bytes(cfg, 1, max_t, 1, /*training=*/false, /*alloc_optim=*/false));
    size_t ws_bytes = 16ULL * 1024 * 1024;
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(ws_bytes), ws_bytes);

    aphelion::V0Weights w;
    aphelion::V0Grads g;
    aphelion::v0_init_weights_and_grads(arena, cfg, w, g, /*alloc_grads=*/false);

    aphelion::TrainStateMeta meta{};
    aphelion::load_checkpoint(ckpt_path, cfg, w, nullptr, nullptr, meta);

    auto d_in = arena.alloc<int32_t>({max_t});
    aphelion::V0Scratch s;
    aphelion::v0_alloc_scratch(arena, cfg, 1, max_t, 1, s, /*training=*/false);

    std::vector<float> logits(cfg.vocab_size);
    std::mt19937 rng(seed);

    for (int step = 0; step < max_new && static_cast<int64_t>(tokens.size()) < max_t; ++step) {
        int64_t cur_t = static_cast<int64_t>(tokens.size());
        CUDA_CHECK(cudaMemcpy(d_in.data, tokens.data(), cur_t * sizeof(int32_t), cudaMemcpyHostToDevice));
        aphelion::v0_forward_logits(blas, cfg, w, s, d_in.data, cur_t, logits.data());
        int32_t next_tok = sample_top_k(logits, top_k, temp, rng);
        tokens.push_back(next_tok);
        if (next_tok == 2) break; // <|eos|>
    }

    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%d%s", tokens[i], (i + 1 < tokens.size()) ? "," : "\n");
    }

    blas.destroy();
    return EXIT_SUCCESS;
}