#pragma once

#include "aphelion/model_v0.hpp"
#include "aphelion/router_head.hpp"
#include <cstdint>
#include <string>

namespace aphelion {

constexpr uint32_t kRouterCkptMagic   = 0x52434B50u; // "RCKP"
constexpr uint32_t kRouterCkptVersion = 1u;

struct RouterCheckpointHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t step;
    uint64_t v0_floats;
    uint64_t router_floats;
    float    temperature;
    int32_t  v0_n_layers;
    int32_t  v0_d_model;
    int32_t  v0_d_ff;
    int32_t  v0_n_q_heads;
    int32_t  v0_n_kv_heads;
    int32_t  v0_d_head;
    int32_t  v0_vocab_size;
    int32_t  r_n_layers;
    int32_t  r_d_model;
    int32_t  r_d_ff;
    int32_t  r_n_heads;
    uint32_t r_n_think_steps;
    uint32_t reserved[11];
};
static_assert(sizeof(RouterCheckpointHeader) == 128, "RouterCheckpointHeader must be 128 bytes");

void save_router_checkpoint(const std::string& path,
                            const V0Config& vcfg, const V0Weights& vw,
                            const RouterConfig& rcfg, const RouterWeights& rw,
                            float temperature, uint64_t step);

void load_router_checkpoint(const std::string& path,
                            const V0Config& vcfg, V0Weights& vw,
                            const RouterConfig& rcfg, RouterWeights& rw,
                            float& temperature, uint64_t& step);

RouterCheckpointHeader read_router_checkpoint_header(const std::string& path);

} // namespace aphelion