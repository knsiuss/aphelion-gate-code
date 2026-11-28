#pragma once

#include "aphelion/cuda_utils.hpp"
#include "aphelion/model_v0.hpp"
#include <cstdint>
#include <string>

namespace aphelion {

struct TrainStateMeta {
    int32_t step = 0;
    uint64_t seed = 42;
    float lr = 3e-4f;
    int64_t n_params = 0;
};

// Writes weights, AdamW m/v states, and training metadata to disk.
void save_checkpoint(const std::string& path, const V0Config& cfg,
                     const V0Weights& w, const float* d_m, const float* d_v,
                     const TrainStateMeta& meta, cudaStream_t stream = nullptr);

// Restores weights, AdamW m/v states, and training metadata from disk.
void load_checkpoint(const std::string& path, const V0Config& cfg,
                     V0Weights& w, float* d_m, float* d_v,
                     TrainStateMeta& meta, cudaStream_t stream = nullptr);

} // namespace aphelion