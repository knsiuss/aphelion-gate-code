#pragma once

#include <cstdint>

namespace aphelion {

struct CalibrationMetrics {
    float temperature = 1.0f;
    float accuracy    = 0.0f;
    float nll         = 0.0f;
    float brier_score = 0.0f;
    float ece         = 0.0f;
};

CalibrationMetrics eval_calibration(const float* logits, const int32_t* targets,
                                    int64_t N, int64_t K,
                                    float temperature = 1.0f, int n_bins = 10);

float fit_temperature(const float* logits, const int32_t* targets,
                      int64_t N, int64_t K);

} // namespace aphelion