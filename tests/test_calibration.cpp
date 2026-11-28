#include "aphelion/calibration.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    const int64_t N = 100;
    const int64_t K = 4;
    std::vector<float> logits(N * K, 0.0f);
    std::vector<int32_t> targets(N, 0);

    for (int64_t i = 0; i < N; ++i) {
        int32_t pred = static_cast<int32_t>(i % K);
        // 80% accurate, 20% overconfident wrong predictions
        targets[i] = (i % 5 == 0) ? ((pred + 1) % K) : pred;
        for (int64_t k = 0; k < K; ++k) {
            logits[i * K + k] = (k == pred) ? 6.0f : 0.0f;
        }
    }

    aphelion::CalibrationMetrics raw = aphelion::eval_calibration(logits.data(), targets.data(), N, K, 1.0f);
    float t_opt = aphelion::fit_temperature(logits.data(), targets.data(), N, K);
    aphelion::CalibrationMetrics cal = aphelion::eval_calibration(logits.data(), targets.data(), N, K, t_opt);

    bool ok = (t_opt > 1.0f) && (cal.nll < raw.nll) && (cal.ece < raw.ece) &&
              (std::fabs(cal.accuracy - raw.accuracy) < 1e-6f);

    std::printf("[%s] Calibration: T=%.3f | NLL %.4f -> %.4f | ECE %.4f -> %.4f | Acc=%.2f%%\n",
                ok ? "PASS" : "FAIL", t_opt, raw.nll, cal.nll, raw.ece, cal.ece, cal.accuracy * 100.0f);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
