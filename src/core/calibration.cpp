#include "aphelion/calibration.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace aphelion {
namespace {

float compute_nll(const float* logits, const int32_t* targets,
                  int64_t N, int64_t K, float temperature) {
    const float inv_t = 1.0f / std::fmax(temperature, 1e-6f);
    double total_nll = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const float* row = logits + i * K;
        float max_v = row[0] * inv_t;
        for (int64_t k = 1; k < K; ++k) max_v = std::fmax(max_v, row[k] * inv_t);
        double sum_exp = 0.0;
        for (int64_t k = 0; k < K; ++k) sum_exp += std::exp(static_cast<double>(row[k] * inv_t - max_v));
        double log_z = static_cast<double>(max_v) + std::log(sum_exp);
        total_nll += log_z - static_cast<double>(row[targets[i]] * inv_t);
    }
    return static_cast<float>(total_nll / static_cast<double>(N));
}

} // namespace

CalibrationMetrics eval_calibration(const float* logits, const int32_t* targets,
                                    int64_t N, int64_t K,
                                    float temperature, int n_bins) {
    CalibrationMetrics m{};
    m.temperature = temperature;
    if (N <= 0 || K <= 0) return m;

    const float inv_t = 1.0f / std::fmax(temperature, 1e-6f);
    std::vector<float> probs(static_cast<size_t>(K));
    std::vector<int64_t> bin_cnt(static_cast<size_t>(n_bins), 0);
    std::vector<double> bin_acc(static_cast<size_t>(n_bins), 0.0);
    std::vector<double> bin_conf(static_cast<size_t>(n_bins), 0.0);

    double total_nll = 0.0, total_brier = 0.0;
    int64_t correct = 0;

    for (int64_t i = 0; i < N; ++i) {
        const float* row = logits + i * K;
        int32_t tgt = targets[i];

        float max_v = row[0] * inv_t;
        int64_t pred = 0;
        for (int64_t k = 1; k < K; ++k) {
            float v = row[k] * inv_t;
            if (v > max_v) { max_v = v; pred = k; }
        }
        if (pred == tgt) ++correct;

        double sum_exp = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            double e = std::exp(static_cast<double>(row[k] * inv_t - max_v));
            probs[static_cast<size_t>(k)] = static_cast<float>(e);
            sum_exp += e;
        }

        double max_p = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            double p = static_cast<double>(probs[static_cast<size_t>(k)]) / sum_exp;
            double y = (k == tgt) ? 1.0 : 0.0;
            double diff = p - y;
            total_brier += diff * diff;
            if (p > max_p) max_p = p;
            if (k == tgt) total_nll += -std::log(std::fmax(p, 1e-12));
        }

        int bin = static_cast<int>(max_p * static_cast<double>(n_bins));
        if (bin >= n_bins) bin = n_bins - 1;
        if (bin < 0) bin = 0;
        bin_cnt[static_cast<size_t>(bin)] += 1;
        bin_acc[static_cast<size_t>(bin)] += (pred == tgt) ? 1.0 : 0.0;
        bin_conf[static_cast<size_t>(bin)] += max_p;
    }

    double ece = 0.0;
    for (int b = 0; b < n_bins; ++b) {
        if (bin_cnt[static_cast<size_t>(b)] > 0) {
            ece += std::fabs(bin_acc[static_cast<size_t>(b)] - bin_conf[static_cast<size_t>(b)]) / static_cast<double>(N);
        }
    }

    m.accuracy    = static_cast<float>(static_cast<double>(correct) / static_cast<double>(N));
    m.nll         = static_cast<float>(total_nll / static_cast<double>(N));
    m.brier_score = static_cast<float>(total_brier / static_cast<double>(N));
    m.ece         = static_cast<float>(ece);
    return m;
}

float fit_temperature(const float* logits, const int32_t* targets, int64_t N, int64_t K) {
    if (N <= 0 || K <= 0) return 1.0f;
    const double phi = 0.6180339887498949;
    double lo = -3.0, hi = 3.0; // T in [exp(-3), exp(3)] ~ [0.05, 20.0]
    double c = hi - phi * (hi - lo);
    double d = lo + phi * (hi - lo);
    double fc = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(c)));
    double fd = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(d)));

    for (int iter = 0; iter < 60; ++iter) {
        if (fc < fd) {
            hi = d; d = c; fd = fc;
            c = hi - phi * (hi - lo);
            fc = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(c)));
        } else {
            lo = c; c = d; fc = fd;
            d = lo + phi * (hi - lo);
            fd = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(d)));
        }
    }
    return static_cast<float>(std::exp(0.5 * (lo + hi)));
}

} // namespace aphelion