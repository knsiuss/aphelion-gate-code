#include "aphelion/calibration.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aphelion {
namespace {

void validate_targets(const int32_t* targets, int64_t N, int64_t K) {
    for (int64_t i = 0; i < N; ++i) {
        if (targets[i] < 0 || targets[i] >= K) {
            throw std::runtime_error("calibration: target index out of bounds [0, K)");
        }
    }
}

double row_log_sum_exp_nll(const float* row, int32_t tgt, int64_t K, double inv_t,
                           double* out_max_p = nullptr, double* out_brier = nullptr,
                           int64_t* out_pred = nullptr) {
    double max_v = static_cast<double>(row[0]) * inv_t;
    int64_t pred = 0;
    for (int64_t k = 1; k < K; ++k) {
        double v = static_cast<double>(row[k]) * inv_t;
        if (v > max_v) {
            max_v = v;
            pred = k;
        }
    }
    double sum_exp = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        sum_exp += std::exp(static_cast<double>(row[k]) * inv_t - max_v);
    }
    double log_z = max_v + std::log(sum_exp);
    double nll = log_z - static_cast<double>(row[tgt]) * inv_t;

    if (out_pred) *out_pred = pred;
    if (out_max_p || out_brier) {
        double max_p = 0.0;
        double brier = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            double p = std::exp(static_cast<double>(row[k]) * inv_t - log_z);
            double y = (k == tgt) ? 1.0 : 0.0;
            double d = p - y;
            brier += d * d;
            if (p > max_p) max_p = p;
        }
        if (out_max_p) *out_max_p = max_p;
        if (out_brier) *out_brier = brier;
    }
    return nll;
}

float compute_nll(const float* logits, const int32_t* targets,
                  int64_t N, int64_t K, float temperature) {
    const double inv_t = 1.0 / std::fmax(static_cast<double>(temperature), 1e-6);
    double total_nll = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        total_nll += row_log_sum_exp_nll(logits + i * K, targets[i], K, inv_t);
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
    if (n_bins < 1) n_bins = 1;
    validate_targets(targets, N, K);

    const double inv_t = 1.0 / std::fmax(static_cast<double>(temperature), 1e-6);
    std::vector<int64_t> bin_cnt(static_cast<size_t>(n_bins), 0);
    std::vector<double> bin_acc(static_cast<size_t>(n_bins), 0.0);
    std::vector<double> bin_conf(static_cast<size_t>(n_bins), 0.0);

    double total_nll = 0.0, total_brier = 0.0;
    int64_t correct = 0;

    for (int64_t i = 0; i < N; ++i) {
        int32_t tgt = targets[i];
        int64_t pred = 0;
        double max_p = 0.0, row_brier = 0.0;
        total_nll += row_log_sum_exp_nll(logits + i * K, tgt, K, inv_t,
                                         &max_p, &row_brier, &pred);
        total_brier += row_brier;
        if (pred == tgt) ++correct;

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
    validate_targets(targets, N, K);

    const double phi = 0.6180339887498949;
    double lo = -5.0, hi = 5.0; // T in [exp(-5), exp(5)] ~ [0.0067, 148.41]
    double c = hi - phi * (hi - lo);
    double d = lo + phi * (hi - lo);
    double fc = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(c)));
    double fd = compute_nll(logits, targets, N, K, static_cast<float>(std::exp(d)));

    for (int iter = 0; iter < 64; ++iter) {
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
