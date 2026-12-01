#include "aphelion/calibration.hpp"
#include "aphelion/dataloader.hpp"
#include "aphelion/router_dataloader.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void write_pretrain_shard(const std::string& path,
                          uint32_t magic,
                          uint32_t version,
                          uint64_t declared_tokens,
                          uint32_t vocab_size,
                          const std::vector<uint16_t>& payload) {
    aphelion::ShardHeader hdr{};
    hdr.magic = magic;
    hdr.version = version;
    hdr.num_tokens = declared_tokens;
    hdr.vocab_size = vocab_size;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(uint16_t)));
    }
}

struct RouterSample {
    int32_t decide_pos;
    int32_t target;
    std::vector<int32_t> opt_pos;
    std::vector<uint16_t> tokens;
};

void write_router_shard(const std::string& path,
                        uint32_t magic,
                        uint32_t version,
                        uint32_t seq_len,
                        uint32_t n_options,
                        const std::vector<RouterSample>& samples) {
    aphelion::RouterShardHeader hdr{};
    hdr.magic = magic;
    hdr.version = version;
    hdr.n_samples = samples.size();
    hdr.seq_len = seq_len;
    hdr.n_options = n_options;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (const auto& s : samples) {
        out.write(reinterpret_cast<const char*>(&s.decide_pos), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(&s.target), sizeof(int32_t));
        out.write(reinterpret_cast<const char*>(s.opt_pos.data()),
                  static_cast<std::streamsize>(n_options * sizeof(int32_t)));
        out.write(reinterpret_cast<const char*>(s.tokens.data()),
                  static_cast<std::streamsize>(seq_len * sizeof(uint16_t)));
    }
}

void test_p6_pretrain_dataloader(const std::filesystem::path& tmp_dir) {
    const std::string shard_path = (tmp_dir / "p6_pretrain.bin").string();
    std::mt19937_64 rng(12345);
    const uint32_t vocab = 256;
    const uint64_t N = 257; // prime length exercises wrap-around boundary
    std::vector<uint16_t> toks(N);
    for (uint64_t i = 0; i < N; ++i) {
        toks[i] = static_cast<uint16_t>(rng() % vocab);
    }
    write_pretrain_shard(shard_path, aphelion::kShardMagic, aphelion::kShardVersion, N, vocab, toks);

    // Property: shifted next-token targets + skip(bt) matches sequential next_batch across world_size
    aphelion::BinaryShardLoader seq_loader, r0_loader, r1_loader;
    seq_loader.open(shard_path, vocab);
    r0_loader.open(shard_path, vocab);
    r1_loader.open(shard_path, vocab);

    const int64_t B = 2, T = 16, bt = B * T;
    std::vector<int32_t> s_in(bt), s_tgt(bt), r0_in(bt), r0_tgt(bt), r1_in(bt), r1_tgt(bt);
    for (int step = 0; step < 18; ++step) {
        seq_loader.next_batch(s_in.data(), s_tgt.data(), B, T);
        r0_loader.next_batch(r0_in.data(), r0_tgt.data(), B, T);
        r0_loader.skip(static_cast<uint64_t>(bt));
        check(s_in == r0_in && s_tgt == r0_tgt, "P6: rank 0 skip matches sequential batch");

        seq_loader.next_batch(s_in.data(), s_tgt.data(), B, T);
        r1_loader.skip(static_cast<uint64_t>(bt));
        r1_loader.next_batch(r1_in.data(), r1_tgt.data(), B, T);
        check(s_in == r1_in && s_tgt == r1_tgt, "P6: rank 1 skip matches sequential batch");
        check(r0_loader.position() == r1_loader.position(), "P6: rank positions stay locked across wrap");
    }

    // Check seek modulo wrap
    seq_loader.seek(N + 7);
    check(seq_loader.position() == 7, "P6: seek wraps modulo num_tokens");
    seq_loader.next_batch(s_in.data(), s_tgt.data(), 1, 4);
    check(s_in[0] == toks[7] && s_tgt[0] == toks[8], "P6: shifted target invariant");
    seq_loader.close(); r0_loader.close(); r1_loader.close();

    // V-7 Rejections: bad magic, truncated file, OOB token >= max_vocab
    const std::string bad_magic = (tmp_dir / "bad_magic.bin").string();
    write_pretrain_shard(bad_magic, 0xDEADBEEFu, aphelion::kShardVersion, N, vocab, toks);
    check(expect_throws([&]() { aphelion::BinaryShardLoader l; l.open(bad_magic, vocab); }),
          "P6/V-7: reject bad shard magic");

    const std::string trunc_path = (tmp_dir / "trunc.bin").string();
    write_pretrain_shard(trunc_path, aphelion::kShardMagic, aphelion::kShardVersion, N, vocab, {1, 2, 3});
    check(expect_throws([&]() { aphelion::BinaryShardLoader l; l.open(trunc_path, vocab); }),
          "P6/V-7: reject truncated shard");

    std::vector<uint16_t> oob_toks = toks;
    oob_toks[42] = vocab; // exactly equal to max_vocab -> invalid!
    const std::string oob_path = (tmp_dir / "oob_tok.bin").string();
    write_pretrain_shard(oob_path, aphelion::kShardMagic, aphelion::kShardVersion, N, vocab, oob_toks);
    check(expect_throws([&]() { aphelion::BinaryShardLoader l; l.open(oob_path, vocab); }),
          "P6/V-7: reject token >= max_vocab");
}

void test_p6_router_dataloader(const std::filesystem::path& tmp_dir) {
    const uint32_t T = 12, K = 3, N = 15, vocab = 128;
    std::vector<RouterSample> samples(N);
    for (uint32_t i = 0; i < N; ++i) {
        samples[i].decide_pos = static_cast<int32_t>(i % T);
        samples[i].target = static_cast<int32_t>(i % K);
        samples[i].opt_pos = {0, static_cast<int32_t>(T / 2), static_cast<int32_t>(T - 1)};
        samples[i].tokens.assign(T, static_cast<uint16_t>(i + 1));
    }
    const std::string rbin = (tmp_dir / "p6_router.rbin").string();
    write_router_shard(rbin, aphelion::kRouterShardMagic, aphelion::kRouterShardVersion, T, K, samples);

    // Determinism + full epoch coverage
    aphelion::RouterDataLoader d1, d2;
    d1.open(rbin, 777, true, vocab);
    d2.open(rbin, 777, true, vocab);

    std::vector<int32_t> tok1(5 * T), dec1(5), opt1(5 * K), tgt1(5);
    std::vector<int32_t> tok2(5 * T), dec2(5), opt2(5 * K), tgt2(5);
    std::set<int32_t> seen_ids;
    for (int b = 0; b < 3; ++b) {
        d1.next_batch(5, tok1.data(), dec1.data(), opt1.data(), tgt1.data());
        d2.next_batch(5, tok2.data(), dec2.data(), opt2.data(), tgt2.data());
        check(tok1 == tok2 && dec1 == dec2 && opt1 == opt2 && tgt1 == tgt2,
              "P6: RouterDataLoader deterministic shuffle under equal seed");
        for (int i = 0; i < 5; ++i) seen_ids.insert(tok1[static_cast<size_t>(i * T)]);
    }
    check(seen_ids.size() == N, "P6: RouterDataLoader covers every sample in 1 epoch");
    d1.close(); d2.close();

    // V-7 upfront validation: OOB decide_pos, opt_pos, target, token
    auto bad_dec = samples; bad_dec[4].decide_pos = static_cast<int32_t>(T);
    const std::string p_dec = (tmp_dir / "bad_dec.rbin").string();
    write_router_shard(p_dec, aphelion::kRouterShardMagic, aphelion::kRouterShardVersion, T, K, bad_dec);
    check(expect_throws([&]() { aphelion::RouterDataLoader l; l.open(p_dec, 1, false, vocab); }),
          "P6/V-7: reject OOB decide_pos in open()");

    auto bad_opt = samples; bad_opt[2].opt_pos[1] = -1;
    const std::string p_opt = (tmp_dir / "bad_opt.rbin").string();
    write_router_shard(p_opt, aphelion::kRouterShardMagic, aphelion::kRouterShardVersion, T, K, bad_opt);
    check(expect_throws([&]() { aphelion::RouterDataLoader l; l.open(p_opt, 1, false, vocab); }),
          "P6/V-7: reject negative opt_pos in open()");

    auto bad_tgt = samples; bad_tgt[1].target = static_cast<int32_t>(K);
    const std::string p_tgt = (tmp_dir / "bad_tgt.rbin").string();
    write_router_shard(p_tgt, aphelion::kRouterShardMagic, aphelion::kRouterShardVersion, T, K, bad_tgt);
    check(expect_throws([&]() { aphelion::RouterDataLoader l; l.open(p_tgt, 1, false, vocab); }),
          "P6/V-7: reject OOB target in open()");

    auto bad_tok = samples; bad_tok[3].tokens[5] = vocab;
    const std::string p_tok = (tmp_dir / "bad_tok.rbin").string();
    write_router_shard(p_tok, aphelion::kRouterShardMagic, aphelion::kRouterShardVersion, T, K, bad_tok);
    check(expect_throws([&]() { aphelion::RouterDataLoader l; l.open(p_tok, 1, false, vocab); }),
          "P6/V-7: reject OOB router token >= max_vocab in open()");
}

void test_p7_calibration_properties() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    // 1. Overconfident vs underconfident + NLL optimality across random trials
    for (int trial = 0; trial < 20; ++trial) {
        const int64_t N = 64, K = 4;
        std::vector<float> logits(static_cast<size_t>(N * K));
        std::vector<int32_t> targets(static_cast<size_t>(N));
        for (int64_t i = 0; i < N; ++i) {
            targets[i] = static_cast<int32_t>(i % K);
            for (int64_t k = 0; k < K; ++k) logits[i * K + k] = dist(rng);
        }
        auto m1 = aphelion::eval_calibration(logits.data(), targets.data(), N, K, 1.0f);
        check(m1.nll >= 0.0f && std::isfinite(m1.nll), "P7: NLL finite non-negative");
        check(m1.brier_score >= 0.0f && m1.brier_score <= 2.0f, "P7: Brier in [0,2]");
        check(m1.ece >= -1e-6f && m1.ece <= 1.0001f, "P7: ECE in [0,1]");
        check(m1.accuracy >= 0.0f && m1.accuracy <= 1.0f, "P7: Acc in [0,1]");

        float t_opt = aphelion::fit_temperature(logits.data(), targets.data(), N, K);
        check(std::isfinite(t_opt) && t_opt > 0.0f, "P7: T_opt finite positive");
        auto m_opt = aphelion::eval_calibration(logits.data(), targets.data(), N, K, t_opt);
        check(m_opt.nll <= m1.nll + 1e-4f, "P7: fit_temperature does not worsen NLL");
    }

    // 2. V-5 regression: widened log(T) in [-5, 5] reaches T > exp(3) ~ 20.08 on massively overconfident wrong logits
    {
        const int64_t N = 40, K = 3;
        std::vector<float> logits(N * K, 0.0f);
        std::vector<int32_t> targets(N, 0);
        for (int64_t i = 0; i < N; ++i) {
            if (i % 4 == 0) {
                // Overconfident wrong prediction: T needs to smooth heavily (> 25)
                logits[i * K + 0] = 0.0f;
                logits[i * K + 1] = 25.0f;
            } else {
                logits[i * K + 0] = 5.0f;
                logits[i * K + 1] = 0.0f;
            }
        }
        float t_opt = aphelion::fit_temperature(logits.data(), targets.data(), N, K);
        auto m_old_cap = aphelion::eval_calibration(logits.data(), targets.data(), N, K, std::exp(3.0f));
        auto m_opt = aphelion::eval_calibration(logits.data(), targets.data(), N, K, t_opt);
        check(t_opt > std::exp(3.0f), "P7/V-5: T_opt breaks old exp(3) ceiling");
        check(m_opt.nll < m_old_cap.nll, "P7/V-5: widened temperature search achieves strictly lower NLL");
    }

    // 3. Invalid inputs throw
    std::vector<float> l = {1.0f, 2.0f};
    std::vector<int32_t> bad_t = {2};
    check(expect_throws([&]() { aphelion::eval_calibration(l.data(), bad_t.data(), 1, 2, 1.0f); }),
          "P7/V-5: eval_calibration rejects target >= K");
    check(expect_throws([&]() { aphelion::fit_temperature(l.data(), bad_t.data(), 1, 2); }),
          "P7/V-5: fit_temperature rejects target >= K");
    std::vector<int32_t> ok_t = {0};
    auto m_zero_t = aphelion::eval_calibration(l.data(), ok_t.data(), 1, 2, 0.0f);
    check(std::isfinite(m_zero_t.nll) && m_zero_t.nll >= 0.0f,
          "P7/V-5: eval_calibration clamps non-positive temperature safely");
}

} // namespace

int main() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "aphelion_prop_cpu";
    std::filesystem::create_directories(tmp_dir);

    test_p6_pretrain_dataloader(tmp_dir);
    test_p6_router_dataloader(tmp_dir);
    test_p7_calibration_properties();

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    if (g_failures == 0) {
        std::printf("[PASS] All CPU property checks (P6, P7, V-5, V-7) passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d CPU property check(s) failed\n", g_failures);
    return 1;
}
