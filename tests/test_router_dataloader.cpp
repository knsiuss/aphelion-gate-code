#include "aphelion/router_dataloader.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main() {
    const std::string path = "/tmp/test_router.rbin";
    const uint64_t N = 16;
    const uint32_t T = 32, K = 4;

    aphelion::RouterShardHeader hdr{};
    hdr.magic = aphelion::kRouterShardMagic;
    hdr.version = aphelion::kRouterShardVersion;
    hdr.n_samples = N;
    hdr.seq_len = T;
    hdr.n_options = K;

    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        for (uint64_t i = 0; i < N; ++i) {
            int32_t decide_pos = static_cast<int32_t>(T - 1);
            int32_t target = static_cast<int32_t>(i % K);
            int32_t opt_pos[4] = {4, 10, 16, 22};
            std::vector<uint16_t> toks(T, static_cast<uint16_t>(100 + i));
            out.write(reinterpret_cast<const char*>(&decide_pos), sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(&target), sizeof(int32_t));
            out.write(reinterpret_cast<const char*>(opt_pos), sizeof(opt_pos));
            out.write(reinterpret_cast<const char*>(toks.data()), T * sizeof(uint16_t));
        }
    }

    aphelion::RouterDataLoader dl1, dl2;
    dl1.open(path, 1234, true);
    dl2.open(path, 1234, true);

    const int64_t B = 4;
    std::vector<int32_t> tok1(B * T), dec1(B), opt1(B * K), tgt1(B);
    std::vector<int32_t> tok2(B * T), dec2(B), opt2(B * K), tgt2(B);

    dl1.next_batch(B, tok1.data(), dec1.data(), opt1.data(), tgt1.data());
    dl2.next_batch(B, tok2.data(), dec2.data(), opt2.data(), tgt2.data());

    bool ok = (tok1 == tok2) && (dec1 == dec2) && (opt1 == opt2) && (tgt1 == tgt2);
    for (int64_t b = 0; b < B; ++b) {
        int32_t sample_id = tok1[b * T] - 100;
        if (dec1[b] != static_cast<int32_t>(T - 1) || tgt1[b] != (sample_id % static_cast<int32_t>(K))) {
            ok = false;
        }
    }

    std::printf("[%s] RouterDataLoader mmap + deterministic shuffle\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}