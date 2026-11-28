#include "aphelion/dataloader.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main() {
    const char* path = "/tmp/aphelion_test_shard.bin";
    const uint64_t num_tokens = 1024;
    const uint32_t vocab_size = 32768;

    aphelion::ShardHeader hdr{};
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic = aphelion::kShardMagic;
    hdr.version = aphelion::kShardVersion;
    hdr.num_tokens = num_tokens;
    hdr.vocab_size = vocab_size;

    std::vector<uint16_t> raw(num_tokens);
    for (uint64_t i = 0; i < num_tokens; ++i) {
        raw[i] = static_cast<uint16_t>((i * 13 + 5) % vocab_size);
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "[FAIL] Cannot create test shard\n");
        return EXIT_FAILURE;
    }
    std::fwrite(&hdr, 1, sizeof(hdr), f);
    std::fwrite(raw.data(), sizeof(uint16_t), raw.size(), f);
    std::fclose(f);

    aphelion::BinaryShardLoader loader;
    loader.open(path);

    const int64_t B = 2, T = 16;
    std::vector<int32_t> h_in(B * T), h_tgt(B * T);
    loader.next_batch(h_in.data(), h_tgt.data(), B, T);

    for (int64_t i = 0; i < B * T; ++i) {
        if (h_in[i] != raw[i] || h_tgt[i] != raw[i + 1]) {
            std::fprintf(stderr, "[FAIL] Mismatch at idx %lld\n", static_cast<long long>(i));
            return EXIT_FAILURE;
        }
    }

    // Verify deterministic seek & replay
    uint64_t saved_pos = loader.position();
    std::vector<int32_t> h_in2(B * T), h_tgt2(B * T);
    loader.next_batch(h_in.data(), h_tgt.data(), B, T);
    loader.seek(saved_pos);
    loader.next_batch(h_in2.data(), h_tgt2.data(), B, T);

    if (h_in != h_in2 || h_tgt != h_tgt2) {
        std::fprintf(stderr, "[FAIL] Seek replay mismatch\n");
        return EXIT_FAILURE;
    }

    std::printf("[PASS] dataloader mmap + uint16 + seek replay (%llu tokens, pos=%llu)\n",
                static_cast<unsigned long long>(loader.num_tokens()),
                static_cast<unsigned long long>(loader.position()));
    return EXIT_SUCCESS;
}