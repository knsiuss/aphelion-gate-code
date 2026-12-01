#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aphelion {

constexpr uint32_t kRouterShardMagic = 0x5242494Eu; // "RBIN"
constexpr uint32_t kRouterShardVersion = 1u;

struct RouterShardHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t n_samples;
    uint32_t seq_len;
    uint32_t n_options;
    uint32_t reserved[10];
};
static_assert(sizeof(RouterShardHeader) == 64, "RouterShardHeader must be 64 bytes");

class RouterDataLoader {
public:
    RouterDataLoader() = default;
    ~RouterDataLoader();

    RouterDataLoader(const RouterDataLoader&) = delete;
    RouterDataLoader& operator=(const RouterDataLoader&) = delete;

    void open(const std::string& path, uint64_t seed = 42, bool shuffle = true,
              uint32_t max_vocab = 0);
    void close();

    void reset(uint64_t seed);
    void next_batch(int64_t B,
                    int32_t* out_tokens,      // [B, T]
                    int32_t* out_decide_pos,  // [B]
                    int32_t* out_opt_pos,     // [B, K]
                    int32_t* out_targets);    // [B]

    uint64_t n_samples() const { return header_.n_samples; }
    int64_t seq_len() const { return static_cast<int64_t>(header_.seq_len); }
    int64_t n_options() const { return static_cast<int64_t>(header_.n_options); }
    uint64_t cursor() const { return cursor_; }
    uint64_t epoch() const { return epoch_; }

private:
    void shuffle_indices(uint64_t seed);

    int fd_ = -1;
    const uint8_t* mapped_ = nullptr;
    size_t mapped_size_ = 0;
    std::vector<uint8_t> owned_buf_;
    RouterShardHeader header_{};
    size_t sample_stride_ = 0;

    bool shuffle_ = true;
    uint64_t base_seed_ = 42;
    uint64_t epoch_ = 0;
    uint64_t cursor_ = 0;
    std::vector<uint64_t> order_;
};

} // namespace aphelion
