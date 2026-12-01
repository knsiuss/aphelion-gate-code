#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aphelion {

constexpr uint32_t kShardMagic = 0x41504453; // "APDS"
constexpr uint32_t kShardVersion = 1;
constexpr size_t kShardHeaderBytes = 1024;

struct ShardHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t num_tokens;
    uint32_t vocab_size;
    uint32_t reserved[251]; // Pad total size to exactly 1024 bytes
};
static_assert(sizeof(ShardHeader) == kShardHeaderBytes, "ShardHeader must be 1024 bytes");

class BinaryShardLoader {
public:
    BinaryShardLoader() = default;
    ~BinaryShardLoader();

    BinaryShardLoader(const BinaryShardLoader&) = delete;
    BinaryShardLoader& operator=(const BinaryShardLoader&) = delete;

    void open(const std::string& path, uint32_t max_vocab = 0);
    void close();

    // Fills h_in [B * T] and h_tgt [B * T] with shifted uint16 -> int32 tokens.
    void next_batch(int32_t* h_in, int32_t* h_tgt, int64_t B, int64_t T);
    void skip(uint64_t num_tokens_to_skip);

    void seek(uint64_t token_pos);
    uint64_t position() const { return pos_; }
    uint64_t num_tokens() const { return num_tokens_; }
    uint32_t vocab_size() const { return vocab_size_; }

private:
    int fd_ = -1;
    void* map_base_ = nullptr;
    size_t map_bytes_ = 0;
    std::vector<uint8_t> owned_buf_;
    const uint16_t* tokens_ = nullptr;
    uint64_t num_tokens_ = 0;
    uint32_t vocab_size_ = 0;
    uint64_t pos_ = 0;
};

} // namespace aphelion
