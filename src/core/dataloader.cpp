#include "aphelion/dataloader.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace aphelion {

BinaryShardLoader::~BinaryShardLoader() {
    close();
}

void BinaryShardLoader::open(const std::string& path) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "[DATA ERROR] Cannot open shard: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < kShardHeaderBytes) {
        std::fprintf(stderr, "[DATA ERROR] Invalid shard file size: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    map_bytes_ = static_cast<size_t>(st.st_size);
    map_base_ = ::mmap(nullptr, map_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_base_ == MAP_FAILED) {
        map_base_ = nullptr;
        std::fprintf(stderr, "[DATA ERROR] mmap failed for: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    ::madvise(map_base_, map_bytes_, MADV_SEQUENTIAL);

    ShardHeader hdr{};
    std::memcpy(&hdr, map_base_, sizeof(ShardHeader));
    if (hdr.magic != kShardMagic || hdr.version != kShardVersion) {
        std::fprintf(stderr, "[DATA ERROR] Bad shard header (magic=0x%x ver=%u)\n",
                     hdr.magic, hdr.version);
        std::exit(EXIT_FAILURE);
    }

    size_t expected_bytes = kShardHeaderBytes + static_cast<size_t>(hdr.num_tokens) * sizeof(uint16_t);
    if (map_bytes_ < expected_bytes || hdr.num_tokens < 2) {
        std::fprintf(stderr, "[DATA ERROR] Truncated shard: have %zu bytes, need %zu\n",
                     map_bytes_, expected_bytes);
        std::exit(EXIT_FAILURE);
    }

    tokens_ = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(map_base_) + kShardHeaderBytes);
    num_tokens_ = hdr.num_tokens;
    vocab_size_ = hdr.vocab_size;
    pos_ = 0;
}

void BinaryShardLoader::close() {
    if (map_base_ != nullptr) {
        ::munmap(map_base_, map_bytes_);
        map_base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    map_bytes_ = 0;
    tokens_ = nullptr;
    num_tokens_ = 0;
    vocab_size_ = 0;
    pos_ = 0;
}

void BinaryShardLoader::seek(uint64_t token_pos) {
    if (num_tokens_ == 0) {
        pos_ = 0;
        return;
    }
    pos_ = token_pos % num_tokens_;
}

void BinaryShardLoader::next_batch(int32_t* h_in, int32_t* h_tgt, int64_t B, int64_t T) {
    uint64_t needed = static_cast<uint64_t>(B) * static_cast<uint64_t>(T);
    if (num_tokens_ <= needed) {
        std::fprintf(stderr, "[DATA ERROR] Shard too small (%llu tokens) for batch (%llu)\n",
                     static_cast<unsigned long long>(num_tokens_),
                     static_cast<unsigned long long>(needed));
        std::exit(EXIT_FAILURE);
    }

    if (pos_ + needed + 1 > num_tokens_) {
        pos_ = 0;
    }

    for (uint64_t i = 0; i < needed; ++i) {
        h_in[i] = static_cast<int32_t>(tokens_[pos_ + i]);
        h_tgt[i] = static_cast<int32_t>(tokens_[pos_ + i + 1]);
    }
    pos_ += needed;
}

} // namespace aphelion