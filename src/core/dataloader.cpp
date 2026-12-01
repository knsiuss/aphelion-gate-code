#include "aphelion/dataloader.hpp"
#include <cstring>
#include <fstream>
#include <stdexcept>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aphelion {

BinaryShardLoader::~BinaryShardLoader() {
    close();
}

void BinaryShardLoader::open(const std::string& path, uint32_t max_vocab) {
    close();

#ifdef _WIN32
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("BinaryShardLoader: cannot open " + path);
    auto sz = in.tellg();
    if (sz < static_cast<std::streampos>(kShardHeaderBytes)) {
        throw std::runtime_error("BinaryShardLoader: invalid shard file size " + path);
    }
    map_bytes_ = static_cast<size_t>(sz);
    owned_buf_.resize(map_bytes_);
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(owned_buf_.data()), static_cast<std::streamsize>(map_bytes_));
    if (!in) {
        close();
        throw std::runtime_error("BinaryShardLoader: read failed " + path);
    }
    const uint8_t* base = owned_buf_.data();
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("BinaryShardLoader: cannot open " + path);

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < kShardHeaderBytes) {
        close();
        throw std::runtime_error("BinaryShardLoader: invalid shard file size " + path);
    }

    map_bytes_ = static_cast<size_t>(st.st_size);
    map_base_ = ::mmap(nullptr, map_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_base_ == MAP_FAILED) {
        map_base_ = nullptr;
        close();
        throw std::runtime_error("BinaryShardLoader: mmap failed " + path);
    }
    ::madvise(map_base_, map_bytes_, MADV_SEQUENTIAL);
    const uint8_t* base = static_cast<const uint8_t*>(map_base_);
#endif

    ShardHeader hdr{};
    std::memcpy(&hdr, base, sizeof(ShardHeader));
    if (hdr.magic != kShardMagic || hdr.version != kShardVersion) {
        close();
        throw std::runtime_error("BinaryShardLoader: bad shard header in " + path);
    }

    size_t expected_bytes = kShardHeaderBytes + static_cast<size_t>(hdr.num_tokens) * sizeof(uint16_t);
    if (map_bytes_ < expected_bytes || hdr.num_tokens < 2) {
        close();
        throw std::runtime_error("BinaryShardLoader: truncated shard " + path);
    }
    if (max_vocab > 0 && hdr.vocab_size > max_vocab) {
        close();
        throw std::runtime_error("BinaryShardLoader: shard vocab_size exceeds model vocab_size");
    }

    tokens_ = reinterpret_cast<const uint16_t*>(base + kShardHeaderBytes);
    num_tokens_ = hdr.num_tokens;
    vocab_size_ = hdr.vocab_size;
    pos_ = 0;

    if (max_vocab > 0) {
        for (uint64_t i = 0; i < num_tokens_; ++i) {
            if (tokens_[i] >= max_vocab) {
                close();
                throw std::runtime_error("BinaryShardLoader: token ID >= max_vocab in " + path);
            }
        }
    }
}

void BinaryShardLoader::close() {
#ifndef _WIN32
    if (map_base_ != nullptr) {
        ::munmap(map_base_, map_bytes_);
        map_base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    owned_buf_.clear();
    owned_buf_.shrink_to_fit();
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

void BinaryShardLoader::skip(uint64_t num_tokens_to_skip) {
    if (num_tokens_ <= num_tokens_to_skip) {
        throw std::runtime_error("BinaryShardLoader: shard too small for skip");
    }
    if (pos_ + num_tokens_to_skip + 1 > num_tokens_) {
        pos_ = 0;
    }
    pos_ += num_tokens_to_skip;
}

void BinaryShardLoader::next_batch(int32_t* h_in, int32_t* h_tgt, int64_t B, int64_t T) {
    uint64_t needed = static_cast<uint64_t>(B) * static_cast<uint64_t>(T);
    if (num_tokens_ <= needed) {
        throw std::runtime_error("BinaryShardLoader: shard too small for batch");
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
