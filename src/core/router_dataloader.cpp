#include "aphelion/router_dataloader.hpp"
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
namespace {

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 2685821657736338717ULL;
}

} // namespace

RouterDataLoader::~RouterDataLoader() {
    close();
}

void RouterDataLoader::open(const std::string& path, uint64_t seed, bool shuffle,
                            uint32_t max_vocab) {
    close();

#ifdef _WIN32
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("RouterDataLoader: cannot open " + path);
    auto sz = in.tellg();
    if (sz < static_cast<std::streampos>(sizeof(RouterShardHeader))) {
        throw std::runtime_error("RouterDataLoader: invalid file size " + path);
    }
    mapped_size_ = static_cast<size_t>(sz);
    owned_buf_.resize(mapped_size_);
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(owned_buf_.data()), static_cast<std::streamsize>(mapped_size_));
    if (!in) {
        close();
        throw std::runtime_error("RouterDataLoader: read failed " + path);
    }
    mapped_ = owned_buf_.data();
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("RouterDataLoader: cannot open " + path);

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(RouterShardHeader))) {
        close();
        throw std::runtime_error("RouterDataLoader: invalid file size " + path);
    }

    mapped_size_ = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        throw std::runtime_error("RouterDataLoader: mmap failed " + path);
    }
    mapped_ = static_cast<const uint8_t*>(ptr);
#endif

    std::memcpy(&header_, mapped_, sizeof(RouterShardHeader));
    if (header_.magic != kRouterShardMagic || header_.version != kRouterShardVersion) {
        close();
        throw std::runtime_error("RouterDataLoader: bad magic/version in " + path);
    }
    if (header_.n_samples == 0 || header_.seq_len == 0 || header_.n_options == 0) {
        close();
        throw std::runtime_error("RouterDataLoader: empty shard " + path);
    }

    sample_stride_ = sizeof(int32_t) * (2 + header_.n_options) + sizeof(uint16_t) * header_.seq_len;
    size_t expected = sizeof(RouterShardHeader) + static_cast<size_t>(header_.n_samples) * sample_stride_;
    if (mapped_size_ < expected) {
        close();
        throw std::runtime_error("RouterDataLoader: truncated shard " + path);
    }

    // Validate all record indices & vocab bounds upfront (Invariant V-7)
    const int32_t T = static_cast<int32_t>(header_.seq_len);
    const int32_t K = static_cast<int32_t>(header_.n_options);
    const uint8_t* payload = mapped_ + sizeof(RouterShardHeader);
    for (uint64_t i = 0; i < header_.n_samples; ++i) {
        const uint8_t* rec = payload + i * sample_stride_;
        int32_t decide_pos = 0, target = 0;
        std::memcpy(&decide_pos, rec, sizeof(int32_t));
        std::memcpy(&target, rec + sizeof(int32_t), sizeof(int32_t));
        if (decide_pos < 0 || decide_pos >= T || target < 0 || target >= K) {
            close();
            throw std::runtime_error("RouterDataLoader: decide_pos/target out of bounds in " + path);
        }
        for (int32_t k = 0; k < K; ++k) {
            int32_t op = 0;
            std::memcpy(&op, rec + (2 + k) * sizeof(int32_t), sizeof(int32_t));
            if (op < 0 || op >= T) {
                close();
                throw std::runtime_error("RouterDataLoader: opt_pos out of bounds in " + path);
            }
        }
        if (max_vocab > 0) {
            const uint8_t* tok_ptr = rec + (2 + K) * sizeof(int32_t);
            for (int32_t t = 0; t < T; ++t) {
                uint16_t tok = 0;
                std::memcpy(&tok, tok_ptr + t * sizeof(uint16_t), sizeof(uint16_t));
                if (tok >= max_vocab) {
                    close();
                    throw std::runtime_error("RouterDataLoader: token ID >= max_vocab in " + path);
                }
            }
        }
    }

    shuffle_ = shuffle;
    base_seed_ = seed;
    order_.resize(static_cast<size_t>(header_.n_samples));
    for (uint64_t i = 0; i < header_.n_samples; ++i) order_[i] = i;
    reset(seed);
}

void RouterDataLoader::close() {
#ifndef _WIN32
    if (mapped_) {
        ::munmap(const_cast<uint8_t*>(mapped_), mapped_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    mapped_ = nullptr;
    mapped_size_ = 0;
    owned_buf_.clear();
    owned_buf_.shrink_to_fit();
}

void RouterDataLoader::shuffle_indices(uint64_t seed) {
    if (!shuffle_ || order_.size() <= 1) return;
    uint64_t st = seed;
    for (size_t i = order_.size() - 1; i > 0; --i) {
        size_t j = static_cast<size_t>(xorshift64(st) % (i + 1));
        std::swap(order_[i], order_[j]);
    }
}

void RouterDataLoader::reset(uint64_t seed) {
    base_seed_ = seed;
    epoch_ = 0;
    cursor_ = 0;
    for (uint64_t i = 0; i < header_.n_samples; ++i) order_[i] = i;
    shuffle_indices(base_seed_);
}

void RouterDataLoader::next_batch(int64_t B,
                                  int32_t* out_tokens,
                                  int32_t* out_decide_pos,
                                  int32_t* out_opt_pos,
                                  int32_t* out_targets) {
    const int64_t T = seq_len();
    const int64_t K = n_options();
    const uint8_t* payload = mapped_ + sizeof(RouterShardHeader);

    for (int64_t b = 0; b < B; ++b) {
        if (cursor_ >= header_.n_samples) {
            cursor_ = 0;
            ++epoch_;
            shuffle_indices(base_seed_ + epoch_ * 0x9E3779B97F4A7C15ULL);
        }
        uint64_t idx = order_[cursor_++];
        const uint8_t* rec = payload + idx * sample_stride_;

        int32_t decide_pos = 0, target = 0;
        std::memcpy(&decide_pos, rec, sizeof(int32_t));
        std::memcpy(&target, rec + sizeof(int32_t), sizeof(int32_t));
        out_decide_pos[b] = decide_pos;
        out_targets[b] = target;

        std::memcpy(out_opt_pos + b * K, rec + 2 * sizeof(int32_t), static_cast<size_t>(K) * sizeof(int32_t));

        const uint8_t* tok_ptr = rec + (2 + K) * sizeof(int32_t);
        int32_t* dst_tok = out_tokens + b * T;
        for (int64_t t = 0; t < T; ++t) {
            uint16_t tok = 0;
            std::memcpy(&tok, tok_ptr + t * sizeof(uint16_t), sizeof(uint16_t));
            dst_tok[t] = static_cast<int32_t>(tok);
        }
    }
}

} // namespace aphelion
