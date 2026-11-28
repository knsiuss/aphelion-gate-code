#include "aphelion/arena.hpp"
#include <cstdio>
#include <cstdlib>

namespace aphelion {

GpuArena::~GpuArena() {
    if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
}

void GpuArena::init(size_t capacity_bytes) {
    if (base_ != nullptr) {
        std::fprintf(stderr, "[ARENA ERROR] Already initialized.\n");
        std::exit(EXIT_FAILURE);
    }
    capacity_ = align_up(capacity_bytes);
    offset_ = 0;
    CUDA_CHECK(cudaMalloc(&base_, capacity_));
    CUDA_CHECK(cudaMemset(base_, 0, capacity_));
}

void GpuArena::reset() { offset_ = 0; }

void* GpuArena::alloc_raw(size_t bytes) {
    size_t aligned = align_up(bytes);
    if (offset_ + aligned > capacity_) {
        std::fprintf(stderr,
                     "[ARENA OOM] Requested %zu B (aligned %zu B), "
                     "used %zu / %zu B\n",
                     bytes, aligned, offset_, capacity_);
        std::exit(EXIT_FAILURE);
    }
    void* ptr = base_ + offset_;
    offset_ += aligned;
    return ptr;
}

} // namespace aphelion