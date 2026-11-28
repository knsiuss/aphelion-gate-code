#pragma once

#include "aphelion/cuda_utils.hpp"
#include "aphelion/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace aphelion {

class GpuArena {
public:
    GpuArena() = default;
    ~GpuArena();

    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    void init(size_t capacity_bytes);
    void reset(); // Reset offset ke 0 tanpa cudaFree (untuk scratch/activations)

    void* alloc_raw(size_t bytes);

    template <typename T>
    TensorView<T> alloc(std::initializer_list<int64_t> dims) {
        TensorView<T> view;
        view.ndim = static_cast<int>(dims.size());
        size_t idx = 0;
        for (int64_t d : dims) view.shape[idx++] = d;
        view.data = static_cast<T*>(alloc_raw(view.nbytes()));
        return view;
    }

    size_t used_bytes() const { return offset_; }
    size_t capacity_bytes() const { return capacity_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

} // namespace aphelion