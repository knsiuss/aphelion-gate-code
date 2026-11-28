#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace aphelion {

template <typename T>
struct TensorView {
    T* data = nullptr;
    std::array<int64_t, 4> shape = {0, 0, 0, 0};
    int ndim = 0;

    size_t numel() const {
        if (ndim == 0) return 0;
        size_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= static_cast<size_t>(shape[i]);
        return n;
    }

    size_t nbytes() const { return numel() * sizeof(T); }
};

} // namespace aphelion