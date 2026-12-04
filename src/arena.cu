#include "blackwell/arena.hpp"
#include <algorithm>
#include <cstdio>

namespace blackwell {

GpuArena::GpuArena(size_t capacity_bytes) : capacity_(align_up(capacity_bytes, 256)) {
    BK_CUDA_CHECK(cudaMalloc(&base_, capacity_));
}

GpuArena::~GpuArena() {
    if (base_) cudaFree(base_);
}

void* GpuArena::alloc_bytes(size_t bytes, size_t alignment) {
    const size_t aligned = align_up(offset_, alignment);
    if (aligned + bytes > capacity_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "GpuArena OOM: need %.1f MB, cap %.1f MB",
                      (aligned + bytes) / (1024.0 * 1024.0), capacity_ / (1024.0 * 1024.0));
        throw std::runtime_error(buf);
    }
    offset_ = aligned + bytes;
    peak_   = std::max(peak_, offset_);
    return base_ + aligned;
}

} // namespace blackwell
