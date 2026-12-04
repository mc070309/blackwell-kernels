#pragma once

#include "blackwell/common.hpp"
#include <cstddef>

namespace blackwell {

// Zero-fragmentation GPU scratch bump allocator with RAII lexical scopes.
class GpuArena {
public:
    explicit GpuArena(size_t capacity_bytes);
    ~GpuArena();

    GpuArena(const GpuArena&)            = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    void* alloc_bytes(size_t bytes, size_t alignment = 256);

    template <typename T>
    T* alloc(size_t count, size_t alignment = 256) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), alignment));
    }

    size_t save() const noexcept { return offset_; }
    void   restore(size_t mark) noexcept { offset_ = mark; }
    void   reset() noexcept { offset_ = 0; }
    size_t capacity_bytes() const noexcept { return capacity_; }
    size_t peak_bytes() const noexcept { return peak_; }

    class Scope {
    public:
        explicit Scope(GpuArena& a) noexcept : a_(a), mark_(a.save()) {}
        ~Scope() noexcept { a_.restore(mark_); }
    private:
        GpuArena& a_;
        size_t    mark_;
    };

private:
    uint8_t* base_     = nullptr;
    size_t   capacity_ = 0;
    size_t   offset_   = 0;
    size_t   peak_     = 0;
};

} // namespace blackwell
