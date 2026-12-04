#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace blackwell {

using bf16     = __nv_bfloat16;
using fp8_e4m3 = __nv_fp8_e4m3;

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d in `%s`",
                      static_cast<int>(err), cudaGetErrorString(err), file, line, expr);
        throw std::runtime_error(buf);
    }
}

#define BK_CUDA_CHECK(expr) ::blackwell::cuda_check((expr), #expr, __FILE__, __LINE__)

constexpr size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// Blackwell Native OCP Microscaling MXFP8 (VEC32_UE8M0) weight descriptor.
// Every 32 contiguous elements along K share one 8-bit UE8M0 power-of-2 scale factor
// stored in cuBLASLt's 128x4 swizzled block-scaling layout.
struct MxFp8Weight {
    const fp8_e4m3* data = nullptr; // [N, K] row-major FP8 E4M3
    const uint8_t*  sf   = nullptr; // swizzled 128x4 UE8M0 scale factors
};

} // namespace blackwell
