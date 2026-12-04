#pragma once

#include "blackwell/common.hpp"
#include <cstdint>

namespace blackwell {

// Fused SwiGLU: out = SiLU(gate) * up where gate_up has shape [rows, 2 * d_ff] (gate = [0:d_ff], up = [d_ff:2*d_ff]).
void launch_fused_swiglu(
    const bf16*  gate_up,
    bf16*        out,
    int32_t      rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Zero-Quantization Fused SwiGLU writing Blackwell MXFP8 (VEC32_UE8M0) directly (d_ff % 32 == 0).
void launch_fused_swiglu_mxfp8(
    const bf16*  gate_up,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Fused GeGLU: out = GELU_tanh(gate) * up where gate_up has shape [rows, 2 * d_ff] (Gemma / SigLIP style).
void launch_fused_geglu(
    const bf16*  gate_up,
    bf16*        out,
    int32_t      rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Zero-Quantization Fused GeGLU writing Blackwell MXFP8 (VEC32_UE8M0) directly (d_ff % 32 == 0).
void launch_fused_geglu_mxfp8(
    const bf16*  gate_up,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      d_ff,
    cudaStream_t stream);

} // namespace blackwell
