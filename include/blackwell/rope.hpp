#pragma once

#include "blackwell/common.hpp"
#include <cstdint>

namespace blackwell {

// Vision QKV Split + optional q_norm/k_norm (RMSNorm) + 2D Axial Split-Half RoPE -> BF16 Q, K, V
void launch_vision_qkv_rope_bf16(
    const bf16*    qkv,       // [T, 3 * H * d]
    const bf16*    q_norm,    // [d] nullable
    const bf16*    k_norm,    // [d] nullable
    const int32_t* pos_y,     // [T]
    const int32_t* pos_x,     // [T]
    bf16*          q_out,     // [T, H, d]
    bf16*          k_out,     // [T, H, d]
    bf16*          v_out,     // [T, H, d]
    int32_t        num_tokens,
    int32_t        num_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream);

// Vision QKV Split + optional q_norm/k_norm + 2D Axial Split-Half RoPE + Per-(Token,Head) FP8 E4M3 quantization
void launch_vision_qkv_rope_fp8(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_y,
    const int32_t* pos_x,
    fp8_e4m3*      q_out,
    fp8_e4m3*      k_out,
    fp8_e4m3*      v_out,
    float*         q_scale,
    float*         k_scale,
    float*         v_scale,
    int32_t        num_tokens,
    int32_t        num_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream);

// Decoder QKV Split + Interleaved 1D/3D M-RoPE [sec0, sec1, rest] + direct KV Cache write.
// For standard 1D RoPE, pass pos_t == pos_h == pos_w.
// Pass dev_kv_offset != nullptr to read kv_offset dynamically on device (Zero-Recapture CUDA Graph safe!).
void launch_decoder_qkv_mrope_kvwrite(
    const bf16*    qkv,           // [M, (Hq + 2*Hkv) * d]
    const int32_t* pos_t,         // [M]
    const int32_t* pos_h,         // [M]
    const int32_t* pos_w,         // [M]
    bf16*          q_out,         // [M, Hq, d]
    bf16*          k_cache,       // [max_seq, Hkv, d]
    bf16*          v_cache,       // [max_seq, Hkv, d]
    int32_t        num_tokens,    // M
    int32_t        kv_offset,     // past_len (ignored if dev_kv_offset != nullptr)
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    int32_t        sec0,
    int32_t        sec1,
    float          rope_theta,
    cudaStream_t   stream,
    const int32_t* dev_kv_offset = nullptr);

} // namespace blackwell
