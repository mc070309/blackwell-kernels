#include "blackwell/rope.hpp"

#include <cmath>

namespace blackwell {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Fast Zero-SMEM Register-Only Vision QKV + optional QK-RMSNorm + 2D Axial Split-Half RoPE (d=64).
// 4 warps/block (128 threads), 1 warp = 1 (token, head) -> lane i holds elements (i, i+32) directly in registers!
template <bool kFp8Out>
__global__ void vision_qkv_rope_d64_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    bf16*          __restrict__ q_bf16,
    bf16*          __restrict__ k_bf16,
    bf16*          __restrict__ v_bf16,
    fp8_e4m3*      __restrict__ q_fp8,
    fp8_e4m3*      __restrict__ k_fp8,
    fp8_e4m3*      __restrict__ v_fp8,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_tokens,
    int32_t                     num_heads,
    float                       freq_step,
    float                       eps) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok  = blockIdx.x * 4 + wid;
    if (tok >= num_tokens) return;

    const int gh   = blockIdx.y; // 0..3*H-1
    const int kind = gh / num_heads;
    const int h    = gh - kind * num_heads;

    const bf16* src = qkv + (static_cast<int64_t>(tok) * (3 * num_heads) + gh) * 64;
    const int64_t head_idx = static_cast<int64_t>(tok) * num_heads + h;

    float x0 = __bfloat162float(__ldg(src + lane));
    float x1 = __bfloat162float(__ldg(src + lane + 32));

    if (kind == 2) {
        if constexpr (!kFp8Out) {
            bf16* dst = v_bf16 + head_idx * 64;
            dst[lane]      = __float2bfloat16_rn(x0);
            dst[lane + 32] = __float2bfloat16_rn(x1);
        } else {
            const float scale = fmaxf(warp_max(fmaxf(fabsf(x0), fabsf(x1))) / 448.0f, 1e-12f);
            const float inv_s = 1.0f / scale;
            if (lane == 0) v_scale[head_idx] = scale;
            fp8_e4m3* dst = v_fp8 + head_idx * 64;
            dst[lane]      = fp8_e4m3(fminf(fmaxf(x0 * inv_s, -448.0f), 448.0f));
            dst[lane + 32] = fp8_e4m3(fminf(fmaxf(x1 * inv_s, -448.0f), 448.0f));
        }
        return;
    }

    const bf16* wn = (kind == 0) ? q_norm : k_norm;
    if (wn != nullptr) {
        const float sq = warp_sum(x0 * x0 + x1 * x1);
        const float rs = rsqrtf(sq * (1.0f / 64.0f) + eps);
        x0 *= rs * __bfloat162float(__ldg(wn + lane));
        x1 *= rs * __bfloat162float(__ldg(wn + lane + 32));
    }

    const bool is_y = (lane < 16);
    const int  k    = is_y ? lane : (lane - 16);
    const float pos = static_cast<float>(is_y ? pos_y[tok] : pos_x[tok]);
    const float inv_freq = __expf(static_cast<float>(k) * freq_step);
    float s, c;
    __sincosf(pos * inv_freq, &s, &c);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;

    if constexpr (!kFp8Out) {
        bf16* dst = ((kind == 0) ? q_bf16 : k_bf16) + head_idx * 64;
        dst[lane]      = __float2bfloat16_rn(r0);
        dst[lane + 32] = __float2bfloat16_rn(r1);
    } else {
        const float scale = fmaxf(warp_max(fmaxf(fabsf(r0), fabsf(r1))) / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;
        if (lane == 0) {
            if (kind == 0) q_scale[head_idx] = scale;
            else           k_scale[head_idx] = scale;
        }
        fp8_e4m3* dst = ((kind == 0) ? q_fp8 : k_fp8) + head_idx * 64;
        dst[lane]      = fp8_e4m3(fminf(fmaxf(r0 * inv_s, -448.0f), 448.0f));
        dst[lane + 32] = fp8_e4m3(fminf(fmaxf(r1 * inv_s, -448.0f), 448.0f));
    }
}

template <bool kFp8Out>
__global__ void vision_qkv_rope_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    bf16*          __restrict__ q_bf16,
    bf16*          __restrict__ k_bf16,
    bf16*          __restrict__ v_bf16,
    fp8_e4m3*      __restrict__ q_fp8,
    fp8_e4m3*      __restrict__ k_fp8,
    fp8_e4m3*      __restrict__ v_fp8,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_heads,
    int32_t                     head_dim,
    float                       freq_step,
    float                       eps) {

    extern __shared__ float s_vec[];
    const int tok  = blockIdx.x;
    const int gh   = blockIdx.y;
    const int lane = threadIdx.x;
    const int kind = gh / num_heads;
    const int h    = gh - kind * num_heads;

    const bf16* src = qkv + (static_cast<int64_t>(tok) * (3 * num_heads) + gh) * head_dim;
    const int64_t head_idx = static_cast<int64_t>(tok) * num_heads + h;

    if (kind == 2) {
        if constexpr (!kFp8Out) {
            bf16* dst = v_bf16 + head_idx * head_dim;
            for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        } else {
            float lmax = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                float v = __bfloat162float(src[i]);
                s_vec[i] = v;
                lmax = fmaxf(lmax, fabsf(v));
            }
            const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
            const float inv_s = 1.0f / scale;
            if (lane == 0) v_scale[head_idx] = scale;
            fp8_e4m3* dst = v_fp8 + head_idx * head_dim;
            for (int i = lane; i < head_dim; i += 32) {
                dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
            }
        }
        return;
    }

    const bf16* wn = (kind == 0) ? q_norm : k_norm;
    if (wn != nullptr) {
        float sq = 0.0f;
        for (int i = lane; i < head_dim; i += 32) {
            float v = __bfloat162float(src[i]);
            s_vec[i] = v;
            sq += v * v;
        }
        const float rsqrt = rsqrtf(warp_sum(sq) / static_cast<float>(head_dim) + eps);
        for (int i = lane; i < head_dim; i += 32) {
            s_vec[i] = s_vec[i] * rsqrt * __bfloat162float(wn[i]);
        }
    } else {
        for (int i = lane; i < head_dim; i += 32) s_vec[i] = __bfloat162float(src[i]);
    }
    __syncwarp();

    const int half_d  = head_dim >> 1;
    const int quart_d = head_dim >> 2;
    const float py = static_cast<float>(pos_y[tok]);
    const float px = static_cast<float>(pos_x[tok]);

    float lmax = 0.0f;
    for (int i = lane; i < half_d; i += 32) {
        const bool is_y = (i < quart_d);
        const int  k    = is_y ? i : (i - quart_d);
        const float pos = is_y ? py : px;
        const float inv_freq = __expf(static_cast<float>(k) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_d];
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        s_vec[i]          = r0;
        s_vec[i + half_d] = r1;
        lmax = fmaxf(lmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    __syncwarp();

    if constexpr (!kFp8Out) {
        bf16* dst = ((kind == 0) ? q_bf16 : k_bf16) + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) dst[i] = __float2bfloat16_rn(s_vec[i]);
    } else {
        const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;
        if (lane == 0) {
            if (kind == 0) q_scale[head_idx] = scale;
            else           k_scale[head_idx] = scale;
        }
        fp8_e4m3* dst = ((kind == 0) ? q_fp8 : k_fp8) + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
        }
    }
}

__global__ void decoder_qkv_mrope_kvwrite_kernel(
    const bf16*    __restrict__ qkv,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    bf16*          __restrict__ q_out,
    bf16*          __restrict__ k_cache,
    bf16*          __restrict__ v_cache,
    int32_t                     kv_offset_imm,
    const int32_t* __restrict__ dev_kv_offset,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    int32_t                     sec0,
    int32_t                     sec01,
    float                       freq_step) {

    const int tok  = blockIdx.x;
    const int gh   = blockIdx.y;
    const int lane = threadIdx.x;
    const int total_h = num_heads + 2 * num_kv_heads;
    const int32_t kv_offset = (dev_kv_offset != nullptr) ? *dev_kv_offset : kv_offset_imm;
    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_h + gh) * head_dim;

    if (gh >= num_heads + num_kv_heads) {
        const int vh = gh - num_heads - num_kv_heads;
        bf16* dst = v_cache + (static_cast<int64_t>(kv_offset + tok) * num_kv_heads + vh) * head_dim;
        if (head_dim == 128) {
            *reinterpret_cast<uint2*>(dst + lane * 4) = __ldg(reinterpret_cast<const uint2*>(src + lane * 4));
        } else {
            for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        }
        return;
    }

    const bool is_q = (gh < num_heads);
    bf16* dst = is_q
        ? (q_out + (static_cast<int64_t>(tok) * num_heads + gh) * head_dim)
        : (k_cache + (static_cast<int64_t>(kv_offset + tok) * num_kv_heads + (gh - num_heads)) * head_dim);

    const float pt = static_cast<float>(pos_t[tok]);
    const float ph = static_cast<float>(pos_h[tok]);
    const float pw = static_cast<float>(pos_w[tok]);
    const int half_d = head_dim >> 1;

    for (int k = lane; k < half_d; k += 32) {
        const float pos = (k < sec0) ? pt : ((k < sec01) ? ph : pw);
        const float inv_freq = __expf(static_cast<float>(k) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = __bfloat162float(src[2 * k]);
        const float x1 = __bfloat162float(src[2 * k + 1]);
        dst[2 * k]     = __float2bfloat16_rn(x0 * c - x1 * s);
        dst[2 * k + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
}

} // namespace

void launch_vision_qkv_rope_bf16(
    const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
    const int32_t* pos_y, const int32_t* pos_x,
    bf16* q_out, bf16* k_out, bf16* v_out,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float rope_theta, float eps, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim / 2);
    if (head_dim == 64) {
        dim3 grid((num_tokens + 3) / 4, 3 * num_heads);
        vision_qkv_rope_d64_kernel<false><<<grid, 128, 0, stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, q_out, k_out, v_out,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            num_tokens, num_heads, freq_step, eps);
    } else {
        dim3 grid(num_tokens, 3 * num_heads);
        vision_qkv_rope_kernel<false><<<grid, 32, static_cast<size_t>(head_dim) * sizeof(float), stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, q_out, k_out, v_out,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            num_heads, head_dim, freq_step, eps);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_vision_qkv_rope_fp8(
    const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
    const int32_t* pos_y, const int32_t* pos_x,
    fp8_e4m3* q_out, fp8_e4m3* k_out, fp8_e4m3* v_out,
    float* q_scale, float* k_scale, float* v_scale,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float rope_theta, float eps, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim / 2);
    if (head_dim == 64) {
        dim3 grid((num_tokens + 3) / 4, 3 * num_heads);
        vision_qkv_rope_d64_kernel<true><<<grid, 128, 0, stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, nullptr, nullptr, nullptr,
            q_out, k_out, v_out, q_scale, k_scale, v_scale,
            num_tokens, num_heads, freq_step, eps);
    } else {
        dim3 grid(num_tokens, 3 * num_heads);
        vision_qkv_rope_kernel<true><<<grid, 32, static_cast<size_t>(head_dim) * sizeof(float), stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, nullptr, nullptr, nullptr,
            q_out, k_out, v_out, q_scale, k_scale, v_scale,
            num_heads, head_dim, freq_step, eps);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_decoder_qkv_mrope_kvwrite(
    const bf16* qkv, const int32_t* pos_t, const int32_t* pos_h, const int32_t* pos_w,
    bf16* q_out, bf16* k_cache, bf16* v_cache,
    int32_t num_tokens, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t sec0, int32_t sec1, float rope_theta, cudaStream_t stream, const int32_t* dev_kv_offset) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim);
    dim3 grid(num_tokens, num_heads + 2 * num_kv_heads);
    decoder_qkv_mrope_kvwrite_kernel<<<grid, 32, 0, stream>>>(
        qkv, pos_t, pos_h, pos_w, q_out, k_cache, v_cache,
        kv_offset, dev_kv_offset, num_heads, num_kv_heads, head_dim, sec0, sec0 + sec1, freq_step);
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
