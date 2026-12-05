#include "blackwell/sampling.hpp"

namespace blackwell {

namespace {

__global__ void embed_lookup_kernel(
    const bf16*    __restrict__ table,
    const int32_t* __restrict__ ids,
    bf16*          __restrict__ out,
    int32_t                     dim) {
    const int tok = blockIdx.x;
    const int32_t id = ids[tok];
    const bf16* src = table + static_cast<int64_t>(id) * dim;
    bf16*       dst = out + static_cast<int64_t>(tok) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = src[d];
}

// Fixed device scratch for 2-stage multi-SM float4 GPU argmax (CUDA Graph safe!)
constexpr int kArgmaxMaxFastRows = 8;
constexpr int kArgmaxSplits      = 32;
__device__ float   g_argmax_vals[kArgmaxMaxFastRows * kArgmaxSplits];
__device__ int32_t g_argmax_idxs[kArgmaxMaxFastRows * kArgmaxSplits];

// Stage 1: Multi-SM float4-vectorized argmax (saturates all SMs even for M=1!)
__global__ void argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    int32_t                   vocab_size) {
    const int sp  = blockIdx.x; // 0..31
    const int row = blockIdx.y;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;

    const int n_vec4 = vocab_size >> 2;
    const int chunk  = (n_vec4 + kArgmaxSplits - 1) / kArgmaxSplits;
    const int v0     = sp * chunk;
    const int v1     = min(n_vec4, v0 + chunk);

    float   best_v = -1e38f;
    int32_t best_i = 0;

    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        const float4 f = __ldg(lr4 + v);
        const int base = v << 2;
        if (f.x > best_v) { best_v = f.x; best_i = base; }
        if (f.y > best_v) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v) { best_v = f.w; best_i = base + 3; }
    }
    if (sp == kArgmaxSplits - 1) {
        for (int i = (n_vec4 << 2) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            const float val = __ldg(lr + i);
            if (val > best_v) { best_v = val; best_i = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float   fv = (lane < 8) ? s_v[lane] : -1e38f;
        int32_t fi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, fv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            g_argmax_vals[row * kArgmaxSplits + sp] = fv;
            g_argmax_idxs[row * kArgmaxSplits + sp] = fi;
        }
    }
}

// Stage 2: 1 warp reduces 32 partial winners per row
__global__ void argmax_f32_stage2_kernel(int32_t* __restrict__ out_ids) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    float   bv = g_argmax_vals[row * kArgmaxSplits + lane];
    int32_t bi = g_argmax_idxs[row * kArgmaxSplits + lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    int32_t                   vocab_size) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;

    float   best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_ids[row] = fi;
    }
}

} // namespace

void launch_embed_lookup(
    const bf16* emb_table, const int32_t* token_ids, bf16* out,
    int32_t num_tokens, int32_t dim, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    embed_lookup_kernel<<<num_tokens, 256, 0, stream>>>(emb_table, token_ids, out, dim);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_argmax_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab_size, cudaStream_t stream) {
    if (rows <= 0) return;
    if (rows <= kArgmaxMaxFastRows && vocab_size >= 4096) {
        argmax_f32_stage1_kernel<<<dim3(kArgmaxSplits, rows), 256, 0, stream>>>(logits, vocab_size);
        argmax_f32_stage2_kernel<<<rows, 32, 0, stream>>>(out_ids);
    } else {
        argmax_f32_kernel<<<rows, 256, 0, stream>>>(logits, out_ids, vocab_size);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
