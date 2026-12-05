#include "blackwell/nvfp4.hpp"

namespace blackwell {

namespace {

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    uint32_t* uaddr = reinterpret_cast<uint32_t*>(addr);
    uint32_t old = *uaddr, assumed;
    while (__uint_as_float(old) < val) {
        assumed = old;
        old = atomicCAS(uaddr, assumed, __float_as_uint(val));
        if (old == assumed) break;
    }
}

__global__ void amax_bf16_kernel(const bf16* __restrict__ in, int64_t numel, float* __restrict__ out_amax) {
    float local = 0.0f;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t vec_n  = numel / 8;
    const uint4* v_in    = reinterpret_cast<const uint4*>(in);
    for (int64_t i = tid; i < vec_n; i += stride) {
        const uint4 raw = __ldg(v_in + i);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            local = fmaxf(local, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int64_t i = vec_n * 8 + tid; i < numel; i += stride) {
        local = fmaxf(local, fabsf(__bfloat162float(in[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, off));
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) atomicMaxFloat(out_amax, v);
    }
}

__global__ void amax_f32_kernel(const float* __restrict__ in, int64_t numel, float* __restrict__ out_amax) {
    float local = 0.0f;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t vec_n  = numel / 4;
    const float4* v_in   = reinterpret_cast<const float4*>(in);
    for (int64_t i = tid; i < vec_n; i += stride) {
        const float4 v = __ldg(v_in + i);
        local = fmaxf(local, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int64_t i = vec_n * 4 + tid; i < numel; i += stride) {
        local = fmaxf(local, fabsf(in[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, off));
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) atomicMaxFloat(out_amax, v);
    }
}

__global__ void amax_to_global_scale_kernel(float* __restrict__ d_val) {
    *d_val = fmaxf((*d_val) * (1.0f / (6.0f * 448.0f)), 1e-6f);
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const bf16*  __restrict__ in,
    uint8_t*     __restrict__ out_fp4,
    uint8_t*     __restrict__ out_sf,
    const float* __restrict__ d_global_scale,
    float                     host_global_scale,
    int32_t                   rows,
    int32_t                   cols,
    int32_t                   k_tiles) {

    const int row  = blockIdx.x;
    const int kb   = blockIdx.y * 4 + (threadIdx.x >> 3);
    const int lane = threadIdx.x & 7;
    const int col  = kb * 16 + lane * 2;
    if (col >= cols) return;

    const int64_t out_off = static_cast<int64_t>(row) * (cols >> 1) + (col >> 1);
    if (row >= rows) {
        out_fp4[out_off] = 0u;
        if (lane == 0) out_sf[nvfp4_sf_offset(row, kb, k_tiles)] = 0u;
        return;
    }

    const float gscale = (d_global_scale != nullptr) ? *d_global_scale : host_global_scale;
    const __nv_bfloat162 b2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(
        in + static_cast<int64_t>(row) * cols + col));
    const float2 f = __bfloat1622float2(b2);

    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float raw_sf    = (amax * (1.0f / 6.0f)) / gscale;
    const uint8_t sf_u8   = nvfp4_float_to_ue4m3(raw_sf);
    const float eff_scale = nvfp4_ue4m3_to_float(sf_u8) * gscale;
    const float inv       = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

    out_fp4[out_off] = pack_f2_e2m1_u8(f.x * inv, f.y * inv);
    if (lane == 0) out_sf[nvfp4_sf_offset(row, kb, k_tiles)] = sf_u8;
}

__global__ void quantize_f32_to_nvfp4_kernel(
    const float* __restrict__ in,
    uint8_t*     __restrict__ out_fp4,
    uint8_t*     __restrict__ out_sf,
    const float* __restrict__ d_global_scale,
    int32_t                   rows,
    int32_t                   cols,
    int32_t                   k_tiles) {

    const int row  = blockIdx.x;
    const int kb   = blockIdx.y * 4 + (threadIdx.x >> 3);
    const int lane = threadIdx.x & 7;
    const int col  = kb * 16 + lane * 2;
    if (col >= cols) return;

    const int64_t out_off = static_cast<int64_t>(row) * (cols >> 1) + (col >> 1);
    if (row >= rows) {
        out_fp4[out_off] = 0u;
        if (lane == 0) out_sf[nvfp4_sf_offset(row, kb, k_tiles)] = 0u;
        return;
    }

    const float gscale = *d_global_scale;
    const float2 f = __ldg(reinterpret_cast<const float2*>(in + static_cast<int64_t>(row) * cols + col));

    float amax = fmaxf(fabsf(f.x), fabsf(f.y));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float raw_sf    = (amax * (1.0f / 6.0f)) / gscale;
    const uint8_t sf_u8   = nvfp4_float_to_ue4m3(raw_sf);
    const float eff_scale = nvfp4_ue4m3_to_float(sf_u8) * gscale;
    const float inv       = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

    out_fp4[out_off] = pack_f2_e2m1_u8(f.x * inv, f.y * inv);
    if (lane == 0) out_sf[nvfp4_sf_offset(row, kb, k_tiles)] = sf_u8;
}

} // namespace

void launch_compute_nvfp4_global_scale_bf16(
    const bf16* in, int64_t numel, float* d_global_scale, cudaStream_t stream) {
    BK_CUDA_CHECK(cudaMemsetAsync(d_global_scale, 0, sizeof(float), stream));
    amax_bf16_kernel<<<64, 256, 0, stream>>>(in, numel, d_global_scale);
    amax_to_global_scale_kernel<<<1, 1, 0, stream>>>(d_global_scale);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_compute_nvfp4_global_scale_f32(
    const float* in, int64_t numel, float* d_global_scale, cudaStream_t stream) {
    BK_CUDA_CHECK(cudaMemsetAsync(d_global_scale, 0, sizeof(float), stream));
    amax_f32_kernel<<<64, 256, 0, stream>>>(in, numel, d_global_scale);
    amax_to_global_scale_kernel<<<1, 1, 0, stream>>>(d_global_scale);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_bf16_to_nvfp4(
    const bf16* in, uint8_t* out_fp4, uint8_t* out_sf,
    const float* d_global_scale, float host_global_scale,
    int32_t rows, int32_t padded_rows, int32_t cols, cudaStream_t stream) {
    if (padded_rows <= 0 || cols <= 0) return;
    const int32_t num_kb  = cols / 16;
    const int32_t k_tiles = (num_kb + 3) / 4;
    dim3 grid(padded_rows, k_tiles);
    quantize_bf16_to_nvfp4_kernel<<<grid, 32, 0, stream>>>(
        in, out_fp4, out_sf, d_global_scale, host_global_scale, rows, cols, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
}

float quantize_weight_bf16_to_nvfp4(
    const bf16* w_bf16, uint8_t* w_fp4, uint8_t* w_sf,
    int32_t N, int32_t K, float* d_scratch_scale, cudaStream_t stream) {
    const int32_t pad_N = static_cast<int32_t>(align_up(static_cast<size_t>(N), 128));
    BK_CUDA_CHECK(cudaMemsetAsync(w_sf, 0, nvfp4_sf_bytes(pad_N, K), stream));
    launch_compute_nvfp4_global_scale_bf16(w_bf16, static_cast<int64_t>(N) * K, d_scratch_scale, stream);
    launch_quantize_bf16_to_nvfp4(w_bf16, w_fp4, w_sf, d_scratch_scale, 1.0f, N, N, K, stream);
    float host_scale = 1.0f;
    BK_CUDA_CHECK(cudaMemcpyAsync(&host_scale, d_scratch_scale, sizeof(float), cudaMemcpyDeviceToHost, stream));
    BK_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host_scale;
}

float quantize_weight_f32_to_nvfp4(
    const float* w_f32, uint8_t* w_fp4, uint8_t* w_sf,
    int32_t N, int32_t K, float* d_scratch_scale, cudaStream_t stream) {
    const int32_t pad_N   = static_cast<int32_t>(align_up(static_cast<size_t>(N), 128));
    const int32_t num_kb  = K / 16;
    const int32_t k_tiles = (num_kb + 3) / 4;
    BK_CUDA_CHECK(cudaMemsetAsync(w_sf, 0, nvfp4_sf_bytes(pad_N, K), stream));
    launch_compute_nvfp4_global_scale_f32(w_f32, static_cast<int64_t>(N) * K, d_scratch_scale, stream);
    dim3 grid(N, k_tiles);
    quantize_f32_to_nvfp4_kernel<<<grid, 32, 0, stream>>>(
        w_f32, w_fp4, w_sf, d_scratch_scale, N, K, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
    float host_scale = 1.0f;
    BK_CUDA_CHECK(cudaMemcpyAsync(&host_scale, d_scratch_scale, sizeof(float), cudaMemcpyDeviceToHost, stream));
    BK_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host_scale;
}

} // namespace blackwell
