// Standalone CUDA helper for quantizing BF16 MoE expert tensors [E, N, K]
// to ModelOpt/squid-qwen4 NVFP4 format (u8 packed nibbles + FP8 E4M3 block-16 scales + F32 global_scale).
// Matches cuda/qwen4/kernels_linear.cu::quant_bf16_to_nvfp4_k and cuda/qwen4/kernels_moe.cu bit-for-bit.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__global__ void expert_amax_k(const __nv_bfloat16* __restrict__ src, float* __restrict__ out_amax, int N, int K) {
    int e = blockIdx.x;
    size_t elems = (size_t)N * K;
    const __nv_bfloat16* base = src + (size_t)e * elems;
    float mx = 0.0f;
    for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(base[i])));
    }
    mx = warp_max(mx);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) out_amax[e] = v;
    }
}

__device__ __forceinline__ uint8_t quant_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t c;
    if      (a < 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a < 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a < 2.50f) c = 4;
    else if (a < 3.50f) c = 5;
    else if (a < 5.00f) c = 6;
    else                c = 7;
    return sign | c;
}

__global__ void quant_experts_nvfp4_k(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_w,
    uint8_t* __restrict__ dst_s,
    float* __restrict__ dst_s2,
    const float* __restrict__ amax,
    int E, int N, int K
) {
    size_t blocks_per_e = (size_t)N * (K / 16);
    size_t total_blocks = (size_t)E * blocks_per_e;
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;

    int e = (int)(bidx / blocks_per_e);
    float h_amax = amax[e];
    float global_scale = (h_amax > 1e-12f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
    if (bidx % blocks_per_e == 0) {
        dst_s2[e] = global_scale;
    }

    const __nv_bfloat16* row_in = src + bidx * 16;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(row_in[i]);
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    float raw_scale = (global_scale > 0.0f) ? fminf(bmax / (6.0f * global_scale), 448.0f) : 0.0f;
    __nv_fp8_e4m3 s_fp8(raw_scale);
    dst_s[bidx] = s_fp8.__x;
    float s_eff = static_cast<float>(s_fp8) * global_scale;
    float inv_s = (s_eff > 1e-30f) ? (1.0f / s_eff) : 0.0f;
    uint8_t* out_w = dst_w + bidx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_w[i] = quant_e2m1(vals[2 * i] * inv_s) | (quant_e2m1(vals[2 * i + 1] * inv_s) << 4);
    }
}

__device__ __forceinline__ float decode_e2m1(uint8_t nib) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__global__ void dequant_nvfp4_f32_k(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float s2,
    float* __restrict__ out,
    int N, int K
) {
    size_t total_blocks = (size_t)N * (K / 16);
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
    __nv_fp8_e4m3 s_fp8;
    s_fp8.__x = s[bidx];
    float sc = static_cast<float>(s_fp8) * s2;
    const uint8_t* wi = w + bidx * 8;
    float* po = out + bidx * 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b = wi[i];
        po[2 * i]     = decode_e2m1(b & 0x0Fu) * sc;
        po[2 * i + 1] = decode_e2m1((b >> 4) & 0x0Fu) * sc;
    }
}

} // namespace

extern "C" {

// Quantizes [E, N, K] BF16 experts in chunks of 64 experts (peak VRAM ~160 MiB).
int quantize_experts_bf16_to_nvfp4(
    const void* src_bf16,
    uint8_t* dst_w,
    uint8_t* dst_s,
    float* dst_s2,
    int E, int N, int K
) {
    const int CHUNK = 64;
    size_t e_bf16_bytes = (size_t)N * K * 2;
    size_t e_w_bytes    = (size_t)N * (K / 2);
    size_t e_s_bytes    = (size_t)N * (K / 16);

    __nv_bfloat16* d_src = nullptr;
    uint8_t* d_w = nullptr;
    uint8_t* d_s = nullptr;
    float* d_s2 = nullptr;
    float* d_amax = nullptr;

    cudaError_t err;
    if ((err = cudaMalloc(&d_src,  (size_t)CHUNK * e_bf16_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&d_w,    (size_t)CHUNK * e_w_bytes))    != cudaSuccess) { cudaFree(d_src); return (int)err; }
    if ((err = cudaMalloc(&d_s,    (size_t)CHUNK * e_s_bytes))    != cudaSuccess) { cudaFree(d_src); cudaFree(d_w); return (int)err; }
    if ((err = cudaMalloc(&d_s2,   (size_t)CHUNK * sizeof(float))) != cudaSuccess) { cudaFree(d_src); cudaFree(d_w); cudaFree(d_s); return (int)err; }
    if ((err = cudaMalloc(&d_amax, (size_t)CHUNK * sizeof(float))) != cudaSuccess) { cudaFree(d_src); cudaFree(d_w); cudaFree(d_s); cudaFree(d_s2); return (int)err; }

    for (int e0 = 0; e0 < E; e0 += CHUNK) {
        int ec = (e0 + CHUNK <= E) ? CHUNK : (E - e0);
        const uint8_t* h_src = static_cast<const uint8_t*>(src_bf16) + (size_t)e0 * e_bf16_bytes;
        err = cudaMemcpy(d_src, h_src, (size_t)ec * e_bf16_bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) break;

        expert_amax_k<<<ec, 256>>>(d_src, d_amax, N, K);
        size_t total_blocks = (size_t)ec * N * (K / 16);
        quant_experts_nvfp4_k<<<(int)((total_blocks + 255) / 256), 256>>>(
            d_src, d_w, d_s, d_s2, d_amax, ec, N, K
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) break;

        err = cudaMemcpy(dst_w  + (size_t)e0 * e_w_bytes, d_w,  (size_t)ec * e_w_bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) break;
        err = cudaMemcpy(dst_s  + (size_t)e0 * e_s_bytes, d_s,  (size_t)ec * e_s_bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) break;
        err = cudaMemcpy(dst_s2 + e0,                     d_s2, (size_t)ec * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) break;
    }

    cudaFree(d_amax);
    cudaFree(d_s2);
    cudaFree(d_s);
    cudaFree(d_w);
    cudaFree(d_src);
    return (int)err;
}

int dequant_single_nvfp4_to_f32(
    const uint8_t* w, const uint8_t* s, float s2, float* out, int N, int K
) {
    size_t w_bytes = (size_t)N * (K / 2);
    size_t s_bytes = (size_t)N * (K / 16);
    size_t o_bytes = (size_t)N * K * sizeof(float);
    uint8_t *d_w = nullptr, *d_s = nullptr;
    float *d_o = nullptr;
    cudaError_t err;
    if ((err = cudaMalloc(&d_w, w_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&d_s, s_bytes)) != cudaSuccess) { cudaFree(d_w); return (int)err; }
    if ((err = cudaMalloc(&d_o, o_bytes)) != cudaSuccess) { cudaFree(d_w); cudaFree(d_s); return (int)err; }
    cudaMemcpy(d_w, w, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, s, s_bytes, cudaMemcpyHostToDevice);
    size_t nb = (size_t)N * (K / 16);
    dequant_nvfp4_f32_k<<<(int)((nb + 255) / 256), 256>>>(d_w, d_s, s2, d_o, N, K);
    err = cudaMemcpy(out, d_o, o_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_o);
    cudaFree(d_s);
    cudaFree(d_w);
    return (int)err;
}

} // extern "C"
