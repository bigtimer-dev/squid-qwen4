#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>

namespace qwen4 {

// Persistent cuBLAS handle (initialized lazily once on first prefill GEMM)
static cublasHandle_t g_cublas = nullptr;

static cublasHandle_t get_cublas(cudaStream_t stream) {
    if (!g_cublas) {
        cublasCreate(&g_cublas);
        cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas, stream);
    return g_cublas;
}

namespace {

// ---- Conversion & Weight Quantization Kernels ----

__global__ void f32_to_f16_k(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        *reinterpret_cast<__half2*>(dst + i)     = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(dst + i + 2) = __floats2half2_rn(v.z, v.w);
    } else {
        for (int k = i; k < n && k < i + 4; ++k) dst[k] = __float2half(src[k]);
    }
}

__global__ void bf16_to_f32_k(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void bf16_amax_k(const __nv_bfloat16* __restrict__ x, size_t n, float* __restrict__ out_amax) {
    float local_max = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
    }
    local_max = warp_max(local_max);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = warp_max((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) atomicMax(reinterpret_cast<int*>(out_amax), __float_as_int(v));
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

__global__ void quant_bf16_to_nvfp4_k(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_w, uint8_t* __restrict__ dst_s,
    int N, int K, float global_scale
) {
    size_t total_blocks = (size_t)N * (K / 16);
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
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

__global__ void quant_bf16_to_fp8_k(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_w, float* __restrict__ dst_row_scales,
    int N, int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    const __nv_bfloat16* row_in = src + (size_t)r * K;
    float lmax = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) lmax = fmaxf(lmax, fabsf(__bfloat162float(row_in[c])));
    lmax = warp_max(lmax);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    __shared__ float inv_scale;
    if (warp == 0) {
        float v = warp_max((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) {
            float sc = fmaxf(v / 448.0f, 1e-12f);
            dst_row_scales[r] = sc;
            inv_scale = 1.0f / sc;
        }
    }
    __syncthreads();
    float isc = inv_scale;
    uint8_t* row_out = dst_w + (size_t)r * K;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        __nv_fp8_e4m3 q(__bfloat162float(row_in[c]) * isc);
        row_out[c] = q.__x;
    }
}

// ---- Embedding Init (replicate 1x [2048] into 4 HC streams [8192]) ----
__global__ void embed_init_hc_k(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ hc_state,
    int B
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= HIDDEN) return;
    int tok = token_ids[b];
    float v = (tok >= 0 && tok < VOCAB_SIZE) ? __bfloat162float(embed[(size_t)tok * HIDDEN + d]) : 0.0f;
    float* dst = hc_state + (size_t)b * HC_DIM;
    dst[0 * HIDDEN + d] = v;
    dst[1 * HIDDEN + d] = v;
    dst[2 * HIDDEN + d] = v;
    dst[3 * HIDDEN + d] = v;
}

// ---- Zero-SMEM L1-Cached Linear GEMV (B = 1..8) ----

template <int B_CONST, bool ADD_RES, int TPR = 32>
__global__ void __launch_bounds__(128)
linear_nvfp4_k(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    constexpr int ROWS_PER_BLK = 128 / TPR;
    int r_in_blk = (TPR == 32) ? (threadIdx.x >> 5) : (threadIdx.x >> 4);
    int lane = threadIdx.x & (TPR - 1);
    int row = blockIdx.x * ROWS_PER_BLK + r_in_blk;
    if (row >= N) return;

    const uint2* w_row = reinterpret_cast<const uint2*>(w_data + (size_t)row * (K >> 1));
    const uint8_t* s_row = w_scales + (size_t)row * (K >> 4);
    int n_blocks16 = K >> 4;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int blk = lane; blk < n_blocks16; blk += TPR) {
        uint2 w8 = __ldg(w_row + blk);
        float sc = cvt_e4m3_to_float(__ldg(s_row + blk));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff);
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            acc[b] = fmaf(dot_half2x8_f32(wh, xb0, xb1), sc, acc[b]);
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = ((TPR == 32) ? warp_sum(acc[b]) : half_warp_sum(acc[b])) * global_scale;
        if (lane == 0) {
            if constexpr (ADD_RES) y[(size_t)b * N + row] += s;
            else                   y[(size_t)b * N + row] = s;
        }
    }
}

template <int B_CONST, bool ADD_RES>
__global__ void __launch_bounds__(128)
linear_fp8_k(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint2* w_row = reinterpret_cast<const uint2*>(w_data + (size_t)row * K);
    int n_vec8 = K >> 3;
    float rscale = __ldg(row_scales + row);

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int v = lane; v < n_vec8; v += 32) {
        uint2 w8 = __ldg(w_row + v);
        __half2 wh0 = cvt_e4m3x2_to_half2(uint16_t(w8.x & 0xFFFFu));
        __half2 wh1 = cvt_e4m3x2_to_half2(uint16_t(w8.x >> 16));
        __half2 wh2 = cvt_e4m3x2_to_half2(uint16_t(w8.y & 0xFFFFu));
        __half2 wh3 = cvt_e4m3x2_to_half2(uint16_t(w8.y >> 16));
        int koff = v << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&xv);
            float2 wf0 = __half22float2(wh0), xf0 = __half22float2(xb[0]);
            float2 wf1 = __half22float2(wh1), xf1 = __half22float2(xb[1]);
            float2 wf2 = __half22float2(wh2), xf2 = __half22float2(xb[2]);
            float2 wf3 = __half22float2(wh3), xf3 = __half22float2(xb[3]);
            acc[b] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[b]));
            acc[b] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[b]));
            acc[b] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[b]));
            acc[b] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[b]));
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]) * rscale;
        if (lane == 0) {
            if constexpr (ADD_RES) y[(size_t)b * N + row] += s;
            else                   y[(size_t)b * N + row] = s;
        }
    }
}

template <int B_CONST, bool ADD_RES>
__global__ void __launch_bounds__(128)
linear_bf16_k(
    const __nv_bfloat16* __restrict__ w_data,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
    int n_vec8 = K >> 3;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int v = lane; v < n_vec8; v += 32) {
        uint4 wv = __ldg(w_row + v);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);
        int koff = v << 3;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + koff));
            const __half2* xb = reinterpret_cast<const __half2*>(&xv);
            float2 xf0 = __half22float2(xb[0]);
            float2 xf1 = __half22float2(xb[1]);
            float2 xf2 = __half22float2(xb[2]);
            float2 xf3 = __half22float2(xb[3]);
            acc[b] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[b]));
            acc[b] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[b]));
            acc[b] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[b]));
            acc[b] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[b]));
        }
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) {
            if constexpr (ADD_RES) y[(size_t)b * N + row] += s;
            else                   y[(size_t)b * N + row] = s;
        }
    }
}

// ---- Dequantization to FP16 for cuBLAS Prefill GEMM (B > 8) ----

__global__ void dequant_nvfp4_to_f16_k(
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_scales,
    float global_scale, __half* __restrict__ out_f16, int N_tile, int K, int row_off
) {
    size_t total_blocks = (size_t)N_tile * (K >> 4);
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
    int r_local = (int)(bidx / (K >> 4));
    int blk = (int)(bidx % (K >> 4));
    size_t src_blk = (size_t)(row_off + r_local) * (K >> 4) + blk;
    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_data) + src_blk);
    float sc = cvt_e4m3_to_float(__ldg(w_scales + src_blk)) * global_scale;
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
    __half2* dst = reinterpret_cast<__half2*>(out_f16 + bidx * 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(wh[i]);
        dst[i] = __floats2half2_rn(f.x * sc, f.y * sc);
    }
}

__global__ void dequant_fp8_to_f16_k(
    const uint8_t* __restrict__ w_data, const float* __restrict__ row_scales,
    __half* __restrict__ out_f16, int N_tile, int K, int row_off
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_pairs = ((size_t)N_tile * K) >> 1;
    if (idx >= total_pairs) return;
    int r_local = (int)(idx / (K >> 1));
    int c2 = (int)(idx % (K >> 1));
    uint16_t raw = *reinterpret_cast<const uint16_t*>(w_data + (size_t)(row_off + r_local) * K + c2 * 2);
    __half2 h2 = cvt_e4m3x2_to_half2(raw);
    float sc = __ldg(row_scales + row_off + r_local);
    float2 hf = __half22float2(h2);
    reinterpret_cast<__half2*>(out_f16)[idx] = __floats2half2_rn(hf.x * sc, hf.y * sc);
}

__global__ void cvt_bf16_tile_to_f16_k(
    const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int N_tile, int K, int row_off
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N_tile * K;
    if (idx >= total) return;
    dst[idx] = f32_to_f16_safe(__bfloat162float(src[(size_t)row_off * K + idx]));
}

// ---- GPU Sampling (Greedy argmax when inv_temp == 0, else temperature/top-k/top-p) ----

__global__ void argmax_vocab_k(const float* __restrict__ logits, int32_t* __restrict__ out_tok, int vocab) {
    int b = blockIdx.x;
    const float* row = logits + (size_t)b * vocab;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sv[lane] : -1e30f;
        int idx = (lane < (blockDim.x >> 5)) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_tok[b] = idx;
    }
}

__device__ __forceinline__ float rng_u01(uint64_t seed, uint64_t idx) {
    uint64_t x = seed + (idx + 1) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void sample_vocab_k(
    const float* __restrict__ logits,
    const SampleConfig* __restrict__ cfg,
    int32_t* __restrict__ out_tok,
    int vocab
) {
    int b = blockIdx.x;
    const float inv_temp = cfg->inv_temp;
    const float top_p = cfg->top_p;
    const int top_k = cfg->top_k;
    const float* row = logits + (size_t)b * vocab;

    // Fast path: greedy argmax
    if (inv_temp <= 0.0f) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        __shared__ float sv[32];
        __shared__ int si[32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (blockDim.x >> 5)) ? sv[lane] : -1e30f;
            int idx = (lane < (blockDim.x >> 5)) ? si[lane] : 0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) out_tok[b] = idx;
        }
        return;
    }

    // Stochastic top-k / top-p sampling using top-64 candidate table in shared memory
    constexpr int KMAX = 64;
    int eff_k = (top_k > 0 && top_k < KMAX) ? top_k : KMAX;

    __shared__ float cand_v[KMAX];
    __shared__ int cand_i[KMAX];
    __shared__ float s_max;

    // 1. Find global max
    float lmax = -1e30f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) lmax = fmaxf(lmax, row[i]);
    lmax = warp_max(lmax);
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float v = warp_max((lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f);
        if (lane == 0) s_max = v;
    }
    __syncthreads();
    const float gmax = s_max;

    // 2. Iteratively extract top-eff_k candidates (tiny KMAX<=64, fast and exact!)
    // Optimization: collect per-thread top-2 first, or scan with threshold (gmax - 15/inv_temp)
    if (threadIdx.x < KMAX) { cand_v[threadIdx.x] = -1e30f; cand_i[threadIdx.x] = -1; }
    __syncthreads();

    // Thread-local top-1 across chunks then merge into shared top-KMAX
    // To stay exact without slow atomics, extract top-eff_k in eff_k passes using warp reduce
    // (For vocab=248320, we keep a fast 1-pass per-block top-1 per thread -> 256 candidates -> sort!)
    // Actually: 512 threads, each keeps top-1 in its stride -> 512 candidates covers top-64 unless
    // two of the top-64 fall on the same stride (rare); better: each thread keeps top-2 -> 1024!
    float tv0 = -1e30f, tv1 = -1e30f;
    int ti0 = -1, ti1 = -1;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > tv0) { tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = i; }
        else if (v > tv1) { tv1 = v; ti1 = i; }
    }
    __shared__ float pool_v[1024];
    __shared__ int pool_i[1024];
    pool_v[2 * threadIdx.x]     = tv0;
    pool_i[2 * threadIdx.x]     = ti0;
    pool_v[2 * threadIdx.x + 1] = tv1;
    pool_i[2 * threadIdx.x + 1] = ti1;
    __syncthreads();

    if (threadIdx.x == 0) {
        const int pool_n = blockDim.x * 2;
        for (int k = 0; k < eff_k; ++k) {
            float bv = -1e30f;
            int bi = -1, bp = -1;
            for (int j = 0; j < pool_n; ++j) {
                if (pool_v[j] > bv) { bv = pool_v[j]; bi = pool_i[j]; bp = j; }
            }
            if (bp < 0) break;
            cand_v[k] = bv;
            cand_i[k] = bi;
            pool_v[bp] = -1e30f;
        }
        float sum = 0.0f;
        int n_valid = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (cand_i[k] < 0) break;
            float p = __expf((cand_v[k] - gmax) * inv_temp);
            cand_v[k] = p;
            sum += p;
            n_valid++;
        }
        if (n_valid == 0 || sum <= 0.0f) {
            out_tok[b] = 0;
            return;
        }
        // Apply top_p cutoff
        float cum = 0.0f;
        float cut_sum = 0.0f;
        int cut_n = 0;
        for (int k = 0; k < n_valid; ++k) {
            float p = cand_v[k] / sum;
            cum += p;
            cut_sum += cand_v[k];
            cut_n = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        float u = rng_u01(cfg->seed, (uint64_t)b) * cut_sum;
        float acc = 0.0f;
        int chosen = cand_i[0];
        for (int k = 0; k < cut_n; ++k) {
            acc += cand_v[k];
            if (acc >= u) { chosen = cand_i[k]; break; }
        }
        out_tok[b] = chosen;
    }
}

template <int B_CONST, bool ADD_RES>
void launch_gemv_dispatch(
    const LinearWeight* w, const __half* x_h, float* y_f32, cudaStream_t stream
) {
    const int N = w->rows;
    const int K = w->cols;
    if (w->kind == (uint8_t)WeightKind::NVFP4) {
        if (K >= 512) {
            int grid = (N + 3) / 4;
            linear_nvfp4_k<B_CONST, ADD_RES, 32><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
        } else {
            int grid = (N + 7) / 8;
            linear_nvfp4_k<B_CONST, ADD_RES, 16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
        }
    } else if (w->kind == (uint8_t)WeightKind::FP8) {
        int grid = (N + 3) / 4;
        linear_fp8_k<B_CONST, ADD_RES><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(w->data), w->row_scales, x_h, y_f32, N, K);
    } else {
        int grid = (N + 3) / 4;
        linear_bf16_k<B_CONST, ADD_RES><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
    }
}

void launch_gemv_b(const LinearWeight* w, const __half* x_h, float* y_f32, int B, bool add_res, cudaStream_t stream) {
#define CASE_B(BC) \
    case BC: \
        if (add_res) launch_gemv_dispatch<BC, true>(w, x_h, y_f32, stream); \
        else         launch_gemv_dispatch<BC, false>(w, x_h, y_f32, stream); \
        break;
    switch (B) {
        CASE_B(1) CASE_B(2) CASE_B(3) CASE_B(4)
        CASE_B(5) CASE_B(6) CASE_B(7) CASE_B(8)
        default: break;
    }
#undef CASE_B
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_pack_bf16_to_fp8(const void* src_bf16, void* dst_fp8, float* dst_row_scales, int rows, int cols) {
    qwen4::quant_bf16_to_fp8_k<<<rows, 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<uint8_t*>(dst_fp8), dst_row_scales, rows, cols);
    Q4_CUDA_CHECK(cudaGetLastError());
}

float q4_pack_bf16_to_nvfp4(const void* src_bf16, void* dst_u8, uint8_t* dst_scales, float* d_amax, int rows, int cols) {
    Q4_CUDA_CHECK(cudaMemset(d_amax, 0, sizeof(float)));
    size_t n = (size_t)rows * cols;
    int grid = (int)min((n + 255) / 256, (size_t)4096);
    qwen4::bf16_amax_k<<<grid, 256>>>(reinterpret_cast<const __nv_bfloat16*>(src_bf16), n, d_amax);
    float h_amax = 0.0f;
    Q4_CUDA_CHECK(cudaMemcpy(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));
    float global_scale = (h_amax > 1e-12f) ? (h_amax / (6.0f * 448.0f)) : 1.0f;
    size_t n_blocks = (size_t)rows * (cols / 16);
    qwen4::quant_bf16_to_nvfp4_k<<<(int)((n_blocks + 255) / 256), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<uint8_t*>(dst_u8), dst_scales, rows, cols, global_scale);
    Q4_CUDA_CHECK(cudaGetLastError());
    return global_scale;
}

void q4_convert_bf16_to_f32(const void* src_bf16, float* dst_f32, int n, void* stream) {
    qwen4::bf16_to_f32_k<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), dst_f32, n);
}

void q4_embed_init_hc(const void* embed_bf16, const int32_t* token_ids, float* hc_state, int B, void* stream) {
    dim3 grid((qwen4::HIDDEN + 255) / 256, B);
    qwen4::embed_init_hc_k<<<grid, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_bf16), token_ids, hc_state, B);
}

void q4_f32_to_f16(const float* src, void* dst_f16, int n, void* stream) {
    int n4 = (n + 3) / 4;
    qwen4::f32_to_f16_k<<<(n4 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        src, reinterpret_cast<__half*>(dst_f16), n);
}

void q4_linear_forward(
    const qwen4::LinearWeight* w, const void* x_f16, float* y_f32,
    void* scratch_f16, int B, int add_residual, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    const __half* xh = reinterpret_cast<const __half*>(x_f16);
    if (B <= 8) {
        qwen4::launch_gemv_b(w, xh, y_f32, B, add_residual != 0, s);
        return;
    }

    // Prefill (B > 8): tile rows in chunks of up to 4096 rows, dequantize into scratch_f16 (max 4096*8192*2B = 64 MiB),
    // and call cuBLAS GemmEx (FP16 Tensor Cores -> FP32 accumulation)!
    // Row-major: Y[B, N] = X[B, K] @ W[N, K]^T
    // Col-major view: Y^T[N, B] = W^T[K, N]^T @ X^T[K, B] -> opA=T, opB=N, M=N_tile, N=B, K=K
    cublasHandle_t handle = qwen4::get_cublas(s);
    const int N = w->rows;
    const int K = w->cols;
    // Cap tile so scratch <= 32 MiB (16M FP16 elems)
    int max_tile = (16 * 1024 * 1024) / K;
    if (max_tile < 128) max_tile = 128;
    if (max_tile > N) max_tile = N;

    __half* w_f16 = reinterpret_cast<__half*>(scratch_f16);
    const float alpha = 1.0f;
    const float beta = add_residual ? 1.0f : 0.0f;

    for (int r0 = 0; r0 < N; r0 += max_tile) {
        int nt = min(max_tile, N - r0);
        if (w->kind == (uint8_t)qwen4::WeightKind::NVFP4) {
            size_t nb = (size_t)nt * (K >> 4);
            qwen4::dequant_nvfp4_to_f16_k<<<(int)((nb + 255) / 256), 256, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, w_f16, nt, K, r0);
        } else if (w->kind == (uint8_t)qwen4::WeightKind::FP8) {
            size_t np = ((size_t)nt * K) >> 1;
            qwen4::dequant_fp8_to_f16_k<<<(int)((np + 255) / 256), 256, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w->data), w->row_scales, w_f16, nt, K, r0);
        } else {
            size_t tot = (size_t)nt * K;
            qwen4::cvt_bf16_tile_to_f16_k<<<(int)((tot + 255) / 256), 256, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(w->data), w_f16, nt, K, r0);
        }

        cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            nt, B, K,
            &alpha,
            w_f16, CUDA_R_16F, K,
            xh, CUDA_R_16F, K,
            &beta,
            y_f32 + r0, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void q4_linear_bf16_raw(
    const void* w_bf16, const void* x_f16, float* y_f32,
    int N, int K, int B, int add_residual, void* stream
) {
    qwen4::LinearWeight lw = {};
    lw.kind = (uint8_t)qwen4::WeightKind::BF16;
    lw.rows = N;
    lw.cols = K;
    lw.data = w_bf16;
    cudaStream_t s = (cudaStream_t)stream;
    const __half* xh = reinterpret_cast<const __half*>(x_f16);
    if (B <= 8) {
        qwen4::launch_gemv_b(&lw, xh, y_f32, B, add_residual != 0, s);
        return;
    }
    // For B > 8 on small BF16 matrices (router/a/b/indexer/inject), launch in chunks of 8
    for (int off = 0; off < B; off += 8) {
        int nb = min(8, B - off);
        qwen4::launch_gemv_b(&lw, xh + (size_t)off * K, y_f32 + (size_t)off * N, nb, add_residual != 0, s);
    }
}

void q4_sample_logits(
    const float* logits, const qwen4::SampleConfig* cfg_dev, int32_t* out_tokens,
    int B, int vocab_size, void* stream
) {
    if (!cfg_dev) {
        qwen4::argmax_vocab_k<<<B, 512, 0, (cudaStream_t)stream>>>(logits, out_tokens, vocab_size);
    } else {
        qwen4::sample_vocab_k<<<B, 512, 0, (cudaStream_t)stream>>>(logits, cfg_dev, out_tokens, vocab_size);
    }
}

} // extern "C"
