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
static __half* g_bf16_tile_f16 = nullptr; // 4 MiB lazy tile for BF16->FP16 cuBLAS prefill (B > 8)

static cublasHandle_t get_cublas(cudaStream_t stream) {
    if (!g_cublas) {
        cublasCreate(&g_cublas);
        cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas, stream);
    return g_cublas;
}

void* get_cublas_handle_for_stream(cudaStream_t stream) {
    return static_cast<void*>(get_cublas(stream));
}

void cublas_gemm_f16_f32(
    const __half* w_f16, const __half* x_f16, float* y_f32,
    int M_rows, int N_batch, int K_cols, int ld_y, bool add_res, cudaStream_t s
) {
    cublasHandle_t handle = get_cublas(s);
    const float alpha = 1.0f;
    const float beta = add_res ? 1.0f : 0.0f;
    cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        M_rows, N_batch, K_cols,
        &alpha,
        w_f16, CUDA_R_16F, K_cols,
        x_f16, CUDA_R_16F, K_cols,
        &beta,
        y_f32, CUDA_R_32F, ld_y,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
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

// Replicate external FP32 embeddings [n_tokens, 2048] (e.g. vision tokens) into 4 HC streams [n_tokens, 8192].
__global__ void hc_set_from_f32_k(
    float* __restrict__ hc_state,
    const float* __restrict__ emb_f32,
    int n_tokens
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_tokens || d >= HIDDEN) return;
    float v = emb_f32[(size_t)b * HIDDEN + d];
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
            acc[b] = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, acc[b]);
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

// Split-K BF16 GEMV for small-N matrices (N <= 256, K >= 1024):
//   - ROWS_PER_CTA == 1 (N <= 48: GDN in_proj_a/b [32,2048], shared_s_gate [1,2048]): 4 warps/row, 32 CTAs instead of 8!
//   - ROWS_PER_CTA == 2 (48 < N <= 256: MoE router [256,2048]): 2 warps/row, 128 CTAs (5.3 waves) instead of 64 (2.7 waves)!
template <int B_CONST, bool ADD_RES, int ROWS_PER_CTA>
__global__ void __launch_bounds__(128)
linear_bf16_split_k(
    const __nv_bfloat16* __restrict__ w_data,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    constexpr int WARPS_PER_ROW = 4 / ROWS_PER_CTA;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_local = warp / WARPS_PER_ROW;
    const int k_split = warp % WARPS_PER_ROW;
    const int row = blockIdx.x * ROWS_PER_CTA + r_local;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
    const int n_vec8 = K >> 3;
    const int stride = WARPS_PER_ROW * 32;

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int v = k_split * 32 + lane; v < n_vec8; v += stride) {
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

    __shared__ float sm[ROWS_PER_CTA][B_CONST][WARPS_PER_ROW];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float ws = warp_sum(acc[b]);
        if (lane == 0) sm[r_local][b][k_split] = ws;
    }
    __syncthreads();

    if (k_split == 0 && lane < B_CONST) {
        int b = lane;
        float s = sm[r_local][b][0];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_ROW; ++w) s += sm[r_local][b][w];
        if constexpr (ADD_RES) y[(size_t)b * N + row] += s;
        else                   y[(size_t)b * N + row] = s;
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

__device__ __forceinline__ float rng_u01(uint64_t seed, uint64_t idx) {
    uint64_t x = seed + (idx + 1) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static constexpr int SAMPLE_CTAS = 64;
static constexpr int SAMPLE_PER_CTA = 16; // 64 * 16 = 1024 candidates for stochastic top-k/top-p
static float* g_sample_pool_v = nullptr;  // [8 * SAMPLE_CTAS * SAMPLE_PER_CTA]
static int32_t* g_sample_pool_i = nullptr;

__global__ void __launch_bounds__(256)
sample_vocab_stage1_k(
    const float* __restrict__ logits,
    const SampleConfig* __restrict__ cfg,
    float* __restrict__ pool_v,
    int32_t* __restrict__ pool_i,
    int vocab
) {
    const int cta = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_temp = cfg ? cfg->inv_temp : 0.0f;
    const float pres_pen = cfg ? cfg->presence_penalty : 0.0f;
    const uint32_t* seen_bits = (cfg && pres_pen != 0.0f) ? cfg->seen_bits : nullptr;
    const int n_extra = (seen_bits != nullptr) ? cfg->n_extra_seen : 0;

    const float* row = logits + (size_t)b * vocab;
    const int chunk = (((vocab + SAMPLE_CTAS - 1) / SAMPLE_CTAS) + 3) & ~3;
    const int lo = cta * chunk;
    const int hi = min(lo + chunk, vocab);

    float tv0 = -1e30f, tv1 = -1e30f;
    int ti0 = 0, ti1 = -1;
    // Vectorized float4 scan when aligned
    int i = lo + tid * 4;
    for (; i + 3 < hi; i += blockDim.x * 4) {
        float4 v4 = *reinterpret_cast<const float4*>(row + i);
        float vals[4] = { v4.x, v4.y, v4.z, v4.w };
        const uint32_t sb = (seen_bits != nullptr) ? seen_bits[i >> 5] : 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = vals[k];
            int idx = i + k;
            if (seen_bits != nullptr && idx < EOS_TOKEN) {
                bool seen = ((sb >> (idx & 31)) & 1u) != 0u;
                if (!seen && n_extra > 0) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (e < n_extra && cfg->extra_seen[e] == idx) { seen = true; break; }
                    }
                }
                if (seen) v -= pres_pen;
            }
            if (v > tv0) { tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = idx; }
            else if (v > tv1) { tv1 = v; ti1 = idx; }
        }
    }
    for (int j = lo + tid; j < hi; j += blockDim.x) {
        if (j >= lo + ((hi - lo) & ~3)) {
            float v = row[j];
            if (seen_bits != nullptr && j < EOS_TOKEN) {
                bool seen = ((seen_bits[j >> 5] >> (j & 31)) & 1u) != 0u;
                if (!seen && n_extra > 0) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (e < n_extra && cfg->extra_seen[e] == j) { seen = true; break; }
                    }
                }
                if (seen) v -= pres_pen;
            }
            if (v > tv0) { tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = j; }
            else if (v > tv1) { tv1 = v; ti1 = j; }
        }
    }

    // Reduce warp-wide top-1 first
    float bv = tv0;
    int bi = ti0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    const size_t base = ((size_t)b * SAMPLE_CTAS + cta) * SAMPLE_PER_CTA;
    if (inv_temp <= 0.0f) {
        // Greedy fast path: 1 winner per CTA!
        __shared__ float sv[8];
        __shared__ int si[8];
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            int idx = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                pool_v[base] = v;
                pool_i[base] = idx;
            }
        }
        return;
    }

    // Stochastic path: each of the 8 warps writes its top-2 -> 16 candidates per CTA (1024 total)!
    if (lane == 0) {
        pool_v[base + warp * 2] = bv;
        pool_i[base + warp * 2] = bi;
    }
    // Second best in warp: replace winner with tv1 in the winning lane
    float s_v = (ti0 == bi) ? tv1 : tv0;
    int s_i = (ti0 == bi) ? ti1 : ti0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, s_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, s_i, off);
        if (ov > s_v || (ov == s_v && oi < s_i)) { s_v = ov; s_i = oi; }
    }
    if (lane == 0) {
        pool_v[base + warp * 2 + 1] = s_v;
        pool_i[base + warp * 2 + 1] = s_i;
    }
}

__global__ void __launch_bounds__(256)
sample_vocab_stage2_k(
    const float* __restrict__ pool_v,
    const int32_t* __restrict__ pool_i,
    const SampleConfig* __restrict__ cfg,
    int32_t* __restrict__ out_tok
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_temp = cfg ? cfg->inv_temp : 0.0f;
    const size_t base = (size_t)b * SAMPLE_CTAS * SAMPLE_PER_CTA;

    if (inv_temp <= 0.0f) {
        float bv = (tid < SAMPLE_CTAS) ? pool_v[base + tid * SAMPLE_PER_CTA] : -1e30f;
        int bi = (tid < SAMPLE_CTAS) ? pool_i[base + tid * SAMPLE_PER_CTA] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float sv[8];
        __shared__ int si[8];
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 2) ? sv[lane] : -1e30f;
            int idx = (lane < 2) ? si[lane] : 0;
            float ov = __shfl_xor_sync(0xffffffffu, v, 1);
            int oi = __shfl_xor_sync(0xffffffffu, idx, 1);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            if (lane == 0) out_tok[b] = idx;
        }
        return;
    }

    // Stochastic top-k / top-p over 1024 candidates in shared memory
    constexpr int POOL_N = SAMPLE_CTAS * SAMPLE_PER_CTA; // 1024
    constexpr int KMAX = 64;
    const float top_p = cfg->top_p;
    const int top_k = cfg->top_k;
    const float min_p = cfg->min_p;
    int eff_k = (top_k > 0 && top_k < KMAX) ? top_k : KMAX;

    __shared__ float pv[POOL_N];
    __shared__ int pi[POOL_N];
    for (int i = tid; i < POOL_N; i += blockDim.x) {
        pv[i] = pool_v[base + i];
        pi[i] = pool_i[base + i];
    }
    __syncthreads();

    __shared__ float cand_v[KMAX];
    __shared__ int cand_i[KMAX];
    __shared__ float sw_v[8];
    __shared__ int sw_p[8];

    for (int k = 0; k < eff_k; ++k) {
        float bv = -1e30f;
        int bp = -1;
        for (int i = tid; i < POOL_N; i += blockDim.x) {
            if (pv[i] > bv) { bv = pv[i]; bp = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int op = __shfl_xor_sync(0xffffffffu, bp, off);
            if (ov > bv) { bv = ov; bp = op; }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_p[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sw_v[lane] : -1e30f;
            int wp = (lane < 8) ? sw_p[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int op = __shfl_xor_sync(0xffffffffu, wp, off);
                if (ov > wv) { wv = ov; wp = op; }
            }
            if (lane == 0) {
                if (wp >= 0) {
                    cand_v[k] = wv;
                    cand_i[k] = pi[wp];
                    pv[wp] = -1e30f;
                } else {
                    cand_v[k] = -1e30f;
                    cand_i[k] = -1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float gmax = cand_v[0];
        float sum = 0.0f;
        int n_valid = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (cand_i[k] < 0) break;
            float p = __expf((cand_v[k] - gmax) * inv_temp);
            if (k > 0 && min_p > 0.0f && p < min_p) break;
            cand_v[k] = p;
            sum += p;
            n_valid++;
        }
        if (n_valid == 0 || sum <= 0.0f) { out_tok[b] = 0; return; }
        float cum = 0.0f, cut_sum = 0.0f;
        int cut_n = 0;
        for (int k = 0; k < n_valid; ++k) {
            cum += cand_v[k] / sum;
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

// Coalesced Shared-Memory Tensor Core mma.sync.m16n8k16 NVFP4 GEMM for B = 3..8!
// Exploits the exact 1:1 match between m16n8k16's K=16 and NVFP4's block_size=16:
//   - Each warp loads 16 rows x 64B (128 weights) via 4-lane coalesced uint4 cache-line loads
//     into bank-conflict-free padded smem_w[4][16][17], while all 128 threads load X[B, 128] once.
//   - Branchless prmt.b32 E2M1->FP16 + hardware sm_89 E4M3->FP16 + mma.sync.m16n8k16 cuts
//     B=8 dense projections & lm_head by 1.9x–2.55x (100% CUDA-Graph safe, 0 scratch VRAM!).
template <int B_CONST, bool ADD_RES, int SPLIT_K>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_k(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    __shared__ __align__(16) uint32_t smem_x[8][64];
    __shared__ __align__(16) uint32_t smem_w[4][16][17];
    __shared__ __align__(16) uint32_t smem_s[4][16][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * 4 + warp) * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);

    const int k_per_split = ((K / SPLIT_K) + 127) & ~127;
    const int k_beg = (SPLIT_K > 1) ? (blockIdx.y * k_per_split) : 0;
    const int k_end = (SPLIT_K > 1) ? min(k_beg + k_per_split, K) : K;
    const int shift = t4 * 8;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
        {
            int b = tid >> 4;
            int c4 = tid & 15;
            uint4 v = (b < B_CONST)
                ? __ldg(reinterpret_cast<const uint4*>(x_h + (size_t)b * K + k0 + c4 * 8))
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&smem_x[b][0])[c4] = v;
        }
        if (row_base < N) {
            int gr0 = row_base + group;
            uint4 wv0 = (gr0 < N)
                ? __ldg(reinterpret_cast<const uint4*>(w_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16))
                : make_uint4(0, 0, 0, 0);
            smem_w[warp][group][t4 * 4 + 0] = wv0.x;
            smem_w[warp][group][t4 * 4 + 1] = wv0.y;
            smem_w[warp][group][t4 * 4 + 2] = wv0.z;
            smem_w[warp][group][t4 * 4 + 3] = wv0.w;

            int gr1 = row_base + group + 8;
            uint4 wv1 = (gr1 < N)
                ? __ldg(reinterpret_cast<const uint4*>(w_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16))
                : make_uint4(0, 0, 0, 0);
            smem_w[warp][group + 8][t4 * 4 + 0] = wv1.x;
            smem_w[warp][group + 8][t4 * 4 + 1] = wv1.y;
            smem_w[warp][group + 8][t4 * 4 + 2] = wv1.z;
            smem_w[warp][group + 8][t4 * 4 + 3] = wv1.w;

            if (lane < 16) {
                int gr = row_base + lane;
                uint2 sv = (gr < N)
                    ? __ldg(reinterpret_cast<const uint2*>(w_scales + (size_t)gr * s_stride + (k0 >> 4)))
                    : make_uint2(0, 0);
                smem_s[warp][lane][0] = sv.x;
                smem_s[warp][lane][1] = sv.y;
            }
        }
        __syncthreads();

        if (row_base < N) {
            uint32_t s0_lo = smem_s[warp][group][0],     s0_hi = smem_s[warp][group][1];
            uint32_t s1_lo = smem_s[warp][group + 8][0], s1_hi = smem_s[warp][group + 8][1];

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0_lo = smem_w[warp][group][sb * 2 + 0];
                uint32_t w0_hi = smem_w[warp][group][sb * 2 + 1];
                uint32_t w1_lo = smem_w[warp][group + 8][sb * 2 + 0];
                uint32_t w1_hi = smem_w[warp][group + 8][sb * 2 + 1];

                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0_lo >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1_lo >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0_hi >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1_hi >> shift) & 0xFFu);

                uint32_t b0 = smem_x[group][sb * 8 + t4];
                uint32_t b1 = smem_x[group][sb * 8 + 4 + t4];

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                uint32_t sc0_b = ((sb < 4 ? s0_lo : s0_hi) >> ((sb & 3) * 8)) & 0xFFu;
                uint32_t sc1_b = ((sb < 4 ? s1_lo : s1_hi) >> ((sb & 3) * 8)) & 0xFFu;
                float sc0 = cvt_e4m3_to_float((uint8_t)sc0_b);
                float sc1 = cvt_e4m3_to_float((uint8_t)sc1_b);
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
                acc2 = fmaf(d2, sc1, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
        }
        __syncthreads();
    }

    if (row_base >= N) return;
    int r0 = row_base + group;
    int r1 = row_base + group + 8;
    int b0 = 2 * t4;
    int b1 = 2 * t4 + 1;
    if constexpr (SPLIT_K == 1) {
        if (r0 < N) {
            if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r0] += acc0 * global_scale; else y[(size_t)b0 * N + r0] = acc0 * global_scale; }
            if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r0] += acc1 * global_scale; else y[(size_t)b1 * N + r0] = acc1 * global_scale; }
        }
        if (r1 < N) {
            if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r1] += acc2 * global_scale; else y[(size_t)b0 * N + r1] = acc2 * global_scale; }
            if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r1] += acc3 * global_scale; else y[(size_t)b1 * N + r1] = acc3 * global_scale; }
        }
    } else {
        if (r0 < N) {
            if (b0 < B_CONST) atomicAdd(&y[(size_t)b0 * N + r0], acc0 * global_scale);
            if (b1 < B_CONST) atomicAdd(&y[(size_t)b1 * N + r0], acc1 * global_scale);
        }
        if (r1 < N) {
            if (b0 < B_CONST) atomicAdd(&y[(size_t)b0 * N + r1], acc2 * global_scale);
            if (b1 < B_CONST) atomicAdd(&y[(size_t)b1 * N + r1], acc3 * global_scale);
        }
    }
}

template <int B_CONST, bool ADD_RES>
void launch_gemv_dispatch(
    const LinearWeight* w, const __half* x_h, float* y_f32, cudaStream_t stream
) {
    const int N = w->rows;
    const int K = w->cols;
    if (w->kind == (uint8_t)WeightKind::NVFP4) {
        if constexpr (B_CONST >= 3) {
            if (K >= 1024 && (K & 127) == 0 && N >= 512) {
                int gx = (N + 63) / 64;
                if (N >= 16384) {
                    linear_nvfp4_tc_k<B_CONST, ADD_RES, 1><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
                } else {
                    if constexpr (!ADD_RES) {
                        Q4_CUDA_CHECK(cudaMemsetAsync(y_f32, 0, (size_t)B_CONST * N * sizeof(float), stream));
                    }
                    dim3 grid(gx, 4);
                    linear_nvfp4_tc_k<B_CONST, true, 4><<<grid, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
                }
                return;
            }
        }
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
        if (N <= 48 && K >= 1024) {
            linear_bf16_split_k<B_CONST, ADD_RES, 1><<<N, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
        } else if (N <= 256 && K >= 1024) {
            int grid = (N + 1) / 2;
            linear_bf16_split_k<B_CONST, ADD_RES, 2><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
        } else {
            int grid = (N + 3) / 4;
            linear_bf16_k<B_CONST, ADD_RES><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
        }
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

void q4_hc_set_from_f32(float* hc_state, const float* emb_f32, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    dim3 grid((qwen4::HIDDEN + 255) / 256, n_tokens);
    qwen4::hc_set_from_f32_k<<<grid, 256, 0, (cudaStream_t)stream>>>(hc_state, emb_f32, n_tokens);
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
    // For B > 8: use cuBLAS FP16 Tensor Cores with a 4 MiB BF16->FP16 row tile (38x faster than B=8 GEMV loop!)
    if (!qwen4::g_bf16_tile_f16) {
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_bf16_tile_f16, 4 * 1024 * 1024));
    }
    const int tile_elems = 2 * 1024 * 1024; // 2M FP16 = 4 MiB
    int max_tile = tile_elems / K;
    if (max_tile < 1) max_tile = 1;
    if (max_tile > N) max_tile = N;
    for (int r0 = 0; r0 < N; r0 += max_tile) {
        int nt = min(max_tile, N - r0);
        size_t tot = (size_t)nt * K;
        qwen4::cvt_bf16_tile_to_f16_k<<<(int)((tot + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(w_bf16), qwen4::g_bf16_tile_f16, nt, K, r0);
        qwen4::cublas_gemm_f16_f32(
            qwen4::g_bf16_tile_f16, xh, y_f32 + r0, nt, B, K, N, add_residual != 0, s);
    }
}

void q4_sample_logits(
    const float* logits, const qwen4::SampleConfig* cfg_dev, int32_t* out_tokens,
    int B, int vocab_size, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (!qwen4::g_sample_pool_v) {
        size_t n = (size_t)8 * qwen4::SAMPLE_CTAS * qwen4::SAMPLE_PER_CTA;
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_sample_pool_v, n * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_sample_pool_i, n * sizeof(int32_t)));
    }
    dim3 g1(qwen4::SAMPLE_CTAS, B);
    qwen4::sample_vocab_stage1_k<<<g1, 256, 0, s>>>(
        logits, cfg_dev, qwen4::g_sample_pool_v, qwen4::g_sample_pool_i, vocab_size);
    qwen4::sample_vocab_stage2_k<<<B, 256, 0, s>>>(
        qwen4::g_sample_pool_v, qwen4::g_sample_pool_i, cfg_dev, out_tokens);
}

} // extern "C"
