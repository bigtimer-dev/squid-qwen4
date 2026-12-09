#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>

namespace qwen4 {

// Persistent cuBLAS & cuBLASLt handles (initialized lazily once on first prefill GEMM)
static cublasHandle_t g_cublas = nullptr;
static cublasLtHandle_t g_cublas_lt = nullptr;
// Borrowed pointer to the active 32 MiB prefill gemm_scratch (recorded by q4_linear_forward* for B > 8).
// Disjoint slices during B > 8 prefill (NEVER touched when B <= 8 where Bank-A aliases prefill_ws_ptr!):
//   [0 .. 4 MiB) : BF16->FP16 tile for q4_linear_bf16_raw (4 MiB)
//   [4 .. 6 MiB) : Router logits for q4_moe_router_topk8 (B <= 2048 -> <= 2 MiB)
void* g_prefill_gemm_scratch = nullptr;
static __half* g_bf16_tile_f16_fallback = nullptr; // Defensive fallback only if B>8 called before q4_linear_forward*

static cublasLtHandle_t get_cublas_lt() {
    if (!g_cublas_lt) {
        cublasLtCreate(&g_cublas_lt);
    }
    return g_cublas_lt;
}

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

#define Q4_CUBLAS_CHECK(call)                                                               \
    do {                                                                                  \
        cublasStatus_t st__ = (call);                                                     \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                              \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)st__); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

void cublas_gemm_f16_f32(
    const __half* w_f16, const __half* x_f16, float* y_f32,
    int M_rows, int N_batch, int K_cols, int ld_y, bool add_res, cudaStream_t s
) {
    cublasHandle_t handle = get_cublas(s);
    const float alpha = 1.0f;
    const float beta = add_res ? 1.0f : 0.0f;
    Q4_CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        M_rows, N_batch, K_cols,
        &alpha,
        w_f16, CUDA_R_16F, K_cols,
        x_f16, CUDA_R_16F, K_cols,
        &beta,
        y_f32, CUDA_R_32F, ld_y,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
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
    const bool valid_row = (row < N);
    if constexpr (TPR == 32) {
        if (!valid_row) return;
    }

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    if (valid_row) {
        const uint2* w_row = reinterpret_cast<const uint2*>(w_data + (size_t)row * (K >> 1));
        const uint8_t* s_row = w_scales + (size_t)row * (K >> 4);
        int n_blocks16 = K >> 4;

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
    }

    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = ((TPR == 32) ? warp_sum(acc[b]) : half_warp_sum(acc[b])) * global_scale;
        if (valid_row && lane == 0) {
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
    const bool valid_row = (row < N);

    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    if (valid_row) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_data + (size_t)row * K);
        const int n_vec8 = K >> 3;
        const int stride = WARPS_PER_ROW * 32;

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
    }

    __shared__ float sm[ROWS_PER_CTA][B_CONST][WARPS_PER_ROW];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float ws = warp_sum(acc[b]);
        if (lane == 0) sm[r_local][b][k_split] = ws;
    }
    __syncthreads();

    if (valid_row && k_split == 0 && lane < B_CONST) {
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

// Ada sm_89 W4A8 FP8 prefill helpers:
// 1) Dequantize NVFP4 tile directly to FP8 E4M3 (scale = 6.0 * global_scale, guaranteed in [-448, 448], 0 amax pass!)
__global__ void dequant_nvfp4_to_fp8_k(
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_scales,
    uint8_t* __restrict__ out_fp8, int N_tile, int K, int row_off
) {
    size_t total_blocks = (size_t)N_tile * (K >> 4);
    size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
    int r_local = (int)(bidx / (K >> 4));
    int blk = (int)(bidx % (K >> 4));
    size_t src_blk = (size_t)(row_off + r_local) * (K >> 4) + blk;
    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_data) + src_blk);
    float sc = cvt_e4m3_to_float(__ldg(w_scales + src_blk)) * (1.0f / 6.0f);
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
    uint16_t packed[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f = __half22float2(wh[i]);
        __nv_fp8x2_e4m3 q(make_float2(f.x * sc, f.y * sc));
        packed[i] = q.__x;
    }
    *reinterpret_cast<uint4*>(out_fp8 + bidx * 16) = *reinterpret_cast<const uint4*>(packed);
}

// 2) Per-token dynamic row-wise FP16 -> FP8 E4M3 activation quantization (immune to cross-token outliers!)
__global__ void quant_x_f16_to_fp8_rowwise_k(
    const __half* __restrict__ x_f16, uint8_t* __restrict__ out_fp8, float* __restrict__ row_scales,
    int B, int K
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const __half* row_in = x_f16 + (size_t)b * K;
    const int k8 = K >> 3;
    float lmax = 0.0f;
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in) + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    lmax = warp_max(lmax);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = lmax;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float v = warp_max((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) {
            float sc = fmaxf(v / 448.0f, 1e-12f);
            row_scales[b] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_inv;
    uint8_t* row_out = out_fp8 + (size_t)b * K;
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_in) + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        uint16_t packed[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            __nv_fp8x2_e4m3 q(make_float2(f.x * inv_sc, f.y * inv_sc));
            packed[j] = q.__x;
        }
        *reinterpret_cast<uint2*>(row_out + i * 8) = *reinterpret_cast<const uint2*>(packed);
    }
}

// 3) Vectorized per-token row-scale epilogue: Y[b, r0..r0+nt) *= row_scales[b]
__global__ void scale_y_rows_f32_k(
    float* __restrict__ y_base, const float* __restrict__ row_scales,
    int nt, int ld_y, int B
) {
    int b = blockIdx.y;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int nt4 = nt >> 2;
    if (b >= B || idx4 >= nt4) return;
    float sc = row_scales[b];
    float4* p = reinterpret_cast<float4*>(y_base + (size_t)b * ld_y) + idx4;
    float4 v = *p;
    v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
    *p = v;
}

struct LtAlgoCacheEntry {
    int M, N, K, ld_y;
    int8_t fast_accum;
    bool valid;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a_lay, b_lay, c_lay;
    cublasLtMatmulAlgo_t algo;
};
static LtAlgoCacheEntry g_lt_cache[128] = {};

static bool cublaslt_gemm_fp8_f32(
    const uint8_t* w_fp8, const uint8_t* x_fp8, float* y_f32,
    int M_rows, int N_batch, int K_cols, int ld_y,
    float alpha, int8_t fast_accum, void* ws, size_t ws_bytes, cudaStream_t s
) {
    cublasLtHandle_t lt = get_cublas_lt();

    // Cache descriptors, layouts & heuristic algo by (M, N, K, ld_y, fast_accum)
    // to eliminate ~480 create/set/heuristic/destroy cycles per prefill chunk!
    int free_slot = -1;
    for (int i = 0; i < 128; ++i) {
        if (g_lt_cache[i].valid) {
            if (g_lt_cache[i].M == M_rows && g_lt_cache[i].N == N_batch &&
                g_lt_cache[i].K == K_cols && g_lt_cache[i].ld_y == ld_y &&
                g_lt_cache[i].fast_accum == fast_accum) {
                const float beta = 0.0f;
                cublasStatus_t st = cublasLtMatmul(
                    lt, g_lt_cache[i].desc, &alpha,
                    w_fp8, g_lt_cache[i].a_lay, x_fp8, g_lt_cache[i].b_lay,
                    &beta, y_f32, g_lt_cache[i].c_lay, y_f32, g_lt_cache[i].c_lay,
                    &g_lt_cache[i].algo, ws, ws_bytes, s
                );
                return (st == CUBLAS_STATUS_SUCCESS);
            }
        } else if (free_slot < 0) {
            free_slot = i;
        }
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_lay = nullptr, b_lay = nullptr, c_lay = nullptr;
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));

    cublasLtMatrixLayoutCreate(&a_lay, CUDA_R_8F_E4M3, K_cols, M_rows, K_cols);
    cublasLtMatrixLayoutCreate(&b_lay, CUDA_R_8F_E4M3, K_cols, N_batch, K_cols);
    cublasLtMatrixLayoutCreate(&c_lay, CUDA_R_32F, M_rows, N_batch, ld_y);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur = {};
    int returned = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, desc, a_lay, b_lay, c_lay, c_lay, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    bool ok = false;
    bool cached = false;
    if (hst == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            lt, desc, &alpha,
            w_fp8, a_lay, x_fp8, b_lay,
            &beta, y_f32, c_lay, y_f32, c_lay,
            &heur.algo, ws, ws_bytes, s
        );
        ok = (st == CUBLAS_STATUS_SUCCESS);
        if (ok && free_slot >= 0) {
            g_lt_cache[free_slot] = {
                M_rows, N_batch, K_cols, ld_y, fast_accum, true,
                desc, a_lay, b_lay, c_lay, heur.algo
            };
            cached = true;
        }
    }

    if (!cached) {
        cublasLtMatrixLayoutDestroy(c_lay);
        cublasLtMatrixLayoutDestroy(b_lay);
        cublasLtMatrixLayoutDestroy(a_lay);
        cublasLtMatmulDescDestroy(desc);
    }
    return ok;
}

static void get_prefill_fp8_flags(int& use_fp8_pf, int8_t& fp8_fast_accum) {
    static int s_use = -1;
    static int8_t s_fast = 0;
    if (s_use < 0) {
        const char* e = std::getenv("SQUID_PREFILL_FP8");
        s_use = (e && e[0] == '0') ? 0 : 1;
        const char* ef = std::getenv("SQUID_PREFILL_FP8_FAST");
        s_fast = (ef && ef[0] == '1') ? 1 : 0;
    }
    use_fp8_pf = s_use;
    fp8_fast_accum = s_fast;
}

static bool linear_nvfp4_fp8_with_prequant_x(
    const LinearWeight* w, const uint8_t* x_fp8, const float* row_scales,
    float* y_f32, uint8_t* w_fp8, size_t avail_w,
    void* lt_ws, size_t lt_ws_bytes, int B, int8_t fast_accum, cudaStream_t s
) {
    const int N = w->rows;
    const int K = w->cols;
    int max_tile = (int)(avail_w / (size_t)K) & ~15;
    if (max_tile < 128) return false;
    if (max_tile > N) max_tile = N;
    const float alpha_w = 6.0f * w->global_scale;
    for (int r0 = 0; r0 < N; r0 += max_tile) {
        int nt = min(max_tile, N - r0);
        size_t nb = (size_t)nt * (K >> 4);
        dequant_nvfp4_to_fp8_k<<<(int)((nb + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const uint8_t*>(w->data), w->scales, w_fp8, nt, K, r0);
        if (!cublaslt_gemm_fp8_f32(
                w_fp8, x_fp8, y_f32 + r0, nt, B, K, N,
                alpha_w, fast_accum, lt_ws, lt_ws_bytes, s))
        {
            return false;
        }
        dim3 gsc(((nt >> 2) + 255) / 256, B);
        scale_y_rows_f32_k<<<gsc, 256, 0, s>>>(y_f32 + r0, row_scales, nt, N, B);
    }
    return true;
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

// Coalesced Double-Buffered cp.async Tensor Core mma.sync.m16n8k16 NVFP4 GEMM for B = 3..8!
// Exploits the exact 1:1 match between m16n8k16's K=16 and NVFP4's block_size=16:
//   - 2-stage cp.async.cg.shared.global overlaps GDDR6 loads of tile k0+128 with MMA on tile k0.
//   - 20-word (80B) row stride in smem_w is both 16B-aligned for cp.async and bank-conflict-free!
//   - Total SMEM = 15.24 KiB (4-6 CTAs/SM on Ada sm_89), 100% CUDA-Graph safe, 0 scratch VRAM!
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
    __shared__ __align__(16) uint32_t smem_x[2][8][64];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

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

    const int xb = tid >> 4;
    const int xc4 = tid & 15;
    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;
    const bool p_x = (xb < B_CONST);
    const bool p_w0 = (row_base < N) && (gr0 < N);
    const bool p_w1 = (row_base < N) && (gr1 < N);
    const bool p_s = (row_base < N) && (lane < 16) && (grs < N);

    auto issue_tile = [&](int st, int k0) __attribute__((always_inline)) {
        cp_async_16(
            &smem_x[st][xb][xc4 * 4],
            p_x ? (x_h + (size_t)xb * K + k0 + xc4 * 8) : x_h,
            p_x
        );
        if (row_base < N) {
            cp_async_16(
                &smem_w[st][warp][group][t4 * 4],
                p_w0 ? (w_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p_w0
            );
            cp_async_16(
                &smem_w[st][warp][group + 8][t4 * 4],
                p_w1 ? (w_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p_w1
            );
            if (lane < 16) {
                cp_async_8(
                    &smem_s[st][warp][lane][0],
                    p_s ? (w_scales + (size_t)grs * s_stride + (k0 >> 4)) : w_scales,
                    p_s
                );
            }
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (k_beg < k_end) {
        issue_tile(0, k_beg);
    }

    int st = 0;
    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
        const int next_k0 = k0 + 128;
        if (next_k0 < k_end) {
            issue_tile(st ^ 1, next_k0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (row_base < N) {
            uint32_t s0_lo = smem_s[st][warp][group][0],     s0_hi = smem_s[st][warp][group][1];
            uint32_t s1_lo = smem_s[st][warp][group + 8][0], s1_hi = smem_s[st][warp][group + 8][1];

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0_lo = smem_w[st][warp][group][sb * 2 + 0];
                uint32_t w0_hi = smem_w[st][warp][group][sb * 2 + 1];
                uint32_t w1_lo = smem_w[st][warp][group + 8][sb * 2 + 0];
                uint32_t w1_hi = smem_w[st][warp][group + 8][sb * 2 + 1];

                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0_lo >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1_lo >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0_hi >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1_hi >> shift) & 0xFFu);

                uint32_t b0 = smem_x[st][group][sb * 8 + t4];
                uint32_t b1 = smem_x[st][group][sb * 8 + 4 + t4];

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
        st ^= 1;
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

// Fused multi-matrix (2 or 3 matrices sharing input X[B, K]) double-buffered TC NVFP4 GEMM!
// Eliminates cudaMemsetAsync, atomicAdd (SPLIT_K=1 across combined waves), and redundant X reads
// for GDN (in_proj_qkv + in_proj_z), QSA (q + k + v), and DFlash2 (gate + up, q + k + v)!
struct MultiMatDesc {
    const uint8_t* w_data[3];
    const uint8_t* w_scales[3];
    float global_scale[3];
    float* y[3];
    int N[3];
    int gx_end[3]; // cumulative CTA end index
};

template <int B_CONST, int NUM_MATS, int SPLIT_K>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_multi_k(
    MultiMatDesc desc,
    const __half* __restrict__ x_h,
    int K
) {
    __shared__ __align__(16) uint32_t smem_x[2][8][64];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

    const int bx = blockIdx.x;
    int m = 0;
    int bx_local = bx;
    if constexpr (NUM_MATS >= 2) {
        if (bx >= desc.gx_end[0]) {
            m = 1;
            bx_local = bx - desc.gx_end[0];
        }
    }
    if constexpr (NUM_MATS >= 3) {
        if (bx >= desc.gx_end[1]) {
            m = 2;
            bx_local = bx - desc.gx_end[1];
        }
    }

    const uint8_t* __restrict__ w_data = desc.w_data[m];
    const uint8_t* __restrict__ w_scales = desc.w_scales[m];
    const float global_scale = desc.global_scale[m];
    float* __restrict__ y = desc.y[m];
    const int N = desc.N[m];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (bx_local * 4 + warp) * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);

    const int k_per_split = ((K / SPLIT_K) + 127) & ~127;
    const int k_beg = (SPLIT_K > 1) ? (blockIdx.y * k_per_split) : 0;
    const int k_end = (SPLIT_K > 1) ? min(k_beg + k_per_split, K) : K;
    const int shift = t4 * 8;

    const int xb = tid >> 4;
    const int xc4 = tid & 15;
    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;
    const bool p_x = (xb < B_CONST);
    const bool p_w0 = (row_base < N) && (gr0 < N);
    const bool p_w1 = (row_base < N) && (gr1 < N);
    const bool p_s = (row_base < N) && (lane < 16) && (grs < N);

    auto issue_tile = [&](int st, int k0) __attribute__((always_inline)) {
        cp_async_16(
            &smem_x[st][xb][xc4 * 4],
            p_x ? (x_h + (size_t)xb * K + k0 + xc4 * 8) : x_h,
            p_x
        );
        if (row_base < N) {
            cp_async_16(
                &smem_w[st][warp][group][t4 * 4],
                p_w0 ? (w_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p_w0
            );
            cp_async_16(
                &smem_w[st][warp][group + 8][t4 * 4],
                p_w1 ? (w_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p_w1
            );
            if (lane < 16) {
                cp_async_8(
                    &smem_s[st][warp][lane][0],
                    p_s ? (w_scales + (size_t)grs * s_stride + (k0 >> 4)) : w_scales,
                    p_s
                );
            }
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (k_beg < k_end) {
        issue_tile(0, k_beg);
    }

    int st = 0;
    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
        const int next_k0 = k0 + 128;
        if (next_k0 < k_end) {
            issue_tile(st ^ 1, next_k0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (row_base < N) {
            uint32_t s0_lo = smem_s[st][warp][group][0],     s0_hi = smem_s[st][warp][group][1];
            uint32_t s1_lo = smem_s[st][warp][group + 8][0], s1_hi = smem_s[st][warp][group + 8][1];

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0_lo = smem_w[st][warp][group][sb * 2 + 0];
                uint32_t w0_hi = smem_w[st][warp][group][sb * 2 + 1];
                uint32_t w1_lo = smem_w[st][warp][group + 8][sb * 2 + 0];
                uint32_t w1_hi = smem_w[st][warp][group + 8][sb * 2 + 1];

                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0_lo >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1_lo >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0_hi >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1_hi >> shift) & 0xFFu);

                uint32_t b0 = smem_x[st][group][sb * 8 + t4];
                uint32_t b1 = smem_x[st][group][sb * 8 + 4 + t4];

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
        st ^= 1;
    }

    if (row_base >= N) return;
    int r0 = row_base + group;
    int r1 = row_base + group + 8;
    int b0 = 2 * t4;
    int b1 = 2 * t4 + 1;
    if constexpr (SPLIT_K == 1) {
        if (r0 < N) {
            if (b0 < B_CONST) y[(size_t)b0 * N + r0] = acc0 * global_scale;
            if (b1 < B_CONST) y[(size_t)b1 * N + r0] = acc1 * global_scale;
        }
        if (r1 < N) {
            if (b0 < B_CONST) y[(size_t)b0 * N + r1] = acc2 * global_scale;
            if (b1 < B_CONST) y[(size_t)b1 * N + r1] = acc3 * global_scale;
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

// Intra-CTA K-split 2-stage cp.async TC NVFP4 GEMM (K_WARPS = 2 -> 32 rows/CTA, K_WARPS = 4 -> 16 rows/CTA).
// Eliminates cudaMemsetAsync + global atomicAdd + redundant cross-CTA X reads for N in [512..4096]!
template <int B_CONST, bool ADD_RES, int K_WARPS>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_ksplit_k(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float global_scale,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    static_assert(K_WARPS == 2 || K_WARPS == 4, "K_WARPS must be 2 or 4");
    constexpr int R_TILES = 4 / K_WARPS; // 2 (32 rows/CTA) or 1 (16 rows/CTA)

    __shared__ __align__(16) uint32_t smem_x[2][K_WARPS][8][68];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_tile = warp / K_WARPS;
    const int kw = warp % K_WARPS;
    const int row_base = (blockIdx.x * R_TILES + r_tile) * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    const int shift = t4 * 8;

    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;
    const bool p_w0_base = (row_base < N) && (gr0 < N);
    const bool p_w1_base = (row_base < N) && (gr1 < N);
    const bool p_s_base = (row_base < N) && (lane < 16) && (grs < N);

    // Threads sharing `kw` cooperatively load smem_x[st][kw][0..B_CONST-1][0..63]
    constexpr int THR_PER_KW = 128 / K_WARPS; // 64 for K_WARPS=2, 32 for K_WARPS=4
    const int local_t = r_tile * 32 + lane;

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + kw * 128;
        const bool k_ok = (k0 < K);
        #pragma unroll
        for (int idx = local_t; idx < 128; idx += THR_PER_KW) {
            const int xb = idx >> 4;
            const int xc4 = idx & 15;
            const bool px = k_ok && (xb < B_CONST);
            cp_async_16(
                &smem_x[st][kw][xb][xc4 * 4],
                px ? (x_h + (size_t)xb * K + k0 + xc4 * 8) : x_h,
                px
            );
        }
        if (row_base < N) {
            const bool p0 = k_ok && p_w0_base;
            const bool p1 = k_ok && p_w1_base;
            const bool ps = k_ok && p_s_base;
            cp_async_16(
                &smem_w[st][warp][group][t4 * 4],
                p0 ? (w_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p0
            );
            cp_async_16(
                &smem_w[st][warp][group + 8][t4 * 4],
                p1 ? (w_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p1
            );
            if (lane < 16) {
                cp_async_8(
                    &smem_s[st][warp][lane][0],
                    ps ? (w_scales + (size_t)grs * s_stride + (k0 >> 4)) : w_scales,
                    ps
                );
            }
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    constexpr int K_STEP = K_WARPS * 128;

    if (0 < K) {
        issue_tile(0, 0);
    }

    int st = 0;
    for (int k_base = 0; k_base < K; k_base += K_STEP) {
        const int next_k = k_base + K_STEP;
        if (next_k < K) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (row_base < N && (k_base + kw * 128) < K) {
            uint2 s0 = *reinterpret_cast<const uint2*>(&smem_s[st][warp][group][0]);
            uint2 s1 = *reinterpret_cast<const uint2*>(&smem_s[st][warp][group + 8][0]);
            float2 sc0_p = make_float2(0.0f, 0.0f);
            float2 sc1_p = make_float2(0.0f, 0.0f);

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                if ((sb & 1) == 0) {
                    uint16_t p0 = (uint16_t)(((sb < 4 ? s0.x : s0.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                    uint16_t p1 = (uint16_t)(((sb < 4 ? s1.x : s1.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                    sc0_p = __half22float2(cvt_e4m3x2_to_half2(p0));
                    sc1_p = __half22float2(cvt_e4m3x2_to_half2(p1));
                }
                uint2 w0 = *reinterpret_cast<const uint2*>(&smem_w[st][warp][group][sb * 2]);
                uint2 w1 = *reinterpret_cast<const uint2*>(&smem_w[st][warp][group + 8][sb * 2]);

                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);

                uint32_t b0 = smem_x[st][kw][group][sb * 8 + t4];
                uint32_t b1 = smem_x[st][kw][group][sb * 8 + 4 + t4];

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? sc0_p.y : sc0_p.x;
                float sc1 = (sb & 1) ? sc1_p.y : sc1_p.x;
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
                acc2 = fmaf(d2, sc1, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
        }
        __syncthreads();
        st ^= 1;
    }

    // Intra-CTA deterministic reduction across K_WARPS reusing smem_w (0 extra SMEM, 0 atomics!)
    float (*smem_red)[K_WARPS][16][8] = reinterpret_cast<float (*)[K_WARPS][16][8]>(&smem_w[0][0][0][0]);
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    smem_red[r_tile][kw][group][b0] = acc0;
    smem_red[r_tile][kw][group][b1] = acc1;
    smem_red[r_tile][kw][group + 8][b0] = acc2;
    smem_red[r_tile][kw][group + 8][b1] = acc3;
    __syncthreads();

    if (kw != 0 || row_base >= N) return;
    #pragma unroll
    for (int w = 1; w < K_WARPS; ++w) {
        acc0 += smem_red[r_tile][w][group][b0];
        acc1 += smem_red[r_tile][w][group][b1];
        acc2 += smem_red[r_tile][w][group + 8][b0];
        acc3 += smem_red[r_tile][w][group + 8][b1];
    }
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    if (r0 < N) {
        if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r0] += acc0 * global_scale; else y[(size_t)b0 * N + r0] = acc0 * global_scale; }
        if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r0] += acc1 * global_scale; else y[(size_t)b1 * N + r0] = acc1 * global_scale; }
    }
    if (r1 < N) {
        if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r1] += acc2 * global_scale; else y[(size_t)b0 * N + r1] = acc2 * global_scale; }
        if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r1] += acc3 * global_scale; else y[(size_t)b1 * N + r1] = acc3 * global_scale; }
    }
}

// Intra-CTA K_WARPS=2 fused multi-matrix TC NVFP4 GEMM (32 rows/CTA, 0 cudaMemsetAsync, 0 atomicAdd!).
template <int B_CONST, int NUM_MATS>
__global__ void __launch_bounds__(128)
linear_nvfp4_tc_multi_ksplit2_k(
    MultiMatDesc desc,
    const __half* __restrict__ x_h,
    int K
) {
    __shared__ __align__(16) uint32_t smem_x[2][2][8][68];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

    const int bx = blockIdx.x;
    int m = 0;
    int bx_local = bx;
    if constexpr (NUM_MATS >= 2) {
        if (bx >= desc.gx_end[0]) {
            m = 1;
            bx_local = bx - desc.gx_end[0];
        }
    }
    if constexpr (NUM_MATS >= 3) {
        if (bx >= desc.gx_end[1]) {
            m = 2;
            bx_local = bx - desc.gx_end[1];
        }
    }

    const uint8_t* __restrict__ w_data = desc.w_data[m];
    const uint8_t* __restrict__ w_scales = desc.w_scales[m];
    const float global_scale = desc.global_scale[m];
    float* __restrict__ y = desc.y[m];
    const int N = desc.N[m];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_tile = warp >> 1; // 0 or 1
    const int kw = warp & 1;      // 0 or 1
    const int row_base = (bx_local * 2 + r_tile) * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t s_stride = (size_t)(K >> 4);
    const int shift = t4 * 8;

    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;
    const bool p_w0_base = (row_base < N) && (gr0 < N);
    const bool p_w1_base = (row_base < N) && (gr1 < N);
    const bool p_s_base = (row_base < N) && (lane < 16) && (grs < N);
    const int local_t = r_tile * 32 + lane;

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + kw * 128;
        const bool k_ok = (k0 < K);
        #pragma unroll
        for (int idx = local_t; idx < 128; idx += 64) {
            const int xb = idx >> 4;
            const int xc4 = idx & 15;
            const bool px = k_ok && (xb < B_CONST);
            cp_async_16(
                &smem_x[st][kw][xb][xc4 * 4],
                px ? (x_h + (size_t)xb * K + k0 + xc4 * 8) : x_h,
                px
            );
        }
        if (row_base < N) {
            const bool p0 = k_ok && p_w0_base;
            const bool p1 = k_ok && p_w1_base;
            const bool ps = k_ok && p_s_base;
            cp_async_16(
                &smem_w[st][warp][group][t4 * 4],
                p0 ? (w_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p0
            );
            cp_async_16(
                &smem_w[st][warp][group + 8][t4 * 4],
                p1 ? (w_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16) : w_data,
                p1
            );
            if (lane < 16) {
                cp_async_8(
                    &smem_s[st][warp][lane][0],
                    ps ? (w_scales + (size_t)grs * s_stride + (k0 >> 4)) : w_scales,
                    ps
                );
            }
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (0 < K) issue_tile(0, 0);

    int st = 0;
    for (int k_base = 0; k_base < K; k_base += 256) {
        const int next_k = k_base + 256;
        if (next_k < K) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (row_base < N && (k_base + kw * 128) < K) {
            uint2 s0 = *reinterpret_cast<const uint2*>(&smem_s[st][warp][group][0]);
            uint2 s1 = *reinterpret_cast<const uint2*>(&smem_s[st][warp][group + 8][0]);
            float2 sc0_p = make_float2(0.0f, 0.0f);
            float2 sc1_p = make_float2(0.0f, 0.0f);

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                if ((sb & 1) == 0) {
                    uint16_t p0 = (uint16_t)(((sb < 4 ? s0.x : s0.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                    uint16_t p1 = (uint16_t)(((sb < 4 ? s1.x : s1.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                    sc0_p = __half22float2(cvt_e4m3x2_to_half2(p0));
                    sc1_p = __half22float2(cvt_e4m3x2_to_half2(p1));
                }
                uint2 w0 = *reinterpret_cast<const uint2*>(&smem_w[st][warp][group][sb * 2]);
                uint2 w1 = *reinterpret_cast<const uint2*>(&smem_w[st][warp][group + 8][sb * 2]);

                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);

                uint32_t b0 = smem_x[st][kw][group][sb * 8 + t4];
                uint32_t b1 = smem_x[st][kw][group][sb * 8 + 4 + t4];

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? sc0_p.y : sc0_p.x;
                float sc1 = (sb & 1) ? sc1_p.y : sc1_p.x;
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc0, acc1);
                acc2 = fmaf(d2, sc1, acc2);
                acc3 = fmaf(d3, sc1, acc3);
            }
        }
        __syncthreads();
        st ^= 1;
    }

    float (*smem_red)[2][16][8] = reinterpret_cast<float (*)[2][16][8]>(&smem_w[0][0][0][0]);
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    smem_red[r_tile][kw][group][b0] = acc0;
    smem_red[r_tile][kw][group][b1] = acc1;
    smem_red[r_tile][kw][group + 8][b0] = acc2;
    smem_red[r_tile][kw][group + 8][b1] = acc3;
    __syncthreads();

    if (kw != 0 || row_base >= N) return;
    acc0 += smem_red[r_tile][1][group][b0];
    acc1 += smem_red[r_tile][1][group][b1];
    acc2 += smem_red[r_tile][1][group + 8][b0];
    acc3 += smem_red[r_tile][1][group + 8][b1];
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    if (r0 < N) {
        if (b0 < B_CONST) y[(size_t)b0 * N + r0] = acc0 * global_scale;
        if (b1 < B_CONST) y[(size_t)b1 * N + r0] = acc1 * global_scale;
    }
    if (r1 < N) {
        if (b0 < B_CONST) y[(size_t)b0 * N + r1] = acc2 * global_scale;
        if (b1 < B_CONST) y[(size_t)b1 * N + r1] = acc3 * global_scale;
    }
}

template <int NUM_MATS>
void launch_gemv_multi_b(const MultiMatDesc& desc, const __half* x_h, int B, int K, cudaStream_t stream) {
    const int gx_total = desc.gx_end[NUM_MATS - 1];
    const bool use_ksplit2 = (gx_total < 96); // e.g. DFlash2 q+k+v (40 -> 80 CTAs w/ 0 memsets & 0 atomics!)
    MultiMatDesc d2 = desc;
    int gx2 = 0;
    if (use_ksplit2) {
        for (int m = 0; m < NUM_MATS; ++m) {
            gx2 += (desc.N[m] + 31) / 32;
            d2.gx_end[m] = gx2;
        }
    }
#define CASE_BM(BC) \
    case BC: \
        if (use_ksplit2) linear_nvfp4_tc_multi_ksplit2_k<BC, NUM_MATS><<<gx2, 128, 0, stream>>>(d2, x_h, K); \
        else             linear_nvfp4_tc_multi_k<BC, NUM_MATS, 1><<<gx_total, 128, 0, stream>>>(desc, x_h, K); \
        break;
    switch (B) {
        CASE_BM(3) CASE_BM(4) CASE_BM(5) CASE_BM(6) CASE_BM(7) CASE_BM(8)
        default: break;
    }
#undef CASE_BM
}

// Bit-exact TF32 Tensor Core mma.sync.m16n8k8 GEMM for BF16 weights x FP16 activations -> FP32 (B = 3..8)!
// Mathematical exactness proof: BF16 (1s,8e,7m) and FP16 (1s,5e,10m) are BOTH exact subsets of TF32 (1s,8e,10m),
// with full IEEE-754 FP32 accumulation -> 0 bits truncated, 0 exponent overflow/underflow!
// K_WARPS in {1, 2, 4} -> {64, 32, 16} rows/CTA with 2-stage cp.async and zero cudaMemsetAsync / atomicAdd!
template <int B_CONST, bool ADD_RES, int K_WARPS>
__global__ void __launch_bounds__(128)
linear_bf16_tf32_tc_k(
    const __nv_bfloat16* __restrict__ w_data,
    const __half* __restrict__ x_h,
    float* __restrict__ y,
    int N, int K
) {
    static_assert(K_WARPS == 1 || K_WARPS == 2 || K_WARPS == 4, "K_WARPS must be 1, 2, or 4");
    constexpr int R_TILES = 4 / K_WARPS;

    __shared__ __align__(16) uint32_t smem_x[2][K_WARPS][8][20];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_tile = warp / K_WARPS;
    const int kw = warp % K_WARPS;
    const int row_base = (blockIdx.x * R_TILES + r_tile) * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const bool p_w0_base = (row_base < N) && (gr0 < N);
    const bool p_w1_base = (row_base < N) && (gr1 < N);
    const int local_t = r_tile * 32 + lane;

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + kw * 32;
        const bool k_ok = (k0 < K);
        if (local_t < 32) {
            const int xb = local_t >> 2;  // 0..7
            const int xc4 = local_t & 3;  // 0..3 -> 8 halfs = 16 B
            const bool px = k_ok && (xb < B_CONST);
            cp_async_16(
                &smem_x[st][kw][xb][xc4 * 4],
                px ? (x_h + (size_t)xb * K + k0 + xc4 * 8) : x_h,
                px
            );
        }
        if (row_base < N) {
            const bool p0 = k_ok && p_w0_base;
            const bool p1 = k_ok && p_w1_base;
            cp_async_16(
                &smem_w[st][warp][group][t4 * 4],
                p0 ? (w_data + (size_t)gr0 * K + k0 + t4 * 8) : w_data,
                p0
            );
            cp_async_16(
                &smem_w[st][warp][group + 8][t4 * 4],
                p1 ? (w_data + (size_t)gr1 * K + k0 + t4 * 8) : w_data,
                p1
            );
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    constexpr int K_STEP = K_WARPS * 32;
    if (0 < K) issue_tile(0, 0);

    int st = 0;
    for (int k_base = 0; k_base < K; k_base += K_STEP) {
        const int next_k = k_base + K_STEP;
        if (next_k < K) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        if constexpr (K_WARPS == 4) {
            __syncwarp();
        } else {
            __syncthreads();
        }

        if (row_base < N && (k_base + kw * 32) < K) {
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const int w_off = sb * 4 + (t4 >> 1);
                uint32_t u0_lo = smem_w[st][warp][group][w_off];
                uint32_t u1_lo = smem_w[st][warp][group + 8][w_off];
                uint32_t u0_hi = smem_w[st][warp][group][w_off + 2];
                uint32_t u1_hi = smem_w[st][warp][group + 8][w_off + 2];
                uint32_t a0 = (t4 & 1) ? (u0_lo & 0xFFFF0000u) : (u0_lo << 16);
                uint32_t a1 = (t4 & 1) ? (u1_lo & 0xFFFF0000u) : (u1_lo << 16);
                uint32_t a2 = (t4 & 1) ? (u0_hi & 0xFFFF0000u) : (u0_hi << 16);
                uint32_t a3 = (t4 & 1) ? (u1_hi & 0xFFFF0000u) : (u1_hi << 16);

                uint32_t x_lo_u = smem_x[st][kw][group][w_off];
                uint32_t x_hi_u = smem_x[st][kw][group][w_off + 2];
                __half2 x_lo_h = *reinterpret_cast<const __half2*>(&x_lo_u);
                __half2 x_hi_h = *reinterpret_cast<const __half2*>(&x_hi_u);
                uint32_t b0 = __float_as_uint((t4 & 1) ? __high2float(x_lo_h) : __low2float(x_lo_h));
                uint32_t b1 = __float_as_uint((t4 & 1) ? __high2float(x_hi_h) : __low2float(x_hi_h));

                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        if constexpr (K_WARPS == 4) {
            __syncwarp();
        } else {
            __syncthreads();
        }
        st ^= 1;
    }

    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if constexpr (K_WARPS > 1) {
        if constexpr (K_WARPS == 4) __syncthreads();
        float (*smem_red)[K_WARPS][16][8] = reinterpret_cast<float (*)[K_WARPS][16][8]>(&smem_w[0][0][0][0]);
        smem_red[r_tile][kw][group][b0] = acc0;
        smem_red[r_tile][kw][group][b1] = acc1;
        smem_red[r_tile][kw][group + 8][b0] = acc2;
        smem_red[r_tile][kw][group + 8][b1] = acc3;
        __syncthreads();
        if (kw != 0 || row_base >= N) return;
        #pragma unroll
        for (int w = 1; w < K_WARPS; ++w) {
            acc0 += smem_red[r_tile][w][group][b0];
            acc1 += smem_red[r_tile][w][group][b1];
            acc2 += smem_red[r_tile][w][group + 8][b0];
            acc3 += smem_red[r_tile][w][group + 8][b1];
        }
    } else {
        if (row_base >= N) return;
    }
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    if (r0 < N) {
        if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r0] += acc0; else y[(size_t)b0 * N + r0] = acc0; }
        if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r0] += acc1; else y[(size_t)b1 * N + r0] = acc1; }
    }
    if (r1 < N) {
        if (b0 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b0 * N + r1] += acc2; else y[(size_t)b0 * N + r1] = acc2; }
        if (b1 < B_CONST) { if constexpr (ADD_RES) y[(size_t)b1 * N + r1] += acc3; else y[(size_t)b1 * N + r1] = acc3; }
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
            if (K >= 512 && (K & 127) == 0 && N >= 512) {
                if (N >= 6144) {
                    int gx = (N + 63) / 64;
                    linear_nvfp4_tc_k<B_CONST, ADD_RES, 1><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
                } else if (N >= 1536) {
                    // 32 rows/CTA, intra-CTA K_WARPS=2 (64 CTAs for N=2048, 0 memsets, 0 atomics!)
                    int gx = (N + 31) / 32;
                    linear_nvfp4_tc_ksplit_k<B_CONST, ADD_RES, 2><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(w->data), w->scales, w->global_scale, x_h, y_f32, N, K);
                } else {
                    // 16 rows/CTA, intra-CTA K_WARPS=4 (32 CTAs for N=512, 0 memsets, 0 atomics!)
                    int gx = (N + 15) / 16;
                    linear_nvfp4_tc_ksplit_k<B_CONST, ADD_RES, 4><<<gx, 128, 0, stream>>>(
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
        if constexpr (B_CONST >= 3) {
            if (N >= 256 && K >= 512 && (K & 31) == 0) {
                if (N >= 4096) {
                    int gx = (N + 63) / 64;
                    linear_bf16_tf32_tc_k<B_CONST, ADD_RES, 1><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
                } else if (N >= 1536) {
                    int gx = (N + 31) / 32;
                    linear_bf16_tf32_tc_k<B_CONST, ADD_RES, 2><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
                } else {
                    int gx = (N + 15) / 16;
                    linear_bf16_tf32_tc_k<B_CONST, ADD_RES, 4><<<gx, 128, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(w->data), x_h, y_f32, N, K);
                }
                return;
            }
        }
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

void q4_pack_bf16_to_nvfp4_with_scale(
    const void* src_bf16, void* dst_u8, uint8_t* dst_scales, int rows, int cols, float global_scale
) {
    if (rows <= 0 || cols <= 0) return;
    size_t n_blocks = (size_t)rows * (cols / 16);
    qwen4::quant_bf16_to_nvfp4_k<<<(int)((n_blocks + 255) / 256), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<uint8_t*>(dst_u8), dst_scales, rows, cols, global_scale);
    Q4_CUDA_CHECK(cudaGetLastError());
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
    if (B <= 0) return;
    cudaStream_t s = (cudaStream_t)stream;
    const __half* xh = reinterpret_cast<const __half*>(x_f16);
    if (B <= 8) {
        qwen4::launch_gemv_b(w, xh, y_f32, B, add_residual != 0, s);
        return;
    }
    if (scratch_f16 != nullptr) {
        qwen4::g_prefill_gemm_scratch = scratch_f16;
    }

    // Prefill (B > 8):
    // Ada sm_89 W4A8 FP8 Tensor Core path (2x Tensor Core TFLOPS, 0 extra VRAM, per-token dynamic row scaling!)
    const int N = w->rows;
    const int K = w->cols;
    int use_fp8_pf = 0;
    int8_t fp8_fast_accum = 0;
    qwen4::get_prefill_fp8_flags(use_fp8_pf, fp8_fast_accum);
    if (use_fp8_pf && add_residual == 0 &&
        w->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        B >= 64 && (B & 15) == 0 && (N & 15) == 0 && (K & 15) == 0 &&
        (size_t)B * K <= 16ULL * 1024 * 1024)
    {
        uint8_t* sptr = reinterpret_cast<uint8_t*>(scratch_f16);
        float* row_scales = reinterpret_cast<float*>(sptr);
        size_t rs_bytes = (((size_t)B * sizeof(float)) + 255) & ~size_t(255);
        void* lt_ws = sptr + rs_bytes;
        const size_t lt_ws_bytes = 4ULL * 1024 * 1024;
        uint8_t* x_fp8 = sptr + rs_bytes + lt_ws_bytes;
        size_t x_bytes = (((size_t)B * K) + 255) & ~size_t(255);
        uint8_t* w_fp8 = x_fp8 + x_bytes;
        const size_t total_scratch = 32ULL * 1024 * 1024;
        size_t avail_w = total_scratch - (rs_bytes + lt_ws_bytes + x_bytes);
        if ((int)(avail_w / (size_t)K) >= 128) {
            qwen4::quant_x_f16_to_fp8_rowwise_k<<<B, 256, 0, s>>>(xh, x_fp8, row_scales, B, K);
            if (qwen4::linear_nvfp4_fp8_with_prequant_x(
                    w, x_fp8, row_scales, y_f32, w_fp8, avail_w,
                    lt_ws, lt_ws_bytes, B, fp8_fast_accum, s))
            {
                return;
            }
        }
    }

    // Fallback FP16 cuBLAS GemmEx path (tail chunks / exact / fp8-weights / add_residual)
    cublasHandle_t handle = qwen4::get_cublas(s);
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

        Q4_CUBLAS_CHECK(cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            nt, B, K,
            &alpha,
            w_f16, CUDA_R_16F, K,
            xh, CUDA_R_16F, K,
            &beta,
            y_f32 + r0, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void q4_linear_forward_pair(
    const qwen4::LinearWeight* w0, float* y0_f32,
    const qwen4::LinearWeight* w1, float* y1_f32,
    const void* x_f16, void* scratch_f16, int B, void* stream
) {
    if (B >= 3 && B <= 8 &&
        w0->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w0->cols == w1->cols && w0->cols >= 1024 && (w0->cols & 127) == 0 &&
        w0->rows >= 256 && w1->rows >= 256)
    {
        qwen4::MultiMatDesc d = {};
        d.w_data[0] = reinterpret_cast<const uint8_t*>(w0->data);
        d.w_scales[0] = w0->scales;
        d.global_scale[0] = w0->global_scale;
        d.y[0] = y0_f32;
        d.N[0] = w0->rows;
        d.gx_end[0] = (w0->rows + 63) / 64;

        d.w_data[1] = reinterpret_cast<const uint8_t*>(w1->data);
        d.w_scales[1] = w1->scales;
        d.global_scale[1] = w1->global_scale;
        d.y[1] = y1_f32;
        d.N[1] = w1->rows;
        d.gx_end[1] = d.gx_end[0] + (w1->rows + 63) / 64;

        qwen4::launch_gemv_multi_b<2>(d, reinterpret_cast<const __half*>(x_f16), B, w0->cols, (cudaStream_t)stream);
        return;
    }
    // Prefill FP8 path: quantize x_f16 -> x_fp8 + row_scales ONCE and share across w0 & w1!
    if (B > 8 && scratch_f16 != nullptr) {
        qwen4::g_prefill_gemm_scratch = scratch_f16;
    }
    int use_fp8_pf = 0;
    int8_t fp8_fast_accum = 0;
    qwen4::get_prefill_fp8_flags(use_fp8_pf, fp8_fast_accum);
    const int K = w0->cols;
    if (use_fp8_pf && B >= 64 && (B & 15) == 0 &&
        w0->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->cols == K && (K & 15) == 0 &&
        (w0->rows & 15) == 0 && (w1->rows & 15) == 0 &&
        (size_t)B * K <= 16ULL * 1024 * 1024)
    {
        cudaStream_t s = (cudaStream_t)stream;
        uint8_t* sptr = reinterpret_cast<uint8_t*>(scratch_f16);
        float* row_scales = reinterpret_cast<float*>(sptr);
        size_t rs_bytes = (((size_t)B * sizeof(float)) + 255) & ~size_t(255);
        void* lt_ws = sptr + rs_bytes;
        const size_t lt_ws_bytes = 4ULL * 1024 * 1024;
        uint8_t* x_fp8 = sptr + rs_bytes + lt_ws_bytes;
        size_t x_bytes = (((size_t)B * K) + 255) & ~size_t(255);
        uint8_t* w_fp8 = x_fp8 + x_bytes;
        const size_t total_scratch = 32ULL * 1024 * 1024;
        size_t avail_w = total_scratch - (rs_bytes + lt_ws_bytes + x_bytes);
        if ((int)(avail_w / (size_t)K) >= 128) {
            qwen4::quant_x_f16_to_fp8_rowwise_k<<<B, 256, 0, s>>>(
                reinterpret_cast<const __half*>(x_f16), x_fp8, row_scales, B, K);
            bool ok0 = qwen4::linear_nvfp4_fp8_with_prequant_x(
                w0, x_fp8, row_scales, y0_f32, w_fp8, avail_w, lt_ws, lt_ws_bytes, B, fp8_fast_accum, s);
            bool ok1 = ok0 && qwen4::linear_nvfp4_fp8_with_prequant_x(
                w1, x_fp8, row_scales, y1_f32, w_fp8, avail_w, lt_ws, lt_ws_bytes, B, fp8_fast_accum, s);
            if (ok1) return;
        }
    }
    q4_linear_forward(w0, x_f16, y0_f32, scratch_f16, B, 0, stream);
    q4_linear_forward(w1, x_f16, y1_f32, scratch_f16, B, 0, stream);
}

void q4_linear_forward_triple(
    const qwen4::LinearWeight* w0, float* y0_f32,
    const qwen4::LinearWeight* w1, float* y1_f32,
    const qwen4::LinearWeight* w2, float* y2_f32,
    const void* x_f16, void* scratch_f16, int B, void* stream
) {
    if (B >= 3 && B <= 8 &&
        w0->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w2->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w0->cols == w1->cols && w0->cols == w2->cols &&
        w0->cols >= 1024 && (w0->cols & 127) == 0 &&
        w0->rows >= 256 && w1->rows >= 256 && w2->rows >= 256)
    {
        qwen4::MultiMatDesc d = {};
        d.w_data[0] = reinterpret_cast<const uint8_t*>(w0->data);
        d.w_scales[0] = w0->scales;
        d.global_scale[0] = w0->global_scale;
        d.y[0] = y0_f32;
        d.N[0] = w0->rows;
        d.gx_end[0] = (w0->rows + 63) / 64;

        d.w_data[1] = reinterpret_cast<const uint8_t*>(w1->data);
        d.w_scales[1] = w1->scales;
        d.global_scale[1] = w1->global_scale;
        d.y[1] = y1_f32;
        d.N[1] = w1->rows;
        d.gx_end[1] = d.gx_end[0] + (w1->rows + 63) / 64;

        d.w_data[2] = reinterpret_cast<const uint8_t*>(w2->data);
        d.w_scales[2] = w2->scales;
        d.global_scale[2] = w2->global_scale;
        d.y[2] = y2_f32;
        d.N[2] = w2->rows;
        d.gx_end[2] = d.gx_end[1] + (w2->rows + 63) / 64;

        qwen4::launch_gemv_multi_b<3>(d, reinterpret_cast<const __half*>(x_f16), B, w0->cols, (cudaStream_t)stream);
        return;
    }
    // Prefill FP8 path: quantize x_f16 -> x_fp8 + row_scales ONCE and share across w0, w1 & w2!
    if (B > 8 && scratch_f16 != nullptr) {
        qwen4::g_prefill_gemm_scratch = scratch_f16;
    }
    int use_fp8_pf = 0;
    int8_t fp8_fast_accum = 0;
    qwen4::get_prefill_fp8_flags(use_fp8_pf, fp8_fast_accum);
    const int K = w0->cols;
    if (use_fp8_pf && B >= 64 && (B & 15) == 0 &&
        w0->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w2->kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        w1->cols == K && w2->cols == K && (K & 15) == 0 &&
        (w0->rows & 15) == 0 && (w1->rows & 15) == 0 && (w2->rows & 15) == 0 &&
        (size_t)B * K <= 16ULL * 1024 * 1024)
    {
        cudaStream_t s = (cudaStream_t)stream;
        uint8_t* sptr = reinterpret_cast<uint8_t*>(scratch_f16);
        float* row_scales = reinterpret_cast<float*>(sptr);
        size_t rs_bytes = (((size_t)B * sizeof(float)) + 255) & ~size_t(255);
        void* lt_ws = sptr + rs_bytes;
        const size_t lt_ws_bytes = 4ULL * 1024 * 1024;
        uint8_t* x_fp8 = sptr + rs_bytes + lt_ws_bytes;
        size_t x_bytes = (((size_t)B * K) + 255) & ~size_t(255);
        uint8_t* w_fp8 = x_fp8 + x_bytes;
        const size_t total_scratch = 32ULL * 1024 * 1024;
        size_t avail_w = total_scratch - (rs_bytes + lt_ws_bytes + x_bytes);
        if ((int)(avail_w / (size_t)K) >= 128) {
            qwen4::quant_x_f16_to_fp8_rowwise_k<<<B, 256, 0, s>>>(
                reinterpret_cast<const __half*>(x_f16), x_fp8, row_scales, B, K);
            bool ok0 = qwen4::linear_nvfp4_fp8_with_prequant_x(
                w0, x_fp8, row_scales, y0_f32, w_fp8, avail_w, lt_ws, lt_ws_bytes, B, fp8_fast_accum, s);
            bool ok1 = ok0 && qwen4::linear_nvfp4_fp8_with_prequant_x(
                w1, x_fp8, row_scales, y1_f32, w_fp8, avail_w, lt_ws, lt_ws_bytes, B, fp8_fast_accum, s);
            bool ok2 = ok1 && qwen4::linear_nvfp4_fp8_with_prequant_x(
                w2, x_fp8, row_scales, y2_f32, w_fp8, avail_w, lt_ws, lt_ws_bytes, B, fp8_fast_accum, s);
            if (ok2) return;
        }
    }
    q4_linear_forward(w0, x_f16, y0_f32, scratch_f16, B, 0, stream);
    q4_linear_forward(w1, x_f16, y1_f32, scratch_f16, B, 0, stream);
    q4_linear_forward(w2, x_f16, y2_f32, scratch_f16, B, 0, stream);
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
    // For B > 8: alias [0 .. 4 MiB) of existing 32 MiB prefill gemm_scratch for BF16->FP16 cuBLAS tile (0 permanent VRAM!)
    __half* tile_f16 = reinterpret_cast<__half*>(qwen4::g_prefill_gemm_scratch);
    if (!tile_f16) {
        if (!qwen4::g_bf16_tile_f16_fallback) {
            Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_bf16_tile_f16_fallback, 4 * 1024 * 1024));
        }
        tile_f16 = qwen4::g_bf16_tile_f16_fallback;
    }
    const int tile_elems = 2 * 1024 * 1024; // 2M FP16 = 4 MiB
    int max_tile = tile_elems / K;
    if (max_tile < 1) max_tile = 1;
    if (max_tile > N) max_tile = N;
    for (int r0 = 0; r0 < N; r0 += max_tile) {
        int nt = min(max_tile, N - r0);
        size_t tot = (size_t)nt * K;
        qwen4::cvt_bf16_tile_to_f16_k<<<(int)((tot + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(w_bf16), tile_f16, nt, K, r0);
        qwen4::cublas_gemm_f16_f32(
            tile_f16, xh, y_f32 + r0, nt, B, K, N, add_residual != 0, s);
    }
}

void q4_sample_logits(
    const float* logits, const qwen4::SampleConfig* cfg_dev, int32_t* out_tokens,
    int B, int vocab_size, void* stream
) {
    if (B <= 0 || B > 8) return;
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

namespace qwen4 {

__global__ void lora_proj_a_k(
    const float* __restrict__ a_f32,   // [R, K]
    const __half* __restrict__ x_f16,  // [B, K]
    float* __restrict__ tmp_f32,       // [B, R]
    int K, int R, float scale
) {
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* a_row = a_f32 + (size_t)r * K;
    const __half* x_row = x_f16 + (size_t)b * K;

    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) {
        acc = fmaf(a_row[k], __half2float(x_row[k]), acc);
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float warp_sums[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            tmp_f32[(size_t)b * R + r] = v * scale;
        }
    }
}

__global__ void lora_proj_b_add_k(
    const float* __restrict__ b_f32,   // [N, R]
    const float* __restrict__ tmp_f32, // [B, R]
    float* __restrict__ y_f32,         // [B, N]
    int N, int R
) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;

    __shared__ float s_tmp[64];
    if (threadIdx.x < R) {
        s_tmp[threadIdx.x] = tmp_f32[(size_t)b * R + threadIdx.x];
    }
    __syncthreads();

    if (n >= N) return;
    const float* b_row = b_f32 + (size_t)n * R;
    float acc = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < R; ++r) {
        acc = fmaf(b_row[r], s_tmp[r], acc);
    }
    y_f32[(size_t)b * N + n] += acc;
}

} // namespace qwen4

extern "C" {

void q4_lora_add(
    const float* a_f32, const float* b_f32, const void* x_f16,
    float* tmp_f32, float* y_f32,
    int N, int K, int R, int B, float scale, void* stream
) {
    if (B <= 0 || R <= 0 || N <= 0 || K <= 0 || scale == 0.0f) return;
    if (R > 64 || B > 65535) {
        fprintf(stderr, "[lora] error: q4_lora_add out of range (R=%d max 64, B=%d max 65535)\n", R, B);
        return;
    }
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g_a(R, B);
    qwen4::lora_proj_a_k<<<g_a, 256, 0, s>>>(
        a_f32, reinterpret_cast<const __half*>(x_f16), tmp_f32, K, R, scale);
    dim3 g_b((N + 255) / 256, B);
    qwen4::lora_proj_b_add_k<<<g_b, 256, 0, s>>>(
        b_f32, tmp_f32, y_f32, N, R);
}

} // extern "C"
