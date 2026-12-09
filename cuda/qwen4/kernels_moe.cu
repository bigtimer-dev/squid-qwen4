#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace qwen4 {

// Defined in kernels_linear.cu
void cublas_gemm_f16_f32(
    const __half* w_f16, const __half* x_f16, float* y_f32,
    int M_rows, int N_batch, int K_cols, int ld_y, bool add_res, cudaStream_t s
);

namespace {

// Fast warp-parallel softmax + top-8 selection over pre-computed router logits [B, 256] (~1.5 us!)
__global__ void __launch_bounds__(256)
moe_softmax_topk8_k(
    const float* __restrict__ logits_in, // [B, 256]
    int32_t* __restrict__ topk_ids,      // [B, 8]
    float* __restrict__ topk_wts,        // [B, 8]
    int B
) {
    int b = blockIdx.x;
    int e = threadIdx.x; // 0..255
    if (b >= B) return;

    float acc = logits_in[(size_t)b * NUM_EXPERTS + e];
    if (!isfinite(acc)) acc = -1e30f;

    float lm = warp_max(acc);
    __shared__ float sm[8];
    __shared__ int si[8];
    int lane = e & 31, warp = e >> 5;
    if (lane == 0) sm[warp] = lm;
    __syncthreads();
    __shared__ float gmax, gsum;
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) gmax = v;
    }
    __syncthreads();

    float p = __expf(acc - gmax);
    float ls = warp_sum(p);
    if (lane == 0) sm[warp] = ls;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) gsum = (s > 0.0f && isfinite(s)) ? (1.0f / s) : (1.0f / (float)NUM_EXPERTS);
    }
    __syncthreads();

    float my_v = p * gsum;
    int my_i = e;
    __shared__ int s_ids[TOP_K];
    __shared__ float s_wts[TOP_K];
    __shared__ int s_picked;

    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        float bv = my_v;
        int bi = my_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sm[lane] : -3.0f;
            int wi = (lane < 8) ? si[lane] : NUM_EXPERTS;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_ids[k] = wi;
                s_wts[k] = wv;
                s_picked = wi;
            }
        }
        __syncthreads();
        if (e == s_picked) my_v = -2.0f;
    }

    if (e < TOP_K) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) wsum += s_wts[k];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        topk_ids[(size_t)b * TOP_K + e] = s_ids[e];
        topk_wts[(size_t)b * TOP_K + e] = s_wts[e] * inv_w;
    }
}

// Persistent device scratch for decode/verify router logits [8 * 256] (8 KiB, CUDA-Graph safe!).
// Prefill (B > 8) aliases [4 MiB .. 6 MiB) of qwen4::g_prefill_gemm_scratch (disjoint from [0 .. 4 MiB) bf16 tile).
static float* g_router_logits_dev = nullptr;
static float* g_router_logits_prefill_fallback = nullptr;

// ---- Shared Expert SwiGLU + Sigmoid Gate ----
__global__ void shared_swiglu_k(
    const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ out_f16, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out_f16[i] = f32_to_f16_safe(silu_f32(gate[i]) * up[i]);
}

__global__ void shared_gate_mul_k(
    const float* __restrict__ sgate_raw, // [B]
    float* __restrict__ y_inout,         // [B, 2048]
    int B
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HIDDEN || b >= B) return;
    float g = sigmoid_f32(sgate_raw[b]);
    y_inout[(size_t)b * HIDDEN + d] *= g;
}

// ---- NVFP4 GPU Expert Kernels (Up/Gate/SwiGLU + Down, supporting Resident + Decode Cache Banks A/B) ----

static constexpr size_t kW13CodeStride  = (size_t)(2 * INTERMEDIATE) * (HIDDEN / 2);  // 1,048,576 B
static constexpr size_t kW13ScaleStride = (size_t)(2 * INTERMEDIATE) * (HIDDEN / 16); // 131,072 B
static constexpr size_t kW2CodeStride   = (size_t)HIDDEN * (INTERMEDIATE / 2);        // 524,288 B
static constexpr size_t kW2ScaleStride  = (size_t)HIDDEN * (INTERMEDIATE / 16);       // 65,536 B

// Resolve expert pointer from either resident bank or Bank A / Bank B decode cache.
// Returns false if expert is not GPU-served (e.g. handled by CPU).
__device__ __forceinline__ bool resolve_expert_w13(
    int e, const int32_t* slot_map,
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const uint8_t*& out_w, const uint8_t*& out_s, float& out_es_g, float& out_es_u
) {
    if (!slot_map) {
        out_w = bank_w + (size_t)e * kW13CodeStride;
        out_s = bank_s + (size_t)e * kW13ScaleStride;
        out_es_g = bank_es[2 * e + 0];
        out_es_u = bank_es[2 * e + 1];
        return true;
    }
    int32_t code = slot_map[e];
    if (code < 0) return false;
    if (code & MOE_HOST_TAG) {
        int idx = code & 0xFFFF;
        out_w = bank_w + (size_t)idx * kW13CodeStride;
        out_s = bank_s + (size_t)idx * kW13ScaleStride;
        out_es_g = bank_es[2 * idx + 0];
        out_es_u = bank_es[2 * idx + 1];
        return true;
    }
    if (code & MOE_BANK2_TAG) {
        int c = code & 0xFFFF;
        out_w = cb_w + (size_t)c * kW13CodeStride;
        out_s = cb_s + (size_t)c * kW13ScaleStride;
        out_es_g = cb_es[2 * c + 0];
        out_es_u = cb_es[2 * c + 1];
        return true;
    }
    int c = code & 0xFFFF;
    out_w = ca_w + (size_t)c * kW13CodeStride;
    out_s = ca_s + (size_t)c * kW13ScaleStride;
    out_es_g = ca_es[2 * c + 0];
    out_es_u = ca_es[2 * c + 1];
    return true;
}

__device__ __forceinline__ bool resolve_expert_w2(
    int e, const int32_t* slot_map,
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const uint8_t*& out_w, const uint8_t*& out_s, float& out_es2
) {
    if (!slot_map) {
        out_w = bank_w + (size_t)e * kW2CodeStride;
        out_s = bank_s + (size_t)e * kW2ScaleStride;
        out_es2 = bank_es[e];
        return true;
    }
    int32_t code = slot_map[e];
    if (code < 0) return false;
    if (code & MOE_HOST_TAG) {
        int idx = code & 0xFFFF;
        out_w = bank_w + (size_t)idx * kW2CodeStride;
        out_s = bank_s + (size_t)idx * kW2ScaleStride;
        out_es2 = bank_es[idx];
        return true;
    }
    if (code & MOE_BANK2_TAG) {
        int c = code & 0xFFFF;
        out_w = cb_w + (size_t)c * kW2CodeStride;
        out_s = cb_s + (size_t)c * kW2ScaleStride;
        out_es2 = cb_es[c];
        return true;
    }
    int c = code & 0xFFFF;
    out_w = ca_w + (size_t)c * kW2CodeStride;
    out_s = ca_s + (size_t)c * kW2ScaleStride;
    out_es2 = ca_es[c];
    return true;
}

// Fused NVFP4 Gate + Up + SwiGLU kernel:
// Grid: (INTERMEDIATE / 4 = 128, TOP_K * B), Block: 128 threads (4 warps -> 4 intermediate rows/CTA)
__global__ void __launch_bounds__(128)
moe_nvfp4_up_swiglu_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ act_f32_out, // [B, TOP_K, INTERMEDIATE] full FP32 SwiGLU!
    int B
) {
    int slot_b = blockIdx.y;
    int b = slot_b / TOP_K;
    if (b >= B) return;

    int e = topk_ids[slot_b];
    const uint8_t *ew, *es;
    float es_g, es_u;
    if (!resolve_expert_w13(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                            ew, es, es_g, es_u)) {
        return;
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= INTERMEDIATE) return;

    const __half* xh = x_f16 + (size_t)b * HIDDEN;
    const uint2* wg_row = reinterpret_cast<const uint2*>(ew + (size_t)r * (HIDDEN / 2));
    const uint8_t* sg_row = es + (size_t)r * (HIDDEN / 16);
    const uint2* wu_row = reinterpret_cast<const uint2*>(ew + (size_t)(r + INTERMEDIATE) * (HIDDEN / 2));
    const uint8_t* su_row = es + (size_t)(r + INTERMEDIATE) * (HIDDEN / 16);

    float acc_g = 0.0f, acc_u = 0.0f;
    // HIDDEN/16 = 128 blocks -> 4 iterations per lane!
    for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xh + (blk << 4));
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);

        // Gate
        {
            uint2 w8 = __ldg(wg_row + blk);
            float sc = cvt_e4m3_to_float(__ldg(sg_row + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            acc_g = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, acc_g);
        }
        // Up
        {
            uint2 w8 = __ldg(wu_row + blk);
            float sc = cvt_e4m3_to_float(__ldg(su_row + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            acc_u = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, acc_u);
        }
    }

    float g = warp_sum(acc_g) * es_g;
    float u = warp_sum(acc_u) * es_u;
    if (lane == 0) {
        act_f32_out[(size_t)slot_b * INTERMEDIATE + r] = silu_f32(g) * u;
    }
}

// Fused NVFP4 Down + Routing-Weighted Sum across all TOP_K slots (no atomics needed!):
// Grid: (HIDDEN / 4 = 512, B), Block: 128 threads (4 warps -> 4 output rows/CTA)
// Each warp loops over the 8 slots for its row and sums all GPU-served slots directly into y_out!
__global__ void __launch_bounds__(128)
moe_nvfp4_down_reduce_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const float* __restrict__ act_f32,   // [B, TOP_K, INTERMEDIATE] full FP32 SwiGLU!
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ y_out,           // [B, HIDDEN]
    int B,
    int add_to_out
) {
    int b = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (b >= B || row >= HIDDEN) return;

    float total = 0.0f;
    // INTERMEDIATE / 16 = 32 blocks -> EXACTLY 1 block per lane!! ZERO loop overhead!
    for (int slot = 0; slot < TOP_K; ++slot) {
        int slot_b = b * TOP_K + slot;
        int e = topk_ids[slot_b];
        const uint8_t *ew, *es;
        float es2;
        if (!resolve_expert_w2(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                               ew, es, es2)) {
            continue;
        }
        const uint2* w_row = reinterpret_cast<const uint2*>(ew + (size_t)row * (INTERMEDIATE / 2));
        const uint8_t* s_row = es + (size_t)row * (INTERMEDIATE / 16);
        uint2 w8 = __ldg(w_row + lane);
        float sc = cvt_e4m3_to_float(__ldg(s_row + lane));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        const float* af = act_f32 + (size_t)slot_b * INTERMEDIATE + (lane << 4);
        float dot = warp_sum(dot_half2x8_f32_f32(wh, af) * sc);
        total = fmaf(dot, topk_wts[slot_b] * es2, total);
    }

    if (lane == 0) {
        if (add_to_out) y_out[(size_t)b * HIDDEN + row] += total;
        else            y_out[(size_t)b * HIDDEN + row] = total;
    }
}

// ---- Deduplicated Multi-Token GPU NVFP4 MoE (B = 2..8, CUDA-Graph safe!) ----
// Groups up to B*TOP_K <= 64 GPU-resident routing entries by unique expert ID so each
// hot VRAM expert's w13 (1.125 MiB) and w2 (0.5625 MiB) is read ONCE instead of up to 8x!
struct GpuMoeDedup {
    int32_t num_unique;
    int32_t expert_id[64];
    int32_t count[64];
    uint8_t tok[64][8];
    uint8_t slot_b[64][8];
    float   wt[64][8];
};

static GpuMoeDedup* g_gpu_moe_dedup = nullptr;

__global__ void __launch_bounds__(64)
moe_gpu_dedup_k(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const int32_t* __restrict__ slot_map,
    GpuMoeDedup* __restrict__ dedup,
    int B
) {
    __shared__ int8_t e2u[NUM_EXPERTS];
    for (int i = threadIdx.x; i < NUM_EXPERTS; i += 64) e2u[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nu = 0;
        const int total = B * TOP_K;
        for (int sb = 0; sb < total; ++sb) {
            const int e = topk_ids[sb];
            if (e < 0 || e >= NUM_EXPERTS) continue;
            if (slot_map && slot_map[e] < 0) continue;
            int u = (int)e2u[e];
            if (u < 0) {
                u = nu++;
                e2u[e] = (int8_t)u;
                dedup->expert_id[u] = e;
                dedup->count[u] = 0;
            }
            const int m = dedup->count[u];
            if (m < 8) {
                dedup->tok[u][m] = (uint8_t)(sb >> 3);
                dedup->slot_b[u][m] = (uint8_t)sb;
                dedup->wt[u][m] = topk_wts[sb];
                dedup->count[u] = m + 1;
            }
        }
        dedup->num_unique = nu;
    }
}

__global__ void __launch_bounds__(128)
moe_nvfp4_up_swiglu_dedup_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const __half* __restrict__ x_f16,
    const GpuMoeDedup* __restrict__ dedup,
    float* __restrict__ act_f32_out
) {
    const int u = blockIdx.y;
    if (u >= dedup->num_unique) return;

    const int e = dedup->expert_id[u];
    const int m = dedup->count[u];
    const uint8_t *ew, *es;
    float es_g, es_u;
    if (!resolve_expert_w13(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                            ew, es, es_g, es_u)) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= INTERMEDIATE) return;

    const uint2* wg_row = reinterpret_cast<const uint2*>(ew + (size_t)r * (HIDDEN / 2));
    const uint8_t* sg_row = es + (size_t)r * (HIDDEN / 16);
    const uint2* wu_row = reinterpret_cast<const uint2*>(ew + (size_t)(r + INTERMEDIATE) * (HIDDEN / 2));
    const uint8_t* su_row = es + (size_t)(r + INTERMEDIATE) * (HIDDEN / 16);

    // Zero-spill fast paths for m == 1 and m == 2 (most common cases!)
    if (m == 1) {
        const int tok0 = dedup->tok[u][0];
        const int sb0 = dedup->slot_b[u][0];
        const __half* xh0 = x_f16 + (size_t)tok0 * HIDDEN;
        float ag0 = 0.0f, au0 = 0.0f;
        for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xh0 + (blk << 4));
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            {
                uint2 w8 = __ldg(wg_row + blk);
                float sc = cvt_e4m3_to_float(__ldg(sg_row + blk));
                __half2 wh[8];
                cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
                cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
                ag0 = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, ag0);
            }
            {
                uint2 w8 = __ldg(wu_row + blk);
                float sc = cvt_e4m3_to_float(__ldg(su_row + blk));
                __half2 wh[8];
                cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
                cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
                au0 = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, au0);
            }
        }
        float g = warp_sum(ag0) * es_g;
        float uv = warp_sum(au0) * es_u;
        if (lane == 0) act_f32_out[(size_t)sb0 * INTERMEDIATE + r] = silu_f32(g) * uv;
        return;
    }

    if (m == 2) {
        const __half* xh0 = x_f16 + (size_t)dedup->tok[u][0] * HIDDEN;
        const __half* xh1 = x_f16 + (size_t)dedup->tok[u][1] * HIDDEN;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
            const int koff = blk << 4;
            uint4 x0a = __ldg(reinterpret_cast<const uint4*>(xh0 + koff));
            uint4 x0b = __ldg(reinterpret_cast<const uint4*>(xh0 + koff) + 1);
            uint4 x1a = __ldg(reinterpret_cast<const uint4*>(xh1 + koff));
            uint4 x1b = __ldg(reinterpret_cast<const uint4*>(xh1 + koff) + 1);
            const __half2* b0a = reinterpret_cast<const __half2*>(&x0a);
            const __half2* b0b = reinterpret_cast<const __half2*>(&x0b);
            const __half2* b1a = reinterpret_cast<const __half2*>(&x1a);
            const __half2* b1b = reinterpret_cast<const __half2*>(&x1b);
            {
                uint2 w8 = __ldg(wg_row + blk);
                float sc = cvt_e4m3_to_float(__ldg(sg_row + blk));
                __half2 wh[8];
                cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
                cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
                ag0 = fmaf(dot_half2x8_hfma2(wh, b0a, b0b), sc, ag0);
                ag1 = fmaf(dot_half2x8_hfma2(wh, b1a, b1b), sc, ag1);
            }
            {
                uint2 w8 = __ldg(wu_row + blk);
                float sc = cvt_e4m3_to_float(__ldg(su_row + blk));
                __half2 wh[8];
                cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
                cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
                au0 = fmaf(dot_half2x8_hfma2(wh, b0a, b0b), sc, au0);
                au1 = fmaf(dot_half2x8_hfma2(wh, b1a, b1b), sc, au1);
            }
        }
        float g0 = warp_sum(ag0) * es_g, u0 = warp_sum(au0) * es_u;
        float g1 = warp_sum(ag1) * es_g, u1 = warp_sum(au1) * es_u;
        if (lane == 0) {
            act_f32_out[(size_t)dedup->slot_b[u][0] * INTERMEDIATE + r] = silu_f32(g0) * u0;
            act_f32_out[(size_t)dedup->slot_b[u][1] * INTERMEDIATE + r] = silu_f32(g1) * u1;
        }
        return;
    }

    // General m = 3..8 path (register-unrolled across all 8 slots to avoid local-memory indexing!)
    const int t0 = dedup->tok[u][0], t1 = dedup->tok[u][1], t2 = dedup->tok[u][2];
    const int t3 = (m > 3) ? dedup->tok[u][3] : 0;
    const int t4 = (m > 4) ? dedup->tok[u][4] : 0;
    const int t5 = (m > 5) ? dedup->tok[u][5] : 0;
    const int t6 = (m > 6) ? dedup->tok[u][6] : 0;
    const int t7 = (m > 7) ? dedup->tok[u][7] : 0;
    float ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0, ag4 = 0, ag5 = 0, ag6 = 0, ag7 = 0;
    float au0 = 0, au1 = 0, au2 = 0, au3 = 0, au4 = 0, au5 = 0, au6 = 0, au7 = 0;

    auto dot_tok = [&](const __half2* wh, float sc, int tok, int koff) -> float {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_f16 + (size_t)tok * HIDDEN + koff);
        uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
        return dot_half2x8_hfma2(wh, reinterpret_cast<const __half2*>(&xv0), reinterpret_cast<const __half2*>(&xv1)) * sc;
    };

    for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
        const int koff = blk << 4;
        {
            uint2 w8 = __ldg(wg_row + blk);
            float sc = cvt_e4m3_to_float(__ldg(sg_row + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            ag0 += dot_tok(wh, sc, t0, koff);
            ag1 += dot_tok(wh, sc, t1, koff);
            ag2 += dot_tok(wh, sc, t2, koff);
            if (m > 3) ag3 += dot_tok(wh, sc, t3, koff);
            if (m > 4) ag4 += dot_tok(wh, sc, t4, koff);
            if (m > 5) ag5 += dot_tok(wh, sc, t5, koff);
            if (m > 6) ag6 += dot_tok(wh, sc, t6, koff);
            if (m > 7) ag7 += dot_tok(wh, sc, t7, koff);
        }
        {
            uint2 w8 = __ldg(wu_row + blk);
            float sc = cvt_e4m3_to_float(__ldg(su_row + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            au0 += dot_tok(wh, sc, t0, koff);
            au1 += dot_tok(wh, sc, t1, koff);
            au2 += dot_tok(wh, sc, t2, koff);
            if (m > 3) au3 += dot_tok(wh, sc, t3, koff);
            if (m > 4) au4 += dot_tok(wh, sc, t4, koff);
            if (m > 5) au5 += dot_tok(wh, sc, t5, koff);
            if (m > 6) au6 += dot_tok(wh, sc, t6, koff);
            if (m > 7) au7 += dot_tok(wh, sc, t7, koff);
        }
    }

    auto emit = [&](int idx, float ag, float au) {
        float g = warp_sum(ag) * es_g;
        float uv = warp_sum(au) * es_u;
        if (lane == 0) act_f32_out[(size_t)dedup->slot_b[u][idx] * INTERMEDIATE + r] = silu_f32(g) * uv;
    };
    emit(0, ag0, au0); emit(1, ag1, au1); emit(2, ag2, au2);
    if (m > 3) emit(3, ag3, au3);
    if (m > 4) emit(4, ag4, au4);
    if (m > 5) emit(5, ag5, au5);
    if (m > 6) emit(6, ag6, au6);
    if (m > 7) emit(7, ag7, au7);
}

__global__ void __launch_bounds__(128)
moe_nvfp4_down_dedup_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const float* __restrict__ act_f32,
    const GpuMoeDedup* __restrict__ dedup,
    float* __restrict__ y_out
) {
    const int u = blockIdx.y;
    if (u >= dedup->num_unique) return;

    const int e = dedup->expert_id[u];
    const int m = dedup->count[u];
    const uint8_t *ew, *es;
    float es2;
    if (!resolve_expert_w2(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                           ew, es, es2)) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= HIDDEN) return;

    // INTERMEDIATE / 16 = 32 blocks -> 1 block per lane, decoded ONCE for all m tokens!
    const uint2* w_row = reinterpret_cast<const uint2*>(ew + (size_t)row * (INTERMEDIATE / 2));
    const uint8_t* s_row = es + (size_t)row * (INTERMEDIATE / 16);
    uint2 w8 = __ldg(w_row + lane);
    float sc = cvt_e4m3_to_float(__ldg(s_row + lane));
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);

    for (int j = 0; j < m; ++j) {
        const int sb = dedup->slot_b[u][j];
        const int b = dedup->tok[u][j];
        const float wt = dedup->wt[u][j];
        const float* af = act_f32 + (size_t)sb * INTERMEDIATE + (lane << 4);
        float dot = warp_sum(dot_half2x8_f32_f32(wh, af) * sc);
        if (lane == 0) {
            atomicAdd(&y_out[(size_t)b * HIDDEN + row], dot * wt * es2);
        }
    }
}

// ---- Tensor Core mma.sync.m16n8k16 Deduplicated Multi-Token GPU NVFP4 MoE (B = 3..8) ----
// Sustains 147–159 GB/s flat across m = 1..8 tokens per expert, cutting B=8 gpu_shared+moe!
__global__ void __launch_bounds__(64)
moe_nvfp4_up_swiglu_tc_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const __half* __restrict__ x_f16,
    const GpuMoeDedup* __restrict__ dedup,
    float* __restrict__ act_f32_out
) {
    const int u = blockIdx.y;
    if (u >= dedup->num_unique) return;

    const int e = dedup->expert_id[u];
    const int m = dedup->count[u];
    const uint8_t *ew, *es;
    float es_g, es_u;
    if (!resolve_expert_w13(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                            ew, es, es_g, es_u)) {
        return;
    }

    __shared__ __align__(16) uint32_t smem_x[8][64];
    __shared__ __align__(16) uint32_t smem_w[2][16][17];
    __shared__ __align__(16) uint32_t smem_s[2][16][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int shift = t4 * 8;
    const int row_base = blockIdx.x * 32 + warp * 16;

    const size_t w_stride = HIDDEN / 2;
    const size_t s_stride = HIDDEN / 16;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    for (int k0 = 0; k0 < HIDDEN; k0 += 128) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 64 + tid;
            int b = idx >> 4;
            int c4 = idx & 15;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (b < m) {
                int tok = dedup->tok[u][b];
                v = __ldg(reinterpret_cast<const uint4*>(x_f16 + (size_t)tok * HIDDEN + k0 + c4 * 8));
            }
            reinterpret_cast<uint4*>(&smem_x[b][0])[c4] = v;
        }
        // Gate rows [row_base .. row_base + 15]
        {
            uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + group) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group][t4 * 4 + 0] = wv0.x;
            smem_w[warp][group][t4 * 4 + 1] = wv0.y;
            smem_w[warp][group][t4 * 4 + 2] = wv0.z;
            smem_w[warp][group][t4 * 4 + 3] = wv0.w;
            uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + group + 8) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group + 8][t4 * 4 + 0] = wv1.x;
            smem_w[warp][group + 8][t4 * 4 + 1] = wv1.y;
            smem_w[warp][group + 8][t4 * 4 + 2] = wv1.z;
            smem_w[warp][group + 8][t4 * 4 + 3] = wv1.w;
            if (lane < 16) {
                uint2 sv = __ldg(reinterpret_cast<const uint2*>(es + (size_t)(row_base + lane) * s_stride + (k0 >> 4)));
                smem_s[warp][lane][0] = sv.x;
                smem_s[warp][lane][1] = sv.y;
            }
        }
        __syncthreads();
        {
            uint32_t s0_lo = smem_s[warp][group][0],     s0_hi = smem_s[warp][group][1];
            uint32_t s1_lo = smem_s[warp][group + 8][0], s1_hi = smem_s[warp][group + 8][1];
            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0_lo = smem_w[warp][group][sb * 2 + 0],     w0_hi = smem_w[warp][group][sb * 2 + 1];
                uint32_t w1_lo = smem_w[warp][group + 8][sb * 2 + 0], w1_hi = smem_w[warp][group + 8][sb * 2 + 1];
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
                float sc0 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s0_lo : s0_hi) >> ((sb & 3) * 8)) & 0xFFu));
                float sc1 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s1_lo : s1_hi) >> ((sb & 3) * 8)) & 0xFFu));
                ag0 = fmaf(d0, sc0, ag0); ag1 = fmaf(d1, sc0, ag1);
                ag2 = fmaf(d2, sc1, ag2); ag3 = fmaf(d3, sc1, ag3);
            }
        }
        __syncwarp();
        // Up rows [row_base + INTERMEDIATE .. row_base + INTERMEDIATE + 15]
        {
            uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + INTERMEDIATE + group) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group][t4 * 4 + 0] = wv0.x;
            smem_w[warp][group][t4 * 4 + 1] = wv0.y;
            smem_w[warp][group][t4 * 4 + 2] = wv0.z;
            smem_w[warp][group][t4 * 4 + 3] = wv0.w;
            uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + INTERMEDIATE + group + 8) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group + 8][t4 * 4 + 0] = wv1.x;
            smem_w[warp][group + 8][t4 * 4 + 1] = wv1.y;
            smem_w[warp][group + 8][t4 * 4 + 2] = wv1.z;
            smem_w[warp][group + 8][t4 * 4 + 3] = wv1.w;
            if (lane < 16) {
                uint2 sv = __ldg(reinterpret_cast<const uint2*>(es + (size_t)(row_base + INTERMEDIATE + lane) * s_stride + (k0 >> 4)));
                smem_s[warp][lane][0] = sv.x;
                smem_s[warp][lane][1] = sv.y;
            }
        }
        __syncwarp();
        {
            uint32_t s0_lo = smem_s[warp][group][0],     s0_hi = smem_s[warp][group][1];
            uint32_t s1_lo = smem_s[warp][group + 8][0], s1_hi = smem_s[warp][group + 8][1];
            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0_lo = smem_w[warp][group][sb * 2 + 0],     w0_hi = smem_w[warp][group][sb * 2 + 1];
                uint32_t w1_lo = smem_w[warp][group + 8][sb * 2 + 0], w1_hi = smem_w[warp][group + 8][sb * 2 + 1];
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
                float sc0 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s0_lo : s0_hi) >> ((sb & 3) * 8)) & 0xFFu));
                float sc1 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s1_lo : s1_hi) >> ((sb & 3) * 8)) & 0xFFu));
                au0 = fmaf(d0, sc0, au0); au1 = fmaf(d1, sc0, au1);
                au2 = fmaf(d2, sc1, au2); au3 = fmaf(d3, sc1, au3);
            }
        }
        __syncthreads();
    }

    const int r0 = row_base + group;
    const int r1 = r0 + 8;
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if (b0 < m) {
        const int sb0 = dedup->slot_b[u][b0];
        act_f32_out[(size_t)sb0 * INTERMEDIATE + r0] = silu_f32(ag0 * es_g) * (au0 * es_u);
        act_f32_out[(size_t)sb0 * INTERMEDIATE + r1] = silu_f32(ag2 * es_g) * (au2 * es_u);
    }
    if (b1 < m) {
        const int sb1 = dedup->slot_b[u][b1];
        act_f32_out[(size_t)sb1 * INTERMEDIATE + r0] = silu_f32(ag1 * es_g) * (au1 * es_u);
        act_f32_out[(size_t)sb1 * INTERMEDIATE + r1] = silu_f32(ag3 * es_g) * (au3 * es_u);
    }
}

__global__ void __launch_bounds__(128)
moe_nvfp4_down_tc_k(
    const uint8_t* bank_w, const uint8_t* bank_s, const float* bank_es,
    const uint8_t* ca_w, const uint8_t* ca_s, const float* ca_es,
    const uint8_t* cb_w, const uint8_t* cb_s, const float* cb_es,
    const int32_t* slot_map,
    const float* __restrict__ act_f32,
    const GpuMoeDedup* __restrict__ dedup,
    float* __restrict__ y_out
) {
    const int u = blockIdx.y;
    if (u >= dedup->num_unique) return;

    const int e = dedup->expert_id[u];
    const int m = dedup->count[u];
    const uint8_t *ew, *es;
    float es2;
    if (!resolve_expert_w2(e, slot_map, bank_w, bank_s, bank_es, ca_w, ca_s, ca_es, cb_w, cb_s, cb_es,
                           ew, es, es2)) {
        return;
    }

    __shared__ __align__(16) uint32_t smem_x[8][64];
    __shared__ __align__(16) uint32_t smem_w[4][16][17];
    __shared__ __align__(16) uint32_t smem_s[4][16][2];
    __shared__ float smem_scale[8];
    __shared__ float smem_inv[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int shift = t4 * 8;
    const int row_base = blockIdx.x * 64 + warp * 16;

    // Dynamic per-token FP32 -> FP16 range scaling (preserves full FP32 SwiGLU dynamic range with 0 overflow!)
    {
        int b = tid >> 4;
        int sub = tid & 15;
        float mx = 0.0f;
        if (b < m) {
            const int sb = dedup->slot_b[u][b];
            const float* af = act_f32 + (size_t)sb * INTERMEDIATE;
            #pragma unroll
            for (int k = sub * 4; k < INTERMEDIATE; k += 64) {
                float4 v = __ldg(reinterpret_cast<const float4*>(af + k));
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (sub == 0) {
            if (mx > 1e-12f) {
                smem_scale[b] = (mx * (1.0f / 1024.0f)) * dedup->wt[u][b] * es2;
                smem_inv[b] = 1024.0f / mx;
            } else {
                smem_scale[b] = 0.0f;
                smem_inv[b] = 0.0f;
            }
        }
    }
    __syncthreads();

    const size_t w_stride = INTERMEDIATE / 2;
    const size_t s_stride = INTERMEDIATE / 16;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int k0 = 0; k0 < INTERMEDIATE; k0 += 128) {
        {
            int b = tid >> 4;
            int c4 = tid & 15;
            uint4 pv = make_uint4(0, 0, 0, 0);
            if (b < m) {
                const int sb = dedup->slot_b[u][b];
                const float inv = smem_inv[b];
                const float* af = act_f32 + (size_t)sb * INTERMEDIATE + k0 + c4 * 8;
                float4 f0 = __ldg(reinterpret_cast<const float4*>(af));
                float4 f1 = __ldg(reinterpret_cast<const float4*>(af + 4));
                __half2 h0 = __floats2half2_rn(f0.x * inv, f0.y * inv);
                __half2 h1 = __floats2half2_rn(f0.z * inv, f0.w * inv);
                __half2 h2 = __floats2half2_rn(f1.x * inv, f1.y * inv);
                __half2 h3 = __floats2half2_rn(f1.z * inv, f1.w * inv);
                pv.x = *reinterpret_cast<uint32_t*>(&h0);
                pv.y = *reinterpret_cast<uint32_t*>(&h1);
                pv.z = *reinterpret_cast<uint32_t*>(&h2);
                pv.w = *reinterpret_cast<uint32_t*>(&h3);
            }
            reinterpret_cast<uint4*>(&smem_x[b][0])[c4] = pv;
        }
        {
            uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + group) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group][t4 * 4 + 0] = wv0.x;
            smem_w[warp][group][t4 * 4 + 1] = wv0.y;
            smem_w[warp][group][t4 * 4 + 2] = wv0.z;
            smem_w[warp][group][t4 * 4 + 3] = wv0.w;
            uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(ew + (size_t)(row_base + group + 8) * w_stride + (k0 >> 1) + t4 * 16));
            smem_w[warp][group + 8][t4 * 4 + 0] = wv1.x;
            smem_w[warp][group + 8][t4 * 4 + 1] = wv1.y;
            smem_w[warp][group + 8][t4 * 4 + 2] = wv1.z;
            smem_w[warp][group + 8][t4 * 4 + 3] = wv1.w;
            if (lane < 16) {
                uint2 sv = __ldg(reinterpret_cast<const uint2*>(es + (size_t)(row_base + lane) * s_stride + (k0 >> 4)));
                smem_s[warp][lane][0] = sv.x;
                smem_s[warp][lane][1] = sv.y;
            }
        }
        __syncthreads();

        uint32_t s0_lo = smem_s[warp][group][0],     s0_hi = smem_s[warp][group][1];
        uint32_t s1_lo = smem_s[warp][group + 8][0], s1_hi = smem_s[warp][group + 8][1];
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t w0_lo = smem_w[warp][group][sb * 2 + 0],     w0_hi = smem_w[warp][group][sb * 2 + 1];
            uint32_t w1_lo = smem_w[warp][group + 8][sb * 2 + 0], w1_hi = smem_w[warp][group + 8][sb * 2 + 1];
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
            float sc0 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s0_lo : s0_hi) >> ((sb & 3) * 8)) & 0xFFu));
            float sc1 = cvt_e4m3_to_float((uint8_t)(((sb < 4 ? s1_lo : s1_hi) >> ((sb & 3) * 8)) & 0xFFu));
            acc0 = fmaf(d0, sc0, acc0); acc1 = fmaf(d1, sc0, acc1);
            acc2 = fmaf(d2, sc1, acc2); acc3 = fmaf(d3, sc1, acc3);
        }
        __syncthreads();
    }

    const int r0 = row_base + group;
    const int r1 = r0 + 8;
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if (b0 < m) {
        const int tok0 = dedup->tok[u][b0];
        const float sc0 = smem_scale[b0];
        atomicAdd(&y_out[(size_t)tok0 * HIDDEN + r0], acc0 * sc0);
        atomicAdd(&y_out[(size_t)tok0 * HIDDEN + r1], acc2 * sc0);
    }
    if (b1 < m) {
        const int tok1 = dedup->tok[u][b1];
        const float sc1 = smem_scale[b1];
        atomicAdd(&y_out[(size_t)tok1 * HIDDEN + r0], acc1 * sc1);
        atomicAdd(&y_out[(size_t)tok1 * HIDDEN + r1], acc3 * sc1);
    }
}

// ---- GPU <-> CPU MoE Mapped Pinned Exchange (runs inside CUDA Graphs!) ----

__device__ __forceinline__ uint64_t global_timer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void __launch_bounds__(256)
moe_cpu_post_k(
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const int32_t* __restrict__ slot_map, // nullable
    Q4CpuMoeShared* sh,
    uint32_t* seq_ctr, // [2]: seq_ctr[0] = monotonic seq, seq_ctr[1] = active flag (0 => skip wait!)
    uint32_t* live_counts, // nullable [256] per-layer routing counter for dynamic Bank-A
    int layer,
    int B
) {
    const int tid = threadIdx.x;
    if (B == 1) {
        __shared__ uint32_t s_mask;
        if (tid < 32) {
            uint32_t bit = 0u;
            if (tid < TOP_K) {
                const int e = topk_ids[tid];
                if (e >= 0 && e < NUM_EXPERTS) {
                    if (live_counts) atomicAdd(&live_counts[e], 1u);
                    if (!slot_map || slot_map[e] < 0) bit = (1u << tid);
                }
            }
            // Reduce 8 lanes (0..7) with full warp 0 converged
            bit |= __shfl_xor_sync(0xffffffffu, bit, 4);
            bit |= __shfl_xor_sync(0xffffffffu, bit, 2);
            bit |= __shfl_xor_sync(0xffffffffu, bit, 1);
            if (tid == 0) {
                s_mask = bit;
                if (bit == 0) seq_ctr[1] = 0;
            }
        }
        __syncthreads();
        const uint32_t mask = s_mask;
        if (mask == 0) return;

        const uint4* xs = reinterpret_cast<const uint4*>(x_f16);
        uint4* xd = reinterpret_cast<uint4*>(sh->x);
        for (int i = tid; i < HIDDEN / 8; i += 256) xd[i] = xs[i];
        if (tid < TOP_K) {
            sh->ids[tid] = topk_ids[tid];
            sh->wts[tid] = topk_wts[tid];
        }
        __syncthreads();
        if (tid == 0) {
            sh->layer = (uint32_t)layer;
            sh->mode = Q4_CPU_MOE_MODE_FULL;
            sh->slot_mask = mask;
            const uint32_t next_s = seq_ctr[0] + 1;
            seq_ctr[0] = next_s;
            seq_ctr[1] = 1;
            __threadfence_system();
            st_release_sys_u32(&sh->req_seq, next_s);
        }
    } else {
        __shared__ uint32_t s_mt_mask[Q4_CPU_MOE_MT_MAX];
        __shared__ uint32_t s_any;
        const int total_pairs = B * TOP_K;
        if (tid < 64) {
            uint32_t bit = 0u;
            if (tid < total_pairs) {
                const int e = topk_ids[tid];
                const int s = tid & 7;
                if (e >= 0 && e < NUM_EXPERTS) {
                    if (live_counts) atomicAdd(&live_counts[e], 1u);
                    if (!slot_map || slot_map[e] < 0) bit = (1u << s);
                }
            }
            // Reduce 8 lanes per token t = tid >> 3
            bit |= __shfl_xor_sync(0xffffffffu, bit, 4);
            bit |= __shfl_xor_sync(0xffffffffu, bit, 2);
            bit |= __shfl_xor_sync(0xffffffffu, bit, 1);
            if ((tid & 7) == 0 && (tid >> 3) < B) {
                const int t = tid >> 3;
                s_mt_mask[t] = bit;
                sh->mt_mask[t] = bit;
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t any = 0u;
            for (int t = 0; t < B; ++t) any |= s_mt_mask[t];
            s_any = any;
            if (any == 0) seq_ctr[1] = 0;
        }
        __syncthreads();
        if (s_any == 0) return;

        // Write ids/wts in parallel across all B*TOP_K pairs (only for tokens with CPU misses)
        if (tid < total_pairs) {
            const int t = tid >> 3;
            const int s = tid & 7;
            if (s_mt_mask[t] != 0u) {
                sh->mt_ids[t][s] = topk_ids[tid];
                sh->mt_wts[t][s] = topk_wts[tid];
            }
        }
        // Copy x_f16 ONLY for tokens that actually have uncached CPU experts!
        for (int t = 0; t < B; ++t) {
            if (s_mt_mask[t] == 0u) continue;
            const uint4* xs = reinterpret_cast<const uint4*>(x_f16 + (size_t)t * HIDDEN);
            uint4* xd = reinterpret_cast<uint4*>(sh->mt_x[t]);
            for (int i = tid; i < HIDDEN / 8; i += 256) xd[i] = xs[i];
        }
        __syncthreads();
        if (tid == 0) {
            sh->layer = (uint32_t)layer;
            sh->mode = Q4_CPU_MOE_MODE_MULTI;
            sh->n_tok = (uint32_t)B;
            const uint32_t next_s = seq_ctr[0] + 1;
            seq_ctr[0] = next_s;
            seq_ctr[1] = 1;
            __threadfence_system();
            st_release_sys_u32(&sh->req_seq, next_s);
        }
    }
}

__global__ void __launch_bounds__(256)
moe_cpu_wait_add_k(
    Q4CpuMoeShared* sh,
    const uint32_t* seq_ctr,
    float* __restrict__ y_inout,
    int32_t* err,
    int B
) {
    if (seq_ctr[1] == 0) return;
    const int tid = threadIdx.x;
    __shared__ int s_timed_out;
    if (tid == 0) {
        s_timed_out = 0;
        const uint32_t want = seq_ctr[0];
        const uint64_t t0 = global_timer_ns();
        while (ld_acquire_sys_u32(&sh->resp_seq) != want) {
            if (global_timer_ns() - t0 > 15ull * 1000000000ull) {
                if (err) atomicExch(err, 1);
                s_timed_out = 1;
                break;
            }
        }
    }
    __syncthreads();
    if (s_timed_out) return;

    if (B == 1) {
        const float4* ys = reinterpret_cast<const float4*>(sh->y);
        float4* yd = reinterpret_cast<float4*>(y_inout);
        for (int i = tid; i < HIDDEN / 4; i += 256) {
            float4 a = __ldcv(ys + i);
            float4 b = yd[i];
            yd[i] = make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
        }
    } else {
        for (int t = 0; t < B; ++t) {
            if (sh->mt_mask[t] == 0) continue;
            const float4* ys = reinterpret_cast<const float4*>(sh->mt_y[t]);
            float4* yd = reinterpret_cast<float4*>(y_inout + (size_t)t * HIDDEN);
            for (int i = tid; i < HIDDEN / 4; i += 256) {
                float4 a = __ldcv(ys + i);
                float4 b = yd[i];
                yd[i] = make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
            }
        }
    }
}

// ---- Staged Prefill Expert Kernel (8 tokens per weight load -> 8x less VRAM traffic!) ----
static constexpr int PREFILL_TOK_TILE = 8;

__global__ void __launch_bounds__(128)
moe_single_expert_up_k(
    const uint8_t* __restrict__ w13_c, const uint8_t* __restrict__ w13_s,
    float es_g, float es_u,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ tok_list, // [n_tok_e]
    int n_tok_e,
    float* __restrict__ act_out          // [n_tok_e, INTERMEDIATE] full FP32 SwiGLU!
) {
    int t_base = blockIdx.y * PREFILL_TOK_TILE;
    int t_cnt = min(PREFILL_TOK_TILE, n_tok_e - t_base);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (t_cnt <= 0 || r >= INTERMEDIATE) return;

    int toks[PREFILL_TOK_TILE];
    #pragma unroll
    for (int i = 0; i < PREFILL_TOK_TILE; ++i) {
        toks[i] = (i < t_cnt) ? tok_list[t_base + i] : tok_list[t_base];
    }

    const uint2* wg_row = reinterpret_cast<const uint2*>(w13_c + (size_t)r * (HIDDEN / 2));
    const uint8_t* sg_row = w13_s + (size_t)r * (HIDDEN / 16);
    const uint2* wu_row = reinterpret_cast<const uint2*>(w13_c + (size_t)(r + INTERMEDIATE) * (HIDDEN / 2));
    const uint8_t* su_row = w13_s + (size_t)(r + INTERMEDIATE) * (HIDDEN / 16);

    float acc_g[PREFILL_TOK_TILE], acc_u[PREFILL_TOK_TILE];
    #pragma unroll
    for (int i = 0; i < PREFILL_TOK_TILE; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (int blk = lane; blk < HIDDEN / 16; blk += 32) {
        // Load & decode gate weights ONCE for all 8 tokens!
        uint2 wg8 = __ldg(wg_row + blk);
        float scg = cvt_e4m3_to_float(__ldg(sg_row + blk));
        __half2 whg[8];
        cvt_e2m1x8_to_half2x4(wg8.x, whg[0], whg[1], whg[2], whg[3]);
        cvt_e2m1x8_to_half2x4(wg8.y, whg[4], whg[5], whg[6], whg[7]);

        // Load & decode up weights ONCE for all 8 tokens!
        uint2 wu8 = __ldg(wu_row + blk);
        float scu = cvt_e4m3_to_float(__ldg(su_row + blk));
        __half2 whu[8];
        cvt_e2m1x8_to_half2x4(wu8.x, whu[0], whu[1], whu[2], whu[3]);
        cvt_e2m1x8_to_half2x4(wu8.y, whu[4], whu[5], whu[6], whu[7]);

        int koff = blk << 4;
        #pragma unroll
        for (int i = 0; i < PREFILL_TOK_TILE; ++i) {
            if (i >= t_cnt) break;
            const uint4* x4 = reinterpret_cast<const uint4*>(x_f16 + (size_t)toks[i] * HIDDEN + koff);
            uint4 xv0 = __ldg(x4), xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            acc_g[i] = fmaf(dot_half2x8_f32(whg, xb0, xb1), scg, acc_g[i]);
            acc_u[i] = fmaf(dot_half2x8_f32(whu, xb0, xb1), scu, acc_u[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < PREFILL_TOK_TILE; ++i) {
        if (i >= t_cnt) break;
        float g = warp_sum(acc_g[i]) * es_g;
        float u = warp_sum(acc_u[i]) * es_u;
        if (lane == 0) act_out[(size_t)(t_base + i) * INTERMEDIATE + r] = silu_f32(g) * u;
    }
}

__global__ void __launch_bounds__(128)
moe_single_expert_down_add_k(
    const uint8_t* __restrict__ w2_c, const uint8_t* __restrict__ w2_s, float es2,
    const float* __restrict__ act_in,
    const int32_t* __restrict__ tok_list,
    const float* __restrict__ wt_list,
    int n_tok_e,
    float* __restrict__ y_out
) {
    int t_base = blockIdx.y * PREFILL_TOK_TILE;
    int t_cnt = min(PREFILL_TOK_TILE, n_tok_e - t_base);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (t_cnt <= 0 || row >= HIDDEN) return;

    // Load & decode down weight block ONCE for all 8 tokens! (INTERMEDIATE/16 == 32 -> 1 block/lane!)
    const uint2* w_row = reinterpret_cast<const uint2*>(w2_c + (size_t)row * (INTERMEDIATE / 2));
    const uint8_t* s_row = w2_s + (size_t)row * (INTERMEDIATE / 16);
    uint2 w8 = __ldg(w_row + lane);
    float sc = cvt_e4m3_to_float(__ldg(s_row + lane));
    __half2 wh[8];
    cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
    cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);

    #pragma unroll
    for (int i = 0; i < PREFILL_TOK_TILE; ++i) {
        if (i >= t_cnt) break;
        const float* af = act_in + (size_t)(t_base + i) * INTERMEDIATE + (lane << 4);
        float dot = warp_sum(dot_half2x8_f32_f32(wh, af) * sc);
        if (lane == 0) {
            int b = tok_list[t_base + i];
            y_out[(size_t)b * HIDDEN + row] += dot * wt_list[t_base + i] * es2;
        }
    }
}

// ---- Direct-NVFP4 Fused Tensor Core Prefill MoE Kernels (ZERO d_w_f16 materialization!) ----
// Eliminates ~12 MiB/expert FP16 weight write+read traffic (8.5x less GDDR6 BW) and fuses:
//   1) W13: x_f16[tok_list] gather + gate/up NVFP4 MMA (FP32 accum & E4M3 block scale) + SwiGLU -> act_f32
//   2) DynScale: L2-resident act_f32 -> overflow-free act_f16 + act_scale
//   3) W2: act_f16 + down NVFP4 MMA (FP32 accum & E4M3 block scale) + weighted scatter-add -> y_out_f32
// Templated over (N_WARPS, K_WARPS) with N_WARPS * K_WARPS == 4 so ALL 128 threads stay 100% active
// across cnt=1..8 (<1,4>), cnt=9..16 (<2,2>), and cnt>=17 (<4,1>).

template <int N_WARPS, int K_WARPS>
__global__ void __launch_bounds__(128)
moe_prefill_w13_nvfp4_tc_k(
    const uint8_t* __restrict__ w13_c,
    const uint8_t* __restrict__ w13_s,
    float es_g, float es_u,
    const __half* __restrict__ x_f16,     // [B, HIDDEN]
    const int32_t* __restrict__ tok_list, // [cnt]
    int cnt,
    float* __restrict__ act_f32           // [cnt, INTERMEDIATE]
) {
    static_assert(N_WARPS * K_WARPS == 4, "128 threads = 4 warps");
    constexpr int TN = N_WARPS * 8;
    constexpr int K_STEP = K_WARPS * 128;

    __shared__ __align__(16) uint32_t smem_x[2][4][8][64];          // 16 KiB (XOR-swizzled -> 0 bank conflicts!)
    __shared__ __align__(16) uint32_t smem_w[2][K_WARPS][32][20];   // 5..20 KiB (rows 0..15=gate, 16..31=up)
    __shared__ __align__(16) uint32_t smem_s[2][K_WARPS][32][2];    // 0.5..2 KiB
    __shared__ int32_t s_tok[N_WARPS][8];

    const int row_base = blockIdx.x * 16; // 0, 16, ..., 496 (INTERMEDIATE = 512)
    const int t_base = blockIdx.y * TN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = warp % N_WARPS;
    const int kw = warp / N_WARPS;
    const int group = lane >> 2;  // 0..7
    const int t4 = lane & 3;      // 0..3
    const int shift = t4 * 8;

    if (tid < TN) {
        int ti = t_base + tid;
        s_tok[tid >> 3][tid & 7] = (ti < cnt) ? tok_list[ti] : -1;
    }
    __syncthreads();

    const int local_t = nw * 32 + lane;
    constexpr int local_stride = N_WARPS * 32;
    constexpr size_t W_STRIDE = HIDDEN >> 1;  // 1024 B/row
    constexpr size_t S_STRIDE = HIDDEN >> 4;  // 128 B/row

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + kw * 128;
        // Each warp loads its own 8 tokens x 128 halfs into smem_x[st][warp] with XOR swizzle
        #pragma unroll
        for (int idx = lane; idx < 128; idx += 32) {
            const int xb = idx >> 4;
            const int xc4 = idx & 15;
            const int tok = s_tok[nw][xb];
            const bool px = (tok >= 0);
            cp_async_16(
                &smem_x[st][warp][xb][(xc4 ^ xb) * 4],
                px ? (x_f16 + (size_t)tok * HIDDEN + k0 + xc4 * 8) : x_f16,
                px
            );
        }
        // All N_WARPS warps sharing kw cooperatively load 16 gate + 16 up rows
        #pragma unroll
        for (int idx = local_t; idx < 128; idx += local_stride) {
            const int r = idx >> 2;   // 0..31 (0..15=gate, 16..31=up)
            const int c = idx & 3;    // 0..3
            const int g_row = (r < 16) ? (row_base + r) : (INTERMEDIATE + row_base + (r - 16));
            cp_async_16(
                &smem_w[st][kw][r][c * 4],
                w13_c + (size_t)g_row * W_STRIDE + (k0 >> 1) + c * 16,
                true
            );
        }
        #pragma unroll
        for (int r = local_t; r < 32; r += local_stride) {
            const int g_row = (r < 16) ? (row_base + r) : (INTERMEDIATE + row_base + (r - 16));
            cp_async_8(
                &smem_s[st][kw][r][0],
                w13_s + (size_t)g_row * S_STRIDE + (k0 >> 4),
                true
            );
        }
        cp_async_commit();
    };

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    issue_tile(0, 0);
    int st = 0;
    for (int k_base = 0; k_base < HIDDEN; k_base += K_STEP) {
        const int next_k = k_base + K_STEP;
        if (next_k < HIDDEN) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* wg0_p = &smem_w[st][kw][group][0];
        const uint32_t* wg1_p = &smem_w[st][kw][group + 8][0];
        const uint32_t* wu0_p = &smem_w[st][kw][16 + group][0];
        const uint32_t* wu1_p = &smem_w[st][kw][24 + group][0];

        uint2 sg0 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][group][0]);
        uint2 sg1 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][group + 8][0]);
        uint2 su0 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][16 + group][0]);
        uint2 su1 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][24 + group][0]);

        float2 scg0_p = make_float2(0.0f, 0.0f), scg1_p = make_float2(0.0f, 0.0f);
        float2 scu0_p = make_float2(0.0f, 0.0f), scu1_p = make_float2(0.0f, 0.0f);

        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            if ((sb & 1) == 0) {
                const int sh = (sb & 2) * 8;
                uint16_t pg0 = (uint16_t)(((sb < 4 ? sg0.x : sg0.y) >> sh) & 0xFFFFu);
                uint16_t pg1 = (uint16_t)(((sb < 4 ? sg1.x : sg1.y) >> sh) & 0xFFFFu);
                uint16_t pu0 = (uint16_t)(((sb < 4 ? su0.x : su0.y) >> sh) & 0xFFFFu);
                uint16_t pu1 = (uint16_t)(((sb < 4 ? su1.x : su1.y) >> sh) & 0xFFFFu);
                scg0_p = __half22float2(cvt_e4m3x2_to_half2(pg0));
                scg1_p = __half22float2(cvt_e4m3x2_to_half2(pg1));
                scu0_p = __half22float2(cvt_e4m3x2_to_half2(pu0));
                scu1_p = __half22float2(cvt_e4m3x2_to_half2(pu1));
            }
            // Load x B-fragment ONCE and reuse across both gate & up MMAs!
            uint32_t b0 = smem_x[st][warp][group][((sb * 2) ^ group) * 4 + t4];
            uint32_t b1 = smem_x[st][warp][group][((sb * 2 + 1) ^ group) * 4 + t4];

            {
                uint2 w0 = *reinterpret_cast<const uint2*>(wg0_p + sb * 2);
                uint2 w1 = *reinterpret_cast<const uint2*>(wg1_p + sb * 2);
                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? scg0_p.y : scg0_p.x;
                float sc1 = (sb & 1) ? scg1_p.y : scg1_p.x;
                ag0 = fmaf(d0, sc0, ag0);
                ag1 = fmaf(d1, sc0, ag1);
                ag2 = fmaf(d2, sc1, ag2);
                ag3 = fmaf(d3, sc1, ag3);
            }
            {
                uint2 w0 = *reinterpret_cast<const uint2*>(wu0_p + sb * 2);
                uint2 w1 = *reinterpret_cast<const uint2*>(wu1_p + sb * 2);
                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? scu0_p.y : scu0_p.x;
                float sc1 = (sb & 1) ? scu1_p.y : scu1_p.x;
                au0 = fmaf(d0, sc0, au0);
                au1 = fmaf(d1, sc0, au1);
                au2 = fmaf(d2, sc1, au2);
                au3 = fmaf(d3, sc1, au3);
            }
        }
        __syncthreads();
        st ^= 1;
    }

    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if constexpr (K_WARPS > 1) {
        float (*smem_red)[K_WARPS][32][8] = reinterpret_cast<float (*)[K_WARPS][32][8]>(&smem_x[0][0][0][0]);
        smem_red[nw][kw][group][b0]      = ag0;
        smem_red[nw][kw][group][b1]      = ag1;
        smem_red[nw][kw][group + 8][b0]  = ag2;
        smem_red[nw][kw][group + 8][b1]  = ag3;
        smem_red[nw][kw][16 + group][b0] = au0;
        smem_red[nw][kw][16 + group][b1] = au1;
        smem_red[nw][kw][24 + group][b0] = au2;
        smem_red[nw][kw][24 + group][b1] = au3;
        __syncthreads();
        if (kw != 0) return;
        #pragma unroll
        for (int w = 1; w < K_WARPS; ++w) {
            ag0 += smem_red[nw][w][group][b0];
            ag1 += smem_red[nw][w][group][b1];
            ag2 += smem_red[nw][w][group + 8][b0];
            ag3 += smem_red[nw][w][group + 8][b1];
            au0 += smem_red[nw][w][16 + group][b0];
            au1 += smem_red[nw][w][16 + group][b1];
            au2 += smem_red[nw][w][24 + group][b0];
            au3 += smem_red[nw][w][24 + group][b1];
        }
    }

    const int t0 = t_base + nw * 8 + b0;
    const int t1 = t_base + nw * 8 + b1;
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    if (t0 < cnt) {
        act_f32[(size_t)t0 * INTERMEDIATE + r0] = silu_f32(ag0 * es_g) * (au0 * es_u);
        act_f32[(size_t)t0 * INTERMEDIATE + r1] = silu_f32(ag2 * es_g) * (au2 * es_u);
    }
    if (t1 < cnt) {
        act_f32[(size_t)t1 * INTERMEDIATE + r0] = silu_f32(ag1 * es_g) * (au1 * es_u);
        act_f32[(size_t)t1 * INTERMEDIATE + r1] = silu_f32(ag3 * es_g) * (au3 * es_u);
    }
}

// L2-resident FP32 SwiGLU -> overflow-free per-token dynamically-scaled FP16
// Grid: (cnt), Block: 256 threads (each handles 2 of INTERMEDIATE=512 dims via float2/__half2)
__global__ void __launch_bounds__(256)
moe_act_f32_to_f16_dynscale_k(
    const float* __restrict__ act_f32, // [cnt, 512]
    __half* __restrict__ act_f16,      // [cnt, 512]
    float* __restrict__ act_scale,     // [cnt]
    int cnt
) {
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    if (i >= cnt) return;
    float2 v = reinterpret_cast<const float2*>(act_f32 + (size_t)i * INTERMEDIATE)[tid];
    float lm = warp_max(fmaxf(fabsf(v.x), fabsf(v.y)));
    __shared__ float sm[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = lm;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            float sc = fmaxf(m * (1.0f / 2048.0f), 1e-12f);
            act_scale[i] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = s_inv;
    reinterpret_cast<__half2*>(act_f16 + (size_t)i * INTERMEDIATE)[tid] =
        __floats2half2_rn(v.x * inv, v.y * inv);
}

// Direct-NVFP4 Fused Tensor Core Down Projection + Weighted Scatter-Add (32 rows/CTA, K = INTERMEDIATE = 512)
// Grid: (HIDDEN / 32 = 64, ceil(cnt / TN)), Block: 128 threads
template <int N_WARPS, int K_WARPS>
__global__ void __launch_bounds__(128)
moe_prefill_w2_nvfp4_tc_k(
    const uint8_t* __restrict__ w2_c,
    const uint8_t* __restrict__ w2_s,
    float es2,
    const __half* __restrict__ act_f16,     // [cnt, INTERMEDIATE]
    const float* __restrict__ act_scale,    // [cnt]
    const int32_t* __restrict__ tok_list,   // [cnt]
    const float* __restrict__ wt_list,      // [cnt]
    int cnt,
    float* __restrict__ y_out               // [B, HIDDEN]
) {
    static_assert(N_WARPS * K_WARPS == 4, "128 threads = 4 warps");
    constexpr int TN = N_WARPS * 8;
    constexpr int K_STEP = K_WARPS * 128;

    __shared__ __align__(16) uint32_t smem_x[2][4][8][64];          // 16 KiB (XOR-swizzled)
    __shared__ __align__(16) uint32_t smem_w[2][K_WARPS][32][20];   // 5..20 KiB (32 output rows)
    __shared__ __align__(16) uint32_t smem_s[2][K_WARPS][32][2];    // 0.5..2 KiB

    const int row_base = blockIdx.x * 32; // 0, 32, ..., 2016 (HIDDEN = 2048)
    const int t_base = blockIdx.y * TN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = warp % N_WARPS;
    const int kw = warp / N_WARPS;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int shift = t4 * 8;

    const int local_t = nw * 32 + lane;
    constexpr int local_stride = N_WARPS * 32;
    constexpr size_t W_STRIDE = INTERMEDIATE >> 1; // 256 B/row
    constexpr size_t S_STRIDE = INTERMEDIATE >> 4; // 32 B/row

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + kw * 128;
        #pragma unroll
        for (int idx = lane; idx < 128; idx += 32) {
            const int xb = idx >> 4;
            const int xc4 = idx & 15;
            const int t_loc = t_base + nw * 8 + xb;
            const bool px = (t_loc < cnt);
            cp_async_16(
                &smem_x[st][warp][xb][(xc4 ^ xb) * 4],
                px ? (act_f16 + (size_t)t_loc * INTERMEDIATE + k0 + xc4 * 8) : act_f16,
                px
            );
        }
        #pragma unroll
        for (int idx = local_t; idx < 128; idx += local_stride) {
            const int r = idx >> 2; // 0..31
            const int c = idx & 3;
            const int g_row = row_base + r;
            cp_async_16(
                &smem_w[st][kw][r][c * 4],
                w2_c + (size_t)g_row * W_STRIDE + (k0 >> 1) + c * 16,
                true
            );
        }
        #pragma unroll
        for (int r = local_t; r < 32; r += local_stride) {
            const int g_row = row_base + r;
            cp_async_8(
                &smem_s[st][kw][r][0],
                w2_s + (size_t)g_row * S_STRIDE + (k0 >> 4),
                true
            );
        }
        cp_async_commit();
    };

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    issue_tile(0, 0);
    int st = 0;
    for (int k_base = 0; k_base < INTERMEDIATE; k_base += K_STEP) {
        const int next_k = k_base + K_STEP;
        if (next_k < INTERMEDIATE) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* w00_p = &smem_w[st][kw][group][0];
        const uint32_t* w01_p = &smem_w[st][kw][group + 8][0];
        const uint32_t* w10_p = &smem_w[st][kw][16 + group][0];
        const uint32_t* w11_p = &smem_w[st][kw][24 + group][0];

        uint2 s00 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][group][0]);
        uint2 s01 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][group + 8][0]);
        uint2 s10 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][16 + group][0]);
        uint2 s11 = *reinterpret_cast<const uint2*>(&smem_s[st][kw][24 + group][0]);

        float2 sc00_p = make_float2(0.0f, 0.0f), sc01_p = make_float2(0.0f, 0.0f);
        float2 sc10_p = make_float2(0.0f, 0.0f), sc11_p = make_float2(0.0f, 0.0f);

        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            if ((sb & 1) == 0) {
                const int sh = (sb & 2) * 8;
                uint16_t p00 = (uint16_t)(((sb < 4 ? s00.x : s00.y) >> sh) & 0xFFFFu);
                uint16_t p01 = (uint16_t)(((sb < 4 ? s01.x : s01.y) >> sh) & 0xFFFFu);
                uint16_t p10 = (uint16_t)(((sb < 4 ? s10.x : s10.y) >> sh) & 0xFFFFu);
                uint16_t p11 = (uint16_t)(((sb < 4 ? s11.x : s11.y) >> sh) & 0xFFFFu);
                sc00_p = __half22float2(cvt_e4m3x2_to_half2(p00));
                sc01_p = __half22float2(cvt_e4m3x2_to_half2(p01));
                sc10_p = __half22float2(cvt_e4m3x2_to_half2(p10));
                sc11_p = __half22float2(cvt_e4m3x2_to_half2(p11));
            }
            uint32_t b0 = smem_x[st][warp][group][((sb * 2) ^ group) * 4 + t4];
            uint32_t b1 = smem_x[st][warp][group][((sb * 2 + 1) ^ group) * 4 + t4];

            {
                uint2 w0 = *reinterpret_cast<const uint2*>(w00_p + sb * 2);
                uint2 w1 = *reinterpret_cast<const uint2*>(w01_p + sb * 2);
                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? sc00_p.y : sc00_p.x;
                float sc1 = (sb & 1) ? sc01_p.y : sc01_p.x;
                a0_0 = fmaf(d0, sc0, a0_0);
                a0_1 = fmaf(d1, sc0, a0_1);
                a0_2 = fmaf(d2, sc1, a0_2);
                a0_3 = fmaf(d3, sc1, a0_3);
            }
            {
                uint2 w0 = *reinterpret_cast<const uint2*>(w10_p + sb * 2);
                uint2 w1 = *reinterpret_cast<const uint2*>(w11_p + sb * 2);
                uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
                uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
                uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
                uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float sc0 = (sb & 1) ? sc10_p.y : sc10_p.x;
                float sc1 = (sb & 1) ? sc11_p.y : sc11_p.x;
                a1_0 = fmaf(d0, sc0, a1_0);
                a1_1 = fmaf(d1, sc0, a1_1);
                a1_2 = fmaf(d2, sc1, a1_2);
                a1_3 = fmaf(d3, sc1, a1_3);
            }
        }
        __syncthreads();
        st ^= 1;
    }

    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if constexpr (K_WARPS > 1) {
        float (*smem_red)[K_WARPS][32][8] = reinterpret_cast<float (*)[K_WARPS][32][8]>(&smem_x[0][0][0][0]);
        smem_red[nw][kw][group][b0]      = a0_0;
        smem_red[nw][kw][group][b1]      = a0_1;
        smem_red[nw][kw][group + 8][b0]  = a0_2;
        smem_red[nw][kw][group + 8][b1]  = a0_3;
        smem_red[nw][kw][16 + group][b0] = a1_0;
        smem_red[nw][kw][16 + group][b1] = a1_1;
        smem_red[nw][kw][24 + group][b0] = a1_2;
        smem_red[nw][kw][24 + group][b1] = a1_3;
        __syncthreads();
        if (kw != 0) return;
        #pragma unroll
        for (int w = 1; w < K_WARPS; ++w) {
            a0_0 += smem_red[nw][w][group][b0];
            a0_1 += smem_red[nw][w][group][b1];
            a0_2 += smem_red[nw][w][group + 8][b0];
            a0_3 += smem_red[nw][w][group + 8][b1];
            a1_0 += smem_red[nw][w][16 + group][b0];
            a1_1 += smem_red[nw][w][16 + group][b1];
            a1_2 += smem_red[nw][w][24 + group][b0];
            a1_3 += smem_red[nw][w][24 + group][b1];
        }
    }

    const int t0 = t_base + nw * 8 + b0;
    const int t1 = t_base + nw * 8 + b1;
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    const int r2 = row_base + 16 + group;
    const int r3 = row_base + 24 + group;
    if (t0 < cnt) {
        const int tok = __ldg(tok_list + t0);
        const float mult = __ldg(wt_list + t0) * __ldg(act_scale + t0) * es2;
        float* y0 = y_out + (size_t)tok * HIDDEN;
        y0[r0] = fmaf(a0_0, mult, y0[r0]);
        y0[r1] = fmaf(a0_2, mult, y0[r1]);
        y0[r2] = fmaf(a1_0, mult, y0[r2]);
        y0[r3] = fmaf(a1_2, mult, y0[r3]);
    }
    if (t1 < cnt) {
        const int tok = __ldg(tok_list + t1);
        const float mult = __ldg(wt_list + t1) * __ldg(act_scale + t1) * es2;
        float* y1 = y_out + (size_t)tok * HIDDEN;
        y1[r0] = fmaf(a0_1, mult, y1[r0]);
        y1[r1] = fmaf(a0_3, mult, y1[r1]);
        y1[r2] = fmaf(a1_1, mult, y1[r2]);
        y1[r3] = fmaf(a1_3, mult, y1[r3]);
    }
}

// ---- Tensor Core Prefill Helper Kernels for heavy MoE experts (cnt >= 64) ----

__global__ void moe_gather_x_f16_k(
    const __half* __restrict__ x_in,
    const int32_t* __restrict__ tok_list,
    __half* __restrict__ x_out,
    int cnt
) {
    int i = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x; // uint4 = 8 halfs -> 256 vecs for HIDDEN=2048
    if (i >= cnt || c >= (HIDDEN >> 3)) return;
    int t = tok_list[i];
    reinterpret_cast<uint4*>(x_out + (size_t)i * HIDDEN)[c] =
        reinterpret_cast<const uint4*>(x_in + (size_t)t * HIDDEN)[c];
}

// Dequantize expert NVFP4 [N_rows, K_cols] to FP16 with dual scale (rows < split_row use s0, else s1)
__global__ void moe_dequant_nvfp4_f16_k(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float s0, float s1, int split_row,
    __half* __restrict__ out_f16,
    int N_rows, int K_cols
) {
    const int blk_per_row = K_cols >> 4;
    const size_t total_blocks = (size_t)N_rows * blk_per_row;
    const size_t bidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;
    const int r = (int)(bidx / blk_per_row);
    const float gs = (r < split_row) ? s0 : s1;
    uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_data) + bidx);
    float sc = cvt_e4m3_to_float(__ldg(w_scales + bidx)) * gs;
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

// Fused SwiGLU + per-token dynamic FP16 scaling (100% overflow-free at any context length!)
// Grid: (cnt), Block: 256 threads (each handles 2 of INTERMEDIATE=512 dims)
__global__ void __launch_bounds__(256)
moe_swiglu_dynscale_k(
    const float* __restrict__ gu_f32, // [cnt, 2*512]
    __half* __restrict__ act_f16,     // [cnt, 512]
    float* __restrict__ act_scale,    // [cnt]
    int cnt
) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= cnt) return;
    const float* row = gu_f32 + (size_t)i * (2 * INTERMEDIATE);
    int k0 = tid, k1 = tid + 256;
    float a0 = silu_f32(row[k0]) * row[INTERMEDIATE + k0];
    float a1 = silu_f32(row[k1]) * row[INTERMEDIATE + k1];
    float lm = warp_max(fmaxf(fabsf(a0), fabsf(a1)));
    __shared__ float sm[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = lm;
    __syncthreads();
    __shared__ float s_inv;
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            float sc = fmaxf(m * (1.0f / 2048.0f), 1e-12f);
            act_scale[i] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = s_inv;
    __half* dst = act_f16 + (size_t)i * INTERMEDIATE;
    dst[k0] = __float2half(a0 * inv);
    dst[k1] = __float2half(a1 * inv);
}

// Scatter-add scaled down-projection output into y_out[tok_list[i]] (tokens distinct per expert -> no atomics!)
__global__ void moe_scatter_add_scaled_k(
    const float* __restrict__ y_tmp,      // [cnt, 2048]
    const int32_t* __restrict__ tok_list, // [cnt]
    const float* __restrict__ wt_list,    // [cnt]
    const float* __restrict__ act_scale,  // [cnt]
    float* __restrict__ y_out,            // [B, 2048]
    int cnt
) {
    int i = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x; // float4 = 4 floats -> 512 vecs for HIDDEN=2048
    if (i >= cnt || c >= (HIDDEN >> 2)) return;
    int t = tok_list[i];
    float mult = wt_list[i] * act_scale[i];
    float4 src = reinterpret_cast<const float4*>(y_tmp + (size_t)i * HIDDEN)[c];
    float4* dstp = reinterpret_cast<float4*>(y_out + (size_t)t * HIDDEN) + c;
    float4 cur = *dstp;
    *dstp = make_float4(fmaf(src.x, mult, cur.x), fmaf(src.y, mult, cur.y),
                        fmaf(src.z, mult, cur.z), fmaf(src.w, mult, cur.w));
}

// R2a: Accumulate compact CPU prefill MoE outputs [n_toks, 2048] FP32 into y_out [B, 2048] FP32.
// When tok_ids == nullptr, uses identity mapping (row i -> token i).
__global__ void moe_add_compact_f32_k(
    const float* __restrict__ y_cpu,      // [n_toks, 2048]
    const int32_t* __restrict__ tok_ids,  // [n_toks] or nullptr
    float* __restrict__ y_out,            // [B, 2048]
    int n_toks
) {
    int i = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_toks || c >= (HIDDEN >> 2)) return;
    int t = tok_ids ? tok_ids[i] : i;
    float4 src = reinterpret_cast<const float4*>(y_cpu + (size_t)i * HIDDEN)[c];
    float4* dstp = reinterpret_cast<float4*>(y_out + (size_t)t * HIDDEN) + c;
    float4 cur = *dstp;
    *dstp = make_float4(cur.x + src.x, cur.y + src.y, cur.z + src.z, cur.w + src.w);
}

__global__ void route_trace_accum_k(const int32_t* __restrict__ topk_ids, uint32_t* __restrict__ counts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int e = topk_ids[i];
        if (e >= 0 && e < NUM_EXPERTS) atomicAdd(counts + e, 1u);
    }
}

} // namespace
extern void* g_prefill_gemm_scratch;
} // namespace qwen4

extern "C" {

void q4_moe_router_topk8(
    const void* router_w_bf16, const void* x_f16, int32_t* topk_ids, float* topk_wts,
    int B, void* stream
) {
    if (B <= 0 || B > 2048) {
        fprintf(stderr, "[moe] q4_moe_router_topk8: B=%d out of range [1, 2048]\n", B);
        return;
    }
    // Always eagerly allocate the 8 KiB decode/verify buffer on first call (even during B > 8 prefill)
    // so it is guaranteed ready before any CUDA Graph capture (B <= 8)!
    if (!qwen4::g_router_logits_dev) {
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_router_logits_dev, 8 * qwen4::NUM_EXPERTS * sizeof(float)));
    }
    float* logits_buf = qwen4::g_router_logits_dev;
    if (B > 8) {
        if (qwen4::g_prefill_gemm_scratch != nullptr) {
            logits_buf = reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(qwen4::g_prefill_gemm_scratch) + (4ULL * 1024 * 1024)
            );
        } else {
            if (!qwen4::g_router_logits_prefill_fallback) {
                Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_router_logits_prefill_fallback, 2048 * qwen4::NUM_EXPERTS * sizeof(float)));
            }
            logits_buf = qwen4::g_router_logits_prefill_fallback;
        }
    }
    // 64-CTA parallel GEMV across all 24 SMs (16x faster than 1-CTA router!)
    q4_linear_bf16_raw(router_w_bf16, x_f16, logits_buf, qwen4::NUM_EXPERTS, qwen4::HIDDEN, B, 0, stream);
    qwen4::moe_softmax_topk8_k<<<B, qwen4::NUM_EXPERTS, 0, (cudaStream_t)stream>>>(
        logits_buf, topk_ids, topk_wts, B);
}

void q4_moe_shared_expert(
    const qwen4::LinearWeight* w_gate,
    const qwen4::LinearWeight* w_up,
    const qwen4::LinearWeight* w_down,
    const void* w_sgate_bf16,
    const void* x_f16,
    float* act_f32,
    void* act_f16,
    float* y_out_f32,
    void* gemm_scratch,
    int B,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    // act_f32 layout: [gate(B*512) | up(B*512) | sgate_raw(B)]
    float* g_buf = act_f32;
    float* u_buf = act_f32 + (size_t)B * qwen4::SHARED_INTERMEDIATE;
    float* sg_buf = u_buf + (size_t)B * qwen4::SHARED_INTERMEDIATE;

    q4_linear_forward(w_gate, x_f16, g_buf, gemm_scratch, B, 0, stream);
    q4_linear_forward(w_up, x_f16, u_buf, gemm_scratch, B, 0, stream);
    q4_linear_bf16_raw(w_sgate_bf16, x_f16, sg_buf, 1, qwen4::HIDDEN, B, 0, stream);

    int n = B * qwen4::SHARED_INTERMEDIATE;
    qwen4::shared_swiglu_k<<<(n + 255) / 256, 256, 0, s>>>(
        g_buf, u_buf, reinterpret_cast<__half*>(act_f16), n);

    q4_linear_forward(w_down, act_f16, y_out_f32, gemm_scratch, B, 0, stream);
    dim3 gmul((qwen4::HIDDEN + 255) / 256, B);
    qwen4::shared_gate_mul_k<<<gmul, 256, 0, s>>>(sg_buf, y_out_f32, B);
}

void q4_moe_gpu_experts(
    const qwen4::ExpertBank* w13, const qwen4::ExpertBank* w2,
    const void* x_f16, const int32_t* topk_ids, const float* topk_wts,
    const int32_t* slot_map,
    const uint8_t* cache_w13_a, const uint8_t* cache_s13_a, const float* cache_es13_a,
    const uint8_t* cache_w2_a,  const uint8_t* cache_s2_a,  const float* cache_es2_a,
    const uint8_t* cache_w13_b, const uint8_t* cache_s13_b, const float* cache_es13_b,
    const uint8_t* cache_w2_b,  const uint8_t* cache_s2_b,  const float* cache_es2_b,
    float* act_scratch, void* act_f16_scratch, float* y_out_f32,
    int B, int add_to_out, void* stream
) {
    (void)act_f16_scratch;
    cudaStream_t s = (cudaStream_t)stream;
    if (B > 1 && B <= 8) {
        if (!qwen4::g_gpu_moe_dedup) {
            Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_gpu_moe_dedup, sizeof(qwen4::GpuMoeDedup)));
        }
        if (!add_to_out) {
            Q4_CUDA_CHECK(cudaMemsetAsync(y_out_f32, 0, (size_t)B * qwen4::HIDDEN * sizeof(float), s));
        }
        qwen4::moe_gpu_dedup_k<<<1, 64, 0, s>>>(topk_ids, topk_wts, slot_map, qwen4::g_gpu_moe_dedup, B);
        if (B >= 3) {
            dim3 g_up(qwen4::INTERMEDIATE / 32, B * qwen4::TOP_K);
            qwen4::moe_nvfp4_up_swiglu_tc_k<<<g_up, 64, 0, s>>>(
                w13->data, w13->scales, w13->expert_scales,
                cache_w13_a, cache_s13_a, cache_es13_a,
                cache_w13_b, cache_s13_b, cache_es13_b,
                slot_map, reinterpret_cast<const __half*>(x_f16),
                qwen4::g_gpu_moe_dedup, act_scratch);
            dim3 g_dn(qwen4::HIDDEN / 64, B * qwen4::TOP_K);
            qwen4::moe_nvfp4_down_tc_k<<<g_dn, 128, 0, s>>>(
                w2->data, w2->scales, w2->expert_scales,
                cache_w2_a, cache_s2_a, cache_es2_a,
                cache_w2_b, cache_s2_b, cache_es2_b,
                slot_map, act_scratch, qwen4::g_gpu_moe_dedup, y_out_f32);
        } else {
            dim3 g_up(qwen4::INTERMEDIATE / 4, B * qwen4::TOP_K);
            qwen4::moe_nvfp4_up_swiglu_dedup_k<<<g_up, 128, 0, s>>>(
                w13->data, w13->scales, w13->expert_scales,
                cache_w13_a, cache_s13_a, cache_es13_a,
                cache_w13_b, cache_s13_b, cache_es13_b,
                slot_map, reinterpret_cast<const __half*>(x_f16),
                qwen4::g_gpu_moe_dedup, act_scratch);
            dim3 g_dn(qwen4::HIDDEN / 4, B * qwen4::TOP_K);
            qwen4::moe_nvfp4_down_dedup_k<<<g_dn, 128, 0, s>>>(
                w2->data, w2->scales, w2->expert_scales,
                cache_w2_a, cache_s2_a, cache_es2_a,
                cache_w2_b, cache_s2_b, cache_es2_b,
                slot_map, act_scratch, qwen4::g_gpu_moe_dedup, y_out_f32);
        }
        return;
    }

    dim3 g_up(qwen4::INTERMEDIATE / 4, B * qwen4::TOP_K);
    qwen4::moe_nvfp4_up_swiglu_k<<<g_up, 128, 0, s>>>(
        w13->data, w13->scales, w13->expert_scales,
        cache_w13_a, cache_s13_a, cache_es13_a,
        cache_w13_b, cache_s13_b, cache_es13_b,
        slot_map, reinterpret_cast<const __half*>(x_f16), topk_ids,
        act_scratch, B);

    dim3 g_dn(qwen4::HIDDEN / 4, B);
    qwen4::moe_nvfp4_down_reduce_k<<<g_dn, 128, 0, s>>>(
        w2->data, w2->scales, w2->expert_scales,
        cache_w2_a, cache_s2_a, cache_es2_a,
        cache_w2_b, cache_s2_b, cache_es2_b,
        slot_map, act_scratch, topk_ids, topk_wts,
        y_out_f32, B, add_to_out);
}

void q4_moe_cpu_post(
    const void* x_f16, const int32_t* topk_ids, const float* topk_wts,
    const int32_t* slot_map, Q4CpuMoeShared* sh_dev, uint32_t* seq_ctr_dev,
    uint32_t* live_counts_layer, int layer, int B, void* stream
) {
    if (B <= 0 || B > Q4_CPU_MOE_MT_MAX) {
        fprintf(stderr, "[moe] q4_moe_cpu_post: B=%d out of range [1, %d]\n", B, Q4_CPU_MOE_MT_MAX);
        return;
    }
    qwen4::moe_cpu_post_k<<<1, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __half*>(x_f16), topk_ids, topk_wts, slot_map,
        sh_dev, seq_ctr_dev, live_counts_layer, layer, B);
}

void q4_moe_cpu_wait_add(
    Q4CpuMoeShared* sh_dev, const uint32_t* seq_ctr_dev, float* y_inout_f32,
    int32_t* err_dev, int B, void* stream
) {
    qwen4::moe_cpu_wait_add_k<<<1, 256, 0, (cudaStream_t)stream>>>(
        sh_dev, seq_ctr_dev, y_inout_f32, err_dev, B);
}

// Persistent pinned host buffers & CUDA events for zero-malloc deep ring-buffered prefill staging
static constexpr int PF_MAX_RING = 64;
static constexpr int PF_XPF_CAP = 32;
static int32_t* g_pf_h_ids = nullptr;
static float*   g_pf_h_wts = nullptr;
static int32_t* g_pf_flat_tok = nullptr;
static float*   g_pf_flat_wt = nullptr;
static cudaEvent_t g_pf_ev_copy[PF_MAX_RING] = {};
static cudaEvent_t g_pf_ev_comp[PF_MAX_RING] = {};

// R2a: Pinned host scratch & event for hybrid CPU+PCIe prefill split (0 permanent VRAM!)
static uint16_t* g_pf_h_cpu_x = nullptr;        // [2048, HIDDEN] FP16
static float*    g_pf_h_cpu_y = nullptr;        // [2048, HIDDEN] FP32
static int32_t*  g_pf_h_cpu_toks = nullptr;     // [2048] compact->original token map
static int32_t*  g_pf_h_cpu_flat_tok = nullptr; // [2048 * TOP_K] compact token ids for CPU experts
static float*    g_pf_h_cpu_flat_wt = nullptr;  // [2048 * TOP_K] routing weights for CPU experts
static Q4CpuPrefillExpert g_pf_cpu_experts[qwen4::NUM_EXPERTS];
static int g_pf_cpu_orig_off[qwen4::NUM_EXPERTS];
static cudaEvent_t g_pf_ev_x_d2h = nullptr;

static uint64_t pf_mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// Cross-layer L+1 PCIe prefetch state (stages a tight window-matched batch of 16-24 uncached experts
// into unused upper phase_pool during Layer L+1 HC/GDN/QSA/Router/Shared with 0 extra VRAM!)
static cudaEvent_t g_xpf_ev_done = nullptr;
static cudaEvent_t g_xpf_ev_free = nullptr;
static bool g_xpf_active = false;
static const uint8_t* g_xpf_w13_key = nullptr;
static uint8_t* g_xpf_vram = nullptr;
static int16_t g_xpf_slot[qwen4::NUM_EXPERTS];

static bool g_xpf_next_armed = false;
static const qwen4::ExpertBank* g_xpf_next_w13 = nullptr;
static const qwen4::ExpertBank* g_xpf_next_w2 = nullptr;
static const int32_t* g_xpf_next_smap = nullptr;
static const float* g_xpf_next_prior = nullptr;
static uint8_t* g_xpf_next_vram = nullptr;
static size_t g_xpf_next_bytes = 0;
static int g_xpf_next_max = 0;
static int g_xpf_next_on_host = 0;

static void ensure_xpf_events() {
    if (!g_xpf_ev_done) {
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&g_xpf_ev_done, cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&g_xpf_ev_free, cudaEventDisableTiming));
    }
}

void q4_moe_prefill_set_next_prefetch(
    const qwen4::ExpertBank* next_w13,
    const qwen4::ExpertBank* next_w2,
    const int32_t* next_slot_map_host,
    const float* next_prior,
    void* next_pf_vram,
    size_t next_pf_bytes,
    int next_max_experts,
    int next_on_host
) {
    if (!next_w13 || !next_w2 || !next_pf_vram || next_pf_bytes == 0 || next_max_experts <= 0 || !next_on_host) {
        g_xpf_next_armed = false;
        return;
    }
    g_xpf_next_w13 = next_w13;
    g_xpf_next_w2 = next_w2;
    g_xpf_next_smap = next_slot_map_host;
    g_xpf_next_prior = next_prior;
    g_xpf_next_vram = reinterpret_cast<uint8_t*>(next_pf_vram);
    g_xpf_next_bytes = next_pf_bytes;
    g_xpf_next_max = (next_max_experts > PF_XPF_CAP) ? PF_XPF_CAP : next_max_experts;
    g_xpf_next_on_host = next_on_host;
    g_xpf_next_armed = true;
}

void q4_moe_prefill_prefetch_reset(void* copy_stream) {
    if (g_xpf_active && copy_stream) {
        Q4_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)copy_stream));
    }
    g_xpf_active = false;
    g_xpf_w13_key = nullptr;
    g_xpf_vram = nullptr;
    g_xpf_next_armed = false;
}

// Deep ring-buffered PCIe expert staging for long-prompt prefill (B > 8):
//   - Reuses persistent Bank-B VRAM experts DIRECTLY with ZERO PCIe traffic!
//   - Pre-fills up to 64 host experts (~108 MiB) on copy_stream while GPU computes Bank-B experts!
//   - Sorts host experts descending by token count so heavy Tensor Core GEMMs overlap DMA!
//   - Zero per-layer host-blocking tail syncs; pinned host staging buffers!
void q4_moe_prefill_staged(
    const qwen4::ExpertBank* w13_bank,
    const qwen4::ExpertBank* w2_bank,
    const void* x_f16,
    const int32_t* topk_ids,
    const float* topk_wts,
    const int32_t* slot_map_host,
    const uint8_t* cache_w13_b, const uint8_t* cache_s13_b,
    const uint8_t* cache_w2_b,  const uint8_t* cache_s2_b,
    const float* host_es13, const float* host_es2,
    void* stage_vram,
    size_t stage_bytes,
    float* y_out_f32,
    int B,
    int is_on_host,
    void* compute_stream,
    void* copy_stream
) {
    if (B <= 0 || B > 2048) {
        fprintf(stderr, "[moe] q4_moe_prefill_staged: B=%d out of range [1, 2048]\n", B);
        return;
    }
    cudaStream_t cs = (cudaStream_t)compute_stream;
    cudaStream_t ds = copy_stream ? (cudaStream_t)copy_stream : cs;

    if (!g_pf_h_ids) {
        const size_t max_pairs = 2048 * qwen4::TOP_K;
        Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_ids,    max_pairs * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_wts,    max_pairs * sizeof(float)));
        Q4_CUDA_CHECK(cudaMallocHost(&g_pf_flat_tok, max_pairs * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMallocHost(&g_pf_flat_wt,  max_pairs * sizeof(float)));
    }

    const size_t total_pairs = (size_t)B * qwen4::TOP_K;
    int32_t* h_ids = g_pf_h_ids;
    float* h_wts = g_pf_h_wts;
    int32_t* flat_tok = g_pf_flat_tok;
    float* flat_wt = g_pf_flat_wt;

    Q4_CUDA_CHECK(cudaMemcpyAsync(h_ids, topk_ids, total_pairs * 4, cudaMemcpyDeviceToHost, cs));
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_wts, topk_wts, total_pairs * 4, cudaMemcpyDeviceToHost, cs));
    Q4_CUDA_CHECK(cudaStreamSynchronize(cs));

    // Counting-sort bucket (tok, wt) per expert in O(B * TOP_K)
    int counts[qwen4::NUM_EXPERTS] = {};
    for (size_t i = 0; i < total_pairs; ++i) {
        int e = h_ids[i];
        if (e >= 0 && e < qwen4::NUM_EXPERTS) counts[e]++;
    }
    const bool use_incoming_xpf = g_xpf_active && is_on_host && (g_xpf_w13_key == w13_bank->data) && (g_xpf_vram != nullptr);
    int cursor[qwen4::NUM_EXPERTS];
    int vram_e[qwen4::NUM_EXPERTS], vram_off[qwen4::NUM_EXPERTS], vram_cnt[qwen4::NUM_EXPERTS], vram_slot[qwen4::NUM_EXPERTS];
    int xpf_e[PF_XPF_CAP], xpf_off[PF_XPF_CAP], xpf_cnt[PF_XPF_CAP], xpf_slot[PF_XPF_CAP];
    int host_e[qwen4::NUM_EXPERTS], host_off[qwen4::NUM_EXPERTS], host_cnt[qwen4::NUM_EXPERTS];
    int n_vram = 0, n_xpf = 0, n_host = 0;
    int running = 0;
    const bool have_bank_b = (slot_map_host != nullptr && cache_w13_b != nullptr && cache_w2_b != nullptr);
    for (int e = 0; e < qwen4::NUM_EXPERTS; ++e) {
        cursor[e] = running;
        if (counts[e] > 0) {
            int b_slot = -1;
            if (!is_on_host) {
                b_slot = -2; // full layer resident in VRAM
            } else if (have_bank_b) {
                int32_t code = slot_map_host[e];
                if (code >= 0 && (code & qwen4::MOE_BANK2_TAG)) {
                    b_slot = code & 0xFFFF;
                }
            }
            if (b_slot != -1) {
                vram_e[n_vram] = e;
                vram_off[n_vram] = running;
                vram_cnt[n_vram] = counts[e];
                vram_slot[n_vram] = b_slot;
                n_vram++;
            } else if (use_incoming_xpf && g_xpf_slot[e] >= 0 && n_xpf < PF_XPF_CAP) {
                xpf_e[n_xpf] = e;
                xpf_off[n_xpf] = running;
                xpf_cnt[n_xpf] = counts[e];
                xpf_slot[n_xpf] = g_xpf_slot[e];
                n_xpf++;
            } else {
                host_e[n_host] = e;
                host_off[n_host] = running;
                host_cnt[n_host] = counts[e];
                n_host++;
            }
        }
        running += counts[e];
    }
    if (running == 0) {
        if (g_xpf_active) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(cs, g_xpf_ev_done, 0));
        }
        g_xpf_active = false;
        g_xpf_w13_key = nullptr;
        g_xpf_vram = nullptr;
        g_xpf_next_armed = false;
        return;
    }

    // Sort incoming prefetched experts descending by token count so heavy cuBLAS GEMMs overlap ring fill!
    for (int i = 1; i < n_xpf; ++i) {
        int ke = xpf_e[i], ko = xpf_off[i], kc = xpf_cnt[i], ks = xpf_slot[i];
        int j = i - 1;
        while (j >= 0 && xpf_cnt[j] < kc) {
            xpf_e[j + 1] = xpf_e[j];
            xpf_off[j + 1] = xpf_off[j];
            xpf_cnt[j + 1] = xpf_cnt[j];
            xpf_slot[j + 1] = xpf_slot[j];
            --j;
        }
        xpf_e[j + 1] = ke;
        xpf_off[j + 1] = ko;
        xpf_cnt[j + 1] = kc;
        xpf_slot[j + 1] = ks;
    }

    // Sort host experts descending by token count so heavy Tensor Core GEMMs run early while PCIe prefetches!
    for (int i = 1; i < n_host; ++i) {
        int ke = host_e[i], ko = host_off[i], kc = host_cnt[i];
        int j = i - 1;
        while (j >= 0 && host_cnt[j] < kc) {
            host_e[j + 1] = host_e[j];
            host_off[j + 1] = host_off[j];
            host_cnt[j + 1] = host_cnt[j];
            --j;
        }
        host_e[j + 1] = ke;
        host_off[j + 1] = ko;
        host_cnt[j + 1] = kc;
    }

    for (int t = 0; t < B; ++t) {
        for (int s = 0; s < qwen4::TOP_K; ++s) {
            int e = h_ids[(size_t)t * qwen4::TOP_K + s];
            if (e >= 0 && e < qwen4::NUM_EXPERTS) {
                int pos = cursor[e]++;
                flat_tok[pos] = t;
                flat_wt[pos] = h_wts[(size_t)t * qwen4::TOP_K + s];
            }
        }
    }

    // Read expert scales (zero PCIe sync when host_es13/host_es2 are provided!)
    float h_es13_buf[qwen4::NUM_EXPERTS * 2];
    float h_es2_buf[qwen4::NUM_EXPERTS];
    const float* h_es13 = host_es13;
    const float* h_es2 = host_es2;
    if (!h_es13 || !h_es2) {
        Q4_CUDA_CHECK(cudaMemcpy(h_es13_buf, w13_bank->expert_scales, sizeof(h_es13_buf), cudaMemcpyDeviceToHost));
        Q4_CUDA_CHECK(cudaMemcpy(h_es2_buf, w2_bank->expert_scales, sizeof(h_es2_buf), cudaMemcpyDeviceToHost));
        h_es13 = h_es13_buf;
        h_es2 = h_es2_buf;
    }

    // ---- R2a: Fiddler/HybriMoE CPU+PCIe Hybrid Prefill Split ----
    // Offload small-cnt uncached experts to the 8 idle Zen 4 AVX-512 cores CONCURRENTLY while
    // PCIe streams and GPU computes the heavy uncached + Bank-B + xpf experts (0% accuracy loss!).
    static int cpu_cnt_max = -1;
    static int cpu_balance = -1;
    static int cpu_debug = -1;
    if (cpu_cnt_max < 0) {
        const char* e = std::getenv("SQUID_PREFILL_CPU_CNT_MAX");
        cpu_cnt_max = (e && e[0]) ? std::atoi(e) : 36;
        if (cpu_cnt_max < 0) cpu_cnt_max = 0;
        const char* b = std::getenv("SQUID_PREFILL_CPU_BALANCE");
        cpu_balance = (b && b[0]) ? std::atoi(b) : 1;
        const char* d = std::getenv("SQUID_PREFILL_CPU_DEBUG");
        cpu_debug = (d && d[0]) ? std::atoi(d) : 0;
    }

    int n_cpu = 0;
    int cpu_layer = -1;
    int n_cpu_toks = 0;
    bool use_compact_cpu_x = false;
    if (is_on_host != 0 && cpu_cnt_max > 0 && n_host > 0 && host_es13 != nullptr && q4_cpu_moe_is_running()) {
        cpu_layer = q4_cpu_moe_find_layer_by_es13(host_es13);
        if (cpu_layer >= 0) {
            // Calibrated from hardware probe (8T AVX-512 + PCIe Gen4x8 concurrent = 69.5 GB/s)
            // and measured 8T zero-spill AVX-512 kernel timings (cnt=1..4: ~30-39 us,
            // cnt=8: ~63 us, cnt=12: ~95 us, cnt=16: ~123 us; PCIe expert: ~135 us).
            double est_gpu_us = (double)(n_vram + n_xpf) * 30.0;
            for (int hi = 0; hi < n_host; ++hi) {
                double extra = (host_cnt[hi] > 32) ? (double)(host_cnt[hi] - 32) * 1.5 : 0.0;
                est_gpu_us += 135.0 + extra;
            }
            double est_cpu_us = 180.0; // D2H x_f16 + H2D y_f32 + wake overhead
            // Walk from tail of host_e (smallest cnt first!) since host_e is sorted descending by cnt.
            while (n_host > 0) {
                const int hi = n_host - 1;
                const int cnt = host_cnt[hi];
                if (cnt > cpu_cnt_max) break;
                const double exp_cpu_us = (cnt <= 4) ? 38.0 : (12.0 + 7.2 * (double)cnt);
                const double exp_gpu_us = 135.0 + ((cnt > 32) ? (double)(cnt - 32) * 1.5 : 0.0);
                if (cpu_balance != 0 && (est_cpu_us + exp_cpu_us > est_gpu_us - exp_gpu_us)) break;
                g_pf_cpu_experts[n_cpu].expert = host_e[hi];
                g_pf_cpu_experts[n_cpu].cnt = cnt;
                g_pf_cpu_orig_off[n_cpu] = host_off[hi];
                n_cpu++;
                n_host--;
                est_cpu_us += exp_cpu_us;
                est_gpu_us -= exp_gpu_us;
            }
        }
    }

    if (n_cpu > 0) {
        if (!g_pf_h_cpu_x) {
            const size_t max_pairs = 2048 * qwen4::TOP_K;
            Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_cpu_x, (size_t)2048 * qwen4::HIDDEN * sizeof(uint16_t)));
            Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_cpu_y, (size_t)2048 * qwen4::HIDDEN * sizeof(float)));
            Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_cpu_toks, (size_t)2048 * sizeof(int32_t)));
            Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_cpu_flat_tok, max_pairs * sizeof(int32_t)));
            Q4_CUDA_CHECK(cudaMallocHost(&g_pf_h_cpu_flat_wt, max_pairs * sizeof(float)));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&g_pf_ev_x_d2h, cudaEventDisableTiming));
        }
        // Reverse g_pf_cpu_experts so largest cnt runs first across the 8 CPU cores (tightest tail balance!)
        for (int a = 0, b = n_cpu - 1; a < b; ++a, --b) {
            Q4CpuPrefillExpert tmp = g_pf_cpu_experts[a];
            g_pf_cpu_experts[a] = g_pf_cpu_experts[b];
            g_pf_cpu_experts[b] = tmp;
            int toff = g_pf_cpu_orig_off[a];
            g_pf_cpu_orig_off[a] = g_pf_cpu_orig_off[b];
            g_pf_cpu_orig_off[b] = toff;
        }
        // Build compact unique token map for CPU-touched tokens
        int tok_to_compact[2048];
        for (int t = 0; t < B; ++t) tok_to_compact[t] = -1;
        n_cpu_toks = 0;
        for (int ci = 0; ci < n_cpu; ++ci) {
            const int off = g_pf_cpu_orig_off[ci];
            const int cnt = g_pf_cpu_experts[ci].cnt;
            for (int k = 0; k < cnt; ++k) {
                const int t = flat_tok[off + k];
                if (tok_to_compact[t] < 0) {
                    tok_to_compact[t] = n_cpu_toks;
                    g_pf_h_cpu_toks[n_cpu_toks++] = t;
                }
            }
        }
        // If >=75% of tokens are touched, skip GPU gather/scatter and transfer [B, HIDDEN] directly
        use_compact_cpu_x = (n_cpu_toks * 4 < B * 3);
        if (!use_compact_cpu_x) {
            n_cpu_toks = B;
        }
        int cpu_pair_off = 0;
        for (int ci = 0; ci < n_cpu; ++ci) {
            const int orig_off = g_pf_cpu_orig_off[ci];
            const int cnt = g_pf_cpu_experts[ci].cnt;
            g_pf_cpu_experts[ci].off = cpu_pair_off;
            for (int k = 0; k < cnt; ++k) {
                const int t = flat_tok[orig_off + k];
                g_pf_h_cpu_flat_tok[cpu_pair_off + k] = use_compact_cpu_x ? tok_to_compact[t] : t;
                g_pf_h_cpu_flat_wt[cpu_pair_off + k] = flat_wt[orig_off + k];
            }
            cpu_pair_off += cnt;
        }
    }

    // Partition stage_vram (~384 MiB @ B=2048):
    //   [tok_list | wt_list | cpu_toks | act_f32 | TC workspaces (~42 MiB) | up to 64x expert ring slots (~108 MiB)]
    uint8_t* ptr = reinterpret_cast<uint8_t*>(stage_vram);
    int32_t* d_tok_list = reinterpret_cast<int32_t*>(ptr);
    ptr += (total_pairs * 4 + 255) & ~size_t(255);
    float* d_wt_list = reinterpret_cast<float*>(ptr);
    ptr += (total_pairs * 4 + 255) & ~size_t(255);
    int32_t* d_cpu_toks = reinterpret_cast<int32_t*>(ptr);
    ptr += ((size_t)B * 4 + 255) & ~size_t(255);
    float* d_act = reinterpret_cast<float*>(ptr);
    ptr += ((size_t)B * qwen4::INTERMEDIATE * 4 + 255) & ~size_t(255);

    __half* d_w_f16 = reinterpret_cast<__half*>(ptr);
    ptr += ((size_t)(2 * qwen4::INTERMEDIATE) * qwen4::HIDDEN * 2 + 255) & ~size_t(255); // 4 MiB
    __half* d_x_gather = reinterpret_cast<__half*>(ptr);
    ptr += ((size_t)B * qwen4::HIDDEN * 2 + 255) & ~size_t(255); // <= 8 MiB
    float* d_gu_f32 = reinterpret_cast<float*>(ptr);
    ptr += ((size_t)B * (2 * qwen4::INTERMEDIATE) * 4 + 255) & ~size_t(255); // <= 8 MiB
    __half* d_act_f16 = reinterpret_cast<__half*>(ptr);
    ptr += ((size_t)B * qwen4::INTERMEDIATE * 2 + 255) & ~size_t(255); // <= 2 MiB
    float* d_act_scale = reinterpret_cast<float*>(ptr);
    ptr += ((size_t)B * 4 + 255) & ~size_t(255); // <= 8 KiB
    float* d_y_tmp = reinterpret_cast<float*>(ptr);
    ptr += ((size_t)B * qwen4::HIDDEN * 4 + 255) & ~size_t(255); // <= 16 MiB

    const size_t expert_slot_bytes = qwen4::kW13CodeStride + qwen4::kW13ScaleStride +
                                     qwen4::kW2CodeStride + qwen4::kW2ScaleStride;
    size_t used = (size_t)(ptr - reinterpret_cast<uint8_t*>(stage_vram));
    if (stage_bytes < used) {
        fprintf(stderr, "[moe] q4_moe_prefill_staged: stage_bytes=%zu < required=%zu\n", stage_bytes, used);
        std::exit(1);
    }
    size_t avail = stage_bytes - used;
    int ring_n = (int)(avail / expert_slot_bytes);
    if (ring_n > PF_MAX_RING) ring_n = PF_MAX_RING;
    const bool can_stage = (n_host > 0) && is_on_host && (ring_n >= 2);

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_list, flat_tok, (size_t)running * 4, cudaMemcpyHostToDevice, cs));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_wt_list, flat_wt, (size_t)running * 4, cudaMemcpyHostToDevice, cs));

    // R2a: Enqueue x_f16 D2H on compute_stream BEFORE Bank-B kernels (runs full-duplex with ds H2D!)
    if (n_cpu > 0) {
        if (use_compact_cpu_x) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_cpu_toks, g_pf_h_cpu_toks, (size_t)n_cpu_toks * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
            dim3 gg(qwen4::HIDDEN / 8 / 256, n_cpu_toks);
            qwen4::moe_gather_x_f16_k<<<gg, 256, 0, cs>>>(
                reinterpret_cast<const __half*>(x_f16), d_cpu_toks, d_x_gather, n_cpu_toks);
            Q4_CUDA_CHECK(cudaMemcpyAsync(g_pf_h_cpu_x, d_x_gather, (size_t)n_cpu_toks * qwen4::HIDDEN * sizeof(uint16_t), cudaMemcpyDeviceToHost, cs));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(g_pf_h_cpu_x, x_f16, (size_t)B * qwen4::HIDDEN * sizeof(uint16_t), cudaMemcpyDeviceToHost, cs));
        }
        Q4_CUDA_CHECK(cudaEventRecord(g_pf_ev_x_d2h, cs));
    }

    static int direct_tc_max = -1;
    if (direct_tc_max < 0) {
        const char* e = std::getenv("SQUID_MOE_DIRECT_TC_MAX");
        direct_tc_max = (e && e[0]) ? std::atoi(e) : 64;
    }

    auto run_expert_prefill = [&](const uint8_t* w13c, const uint8_t* w13s,
                                  const uint8_t* w2c, const uint8_t* w2s,
                                  int e, int off, int cnt, bool weights_in_vram) {
        if (weights_in_vram && cnt < direct_tc_max) {
            // Direct-NVFP4 Fused Tensor Core path for bandwidth-bound experts (cnt < 64):
            // 0 d_w_f16 traffic, 0 gather/scatter kernels, replaces both scalar cnt<16 & small-cnt cuBLAS!
            const __half* xh = reinterpret_cast<const __half*>(x_f16);
            if (cnt <= 8) {
                dim3 g13(qwen4::INTERMEDIATE / 16, 1);
                qwen4::moe_prefill_w13_nvfp4_tc_k<1, 4><<<g13, 128, 0, cs>>>(
                    w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1],
                    xh, d_tok_list + off, cnt, d_act);
                qwen4::moe_act_f32_to_f16_dynscale_k<<<cnt, 256, 0, cs>>>(
                    d_act, d_act_f16, d_act_scale, cnt);
                dim3 g2(qwen4::HIDDEN / 32, 1);
                qwen4::moe_prefill_w2_nvfp4_tc_k<1, 4><<<g2, 128, 0, cs>>>(
                    w2c, w2s, h_es2[e], d_act_f16, d_act_scale,
                    d_tok_list + off, d_wt_list + off, cnt, y_out_f32);
            } else if (cnt <= 16) {
                dim3 g13(qwen4::INTERMEDIATE / 16, 1);
                qwen4::moe_prefill_w13_nvfp4_tc_k<2, 2><<<g13, 128, 0, cs>>>(
                    w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1],
                    xh, d_tok_list + off, cnt, d_act);
                qwen4::moe_act_f32_to_f16_dynscale_k<<<cnt, 256, 0, cs>>>(
                    d_act, d_act_f16, d_act_scale, cnt);
                dim3 g2(qwen4::HIDDEN / 32, 1);
                qwen4::moe_prefill_w2_nvfp4_tc_k<2, 2><<<g2, 128, 0, cs>>>(
                    w2c, w2s, h_es2[e], d_act_f16, d_act_scale,
                    d_tok_list + off, d_wt_list + off, cnt, y_out_f32);
            } else {
                const int ny = (cnt + 31) >> 5;
                dim3 g13(qwen4::INTERMEDIATE / 16, ny);
                qwen4::moe_prefill_w13_nvfp4_tc_k<4, 1><<<g13, 128, 0, cs>>>(
                    w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1],
                    xh, d_tok_list + off, cnt, d_act);
                qwen4::moe_act_f32_to_f16_dynscale_k<<<cnt, 256, 0, cs>>>(
                    d_act, d_act_f16, d_act_scale, cnt);
                dim3 g2(qwen4::HIDDEN / 32, ny);
                qwen4::moe_prefill_w2_nvfp4_tc_k<4, 1><<<g2, 128, 0, cs>>>(
                    w2c, w2s, h_es2[e], d_act_f16, d_act_scale,
                    d_tok_list + off, d_wt_list + off, cnt, y_out_f32);
            }
            return;
        }
        if (cnt >= 16) {
            // cuBLAS FP16 Tensor Core path for compute-bound heavy experts (cnt >= 64)
            dim3 gg(qwen4::HIDDEN / 8 / 256, cnt);
            qwen4::moe_gather_x_f16_k<<<gg, 256, 0, cs>>>(
                reinterpret_cast<const __half*>(x_f16), d_tok_list + off, d_x_gather, cnt);

            size_t nb13 = (size_t)(2 * qwen4::INTERMEDIATE) * (qwen4::HIDDEN / 16);
            qwen4::moe_dequant_nvfp4_f16_k<<<(int)((nb13 + 255) / 256), 256, 0, cs>>>(
                w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1], qwen4::INTERMEDIATE,
                d_w_f16, 2 * qwen4::INTERMEDIATE, qwen4::HIDDEN);
            qwen4::cublas_gemm_f16_f32(
                d_w_f16, d_x_gather, d_gu_f32, 2 * qwen4::INTERMEDIATE, cnt, qwen4::HIDDEN,
                2 * qwen4::INTERMEDIATE, false, cs);

            qwen4::moe_swiglu_dynscale_k<<<cnt, 256, 0, cs>>>(d_gu_f32, d_act_f16, d_act_scale, cnt);

            size_t nb2 = (size_t)qwen4::HIDDEN * (qwen4::INTERMEDIATE / 16);
            qwen4::moe_dequant_nvfp4_f16_k<<<(int)((nb2 + 255) / 256), 256, 0, cs>>>(
                w2c, w2s, h_es2[e], h_es2[e], qwen4::HIDDEN,
                d_w_f16, qwen4::HIDDEN, qwen4::INTERMEDIATE);
            qwen4::cublas_gemm_f16_f32(
                d_w_f16, d_act_f16, d_y_tmp, qwen4::HIDDEN, cnt, qwen4::INTERMEDIATE,
                qwen4::HIDDEN, false, cs);

            dim3 gsc(qwen4::HIDDEN / 4 / 256, cnt);
            qwen4::moe_scatter_add_scaled_k<<<gsc, 256, 0, cs>>>(
                d_y_tmp, d_tok_list + off, d_wt_list + off, d_act_scale, y_out_f32, cnt);
            return;
        }
        // Rare host-UVA fallback for cnt < 16 (cp.async requires device VRAM)
        int n_tiles = (cnt + qwen4::PREFILL_TOK_TILE - 1) / qwen4::PREFILL_TOK_TILE;
        dim3 gup(qwen4::INTERMEDIATE / 4, n_tiles);
        qwen4::moe_single_expert_up_k<<<gup, 128, 0, cs>>>(
            w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1],
            reinterpret_cast<const __half*>(x_f16), d_tok_list + off, cnt, d_act);
        dim3 gdn(qwen4::HIDDEN / 4, n_tiles);
        qwen4::moe_single_expert_down_add_k<<<gdn, 128, 0, cs>>>(
            w2c, w2s, h_es2[e], d_act, d_tok_list + off, d_wt_list + off, cnt, y_out_f32);
    };

    if (can_stage && !g_pf_ev_copy[0]) {
        for (int i = 0; i < PF_MAX_RING; ++i) {
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&g_pf_ev_copy[i], cudaEventDisableTiming));
            Q4_CUDA_CHECK(cudaEventCreateWithFlags(&g_pf_ev_comp[i], cudaEventDisableTiming));
        }
    }

    auto stage_expert_async = [&](int slot, int e) {
        uint8_t* dst = ptr + (size_t)slot * expert_slot_bytes;
        uint8_t* d_w13c = dst;
        uint8_t* d_w13s = d_w13c + qwen4::kW13CodeStride;
        uint8_t* d_w2c  = d_w13s + qwen4::kW13ScaleStride;
        uint8_t* d_w2s  = d_w2c  + qwen4::kW2CodeStride;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_w13c, w13_bank->data   + (size_t)e * qwen4::kW13CodeStride,  qwen4::kW13CodeStride,  cudaMemcpyDefault, ds));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_w13s, w13_bank->scales + (size_t)e * qwen4::kW13ScaleStride, qwen4::kW13ScaleStride, cudaMemcpyDefault, ds));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_w2c,  w2_bank->data    + (size_t)e * qwen4::kW2CodeStride,   qwen4::kW2CodeStride,   cudaMemcpyDefault, ds));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_w2s,  w2_bank->scales  + (size_t)e * qwen4::kW2ScaleStride,  qwen4::kW2ScaleStride,  cudaMemcpyDefault, ds));
        Q4_CUDA_CHECK(cudaEventRecord(g_pf_ev_copy[slot], ds));
    };

    // 1. Pre-fill the entire ring buffer (up to 64 host experts!) on copy_stream IMMEDIATELY
    //    so PCIe runs at 100% continuous line rate while GPU computes ALL Bank-B VRAM experts!
    const int prefill_n = can_stage ? (n_host < ring_n ? n_host : ring_n) : 0;
    for (int hi = 0; hi < prefill_n; ++hi) {
        stage_expert_async(hi, host_e[hi]);
    }

    // 2. Run ALL VRAM-resident & persistent Bank-B experts directly from VRAM (0 PCIe traffic!)
    for (int vi = 0; vi < n_vram; ++vi) {
        int e = vram_e[vi];
        int off = vram_off[vi];
        int cnt = vram_cnt[vi];
        int bs = vram_slot[vi];
        const uint8_t *w13c, *w13s, *w2c, *w2s;
        if (bs >= 0) {
            w13c = cache_w13_b + (size_t)bs * qwen4::kW13CodeStride;
            w13s = cache_s13_b + (size_t)bs * qwen4::kW13ScaleStride;
            w2c  = cache_w2_b  + (size_t)bs * qwen4::kW2CodeStride;
            w2s  = cache_s2_b  + (size_t)bs * qwen4::kW2ScaleStride;
        } else {
            w13c = w13_bank->data   + (size_t)e * qwen4::kW13CodeStride;
            w13s = w13_bank->scales + (size_t)e * qwen4::kW13ScaleStride;
            w2c  = w2_bank->data    + (size_t)e * qwen4::kW2CodeStride;
            w2s  = w2_bank->scales  + (size_t)e * qwen4::kW2ScaleStride;
        }
        run_expert_prefill(w13c, w13s, w2c, w2s, e, off, cnt, true);
    }

    // R2a: Wait ONLY for x_f16 D2H event (already overlapped with Bank-B kernel launches + ds ring fill!)
    //      and launch 8-thread AVX-512 CPU MoE asynchronously in parallel with GPU Bank-B/xpf/host ring!
    bool cpu_submitted = false;
    if (n_cpu > 0) {
        Q4_CUDA_CHECK(cudaEventSynchronize(g_pf_ev_x_d2h));
        cpu_submitted = (q4_cpu_moe_prefill_submit(
            cpu_layer,
            g_pf_h_cpu_x,
            n_cpu_toks,
            g_pf_h_cpu_flat_tok,
            g_pf_h_cpu_flat_wt,
            g_pf_cpu_experts,
            n_cpu,
            g_pf_h_cpu_y
        ) != 0);
    }

    // 2b. Run incoming cross-layer prefetched experts (already finished on ds during L+1 non-MoE!)
    //     Sorted descending by token count so heavy cuBLAS GEMMs keep GPU saturated while ds fills ring!
    if (g_xpf_active) {
        Q4_CUDA_CHECK(cudaStreamWaitEvent(cs, g_xpf_ev_done, 0));
    }
    if (use_incoming_xpf) {
        for (int xi = 0; xi < n_xpf; ++xi) {
            int e = xpf_e[xi];
            int off = xpf_off[xi];
            int cnt = xpf_cnt[xi];
            int ps = xpf_slot[xi];
            const uint8_t* src = g_xpf_vram + (size_t)ps * expert_slot_bytes;
            const uint8_t* w13c = src;
            const uint8_t* w13s = w13c + qwen4::kW13CodeStride;
            const uint8_t* w2c  = w13s + qwen4::kW13ScaleStride;
            const uint8_t* w2s  = w2c  + qwen4::kW2CodeStride;
            run_expert_prefill(w13c, w13s, w2c, w2s, e, off, cnt, true);
        }
    }
    if (g_xpf_next_armed || g_xpf_active) {
        ensure_xpf_events();
        Q4_CUDA_CHECK(cudaEventRecord(g_xpf_ev_free, cs));
    }
    g_xpf_active = false;
    g_xpf_w13_key = nullptr;
    g_xpf_vram = nullptr;

    // 3. Consume host experts from the ring buffer & refill freed slots asynchronously
    for (int hi = 0; hi < n_host; ++hi) {
        int e = host_e[hi];
        int off = host_off[hi];
        int cnt = host_cnt[hi];
        const uint8_t *w13c, *w13s, *w2c, *w2s;
        int slot = 0;

        if (can_stage) {
            slot = hi % ring_n;
            Q4_CUDA_CHECK(cudaStreamWaitEvent(cs, g_pf_ev_copy[slot], 0));
            uint8_t* src = ptr + (size_t)slot * expert_slot_bytes;
            w13c = src;
            w13s = w13c + qwen4::kW13CodeStride;
            w2c  = w13s + qwen4::kW13ScaleStride;
            w2s  = w2c  + qwen4::kW2CodeStride;
        } else {
            w13c = w13_bank->data   + (size_t)e * qwen4::kW13CodeStride;
            w13s = w13_bank->scales + (size_t)e * qwen4::kW13ScaleStride;
            w2c  = w2_bank->data    + (size_t)e * qwen4::kW2CodeStride;
            w2s  = w2_bank->scales  + (size_t)e * qwen4::kW2ScaleStride;
        }

        run_expert_prefill(w13c, w13s, w2c, w2s, e, off, cnt, can_stage);

        if (can_stage) {
            Q4_CUDA_CHECK(cudaEventRecord(g_pf_ev_comp[slot], cs));
            int next_hi = hi + ring_n;
            if (next_hi < n_host) {
                Q4_CUDA_CHECK(cudaStreamWaitEvent(ds, g_pf_ev_comp[slot], 0));
                stage_expert_async(slot, host_e[next_hi]);
            }
        }
    }

    // R2a: Collect CPU partial outputs BEFORE Step 4 (L+1 xpf) so H2D copy gets immediate copy-engine priority!
    if (cpu_submitted) {
        const uint64_t tw0 = cpu_debug ? pf_mono_ns() : 0;
        q4_cpu_moe_prefill_wait();
        const uint64_t tw1 = cpu_debug ? pf_mono_ns() : 0;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_y_tmp, g_pf_h_cpu_y, (size_t)n_cpu_toks * qwen4::HIDDEN * sizeof(float), cudaMemcpyHostToDevice, cs));
        dim3 gadd(qwen4::HIDDEN / 4 / 256, n_cpu_toks);
        qwen4::moe_add_compact_f32_k<<<gadd, 256, 0, cs>>>(
            d_y_tmp, use_compact_cpu_x ? d_cpu_toks : nullptr, y_out_f32, n_cpu_toks);
        if (cpu_debug) {
            static uint64_t dbg_layers = 0, dbg_cpu_e = 0, dbg_gpu_e = 0, dbg_vram_e = 0, dbg_xpf_e = 0;
            static uint64_t dbg_cpu_pairs = 0, dbg_wait_ns = 0, dbg_toks_sum = 0;
            static uint64_t dbg_h4 = 0, dbg_h8 = 0, dbg_h12 = 0, dbg_h16 = 0, dbg_hgt = 0;
            dbg_layers++;
            dbg_cpu_e += (uint64_t)n_cpu;
            dbg_gpu_e += (uint64_t)n_host;
            dbg_vram_e += (uint64_t)n_vram;
            dbg_xpf_e += (uint64_t)n_xpf;
            dbg_toks_sum += (uint64_t)n_cpu_toks;
            dbg_wait_ns += (tw1 - tw0);
            for (int ci = 0; ci < n_cpu; ++ci) {
                int c = g_pf_cpu_experts[ci].cnt;
                dbg_cpu_pairs += (uint64_t)c;
                if (c <= 4) dbg_h4++; else if (c <= 8) dbg_h8++; else if (c <= 12) dbg_h12++; else if (c <= 16) dbg_h16++; else dbg_hgt++;
            }
            for (int hi = 0; hi < n_host; ++hi) {
                int c = host_cnt[hi];
                if (c <= 4) dbg_h4++; else if (c <= 8) dbg_h8++; else if (c <= 12) dbg_h12++; else if (c <= 16) dbg_h16++; else dbg_hgt++;
            }
            if (dbg_layers % 40 == 0) {
                fprintf(stderr,
                    "[r2a] B=%d cnt_max=%d bal=%d | avg/L: vram=%.1f xpf=%.1f gpu=%.1f cpu=%.1f (avg_cnt=%.1f toks=%.0f) | wait=%.2fms | uncached_hist[<=4:%llu 5..8:%llu 9..12:%llu 13..16:%llu >16:%llu]\n",
                    B, cpu_cnt_max, cpu_balance,
                    (double)dbg_vram_e / 40.0, (double)dbg_xpf_e / 40.0, (double)dbg_gpu_e / 40.0, (double)dbg_cpu_e / 40.0,
                    dbg_cpu_e ? (double)dbg_cpu_pairs / (double)dbg_cpu_e : 0.0,
                    (double)dbg_toks_sum / 40.0,
                    (double)dbg_wait_ns / 1e6,
                    (unsigned long long)dbg_h4, (unsigned long long)dbg_h8, (unsigned long long)dbg_h12,
                    (unsigned long long)dbg_h16, (unsigned long long)dbg_hgt);
                dbg_cpu_e = dbg_gpu_e = dbg_vram_e = dbg_xpf_e = dbg_cpu_pairs = dbg_wait_ns = dbg_toks_sum = 0;
                dbg_h4 = dbg_h8 = dbg_h12 = dbg_h16 = dbg_hgt = 0;
            }
        }
    } else if (n_cpu > 0) {
        // Defensive fallback if CPU submit unexpectedly declined: execute those experts on GPU
        for (int ci = 0; ci < n_cpu; ++ci) {
            int e = g_pf_cpu_experts[ci].expert;
            int off = g_pf_cpu_orig_off[ci];
            int cnt = g_pf_cpu_experts[ci].cnt;
            const uint8_t* w13c = w13_bank->data   + (size_t)e * qwen4::kW13CodeStride;
            const uint8_t* w13s = w13_bank->scales + (size_t)e * qwen4::kW13ScaleStride;
            const uint8_t* w2c  = w2_bank->data    + (size_t)e * qwen4::kW2CodeStride;
            const uint8_t* w2s  = w2_bank->scales  + (size_t)e * qwen4::kW2ScaleStride;
            run_expert_prefill(w13c, w13s, w2c, w2s, e, off, cnt, false);
        }
    }

    // 4. Window-matched cross-layer L+1 PCIe prefetch (16 GDN / 24 QSA):
    //    Fits strictly inside Layer L+1's HC/GDN/QSA/Router/Shared window so ds finishes BEFORE L+1 D2H!
    if (g_xpf_next_armed && copy_stream != nullptr && g_xpf_next_on_host != 0 &&
        g_xpf_next_vram != nullptr && g_xpf_next_bytes >= expert_slot_bytes)
    {
        static int xpf_env_cap = -2;
        if (xpf_env_cap == -2) {
            const char* env = std::getenv("SQUID_PREFILL_XPF_MAX");
            xpf_env_cap = (env && env[0]) ? std::atoi(env) : -1;
        }
        int max_pf = (int)(g_xpf_next_bytes / expert_slot_bytes);
        if (max_pf > g_xpf_next_max) max_pf = g_xpf_next_max;
        if (xpf_env_cap >= 0 && max_pf > xpf_env_cap) max_pf = xpf_env_cap;
        if (max_pf > PF_XPF_CAP) max_pf = PF_XPF_CAP;
        if (max_pf > 0) {
            ensure_xpf_events();
            int cand[qwen4::NUM_EXPERTS];
            int n_cand = 0;
            for (int e = 0; e < qwen4::NUM_EXPERTS; ++e) {
                bool in_bank_b = false;
                if (g_xpf_next_smap) {
                    int32_t code = g_xpf_next_smap[e];
                    if (code >= 0 && (code & qwen4::MOE_BANK2_TAG)) in_bank_b = true;
                }
                if (!in_bank_b) cand[n_cand++] = e;
            }
            if (g_xpf_next_prior && n_cand > max_pf) {
                for (int i = 1; i < n_cand; ++i) {
                    int ke = cand[i];
                    float kp = g_xpf_next_prior[ke];
                    int j = i - 1;
                    while (j >= 0 && g_xpf_next_prior[cand[j]] < kp) {
                        cand[j + 1] = cand[j];
                        --j;
                    }
                    cand[j + 1] = ke;
                }
            }
            int n_pf = (n_cand < max_pf) ? n_cand : max_pf;
            if (n_pf > 0) {
                for (int e = 0; e < qwen4::NUM_EXPERTS; ++e) g_xpf_slot[e] = -1;
                Q4_CUDA_CHECK(cudaStreamWaitEvent(ds, g_xpf_ev_free, 0));
                for (int k = 0; k < n_pf; ++k) {
                    int e = cand[k];
                    uint8_t* dst = g_xpf_next_vram + (size_t)k * expert_slot_bytes;
                    uint8_t* d_w13c = dst;
                    uint8_t* d_w13s = d_w13c + qwen4::kW13CodeStride;
                    uint8_t* d_w2c  = d_w13s + qwen4::kW13ScaleStride;
                    uint8_t* d_w2s  = d_w2c  + qwen4::kW2CodeStride;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_w13c, g_xpf_next_w13->data   + (size_t)e * qwen4::kW13CodeStride,  qwen4::kW13CodeStride,  cudaMemcpyDefault, ds));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_w13s, g_xpf_next_w13->scales + (size_t)e * qwen4::kW13ScaleStride, qwen4::kW13ScaleStride, cudaMemcpyDefault, ds));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_w2c,  g_xpf_next_w2->data    + (size_t)e * qwen4::kW2CodeStride,   qwen4::kW2CodeStride,   cudaMemcpyDefault, ds));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_w2s,  g_xpf_next_w2->scales  + (size_t)e * qwen4::kW2ScaleStride,  qwen4::kW2ScaleStride,  cudaMemcpyDefault, ds));
                    g_xpf_slot[e] = (int16_t)k;
                }
                Q4_CUDA_CHECK(cudaEventRecord(g_xpf_ev_done, ds));
                g_xpf_active = true;
                g_xpf_w13_key = g_xpf_next_w13->data;
                g_xpf_vram = g_xpf_next_vram;
            }
        }
    }
    g_xpf_next_armed = false;
}

void q4_route_trace_accum(const int32_t* topk_ids, uint32_t* counts_dev, int B, void* stream) {
    int n = B * qwen4::TOP_K;
    qwen4::route_trace_accum_k<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>(topk_ids, counts_dev, n);
}

} // extern "C"
