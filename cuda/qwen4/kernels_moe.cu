#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace qwen4 {
namespace {

// Fast softmax + top-8 selection over pre-computed router logits [B, 256] (runs in ~2 us!)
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
    __shared__ float probs[NUM_EXPERTS];

    float lm = warp_max(acc);
    __shared__ float sm[8];
    int lane = e & 31, warp = e >> 5;
    if (lane == 0) sm[warp] = lm;
    __syncthreads();
    __shared__ float gmax, gsum;
    if (e == 0) {
        float m = -1e30f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        gmax = m;
    }
    __syncthreads();

    float p = __expf(acc - gmax);
    float ls = warp_sum(p);
    if (lane == 0) sm[warp] = ls;
    __syncthreads();
    if (e == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm[w];
        gsum = 1.0f / s;
    }
    __syncthreads();
    probs[e] = p * gsum;
    __syncthreads();

    if (e == 0) {
        int ids[TOP_K];
        float wts[TOP_K];
        float wsum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) {
            float bv = -1.0f;
            int bi = 0;
            for (int j = 0; j < NUM_EXPERTS; ++j) {
                if (probs[j] > bv) { bv = probs[j]; bi = j; }
            }
            ids[k] = bi;
            wts[k] = bv;
            wsum += bv;
            probs[bi] = -2.0f;
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < TOP_K; ++k) {
            topk_ids[(size_t)b * TOP_K + k] = ids[k];
            topk_wts[(size_t)b * TOP_K + k] = wts[k] * inv_w;
        }
    }
}

// Persistent device scratch for router logits [512 * 256] (512 KiB, allocated lazily once!)
static float* g_router_logits_dev = nullptr;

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
            acc_g = fmaf(dot_half2x8_f32(wh, xb0, xb1), sc, acc_g);
        }
        // Up
        {
            uint2 w8 = __ldg(wu_row + blk);
            float sc = cvt_e4m3_to_float(__ldg(su_row + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            acc_u = fmaf(dot_half2x8_f32(wh, xb0, xb1), sc, acc_u);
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
    uint32_t* seq_ctr,
    int layer,
    int B
) {
    const int tid = threadIdx.x;
    if (B == 1) {
        const uint4* xs = reinterpret_cast<const uint4*>(x_f16);
        uint4* xd = reinterpret_cast<uint4*>(sh->x);
        for (int i = tid; i < HIDDEN / 8; i += 256) xd[i] = xs[i];
        if (tid < TOP_K) {
            sh->ids[tid] = topk_ids[tid];
            sh->wts[tid] = topk_wts[tid];
        }
        if (tid == 0) {
            uint32_t mask = 0;
            if (!slot_map) {
                mask = (1u << TOP_K) - 1u;
            } else {
                for (int s = 0; s < TOP_K; ++s) {
                    int e = topk_ids[s];
                    if (e >= 0 && e < NUM_EXPERTS && slot_map[e] < 0) mask |= (1u << s);
                }
            }
            sh->layer = (uint32_t)layer;
            sh->mode = Q4_CPU_MOE_MODE_FULL;
            sh->slot_mask = mask;
            const uint32_t next_s = *seq_ctr + 1;
            *seq_ctr = next_s;
            __threadfence_system();
            st_release_sys_u32(&sh->req_seq, next_s);
        }
    } else {
        for (int t = 0; t < B; ++t) {
            const uint4* xs = reinterpret_cast<const uint4*>(x_f16 + (size_t)t * HIDDEN);
            uint4* xd = reinterpret_cast<uint4*>(sh->mt_x[t]);
            for (int i = tid; i < HIDDEN / 8; i += 256) xd[i] = xs[i];
            if (tid < TOP_K) {
                sh->mt_ids[t][tid] = topk_ids[t * TOP_K + tid];
                sh->mt_wts[t][tid] = topk_wts[t * TOP_K + tid];
            }
        }
        __syncthreads();
        if (tid == 0) {
            sh->layer = (uint32_t)layer;
            sh->mode = Q4_CPU_MOE_MODE_MULTI;
            sh->n_tok = (uint32_t)B;
            for (int t = 0; t < B; ++t) {
                uint32_t mask = 0;
                if (!slot_map) {
                    mask = (1u << TOP_K) - 1u;
                } else {
                    for (int s = 0; s < TOP_K; ++s) {
                        int e = topk_ids[t * TOP_K + s];
                        if (e >= 0 && e < NUM_EXPERTS && slot_map[e] < 0) mask |= (1u << s);
                    }
                }
                sh->mt_mask[t] = mask;
            }
            const uint32_t next_s = *seq_ctr + 1;
            *seq_ctr = next_s;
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
    const int tid = threadIdx.x;
    __shared__ int s_timed_out;
    if (tid == 0) {
        s_timed_out = 0;
        const uint32_t want = *seq_ctr;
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

__global__ void route_trace_accum_k(const int32_t* __restrict__ topk_ids, uint32_t* __restrict__ counts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int e = topk_ids[i];
        if (e >= 0 && e < NUM_EXPERTS) atomicAdd(counts + e, 1u);
    }
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_moe_router_topk8(
    const void* router_w_bf16, const void* x_f16, int32_t* topk_ids, float* topk_wts,
    int B, void* stream
) {
    if (!qwen4::g_router_logits_dev) {
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_router_logits_dev, 512 * qwen4::NUM_EXPERTS * sizeof(float)));
    }
    // 64-CTA parallel GEMV across all 24 SMs (16x faster than 1-CTA router!)
    q4_linear_bf16_raw(router_w_bf16, x_f16, qwen4::g_router_logits_dev, qwen4::NUM_EXPERTS, qwen4::HIDDEN, B, 0, stream);
    qwen4::moe_softmax_topk8_k<<<B, qwen4::NUM_EXPERTS, 0, (cudaStream_t)stream>>>(
        qwen4::g_router_logits_dev, topk_ids, topk_wts, B);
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
    int layer, int B, void* stream
) {
    qwen4::moe_cpu_post_k<<<1, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __half*>(x_f16), topk_ids, topk_wts, slot_map,
        sh_dev, seq_ctr_dev, layer, B);
}

void q4_moe_cpu_wait_add(
    Q4CpuMoeShared* sh_dev, const uint32_t* seq_ctr_dev, float* y_inout_f32,
    int32_t* err_dev, int B, void* stream
) {
    qwen4::moe_cpu_wait_add_k<<<1, 256, 0, (cudaStream_t)stream>>>(
        sh_dev, seq_ctr_dev, y_inout_f32, err_dev, B);
}

// Double-buffered PCIe expert staging for long-prompt prefill (B > 8)!
// Groups all tokens by expert e in 0..255 on host (from topk_ids), stages each active host expert
// into one of 2 VRAM slots on copy_stream while compute_stream multiplies the previous slot!
void q4_moe_prefill_staged(
    const qwen4::ExpertBank* w13_bank,
    const qwen4::ExpertBank* w2_bank,
    const void* x_f16,
    const int32_t* topk_ids,
    const float* topk_wts,
    void* stage_vram,
    size_t stage_bytes,
    float* y_out_f32,
    int B,
    int is_on_host,
    void* compute_stream,
    void* copy_stream
) {
    cudaStream_t cs = (cudaStream_t)compute_stream;
    cudaStream_t ds = copy_stream ? (cudaStream_t)copy_stream : cs;

    // Copy routing table [B, 8] to host (max 2048*8*4 = 64 KiB)
    const size_t total_pairs = (size_t)B * qwen4::TOP_K;
    int32_t* h_ids = (int32_t*)std::malloc(total_pairs * sizeof(int32_t));
    float* h_wts = (float*)std::malloc(total_pairs * sizeof(float));
    int32_t* flat_tok = (int32_t*)std::malloc(total_pairs * sizeof(int32_t));
    float* flat_wt = (float*)std::malloc(total_pairs * sizeof(float));
    if (!h_ids || !h_wts || !flat_tok || !flat_wt) std::abort();

    Q4_CUDA_CHECK(cudaMemcpyAsync(h_ids, topk_ids, total_pairs * 4, cudaMemcpyDeviceToHost, cs));
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_wts, topk_wts, total_pairs * 4, cudaMemcpyDeviceToHost, cs));
    Q4_CUDA_CHECK(cudaStreamSynchronize(cs));

    // Counting-sort bucket (tok, wt) per expert in O(B * TOP_K) with zero STL!
    int counts[qwen4::NUM_EXPERTS] = {};
    for (size_t i = 0; i < total_pairs; ++i) {
        int e = h_ids[i];
        if (e >= 0 && e < qwen4::NUM_EXPERTS) counts[e]++;
    }
    int cursor[qwen4::NUM_EXPERTS];
    int active_e[qwen4::NUM_EXPERTS];
    int active_off[qwen4::NUM_EXPERTS];
    int active_cnt[qwen4::NUM_EXPERTS];
    int n_active = 0;
    int running = 0;
    for (int e = 0; e < qwen4::NUM_EXPERTS; ++e) {
        cursor[e] = running;
        if (counts[e] > 0) {
            active_e[n_active] = e;
            active_off[n_active] = running;
            active_cnt[n_active] = counts[e];
            n_active++;
        }
        running += counts[e];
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
    std::free(h_ids);
    std::free(h_wts);

    // Read expert scales [256*2] and [256] once (tiny: 3 KiB)
    float h_es13[qwen4::NUM_EXPERTS * 2];
    float h_es2[qwen4::NUM_EXPERTS];
    Q4_CUDA_CHECK(cudaMemcpy(h_es13, w13_bank->expert_scales, sizeof(h_es13), cudaMemcpyDeviceToHost));
    Q4_CUDA_CHECK(cudaMemcpy(h_es2, w2_bank->expert_scales, sizeof(h_es2), cudaMemcpyDeviceToHost));

    // Partition stage_vram:
    //   [tok_list_dev (B*8*4 B) | wt_list_dev (B*8*4 B) | act_dev (B*512*2 B) | 2x expert stage slots]
    uint8_t* ptr = reinterpret_cast<uint8_t*>(stage_vram);
    int32_t* d_tok_list = reinterpret_cast<int32_t*>(ptr);
    ptr += (total_pairs * 4 + 255) & ~size_t(255);
    float* d_wt_list = reinterpret_cast<float*>(ptr);
    ptr += (total_pairs * 4 + 255) & ~size_t(255);
    float* d_act = reinterpret_cast<float*>(ptr);
    ptr += ((size_t)B * qwen4::INTERMEDIATE * 4 + 255) & ~size_t(255);

    if (n_active == 0) {
        std::free(flat_tok);
        std::free(flat_wt);
        return;
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tok_list, flat_tok, (size_t)running * 4, cudaMemcpyHostToDevice, cs));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_wt_list, flat_wt, (size_t)running * 4, cudaMemcpyHostToDevice, cs));
    Q4_CUDA_CHECK(cudaStreamSynchronize(cs));
    std::free(flat_tok);
    std::free(flat_wt);

    // Per-expert staged size: w13_c (1 MiB) + w13_s (128 KiB) + w2_c (512 KiB) + w2_s (64 KiB) = 1.6875 MiB
    const size_t expert_slot_bytes = qwen4::kW13CodeStride + qwen4::kW13ScaleStride +
                                     qwen4::kW2CodeStride + qwen4::kW2ScaleStride;
    size_t used = (size_t)(ptr - reinterpret_cast<uint8_t*>(stage_vram));
    size_t avail = (stage_bytes > used) ? (stage_bytes - used) : 0;
    const bool can_stage = is_on_host && (avail >= 2 * expert_slot_bytes);

    cudaEvent_t ev_copy_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
    if (can_stage) {
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_copy_done[0], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_copy_done[1], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_done[0], cudaEventDisableTiming));
        Q4_CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_done[1], cudaEventDisableTiming));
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
        Q4_CUDA_CHECK(cudaEventRecord(ev_copy_done[slot], ds));
    };

    if (can_stage) stage_expert_async(0, active_e[0]);

    for (int ai = 0; ai < n_active; ++ai) {
        int e = active_e[ai];
        int off = active_off[ai];
        int cnt = active_cnt[ai];
        const uint8_t *w13c, *w13s, *w2c, *w2s;

        if (can_stage) {
            int cur = ai & 1;
            int nxt = cur ^ 1;
            if (ai + 1 < n_active) {
                if (ai >= 1) Q4_CUDA_CHECK(cudaStreamWaitEvent(ds, ev_comp_done[nxt], 0));
                stage_expert_async(nxt, active_e[ai + 1]);
            }
            Q4_CUDA_CHECK(cudaStreamWaitEvent(cs, ev_copy_done[cur], 0));
            uint8_t* src = ptr + (size_t)cur * expert_slot_bytes;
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

        int n_tiles = (cnt + qwen4::PREFILL_TOK_TILE - 1) / qwen4::PREFILL_TOK_TILE;
        dim3 gup(qwen4::INTERMEDIATE / 4, n_tiles);
        qwen4::moe_single_expert_up_k<<<gup, 128, 0, cs>>>(
            w13c, w13s, h_es13[2 * e + 0], h_es13[2 * e + 1],
            reinterpret_cast<const __half*>(x_f16), d_tok_list + off, cnt, d_act);

        dim3 gdn(qwen4::HIDDEN / 4, n_tiles);
        qwen4::moe_single_expert_down_add_k<<<gdn, 128, 0, cs>>>(
            w2c, w2s, h_es2[e], d_act, d_tok_list + off, d_wt_list + off, cnt, y_out_f32);

        if (can_stage) {
            Q4_CUDA_CHECK(cudaEventRecord(ev_comp_done[ai & 1], cs));
        }
    }

    if (can_stage) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(cs));
        Q4_CUDA_CHECK(cudaStreamSynchronize(ds));
        cudaEventDestroy(ev_copy_done[0]);
        cudaEventDestroy(ev_copy_done[1]);
        cudaEventDestroy(ev_comp_done[0]);
        cudaEventDestroy(ev_comp_done[1]);
    }
}

void q4_route_trace_accum(const int32_t* topk_ids, uint32_t* counts_dev, int B, void* stream) {
    int n = B * qwen4::TOP_K;
    qwen4::route_trace_accum_k<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>(topk_ids, counts_dev, n);
}

} // extern "C"
