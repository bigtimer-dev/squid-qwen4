#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace qwen4 {
namespace {

// Zero-centered Grouped RMSNorm over HC_COUNT=4 streams of HIDDEN=2048 each (vectorized float4/half2!):
//   y[b, s, d] = (x[b, s, d] / sqrt(mean_d(x^2) + eps)) * (1.0 + w[s, d])
// Grid: (HC_COUNT, B), Block: 256 threads (each thread handles 2 float4s = 8 elements)
__global__ void __launch_bounds__(256)
grouped_rms_norm_f32_to_f16_k(
    const float* __restrict__ x,      // [B, 8192]
    const __nv_bfloat16* __restrict__ w, // [8192]
    __half* __restrict__ out_f16,     // [B, 8192]
    float* __restrict__ out_f32,      // optional [B, 8192]
    int B
) {
    int s = blockIdx.x; // 0..3
    int b = blockIdx.y;
    if (s >= HC_COUNT || b >= B) return;

    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)b * HC_DIM + (size_t)s * HIDDEN);
    const uint2* wr4 = reinterpret_cast<const uint2*>(w + (size_t)s * HIDDEN); // 4x bf16 = 8 bytes
    float4 v0 = xr4[threadIdx.x];
    float4 v1 = xr4[threadIdx.x + 256];
    float sum_sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)))
                 + fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)));
    sum_sq = warp_sum(sum_sq);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = sum_sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float ir = inv_rms;

    uint2* oh4 = reinterpret_cast<uint2*>(out_f16 + (size_t)b * HC_DIM + (size_t)s * HIDDEN);
    float4* of4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + (size_t)b * HC_DIM + (size_t)s * HIDDEN) : nullptr;

    auto emit4 = [&](int idx, float4 v) {
        uint2 wb = wr4[idx];
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wb);
        float2 w01 = __bfloat1622float2(bw[0]);
        float2 w23 = __bfloat1622float2(bw[1]);
        float y0 = v.x * ir * (1.0f + w01.x);
        float y1 = v.y * ir * (1.0f + w01.y);
        float y2 = v.z * ir * (1.0f + w23.x);
        float y3 = v.w * ir * (1.0f + w23.y);
        __half2 h01 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, y0)), fmaxf(-65504.0f, fminf(65504.0f, y1)));
        __half2 h23 = __floats2half2_rn(fmaxf(-65504.0f, fminf(65504.0f, y2)), fmaxf(-65504.0f, fminf(65504.0f, y3)));
        uint2 ho;
        ho.x = *reinterpret_cast<uint32_t*>(&h01);
        ho.y = *reinterpret_cast<uint32_t*>(&h23);
        oh4[idx] = ho;
        if (of4) of4[idx] = make_float4(y0, y1, y2, y3);
    };
    emit4(threadIdx.x, v0);
    emit4(threadIdx.x + 256, v1);
}

// Fused B=1..8 HC Down [256, 8192] NVFP4 + silu(./4)->f16 AND HC Inject [4, 8192] BF16 + 2*sigmoid(./4)!
// Grid: 128 + (inject ? 4 : 0) CTAs, Block: 128 threads (4 warps):
//   - Down (blockIdx.x < 128): 2 rows/CTA, 2 warps/row split-K (512 warps total, 5.33 waves on 24 SMs!)
//   - Inject (blockIdx.x >= 128): 1 row/CTA, 4 warps/row split-K (eliminates 1-CTA straggler!)
// Loads NVFP4/BF16 weights ONCE across all B tokens in registers!
template <int B_CONST>
__global__ void __launch_bounds__(128)
hc_down_and_inject_nvfp4_k(
    const uint8_t* __restrict__ wd_data,
    const uint8_t* __restrict__ wd_scales,
    float wd_gscale,
    const __nv_bfloat16* __restrict__ w_inj, // nullable
    const __half* __restrict__ h_norm,       // [B, 8192]
    __half* __restrict__ mid_f16_out,        // [B, 256]
    float* __restrict__ inj_f32_out          // [B, 4], nullable
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if (blockIdx.x >= (HC_LOWRANK / 2)) {
        if (!w_inj || !inj_f32_out) return;
        const int irow = blockIdx.x - (HC_LOWRANK / 2);
        if (irow >= HC_COUNT) return;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + (size_t)irow * HC_DIM);
        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;
        for (int v = threadIdx.x; v < (HC_DIM >> 3); v += 128) {
            uint4 wv = __ldg(w_row + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x_row = reinterpret_cast<const uint4*>(h_norm + (size_t)b * HC_DIM);
                uint4 xv = __ldg(x_row + v);
                const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xb[j]);
                    acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
                }
            }
        }
        __shared__ float sm_inj[B_CONST][4];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float ws = warp_sum(acc[b]);
            if (lane == 0) sm_inj[b][warp] = ws;
        }
        __syncthreads();
        if (threadIdx.x < B_CONST) {
            int b = threadIdx.x;
            float tot = sm_inj[b][0] + sm_inj[b][1] + sm_inj[b][2] + sm_inj[b][3];
            inj_f32_out[(size_t)b * HC_COUNT + irow] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
        return;
    }

    const int row_local = warp >> 1; // 0 or 1
    const int half_k = warp & 1;     // 0 or 1
    const int row = blockIdx.x * 2 + row_local;
    const uint2* w_row = reinterpret_cast<const uint2*>(wd_data + (size_t)row * (HC_DIM >> 1));
    const uint8_t* s_row = wd_scales + (size_t)row * (HC_DIM >> 4);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;
    for (int blk = (half_k << 5) + lane; blk < (HC_DIM >> 4); blk += 64) {
        uint2 w8 = __ldg(w_row + blk);
        float sc = cvt_e4m3_to_float(__ldg(s_row + blk));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        int koff = blk << 4;
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(h_norm + (size_t)b * HC_DIM + koff);
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            acc[b] = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, acc[b]);
        }
    }
    __shared__ float sm_dn[2][B_CONST][2];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float ws = warp_sum(acc[b]);
        if (lane == 0) sm_dn[row_local][b][half_k] = ws;
    }
    __syncthreads();
    if (half_k == 0 && lane < B_CONST) {
        int b = lane;
        float s = (sm_dn[row_local][b][0] + sm_dn[row_local][b][1]) * wd_gscale;
        mid_f16_out[(size_t)b * HC_LOWRANK + row] = f32_to_f16_safe(silu_f32(s * 0.25f));
    }
}

// Fused B=1..8 HC Up [8192, 256] NVFP4 + sigmoid(up) * h_norm mean across 4 streams -> x_out_f16 [B, 2048]!
// Grid: 256 CTAs (2048 / 8 dims), Block: 128 threads (8 half-warps of 16 lanes; 16 lanes * 16 = 256 K!).
// Loads wu weights ONCE across all B tokens -> 0 up_f32 memory traffic!
template <int B_CONST>
__global__ void __launch_bounds__(128)
hc_up_stream_mix_nvfp4_k(
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ mid_f16,  // [B, 256]
    const __half* __restrict__ h_norm,   // [B, 4, 2048]
    __half* __restrict__ x_out_f16       // [B, 2048]
) {
    int hw = threadIdx.x >> 4;   // 0..7 -> dim within CTA
    int lane = threadIdx.x & 15; // 0..15 -> 16 blocks of 16 = 256
    int d = blockIdx.x * 8 + hw;
    if (d >= HIDDEN) return;

    float mix_acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) mix_acc[b] = 0.0f;

    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        int row = s * HIDDEN + d;
        const uint2* w_row = reinterpret_cast<const uint2*>(wu_data + (size_t)row * (HC_LOWRANK >> 1));
        const uint8_t* s_row = wu_scales + (size_t)row * (HC_LOWRANK >> 4);
        uint2 w8 = __ldg(w_row + lane);
        float sc = cvt_e4m3_to_float(__ldg(s_row + lane));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            const uint4* x4 = reinterpret_cast<const uint4*>(mid_f16 + (size_t)b * HC_LOWRANK + (lane << 4));
            uint4 xv0 = __ldg(x4);
            uint4 xv1 = __ldg(x4 + 1);
            const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
            float u = half_warp_sum(dot_half2x8_hfma2(wh, xb0, xb1) * sc) * wu_gscale;
            if (lane == 0) {
                mix_acc[b] = fmaf(sigmoid_f32(u), __half2float(h_norm[(size_t)b * HC_DIM + row]), mix_acc[b]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            x_out_f16[(size_t)b * HIDDEN + d] = f32_to_f16_safe(mix_acc[b] * 0.25f);
        }
    }
}

// Tensor Core mma.sync.m16n8k16 2-stage cp.async HC Down [256, 8192] + Inject [4, 8192] (B = 3..8).
// Grid: 16 (HC_LOWRANK/16) + (has_inj ? 4 : 0) CTAs, Block: 128 threads (4 warps = K_WARPS=4 intra-CTA split).
// Zero cudaMemsetAsync, zero atomicAdd, deterministic reduction!
template <int B_CONST>
__global__ void __launch_bounds__(128)
hc_down_and_inject_tc_k(
    const uint8_t* __restrict__ wd_data,
    const uint8_t* __restrict__ wd_scales,
    float wd_gscale,
    const __nv_bfloat16* __restrict__ w_inj, // nullable
    const __half* __restrict__ h_norm,       // [B, 8192]
    __half* __restrict__ mid_f16_out,        // [B, 256]
    float* __restrict__ inj_f32_out          // [B, 4], nullable
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x >= (HC_LOWRANK / 16)) {
        if (!w_inj || !inj_f32_out) return;
        const int irow = blockIdx.x - (HC_LOWRANK / 16);
        if (irow >= HC_COUNT) return;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + (size_t)irow * HC_DIM);
        float acc[B_CONST];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;
        for (int v = tid; v < (HC_DIM >> 3); v += 128) {
            uint4 wv = __ldg(w_row + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                const uint4* x_row = reinterpret_cast<const uint4*>(h_norm + (size_t)b * HC_DIM);
                uint4 xv = __ldg(x_row + v);
                const __half2* xb = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __half22float2(xb[j]);
                    acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
                }
            }
        }
        __shared__ float sm_inj[B_CONST][4];
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float ws = warp_sum(acc[b]);
            if (lane == 0) sm_inj[b][warp] = ws;
        }
        __syncthreads();
        if (tid < B_CONST) {
            float tot = sm_inj[tid][0] + sm_inj[tid][1] + sm_inj[tid][2] + sm_inj[tid][3];
            inj_f32_out[(size_t)tid * HC_COUNT + irow] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
        return;
    }

    __shared__ __align__(16) uint32_t smem_x[2][4][8][68];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

    const int row_base = blockIdx.x * 16;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int shift = t4 * 8;
    constexpr size_t w_stride = HC_DIM >> 1;
    constexpr size_t s_stride = HC_DIM >> 4;
    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;

    auto issue_tile = [&](int st, int k_base) __attribute__((always_inline)) {
        const int k0 = k_base + warp * 128;
        #pragma unroll
        for (int idx = lane; idx < 128; idx += 32) {
            const int xb = idx >> 4;
            const int xc4 = idx & 15;
            const bool px = (xb < B_CONST);
            cp_async_16(
                &smem_x[st][warp][xb][xc4 * 4],
                px ? (h_norm + (size_t)xb * HC_DIM + k0 + xc4 * 8) : h_norm,
                px
            );
        }
        cp_async_16(&smem_w[st][warp][group][t4 * 4],     wd_data + (size_t)gr0 * w_stride + (k0 >> 1) + t4 * 16, true);
        cp_async_16(&smem_w[st][warp][group + 8][t4 * 4], wd_data + (size_t)gr1 * w_stride + (k0 >> 1) + t4 * 16, true);
        if (lane < 16) {
            cp_async_8(&smem_s[st][warp][lane][0], wd_scales + (size_t)grs * s_stride + (k0 >> 4), true);
        }
        cp_async_commit();
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    issue_tile(0, 0);

    int st = 0;
    for (int k_base = 0; k_base < HC_DIM; k_base += 512) {
        const int next_k = k_base + 512;
        if (next_k < HC_DIM) {
            issue_tile(st ^ 1, next_k);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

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
            uint32_t b0 = smem_x[st][warp][group][sb * 8 + t4];
            uint32_t b1 = smem_x[st][warp][group][sb * 8 + 4 + t4];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            float sc0 = (sb & 1) ? sc0_p.y : sc0_p.x;
            float sc1 = (sb & 1) ? sc1_p.y : sc1_p.x;
            acc0 = fmaf(d0, sc0, acc0); acc1 = fmaf(d1, sc0, acc1);
            acc2 = fmaf(d2, sc1, acc2); acc3 = fmaf(d3, sc1, acc3);
        }
        __syncwarp();
        st ^= 1;
    }

    __syncthreads();
    float (*smem_red)[16][8] = reinterpret_cast<float (*)[16][8]>(&smem_w[0][0][0][0]);
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    smem_red[warp][group][b0] = acc0;
    smem_red[warp][group][b1] = acc1;
    smem_red[warp][group + 8][b0] = acc2;
    smem_red[warp][group + 8][b1] = acc3;
    __syncthreads();

    if (warp != 0) return;
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        acc0 += smem_red[w][group][b0];
        acc1 += smem_red[w][group][b1];
        acc2 += smem_red[w][group + 8][b0];
        acc3 += smem_red[w][group + 8][b1];
    }
    const float sc_div4 = wd_gscale * 0.25f;
    if (b0 < B_CONST) {
        mid_f16_out[(size_t)b0 * HC_LOWRANK + gr0] = f32_to_f16_safe(silu_f32(acc0 * sc_div4));
        mid_f16_out[(size_t)b0 * HC_LOWRANK + gr1] = f32_to_f16_safe(silu_f32(acc2 * sc_div4));
    }
    if (b1 < B_CONST) {
        mid_f16_out[(size_t)b1 * HC_LOWRANK + gr0] = f32_to_f16_safe(silu_f32(acc1 * sc_div4));
        mid_f16_out[(size_t)b1 * HC_LOWRANK + gr1] = f32_to_f16_safe(silu_f32(acc3 * sc_div4));
    }
}

// Tensor Core mma.sync.m16n8k16 2-stage cp.async HC Up [8192, 256] + 4-Stream Mix (B = 3..8).
// Grid: 128 CTAs (2048/16), Block: 128 threads (warp s=0..3 owns HC stream s for the same 16 dims!).
// Caches the entire 4 KiB mid_f16 [B, 256] ONCE in bank-conflict-free smem_x[8][132]!
template <int B_CONST>
__global__ void __launch_bounds__(128)
hc_up_stream_mix_tc_k(
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ mid_f16,  // [B, 256]
    const __half* __restrict__ h_norm,   // [B, 4, 2048]
    __half* __restrict__ x_out_f16       // [B, 2048]
) {
    __shared__ __align__(16) uint32_t smem_x[8][132];
    __shared__ __align__(16) uint32_t smem_w[2][4][16][20];
    __shared__ __align__(16) uint32_t smem_s[2][4][16][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 -> HC stream s!
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int shift = t4 * 8;
    const int d_base = blockIdx.x * 16;
    const int row_base = warp * HIDDEN + d_base;
    const int gr0 = row_base + group;
    const int gr1 = row_base + group + 8;
    const int grs = row_base + lane;
    constexpr size_t w_stride = HC_LOWRANK >> 1; // 128 B
    constexpr size_t s_stride = HC_LOWRANK >> 4; // 16 B

    // Load entire mid_f16 [B, 256] (4 KiB) + tile 0 (k0=0) of weights/scales asynchronously
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 128 + tid;
        const int xb = idx >> 5;  // 0..7
        const int xc4 = idx & 31; // 0..31 -> 8 halfs = 4 u32
        const bool px = (xb < B_CONST);
        cp_async_16(&smem_x[xb][xc4 * 4], px ? (mid_f16 + (size_t)xb * HC_LOWRANK + xc4 * 8) : mid_f16, px);
    }
    cp_async_16(&smem_w[0][warp][group][t4 * 4],     wu_data + (size_t)gr0 * w_stride + t4 * 16, true);
    cp_async_16(&smem_w[0][warp][group + 8][t4 * 4], wu_data + (size_t)gr1 * w_stride + t4 * 16, true);
    if (lane < 16) {
        cp_async_8(&smem_s[0][warp][lane][0], wu_scales + (size_t)grs * s_stride, true);
    }
    cp_async_commit();

    // Prefetch tile 1 (k0=128) immediately!
    cp_async_16(&smem_w[1][warp][group][t4 * 4],     wu_data + (size_t)gr0 * w_stride + 64 + t4 * 16, true);
    cp_async_16(&smem_w[1][warp][group + 8][t4 * 4], wu_data + (size_t)gr1 * w_stride + 64 + t4 * 16, true);
    if (lane < 16) {
        cp_async_8(&smem_s[1][warp][lane][0], wu_scales + (size_t)grs * s_stride + 8, true);
    }
    cp_async_commit();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        if (tile == 0) {
            cp_async_wait<1>();
            __syncthreads(); // ensure smem_x is visible to all warps!
        } else {
            cp_async_wait<0>();
            __syncwarp();
        }
        uint2 s0 = *reinterpret_cast<const uint2*>(&smem_s[tile][warp][group][0]);
        uint2 s1 = *reinterpret_cast<const uint2*>(&smem_s[tile][warp][group + 8][0]);
        float2 sc0_p = make_float2(0.0f, 0.0f);
        float2 sc1_p = make_float2(0.0f, 0.0f);
        const int x_koff = tile * 64;
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            if ((sb & 1) == 0) {
                uint16_t p0 = (uint16_t)(((sb < 4 ? s0.x : s0.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                uint16_t p1 = (uint16_t)(((sb < 4 ? s1.x : s1.y) >> ((sb & 2) * 8)) & 0xFFFFu);
                sc0_p = __half22float2(cvt_e4m3x2_to_half2(p0));
                sc1_p = __half22float2(cvt_e4m3x2_to_half2(p1));
            }
            uint2 w0 = *reinterpret_cast<const uint2*>(&smem_w[tile][warp][group][sb * 2]);
            uint2 w1 = *reinterpret_cast<const uint2*>(&smem_w[tile][warp][group + 8][sb * 2]);
            uint32_t a0 = cvt_e2m1x2_to_half2_u32((w0.x >> shift) & 0xFFu);
            uint32_t a1 = cvt_e2m1x2_to_half2_u32((w1.x >> shift) & 0xFFu);
            uint32_t a2 = cvt_e2m1x2_to_half2_u32((w0.y >> shift) & 0xFFu);
            uint32_t a3 = cvt_e2m1x2_to_half2_u32((w1.y >> shift) & 0xFFu);
            uint32_t b0 = smem_x[group][x_koff + sb * 8 + t4];
            uint32_t b1 = smem_x[group][x_koff + sb * 8 + 4 + t4];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            float sc0 = (sb & 1) ? sc0_p.y : sc0_p.x;
            float sc1 = (sb & 1) ? sc1_p.y : sc1_p.x;
            acc0 = fmaf(d0, sc0, acc0); acc1 = fmaf(d1, sc0, acc1);
            acc2 = fmaf(d2, sc1, acc2); acc3 = fmaf(d3, sc1, acc3);
        }
    }

    __syncthreads();
    float (*smem_mix)[16][8] = reinterpret_cast<float (*)[16][8]>(&smem_w[0][0][0][0]);
    const int b0 = 2 * t4;
    const int b1 = 2 * t4 + 1;
    if (b0 < B_CONST) {
        smem_mix[warp][group][b0]     = sigmoid_f32(acc0 * wu_gscale) * __half2float(h_norm[(size_t)b0 * HC_DIM + gr0]);
        smem_mix[warp][group + 8][b0] = sigmoid_f32(acc2 * wu_gscale) * __half2float(h_norm[(size_t)b0 * HC_DIM + gr1]);
    }
    if (b1 < B_CONST) {
        smem_mix[warp][group][b1]     = sigmoid_f32(acc1 * wu_gscale) * __half2float(h_norm[(size_t)b1 * HC_DIM + gr0]);
        smem_mix[warp][group + 8][b1] = sigmoid_f32(acc3 * wu_gscale) * __half2float(h_norm[(size_t)b1 * HC_DIM + gr1]);
    }
    __syncthreads();

    if (warp != 0) return;
    const int d0 = d_base + group;
    const int d1 = d_base + group + 8;
    if (b0 < B_CONST) {
        float s0 = smem_mix[0][group][b0]     + smem_mix[1][group][b0]     + smem_mix[2][group][b0]     + smem_mix[3][group][b0];
        float s1 = smem_mix[0][group + 8][b0] + smem_mix[1][group + 8][b0] + smem_mix[2][group + 8][b0] + smem_mix[3][group + 8][b0];
        x_out_f16[(size_t)b0 * HIDDEN + d0] = f32_to_f16_safe(s0 * 0.25f);
        x_out_f16[(size_t)b0 * HIDDEN + d1] = f32_to_f16_safe(s1 * 0.25f);
    }
    if (b1 < B_CONST) {
        float s0 = smem_mix[0][group][b1]     + smem_mix[1][group][b1]     + smem_mix[2][group][b1]     + smem_mix[3][group][b1];
        float s1 = smem_mix[0][group + 8][b1] + smem_mix[1][group + 8][b1] + smem_mix[2][group + 8][b1] + smem_mix[3][group + 8][b1];
        x_out_f16[(size_t)b1 * HIDDEN + d0] = f32_to_f16_safe(s0 * 0.25f);
        x_out_f16[(size_t)b1 * HIDDEN + d1] = f32_to_f16_safe(s1 * 0.25f);
    }
}

template <int B_CONST>
static inline void launch_hc_fused_nvfp4(
    const HyperConnWeights* hc,
    const __half* h_norm_f16,
    __half* mid_f16,
    __half* x_out_f16,
    float* inj_out_f32,
    cudaStream_t s
) {
    const bool has_inj = (hc->inject != nullptr && inj_out_f32 != nullptr);
    if constexpr (B_CONST >= 3) {
        const int g_down = (HC_LOWRANK / 16) + (has_inj ? HC_COUNT : 0);
        hc_down_and_inject_tc_k<B_CONST><<<g_down, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->down.data), hc->down.scales, hc->down.global_scale,
            has_inj ? reinterpret_cast<const __nv_bfloat16*>(hc->inject) : nullptr,
            h_norm_f16, mid_f16, has_inj ? inj_out_f32 : nullptr);
        hc_up_stream_mix_tc_k<B_CONST><<<HIDDEN / 16, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->up.data), hc->up.scales, hc->up.global_scale,
            mid_f16, h_norm_f16, x_out_f16);
    } else {
        const int g_down = (HC_LOWRANK / 2) + (has_inj ? HC_COUNT : 0);
        hc_down_and_inject_nvfp4_k<B_CONST><<<g_down, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->down.data), hc->down.scales, hc->down.global_scale,
            has_inj ? reinterpret_cast<const __nv_bfloat16*>(hc->inject) : nullptr,
            h_norm_f16, mid_f16, has_inj ? inj_out_f32 : nullptr);
        hc_up_stream_mix_nvfp4_k<B_CONST><<<HIDDEN / 8, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->up.data), hc->up.scales, hc->up.global_scale,
            mid_f16, h_norm_f16, x_out_f16);
    }
}

// Elementwise: mid_f16[i] = half(silu(mid_f32[i] / 4.0))
__global__ void hc_mid_silu_div4_k(const float* __restrict__ mid_f32, __half* __restrict__ mid_f16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        mid_f16[i] = f32_to_f16_safe(silu_f32(mid_f32[i] * 0.25f));
    }
}

// Combine: x_out[b, d] = mean_{s=0..3}(sigmoid(up[b, s, d]) * h_norm[b, s, d])
__global__ void hc_stream_mix_mean_k(
    const float* __restrict__ up_f32,   // [B, 4, 2048]
    const __half* __restrict__ h_norm,  // [B, 4, 2048]
    __half* __restrict__ x_out_f16,     // [B, 2048]
    int B
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HIDDEN || b >= B) return;
    const float* ur = up_f32 + (size_t)b * HC_DIM;
    const __half* hr = h_norm + (size_t)b * HC_DIM;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        int idx = s * HIDDEN + d;
        acc += sigmoid_f32(ur[idx]) * __half2float(hr[idx]);
    }
    x_out_f16[(size_t)b * HIDDEN + d] = f32_to_f16_safe(acc * 0.25f);
}

// Injection weights: inj[b, s] = 2.0 * sigmoid(raw_inj[b, s] / 4.0)
__global__ void hc_inject_scale_k(float* __restrict__ inj, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        inj[i] = 2.0f * sigmoid_f32(inj[i] * 0.25f);
    }
}

// Post-combine: H[b, s, d] += inj[b, s] * block_out[b, d]
__global__ void hc_post_combine_k(
    float* __restrict__ H,
    const float* __restrict__ block_out,
    const float* __restrict__ inj,
    int B
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HIDDEN || b >= B) return;
    float bo = block_out[(size_t)b * HIDDEN + d];
    float* Hr = H + (size_t)b * HC_DIM;
    const float* ir = inj + (size_t)b * HC_COUNT;
    #pragma unroll
    for (int s = 0; s < HC_COUNT; ++s) {
        Hr[s * HIDDEN + d] = fmaf(ir[s], bo, Hr[s * HIDDEN + d]);
    }
}

// ---- Layer-1 PLE Kernels ----

// Compute per-stream sqrt-signed dot-product gate and gated value:
//   g_s = dot(key_normed[b, s], query_normed[b, s]) / sqrt(2048)
//   g_s = copysign(sqrt(max(|g_s|, 1e-6)), g_s)
//   gated[b, s, d] = sigmoid(g_s) * value[b, d]
// Grid: (HC_COUNT, B), Block: 256
__global__ void ple_gate_value_k(
    const float* __restrict__ key_norm,   // [B, 4, 2048]
    const float* __restrict__ query_norm, // [B, 4, 2048]
    const float* __restrict__ value,      // [B, 2048]
    float* __restrict__ gated_out,        // [B, 4, 2048]
    int B
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    if (s >= HC_COUNT || b >= B) return;
    const float* kr = key_norm   + (size_t)b * HC_DIM + (size_t)s * HIDDEN;
    const float* qr = query_norm + (size_t)b * HC_DIM + (size_t)s * HIDDEN;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        dot = fmaf(kr[d], qr[d], dot);
    }
    dot = warp_sum(dot);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = dot;
    __syncthreads();
    __shared__ float s_gate;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float g = tot * INV_SQRT_HIDDEN;
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float sg = (g > 0.0f) ? mag : ((g < 0.0f) ? -mag : 0.0f);
            s_gate = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    const float gv = s_gate;
    const float* vr = value + (size_t)b * HIDDEN;
    float* go = gated_out + (size_t)b * HC_DIM + (size_t)s * HIDDEN;
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        go[d] = gv * vr[d];
    }
}

// Dilated causal depthwise conv1d (kernel=4, dilation=3, state_len=9) + SiLU + add to H:
//   conv_out[t, c] = silu(sum_{k=0..3} w[c, k] * x_padded[t + 9 - (3 - k) * 3, c])
//   H[t, c] += gated[t, c] + conv_out[t, c]
// Tree-aware: when tree_meta != nullptr && tree_meta->fork_pos >= 0, checkpoints h[0..8] after fork_pos
// and restores before b0 = trunk_len + 1! (0.00 ms overhead when fork_pos < 0.)
__global__ void ple_dilated_conv_add_k(
    const float* __restrict__ norm_gated,    // [B, 8192]
    const float* __restrict__ gated,         // [B, 8192]
    const __nv_bfloat16* __restrict__ w,     // [8192, 4]
    const float* conv_state_in,              // [9, 8192]
    float* conv_state_out,                   // [9, 8192] (may alias conv_state_in)
    float* __restrict__ H_inout,             // [B, 8192]
    const TreeMeta* __restrict__ tree_meta,  // nullable
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC_DIM) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    // Load 9-element history into registers
    float h[PLE_CONV_STATE_LEN];
    float h_fork[PLE_CONV_STATE_LEN];
    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        h[i] = conv_state_in[(size_t)i * HC_DIM + c];
        h_fork[i] = h[i];
    }

    const int fork_pos = (tree_meta != nullptr) ? tree_meta->fork_pos : -1;
    const int b0 = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : B;

    for (int t = 0; t < B; ++t) {
        if (fork_pos >= 0 && t == b0) {
            #pragma unroll
            for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) h[i] = h_fork[i];
        }
        float xt = norm_gated[(size_t)t * HC_DIM + c];
        // Taps at t-9 (h[0]), t-6 (h[3]), t-3 (h[6]), t (xt)
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * xt;
        float co = silu_f32(acc);
        H_inout[(size_t)t * HC_DIM + c] += gated[(size_t)t * HC_DIM + c] + co;

        // Shift history left by 1
        #pragma unroll
        for (int i = 0; i < PLE_CONV_STATE_LEN - 1; ++i) h[i] = h[i + 1];
        h[PLE_CONV_STATE_LEN - 1] = xt;

        if (t == fork_pos) {
            #pragma unroll
            for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) h_fork[i] = h[i];
        }
    }

    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        conv_state_out[(size_t)i * HC_DIM + c] = h[i];
    }
}

__global__ void ple_conv_advance_k(
    const float* __restrict__ saved_norm_gated, // [B, 8192]
    float* __restrict__ conv_state,             // [9, 8192]
    int n_prefix,
    int b0,
    int m_branch
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC_DIM) return;
    float h[PLE_CONV_STATE_LEN];
    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        h[i] = conv_state[(size_t)i * HC_DIM + c];
    }
    for (int t = 0; t < n_prefix; ++t) {
        float xt = saved_norm_gated[(size_t)t * HC_DIM + c];
        #pragma unroll
        for (int i = 0; i < PLE_CONV_STATE_LEN - 1; ++i) h[i] = h[i + 1];
        h[PLE_CONV_STATE_LEN - 1] = xt;
    }
    for (int j = 0; j < m_branch; ++j) {
        float xt = saved_norm_gated[(size_t)(b0 + j) * HC_DIM + c];
        #pragma unroll
        for (int i = 0; i < PLE_CONV_STATE_LEN - 1; ++i) h[i] = h[i + 1];
        h[PLE_CONV_STATE_LEN - 1] = xt;
    }
    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        conv_state[(size_t)i * HC_DIM + c] = h[i];
    }
}

// MTP embed RMSNorm (zero-centered 1+w over HIDDEN=2048)
__global__ void mtp_rms_norm_embed_k(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ next_tok,
    const __nv_bfloat16* __restrict__ norm_e,
    __half* __restrict__ e_norm_f16,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tok = next_tok[b];
    const __nv_bfloat16* er = (tok >= 0 && tok < VOCAB_SIZE) ? (embed + (size_t)tok * HIDDEN) : nullptr;

    float sq_e = 0.0f;
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        float ev = er ? __bfloat162float(er[d]) : 0.0f;
        sq_e = fmaf(ev, ev, sq_e);
    }
    sq_e = warp_sum(sq_e);
    __shared__ float se[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) se[warp] = sq_e;
    __syncthreads();
    __shared__ float ire;
    if (warp == 0) {
        float te = warp_sum((lane < 8) ? se[lane] : 0.0f);
        if (lane == 0) ire = rsqrtf(te * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        float ev = er ? __bfloat162float(er[d]) : 0.0f;
        e_norm_f16[(size_t)b * HIDDEN + d] = f32_to_f16_safe(ev * ire * (1.0f + __bfloat162float(norm_e[d])));
    }
}

// Optional global 8192 RMSNorm (zero-centered 1+w) for MTP pre_fc_norm_hidden A/B check
__global__ void mtp_rms_norm_hidden_global_k(
    const float* __restrict__ hc_state,      // [B, 8192]
    const __nv_bfloat16* __restrict__ norm_h, // [8192]
    __half* __restrict__ h_norm_f16,          // [B, 8192]
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* hr = hc_state + (size_t)b * HC_DIM;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < HC_DIM; d += blockDim.x) {
        float v = hr[d];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float ir;
    if (warp == 0) {
        float tot = warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) ir = rsqrtf(tot * (1.0f / (float)HC_DIM) + RMS_EPS);
    }
    __syncthreads();
    __half* dst = h_norm_f16 + (size_t)b * HC_DIM;
    for (int d = threadIdx.x; d < HC_DIM; d += blockDim.x) {
        dst[d] = f32_to_f16_safe(hr[d] * ir * (1.0f + __bfloat162float(norm_h[d])));
    }
}

// Add projected embed [B, 2048] into all 4 HC streams of H_mtp [B, 4, 2048]
__global__ void mtp_add_embed_to_4_streams_k(
    const float* __restrict__ e_proj, // [B, 2048]
    float* __restrict__ H_mtp,        // [B, 8192]
    int B
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HIDDEN || b >= B) return;
    float e = e_proj[(size_t)b * HIDDEN + d];
    float* dst = H_mtp + (size_t)b * HC_DIM;
    dst[0 * HIDDEN + d] += e;
    dst[1 * HIDDEN + d] += e;
    dst[2 * HIDDEN + d] += e;
    dst[3 * HIDDEN + d] += e;
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_hc_pre_mix(
    const qwen4::HyperConnWeights* hc,
    const float* H_in,
    void* h_norm_f16,
    float* mid_f32,
    void* mid_f16,
    float* up_f32,
    void* x_out_f16,
    float* inj_out_f32,
    void* gemm_scratch,
    int B,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    // 1. Grouped RMSNorm(H) -> h_norm_f16 [B, 8192]
    dim3 g_norm(qwen4::HC_COUNT, B);
    qwen4::grouped_rms_norm_f32_to_f16_k<<<g_norm, 256, 0, s>>>(
        H_in, reinterpret_cast<const __nv_bfloat16*>(hc->hc_norm),
        reinterpret_cast<__half*>(h_norm_f16), nullptr, B);

    // Fused B=1..8 NVFP4 fast path: cuts 6 remaining launches down to 2 launches (-324 launches/step!)
    if (B >= 1 && B <= 8 &&
        hc->down.kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        hc->up.kind == (uint8_t)qwen4::WeightKind::NVFP4) {
        const __half* hn = reinterpret_cast<const __half*>(h_norm_f16);
        __half* mf = reinterpret_cast<__half*>(mid_f16);
        __half* xo = reinterpret_cast<__half*>(x_out_f16);
        switch (B) {
            case 1: qwen4::launch_hc_fused_nvfp4<1>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 2: qwen4::launch_hc_fused_nvfp4<2>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 3: qwen4::launch_hc_fused_nvfp4<3>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 4: qwen4::launch_hc_fused_nvfp4<4>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 5: qwen4::launch_hc_fused_nvfp4<5>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 6: qwen4::launch_hc_fused_nvfp4<6>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 7: qwen4::launch_hc_fused_nvfp4<7>(hc, hn, mf, xo, inj_out_f32, s); return;
            case 8: qwen4::launch_hc_fused_nvfp4<8>(hc, hn, mf, xo, inj_out_f32, s); return;
        }
    }

    // 2. down [256, 8192] @ h_norm -> mid_f32 [B, 256]
    q4_linear_forward(&hc->down, h_norm_f16, mid_f32, gemm_scratch, B, 0, stream);

    // 3. silu(mid / 4) -> mid_f16 [B, 256]
    int n_mid = B * qwen4::HC_LOWRANK;
    qwen4::hc_mid_silu_div4_k<<<(n_mid + 255) / 256, 256, 0, s>>>(
        mid_f32, reinterpret_cast<__half*>(mid_f16), n_mid);

    // 4. up [8192, 256] @ mid_f16 -> up_f32 [B, 8192]
    q4_linear_forward(&hc->up, mid_f16, up_f32, gemm_scratch, B, 0, stream);

    // 5. x_out = mean_s(sigmoid(up) * h_norm) -> [B, 2048] FP16
    dim3 g_mix((qwen4::HIDDEN + 255) / 256, B);
    qwen4::hc_stream_mix_mean_k<<<g_mix, 256, 0, s>>>(
        up_f32, reinterpret_cast<const __half*>(h_norm_f16),
        reinterpret_cast<__half*>(x_out_f16), B);

    // 6. injection weights [4, 8192] @ h_norm -> 2 * sigmoid(. / 4) (skipped for final mixer)
    if (hc->inject && inj_out_f32) {
        q4_linear_bf16_raw(hc->inject, h_norm_f16, inj_out_f32, qwen4::HC_COUNT, qwen4::HC_DIM, B, 0, stream);
        int n_inj = B * qwen4::HC_COUNT;
        qwen4::hc_inject_scale_k<<<(n_inj + 63) / 64, 64, 0, s>>>(inj_out_f32, n_inj);
    }
}

void q4_hc_post_combine(
    float* H_inout, const float* block_out, const float* inj_weights, int B, void* stream
) {
    dim3 grid((qwen4::HIDDEN + 255) / 256, B);
    qwen4::hc_post_combine_k<<<grid, 256, 0, (cudaStream_t)stream>>>(H_inout, block_out, inj_weights, B);
}

void q4_ple_layer_forward(
    const qwen4::PleLayerWeights* ple,
    const void* ple_emb_f16,
    float* H_inout,
    float* conv_state_f32,
    float* scratch_f32,
    int B,
    void* stream
) {
    q4_ple_layer_forward_oop(ple, ple_emb_f16, H_inout, conv_state_f32, conv_state_f32, nullptr, nullptr, scratch_f32, B, stream);
}

void q4_ple_layer_forward_oop(
    const qwen4::PleLayerWeights* ple,
    const void* ple_emb_f16,
    float* H_inout,
    const float* conv_state_in,
    float* conv_state_out,
    float* saved_norm_gated,
    const qwen4::TreeMeta* tree_meta,
    float* scratch_f32,
    int B,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    const size_t n8 = (size_t)B * qwen4::HC_DIM;
    const size_t n2 = (size_t)B * qwen4::HIDDEN;
    float* key_raw    = scratch_f32;
    float* key_norm   = key_raw + n8;
    float* query_norm = key_norm + n8;
    float* gated      = query_norm + n8;
    float* norm_gated = gated + n8;
    float* value      = norm_gated + n8;
    __half* tmp_f16   = reinterpret_cast<__half*>(value + n2);

    q4_linear_bf16_raw(ple->key_proj, ple_emb_f16, key_raw, qwen4::HC_DIM, qwen4::PLE_EMBED_DIM, B, 0, stream);
    q4_linear_bf16_raw(ple->value_proj, ple_emb_f16, value, qwen4::HIDDEN, qwen4::PLE_EMBED_DIM, B, 0, stream);

    dim3 gn(qwen4::HC_COUNT, B);
    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        key_raw, reinterpret_cast<const __nv_bfloat16*>(ple->norm_key), tmp_f16, key_norm, B);
    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        H_inout, reinterpret_cast<const __nv_bfloat16*>(ple->norm_query), tmp_f16, query_norm, B);

    qwen4::ple_gate_value_k<<<gn, 256, 0, s>>>(key_norm, query_norm, value, gated, B);

    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        gated, reinterpret_cast<const __nv_bfloat16*>(ple->norm_conv), tmp_f16, norm_gated, B);
    if (saved_norm_gated != nullptr) {
        cudaMemcpyAsync(saved_norm_gated, norm_gated, n8 * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }

    qwen4::ple_dilated_conv_add_k<<<(qwen4::HC_DIM + 255) / 256, 256, 0, s>>>(
        norm_gated, gated, reinterpret_cast<const __nv_bfloat16*>(ple->conv1d), conv_state_in, conv_state_out, H_inout, tree_meta, B);
}

void q4_ple_conv_advance(
    const float* saved_norm_gated, float* conv_state_f32, int n_commit, void* stream
) {
    qwen4::ple_conv_advance_k<<<(qwen4::HC_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        saved_norm_gated, conv_state_f32, n_commit, 0, 0);
}

void q4_ple_conv_advance_tree(
    const float* saved_norm_gated, float* conv_state_f32, int n_prefix, int b0, int m_branch, void* stream
) {
    qwen4::ple_conv_advance_k<<<(qwen4::HC_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        saved_norm_gated, conv_state_f32, n_prefix, b0, m_branch);
}

void q4_mtp_fuse_inputs(
    const void* embed_bf16,
    const int32_t* next_tok_dev,
    const float* last_hc_state,
    const void* norm_e_bf16,
    const void* norm_h_bf16,
    const qwen4::LinearWeight* fc_embed,
    const qwen4::LinearWeight* fc_hidden,
    void* scratch_buf,
    void* gemm_scratch,
    float* H_mtp_out,
    int B,
    int global_h_norm,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    __half* e_norm = reinterpret_cast<__half*>(scratch_buf);
    __half* h_norm = e_norm + (size_t)B * qwen4::HIDDEN;
    float* e_proj = reinterpret_cast<float*>(h_norm + (size_t)B * qwen4::HC_DIM);

    qwen4::mtp_rms_norm_embed_k<<<B, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_bf16), next_tok_dev,
        reinterpret_cast<const __nv_bfloat16*>(norm_e_bf16), e_norm, B);

    if (global_h_norm) {
        qwen4::mtp_rms_norm_hidden_global_k<<<B, 256, 0, s>>>(
            last_hc_state, reinterpret_cast<const __nv_bfloat16*>(norm_h_bf16), h_norm, B);
    } else {
        dim3 g_norm(qwen4::HC_COUNT, B);
        qwen4::grouped_rms_norm_f32_to_f16_k<<<g_norm, 256, 0, s>>>(
            last_hc_state, reinterpret_cast<const __nv_bfloat16*>(norm_h_bf16), h_norm, nullptr, B);
    }

    // e_proj [B, 2048] = fc_embed(e_norm [B, 2048])
    q4_linear_forward(fc_embed, e_norm, e_proj, gemm_scratch, B, 0, stream);
    // H_mtp_out [B*4, 2048] = fc_hidden(h_norm [B*4, 2048])
    const int n_hc_rows = B * qwen4::HC_COUNT;
    if (gemm_scratch != nullptr || n_hc_rows <= 8) {
        q4_linear_forward(fc_hidden, h_norm, H_mtp_out, gemm_scratch, n_hc_rows, 0, stream);
    } else {
        for (int off = 0; off < n_hc_rows; off += 8) {
            int chunk = (n_hc_rows - off < 8) ? (n_hc_rows - off) : 8;
            q4_linear_forward(
                fc_hidden,
                h_norm + (size_t)off * qwen4::HIDDEN,
                H_mtp_out + (size_t)off * qwen4::HIDDEN,
                nullptr,
                chunk,
                0,
                stream
            );
        }
    }

    dim3 grid((qwen4::HIDDEN + 255) / 256, B);
    qwen4::mtp_add_embed_to_4_streams_k<<<grid, 256, 0, s>>>(e_proj, H_mtp_out, B);
}

} // extern "C"
