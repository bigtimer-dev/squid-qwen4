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

// Fused B=1 HC Down [256, 8192] NVFP4 + silu(./4)->f16 AND HC Inject [4, 8192] BF16 + 2*sigmoid(./4)!
// Grid: 64 + (inject ? 1 : 0) CTAs, Block: 128 threads (4 warps).
// CTAs 0..63 compute 4 rows each of hc->down -> mid_f16; CTA 64 computes all 4 rows of hc->inject -> inj_f32!
__global__ void __launch_bounds__(128)
hc_down_and_inject_nvfp4_b1_k(
    const uint8_t* __restrict__ wd_data,
    const uint8_t* __restrict__ wd_scales,
    float wd_gscale,
    const __nv_bfloat16* __restrict__ w_inj, // nullable
    const __half* __restrict__ h_norm,       // [8192]
    __half* __restrict__ mid_f16_out,        // [256]
    float* __restrict__ inj_f32_out          // [4], nullable
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if (blockIdx.x == (HC_LOWRANK / 4)) {
        // CTA 64: compute all 4 rows of hc->inject [4, 8192] BF16 in parallel (1 warp per row)!
        if (!w_inj || !inj_f32_out) return;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + (size_t)warp * HC_DIM);
        const uint4* x_row = reinterpret_cast<const uint4*>(h_norm);
        float acc = 0.0f;
        for (int v = lane; v < (HC_DIM >> 3); v += 32) {
            uint4 wv = __ldg(w_row + v);
            uint4 xv = __ldg(x_row + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __half2* xb = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 xf = __half22float2(xb[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        float s = warp_sum(acc);
        if (lane == 0) {
            inj_f32_out[warp] = 2.0f * sigmoid_f32(s * 0.25f);
        }
        return;
    }

    int row = blockIdx.x * 4 + warp;
    const uint2* w_row = reinterpret_cast<const uint2*>(wd_data + (size_t)row * (HC_DIM >> 1));
    const uint8_t* s_row = wd_scales + (size_t)row * (HC_DIM >> 4);
    float acc = 0.0f;
    for (int blk = lane; blk < (HC_DIM >> 4); blk += 32) {
        uint2 w8 = __ldg(w_row + blk);
        float sc = cvt_e4m3_to_float(__ldg(s_row + blk));
        __half2 wh[8];
        cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
        cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
        const uint4* x4 = reinterpret_cast<const uint4*>(h_norm + (blk << 4));
        uint4 xv0 = __ldg(x4);
        uint4 xv1 = __ldg(x4 + 1);
        const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
        const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);
        acc = fmaf(dot_half2x8_hfma2(wh, xb0, xb1), sc, acc);
    }
    float s = warp_sum(acc) * wd_gscale;
    if (lane == 0) {
        mid_f16_out[row] = f32_to_f16_safe(silu_f32(s * 0.25f));
    }
}

// Fused B=1 HC Up [8192, 256] NVFP4 + sigmoid(up) * h_norm mean across 4 streams -> x_out_f16 [2048]!
// Grid: 256 CTAs (2048 / 8 dims), Block: 128 threads (8 half-warps of 16 lanes; 16 lanes * 16 = 256 K!).
// Loads mid_f16[256] ONCE into registers and reuses across all 4 streams (4x less mid_f16 traffic, 0 up_f32 traffic!).
__global__ void __launch_bounds__(128)
hc_up_stream_mix_nvfp4_b1_k(
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scales,
    float wu_gscale,
    const __half* __restrict__ mid_f16,  // [256]
    const __half* __restrict__ h_norm,   // [4, 2048]
    __half* __restrict__ x_out_f16       // [2048]
) {
    int hw = threadIdx.x >> 4;   // 0..7 -> dim within CTA
    int lane = threadIdx.x & 15; // 0..15 -> 16 blocks of 16 = 256
    int d = blockIdx.x * 8 + hw;
    if (d >= HIDDEN) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(mid_f16 + (lane << 4));
    uint4 xv0 = __ldg(x4);
    uint4 xv1 = __ldg(x4 + 1);
    const __half2* xb0 = reinterpret_cast<const __half2*>(&xv0);
    const __half2* xb1 = reinterpret_cast<const __half2*>(&xv1);

    float mix_acc = 0.0f;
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
        float u = half_warp_sum(dot_half2x8_hfma2(wh, xb0, xb1) * sc) * wu_gscale;
        if (lane == 0) {
            mix_acc = fmaf(sigmoid_f32(u), __half2float(h_norm[row]), mix_acc);
        }
    }
    if (lane == 0) {
        x_out_f16[d] = f32_to_f16_safe(mix_acc * 0.25f);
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
// Updates conv_state[0..8, c] with the last 9 tokens of x_padded!
__global__ void ple_dilated_conv_add_k(
    const float* __restrict__ norm_gated, // [B, 8192]
    const float* __restrict__ gated,      // [B, 8192]
    const __nv_bfloat16* __restrict__ w,  // [8192, 4]
    float* __restrict__ conv_state,       // [9, 8192]
    float* __restrict__ H_inout,          // [B, 8192]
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
    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        h[i] = conv_state[(size_t)i * HC_DIM + c];
    }

    for (int t = 0; t < B; ++t) {
        float xt = norm_gated[(size_t)t * HC_DIM + c];
        // Taps at t-9 (h[0]), t-6 (h[3]), t-3 (h[6]), t (xt)
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * xt;
        float co = silu_f32(acc);
        H_inout[(size_t)t * HC_DIM + c] += gated[(size_t)t * HC_DIM + c] + co;

        // Shift history left by 1
        #pragma unroll
        for (int i = 0; i < PLE_CONV_STATE_LEN - 1; ++i) h[i] = h[i + 1];
        h[PLE_CONV_STATE_LEN - 1] = xt;
    }

    #pragma unroll
    for (int i = 0; i < PLE_CONV_STATE_LEN; ++i) {
        conv_state[(size_t)i * HC_DIM + c] = h[i];
    }
}

// MTP input fusion kernel: zero-centered RMSNorm on embed[tok] and last_hidden
__global__ void mtp_rms_norm_pair_k(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ next_tok,
    const float* __restrict__ last_hidden,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __half* __restrict__ e_norm_f16,
    __half* __restrict__ h_norm_f16,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tok = next_tok[b];
    const __nv_bfloat16* er = (tok >= 0 && tok < VOCAB_SIZE) ? (embed + (size_t)tok * HIDDEN) : nullptr;
    const float* hr = last_hidden + (size_t)b * HIDDEN;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        float ev = er ? __bfloat162float(er[d]) : 0.0f;
        float hv = hr[d];
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    sq_e = warp_sum(sq_e);
    sq_h = warp_sum(sq_h);
    __shared__ float se[8], sh[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { se[warp] = sq_e; sh[warp] = sq_h; }
    __syncthreads();
    __shared__ float ire, irh;
    if (warp == 0) {
        float te = warp_sum((lane < 8) ? se[lane] : 0.0f);
        float th = warp_sum((lane < 8) ? sh[lane] : 0.0f);
        if (lane == 0) {
            ire = rsqrtf(te * (1.0f / (float)HIDDEN) + RMS_EPS);
            irh = rsqrtf(th * (1.0f / (float)HIDDEN) + RMS_EPS);
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HIDDEN; d += blockDim.x) {
        float ev = er ? __bfloat162float(er[d]) : 0.0f;
        e_norm_f16[(size_t)b * HIDDEN + d] = f32_to_f16_safe(ev * ire * (1.0f + __bfloat162float(norm_e[d])));
        h_norm_f16[(size_t)b * HIDDEN + d] = f32_to_f16_safe(hr[d] * irh * (1.0f + __bfloat162float(norm_h[d])));
    }
}

__global__ void broadcast_1_to_4_hc_k(const float* __restrict__ x, float* __restrict__ H, int B) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= HIDDEN || b >= B) return;
    float v = x[(size_t)b * HIDDEN + d];
    float* dst = H + (size_t)b * HC_DIM;
    dst[0 * HIDDEN + d] = v;
    dst[1 * HIDDEN + d] = v;
    dst[2 * HIDDEN + d] = v;
    dst[3 * HIDDEN + d] = v;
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

    // Fused B=1 NVFP4 fast path: cuts 6 remaining launches down to 2 launches (-322 launches/tok!)
    if (B == 1 &&
        hc->down.kind == (uint8_t)qwen4::WeightKind::NVFP4 &&
        hc->up.kind == (uint8_t)qwen4::WeightKind::NVFP4) {
        const bool has_inj = (hc->inject != nullptr && inj_out_f32 != nullptr);
        const int g_down = (qwen4::HC_LOWRANK / 4) + (has_inj ? 1 : 0);
        qwen4::hc_down_and_inject_nvfp4_b1_k<<<g_down, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->down.data), hc->down.scales, hc->down.global_scale,
            has_inj ? reinterpret_cast<const __nv_bfloat16*>(hc->inject) : nullptr,
            reinterpret_cast<const __half*>(h_norm_f16),
            reinterpret_cast<__half*>(mid_f16),
            has_inj ? inj_out_f32 : nullptr);
        qwen4::hc_up_stream_mix_nvfp4_b1_k<<<qwen4::HIDDEN / 8, 128, 0, s>>>(
            reinterpret_cast<const uint8_t*>(hc->up.data), hc->up.scales, hc->up.global_scale,
            reinterpret_cast<const __half*>(mid_f16),
            reinterpret_cast<const __half*>(h_norm_f16),
            reinterpret_cast<__half*>(x_out_f16));
        return;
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
    cudaStream_t s = (cudaStream_t)stream;
    // Scratch partition:
    //   key_raw    : B * 8192
    //   key_norm   : B * 8192
    //   query_norm : B * 8192
    //   gated      : B * 8192
    //   norm_gated : B * 8192
    //   value      : B * 2048
    //   tmp_f16    : B * 8192 half (uses tail of scratch)
    const size_t n8 = (size_t)B * qwen4::HC_DIM;
    const size_t n2 = (size_t)B * qwen4::HIDDEN;
    float* key_raw    = scratch_f32;
    float* key_norm   = key_raw + n8;
    float* query_norm = key_norm + n8;
    float* gated      = query_norm + n8;
    float* norm_gated = gated + n8;
    float* value      = norm_gated + n8;
    __half* tmp_f16   = reinterpret_cast<__half*>(value + n2);

    // 1. key_raw = key_proj(ple_emb) [B, 8192], value = value_proj(ple_emb) [B, 2048]
    q4_linear_bf16_raw(ple->key_proj, ple_emb_f16, key_raw, qwen4::HC_DIM, qwen4::PLE_EMBED_DIM, B, 0, stream);
    q4_linear_bf16_raw(ple->value_proj, ple_emb_f16, value, qwen4::HIDDEN, qwen4::PLE_EMBED_DIM, B, 0, stream);

    // 2. Grouped RMSNorm on key_raw and H_inout
    dim3 gn(qwen4::HC_COUNT, B);
    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        key_raw, reinterpret_cast<const __nv_bfloat16*>(ple->norm_key), tmp_f16, key_norm, B);
    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        H_inout, reinterpret_cast<const __nv_bfloat16*>(ple->norm_query), tmp_f16, query_norm, B);

    // 3. Per-stream sqrt-signed dot-product sigmoid gate * value
    qwen4::ple_gate_value_k<<<gn, 256, 0, s>>>(key_norm, query_norm, value, gated, B);

    // 4. norm_conv(gated)
    qwen4::grouped_rms_norm_f32_to_f16_k<<<gn, 256, 0, s>>>(
        gated, reinterpret_cast<const __nv_bfloat16*>(ple->norm_conv), tmp_f16, norm_gated, B);

    // 5. Dilated causal depthwise conv1d (k=4, d=3) + SiLU + add (gated + conv_out) to H_inout
    qwen4::ple_dilated_conv_add_k<<<(qwen4::HC_DIM + 255) / 256, 256, 0, s>>>(
        norm_gated, gated, reinterpret_cast<const __nv_bfloat16*>(ple->conv1d), conv_state_f32, H_inout, B);
}

void q4_mtp_fuse_inputs(
    const void* embed_bf16,
    const int32_t* next_tok_dev,
    const float* last_hidden,
    const void* norm_e_bf16,
    const void* norm_h_bf16,
    const qwen4::LinearWeight* fc_embed,
    const qwen4::LinearWeight* fc_hidden,
    void* scratch_f16,
    float* H_mtp_out,
    int B,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    __half* e_norm = reinterpret_cast<__half*>(scratch_f16);
    __half* h_norm = e_norm + (size_t)B * qwen4::HIDDEN;
    float* fused = reinterpret_cast<float*>(h_norm + (size_t)B * qwen4::HIDDEN);
    void* gemm_scr = reinterpret_cast<void*>(fused + (size_t)B * qwen4::HIDDEN);

    qwen4::mtp_rms_norm_pair_k<<<B, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_bf16), next_tok_dev, last_hidden,
        reinterpret_cast<const __nv_bfloat16*>(norm_e_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_h_bf16),
        e_norm, h_norm, B);

    q4_linear_forward(fc_embed, e_norm, fused, gemm_scr, B, 0, stream);
    q4_linear_forward(fc_hidden, h_norm, fused, gemm_scr, B, 1, stream);

    dim3 grid((qwen4::HIDDEN + 255) / 256, B);
    qwen4::broadcast_1_to_4_hc_k<<<grid, 256, 0, s>>>(fused, H_mtp_out, B);
}

} // extern "C"
