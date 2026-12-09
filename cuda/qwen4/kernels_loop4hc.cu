#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cmath>

namespace qwen4 {

// Defined in kernels_linear.cu
void* get_cublas_handle_for_stream(cudaStream_t stream);

namespace {

constexpr int L4_RANK = 128;
constexpr int L4_QDIM = 64;
constexpr float L4_INV_SQRT_Q = 0.125f; // 1 / sqrt(64)

// Fused per-stream Depth-AttnRes front-end for both WorkspaceEntry and CrossPassMixer:
//   1. Loads ref (anchor or x) and RMS-matches prev0 [, prev1] to ref per stream into shared memory
//   2. Computes unit-RMSNorm Q (with q_horizon_emb) and K[0..K_cands-1] via coalesced float4 dot
//   3. Computes softmax attention alpha[0..K_cands-1] + slot_biases[c, h]
//   4. Computes s_tilde = sum_c alpha[c] * cand[c] -> s_tilde_out
//   5. Writes norm_s(s_tilde) * norm_s_w1 (and for WorkspaceEntry, norm_a(ref) * norm_a_w1) -> mlp_in
// Grid: (HC_COUNT=4, B), Block: 256 threads (8 warps). Shared memory: ~26 KiB.
__global__ void __launch_bounds__(256)
depth_attn_fused_k(
    const float* __restrict__ ref_hc,        // [B, 8192]
    const float* __restrict__ prev0_hc,      // [B, 8192]
    const float* __restrict__ prev1_hc,      // nullable [B, 8192]
    int num_prev,                            // 1 or 2
    const float* __restrict__ q_proj,        // [4, 64, 2048]
    const float* __restrict__ k_proj,        // [4, 64, 2048]
    const float* __restrict__ q_horizon_emb, // [4, 64]
    const float* __restrict__ slot_biases,   // [3, 4]
    const float* __restrict__ norm_s_w1,     // [4, 2048]
    const float* __restrict__ norm_a_w1,     // nullable [4, 2048] (non-null => WorkspaceEntry [B, 16384])
    float* __restrict__ s_tilde_out,         // [B, 8192]
    float* __restrict__ mlp_in_out,          // [B, 16384] if norm_a_w1 != null else [B, 8192]
    int B
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= HC_COUNT || b >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_cands = 1 + num_prev; // 2 or 3

    __shared__ float sm_cands[3][HIDDEN];
    __shared__ float sm_q[L4_QDIM];
    __shared__ float sm_k[3][L4_QDIM];
    __shared__ float sm_red[8];
    __shared__ float sm_inv_rms[3];
    __shared__ float sm_ref_rms;
    __shared__ float sm_alpha[3];

    auto block_sum_f32 = [&](float val) -> float {
        val = warp_sum(val);
        if (lane == 0) sm_red[warp] = val;
        __syncthreads();
        float tot = 0.0f;
        if (warp == 0) {
            tot = (lane < 8) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) sm_red[0] = tot;
        }
        __syncthreads();
        float res = sm_red[0];
        __syncthreads();
        return res;
    };

    const size_t stream_off = (size_t)b * HC_DIM + (size_t)h * HIDDEN;
    float4* sm0_4 = reinterpret_cast<float4*>(sm_cands[0]);

    // 1. Load ref (cand 0) and compute ref_rms / inv_rms[0]
    const float4* ref4 = reinterpret_cast<const float4*>(ref_hc + stream_off);
    float4 r0 = ref4[tid];
    float4 r1 = ref4[tid + 256];
    sm0_4[tid] = r0;
    sm0_4[tid + 256] = r1;
    float r_ss = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)))
               + fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, r1.w * r1.w)));
    float r_tot = block_sum_f32(r_ss);
    if (tid == 0) {
        float mean_sq = r_tot * (1.0f / (float)HIDDEN) + RMS_EPS;
        sm_ref_rms = sqrtf(mean_sq);
        sm_inv_rms[0] = rsqrtf(mean_sq);
    }
    __syncthreads();
    const float ref_rms = sm_ref_rms;

    // 2. Load prev candidates and RMS-match per stream to ref
    for (int c = 1; c < k_cands; ++c) {
        const float* src_ptr = (c == 1) ? prev0_hc : prev1_hc;
        const float4* src4 = reinterpret_cast<const float4*>(src_ptr + stream_off);
        float4 s0 = src4[tid];
        float4 s1 = src4[tid + 256];
        float s_ss = fmaf(s0.x, s0.x, fmaf(s0.y, s0.y, fmaf(s0.z, s0.z, s0.w * s0.w)))
                   + fmaf(s1.x, s1.x, fmaf(s1.y, s1.y, fmaf(s1.z, s1.z, s1.w * s1.w)));
        float s_tot = block_sum_f32(s_ss);
        float scale = ref_rms * rsqrtf(s_tot * (1.0f / (float)HIDDEN) + RMS_EPS);
        float4 m0 = make_float4(s0.x * scale, s0.y * scale, s0.z * scale, s0.w * scale);
        float4 m1 = make_float4(s1.x * scale, s1.y * scale, s1.z * scale, s1.w * scale);
        float4* smc4 = reinterpret_cast<float4*>(sm_cands[c]);
        smc4[tid] = m0;
        smc4[tid + 256] = m1;
        float m_ss = fmaf(m0.x, m0.x, fmaf(m0.y, m0.y, fmaf(m0.z, m0.z, m0.w * m0.w)))
                   + fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, m1.w * m1.w)));
        float m_tot = block_sum_f32(m_ss);
        if (tid == 0) {
            sm_inv_rms[c] = rsqrtf(m_tot * (1.0f / (float)HIDDEN) + RMS_EPS);
        }
        __syncthreads();
    }

    // 3. Project Q (cand 0) and K (cands 0..k_cands-1), 8 warps x 8 qdims = 64
    const float ir0 = sm_inv_rms[0];
    const float ir1 = sm_inv_rms[1];
    const float ir2 = (k_cands > 2) ? sm_inv_rms[2] : 0.0f;
    const float4* sm1_4 = reinterpret_cast<const float4*>(sm_cands[1]);
    const float4* sm2_4 = reinterpret_cast<const float4*>(sm_cands[2]);

    for (int qd = warp; qd < L4_QDIM; qd += 8) {
        const size_t woff = ((size_t)h * L4_QDIM + (size_t)qd) * HIDDEN;
        const float4* qp4 = reinterpret_cast<const float4*>(q_proj + woff);
        const float4* kp4 = reinterpret_cast<const float4*>(k_proj + woff);
        float aq = 0.0f;
        float ak0 = 0.0f, ak1 = 0.0f, ak2 = 0.0f;
        for (int v = lane; v < (HIDDEN >> 2); v += 32) {
            float4 qv = __ldg(qp4 + v);
            float4 kv = __ldg(kp4 + v);
            float4 c0 = sm0_4[v];
            aq  = fmaf(c0.x, qv.x, fmaf(c0.y, qv.y, fmaf(c0.z, qv.z, fmaf(c0.w, qv.w, aq))));
            ak0 = fmaf(c0.x, kv.x, fmaf(c0.y, kv.y, fmaf(c0.z, kv.z, fmaf(c0.w, kv.w, ak0))));
            float4 c1 = sm1_4[v];
            ak1 = fmaf(c1.x, kv.x, fmaf(c1.y, kv.y, fmaf(c1.z, kv.z, fmaf(c1.w, kv.w, ak1))));
            if (k_cands > 2) {
                float4 c2 = sm2_4[v];
                ak2 = fmaf(c2.x, kv.x, fmaf(c2.y, kv.y, fmaf(c2.z, kv.z, fmaf(c2.w, kv.w, ak2))));
            }
        }
        aq = warp_sum(aq);
        ak0 = warp_sum(ak0);
        ak1 = warp_sum(ak1);
        if (k_cands > 2) ak2 = warp_sum(ak2);
        if (lane == 0) {
            sm_q[qd] = aq * ir0 + q_horizon_emb[h * L4_QDIM + qd];
            sm_k[0][qd] = ak0 * ir0;
            sm_k[1][qd] = ak1 * ir1;
            if (k_cands > 2) sm_k[2][qd] = ak2 * ir2;
        }
    }
    __syncthreads();

    // 4. Softmax depth attention over k_cands (warp 0 computes dots over qdim=64)
    if (warp == 0) {
        float q_lo = sm_q[lane];
        float q_hi = sm_q[lane + 32];
        float d0 = warp_sum(fmaf(q_lo, sm_k[0][lane], q_hi * sm_k[0][lane + 32]));
        float d1 = warp_sum(fmaf(q_lo, sm_k[1][lane], q_hi * sm_k[1][lane + 32]));
        float d2 = (k_cands > 2) ? warp_sum(fmaf(q_lo, sm_k[2][lane], q_hi * sm_k[2][lane + 32])) : 0.0f;
        if (lane == 0) {
            float l0 = d0 * L4_INV_SQRT_Q + slot_biases[0 * HC_COUNT + h];
            float l1 = d1 * L4_INV_SQRT_Q + slot_biases[1 * HC_COUNT + h];
            float l2 = (k_cands > 2) ? (d2 * L4_INV_SQRT_Q + slot_biases[2 * HC_COUNT + h]) : -1e30f;
            float mx = fmaxf(l0, l1);
            if (k_cands > 2) mx = fmaxf(mx, l2);
            float e0 = expf(l0 - mx);
            float e1 = expf(l1 - mx);
            float e2 = (k_cands > 2) ? expf(l2 - mx) : 0.0f;
            float inv = 1.0f / (e0 + e1 + e2);
            sm_alpha[0] = e0 * inv;
            sm_alpha[1] = e1 * inv;
            sm_alpha[2] = e2 * inv;
        }
    }
    __syncthreads();

    // 5. Weighted sum s_tilde, write s_tilde_out, and write RMSNorm-scaled MLP input(s)
    const float a0 = sm_alpha[0];
    const float a1 = sm_alpha[1];
    const float a2 = sm_alpha[2];

    float4 st0, st1;
    {
        float4 c00 = sm0_4[tid], c10 = sm1_4[tid];
        st0 = make_float4(a0 * c00.x + a1 * c10.x, a0 * c00.y + a1 * c10.y, a0 * c00.z + a1 * c10.z, a0 * c00.w + a1 * c10.w);
        float4 c01 = sm0_4[tid + 256], c11 = sm1_4[tid + 256];
        st1 = make_float4(a0 * c01.x + a1 * c11.x, a0 * c01.y + a1 * c11.y, a0 * c01.z + a1 * c11.z, a0 * c01.w + a1 * c11.w);
        if (k_cands > 2) {
            float4 c20 = sm2_4[tid], c21 = sm2_4[tid + 256];
            st0.x += a2 * c20.x; st0.y += a2 * c20.y; st0.z += a2 * c20.z; st0.w += a2 * c20.w;
            st1.x += a2 * c21.x; st1.y += a2 * c21.y; st1.z += a2 * c21.z; st1.w += a2 * c21.w;
        }
    }
    float4* st_out4 = reinterpret_cast<float4*>(s_tilde_out + stream_off);
    st_out4[tid] = st0;
    st_out4[tid + 256] = st1;

    float st_ss = fmaf(st0.x, st0.x, fmaf(st0.y, st0.y, fmaf(st0.z, st0.z, st0.w * st0.w)))
                + fmaf(st1.x, st1.x, fmaf(st1.y, st1.y, fmaf(st1.z, st1.z, st1.w * st1.w)));
    float st_tot = block_sum_f32(st_ss);
    float inv_st = rsqrtf(st_tot * (1.0f / (float)HIDDEN) + RMS_EPS);

    const bool is_entry = (norm_a_w1 != nullptr);
    const size_t mlp_stride = is_entry ? (size_t)(2 * HC_DIM) : (size_t)HC_DIM;
    const float4* ns_w4 = reinterpret_cast<const float4*>(norm_s_w1 + (size_t)h * HIDDEN);
    float4* ns_out4 = reinterpret_cast<float4*>(mlp_in_out + (size_t)b * mlp_stride + (size_t)h * HIDDEN);

    float4 w0 = __ldg(ns_w4 + tid);
    float4 w1 = __ldg(ns_w4 + tid + 256);
    ns_out4[tid]       = make_float4(st0.x * inv_st * w0.x, st0.y * inv_st * w0.y, st0.z * inv_st * w0.z, st0.w * inv_st * w0.w);
    ns_out4[tid + 256] = make_float4(st1.x * inv_st * w1.x, st1.y * inv_st * w1.y, st1.z * inv_st * w1.z, st1.w * inv_st * w1.w);

    if (is_entry) {
        const float4* na_w4 = reinterpret_cast<const float4*>(norm_a_w1 + (size_t)h * HIDDEN);
        float4* na_out4 = reinterpret_cast<float4*>(mlp_in_out + (size_t)b * mlp_stride + (size_t)HC_DIM + (size_t)h * HIDDEN);
        float4 aw0 = __ldg(na_w4 + tid);
        float4 aw1 = __ldg(na_w4 + tid + 256);
        na_out4[tid]       = make_float4(r0.x * ir0 * aw0.x, r0.y * ir0 * aw0.y, r0.z * ir0 * aw0.z, r0.w * ir0 * aw0.w);
        na_out4[tid + 256] = make_float4(r1.x * ir0 * aw1.x, r1.y * ir0 * aw1.y, r1.z * ir0 * aw1.z, r1.w * ir0 * aw1.w);
    }
}

// Fast CUDA-Graph-safe FP32 matmul Y[B, M] = X[B, K] @ W[M, K]^T for decode B=1..8.
// 1 warp per output row, 4 warps per CTA, vectorized float4 loads, weight read once across B!
template <int B_CONST>
__global__ void __launch_bounds__(128)
fp32_matvec_wide_k(
    const float* __restrict__ W, // [M, K]
    const float* __restrict__ X, // [B, K]
    float* __restrict__ Y,       // [B, M]
    int M, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const int K4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    for (int v = lane; v < K4; v += 32) {
        float4 wv = __ldg(w4 + v);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)b * K) + v);
            acc[b] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[b]))));
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * M + row] = s;
    }
}

// Fast CUDA-Graph-safe FP32 matmul for K=128 (entry_b / mix_b: [8192, 128]):
// 8 threads per output row (4 float4s/thread), 16 rows per 128-thread CTA!
template <int B_CONST>
__global__ void __launch_bounds__(128)
fp32_matvec_k128_k(
    const float* __restrict__ W, // [M, 128]
    const float* __restrict__ X, // [B, 128]
    float* __restrict__ Y,       // [B, M]
    int M
) {
    const int row_in_cta = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;    // 0..7
    const int row = blockIdx.x * 16 + row_in_cta;
    if (row >= M) return;

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * 128);
    float acc[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int v = sub_lane + iter * 8;
        float4 wv = __ldg(w4 + v);
        #pragma unroll
        for (int b = 0; b < B_CONST; ++b) {
            float4 xv = __ldg(reinterpret_cast<const float4*>(X + (size_t)b * 128) + v);
            acc[b] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[b]))));
        }
    }
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float s = acc[b];
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (sub_lane == 0) Y[(size_t)b * M + row] = s;
    }
}

void launch_fp32_linear(const float* W, const float* X, float* Y, int M, int K, int B, cudaStream_t s) {
    if (B > 8) {
        cublasHandle_t h = static_cast<cublasHandle_t>(get_cublas_handle_for_stream(s));
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K, &alpha, W, K, X, K, &beta, Y, M);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)st);
            std::exit(1);
        }
        return;
    }
    if (K == 128) {
        int grid = (M + 15) / 16;
        switch (B) {
            case 1: fp32_matvec_k128_k<1><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 2: fp32_matvec_k128_k<2><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 3: fp32_matvec_k128_k<3><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 4: fp32_matvec_k128_k<4><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 5: fp32_matvec_k128_k<5><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 6: fp32_matvec_k128_k<6><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 7: fp32_matvec_k128_k<7><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            case 8: fp32_matvec_k128_k<8><<<grid, 128, 0, s>>>(W, X, Y, M); break;
            default: break;
        }
        return;
    }
    int grid = (M + 3) / 4;
    switch (B) {
        case 1: fp32_matvec_wide_k<1><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 2: fp32_matvec_wide_k<2><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 3: fp32_matvec_wide_k<3><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 4: fp32_matvec_wide_k<4><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 5: fp32_matvec_wide_k<5><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 6: fp32_matvec_wide_k<6><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 7: fp32_matvec_wide_k<7><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        case 8: fp32_matvec_wide_k<8><<<grid, 128, 0, s>>>(W, X, Y, M, K); break;
        default: break;
    }
}

// Per-stream RMS-matched combine:
//   out[b, h, d] = ref + g1 * (s_tilde - ref) + g2 * rms_match(delta4, ref)
// Safe when out_hc aliases ref_hc!
__global__ void __launch_bounds__(256)
bridge_combine_rms_match_k(
    const float* ref_hc,
    const float* __restrict__ s_tilde,
    const float* __restrict__ delta4,
    const float* __restrict__ g1, // g_open_eff or g_state_eff [4, 2048]
    const float* __restrict__ g2, // g_mix_eff or gamma_eff [4, 2048]
    float* out_hc,
    int B
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= HC_COUNT || b >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t stream_off = (size_t)b * HC_DIM + (size_t)h * HIDDEN;

    const float4* ref4 = reinterpret_cast<const float4*>(ref_hc + stream_off);
    const float4* st4  = reinterpret_cast<const float4*>(s_tilde + stream_off);
    const float4* dl4  = reinterpret_cast<const float4*>(delta4 + stream_off);

    float4 r0 = ref4[tid], r1 = ref4[tid + 256];
    float4 d0 = dl4[tid],  d1 = dl4[tid + 256];

    float r_ss = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, r0.w * r0.w)))
               + fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, r1.w * r1.w)));
    float d_ss = fmaf(d0.x, d0.x, fmaf(d0.y, d0.y, fmaf(d0.z, d0.z, d0.w * d0.w)))
               + fmaf(d1.x, d1.x, fmaf(d1.y, d1.y, fmaf(d1.z, d1.z, d1.w * d1.w)));

    r_ss = warp_sum(r_ss);
    d_ss = warp_sum(d_ss);
    __shared__ float sm_r[8], sm_d[8];
    __shared__ float sm_scale;
    if (lane == 0) { sm_r[warp] = r_ss; sm_d[warp] = d_ss; }
    __syncthreads();
    if (warp == 0) {
        float tr = (lane < 8) ? sm_r[lane] : 0.0f;
        float td = (lane < 8) ? sm_d[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tr += __shfl_xor_sync(0xffffffffu, tr, off);
            td += __shfl_xor_sync(0xffffffffu, td, off);
        }
        if (lane == 0) {
            float ref_rms = sqrtf(tr * (1.0f / (float)HIDDEN) + RMS_EPS);
            float inv_del = rsqrtf(td * (1.0f / (float)HIDDEN) + RMS_EPS);
            sm_scale = ref_rms * inv_del;
        }
    }
    __syncthreads();
    const float sc = sm_scale;

    const float4* g1_4 = reinterpret_cast<const float4*>(g1 + (size_t)h * HIDDEN);
    const float4* g2_4 = reinterpret_cast<const float4*>(g2 + (size_t)h * HIDDEN);
    float4* out4 = reinterpret_cast<float4*>(out_hc + stream_off);

    auto combine4 = [&](int idx, float4 rv, float4 dv) {
        float4 sv = st4[idx];
        float4 a1 = __ldg(g1_4 + idx);
        float4 a2 = __ldg(g2_4 + idx);
        out4[idx] = make_float4(
            fmaf(a1.x, sv.x - rv.x, fmaf(a2.x, dv.x * sc, rv.x)),
            fmaf(a1.y, sv.y - rv.y, fmaf(a2.y, dv.y * sc, rv.y)),
            fmaf(a1.z, sv.z - rv.z, fmaf(a2.z, dv.z * sc, rv.z)),
            fmaf(a1.w, sv.w - rv.w, fmaf(a2.w, dv.w * sc, rv.w))
        );
    };
    combine4(tid, r0, d0);
    combine4(tid + 256, r1, d1);
}

// Per-stream RMS-matched LoopCD-Hidden extrapolation:
//   extrap = final + omega * (final - ref)
//   out = extrap * (rms(final) / rms(extrap))
__global__ void __launch_bounds__(256)
loop_cd_hidden_k(
    const float* final_hc,
    const float* __restrict__ ref_hc,
    float omega,
    float* out_hc,
    int B
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= HC_COUNT || b >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t stream_off = (size_t)b * HC_DIM + (size_t)h * HIDDEN;

    const float4* mf4 = reinterpret_cast<const float4*>(final_hc + stream_off);
    const float4* rf4 = reinterpret_cast<const float4*>(ref_hc + stream_off);
    float4 m0 = mf4[tid], m1 = mf4[tid + 256];
    float4 r0 = rf4[tid], r1 = rf4[tid + 256];

    float4 e0 = make_float4(m0.x + omega * (m0.x - r0.x), m0.y + omega * (m0.y - r0.y), m0.z + omega * (m0.z - r0.z), m0.w + omega * (m0.w - r0.w));
    float4 e1 = make_float4(m1.x + omega * (m1.x - r1.x), m1.y + omega * (m1.y - r1.y), m1.z + omega * (m1.z - r1.z), m1.w + omega * (m1.w - r1.w));

    float m_ss = fmaf(m0.x, m0.x, fmaf(m0.y, m0.y, fmaf(m0.z, m0.z, m0.w * m0.w)))
               + fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, m1.w * m1.w)));
    float e_ss = fmaf(e0.x, e0.x, fmaf(e0.y, e0.y, fmaf(e0.z, e0.z, e0.w * e0.w)))
               + fmaf(e1.x, e1.x, fmaf(e1.y, e1.y, fmaf(e1.z, e1.z, e1.w * e1.w)));
    m_ss = warp_sum(m_ss);
    e_ss = warp_sum(e_ss);
    __shared__ float sm_m[8], sm_e[8], sm_sc;
    if (lane == 0) { sm_m[warp] = m_ss; sm_e[warp] = e_ss; }
    __syncthreads();
    if (warp == 0) {
        float tm = (lane < 8) ? sm_m[lane] : 0.0f;
        float te = (lane < 8) ? sm_e[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tm += __shfl_xor_sync(0xffffffffu, tm, off);
            te += __shfl_xor_sync(0xffffffffu, te, off);
        }
        if (lane == 0) {
            sm_sc = sqrtf(tm * (1.0f / (float)HIDDEN) + RMS_EPS) * rsqrtf(te * (1.0f / (float)HIDDEN) + RMS_EPS);
        }
    }
    __syncthreads();
    const float sc = sm_sc;
    float4* out4 = reinterpret_cast<float4*>(out_hc + stream_off);
    out4[tid]       = make_float4(e0.x * sc, e0.y * sc, e0.z * sc, e0.w * sc);
    out4[tid + 256] = make_float4(e1.x * sc, e1.y * sc, e1.z * sc, e1.w * sc);
}

// ---- MTP Residual SwiGLU Adapter Kernels (B=1, FP16 weights, FP32 accumulation) ----

// Builds u_f16[4096] = [RMSNorm(mtp_x) * norm_m, RMSNorm(target_x) * norm_t]
__global__ void __launch_bounds__(256)
mtp_adapter_prep_k(
    const __half* __restrict__ mtp_x,    // [2048]
    const __half* __restrict__ target_x, // [2048]
    const __half* __restrict__ norm_m,   // [2048]
    const __half* __restrict__ norm_t,   // [2048]
    __half* __restrict__ u_out           // [4096]
) {
    const int half_idx = blockIdx.x; // 0 = mtp_x, 1 = target_x
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half* src = (half_idx == 0) ? mtp_x : target_x;
    const __half* nw  = (half_idx == 0) ? norm_m : norm_t;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    const uint4* nw8  = reinterpret_cast<const uint4*>(nw);
    uint4 v = src8[tid]; // 8 halfs = 256*8 = 2048
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float f[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 p = __half22float2(h2[j]);
        f[2 * j] = p.x;
        f[2 * j + 1] = p.y;
        ss = fmaf(p.x, p.x, fmaf(p.y, p.y, ss));
    }
    ss = warp_sum(ss);
    __shared__ float sm[8], sm_ir;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sm_ir = rsqrtf(tot * (1.0f / (float)HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float ir = sm_ir;

    uint4 wv = nw8[tid];
    const __half2* wh2 = reinterpret_cast<const __half2*>(&wv);
    uint4 out_v;
    __half2* oh2 = reinterpret_cast<__half2*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wp = __half22float2(wh2[j]);
        oh2[j] = __floats2half2_rn(f[2 * j] * ir * wp.x, f[2 * j + 1] * ir * wp.y);
    }
    reinterpret_cast<uint4*>(u_out + half_idx * HIDDEN)[tid] = out_v;
}

// Fused gate + up + SwiGLU: h[r] = silu(W_gate[r] . u) * (W_up[r] . u), K=4096
// 1 warp per output row, 4 warps/CTA
__global__ void __launch_bounds__(128)
mtp_adapter_swiglu_k(
    const __half* __restrict__ w_gate, // [inter, 4096]
    const __half* __restrict__ w_up,   // [inter, 4096]
    const __half* __restrict__ u,      // [4096]
    __half* __restrict__ h_out,        // [inter]
    int inter_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= inter_dim) return;

    const uint4* wg8 = reinterpret_cast<const uint4*>(w_gate + (size_t)row * 4096);
    const uint4* wu8 = reinterpret_cast<const uint4*>(w_up + (size_t)row * 4096);
    const uint4* u8  = reinterpret_cast<const uint4*>(u);

    float ag = 0.0f, au = 0.0f;
    for (int v = lane; v < 512; v += 32) {
        uint4 uv = __ldg(u8 + v);
        uint4 gv = __ldg(wg8 + v);
        uint4 pv = __ldg(wu8 + v);
        const __half2* uh = reinterpret_cast<const __half2*>(&uv);
        const __half2* gh = reinterpret_cast<const __half2*>(&gv);
        const __half2* ph = reinterpret_cast<const __half2*>(&pv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 uf = __half22float2(uh[j]);
            float2 gf = __half22float2(gh[j]);
            float2 pf = __half22float2(ph[j]);
            ag = fmaf(uf.x, gf.x, fmaf(uf.y, gf.y, ag));
            au = fmaf(uf.x, pf.x, fmaf(uf.y, pf.y, au));
        }
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        float act = silu_f32(ag) * au;
        h_out[row] = __float2half(fmaxf(-65504.0f, fminf(65504.0f, act)));
    }
}

// Residual down projection: mtp_x[r] += W_down[r] . h, M=2048, K=inter_dim
__global__ void __launch_bounds__(128)
mtp_adapter_down_add_k(
    const __half* __restrict__ w_down, // [2048, inter_dim]
    const __half* __restrict__ h_in,   // [inter_dim]
    __half* __restrict__ mtp_x_inout,  // [2048]
    int inter_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= HIDDEN) return;

    const int K8 = inter_dim >> 3;
    const uint4* wd8 = reinterpret_cast<const uint4*>(w_down + (size_t)row * inter_dim);
    const uint4* h8  = reinterpret_cast<const uint4*>(h_in);
    float acc = 0.0f;
    for (int v = lane; v < K8; v += 32) {
        uint4 wv = __ldg(wd8 + v);
        uint4 hv = __ldg(h8 + v);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]);
            float2 hf = __half22float2(hh[j]);
            acc = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float y = __half2float(mtp_x_inout[row]) + acc;
        mtp_x_inout[row] = __float2half(fmaxf(-65504.0f, fminf(65504.0f, y)));
    }
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_loop4hc_workspace_entry(
    const qwen4::Loop4HCEntryWeights* w,
    const float* anchor_hc,
    const float* prev0_hc,
    const float* prev1_hc,
    int num_prev,
    float* out_hc,
    float* scratch_f32,
    int B,
    void* stream
) {
    if (B <= 0 || num_prev < 1 || num_prev > 2) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t nB = static_cast<size_t>(B);

    // Scratch layout (total = B * 32,896 floats, fits inside ab.ple_scratch = B * 47,104 floats):
    float* s_tilde  = scratch_f32;                                    // [B, 8192]
    float* cat_flat = s_tilde + nB * qwen4::HC_DIM;                   // [B, 16384]
    float* mid      = cat_flat + nB * (2 * qwen4::HC_DIM);            // [B, 128]
    float* delta4   = mid + nB * qwen4::L4_RANK;                      // [B, 8192]

    dim3 grid(qwen4::HC_COUNT, B);
    qwen4::depth_attn_fused_k<<<grid, 256, 0, s>>>(
        anchor_hc, prev0_hc, prev1_hc, num_prev,
        w->q_proj, w->k_proj, w->q_horizon_emb, w->slot_biases,
        w->norm_s_w1, w->norm_a_w1,
        s_tilde, cat_flat, B
    );
    qwen4::launch_fp32_linear(w->entry_a, cat_flat, mid, qwen4::L4_RANK, 2 * qwen4::HC_DIM, B, s);
    qwen4::launch_fp32_linear(w->entry_b, mid, delta4, qwen4::HC_DIM, qwen4::L4_RANK, B, s);
    qwen4::bridge_combine_rms_match_k<<<grid, 256, 0, s>>>(
        anchor_hc, s_tilde, delta4, w->g_open_eff, w->g_mix_eff, out_hc, B
    );
}

void q4_loop4hc_cross_pass_mixer(
    const qwen4::Loop4HCMixerWeights* w,
    const float* x_hc,
    const float* tap0_hc,
    const float* tap1_hc,
    int num_prev,
    float* out_hc,
    float* scratch_f32,
    int B,
    void* stream
) {
    if (B <= 0 || num_prev < 1 || num_prev > 2) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t nB = static_cast<size_t>(B);

    // Scratch layout (total = B * 24,704 floats, fits inside ab.ple_scratch = B * 47,104 floats):
    float* m_tilde = scratch_f32;                           // [B, 8192]
    float* u_flat  = m_tilde + nB * qwen4::HC_DIM;          // [B, 8192]
    float* mid     = u_flat + nB * qwen4::HC_DIM;           // [B, 128]
    float* delta4  = mid + nB * qwen4::L4_RANK;             // [B, 8192]

    dim3 grid(qwen4::HC_COUNT, B);
    qwen4::depth_attn_fused_k<<<grid, 256, 0, s>>>(
        x_hc, tap0_hc, tap1_hc, num_prev,
        w->q_proj, w->k_proj, w->q_horizon_emb, w->slot_biases,
        w->norm_w1, nullptr,
        m_tilde, u_flat, B
    );
    qwen4::launch_fp32_linear(w->mix_a, u_flat, mid, qwen4::L4_RANK, qwen4::HC_DIM, B, s);
    qwen4::launch_fp32_linear(w->mix_b, mid, delta4, qwen4::HC_DIM, qwen4::L4_RANK, B, s);
    qwen4::bridge_combine_rms_match_k<<<grid, 256, 0, s>>>(
        x_hc, m_tilde, delta4, w->g_state_eff, w->gamma_eff, out_hc, B
    );
}

void q4_loop4hc_cd_hidden(
    const float* final_hc,
    const float* ref_hc,
    float omega,
    float* out_hc,
    int B,
    void* stream
) {
    if (B <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (omega == 0.0f) {
        if (out_hc != final_hc) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(out_hc, final_hc, (size_t)B * qwen4::HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        return;
    }
    dim3 grid(qwen4::HC_COUNT, B);
    qwen4::loop_cd_hidden_k<<<grid, 256, 0, s>>>(final_hc, ref_hc, omega, out_hc, B);
}

void q4_loop4hc_mtp_adapter(
    const qwen4::Loop4HCMtpAdapterWeights* w,
    void* mtp_x_inout_f16,
    const void* target_x_f16,
    void* scratch_buf,
    void* stream
) {
    if (!w || w->enabled == 0 || w->inter_dim <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* u_f16 = static_cast<__half*>(scratch_buf); // [4096]
    __half* h_f16 = u_f16 + 4096;                      // [inter_dim]

    qwen4::mtp_adapter_prep_k<<<2, 256, 0, s>>>(
        static_cast<const __half*>(mtp_x_inout_f16),
        static_cast<const __half*>(target_x_f16),
        static_cast<const __half*>(w->norm_m_f16),
        static_cast<const __half*>(w->norm_t_f16),
        u_f16
    );
    int grid_sw = (w->inter_dim + 3) / 4;
    qwen4::mtp_adapter_swiglu_k<<<grid_sw, 128, 0, s>>>(
        static_cast<const __half*>(w->w_gate_f16),
        static_cast<const __half*>(w->w_up_f16),
        u_f16,
        h_f16,
        w->inter_dim
    );
    int grid_dn = (qwen4::HIDDEN + 3) / 4;
    qwen4::mtp_adapter_down_add_k<<<grid_dn, 128, 0, s>>>(
        static_cast<const __half*>(w->w_down_f16),
        h_f16,
        static_cast<__half*>(mtp_x_inout_f16),
        w->inter_dim
    );
}

} // extern "C"
