#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>

namespace qwen4 {
namespace {

// Apply partial interleaved 3D M-RoPE (first 64 dims out of head_dim, half-split rotate_half style)
// matching Qwen4 config `mrope_interleaved: true, mrope_section: [11, 11, 10]`:
//   tid % 3 == 0 -> pos_t (11 freqs: 0,3,...,30)
//   tid % 3 == 1 -> pos_h (11 freqs: 1,4,...,31)
//   tid % 3 == 2 -> pos_w (10 freqs: 2,5,...,29)
//   x_rot[i]      = x[i] * cos - x[i + 32] * sin   for i in 0..31
//   x_rot[i + 32] = x[i + 32] * cos + x[i] * sin
//   x_rot[64..]   = x[64..] unchanged!
// When pos_t == pos_h == pos_w (text tokens), this collapses identically to 1D RoPE.
__device__ __forceinline__ void apply_partial_mrope_64_smem(float* vec, int pos_t, int pos_h, int pos_w, int tid) {
    if (tid < 32) {
        const int m = tid % 3;
        const int p = (m == 0) ? pos_t : ((m == 1) ? pos_h : pos_w);
        float freq = __powf(QSA_ROPE_THETA, -((float)(2 * tid) / (float)QSA_ROPE_DIM));
        float angle = (float)p * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        float x0 = vec[tid];
        float x1 = vec[tid + 32];
        vec[tid]      = x0 * c - x1 * s;
        vec[tid + 32] = x1 * c + x0 * s;
    }
}

// Store one 256-dim vector into K or V cache at `pos` for `kv_h` in format BF16 / FP8 / Q4.
// Called by 256 threads with `vec[256]` in shared memory!
__device__ __forceinline__ void store_kv_head(
    const float* s_vec,
    void* cache_base,
    void* scales_base,
    int pos,
    int kv_h,
    int kv_format,
    int d
) {
    if (kv_format == (int)KVFormat::BF16) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(cache_base)
            + (size_t)pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        dst[d] = __float2bfloat16(s_vec[d]);
    } else if (kv_format == (int)KVFormat::FP8) {
        // Per-head FP8 E4M3 + FP16 scale
        float amax = fabsf(s_vec[d]);
        amax = warp_max(amax);
        __shared__ float sm[8];
        int lane = d & 31, warp = d >> 5;
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        __shared__ float inv_sc;
        if (d == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
            float sc = fmaxf(m / 448.0f, 1e-12f);
            reinterpret_cast<__half*>(scales_base)[(size_t)pos * QSA_NUM_KV_HEADS + kv_h] = __float2half(sc);
            inv_sc = 1.0f / sc;
        }
        __syncthreads();
        uint8_t* dst = reinterpret_cast<uint8_t*>(cache_base)
            + (size_t)pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        __nv_fp8_e4m3 q(s_vec[d] * inv_sc);
        dst[d] = q.__x;
    } else {
        // Signed INT4 [-7..7] with group-64 FP16 scale (4 groups per 256-dim head)
        int grp = d >> 6; // 0..3
        int in_g = d & 63;
        float v = s_vec[d];
        float amax = warp_max(fabsf(v));
        __shared__ float gm[8];
        int lane = d & 31, warp = d >> 5;
        if (lane == 0) gm[warp] = amax;
        __syncthreads();
        float gmax = fmaxf(gm[grp * 2], gm[grp * 2 + 1]);
        float sc = fmaxf(gmax / 7.0f, 1e-12f);
        if (in_g == 0) {
            reinterpret_cast<__half*>(scales_base)[(size_t)pos * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD + grp]
                = __float2half(sc);
        }
        int q = __float2int_rn(v / sc);
        q = max(-7, min(7, q));
        // Pack pairs (even, odd) into bytes using shared memory
        __shared__ uint8_t qnib[QSA_HEAD_DIM];
        qnib[d] = (uint8_t)(q & 0x0F);
        __syncthreads();
        if ((d & 1) == 0) {
            uint8_t packed = qnib[d] | (qnib[d + 1] << 4);
            uint8_t* dst = reinterpret_cast<uint8_t*>(cache_base)
                + (size_t)pos * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2);
            dst[d >> 1] = packed;
        }
    }
}

// Deinterleave [Q | gate], apply zero-centered q_norm + partial M-RoPE(64), output q_out and gate_out.
// Grid: (QSA_NUM_Q_HEADS = 16, B), Block: 256 threads
__global__ void qsa_prep_q_k(
    const float* __restrict__ q_gate_in, // [B, 16, 512]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256]
    float* __restrict__ q_out,           // [B, 16, 256]
    float* __restrict__ gate_out,        // [B, 16, 256]
    const int32_t* pos_dev,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev, // optional [B, 3] (t, h, w)
    int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (h >= QSA_NUM_Q_HEADS || b >= B) return;

    int pt, ph, pw;
    if (mrope_pos_dev != nullptr) {
        pt = mrope_pos_dev[b * 3 + 0];
        ph = mrope_pos_dev[b * 3 + 1];
        pw = mrope_pos_dev[b * 3 + 2];
    } else {
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + b;
    }
    const float* src = q_gate_in + (size_t)b * QSA_QGATE_DIM + (size_t)h * (2 * QSA_HEAD_DIM);
    float qv = src[d];
    float gv = src[QSA_HEAD_DIM + d];
    gate_out[(size_t)b * QSA_Q_DIM + (size_t)h * QSA_HEAD_DIM + d] = gv;

    float sq = warp_sum(qv * qv);
    __shared__ float sm[8];
    int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        inv_rms = rsqrtf(tot * (1.0f / (float)QSA_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    __shared__ float sq_vec[QSA_HEAD_DIM];
    sq_vec[d] = qv * inv_rms * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    apply_partial_mrope_64_smem(sq_vec, pt, ph, pw, d);
    __syncthreads();

    q_out[(size_t)b * QSA_Q_DIM + (size_t)h * QSA_HEAD_DIM + d] = sq_vec[d];
}

// Prep K (k_norm + partial M-RoPE) and V, store both into KV cache at `kv_pos + b`.
// Grid: (QSA_NUM_KV_HEADS = 2, B), Block: 256 threads
__global__ void qsa_prep_store_kv_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    void* k_cache, void* v_cache,
    void* k_scales, void* v_scales,
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int kv_format
) {
    int kv_h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (kv_h >= QSA_NUM_KV_HEADS || b >= B) return;

    const int kv_pos = ((pos_host >= 0) ? pos_host : pos_dev[0]) + b;
    int pt, ph, pw;
    if (mrope_pos_dev != nullptr) {
        pt = mrope_pos_dev[b * 3 + 0];
        ph = mrope_pos_dev[b * 3 + 1];
        pw = mrope_pos_dev[b * 3 + 2];
    } else {
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + b;
    }
    float kv = k_in[(size_t)b * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM + d];
    float vv = v_in[(size_t)b * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM + d];

    float sq = warp_sum(kv * kv);
    __shared__ float sm[8];
    int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        inv_rms = rsqrtf(tot * (1.0f / (float)QSA_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    __shared__ float sk_vec[QSA_HEAD_DIM];
    __shared__ float sv_vec[QSA_HEAD_DIM];
    sk_vec[d] = kv * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]));
    sv_vec[d] = vv;
    __syncthreads();
    apply_partial_mrope_64_smem(sk_vec, pt, ph, pw, d);
    __syncthreads();

    store_kv_head(sk_vec, k_cache, k_scales, kv_pos, kv_h, kv_format, d);
    __syncthreads();
    store_kv_head(sv_vec, v_cache, v_scales, kv_pos, kv_h, kv_format, d);
}

// ---- QSA Indexer: Update compressed K-pool (compress_ratio=4) & Score/Select Top-512 Blocks ----

// Step 1: Sequentially push B tokens' raw K_idx [128] into the 4-token tail buffer;
// whenever slot 3 fills (i.e. (kv_pos + b) % 4 == 3), mean-pool 4 keys -> k_layernorm (1+w)
// -> partial M-RoPE(64) at slot 0's (t, h, w) -> quantize to FP8 + F32 scale in idx_k_pool.
// Single CTA of 128 threads (super cheap: 128 dims!).
__global__ void qsa_indexer_update_kpool_k(
    const float* __restrict__ idx_qk_in,        // [B, 640] (K starts at offset 512)
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    float* __restrict__ tail_k,                 // [4, 128]
    int32_t* __restrict__ tail_pos,             // [4, 3] (t, h, w) per tail slot
    uint8_t* __restrict__ k_pool_fp8,           // [max_blocks, 128]
    float* __restrict__ k_pool_scales,          // [max_blocks]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int max_blocks
) {
    int d = threadIdx.x;
    const int base_kv_pos = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int base_rope_pos = (rope_pos_host >= 0) ? rope_pos_host : pos_dev[1];

    __shared__ float s_mean[IDX_HEAD_DIM];
    __shared__ float sm[4];
    __shared__ float inv_rms;
    __shared__ float block_sc;

    for (int b = 0; b < B; ++b) {
        int kv_pos = base_kv_pos + b;
        int slot = kv_pos & 3; // kv_pos % 4
        float kv = idx_qk_in[(size_t)b * IDX_QK_DIM + (IDX_NUM_Q_HEADS * IDX_HEAD_DIM) + d];
        tail_k[slot * IDX_HEAD_DIM + d] = kv;
        if (d == 0) {
            if (mrope_pos_dev != nullptr) {
                tail_pos[slot * 3 + 0] = mrope_pos_dev[b * 3 + 0];
                tail_pos[slot * 3 + 1] = mrope_pos_dev[b * 3 + 1];
                tail_pos[slot * 3 + 2] = mrope_pos_dev[b * 3 + 2];
            } else {
                int rp = base_rope_pos + b;
                tail_pos[slot * 3 + 0] = rp;
                tail_pos[slot * 3 + 1] = rp;
                tail_pos[slot * 3 + 2] = rp;
            }
        }
        __syncthreads();

        if (slot == 3) {
            int blk = kv_pos >> 2;
            if (blk < max_blocks) {
                float m = 0.25f * (tail_k[0 * IDX_HEAD_DIM + d] +
                                   tail_k[1 * IDX_HEAD_DIM + d] +
                                   tail_k[2 * IDX_HEAD_DIM + d] +
                                   tail_k[3 * IDX_HEAD_DIM + d]);
                float sq = warp_sum(m * m);
                int lane = d & 31, warp = d >> 5;
                if (lane == 0) sm[warp] = sq;
                __syncthreads();
                if (d == 0) {
                    float tot = sm[0] + sm[1] + sm[2] + sm[3];
                    inv_rms = rsqrtf(tot * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
                }
                __syncthreads();

                s_mean[d] = m * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]));
                __syncthreads();
                apply_partial_mrope_64_smem(s_mean, tail_pos[0], tail_pos[1], tail_pos[2], d);
                __syncthreads();

                // Quantize compressed block key to FP8 E4M3 + per-block F32 scale
                float am = warp_max(fabsf(s_mean[d]));
                if (lane == 0) sm[warp] = am;
                __syncthreads();
                if (d == 0) {
                    float mx = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
                    block_sc = fmaxf(mx / 448.0f, 1e-12f);
                    k_pool_scales[blk] = block_sc;
                }
                __syncthreads();
                __nv_fp8_e4m3 q(s_mean[d] / block_sc);
                k_pool_fp8[(size_t)blk * IDX_HEAD_DIM + d] = q.__x;
                __syncthreads();
            }
        }
    }
}

// Step 2a (B = 1..8 decode/verify fast path): 24 CTAs x B tokens x 8 warps score all completed blocks
// with 100% coalesced 128-byte warp reads (4 FP8 bytes per lane x 32 lanes).
// CUDA Graph safe: reads pos_dev dynamically; exits immediately if complete_groups <= 512.
static constexpr int IDX_B1_CTAS = 24;

__global__ void __launch_bounds__(256)
qsa_indexer_score_smallb_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const uint8_t* __restrict__ k_pool_fp8,     // [max_blocks, 128]
    const float* __restrict__ k_pool_scales,    // [max_blocks]
    float* __restrict__ scores_buf,             // [B, max_blocks]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int max_blocks
) {
    const int b = blockIdx.y;
    const int kv_pos = ((pos_host >= 0) ? pos_host : pos_dev[0]) + b;
    const int complete_groups = (kv_pos + 1) >> 2;
    if (complete_groups <= IDX_BUDGET_BLOCKS) return;

    int pt, ph, pw;
    if (mrope_pos_dev != nullptr) {
        pt = mrope_pos_dev[b * 3 + 0];
        ph = mrope_pos_dev[b * 3 + 1];
        pw = mrope_pos_dev[b * 3 + 2];
    } else {
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + b;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qk_b = idx_qk_in + (size_t)b * IDX_QK_DIM;
    float* sc_b = scores_buf + (size_t)b * max_blocks;

    __shared__ float sq[IDX_NUM_Q_HEADS][IDX_HEAD_DIM];
    __shared__ float sm[4];
    for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
        if (tid < IDX_HEAD_DIM) {
            float v = qk_b[(size_t)h * IDX_HEAD_DIM + tid];
            float s2 = warp_sum(v * v);
            if (lane == 0) sm[warp] = s2;
            sq[h][tid] = v;
        }
        __syncthreads();
        if (tid < IDX_HEAD_DIM) {
            float ir = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
            sq[h][tid] = sq[h][tid] * ir * (1.0f + __bfloat162float(q_norm_w[tid]));
        }
        __syncthreads();
        apply_partial_mrope_64_smem(sq[h], pt, ph, pw, tid);
        __syncthreads();
    }

    // Hold this lane's 4 query dims per head in registers (4x4 = 16 regs, zero smem traffic in loop!)
    const int d0_i = lane * 4;
    float q00 = sq[0][d0_i + 0], q01 = sq[0][d0_i + 1], q02 = sq[0][d0_i + 2], q03 = sq[0][d0_i + 3];
    float q10 = sq[1][d0_i + 0], q11 = sq[1][d0_i + 1], q12 = sq[1][d0_i + 2], q13 = sq[1][d0_i + 3];
    float q20 = sq[2][d0_i + 0], q21 = sq[2][d0_i + 1], q22 = sq[2][d0_i + 2], q23 = sq[2][d0_i + 3];
    float q30 = sq[3][d0_i + 0], q31 = sq[3][d0_i + 1], q32 = sq[3][d0_i + 2], q33 = sq[3][d0_i + 3];

    const int global_warp = blockIdx.x * 8 + warp;
    const int warp_stride = gridDim.x * 8;
    for (int blk = global_warp; blk < complete_groups; blk += warp_stride) {
        uint32_t raw4 = *reinterpret_cast<const uint32_t*>(k_pool_fp8 + (size_t)blk * IDX_HEAD_DIM + d0_i);
        float2 k01 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 & 0xFFFFu)));
        float2 k23 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 >> 16)));
        float d0 = warp_sum(fmaf(q00, k01.x, fmaf(q01, k01.y, fmaf(q02, k23.x, q03 * k23.y))));
        float d1 = warp_sum(fmaf(q10, k01.x, fmaf(q11, k01.y, fmaf(q12, k23.x, q13 * k23.y))));
        float d2 = warp_sum(fmaf(q20, k01.x, fmaf(q21, k01.y, fmaf(q22, k23.x, q23 * k23.y))));
        float d3 = warp_sum(fmaf(q30, k01.x, fmaf(q31, k01.y, fmaf(q32, k23.x, q33 * k23.y))));
        if (lane == 0) {
            float ksc = k_pool_scales[blk];
            sc_b[blk] = (fmaxf(d0 * ksc, 0.0f) + fmaxf(d1 * ksc, 0.0f) +
                         fmaxf(d2 * ksc, 0.0f) + fmaxf(d3 * ksc, 0.0f)) * INV_SQRT_IDX_HD;
        }
    }
}

// Helper: exact top-512 selection from scores[0..complete_groups-1] using 256-bin histogram + 12-step refine.
__device__ __forceinline__ void select_top512_from_scores(
    const float* __restrict__ sc,
    int32_t* __restrict__ out,
    int complete_groups,
    int tid
) {
    float local_max = 0.0f;
    for (int blk = tid; blk < complete_groups; blk += blockDim.x) {
        local_max = fmaxf(local_max, sc[blk]);
    }
    local_max = warp_max(local_max);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = local_max;
    __syncthreads();

    __shared__ float s_gmax, s_lo, s_hi;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt;
    if (tid == 0) {
        float gmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm[w]);
        s_gmax = gmax;
    }
    s_hist[tid] = 0;
    __syncthreads();

    const float gmax = s_gmax;
    if (gmax <= 1e-12f) {
        for (int i = tid; i < IDX_BUDGET_BLOCKS; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    // 1-pass 256-bin histogram narrows threshold interval by 256x immediately!
    const float inv_bin = 255.0f / (gmax + 1e-6f);
    for (int blk = tid; blk < complete_groups; blk += blockDim.x) {
        int b = min(255, max(0, (int)(sc[blk] * inv_bin)));
        atomicAdd(&s_hist[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0;
        int cut_bin = 0;
        for (int b = 255; b >= 0; --b) {
            cum += s_hist[b];
            if ((int)cum >= IDX_BUDGET_BLOCKS) {
                cut_bin = b;
                break;
            }
        }
        float bin_w = (gmax + 1e-6f) / 255.0f;
        s_lo = (float)cut_bin * bin_w;
        s_hi = (float)(cut_bin + 1) * bin_w + 1e-6f;
    }
    __syncthreads();

    // 12-step binary refinement inside the single boundary bin (~1e-6 relative accuracy!)
    for (int iter = 0; iter < 12; ++iter) {
        float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        uint32_t c = 0;
        for (int blk = tid; blk < complete_groups; blk += blockDim.x) {
            if (sc[blk] > mid) c++;
        }
        c = (uint32_t)warp_sum((float)c);
        if ((tid & 31) == 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0) {
            if ((int)s_cnt >= IDX_BUDGET_BLOCKS) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    const float thresh = s_hi;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    for (int blk = tid; blk < complete_groups; blk += blockDim.x) {
        if (sc[blk] > thresh) {
            uint32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
        }
    }
    __syncthreads();

    for (int blk = tid; blk < complete_groups; blk += blockDim.x) {
        if (sc[blk] <= thresh && sc[blk] >= s_lo - 1e-7f) {
            uint32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
        }
    }
    __syncthreads();

    for (int i = tid; i < IDX_BUDGET_BLOCKS; i += blockDim.x) {
        if ((uint32_t)i >= s_cnt) out[i] = -1;
    }
}

__global__ void __launch_bounds__(256)
qsa_indexer_select_smallb_k(
    const float* __restrict__ scores_buf,
    int32_t* __restrict__ topk_blocks_out,
    const int32_t* pos_dev,
    int pos_host,
    int max_blocks
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = ((pos_host >= 0) ? pos_host : *pos_dev) + b;
    const int complete_groups = (pos + 1) >> 2;
    int32_t* out = topk_blocks_out + (size_t)b * IDX_BUDGET_BLOCKS;
    if (complete_groups <= IDX_BUDGET_BLOCKS) {
        for (int i = tid; i < IDX_BUDGET_BLOCKS; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }
    select_top512_from_scores(scores_buf + (size_t)b * max_blocks, out, complete_groups, tid);
}

// Step 2b (B > 1 prefill/verify): 1 CTA per token, 8 warps cooperatively score blocks with
// 100% coalesced 128-byte warp reads + 256-bin histogram top-512 selection.
// Grid: (B), Block: 256 threads
__global__ void __launch_bounds__(256)
qsa_indexer_score_select_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const uint8_t* __restrict__ k_pool_fp8,     // [max_blocks, 128]
    const float* __restrict__ k_pool_scales,    // [max_blocks]
    float* __restrict__ scores_buf,             // [B, max_blocks]
    int32_t* __restrict__ topk_blocks_out,      // [B, 512]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int max_blocks
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const int kv_pos = ((pos_host >= 0) ? pos_host : pos_dev[0]) + b;
    const int complete_groups = (kv_pos + 1) >> 2;

    int32_t* out = topk_blocks_out + (size_t)b * IDX_BUDGET_BLOCKS;
    if (complete_groups <= IDX_BUDGET_BLOCKS) {
        for (int i = tid; i < IDX_BUDGET_BLOCKS; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    int pt, ph, pw;
    if (mrope_pos_dev != nullptr) {
        pt = mrope_pos_dev[b * 3 + 0];
        ph = mrope_pos_dev[b * 3 + 1];
        pw = mrope_pos_dev[b * 3 + 2];
    } else {
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + b;
    }

    __shared__ float sq[IDX_NUM_Q_HEADS][IDX_HEAD_DIM];
    __shared__ float sm[4];
    for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
        if (tid < IDX_HEAD_DIM) {
            float v = idx_qk_in[(size_t)b * IDX_QK_DIM + (size_t)h * IDX_HEAD_DIM + tid];
            float s2 = warp_sum(v * v);
            if (lane == 0) sm[warp] = s2;
            sq[h][tid] = v;
        }
        __syncthreads();
        if (tid < IDX_HEAD_DIM) {
            float ir = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
            sq[h][tid] = sq[h][tid] * ir * (1.0f + __bfloat162float(q_norm_w[tid]));
        }
        __syncthreads();
        apply_partial_mrope_64_smem(sq[h], pt, ph, pw, tid);
        __syncthreads();
    }

    const int d0_i = lane * 4;
    float q00 = sq[0][d0_i + 0], q01 = sq[0][d0_i + 1], q02 = sq[0][d0_i + 2], q03 = sq[0][d0_i + 3];
    float q10 = sq[1][d0_i + 0], q11 = sq[1][d0_i + 1], q12 = sq[1][d0_i + 2], q13 = sq[1][d0_i + 3];
    float q20 = sq[2][d0_i + 0], q21 = sq[2][d0_i + 1], q22 = sq[2][d0_i + 2], q23 = sq[2][d0_i + 3];
    float q30 = sq[3][d0_i + 0], q31 = sq[3][d0_i + 1], q32 = sq[3][d0_i + 2], q33 = sq[3][d0_i + 3];

    float* sc = scores_buf + (size_t)b * max_blocks;
    for (int blk = warp; blk < complete_groups; blk += 8) {
        uint32_t raw4 = *reinterpret_cast<const uint32_t*>(k_pool_fp8 + (size_t)blk * IDX_HEAD_DIM + d0_i);
        float2 k01 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 & 0xFFFFu)));
        float2 k23 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 >> 16)));
        float d0 = warp_sum(fmaf(q00, k01.x, fmaf(q01, k01.y, fmaf(q02, k23.x, q03 * k23.y))));
        float d1 = warp_sum(fmaf(q10, k01.x, fmaf(q11, k01.y, fmaf(q12, k23.x, q13 * k23.y))));
        float d2 = warp_sum(fmaf(q20, k01.x, fmaf(q21, k01.y, fmaf(q22, k23.x, q23 * k23.y))));
        float d3 = warp_sum(fmaf(q30, k01.x, fmaf(q31, k01.y, fmaf(q32, k23.x, q33 * k23.y))));
        if (lane == 0) {
            float ksc = k_pool_scales[blk];
            sc[blk] = (fmaxf(d0 * ksc, 0.0f) + fmaxf(d1 * ksc, 0.0f) +
                       fmaxf(d2 * ksc, 0.0f) + fmaxf(d3 * ksc, 0.0f)) * INV_SQRT_IDX_HD;
        }
    }
    __syncthreads();

    select_top512_from_scores(sc, out, complete_groups, tid);
}

// ---- KV Cache Dequant Helpers for Sparse Attention ----

__device__ __forceinline__ float load_kv_elem(
    const void* cache_base, const void* scales_base,
    int tok_pos, int kv_h, int d, int kv_format
) {
    if (kv_format == (int)KVFormat::BF16) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(cache_base)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        return __bfloat162float(p[d]);
    } else if (kv_format == (int)KVFormat::FP8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_base)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        float sc = __half2float(reinterpret_cast<const __half*>(scales_base)[(size_t)tok_pos * QSA_NUM_KV_HEADS + kv_h]);
        return cvt_e4m3_to_float(p[d]) * sc;
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_base)
            + (size_t)tok_pos * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2);
        uint8_t byte = p[d >> 1];
        int nib = (d & 1) ? ((int)(byte >> 4)) : ((int)(byte & 0x0F));
        if (nib >= 8) nib -= 16; // sign-extend 4-bit signed int [-7..7]
        int grp = d >> 6;
        float sc = __half2float(reinterpret_cast<const __half*>(scales_base)[
            (size_t)tok_pos * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD + grp]);
        return (float)nib * sc;
    }
}

// GQA-8 Fused Warp-Cooperative Qwen Sparse Attention (prefill B > 1 & verify):
//   1 CTA handles 1 (kv_head, token_b) = ALL 8 query heads sharing kv_head!
//   256 threads = 8 warps (1 warp per Q head, 32 lanes x 8 dims = 256 head_dim in registers!).
//   For each selected 4-token block: all 256 threads load K[4][256] and V[4][256] ONCE into
//   shared memory (8x less KV memory traffic, 8x fewer barriers!), then all 8 warps attend
//   purely in registers with bank-conflict-free shared memory reads!
//
// Grid: (QSA_NUM_KV_HEADS = 2, B), Block: 256 threads
__global__ void __launch_bounds__(256)
qsa_sparse_attn_k(
    const float* __restrict__ q_in,          // [B, 16, 256]
    const float* __restrict__ gate_in,       // [B, 16, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks, // [B, 512]
    const int32_t* pos_dev,
    int pos_host,
    int B,
    int kv_format,
    __half* __restrict__ o_gated_f16         // [B, 4096]
) {
    const int kv_h = blockIdx.x; // 0 or 1
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    if (kv_h >= QSA_NUM_KV_HEADS || b >= B) return;

    const int warp = tid >> 5;   // 0..7 -> Q head within KV group
    const int lane = tid & 31;   // 0..31
    const int qh = kv_h * QSA_GQA_RATIO + warp;

    const int pos = ((pos_host >= 0) ? pos_host : *pos_dev) + b;
    const int complete_groups = (pos + 1) >> 2;
    const int n_blocks = min(complete_groups, IDX_BUDGET_BLOCKS);
    const int tail_start = complete_groups << 2;
    const int tail_len = (pos + 1) - tail_start; // 0..3

    const size_t q_off = (size_t)b * QSA_Q_DIM + (size_t)qh * QSA_HEAD_DIM;
    const int32_t* blk_list = topk_blocks + (size_t)b * IDX_BUDGET_BLOCKS;

    float qv[8];
    float o_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = q_in[q_off + lane + j * 32] * INV_SQRT_QSA_HD;
        o_acc[j] = 0.0f;
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    __shared__ float s_k[4][QSA_HEAD_DIM];
    __shared__ float s_v[4][QSA_HEAD_DIM];

    // 1. Attend selected compressed blocks (each block = 4 consecutive tokens, loaded ONCE for all 8 Q heads!)
    for (int bi = 0; bi < n_blocks; ++bi) {
        int blk = blk_list[bi];
        if (blk < 0) continue;
        int t0 = blk << 2;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_k[r][tid] = load_kv_elem(k_cache, k_scales, t0 + r, kv_h, tid, kv_format);
            s_v[r][tid] = load_kv_elem(v_cache, v_scales, t0 + r, kv_h, tid, kv_format);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float partial = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                partial = fmaf(qv[j], s_k[r][lane + j * 32], partial);
            }
            float dot = warp_sum(partial);
            float m_new = fmaxf(m_run, dot);
            float alpha = __expf(m_run - m_new);
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j] = o_acc[j] * alpha + p * s_v[r][lane + j * 32];
            }
            m_run = m_new;
        }
        __syncthreads();
    }

    // 2. Attend uncompressed trailing tail [tail_start .. pos] (0..3 tokens)
    if (tail_len > 0) {
        for (int r = 0; r < tail_len; ++r) {
            s_k[r][tid] = load_kv_elem(k_cache, k_scales, tail_start + r, kv_h, tid, kv_format);
            s_v[r][tid] = load_kv_elem(v_cache, v_scales, tail_start + r, kv_h, tid, kv_format);
        }
        __syncthreads();
        for (int r = 0; r < tail_len; ++r) {
            float partial = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                partial = fmaf(qv[j], s_k[r][lane + j * 32], partial);
            }
            float dot = warp_sum(partial);
            float m_new = fmaxf(m_run, dot);
            float alpha = __expf(m_run - m_new);
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j] = o_acc[j] * alpha + p * s_v[r][lane + j * 32];
            }
            m_run = m_new;
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int dd = lane + j * 32;
        float out_v = o_acc[j] * inv_l;
        o_gated_f16[q_off + dd] = f32_to_f16_safe(out_v * sigmoid_f32(gate_in[q_off + dd]));
    }
}

// Split-K GQA-8 FlashDecoding for B = 1..8 decode/verify:
// Launches 2 KV heads x n_splits x B tokens = 20..32 GQA-8 CTAs (saturates all 24 RTX 4060 SMs!)
// Fits in the exact same 66,560-float scratch buffer (B * n_splits <= 16, zero extra VRAM!).
static constexpr int QSA_DECODE_SPLITS = 16;

__global__ void __launch_bounds__(256)
qsa_sparse_attn_split_k(
    const float* __restrict__ q_in,          // [B, 16, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks, // [B, 512]
    const int32_t* pos_dev,
    int pos_host,
    int kv_format,
    int n_splits,
    float* __restrict__ split_o,             // [B, 16, n_splits, 256]
    float* __restrict__ split_ml             // [B, 16, n_splits, 2] (m, l)
) {
    const int kv_h = blockIdx.x; // 0 or 1
    const int sp = blockIdx.y;   // 0..n_splits-1
    const int b = blockIdx.z;    // 0..B-1
    const int tid = threadIdx.x; // 0..255
    if (kv_h >= QSA_NUM_KV_HEADS || sp >= n_splits) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh = kv_h * QSA_GQA_RATIO + warp;

    const int pos = ((pos_host >= 0) ? pos_host : *pos_dev) + b;
    const int complete_groups = (pos + 1) >> 2;
    const int n_blocks = min(complete_groups, IDX_BUDGET_BLOCKS);
    const int tail_start = complete_groups << 2;
    const int tail_len = (pos + 1) - tail_start;

    const int blk_per_sp = (n_blocks + n_splits - 1) / n_splits;
    const int b_begin = sp * blk_per_sp;
    const int b_end = min(b_begin + blk_per_sp, n_blocks);

    const float* q_b = q_in + (size_t)b * QSA_Q_DIM;
    const int32_t* topk_b = topk_blocks + (size_t)b * IDX_BUDGET_BLOCKS;
    const size_t q_off = (size_t)qh * QSA_HEAD_DIM;
    float qv[8];
    float o_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qv[j] = q_b[q_off + lane + j * 32] * INV_SQRT_QSA_HD;
        o_acc[j] = 0.0f;
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    __shared__ float s_k[4][QSA_HEAD_DIM];
    __shared__ float s_v[4][QSA_HEAD_DIM];

    for (int bi = b_begin; bi < b_end; ++bi) {
        int blk = topk_b[bi];
        if (blk < 0) continue;
        int t0 = blk << 2;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_k[r][tid] = load_kv_elem(k_cache, k_scales, t0 + r, kv_h, tid, kv_format);
            s_v[r][tid] = load_kv_elem(v_cache, v_scales, t0 + r, kv_h, tid, kv_format);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float partial = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                partial = fmaf(qv[j], s_k[r][lane + j * 32], partial);
            }
            float dot = warp_sum(partial);
            float m_new = fmaxf(m_run, dot);
            float alpha = __expf(m_run - m_new);
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j] = o_acc[j] * alpha + p * s_v[r][lane + j * 32];
            }
            m_run = m_new;
        }
        __syncthreads();
    }

    if (sp == 0 && tail_len > 0) {
        for (int r = 0; r < tail_len; ++r) {
            s_k[r][tid] = load_kv_elem(k_cache, k_scales, tail_start + r, kv_h, tid, kv_format);
            s_v[r][tid] = load_kv_elem(v_cache, v_scales, tail_start + r, kv_h, tid, kv_format);
        }
        __syncthreads();
        for (int r = 0; r < tail_len; ++r) {
            float partial = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                partial = fmaf(qv[j], s_k[r][lane + j * 32], partial);
            }
            float dot = warp_sum(partial);
            float m_new = fmaxf(m_run, dot);
            float alpha = __expf(m_run - m_new);
            float p = __expf(dot - m_new);
            l_run = l_run * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j] = o_acc[j] * alpha + p * s_v[r][lane + j * 32];
            }
            m_run = m_new;
        }
    }

    const size_t slot = ((size_t)b * QSA_NUM_Q_HEADS + qh) * n_splits + sp;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        split_o[slot * QSA_HEAD_DIM + lane + j * 32] = o_acc[j];
    }
    if (lane == 0) {
        split_ml[slot * 2 + 0] = m_run;
        split_ml[slot * 2 + 1] = l_run;
    }
}

__global__ void __launch_bounds__(256)
qsa_sparse_attn_merge_k(
    const float* __restrict__ split_o,   // [B, 16, n_splits, 256]
    const float* __restrict__ split_ml,  // [B, 16, n_splits, 2]
    const float* __restrict__ gate_in,   // [B, 16, 256]
    int n_splits,
    __half* __restrict__ o_gated_f16     // [B, 16, 256]
) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (qh >= QSA_NUM_Q_HEADS) return;

    float m_max = -1e30f;
    float ms[QSA_DECODE_SPLITS], ls[QSA_DECODE_SPLITS];
    const size_t base_slot = ((size_t)b * QSA_NUM_Q_HEADS + qh) * n_splits;
    for (int sp = 0; sp < n_splits; ++sp) {
        size_t slot = base_slot + sp;
        ms[sp] = split_ml[slot * 2 + 0];
        ls[sp] = split_ml[slot * 2 + 1];
        if (ls[sp] > 0.0f) m_max = fmaxf(m_max, ms[sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (ls[sp] > 0.0f) {
            float w = __expf(ms[sp] - m_max);
            l_tot += ls[sp] * w;
            size_t slot = base_slot + sp;
            o_tot += split_o[slot * QSA_HEAD_DIM + d] * w;
        }
    }
    size_t q_off = (size_t)b * QSA_Q_DIM + (size_t)qh * QSA_HEAD_DIM + d;
    float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    o_gated_f16[q_off] = f32_to_f16_safe(out_v * sigmoid_f32(gate_in[q_off]));
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_qsa_prep_store_kv(
    const float* q_gate_in, const float* k_in, const float* v_in,
    const void* q_norm_bf16, const void* k_norm_bf16,
    float* q_out, float* gate_out,
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    int B, int kv_format, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 gq(qwen4::QSA_NUM_Q_HEADS, B);
    qwen4::qsa_prep_q_k<<<gq, qwen4::QSA_HEAD_DIM, 0, s>>>(
        q_gate_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        q_out, gate_out, pos_dev, rope_pos_host, mrope_pos_dev, B);

    dim3 gkv(qwen4::QSA_NUM_KV_HEADS, B);
    qwen4::qsa_prep_store_kv_k<<<gkv, qwen4::QSA_HEAD_DIM, 0, s>>>(
        k_in, v_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        k_cache, v_cache, k_scales, v_scales, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, B, kv_format);
}

void q4_qsa_indexer_and_select(
    const float* idx_qk_in, const void* q_norm_bf16, const void* k_norm_bf16,
    float* idx_tail_k, int32_t* idx_tail_pos,
    void* idx_k_pool_fp8, float* idx_k_pool_scales,
    float* scores_scratch, int32_t* topk_blocks_out,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    int B, int max_blocks, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    qwen4::qsa_indexer_update_kpool_k<<<1, qwen4::IDX_HEAD_DIM, 0, s>>>(
        idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        idx_tail_k, idx_tail_pos,
        reinterpret_cast<uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
        pos_dev, pos_host, rope_pos_host, mrope_pos_dev, B, max_blocks);

    if (B >= 1 && B <= 8) {
        dim3 g_sc(qwen4::IDX_B1_CTAS, B);
        qwen4::qsa_indexer_score_smallb_k<<<g_sc, 256, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
            reinterpret_cast<const uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            scores_scratch, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, max_blocks);
        qwen4::qsa_indexer_select_smallb_k<<<B, 256, 0, s>>>(
            scores_scratch, topk_blocks_out, pos_dev, pos_host, max_blocks);
    } else {
        qwen4::qsa_indexer_score_select_k<<<B, 256, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
            reinterpret_cast<const uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            scores_scratch, topk_blocks_out, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, B, max_blocks);
    }
}

void q4_qsa_indexer_update_kpool_only(
    const float* idx_qk_in, const void* k_norm_bf16,
    float* idx_tail_k, int32_t* idx_tail_pos,
    void* idx_k_pool_fp8, float* idx_k_pool_scales,
    int pos_host, int rope_pos_host, int B, int max_blocks, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    qwen4::qsa_indexer_update_kpool_k<<<1, qwen4::IDX_HEAD_DIM, 0, s>>>(
        idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        idx_tail_k, idx_tail_pos,
        reinterpret_cast<uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
        nullptr, pos_host, rope_pos_host, nullptr, B, max_blocks);
}

void q4_qsa_attention(
    const float* q_in, const float* gate_in,
    const void* k_cache, const void* v_cache, const void* k_scales, const void* v_scales,
    const int32_t* topk_blocks, const int32_t* pos_dev, int pos_host, int B, int kv_format,
    void* o_gated_f16, float* split_scratch, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (B >= 1 && B <= 8 && split_scratch != nullptr) {
        const int n_splits = (B == 1) ? 16 : (B == 2 ? 8 : (B <= 4 ? 4 : 2));
        float* split_o = split_scratch; // [B, 16, n_splits, 256] <= 65,536 floats
        float* split_ml = split_scratch + ((size_t)B * qwen4::QSA_NUM_Q_HEADS * n_splits * qwen4::QSA_HEAD_DIM);
        dim3 g_sp(qwen4::QSA_NUM_KV_HEADS, n_splits, B);
        qwen4::qsa_sparse_attn_split_k<<<g_sp, qwen4::QSA_HEAD_DIM, 0, s>>>(
            q_in, k_cache, v_cache, k_scales, v_scales, topk_blocks,
            pos_dev, pos_host, kv_format, n_splits, split_o, split_ml);
        dim3 g_mg(qwen4::QSA_NUM_Q_HEADS, B);
        qwen4::qsa_sparse_attn_merge_k<<<g_mg, qwen4::QSA_HEAD_DIM, 0, s>>>(
            split_o, split_ml, gate_in, n_splits, reinterpret_cast<__half*>(o_gated_f16));
        return;
    }
    dim3 grid(qwen4::QSA_NUM_KV_HEADS, B);
    qwen4::qsa_sparse_attn_k<<<grid, qwen4::QSA_HEAD_DIM, 0, s>>>(
        q_in, gate_in, k_cache, v_cache, k_scales, v_scales,
        topk_blocks, pos_dev, pos_host, B, kv_format,
        reinterpret_cast<__half*>(o_gated_f16));
}

} // extern "C"
