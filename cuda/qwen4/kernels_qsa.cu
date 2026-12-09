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

__device__ __forceinline__ int tree_phys_pos(int gpos, int base_kv, int fork_pos, int b0) {
    const int rel = gpos - base_kv;
    if (rel <= fork_pos) return gpos;
    return base_kv + b0 + (rel - fork_pos - 1);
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
    const TreeMeta* __restrict__ tree_meta,    // optional 1-fork tree metadata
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
        const int off = (tree_meta != nullptr) ? (int)tree_meta->pos_off[b] : b;
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + off;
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
    const TreeMeta* __restrict__ tree_meta,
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
        const int off = (tree_meta != nullptr) ? (int)tree_meta->pos_off[b] : b;
        pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + off;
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
// Tree-aware:
//   - Verify 1-fork (`tree_meta->fork_pos >= 0`): runs trunk `0..trunk_len` into `k_pool_fp8`, AND
//     computes exact branch blocks [base_blk .. branch_cg_max-1] (<=2 blocks) into `branch_kpool_fp8/scales`.
//   - Branch commit replay (`b0_replay >= 0 && m_branch_replay > 0`): runs [0..B-1] then [b0..b0+m_branch-1].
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
    const TreeMeta* __restrict__ tree_meta,     // optional
    uint8_t* __restrict__ branch_kpool_fp8,     // optional [4, 128] temp scratch (inside ab.qkv_buf!)
    float* __restrict__ branch_kpool_scales,    // optional [4] temp scratch
    int B,
    int max_blocks,
    int b0_replay,                              // >= 0 for branch commit replay
    int m_branch_replay
) {
    int d = threadIdx.x;
    const int base_kv_pos = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int base_rope_pos = (rope_pos_host >= 0) ? rope_pos_host : pos_dev[1];
    const int fork_pos = (tree_meta != nullptr && b0_replay < 0) ? tree_meta->fork_pos : -1;
    const int trunk_n = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : B;
    const int branch_len = (fork_pos >= 0) ? tree_meta->branch_len : 0;
    const int b0 = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : B;

    __shared__ float s_mean[IDX_HEAD_DIM];
    __shared__ float sm[4];
    __shared__ float inv_rms;
    __shared__ float block_sc;
    __shared__ int32_t saved_tpos[4][3];

    float saved_tk[4];
    if (fork_pos >= 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) saved_tk[s] = tail_k[s * IDX_HEAD_DIM + d];
        if (d < 12) saved_tpos[d / 3][d % 3] = tail_pos[d];
        __syncthreads();
    }

    const int n_steps = (b0_replay >= 0) ? (B + m_branch_replay) : trunk_n;
    for (int step = 0; step < n_steps; ++step) {
        const int src_b = (b0_replay >= 0 && step >= B) ? (b0_replay + (step - B)) : step;
        int kv_pos = base_kv_pos + step;
        int slot = kv_pos & 3;
        float kv = idx_qk_in[(size_t)src_b * IDX_QK_DIM + (IDX_NUM_Q_HEADS * IDX_HEAD_DIM) + d];
        tail_k[slot * IDX_HEAD_DIM + d] = kv;
        if (d == 0) {
            if (mrope_pos_dev != nullptr && b0_replay < 0) {
                tail_pos[slot * 3 + 0] = mrope_pos_dev[src_b * 3 + 0];
                tail_pos[slot * 3 + 1] = mrope_pos_dev[src_b * 3 + 1];
                tail_pos[slot * 3 + 2] = mrope_pos_dev[src_b * 3 + 2];
            } else {
                int rp = base_rope_pos + step;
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

    // Build exact <=2 compressed blocks along alternate branch path [0..fork_pos, b0..b0+branch_len-1]
    if (fork_pos >= 0 && branch_len > 0 && branch_kpool_fp8 != nullptr && branch_kpool_scales != nullptr) {
        const int base_blk = base_kv_pos >> 2;
        int32_t btpos[4][3];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            btpos[s][0] = saved_tpos[s][0];
            btpos[s][1] = saved_tpos[s][1];
            btpos[s][2] = saved_tpos[s][2];
        }
        const int b_total = fork_pos + 1 + branch_len;
        for (int step = 0; step < b_total; ++step) {
            const int src_b = (step <= fork_pos) ? step : (b0 + (step - fork_pos - 1));
            const int kv_pos = base_kv_pos + step;
            const int slot = kv_pos & 3;
            saved_tk[slot] = idx_qk_in[(size_t)src_b * IDX_QK_DIM + (IDX_NUM_Q_HEADS * IDX_HEAD_DIM) + d];
            const int rp = base_rope_pos + step;
            btpos[slot][0] = rp; btpos[slot][1] = rp; btpos[slot][2] = rp;

            if (slot == 3) {
                const int blk = kv_pos >> 2;
                const int local_blk = blk - base_blk;
                if (blk < max_blocks && local_blk >= 0 && local_blk < 4) {
                    float m = 0.25f * (saved_tk[0] + saved_tk[1] + saved_tk[2] + saved_tk[3]);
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
                    apply_partial_mrope_64_smem(s_mean, btpos[0][0], btpos[0][1], btpos[0][2], d);
                    __syncthreads();

                    float am = warp_max(fabsf(s_mean[d]));
                    if (lane == 0) sm[warp] = am;
                    __syncthreads();
                    if (d == 0) {
                        float mx = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
                        block_sc = fmaxf(mx / 448.0f, 1e-12f);
                        branch_kpool_scales[local_blk] = block_sc;
                    }
                    __syncthreads();
                    __nv_fp8_e4m3 q(s_mean[d] / block_sc);
                    branch_kpool_fp8[(size_t)local_blk * IDX_HEAD_DIM + d] = q.__x;
                    __syncthreads();
                }
            }
        }
    }
}

// Parallel block-per-CTA K-pool updater for prefill (B > 8): builds all complete 4-token blocks in parallel!
__global__ void __launch_bounds__(128)
qsa_indexer_update_kpool_prefill_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const float* __restrict__ tail_k_in,        // [4, 128] (snapshot or tail_k before update)
    const int32_t* __restrict__ tail_pos_in,    // [4, 3]
    uint8_t* __restrict__ k_pool_fp8,           // [max_blocks, 128]
    float* __restrict__ k_pool_scales,          // [max_blocks]
    int base_kv_pos,
    int base_rope_pos,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int max_blocks
) {
    const int blk_idx = blockIdx.x;
    const int d = threadIdx.x;
    const int first_blk = base_kv_pos >> 2;
    const int blk = first_blk + blk_idx;
    if (blk >= max_blocks) return;

    float sum = 0.0f;
    int pt = 0, ph = 0, pw = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int gpos = blk * 4 + s;
        const int b = gpos - base_kv_pos;
        float kv;
        if (b < 0) {
            kv = tail_k_in[s * IDX_HEAD_DIM + d];
            if (s == 0) {
                pt = tail_pos_in[0];
                ph = tail_pos_in[1];
                pw = tail_pos_in[2];
            }
        } else {
            kv = idx_qk_in[(size_t)b * IDX_QK_DIM + (IDX_NUM_Q_HEADS * IDX_HEAD_DIM) + d];
            if (s == 0) {
                if (mrope_pos_dev != nullptr) {
                    pt = mrope_pos_dev[b * 3 + 0];
                    ph = mrope_pos_dev[b * 3 + 1];
                    pw = mrope_pos_dev[b * 3 + 2];
                } else {
                    pt = ph = pw = base_rope_pos + b;
                }
            }
        }
        sum += kv;
    }
    const float m = 0.25f * sum;
    __shared__ float s_mean[IDX_HEAD_DIM];
    __shared__ float sm[4];
    __shared__ float inv_rms;
    __shared__ float block_sc;

    const int lane = d & 31, warp = d >> 5;
    float sq = warp_sum(m * m);
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        inv_rms = rsqrtf(tot * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    s_mean[d] = m * inv_rms * (1.0f + __bfloat162float(k_norm_w[d]));
    __syncthreads();
    apply_partial_mrope_64_smem(s_mean, pt, ph, pw, d);
    __syncthreads();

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
}

__global__ void __launch_bounds__(128)
qsa_indexer_update_tail_prefill_k(
    const float* __restrict__ idx_qk_in,
    float* __restrict__ tail_k,
    int32_t* __restrict__ tail_pos,
    int base_kv_pos,
    int base_rope_pos,
    const int32_t* __restrict__ mrope_pos_dev,
    int B
) {
    const int d = threadIdx.x;
    const int end_kv_pos = base_kv_pos + B;
    const int new_rem = end_kv_pos & 3;
    if (new_rem == 0) return;
    const int start_gpos = end_kv_pos - new_rem;
    for (int s = 0; s < new_rem; ++s) {
        const int b = (start_gpos + s) - base_kv_pos;
        if (b >= 0) {
            tail_k[s * IDX_HEAD_DIM + d] = idx_qk_in[(size_t)b * IDX_QK_DIM + (IDX_NUM_Q_HEADS * IDX_HEAD_DIM) + d];
            if (d == 0) {
                if (mrope_pos_dev != nullptr) {
                    tail_pos[s * 3 + 0] = mrope_pos_dev[b * 3 + 0];
                    tail_pos[s * 3 + 1] = mrope_pos_dev[b * 3 + 1];
                    tail_pos[s * 3 + 2] = mrope_pos_dev[b * 3 + 2];
                } else {
                    int rp = base_rope_pos + b;
                    tail_pos[s * 3 + 0] = rp;
                    tail_pos[s * 3 + 1] = rp;
                    tail_pos[s * 3 + 2] = rp;
                }
            }
        }
    }
}

// Step 2a (B = 1..2 decode fast path): 24 CTAs x B tokens x 8 warps score all completed blocks
// with tight score_stride = min((pos_base + B) >> 2, max_blocks).
static constexpr int IDX_B1_CTAS = 24;

__global__ void __launch_bounds__(256)
qsa_indexer_score_smallb_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const uint8_t* __restrict__ k_pool_fp8,     // [max_blocks, 128]
    const float* __restrict__ k_pool_scales,    // [max_blocks]
    float* __restrict__ scores_buf,             // [B, score_stride]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int max_blocks
) {
    const int b = blockIdx.y;
    const int pos_base = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int kv_pos = pos_base + b;
    const int complete_groups = min((kv_pos + 1) >> 2, max_blocks);
    if (complete_groups <= IDX_BUDGET_BLOCKS) return;
    const int score_stride = min((pos_base + B) >> 2, max_blocks);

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
    float* sc_b = scores_buf + (size_t)b * score_stride;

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

// Helper: 2-pass exact IEEE-754 radix top-512 selection from non-negative scores[0..complete_groups-1]!
// Cuts 16 full global scans down to 2 scans (8x less memory traffic!) and is exact to full FP32 bit precision.
__device__ __forceinline__ void select_top512_from_scores(
    const float* __restrict__ sc,
    int32_t* __restrict__ out,
    int complete_groups,
    int tid
) {
    __shared__ uint32_t s_hist[1024]; // 4 KiB
    __shared__ uint32_t s_bk[1024];   // 4 KiB (boundary bucket keys)
    __shared__ int32_t  s_bi[1024];   // 4 KiB (boundary bucket block IDs)
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_bcnt;
    __shared__ uint32_t s_cut_bin;
    __shared__ uint32_t s_cut_cnt;
    __shared__ uint32_t s_cut_bin2;
    __shared__ uint32_t s_cut_cnt2;

    // Pass 1: 1024-bin histogram on top 10 bits of non-negative IEEE-754 float (bits 21..30)
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int blk = tid; blk < complete_groups; blk += 256) {
        const float v = sc[blk];
        const uint32_t key = (v > 0.0f) ? __float_as_uint(v) : 0u;
        const uint32_t bin = min(1023u, key >> 21);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t cut = 0u;
        for (int b = 1023; b >= 0; --b) {
            cum += s_hist[b];
            if (cum >= (uint32_t)IDX_BUDGET_BLOCKS) {
                cut = (uint32_t)b;
                break;
            }
        }
        s_cut_bin = cut;
        s_cut_cnt = s_hist[cut];
        s_out_cnt = 0u;
        s_bcnt = 0u;
    }
    __syncthreads();

    const uint32_t cut_bin = s_cut_bin;
    const uint32_t cut_cnt = s_cut_cnt;

    if (cut_cnt <= 1024u) {
        // Fast path (99.9% of cases): 2nd global scan emits strictly-above blocks & gathers boundary bucket into SMEM!
        for (int blk = tid; blk < complete_groups; blk += 256) {
            const float v = sc[blk];
            const uint32_t key = (v > 0.0f) ? __float_as_uint(v) : 0u;
            const uint32_t bin = min(1023u, key >> 21);
            if (bin > cut_bin) {
                uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
            } else if (bin == cut_bin) {
                uint32_t pos = atomicAdd(&s_bcnt, 1u);
                if (pos < 1024u) {
                    s_bk[pos] = key;
                    s_bi[pos] = blk;
                }
            }
        }
        __syncthreads();

        const uint32_t bcnt = min(s_bcnt, 1024u);
        const uint32_t already = s_out_cnt;
        if (already < (uint32_t)IDX_BUDGET_BLOCKS && bcnt > 0u) {
            // Pure SMEM radix refinement on bits 11..20 (1024 bins) -> bits 0..10 (if needed), ZERO global reads!
            #pragma unroll
            for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < bcnt; i += 256) {
                atomicAdd(&s_hist[(s_bk[i] >> 11) & 1023u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = (uint32_t)IDX_BUDGET_BLOCKS - already;
                uint32_t cum = 0u;
                uint32_t cut2 = 0u;
                for (int b = 1023; b >= 0; --b) {
                    cum += s_hist[b];
                    if (cum >= need) { cut2 = (uint32_t)b; break; }
                }
                s_cut_bin2 = cut2;
            }
            __syncthreads();
            const uint32_t cut2 = s_cut_bin2;
            for (uint32_t i = tid; i < bcnt; i += 256) {
                if (((s_bk[i] >> 11) & 1023u) > cut2) {
                    uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                    if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = s_bi[i];
                }
            }
            __syncthreads();
            // Final 11-bit sub-bucket (bits 0..10) in SMEM: 256-bin pass on bits 3..10
            if (s_out_cnt < (uint32_t)IDX_BUDGET_BLOCKS) {
                if (tid < 256) s_hist[tid] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < bcnt; i += 256) {
                    if (((s_bk[i] >> 11) & 1023u) == cut2) {
                        atomicAdd(&s_hist[(s_bk[i] >> 3) & 255u], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t need3 = (uint32_t)IDX_BUDGET_BLOCKS - s_out_cnt;
                    uint32_t cum = 0u;
                    uint32_t cut3 = 0u;
                    for (int b = 255; b >= 0; --b) {
                        cum += s_hist[b];
                        if (cum >= need3) { cut3 = (uint32_t)b; break; }
                    }
                    s_cut_cnt2 = cut3;
                }
                __syncthreads();
                const uint32_t cut3 = s_cut_cnt2;
                for (uint32_t i = tid; i < bcnt; i += 256) {
                    if (((s_bk[i] >> 11) & 1023u) == cut2 && ((s_bk[i] >> 3) & 255u) > cut3) {
                        uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                        if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = s_bi[i];
                    }
                }
                __syncthreads();
                if (s_out_cnt < (uint32_t)IDX_BUDGET_BLOCKS) {
                    // Exact final 3-bit refinement (bits 0..2 -> 8 bins) in SMEM -> 100% bit-exact FP32 top-512!
                    if (tid < 8) s_hist[tid] = 0u;
                    __syncthreads();
                    for (uint32_t i = tid; i < bcnt; i += 256) {
                        if (((s_bk[i] >> 11) & 1023u) == cut2 && ((s_bk[i] >> 3) & 255u) == cut3) {
                            atomicAdd(&s_hist[s_bk[i] & 7u], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t need4 = (uint32_t)IDX_BUDGET_BLOCKS - s_out_cnt;
                        uint32_t cum = 0u;
                        uint32_t cut4 = 0u;
                        for (int b = 7; b >= 0; --b) {
                            cum += s_hist[b];
                            if (cum >= need4) { cut4 = (uint32_t)b; break; }
                        }
                        s_cut_cnt = cut4;
                    }
                    __syncthreads();
                    const uint32_t cut4 = s_cut_cnt;
                    for (uint32_t i = tid; i < bcnt; i += 256) {
                        if (((s_bk[i] >> 11) & 1023u) == cut2 && ((s_bk[i] >> 3) & 255u) == cut3 && (s_bk[i] & 7u) > cut4) {
                            uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                            if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = s_bi[i];
                        }
                    }
                    __syncthreads();
                    for (uint32_t i = tid; i < bcnt; i += 256) {
                        if (((s_bk[i] >> 11) & 1023u) == cut2 && ((s_bk[i] >> 3) & 255u) == cut3 && (s_bk[i] & 7u) == cut4) {
                            uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                            if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = s_bi[i];
                        }
                    }
                }
            }
        }
    } else {
        // Rare dense/tie boundary bucket (> 1024 items in cut_bin): 2nd 1024-bin pass on bits 11..20!
        #pragma unroll
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int blk = tid; blk < complete_groups; blk += 256) {
            const float v = sc[blk];
            const uint32_t key = (v > 0.0f) ? __float_as_uint(v) : 0u;
            const uint32_t bin = min(1023u, key >> 21);
            if (bin > cut_bin) {
                uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
            } else if (bin == cut_bin) {
                atomicAdd(&s_hist[(key >> 11) & 1023u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = (s_out_cnt < (uint32_t)IDX_BUDGET_BLOCKS) ? ((uint32_t)IDX_BUDGET_BLOCKS - s_out_cnt) : 0u;
            uint32_t cum = 0u;
            uint32_t cut2 = 0u;
            for (int b = 1023; b >= 0; --b) {
                cum += s_hist[b];
                if (cum >= need) { cut2 = (uint32_t)b; break; }
            }
            s_cut_bin2 = cut2;
            s_cut_cnt2 = s_hist[cut2];
        }
        __syncthreads();
        const uint32_t cut2 = s_cut_bin2;
        const uint32_t cut2_cnt = s_cut_cnt2;
        for (int blk = tid; blk < complete_groups; blk += 256) {
            const float v = sc[blk];
            const uint32_t key = (v > 0.0f) ? __float_as_uint(v) : 0u;
            if (min(1023u, key >> 21) == cut_bin) {
                const uint32_t b2 = (key >> 11) & 1023u;
                if (b2 > cut2) {
                    uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                    if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
                } else if (b2 == cut2 && cut2_cnt <= 1024u) {
                    uint32_t pos = atomicAdd(&s_bcnt, 1u);
                    if (pos < 1024u) { s_bk[pos] = key; s_bi[pos] = blk; }
                }
            }
        }
        __syncthreads();
        if (s_out_cnt < (uint32_t)IDX_BUDGET_BLOCKS) {
            if (cut2_cnt <= 1024u) {
                const uint32_t bcnt = min(s_bcnt, 1024u);
                for (uint32_t i = tid; i < bcnt; i += 256) {
                    uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                    if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = s_bi[i];
                }
            } else {
                for (int blk = tid; blk < complete_groups; blk += 256) {
                    const float v = sc[blk];
                    const uint32_t key = (v > 0.0f) ? __float_as_uint(v) : 0u;
                    if (min(1023u, key >> 21) == cut_bin && ((key >> 11) & 1023u) == cut2) {
                        uint32_t slot = atomicAdd(&s_out_cnt, 1u);
                        if (slot < (uint32_t)IDX_BUDGET_BLOCKS) out[slot] = blk;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < IDX_BUDGET_BLOCKS; i += 256) {
        if ((uint32_t)i >= s_out_cnt) out[i] = -1;
    }
}

__global__ void __launch_bounds__(256)
qsa_indexer_select_smallb_k(
    float* __restrict__ scores_buf,
    int32_t* __restrict__ topk_blocks_out,
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const TreeMeta* __restrict__ tree_meta,
    const float* __restrict__ idx_qk_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const uint8_t* __restrict__ branch_kpool_fp8,
    const float* __restrict__ branch_kpool_scales,
    int B,
    int max_blocks
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos_base = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int off = (tree_meta != nullptr) ? (int)tree_meta->pos_off[b] : b;
    const int pos = pos_base + off;
    const int complete_groups = min((pos + 1) >> 2, max_blocks);
    int32_t* out = topk_blocks_out + (size_t)b * IDX_BUDGET_BLOCKS;
    if (complete_groups <= IDX_BUDGET_BLOCKS) {
        for (int i = tid; i < IDX_BUDGET_BLOCKS; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }
    const int score_stride = min((pos_base + B) >> 2, max_blocks);
    float* sc_b = scores_buf + (size_t)b * score_stride;

    // Exact <=2-block branch score fixup for sparse long-context 1-fork trees (>2048 tokens)
    if (tree_meta != nullptr && tree_meta->fork_pos >= 0 && b >= (tree_meta->trunk_len + 1) &&
        idx_qk_in != nullptr && q_norm_w != nullptr && branch_kpool_fp8 != nullptr && branch_kpool_scales != nullptr) {
        const int base_blk = pos_base >> 2;
        if (complete_groups > base_blk) {
            const int rp = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + off;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            __shared__ float s_bq[IDX_NUM_Q_HEADS][IDX_HEAD_DIM];
            __shared__ float s_bsm[4];
            for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
                if (tid < IDX_HEAD_DIM) {
                    float v = idx_qk_in[(size_t)b * IDX_QK_DIM + (size_t)h * IDX_HEAD_DIM + tid];
                    float s2 = warp_sum(v * v);
                    if (lane == 0) s_bsm[warp] = s2;
                    s_bq[h][tid] = v;
                }
                __syncthreads();
                if (tid < IDX_HEAD_DIM) {
                    float ir = rsqrtf((s_bsm[0] + s_bsm[1] + s_bsm[2] + s_bsm[3]) * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
                    s_bq[h][tid] = s_bq[h][tid] * ir * (1.0f + __bfloat162float(q_norm_w[tid]));
                }
                __syncthreads();
                apply_partial_mrope_64_smem(s_bq[h], rp, rp, rp, tid);
                __syncthreads();
            }
            if (warp == 0) {
                const int d0_i = lane * 4;
                for (int blk = base_blk; blk < complete_groups; ++blk) {
                    const int lb = blk - base_blk;
                    if (lb >= 0 && lb < 4) {
                        uint32_t raw4 = *reinterpret_cast<const uint32_t*>(branch_kpool_fp8 + (size_t)lb * IDX_HEAD_DIM + d0_i);
                        float2 k01 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 & 0xFFFFu)));
                        float2 k23 = __half22float2(cvt_e4m3x2_to_half2((uint16_t)(raw4 >> 16)));
                        float d0 = warp_sum(fmaf(s_bq[0][d0_i + 0], k01.x, fmaf(s_bq[0][d0_i + 1], k01.y, fmaf(s_bq[0][d0_i + 2], k23.x, s_bq[0][d0_i + 3] * k23.y))));
                        float d1 = warp_sum(fmaf(s_bq[1][d0_i + 0], k01.x, fmaf(s_bq[1][d0_i + 1], k01.y, fmaf(s_bq[1][d0_i + 2], k23.x, s_bq[1][d0_i + 3] * k23.y))));
                        float d2 = warp_sum(fmaf(s_bq[2][d0_i + 0], k01.x, fmaf(s_bq[2][d0_i + 1], k01.y, fmaf(s_bq[2][d0_i + 2], k23.x, s_bq[2][d0_i + 3] * k23.y))));
                        float d3 = warp_sum(fmaf(s_bq[3][d0_i + 0], k01.x, fmaf(s_bq[3][d0_i + 1], k01.y, fmaf(s_bq[3][d0_i + 2], k23.x, s_bq[3][d0_i + 3] * k23.y))));
                        if (lane == 0) {
                            float ksc = branch_kpool_scales[lb];
                            sc_b[blk] = (fmaxf(d0 * ksc, 0.0f) + fmaxf(d1 * ksc, 0.0f) +
                                         fmaxf(d2 * ksc, 0.0f) + fmaxf(d3 * ksc, 0.0f)) * INV_SQRT_IDX_HD;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    select_top512_from_scores(sc_b, out, complete_groups, tid);
}

// Step 2b (B > 1 prefill/verify): 1 CTA per token, 8 warps cooperatively score blocks with
// 100% coalesced 128-byte warp reads + 256-bin histogram top-512 selection.
// Grid: (B), Block: 256 threads
[[maybe_unused]] __global__ void __launch_bounds__(256)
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
    const int complete_groups = min((kv_pos + 1) >> 2, max_blocks);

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
[[maybe_unused]] __global__ void __launch_bounds__(256)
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

// ---- Tensor Core mma.sync.m16n8k16 GQA-8 FlashAttention for Prefill (B > 8) ----
// 1 warp handles 1 (kv_head, token_b) = ALL 8 Q heads at 100% Tensor Core utilization!
//   - Pass A: S^T[16 KV, 8 Q]  = K[16, 256]  @ Q^T[256, 8]  (16x mma.sync.m16n8k16, zero smem!)
//   - Softmax: 100% warp-shuffle across 8 threads sharing (lane & 3), zero __syncthreads()!
//   - Pass B: O^T[256, 8 Q]   += V^T[256, 16] @ P^T[16, 8]  (16x mma.sync.m16n8k16 via 9 KiB smem!)
// Grid: (QSA_NUM_KV_HEADS = 2, (B + 3) / 4), Block: 128 threads (4 warps = 4 consecutive tokens)

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t load_kv_pair_f16(
    const void* cache_base, const void* scales_base,
    int tok_pos, int kv_h, int d_even, int kv_format
) {
    if (tok_pos < 0) return 0u;
    if (kv_format == (int)KVFormat::Q4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_base)
            + (size_t)tok_pos * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2);
        uint8_t byte = __ldg(p + (d_even >> 1));
        int n0 = (int)(byte & 0x0F); if (n0 >= 8) n0 -= 16;
        int n1 = (int)(byte >> 4);   if (n1 >= 8) n1 -= 16;
        int grp = d_even >> 6;
        float sc = __half2float(__ldg(reinterpret_cast<const __half*>(scales_base)
            + (size_t)tok_pos * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD + grp));
        __half2 h = __floats2half2_rn((float)n0 * sc, (float)n1 * sc);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else if (kv_format == (int)KVFormat::FP8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_base)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        float sc = __half2float(__ldg(reinterpret_cast<const __half*>(scales_base)
            + (size_t)tok_pos * QSA_NUM_KV_HEADS + kv_h));
        uint16_t raw2 = *reinterpret_cast<const uint16_t*>(p + d_even);
        float2 f = __half22float2(cvt_e4m3x2_to_half2(raw2));
        __half2 h = __floats2half2_rn(f.x * sc, f.y * sc);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(cache_base)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM;
        __half2 h = __floats2half2_rn(__bfloat162float(p[d_even]), __bfloat162float(p[d_even + 1]));
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

// Bit-exact branchless FP16 magic-bias unpack for signed INT4 [-7..7] pair -> __half2 * sc_h2!
// For any q in [-7..7], (nib ^ 8) == q + 8 in [1..15], so (0x6400 | (nib^8)) - 1032.0h == q bit-identically.
__device__ __forceinline__ __half2 dequant_q4_pair_h2(uint32_t byte, __half2 sc_h2) {
    const uint32_t u0 = 0x6400u | ((byte & 0x0Fu) ^ 8u);
    const uint32_t u1 = 0x6400u | (((byte >> 4) & 0x0Fu) ^ 8u);
    const uint32_t packed = u0 | (u1 << 16);
    const uint32_t bias_u = 0x64086408u; // (1032.0h, 1032.0h)
    __half2 h_q = __hsub2(*reinterpret_cast<const __half2*>(&packed), *reinterpret_cast<const __half2*>(&bias_u));
    return __hmul2(h_q, sc_h2);
}

__device__ __forceinline__ void load_v_group64_to_smem(
    const void* v_cache, const void* v_scales,
    int tok_pos, int kv_h, int grp, int half_grp, int kv_format,
    __half* dst32
) {
    if (tok_pos < 0) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* d4 = reinterpret_cast<uint4*>(dst32);
        d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
        return;
    }
    const int d_base = grp * 64 + half_grp * 32;
    if (kv_format == (int)KVFormat::Q4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v_cache)
            + (size_t)tok_pos * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2) + (d_base >> 1);
        uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(p)); // 16 bytes = 32 int4 nibbles!
        __half sc_h = __ldg(reinterpret_cast<const __half*>(v_scales)
            + (size_t)tok_pos * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD + grp);
        __half2 sc_h2 = __half2half2(sc_h);
        uint32_t words[4] = { raw16.x, raw16.y, raw16.z, raw16.w };
        __half2* out2 = reinterpret_cast<__half2*>(dst32);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t v = words[w];
            out2[w * 4 + 0] = dequant_q4_pair_h2(v & 0xFFu, sc_h2);
            out2[w * 4 + 1] = dequant_q4_pair_h2((v >> 8) & 0xFFu, sc_h2);
            out2[w * 4 + 2] = dequant_q4_pair_h2((v >> 16) & 0xFFu, sc_h2);
            out2[w * 4 + 3] = dequant_q4_pair_h2(v >> 24, sc_h2);
        }
    } else if (kv_format == (int)KVFormat::FP8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v_cache)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM + d_base;
        float sc = __half2float(__ldg(reinterpret_cast<const __half*>(v_scales)
            + (size_t)tok_pos * QSA_NUM_KV_HEADS + kv_h));
        __half2* out2 = reinterpret_cast<__half2*>(dst32);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint16_t raw2 = *reinterpret_cast<const uint16_t*>(p + i * 2);
            float2 f = __half22float2(cvt_e4m3x2_to_half2(raw2));
            out2[i] = __floats2half2_rn(f.x * sc, f.y * sc);
        }
    } else {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(v_cache)
            + (size_t)tok_pos * QSA_KV_DIM + (size_t)kv_h * QSA_HEAD_DIM + d_base;
        __half2* out2 = reinterpret_cast<__half2*>(dst32);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out2[i] = __floats2half2_rn(__bfloat162float(p[i * 2]), __bfloat162float(p[i * 2 + 1]));
        }
    }
}

__global__ void __launch_bounds__(128, 3)
qsa_sparse_attn_tc_k(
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
    const int kv_h = blockIdx.x;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int b = blockIdx.y * 4 + warp;
    if (kv_h >= QSA_NUM_KV_HEADS || b >= B) return;

    const int r0 = lane >> 2;         // 0..7
    const int c0 = (lane & 3) * 2;    // 0, 2, 4, 6
    const int qh_base = kv_h * QSA_GQA_RATIO;

    const int pos = ((pos_host >= 0) ? pos_host : *pos_dev) + b;
    const int complete_groups = (pos + 1) >> 2;
    const int n_blocks = min(complete_groups, IDX_BUDGET_BLOCKS);
    const int tail_start = complete_groups << 2;
    const int tail_len = (pos + 1) - tail_start; // 0..3
    const int total_kv = n_blocks * 4 + tail_len;

    const int32_t* blk_list = topk_blocks + (size_t)b * IDX_BUDGET_BLOCKS;

    // Load Q[8, 256] * (1/sqrt(256)) into mma B-fragment registers ONCE (32 regs)!
    uint32_t q_frag[16][2];
    const float* q_row = q_in + (size_t)b * QSA_Q_DIM + (size_t)(qh_base + r0) * QSA_HEAD_DIM;
    #pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        int d0 = kt * 16 + c0;
        __half2 h0 = __floats2half2_rn(q_row[d0] * INV_SQRT_QSA_HD, q_row[d0 + 1] * INV_SQRT_QSA_HD);
        __half2 h1 = __floats2half2_rn(q_row[d0 + 8] * INV_SQRT_QSA_HD, q_row[d0 + 9] * INV_SQRT_QSA_HD);
        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        o_acc[mt][0] = 0.0f; o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f; o_acc[mt][3] = 0.0f;
    }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f,   l_run1 = 0.0f;

    __shared__ int32_t s_tok[4][16];
    __shared__ __half  s_p[4][8][16];
    __shared__ __half  s_v[4][16][72]; // 64 + 8 padding -> bank-conflict-free!

    for (int step = 0; step < total_kv; step += 16) {
        if (lane < 16) {
            int idx = step + lane;
            int tok = -1;
            if (idx < n_blocks * 4) {
                int blk = blk_list[idx >> 2];
                if (blk >= 0) tok = (blk << 2) | (idx & 3);
            } else if (idx < total_kv) {
                tok = tail_start + (idx - n_blocks * 4);
            }
            s_tok[warp][lane] = tok;
        }
        __syncwarp();

        const int tok0 = s_tok[warp][r0];
        const int tok1 = s_tok[warp][r0 + 8];

        // Pass A: S^T[16 KV, 8 Q] = K[16, 256] @ Q^T[256, 8]
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (kv_format == (int)KVFormat::Q4) {
            const uint8_t* kp0 = (tok0 >= 0) ? (reinterpret_cast<const uint8_t*>(k_cache)
                + (size_t)tok0 * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2)) : nullptr;
            const uint8_t* kp1 = (tok1 >= 0) ? (reinterpret_cast<const uint8_t*>(k_cache)
                + (size_t)tok1 * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2)) : nullptr;
            const __half* ks0p = (tok0 >= 0) ? (reinterpret_cast<const __half*>(k_scales)
                + (size_t)tok0 * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD) : nullptr;
            const __half* ks1p = (tok1 >= 0) ? (reinterpret_cast<const __half*>(k_scales)
                + (size_t)tok1 * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD) : nullptr;

            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                __half2 sc0_h2 = kp0 ? __half2half2(__ldg(ks0p + grp)) : __float2half2_rn(0.0f);
                __half2 sc1_h2 = kp1 ? __half2half2(__ldg(ks1p + grp)) : __float2half2_rn(0.0f);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int kt = grp * 4 + sub;
                    int d0 = kt * 16 + c0;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (kp0) {
                        __half2 h_lo = dequant_q4_pair_h2(__ldg(kp0 + (d0 >> 1)), sc0_h2);
                        __half2 h_hi = dequant_q4_pair_h2(__ldg(kp0 + ((d0 + 8) >> 1)), sc0_h2);
                        a0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                        a2 = *reinterpret_cast<const uint32_t*>(&h_hi);
                    }
                    if (kp1) {
                        __half2 h_lo = dequant_q4_pair_h2(__ldg(kp1 + (d0 >> 1)), sc1_h2);
                        __half2 h_hi = dequant_q4_pair_h2(__ldg(kp1 + ((d0 + 8) >> 1)), sc1_h2);
                        a1 = *reinterpret_cast<const uint32_t*>(&h_lo);
                        a3 = *reinterpret_cast<const uint32_t*>(&h_hi);
                    }
                    mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
                }
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < 16; ++kt) {
                int d0 = kt * 16 + c0;
                uint32_t a0 = load_kv_pair_f16(k_cache, k_scales, tok0, kv_h, d0,     kv_format);
                uint32_t a1 = load_kv_pair_f16(k_cache, k_scales, tok1, kv_h, d0,     kv_format);
                uint32_t a2 = load_kv_pair_f16(k_cache, k_scales, tok0, kv_h, d0 + 8, kv_format);
                uint32_t a3 = load_kv_pair_f16(k_cache, k_scales, tok1, kv_h, d0 + 8, kv_format);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
            }
        }

        if (tok0 < 0) { s0 = -1e30f; s1 = -1e30f; }
        if (tok1 < 0) { s2 = -1e30f; s3 = -1e30f; }

        // Online softmax across the 16 KV tokens (pure warp-shuffle across lanes sharing lane&3!)
        float mt0 = fmaxf(s0, s2);
        float mt1 = fmaxf(s1, s3);
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 4));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 8));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 16));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 4));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 8));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 16));

        float m_new0 = fmaxf(m_run0, mt0);
        float m_new1 = fmaxf(m_run1, mt1);
        float alpha0 = (m_new0 > -1e20f) ? __expf(m_run0 - m_new0) : 1.0f;
        float alpha1 = (m_new1 > -1e20f) ? __expf(m_run1 - m_new1) : 1.0f;

        float p0 = (tok0 >= 0) ? __expf(s0 - m_new0) : 0.0f;
        float p2 = (tok1 >= 0) ? __expf(s2 - m_new0) : 0.0f;
        float p1 = (tok0 >= 0) ? __expf(s1 - m_new1) : 0.0f;
        float p3 = (tok1 >= 0) ? __expf(s3 - m_new1) : 0.0f;

        float lt0 = p0 + p2;
        float lt1 = p1 + p3;
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 4);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 8);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 16);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 4);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 8);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 16);

        l_run0 = l_run0 * alpha0 + lt0;
        l_run1 = l_run1 * alpha1 + lt1;
        m_run0 = m_new0;
        m_run1 = m_new1;

        #pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            o_acc[mt][0] *= alpha0; o_acc[mt][2] *= alpha0;
            o_acc[mt][1] *= alpha1; o_acc[mt][3] *= alpha1;
        }

        // Transpose P[8 Q, 16 KV] into 256-byte per-warp smem tile
        s_p[warp][c0][r0]         = __float2half(p0);
        s_p[warp][c0 + 1][r0]     = __float2half(p1);
        s_p[warp][c0][r0 + 8]     = __float2half(p2);
        s_p[warp][c0 + 1][r0 + 8] = __float2half(p3);
        __syncwarp();

        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][r0][c0]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][r0][c0 + 8]);

        // Pass B: O^T[256, 8 Q] += V^T[256, 16 KV] @ P^T[16 KV, 8 Q] (4 groups of 64 dims)
        const int v_row = lane >> 1;   // 0..15 KV token
        const int v_half = lane & 1;   // 0 -> dims 0..31, 1 -> dims 32..63
        const int v_tok = s_tok[warp][v_row];
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            load_v_group64_to_smem(
                v_cache, v_scales, v_tok, kv_h, grp, v_half, kv_format,
                &s_v[warp][v_row][v_half * 32]);
            __syncwarp();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int mt = grp * 4 + sub;
                int d_lo = sub * 16 + r0;
                int d_hi = d_lo + 8;
                __half2 h_a0 = __halves2half2(s_v[warp][c0][d_lo],     s_v[warp][c0 + 1][d_lo]);
                __half2 h_a1 = __halves2half2(s_v[warp][c0][d_hi],     s_v[warp][c0 + 1][d_hi]);
                __half2 h_a2 = __halves2half2(s_v[warp][c0 + 8][d_lo], s_v[warp][c0 + 9][d_lo]);
                __half2 h_a3 = __halves2half2(s_v[warp][c0 + 8][d_hi], s_v[warp][c0 + 9][d_hi]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_a0);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h_a1);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_a2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h_a3);
                mma_m16n8k16_f32_f16(
                    o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                    a0, a1, a2, a3, pb0, pb1);
            }
            __syncwarp();
        }
    }

    const float inv_l0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
    const float inv_l1 = (l_run1 > 0.0f) ? (1.0f / l_run1) : 0.0f;
    const size_t base0 = (size_t)b * QSA_Q_DIM + (size_t)(qh_base + c0) * QSA_HEAD_DIM;
    const size_t base1 = base0 + QSA_HEAD_DIM;
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        int d0 = mt * 16 + r0;
        int d1 = d0 + 8;
        o_gated_f16[base0 + d0] = f32_to_f16_safe((o_acc[mt][0] * inv_l0) * sigmoid_f32(gate_in[base0 + d0]));
        o_gated_f16[base1 + d0] = f32_to_f16_safe((o_acc[mt][1] * inv_l1) * sigmoid_f32(gate_in[base1 + d0]));
        o_gated_f16[base0 + d1] = f32_to_f16_safe((o_acc[mt][2] * inv_l0) * sigmoid_f32(gate_in[base0 + d1]));
        o_gated_f16[base1 + d1] = f32_to_f16_safe((o_acc[mt][3] * inv_l1) * sigmoid_f32(gate_in[base1 + d1]));
    }
}

// ---- Tensor Core mma.sync.m16n8k16 QSA Indexer Scorer for Prefill (B > 8) ----
// 1 CTA (8 warps = 256 threads) handles 16 consecutive query tokens (2 tokens/warp = 8 Q heads/warp),
// loading each 16-block K_pool tile ONCE into shared memory (16x less VRAM traffic than 1-CTA/token!).
// Grid: ((B + 15) / 16), Block: 256 threads
__global__ void __launch_bounds__(256)
qsa_indexer_score_tc_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const uint8_t* __restrict__ k_pool_fp8,     // [max_blocks, 128]
    const float* __restrict__ k_pool_scales,    // [max_blocks]
    float* __restrict__ scores_buf,             // [B, max_blocks]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    int B,
    int max_blocks
) {
    const int b_base = blockIdx.x * 16;
    if (b_base >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = lane >> 2;      // 0..7
    const int c0 = (lane & 3) * 2; // 0, 2, 4, 6

    const int pos_base = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int b_end = min(b_base + 16, B);
    const int max_cg = min((pos_base + (b_end - 1) + 1) >> 2, max_blocks);
    if (max_cg <= IDX_BUDGET_BLOCKS) return;

    __shared__ __half s_q[8][8][IDX_HEAD_DIM]; // 16 KiB: [warp][2 tok x 4 heads][128]
    __shared__ float  s_qw[8][IDX_HEAD_DIM];    //  4 KiB: per-warp FP32 norm/RoPE scratch

    // 1. Prepare normalized + partial-M-RoPE Q_idx for this warp's 2 tokens (8 heads total)
    #pragma unroll
    for (int sub_t = 0; sub_t < 2; ++sub_t) {
        const int tb = b_base + warp * 2 + sub_t;
        if (tb >= B) {
            #pragma unroll
            for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
                const int ni = sub_t * 4 + h;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s_q[warp][ni][lane * 4 + k] = __float2half(0.0f);
            }
            continue;
        }
        int pt, ph, pw;
        if (mrope_pos_dev != nullptr) {
            pt = mrope_pos_dev[tb * 3 + 0];
            ph = mrope_pos_dev[tb * 3 + 1];
            pw = mrope_pos_dev[tb * 3 + 2];
        } else {
            pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + tb;
        }
        #pragma unroll
        for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
            const float* src = idx_qk_in + (size_t)tb * IDX_QK_DIM + (size_t)h * IDX_HEAD_DIM;
            float v0 = src[lane * 4 + 0];
            float v1 = src[lane * 4 + 1];
            float v2 = src[lane * 4 + 2];
            float v3 = src[lane * 4 + 3];
            float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            float ir = rsqrtf(sq * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
            s_qw[warp][lane * 4 + 0] = v0 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 0]));
            s_qw[warp][lane * 4 + 1] = v1 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 1]));
            s_qw[warp][lane * 4 + 2] = v2 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 2]));
            s_qw[warp][lane * 4 + 3] = v3 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 3]));
            __syncwarp();
            // Partial M-RoPE on dims 0..63 (32 pairs = 1 pair per lane!)
            apply_partial_mrope_64_smem(s_qw[warp], pt, ph, pw, lane);
            __syncwarp();
            const int ni = sub_t * 4 + h;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_q[warp][ni][lane * 4 + k] = __float2half(s_qw[warp][lane * 4 + k]);
            }
            __syncwarp();
        }
    }

    // Load this warp's Q[8, 128] into mma B-fragment registers ONCE (16 regs)!
    uint32_t q_frag[8][2];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&s_q[warp][r0][kt * 16 + c0]);
        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&s_q[warp][r0][kt * 16 + c0 + 8]);
    }
    __syncthreads();

    // Reuse shared memory for K_pool tile: 16 blocks x 128 FP16 (4 KiB) + 16 scales (64 B)
    __half (*s_k)[IDX_HEAD_DIM] = reinterpret_cast<__half (*)[IDX_HEAD_DIM]>(s_q);
    float* s_ksc = &s_qw[0][0];

    const int blk_local = tid >> 4;        // 0..15
    const int d_base = (tid & 15) * 8;     // 0, 8, ..., 120
    const int tok_sub = (lane & 2) >> 1;   // 0 -> b0, 1 -> b1
    const int tb = b_base + warp * 2 + tok_sub;
    const int cg_tb = (tb < B) ? min((pos_base + tb + 1) >> 2, max_blocks) : 0;
    const int score_stride = min((pos_base + B) >> 2, max_blocks);
    float* sc_tb = (tb < B) ? (scores_buf + (size_t)tb * score_stride) : nullptr;

    for (int blk0 = 0; blk0 < max_cg; blk0 += 16) {
        const int g_blk = blk0 + blk_local;
        __half2* dst2 = reinterpret_cast<__half2*>(&s_k[blk_local][d_base]);
        if (g_blk < max_cg) {
            uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(k_pool_fp8 + (size_t)g_blk * IDX_HEAD_DIM + d_base));
            dst2[0] = cvt_e4m3x2_to_half2((uint16_t)(raw8.x & 0xFFFFu));
            dst2[1] = cvt_e4m3x2_to_half2((uint16_t)(raw8.x >> 16));
            dst2[2] = cvt_e4m3x2_to_half2((uint16_t)(raw8.y & 0xFFFFu));
            dst2[3] = cvt_e4m3x2_to_half2((uint16_t)(raw8.y >> 16));
            if ((tid & 15) == 0) s_ksc[blk_local] = k_pool_scales[g_blk];
        } else {
            __half2 z = __floats2half2_rn(0.0f, 0.0f);
            dst2[0] = z; dst2[1] = z; dst2[2] = z; dst2[3] = z;
            if ((tid & 15) == 0) s_ksc[blk_local] = 0.0f;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[r0][kt * 16 + c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[r0 + 8][kt * 16 + c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[r0][kt * 16 + c0 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[r0 + 8][kt * 16 + c0 + 8]);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
        }

        float ksc0 = s_ksc[r0];
        float ksc1 = s_ksc[r0 + 8];
        float sum_lo = fmaxf(d0 * ksc0, 0.0f) + fmaxf(d1 * ksc0, 0.0f);
        float sum_hi = fmaxf(d2 * ksc1, 0.0f) + fmaxf(d3 * ksc1, 0.0f);
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);

        if ((lane & 1) == 0 && sc_tb != nullptr) {
            if (blk0 + r0 < cg_tb)     sc_tb[blk0 + r0]     = sum_lo * INV_SQRT_IDX_HD;
            if (blk0 + r0 + 8 < cg_tb) sc_tb[blk0 + r0 + 8] = sum_hi * INV_SQRT_IDX_HD;
        }
        __syncthreads();
    }
}

// Shared-K_pool Tensor Core B=3..8 QSA Indexer Scorer (24 CTAs x 4 warps = all <=8 tokens read k_pool ONCE!).
// Cuts long-context k_pool_fp8 reads by 8x at B=8 (20 MiB vs 160 MiB @ 64K) and uses tight score_stride!
__global__ void __launch_bounds__(128)
qsa_indexer_score_tc_smallb_k(
    const float* __restrict__ idx_qk_in,        // [B, 640]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const uint8_t* __restrict__ k_pool_fp8,     // [max_blocks, 128]
    const float* __restrict__ k_pool_scales,    // [max_blocks]
    float* __restrict__ scores_buf,             // [B, score_stride]
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* __restrict__ mrope_pos_dev,
    const TreeMeta* __restrict__ tree_meta,
    int B,
    int max_blocks
) {
    const int pos_base = (pos_host >= 0) ? pos_host : pos_dev[0];
    const int max_cg = min((pos_base + B) >> 2, max_blocks);
    if (max_cg <= IDX_BUDGET_BLOCKS) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 -> 2 tokens/warp (up to 8 tokens)
    const int lane = tid & 31;
    const int r0 = lane >> 2;
    const int c0 = (lane & 3) * 2;

    __shared__ __half s_q[4][8][IDX_HEAD_DIM]; // 8 KiB
    __shared__ float  s_qw[4][IDX_HEAD_DIM];   // 2 KiB

    #pragma unroll
    for (int sub_t = 0; sub_t < 2; ++sub_t) {
        const int tb = warp * 2 + sub_t;
        if (tb >= B) {
            #pragma unroll
            for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
                const int ni = sub_t * 4 + h;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s_q[warp][ni][lane * 4 + k] = __float2half(0.0f);
            }
            continue;
        }
        int pt, ph, pw;
        if (mrope_pos_dev != nullptr) {
            pt = mrope_pos_dev[tb * 3 + 0];
            ph = mrope_pos_dev[tb * 3 + 1];
            pw = mrope_pos_dev[tb * 3 + 2];
        } else {
            const int off = (tree_meta != nullptr) ? (int)tree_meta->pos_off[tb] : tb;
            pt = ph = pw = ((rope_pos_host >= 0) ? rope_pos_host : pos_dev[1]) + off;
        }
        #pragma unroll
        for (int h = 0; h < IDX_NUM_Q_HEADS; ++h) {
            const float* src = idx_qk_in + (size_t)tb * IDX_QK_DIM + (size_t)h * IDX_HEAD_DIM;
            float v0 = src[lane * 4 + 0];
            float v1 = src[lane * 4 + 1];
            float v2 = src[lane * 4 + 2];
            float v3 = src[lane * 4 + 3];
            float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            float ir = rsqrtf(sq * (1.0f / (float)IDX_HEAD_DIM) + RMS_EPS);
            s_qw[warp][lane * 4 + 0] = v0 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 0]));
            s_qw[warp][lane * 4 + 1] = v1 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 1]));
            s_qw[warp][lane * 4 + 2] = v2 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 2]));
            s_qw[warp][lane * 4 + 3] = v3 * ir * (1.0f + __bfloat162float(q_norm_w[lane * 4 + 3]));
            __syncwarp();
            apply_partial_mrope_64_smem(s_qw[warp], pt, ph, pw, lane);
            __syncwarp();
            const int ni = sub_t * 4 + h;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_q[warp][ni][lane * 4 + k] = __float2half(s_qw[warp][lane * 4 + k]);
            }
            __syncwarp();
        }
    }

    uint32_t q_frag[8][2];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&s_q[warp][r0][kt * 16 + c0]);
        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&s_q[warp][r0][kt * 16 + c0 + 8]);
    }
    __syncthreads();

    __half (*s_k)[IDX_HEAD_DIM] = reinterpret_cast<__half (*)[IDX_HEAD_DIM]>(s_q);
    float* s_ksc = &s_qw[0][0];

    // 128 threads load 16 blocks x 128 bytes = 2 KiB -> 16 bytes (uint4) per thread!
    const int blk_local = tid >> 3;        // 0..15
    const int d_base = (tid & 7) * 16;     // 0, 16, ..., 112
    const int tok_sub = (lane & 2) >> 1;   // 0 -> b0, 1 -> b1
    const int tb = warp * 2 + tok_sub;
    const int off_tb = (tb < B) ? ((tree_meta != nullptr) ? (int)tree_meta->pos_off[tb] : tb) : 0;
    const int cg_tb = (tb < B) ? min((pos_base + off_tb + 1) >> 2, max_blocks) : 0;
    const int score_stride = max_cg;
    float* sc_tb = (tb < B) ? (scores_buf + (size_t)tb * score_stride) : nullptr;

    for (int blk0 = blockIdx.x * 16; blk0 < max_cg; blk0 += gridDim.x * 16) {
        const int g_blk = blk0 + blk_local;
        __half2* dst2 = reinterpret_cast<__half2*>(&s_k[blk_local][d_base]);
        if (g_blk < max_cg) {
            uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(k_pool_fp8 + (size_t)g_blk * IDX_HEAD_DIM + d_base));
            dst2[0] = cvt_e4m3x2_to_half2((uint16_t)(raw16.x & 0xFFFFu));
            dst2[1] = cvt_e4m3x2_to_half2((uint16_t)(raw16.x >> 16));
            dst2[2] = cvt_e4m3x2_to_half2((uint16_t)(raw16.y & 0xFFFFu));
            dst2[3] = cvt_e4m3x2_to_half2((uint16_t)(raw16.y >> 16));
            dst2[4] = cvt_e4m3x2_to_half2((uint16_t)(raw16.z & 0xFFFFu));
            dst2[5] = cvt_e4m3x2_to_half2((uint16_t)(raw16.z >> 16));
            dst2[6] = cvt_e4m3x2_to_half2((uint16_t)(raw16.w & 0xFFFFu));
            dst2[7] = cvt_e4m3x2_to_half2((uint16_t)(raw16.w >> 16));
            if ((tid & 7) == 0) s_ksc[blk_local] = k_pool_scales[g_blk];
        } else {
            __half2 z = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst2[j] = z;
            if ((tid & 7) == 0) s_ksc[blk_local] = 0.0f;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_k[r0][kt * 16 + c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_k[r0 + 8][kt * 16 + c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_k[r0][kt * 16 + c0 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_k[r0 + 8][kt * 16 + c0 + 8]);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
        }

        float ksc0 = s_ksc[r0];
        float ksc1 = s_ksc[r0 + 8];
        float sum_lo = fmaxf(d0 * ksc0, 0.0f) + fmaxf(d1 * ksc0, 0.0f);
        float sum_hi = fmaxf(d2 * ksc1, 0.0f) + fmaxf(d3 * ksc1, 0.0f);
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);

        if ((lane & 1) == 0 && sc_tb != nullptr) {
            if (blk0 + r0 < cg_tb)     sc_tb[blk0 + r0]     = sum_lo * INV_SQRT_IDX_HD;
            if (blk0 + r0 + 8 < cg_tb) sc_tb[blk0 + r0 + 8] = sum_hi * INV_SQRT_IDX_HD;
        }
        __syncthreads();
    }
}

// Split-K Tensor Core mma.sync.m16n8k16 GQA-8 FlashDecoding for B = 1..8 decode/verify!
// 1 warp per (kv_h, sp, b): 0 __syncthreads(), 16x fewer __expf, bit-exact magic-bias Q4 unpack,
// writes exact same split_o/split_ml layout as qsa_sparse_attn_split_k (0 extra VRAM!).
__global__ void __launch_bounds__(32)
qsa_sparse_attn_tc_split_k(
    const float* __restrict__ q_in,          // [B, 16, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int32_t* __restrict__ topk_blocks, // [B, 512]
    const int32_t* pos_dev,
    int pos_host,
    const TreeMeta* __restrict__ tree_meta,
    int kv_format,
    int n_splits,
    float* __restrict__ split_o,             // [B, 16, n_splits, 256]
    float* __restrict__ split_ml             // [B, 16, n_splits, 2]
) {
    const int kv_h = blockIdx.x; // 0 or 1
    const int sp = blockIdx.y;   // 0..n_splits-1
    const int b = blockIdx.z;    // 0..B-1
    const int lane = threadIdx.x; // 0..31
    if (kv_h >= QSA_NUM_KV_HEADS || sp >= n_splits) return;

    const int r0 = lane >> 2;         // 0..7
    const int c0 = (lane & 3) * 2;    // 0, 2, 4, 6
    const int qh_base = kv_h * QSA_GQA_RATIO;

    const int base_kv = (pos_host >= 0) ? pos_host : *pos_dev;
    const int fork_pos = (tree_meta != nullptr) ? tree_meta->fork_pos : -1;
    const int b0 = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : 8;
    const bool is_branch = (fork_pos >= 0 && b >= b0);
    const int pos = base_kv + ((tree_meta != nullptr) ? (int)tree_meta->pos_off[b] : b);
    const int complete_groups = (pos + 1) >> 2;
    const int n_blocks = min(complete_groups, IDX_BUDGET_BLOCKS);
    const int tail_start = complete_groups << 2;
    const int tail_len = (pos + 1) - tail_start;

    const int blk_per_sp = (n_blocks + n_splits - 1) / n_splits;
    const int b_begin = sp * blk_per_sp;
    const int b_end = min(b_begin + blk_per_sp, n_blocks);
    const int sp_blocks = max(0, b_end - b_begin);
    const int sp_tail = (sp == 0) ? tail_len : 0;
    const int total_kv = sp_blocks * 4 + sp_tail;

    const int32_t* blk_list = topk_blocks + (size_t)b * IDX_BUDGET_BLOCKS + b_begin;

    uint32_t q_frag[16][2];
    const float* q_row = q_in + (size_t)b * QSA_Q_DIM + (size_t)(qh_base + r0) * QSA_HEAD_DIM;
    #pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        int d0 = kt * 16 + c0;
        __half2 h0 = __floats2half2_rn(q_row[d0] * INV_SQRT_QSA_HD, q_row[d0 + 1] * INV_SQRT_QSA_HD);
        __half2 h1 = __floats2half2_rn(q_row[d0 + 8] * INV_SQRT_QSA_HD, q_row[d0 + 9] * INV_SQRT_QSA_HD);
        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        o_acc[mt][0] = 0.0f; o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f; o_acc[mt][3] = 0.0f;
    }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f,   l_run1 = 0.0f;

    __shared__ int32_t s_tok[16];
    __shared__ __half  s_p[8][16];
    __shared__ __half  s_v[16][72];

    for (int step = 0; step < total_kv; step += 16) {
        if (lane < 16) {
            int idx = step + lane;
            int tok = -1;
            if (idx < sp_blocks * 4) {
                int blk = blk_list[idx >> 2];
                if (blk >= 0) tok = (blk << 2) | (idx & 3);
            } else if (idx < total_kv) {
                tok = tail_start + (idx - sp_blocks * 4);
            }
            if (is_branch && tok >= base_kv) {
                tok = tree_phys_pos(tok, base_kv, fork_pos, b0);
            }
            s_tok[lane] = tok;
        }
        __syncwarp();

        const int tok0 = s_tok[r0];
        const int tok1 = s_tok[r0 + 8];

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (kv_format == (int)KVFormat::Q4) {
            const uint8_t* kp0 = (tok0 >= 0) ? (reinterpret_cast<const uint8_t*>(k_cache)
                + (size_t)tok0 * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2)) : nullptr;
            const uint8_t* kp1 = (tok1 >= 0) ? (reinterpret_cast<const uint8_t*>(k_cache)
                + (size_t)tok1 * (QSA_KV_DIM / 2) + (size_t)kv_h * (QSA_HEAD_DIM / 2)) : nullptr;
            const __half* ks0p = (tok0 >= 0) ? (reinterpret_cast<const __half*>(k_scales)
                + (size_t)tok0 * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD) : nullptr;
            const __half* ks1p = (tok1 >= 0) ? (reinterpret_cast<const __half*>(k_scales)
                + (size_t)tok1 * KV_Q4_SCALES_PER_TOK + kv_h * KV_Q4_GROUPS_PER_HEAD) : nullptr;

            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                __half2 sc0_h2 = kp0 ? __half2half2(__ldg(ks0p + grp)) : __float2half2_rn(0.0f);
                __half2 sc1_h2 = kp1 ? __half2half2(__ldg(ks1p + grp)) : __float2half2_rn(0.0f);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int kt = grp * 4 + sub;
                    int d0 = kt * 16 + c0;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (kp0) {
                        __half2 h_lo = dequant_q4_pair_h2(__ldg(kp0 + (d0 >> 1)), sc0_h2);
                        __half2 h_hi = dequant_q4_pair_h2(__ldg(kp0 + ((d0 + 8) >> 1)), sc0_h2);
                        a0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                        a2 = *reinterpret_cast<const uint32_t*>(&h_hi);
                    }
                    if (kp1) {
                        __half2 h_lo = dequant_q4_pair_h2(__ldg(kp1 + (d0 >> 1)), sc1_h2);
                        __half2 h_hi = dequant_q4_pair_h2(__ldg(kp1 + ((d0 + 8) >> 1)), sc1_h2);
                        a1 = *reinterpret_cast<const uint32_t*>(&h_lo);
                        a3 = *reinterpret_cast<const uint32_t*>(&h_hi);
                    }
                    mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
                }
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < 16; ++kt) {
                int d0 = kt * 16 + c0;
                uint32_t a0 = load_kv_pair_f16(k_cache, k_scales, tok0, kv_h, d0,     kv_format);
                uint32_t a1 = load_kv_pair_f16(k_cache, k_scales, tok1, kv_h, d0,     kv_format);
                uint32_t a2 = load_kv_pair_f16(k_cache, k_scales, tok0, kv_h, d0 + 8, kv_format);
                uint32_t a3 = load_kv_pair_f16(k_cache, k_scales, tok1, kv_h, d0 + 8, kv_format);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
            }
        }

        if (tok0 < 0) { s0 = -1e30f; s1 = -1e30f; }
        if (tok1 < 0) { s2 = -1e30f; s3 = -1e30f; }

        float mt0 = fmaxf(s0, s2);
        float mt1 = fmaxf(s1, s3);
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 4));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 8));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 16));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 4));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 8));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 16));

        float m_new0 = fmaxf(m_run0, mt0);
        float m_new1 = fmaxf(m_run1, mt1);
        float alpha0 = (m_new0 > -1e20f) ? __expf(m_run0 - m_new0) : 1.0f;
        float alpha1 = (m_new1 > -1e20f) ? __expf(m_run1 - m_new1) : 1.0f;

        float p0 = (tok0 >= 0) ? __expf(s0 - m_new0) : 0.0f;
        float p2 = (tok1 >= 0) ? __expf(s2 - m_new0) : 0.0f;
        float p1 = (tok0 >= 0) ? __expf(s1 - m_new1) : 0.0f;
        float p3 = (tok1 >= 0) ? __expf(s3 - m_new1) : 0.0f;

        float lt0 = p0 + p2;
        float lt1 = p1 + p3;
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 4);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 8);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 16);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 4);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 8);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 16);

        l_run0 = l_run0 * alpha0 + lt0;
        l_run1 = l_run1 * alpha1 + lt1;
        m_run0 = m_new0;
        m_run1 = m_new1;

        #pragma unroll
        for (int mt = 0; mt < 16; ++mt) {
            o_acc[mt][0] *= alpha0; o_acc[mt][2] *= alpha0;
            o_acc[mt][1] *= alpha1; o_acc[mt][3] *= alpha1;
        }

        s_p[c0][r0]         = __float2half(p0);
        s_p[c0 + 1][r0]     = __float2half(p1);
        s_p[c0][r0 + 8]     = __float2half(p2);
        s_p[c0 + 1][r0 + 8] = __float2half(p3);
        __syncwarp();

        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[r0][c0]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[r0][c0 + 8]);

        const int v_row = lane >> 1;
        const int v_half = lane & 1;
        const int v_tok = s_tok[v_row];
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            load_v_group64_to_smem(
                v_cache, v_scales, v_tok, kv_h, grp, v_half, kv_format,
                &s_v[v_row][v_half * 32]);
            __syncwarp();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int mt = grp * 4 + sub;
                int d_lo = sub * 16 + r0;
                int d_hi = d_lo + 8;
                __half2 h_a0 = __halves2half2(s_v[c0][d_lo],     s_v[c0 + 1][d_lo]);
                __half2 h_a1 = __halves2half2(s_v[c0][d_hi],     s_v[c0 + 1][d_hi]);
                __half2 h_a2 = __halves2half2(s_v[c0 + 8][d_lo], s_v[c0 + 9][d_lo]);
                __half2 h_a3 = __halves2half2(s_v[c0 + 8][d_hi], s_v[c0 + 9][d_hi]);
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h_a0);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h_a1);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h_a2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h_a3);
                mma_m16n8k16_f32_f16(
                    o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                    a0, a1, a2, a3, pb0, pb1);
            }
            __syncwarp();
        }
    }

    const size_t slot0 = ((size_t)b * QSA_NUM_Q_HEADS + (qh_base + c0)) * n_splits + sp;
    const size_t slot1 = ((size_t)b * QSA_NUM_Q_HEADS + (qh_base + c0 + 1)) * n_splits + sp;
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        int d0 = mt * 16 + r0;
        int d1 = d0 + 8;
        split_o[slot0 * QSA_HEAD_DIM + d0] = o_acc[mt][0];
        split_o[slot1 * QSA_HEAD_DIM + d0] = o_acc[mt][1];
        split_o[slot0 * QSA_HEAD_DIM + d1] = o_acc[mt][2];
        split_o[slot1 * QSA_HEAD_DIM + d1] = o_acc[mt][3];
    }
    if (r0 == 0) {
        split_ml[slot0 * 2 + 0] = m_run0;
        split_ml[slot0 * 2 + 1] = l_run0;
        split_ml[slot1 * 2 + 0] = m_run1;
        split_ml[slot1 * 2 + 1] = l_run1;
    }
}

// Split-K GQA-8 FlashDecoding for B = 1..8 decode/verify:
// Launches 2 KV heads x n_splits x B tokens = 20..32 GQA-8 CTAs (saturates all 24 RTX 4060 SMs!)
// Fits in the exact same 66,560-float scratch buffer (B * n_splits <= 16, zero extra VRAM!).
static constexpr int QSA_DECODE_SPLITS = 16;

[[maybe_unused]] __global__ void __launch_bounds__(256)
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

// Compact m_branch accepted branch KV rows [base_kv + b0 .. base_kv + b0 + m_branch - 1]
// down into [base_kv + fork_pos + 1 .. base_kv + fork_pos + m_branch] (BF16 / FP8 / Q4, VRAM or BasinQSA!).
// Copies sequentially j = 0..m_branch-1 inside 1 CTA of 256 threads (safe even if dst < src overlaps!).
__global__ void __launch_bounds__(256)
qsa_compact_branch_kv_k(
    void* k_cache,
    void* v_cache,
    void* k_scales,
    void* v_scales,
    int base_kv,
    int fork_pos,
    int b0,
    int m_branch,
    int kv_format
) {
    const int tid = threadIdx.x;
    const size_t row_bytes = (kv_format == (int)KVFormat::BF16) ? ((size_t)QSA_KV_DIM * 2)
                           : (kv_format == (int)KVFormat::FP8)  ? ((size_t)QSA_KV_DIM)
                                                                : ((size_t)(QSA_KV_DIM / 2));
    const size_t sc_elems = (kv_format == (int)KVFormat::BF16) ? 0
                          : (kv_format == (int)KVFormat::FP8)  ? (size_t)QSA_NUM_KV_HEADS
                                                               : (size_t)KV_Q4_SCALES_PER_TOK;

    uint8_t* kc = reinterpret_cast<uint8_t*>(k_cache);
    uint8_t* vc = reinterpret_cast<uint8_t*>(v_cache);
    __half* ks = reinterpret_cast<__half*>(k_scales);
    __half* vs = reinterpret_cast<__half*>(v_scales);

    for (int j = 0; j < m_branch; ++j) {
        const size_t dst_pos = (size_t)(base_kv + fork_pos + 1 + j);
        const size_t src_pos = (size_t)(base_kv + b0 + j);
        // Copy KV row bytes in 4-byte chunks (row_bytes is 256 / 512 / 1024 -> exact multiple of 4!)
        const size_t n_u32 = row_bytes >> 2;
        uint32_t* kd = reinterpret_cast<uint32_t*>(kc + dst_pos * row_bytes);
        const uint32_t* ksr = reinterpret_cast<const uint32_t*>(kc + src_pos * row_bytes);
        uint32_t* vd = reinterpret_cast<uint32_t*>(vc + dst_pos * row_bytes);
        const uint32_t* vsr = reinterpret_cast<const uint32_t*>(vc + src_pos * row_bytes);
        for (size_t i = tid; i < n_u32; i += 256) {
            kd[i] = ksr[i];
            vd[i] = vsr[i];
        }
        if (sc_elems > 0 && tid < (int)sc_elems) {
            ks[dst_pos * sc_elems + tid] = ks[src_pos * sc_elems + tid];
            vs[dst_pos * sc_elems + tid] = vs[src_pos * sc_elems + tid];
        }
        __syncthreads();
    }
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_qsa_prep_store_kv_tree(
    const float* q_gate_in, const float* k_in, const float* v_in,
    const void* q_norm_bf16, const void* k_norm_bf16,
    float* q_out, float* gate_out,
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    const qwen4::TreeMeta* tree_meta, int B, int kv_format, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 gq(qwen4::QSA_NUM_Q_HEADS, B);
    qwen4::qsa_prep_q_k<<<gq, qwen4::QSA_HEAD_DIM, 0, s>>>(
        q_gate_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        q_out, gate_out, pos_dev, rope_pos_host, mrope_pos_dev, tree_meta, B);

    dim3 gkv(qwen4::QSA_NUM_KV_HEADS, B);
    qwen4::qsa_prep_store_kv_k<<<gkv, qwen4::QSA_HEAD_DIM, 0, s>>>(
        k_in, v_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        k_cache, v_cache, k_scales, v_scales, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, tree_meta, B, kv_format);
}

void q4_qsa_prep_store_kv(
    const float* q_gate_in, const float* k_in, const float* v_in,
    const void* q_norm_bf16, const void* k_norm_bf16,
    float* q_out, float* gate_out,
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    int B, int kv_format, void* stream
) {
    q4_qsa_prep_store_kv_tree(
        q_gate_in, k_in, v_in, q_norm_bf16, k_norm_bf16, q_out, gate_out,
        k_cache, v_cache, k_scales, v_scales, pos_dev, pos_host, rope_pos_host,
        mrope_pos_dev, nullptr, B, kv_format, stream);
}

void q4_qsa_indexer_and_select_tree(
    const float* idx_qk_in, const void* q_norm_bf16, const void* k_norm_bf16,
    float* idx_tail_k, int32_t* idx_tail_pos,
    void* idx_k_pool_fp8, float* idx_k_pool_scales,
    float* scores_scratch, int32_t* topk_blocks_out,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    const qwen4::TreeMeta* tree_meta, void* branch_kpool_scratch,
    int B, int max_blocks, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    uint8_t* br_fp8 = branch_kpool_scratch ? reinterpret_cast<uint8_t*>(branch_kpool_scratch) : nullptr;
    float* br_sc = branch_kpool_scratch ? reinterpret_cast<float*>(br_fp8 + 4 * qwen4::IDX_HEAD_DIM) : nullptr;

    if (B > 8 && pos_host >= 0) {
        const int init_rem = pos_host & 3;
        const int n_blks = (B + init_rem) >> 2;
        if (n_blks > 0) {
            qwen4::qsa_indexer_update_kpool_prefill_k<<<n_blks, qwen4::IDX_HEAD_DIM, 0, s>>>(
                idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
                idx_tail_k, idx_tail_pos,
                reinterpret_cast<uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
                pos_host, rope_pos_host, mrope_pos_dev, B, max_blocks);
        }
        qwen4::qsa_indexer_update_tail_prefill_k<<<1, qwen4::IDX_HEAD_DIM, 0, s>>>(
            idx_qk_in, idx_tail_k, idx_tail_pos, pos_host, rope_pos_host, mrope_pos_dev, B);
    } else {
        qwen4::qsa_indexer_update_kpool_k<<<1, qwen4::IDX_HEAD_DIM, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
            idx_tail_k, idx_tail_pos,
            reinterpret_cast<uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            pos_dev, pos_host, rope_pos_host, mrope_pos_dev, tree_meta, br_fp8, br_sc, B, max_blocks, -1, 0);
    }

    if (B >= 3 && B <= 8) {
        qwen4::qsa_indexer_score_tc_smallb_k<<<qwen4::IDX_B1_CTAS, 128, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
            reinterpret_cast<const uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            scores_scratch, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, tree_meta, B, max_blocks);
        qwen4::qsa_indexer_select_smallb_k<<<B, 256, 0, s>>>(
            scores_scratch, topk_blocks_out, pos_dev, pos_host, rope_pos_host, tree_meta,
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16), br_fp8, br_sc, B, max_blocks);
    } else if (B >= 1 && B <= 2) {
        dim3 g_sc(qwen4::IDX_B1_CTAS, B);
        qwen4::qsa_indexer_score_smallb_k<<<g_sc, 256, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
            reinterpret_cast<const uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            scores_scratch, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, B, max_blocks);
        qwen4::qsa_indexer_select_smallb_k<<<B, 256, 0, s>>>(
            scores_scratch, topk_blocks_out, pos_dev, pos_host, rope_pos_host, nullptr,
            nullptr, nullptr, nullptr, nullptr, B, max_blocks);
    } else {
        qwen4::qsa_indexer_score_tc_k<<<(B + 15) / 16, 256, 0, s>>>(
            idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
            reinterpret_cast<const uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
            scores_scratch, pos_dev, pos_host, rope_pos_host, mrope_pos_dev, B, max_blocks);
        qwen4::qsa_indexer_select_smallb_k<<<B, 256, 0, s>>>(
            scores_scratch, topk_blocks_out, pos_dev, pos_host, rope_pos_host, nullptr,
            nullptr, nullptr, nullptr, nullptr, B, max_blocks);
    }
}

void q4_qsa_indexer_and_select(
    const float* idx_qk_in, const void* q_norm_bf16, const void* k_norm_bf16,
    float* idx_tail_k, int32_t* idx_tail_pos,
    void* idx_k_pool_fp8, float* idx_k_pool_scales,
    float* scores_scratch, int32_t* topk_blocks_out,
    const int32_t* pos_dev, int pos_host, int rope_pos_host, const int32_t* mrope_pos_dev,
    int B, int max_blocks, void* stream
) {
    q4_qsa_indexer_and_select_tree(
        idx_qk_in, q_norm_bf16, k_norm_bf16, idx_tail_k, idx_tail_pos,
        idx_k_pool_fp8, idx_k_pool_scales, scores_scratch, topk_blocks_out,
        pos_dev, pos_host, rope_pos_host, mrope_pos_dev, nullptr, nullptr, B, max_blocks, stream);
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
        nullptr, pos_host, rope_pos_host, nullptr, nullptr, nullptr, nullptr, B, max_blocks, -1, 0);
}

void q4_qsa_indexer_update_kpool_tree(
    const float* idx_qk_in, const void* k_norm_bf16,
    float* idx_tail_k, int32_t* idx_tail_pos,
    void* idx_k_pool_fp8, float* idx_k_pool_scales,
    int pos_host, int rope_pos_host, int n_prefix, int b0, int m_branch, int max_blocks, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    qwen4::qsa_indexer_update_kpool_k<<<1, qwen4::IDX_HEAD_DIM, 0, s>>>(
        idx_qk_in, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        idx_tail_k, idx_tail_pos,
        reinterpret_cast<uint8_t*>(idx_k_pool_fp8), idx_k_pool_scales,
        nullptr, pos_host, rope_pos_host, nullptr, nullptr, nullptr, nullptr, n_prefix, max_blocks, b0, m_branch);
}

void q4_qsa_compact_branch_kv(
    void* k_cache, void* v_cache, void* k_scales, void* v_scales,
    int base_kv, int fork_pos, int b0, int m_branch, int kv_format, void* stream
) {
    if (m_branch <= 0) return;
    qwen4::qsa_compact_branch_kv_k<<<1, 256, 0, (cudaStream_t)stream>>>(
        k_cache, v_cache, k_scales, v_scales, base_kv, fork_pos, b0, m_branch, kv_format);
}

void q4_qsa_attention_tree(
    const float* q_in, const float* gate_in,
    const void* k_cache, const void* v_cache, const void* k_scales, const void* v_scales,
    const int32_t* topk_blocks, const int32_t* pos_dev, int pos_host,
    const qwen4::TreeMeta* tree_meta, int B, int kv_format,
    void* o_gated_f16, float* split_scratch, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (B >= 1 && B <= 8 && split_scratch != nullptr) {
        const int n_splits = (B == 1) ? 16 : (B == 2 ? 8 : (B <= 4 ? 4 : 2));
        float* split_o = split_scratch; // [B, 16, n_splits, 256] <= 65,536 floats
        float* split_ml = split_scratch + ((size_t)B * qwen4::QSA_NUM_Q_HEADS * n_splits * qwen4::QSA_HEAD_DIM);
        dim3 g_sp(qwen4::QSA_NUM_KV_HEADS, n_splits, B);
        qwen4::qsa_sparse_attn_tc_split_k<<<g_sp, 32, 0, s>>>(
            q_in, k_cache, v_cache, k_scales, v_scales, topk_blocks,
            pos_dev, pos_host, tree_meta, kv_format, n_splits, split_o, split_ml);
        dim3 g_mg(qwen4::QSA_NUM_Q_HEADS, B);
        qwen4::qsa_sparse_attn_merge_k<<<g_mg, qwen4::QSA_HEAD_DIM, 0, s>>>(
            split_o, split_ml, gate_in, n_splits, reinterpret_cast<__half*>(o_gated_f16));
        return;
    }
    dim3 grid(qwen4::QSA_NUM_KV_HEADS, (B + 3) / 4);
    qwen4::qsa_sparse_attn_tc_k<<<grid, 128, 0, s>>>(
        q_in, gate_in, k_cache, v_cache, k_scales, v_scales,
        topk_blocks, pos_dev, pos_host, B, kv_format,
        reinterpret_cast<__half*>(o_gated_f16));
}

void q4_qsa_attention(
    const float* q_in, const float* gate_in,
    const void* k_cache, const void* v_cache, const void* k_scales, const void* v_scales,
    const int32_t* topk_blocks, const int32_t* pos_dev, int pos_host, int B, int kv_format,
    void* o_gated_f16, float* split_scratch, void* stream
) {
    q4_qsa_attention_tree(
        q_in, gate_in, k_cache, v_cache, k_scales, v_scales, topk_blocks,
        pos_dev, pos_host, nullptr, B, kv_format, o_gated_f16, split_scratch, stream);
}

} // extern "C"
