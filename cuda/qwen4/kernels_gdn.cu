#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace qwen4 {
namespace {

// Causal depthwise conv1d (kernel=4, dim=8192) + SiLU, reading conv_state_in and writing conv_state_out.
// Tree-aware: when tree_meta != nullptr && tree_meta->fork_pos >= 0, checkpoints (h0,h1,h2) after fork_pos
// and restores before b0 = trunk_len + 1 (0.00 ms overhead when fork_pos < 0!).
__global__ void gdn_conv1d_silu_k(
    const float* __restrict__ qkv_in,        // [B, 8192]
    const __nv_bfloat16* __restrict__ w,     // [8192, 4]
    const float* conv_state_in,              // [3, 8192]
    float* conv_state_out,                   // [3, 8192] (may alias conv_state_in)
    float* __restrict__ qkv_out,             // [B, 8192]
    const TreeMeta* __restrict__ tree_meta,  // nullable
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;

    const float w0 = __bfloat162float(w[(size_t)c * 4 + 0]);
    const float w1 = __bfloat162float(w[(size_t)c * 4 + 1]);
    const float w2 = __bfloat162float(w[(size_t)c * 4 + 2]);
    const float w3 = __bfloat162float(w[(size_t)c * 4 + 3]);

    float h0 = conv_state_in[0 * GDN_CONV_DIM + c];
    float h1 = conv_state_in[1 * GDN_CONV_DIM + c];
    float h2 = conv_state_in[2 * GDN_CONV_DIM + c];

    const int fork_pos = (tree_meta != nullptr) ? tree_meta->fork_pos : -1;
    const int b0 = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : B;
    float fh0 = h0, fh1 = h1, fh2 = h2;

    for (int t = 0; t < B; ++t) {
        if (fork_pos >= 0 && t == b0) {
            h0 = fh0;
            h1 = fh1;
            h2 = fh2;
        }
        float xt = qkv_in[(size_t)t * GDN_CONV_DIM + c];
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
        qkv_out[(size_t)t * GDN_CONV_DIM + c] = silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = xt;
        if (t == fork_pos) {
            fh0 = h0;
            fh1 = h1;
            fh2 = h2;
        }
    }

    conv_state_out[0 * GDN_CONV_DIM + c] = h0;
    conv_state_out[1 * GDN_CONV_DIM + c] = h1;
    conv_state_out[2 * GDN_CONV_DIM + c] = h2;
}

// Advance conv_state[3, 8192] in-place by n_prefix tokens [0..n_prefix-1] and optionally
// m_branch branch tokens [b0..b0+m_branch-1] from saved qkv_in[B, 8192].
__global__ void gdn_conv1d_advance_k(
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_state,
    int n_prefix,
    int b0,
    int m_branch
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;
    float h0 = conv_state[0 * GDN_CONV_DIM + c];
    float h1 = conv_state[1 * GDN_CONV_DIM + c];
    float h2 = conv_state[2 * GDN_CONV_DIM + c];
    for (int t = 0; t < n_prefix; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = qkv_in[(size_t)t * GDN_CONV_DIM + c];
    }
    for (int j = 0; j < m_branch; ++j) {
        h0 = h1;
        h1 = h2;
        h2 = qkv_in[(size_t)(b0 + j) * GDN_CONV_DIM + c];
    }
    conv_state[0 * GDN_CONV_DIM + c] = h0;
    conv_state[1 * GDN_CONV_DIM + c] = h1;
    conv_state[2 * GDN_CONV_DIM + c] = h2;
}

// Compute GDN decay g = -exp(A_log) * softplus(a + dt_bias) and beta = sigmoid(b).
__global__ void gdn_gates_k(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * GDN_NUM_V_HEADS;
    if (idx >= total) return;
    int h = idx % GDN_NUM_V_HEADS;
    float a = a_in[idx];
    float b = b_in[idx];
    float A = __expf(a_log[h]);
    g_out[idx] = -A * softplus_f32(a + dt_bias[h]);
    beta_out[idx] = sigmoid_f32(b);
}

// Register-resident Gated DeltaNet kernel for BOTH decode (B=1..8) and prefill (B up to 2048)!
//
// Grid: (GDN_NUM_V_HEADS = 32, 4) = 128 CTAs.
// Block: 128 threads = 4 warps (warp w owns k-rows [w*32 .. w*32+31], lane l owns v-col v_tile*32 + l).
// Each thread holds 32 FP32 state elements S[k, v_col] in registers across the entire batch B:
//   - B=1:    reads 2 MiB state, updates, writes 2 MiB state (~8 us/layer on RTX 4060).
//   - B=2048: reads 2 MiB state ONCE, runs all 2048 tokens purely in registers, writes ONCE (~0.25 ms/layer),
//             bit-exact to recurrent decode with ZERO extra scratch memory!
//
// Also writes core_attn_out [B, 32, 128] FP32 so RMSNormGated(sigmoid) runs right after.
__global__ void __launch_bounds__(128)
gdn_register_recurrent_k(
    const float* __restrict__ qkv_conv,   // [B, 8192]: Q[16,128] | K[16,128] | V[32,128]
    const float* __restrict__ g_in,       // [B, 32]
    const float* __restrict__ beta_in,    // [B, 32]
    const float* ssm_in,                  // [32, 128, 128] FP32
    float* ssm_out,                       // [32, 128, 128] FP32 (may alias ssm_in)
    float* __restrict__ core_out,         // [B, 4096] FP32 (nullable for state-only replay!)
    const TreeMeta* __restrict__ tree_meta, // nullable (fork_pos >= 0 enables single-fork checkpoint)
    float* __restrict__ fork_ssm_tmp,     // nullable [32, 128, 128] FP32 temp buffer (aliased to logits_f32 -> 0 VRAM!)
    int B,
    int b0_replay,                        // >= 0 for branch replay: runs [0..B-1] then [b0_replay..b0_replay+m_branch-1]
    int m_branch_replay
) {
    const int vh = blockIdx.x;    // 0..31
    const int vtile = blockIdx.y; // 0..3 (32 v-cols each)
    const int kh = vh >> 1;       // GVA: 16 QK heads -> 32 V heads (repeat_interleave 2)
    const int warp = threadIdx.x >> 5; // 0..3 (32 k-rows each)
    const int lane = threadIdx.x & 31; // 0..31 (v-col within tile)
    const int v_col = vtile * 32 + lane;
    const int k_base = warp * 32;

    // Load 32 state elements S[k_base + r, v_col] into registers (coalesced across 32 lanes!)
    const float* S_in_head = ssm_in + (size_t)vh * (GDN_HEAD_DIM * GDN_HEAD_DIM);
    float* S_out_head = ssm_out + (size_t)vh * (GDN_HEAD_DIM * GDN_HEAD_DIM);
    float* S_fork_head = (fork_ssm_tmp != nullptr) ? (fork_ssm_tmp + (size_t)vh * (GDN_HEAD_DIM * GDN_HEAD_DIM)) : nullptr;
    const int fork_pos = (tree_meta != nullptr && b0_replay < 0) ? tree_meta->fork_pos : -1;
    const int b0 = (fork_pos >= 0) ? (tree_meta->trunk_len + 1) : B;
    const int total_steps = B + ((b0_replay >= 0) ? m_branch_replay : 0);

    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S_in_head[(size_t)(k_base + r) * GDN_HEAD_DIM + v_col];
    }

    // Double-buffered SMEM cuts barriers from 7 -> 4 per token (bit-exact arithmetic order!)
    __shared__ float sq[2][GDN_HEAD_DIM];
    __shared__ float sk[2][GDN_HEAD_DIM];
    __shared__ float sv[2][32];
    __shared__ float red_norm[2][4][2];
    __shared__ float red_kv[2][4][32];
    __shared__ float red_o[2][4][32];
    __shared__ float s_decay[2];
    __shared__ float s_beta[2];

    for (int step = 0; step < total_steps; ++step) {
        const int t = (b0_replay >= 0 && step >= B) ? (b0_replay + (step - B)) : step;
        if (fork_pos >= 0 && t == b0 && S_fork_head != nullptr) {
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] = S_fork_head[(size_t)(k_base + r) * GDN_HEAD_DIM + v_col];
            }
        }
        const int buf = step & 1;
        const float* row = qkv_conv + (size_t)t * GDN_CONV_DIM;
        const float* q_ptr = row + (size_t)kh * GDN_HEAD_DIM;
        const float* k_ptr = row + GDN_KEY_DIM + (size_t)kh * GDN_HEAD_DIM;
        const float* v_ptr = row + 2 * GDN_KEY_DIM + (size_t)vh * GDN_HEAD_DIM;

        float qv = q_ptr[threadIdx.x];
        float kv = k_ptr[threadIdx.x];
        if (threadIdx.x < 32) sv[buf][threadIdx.x] = v_ptr[vtile * 32 + threadIdx.x];
        if (threadIdx.x == 0) {
            s_decay[buf] = __expf(g_in[(size_t)t * GDN_NUM_V_HEADS + vh]);
            s_beta[buf]  = beta_in[(size_t)t * GDN_NUM_V_HEADS + vh];
        }

        // L2 norm reduction for Q and K across 128 threads
        float qsq = warp_sum(qv * qv);
        float ksq = warp_sum(kv * kv);
        if (lane == 0) {
            red_norm[buf][warp][0] = qsq;
            red_norm[buf][warp][1] = ksq;
        }
        __syncthreads(); // Barrier 1

        // Every thread computes q_inv/k_inv directly (eliminates thread-0 broadcast barrier!)
        const float qt = red_norm[buf][0][0] + red_norm[buf][1][0] + red_norm[buf][2][0] + red_norm[buf][3][0];
        const float kt = red_norm[buf][0][1] + red_norm[buf][1][1] + red_norm[buf][2][1] + red_norm[buf][3][1];
        const float q_inv = rsqrtf(qt + RMS_EPS) * INV_SQRT_GDN_HD;
        const float k_inv = rsqrtf(kt + RMS_EPS);
        sq[buf][threadIdx.x] = qv * q_inv;
        sk[buf][threadIdx.x] = kv * k_inv;
        __syncthreads(); // Barrier 2

        const float dec = s_decay[buf];
        const float bet = s_beta[buf];

        // 1. Decay state & compute partial kv_mem = sum_{r=0..31} S[k_base+r, v_col] * k[k_base+r]
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= dec;
            kv_part = fmaf(s_reg[r], sk[buf][k_base + r], kv_part);
        }
        red_kv[buf][warp][lane] = kv_part;
        __syncthreads(); // Barrier 3

        const float kv_mem = red_kv[buf][0][lane] + red_kv[buf][1][lane] + red_kv[buf][2][lane] + red_kv[buf][3][lane];
        const float delta = (sv[buf][lane] - kv_mem) * bet;

        // 2. Rank-1 state update S += k * delta & compute partial output o = S^T @ q
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float ns = fmaf(sk[buf][k_base + r], delta, s_reg[r]);
            s_reg[r] = ns;
            o_part = fmaf(ns, sq[buf][k_base + r], o_part);
        }
        red_o[buf][warp][lane] = o_part;
        __syncthreads(); // Barrier 4

        if (warp == 0 && core_out != nullptr) {
            float o_val = red_o[buf][0][lane] + red_o[buf][1][lane] + red_o[buf][2][lane] + red_o[buf][3][lane];
            core_out[(size_t)t * GDN_VALUE_DIM + (size_t)vh * GDN_HEAD_DIM + v_col] = o_val;
        }

        if (t == fork_pos && S_fork_head != nullptr) {
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                S_fork_head[(size_t)(k_base + r) * GDN_HEAD_DIM + v_col] = s_reg[r];
            }
        }
    }

    // Write final updated state back to VRAM
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_out_head[(size_t)(k_base + r) * GDN_HEAD_DIM + v_col] = s_reg[r];
    }
}

// Qwen4MoeTextRMSNormGated with 1-centered weight and output_gate_type="sigmoid":
//   y = (rms_norm(core_out, eps) * weight) * sigmoid(z)
// Grid: (GDN_NUM_V_HEADS = 32, B), Block: 128 threads (1 head = 128 dims)
__global__ void gdn_rms_norm_gated_sigmoid_k(
    const float* __restrict__ core_out,  // [B, 4096]
    const float* __restrict__ z_in,      // [B, 4096]
    const __nv_bfloat16* __restrict__ w, // [128] (1-centered standard weight!)
    __half* __restrict__ out_f16,        // [B, 4096]
    int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (h >= GDN_NUM_V_HEADS || b >= B || d >= GDN_HEAD_DIM) return;

    size_t idx = (size_t)b * GDN_VALUE_DIM + (size_t)h * GDN_HEAD_DIM + d;
    float x = core_out[idx];
    float sq = warp_sum(x * x);
    __shared__ float sm[4];
    int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (d == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        inv_rms = rsqrtf(tot * (1.0f / (float)GDN_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    float norm_x = x * inv_rms * __bfloat162float(w[d]);
    float g = sigmoid_f32(z_in[idx]);
    out_f16[idx] = f32_to_f16_safe(norm_x * g);
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_gdn_conv1d_silu(
    const float* qkv_in, const void* conv_w_bf16, float* conv_state_f32,
    float* qkv_out, int B, void* stream
) {
    qwen4::gdn_conv1d_silu_k<<<(qwen4::GDN_CONV_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_in, reinterpret_cast<const __nv_bfloat16*>(conv_w_bf16), conv_state_f32, conv_state_f32, qkv_out, nullptr, B);
}

void q4_gdn_conv1d_silu_oop(
    const float* qkv_in, const void* conv_w_bf16, const float* conv_state_in, float* conv_state_out,
    float* qkv_out, const qwen4::TreeMeta* tree_meta, int B, void* stream
) {
    qwen4::gdn_conv1d_silu_k<<<(qwen4::GDN_CONV_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_in, reinterpret_cast<const __nv_bfloat16*>(conv_w_bf16), conv_state_in, conv_state_out, qkv_out, tree_meta, B);
}

void q4_gdn_conv1d_advance(
    const float* qkv_in, float* conv_state_f32, int n_commit, void* stream
) {
    qwen4::gdn_conv1d_advance_k<<<(qwen4::GDN_CONV_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_in, conv_state_f32, n_commit, 0, 0);
}

void q4_gdn_conv1d_advance_tree(
    const float* qkv_in, float* conv_state_f32, int n_prefix, int b0, int m_branch, void* stream
) {
    qwen4::gdn_conv1d_advance_k<<<(qwen4::GDN_CONV_DIM + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_in, conv_state_f32, n_prefix, b0, m_branch);
}

void q4_gdn_compute_gates(
    const float* a_in, const float* b_in, const float* a_log, const float* dt_bias,
    float* g_out, float* beta_out, int B, void* stream
) {
    int total = B * qwen4::GDN_NUM_V_HEADS;
    qwen4::gdn_gates_k<<<(total + 63) / 64, 64, 0, (cudaStream_t)stream>>>(
        a_in, b_in, a_log, dt_bias, g_out, beta_out, B);
}

void q4_gdn_step(
    const float* qkv_conv, const float* g_in, const float* beta_in,
    const float* z_in, const void* norm_w_bf16, float* ssm_state_f32,
    void* out_f16, float* scratch_f32, int B, void* stream
) {
    q4_gdn_step_oop(qkv_conv, g_in, beta_in, z_in, norm_w_bf16, ssm_state_f32, ssm_state_f32, out_f16, scratch_f32, nullptr, nullptr, B, stream);
}

void q4_gdn_step_oop(
    const float* qkv_conv, const float* g_in, const float* beta_in,
    const float* z_in, const void* norm_w_bf16, const float* ssm_state_in, float* ssm_state_out,
    void* out_f16, float* scratch_f32, const qwen4::TreeMeta* tree_meta, float* fork_ssm_tmp, int B, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid_rec(qwen4::GDN_NUM_V_HEADS, 4);
    qwen4::gdn_register_recurrent_k<<<grid_rec, 128, 0, s>>>(
        qkv_conv, g_in, beta_in, ssm_state_in, ssm_state_out, scratch_f32, tree_meta, fork_ssm_tmp, B, -1, 0);

    dim3 grid_norm(qwen4::GDN_NUM_V_HEADS, B);
    qwen4::gdn_rms_norm_gated_sigmoid_k<<<grid_norm, qwen4::GDN_HEAD_DIM, 0, s>>>(
        scratch_f32, z_in, reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<__half*>(out_f16), B);
}

void q4_gdn_ssm_replay(
    const float* qkv_conv, const float* g_in, const float* beta_in,
    float* ssm_state_f32, int n_commit, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid_rec(qwen4::GDN_NUM_V_HEADS, 4);
    qwen4::gdn_register_recurrent_k<<<grid_rec, 128, 0, s>>>(
        qkv_conv, g_in, beta_in, ssm_state_f32, ssm_state_f32, nullptr, nullptr, nullptr, n_commit, -1, 0);
}

void q4_gdn_ssm_replay_tree(
    const float* qkv_conv, const float* g_in, const float* beta_in,
    float* ssm_state_f32, int n_prefix, int b0, int m_branch, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid_rec(qwen4::GDN_NUM_V_HEADS, 4);
    qwen4::gdn_register_recurrent_k<<<grid_rec, 128, 0, s>>>(
        qkv_conv, g_in, beta_in, ssm_state_f32, ssm_state_f32, nullptr, nullptr, nullptr, n_prefix, b0, m_branch);
}

} // extern "C"
