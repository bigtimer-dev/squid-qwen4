#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

namespace qwen4 {
namespace {

constexpr int DF2_HIDDEN = 2048;
constexpr int DF2_INTER = 6144;
constexpr int DF2_Q_HEADS = 16;
constexpr int DF2_KV_HEADS = 2;
constexpr int DF2_HEAD_DIM = 128;
constexpr int DF2_KV_DIM = DF2_KV_HEADS * DF2_HEAD_DIM; // 256
constexpr int DF2_BLOCK = 8;
constexpr int DF2_GAMMA = 7;
constexpr int DF2_WINDOW = 2048;
constexpr int DF2_WINDOW_MASK = DF2_WINDOW - 1;
constexpr int DF2_CONV_TAPS = 2;
constexpr int DF2_CONV_GROUPS = 128;
constexpr int DF2_SEL_RANK = 256;
constexpr int DF2_SEL_TOPK = 16;
constexpr int DF2_TAPS = 5;
constexpr float DF2_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
// -2 * ln(10000000) / 128 = -0.2518452383677647f (fast FP32 inv_freq = __expf(j * DF2_ROPE_EXP_STEP))
constexpr float DF2_ROPE_EXP_STEP = -0.2518452383677647f;

__device__ __forceinline__ float df2_rng_u01(uint64_t seed, uint64_t salt) {
    uint64_t z = seed + salt * 0x9E3779B97F4A7C15ULL + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float bf16_round_f32(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// ---- 1. Target Feature Tap Capture (layers 20, 24, 28, 32, 36) ----
// Copies rows [start_row .. B-1] of src [B, 2048] FP16 into dst [max_rows, 5*2048] at tap_idx*2048.
__global__ void __launch_bounds__(256)
df2_capture_tap_k(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int count,
    int start_row,
    int dst_row_off,
    int tap_idx
) {
    const int r = blockIdx.x;
    if (r >= count) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)(start_row + r) * DF2_HIDDEN);
    uint4* d4 = reinterpret_cast<uint4*>(
        dst + (size_t)(dst_row_off + r) * (DF2_TAPS * DF2_HIDDEN) + (size_t)tap_idx * DF2_HIDDEN
    );
    // 2048 FP16 = 4096 bytes = 256 uint4s -> 1 uint4 per thread!
    d4[threadIdx.x] = s4[threadIdx.x];
}

// ---- 2. Standard 1-Centered RMSNorm (use_gemma_norm = false, eps = 1e-6) ----
__global__ void __launch_bounds__(256)
df2_rmsnorm_f32_to_f16_k(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __half* __restrict__ y,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * DF2_HIDDEN);
    const int base4 = tid * 2; // 8 floats per thread (256 * 8 = 2048)
    float4 v0 = x4[base4 + 0];
    float4 v1 = x4[base4 + 1];
    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = warp_sum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) sw[0] = rsqrtf(s * (1.0f / (float)DF2_HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float rstd = sw[0];

    const int col = tid * 8;
    const __nv_bfloat16* wp = w + col;
    __half* yp = y + (size_t)b * DF2_HIDDEN + col;
    yp[0] = f32_to_f16_safe(v0.x * rstd * __bfloat162float(wp[0]));
    yp[1] = f32_to_f16_safe(v0.y * rstd * __bfloat162float(wp[1]));
    yp[2] = f32_to_f16_safe(v0.z * rstd * __bfloat162float(wp[2]));
    yp[3] = f32_to_f16_safe(v0.w * rstd * __bfloat162float(wp[3]));
    yp[4] = f32_to_f16_safe(v1.x * rstd * __bfloat162float(wp[4]));
    yp[5] = f32_to_f16_safe(v1.y * rstd * __bfloat162float(wp[5]));
    yp[6] = f32_to_f16_safe(v1.z * rstd * __bfloat162float(wp[6]));
    yp[7] = f32_to_f16_safe(v1.w * rstd * __bfloat162float(wp[7]));
}

// ---- 3. Fused Block-8 Embedding Gather + Layer-0 input_layernorm ----
__global__ void __launch_bounds__(256)
df2_embed_block_k(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ anchor_tok_dev,
    int32_t mask_token_id,
    const __nv_bfloat16* __restrict__ ln0_w,
    float* __restrict__ residual_f32,
    __half* __restrict__ x_f16
) {
    const int t = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t tok = (t == 0) ? anchor_tok_dev[0] : mask_token_id;
    if (tok < 0 || tok >= VOCAB_SIZE) tok = 0;
    const int col = tid * 8;
    const __nv_bfloat16* ep = embed + (size_t)tok * DF2_HIDDEN + col;

    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(ep[i]);
        ss = fmaf(v[i], v[i], ss);
    }
    float* rp = residual_f32 + (size_t)t * DF2_HIDDEN + col;
    *reinterpret_cast<float4*>(rp + 0) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(rp + 4) = make_float4(v[4], v[5], v[6], v[7]);

    ss = warp_sum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) sw[0] = rsqrtf(s * (1.0f / (float)DF2_HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float rstd = sw[0];

    const __nv_bfloat16* wp = ln0_w + col;
    __half* yp = x_f16 + (size_t)t * DF2_HIDDEN + col;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yp[i] = f32_to_f16_safe(v[i] * rstd * __bfloat162float(wp[i]));
    }
}

// ---- 4. 2-Tap Grouped Dynamic Convolution: Prepare (Side 0) ----
// coeffs [8, 512] = [8, side=2, tap=2, group=128]; base [2, 2, 2048] BF16.
__global__ void __launch_bounds__(256)
df2_conv_prepare_k(
    const float* __restrict__ coeffs,
    const __half* __restrict__ x_f16,
    const __nv_bfloat16* __restrict__ base_bf16,
    __half* __restrict__ y_f16,
    float* __restrict__ d1_out
) {
    const int t = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const float* c_row = coeffs + (size_t)t * (2 * DF2_CONV_TAPS * DF2_CONV_GROUPS);

    // Save side-1 deltas rounded to BF16 -> FP32 (matching SGLang reference)
    // tid 0..127 -> tap 0, tid 128..255 -> tap 1
    {
        const int tap = tid >> 7;
        const int g = tid & 127;
        const float d1v = bf16_round_f32(c_row[(DF2_CONV_TAPS + tap) * DF2_CONV_GROUPS + g]);
        d1_out[(t * DF2_CONV_TAPS + tap) * DF2_CONV_GROUPS + g] = d1v;
    }

    // Load side-0 deltas into smem (256 floats)
    __shared__ float sd0[2 * DF2_CONV_GROUPS];
    {
        const int tap = tid >> 7;
        const int g = tid & 127;
        sd0[tap * DF2_CONV_GROUPS + g] = bf16_round_f32(c_row[tap * DF2_CONV_GROUPS + g]);
    }
    __syncthreads();

    // 8 channels per thread; each group is 16 channels so tid*8..tid*8+7 is all in ONE group g = (tid*8)>>4 = tid>>1!
    const int col = tid * 8;
    const int g = tid >> 1;
    const float d0_0 = sd0[0 * DF2_CONV_GROUPS + g];
    const float d0_1 = sd0[1 * DF2_CONV_GROUPS + g];
    const __nv_bfloat16* b0 = base_bf16 + 0 * DF2_HIDDEN + col;
    const __nv_bfloat16* b1 = base_bf16 + 1 * DF2_HIDDEN + col;
    const __half* xt = x_f16 + (size_t)t * DF2_HIDDEN + col;
    const __half* xprev = (t >= 1) ? (x_f16 + (size_t)(t - 1) * DF2_HIDDEN + col) : nullptr;
    __half* yp = y_f16 + (size_t)t * DF2_HIDDEN + col;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0_0) * __half2float(xt[i]);
        if (t >= 1) {
            acc = fmaf(__bfloat162float(b1[i]) + d0_1, __half2float(xprev[i]), acc);
        }
        yp[i] = f32_to_f16_safe(acc);
    }
}

// ---- 5. 2-Tap Grouped Dynamic Convolution: Finish (Side 1) + Residual Add + 1-Centered RMSNorm ----
__global__ void __launch_bounds__(256)
df2_conv_finish_add_rmsnorm_k(
    const float* __restrict__ x_f32,
    const float* __restrict__ d1_f32,
    const __nv_bfloat16* __restrict__ base_bf16,
    float* __restrict__ residual_f32,
    const __nv_bfloat16* __restrict__ norm_w_bf16,
    __half* __restrict__ y_f16
) {
    const int t = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int col = tid * 8;
    const int g = tid >> 1;
    const float d1_0 = d1_f32[(t * DF2_CONV_TAPS + 0) * DF2_CONV_GROUPS + g];
    const float d1_1 = d1_f32[(t * DF2_CONV_TAPS + 1) * DF2_CONV_GROUPS + g];
    // Side 1 base_kernel starts at index 2*DF2_HIDDEN
    const __nv_bfloat16* b0 = base_bf16 + 2 * DF2_HIDDEN + col;
    const __nv_bfloat16* b1 = base_bf16 + 3 * DF2_HIDDEN + col;

    const float* xt = x_f32 + (size_t)t * DF2_HIDDEN + col;
    const float* xprev = (t >= 1) ? (x_f32 + (size_t)(t - 1) * DF2_HIDDEN + col) : nullptr;
    float* rp = residual_f32 + (size_t)t * DF2_HIDDEN + col;

    float s[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d1_0) * xt[i];
        if (t >= 1) {
            acc = fmaf(__bfloat162float(b1[i]) + d1_1, xprev[i], acc);
        }
        // Round conv output to BF16 before residual add (matching SGLang reference)
        float sv = bf16_round_f32(acc) + rp[i];
        s[i] = sv;
        ss = fmaf(sv, sv, ss);
    }
    *reinterpret_cast<float4*>(rp + 0) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(rp + 4) = make_float4(s[4], s[5], s[6], s[7]);

    ss = warp_sum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = rsqrtf(tot * (1.0f / (float)DF2_HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float rstd = sw[0];

    const __nv_bfloat16* wp = norm_w_bf16 + col;
    __half* yp = y_f16 + (size_t)t * DF2_HIDDEN + col;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yp[i] = f32_to_f16_safe(s[i] * rstd * __bfloat162float(wp[i]));
    }
}

// ---- 6. Context KV Store: 1-Centered k_norm + Full 128-dim 1D NeoX RoPE -> Circular BF16 Ring ----
__global__ void __launch_bounds__(128)
df2_kv_store_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ pos_dev,
    int start_pos_host,
    int N
) {
    const int i = blockIdx.x;
    const int h = blockIdx.y; // 0..1
    const int d = threadIdx.x; // 0..127
    if (i >= N) return;

    const int base_pos = (start_pos_host >= 0) ? start_pos_host : pos_dev[0];
    const int pos = base_pos + i;
    const int slot = pos & DF2_WINDOW_MASK;

    const size_t in_off = (size_t)i * DF2_KV_DIM + (size_t)h * DF2_HEAD_DIM + d;
    const size_t ring_off = (size_t)slot * DF2_KV_DIM + (size_t)h * DF2_HEAD_DIM + d;

    // Store V directly as BF16
    v_ring[ring_off] = __float2bfloat16(v_in[in_off]);

    // 1-centered RMSNorm on K head (128 dims)
    float kv = k_in[in_off];
    float ss = warp_sum(kv * kv);
    __shared__ float sw[4];
    __shared__ float sk[DF2_HEAD_DIM];
    if ((d & 31) == 0) sw[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3];
        sw[0] = rsqrtf(tot * (1.0f / (float)DF2_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();
    sk[d] = kv * sw[0] * __bfloat162float(k_norm_w[d]);
    __syncthreads();

    // Full 128-dim 1D NeoX RoPE: pair (j, j + 64) for j = 0..63 (fast FP32 SFU __sincosf on sm_89!)
    const int j = d & 63;
    const float inv_freq = __expf((float)j * DF2_ROPE_EXP_STEP);
    float s, c;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x0 = sk[j];
    const float x1 = sk[j + 64];
    const float out_k = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    k_ring[ring_off] = __float2bfloat16(out_k);
}

// ---- 7. Draft Block-8 Q/K Norm + RoPE + Causal Sliding-Window GQA Attention ----
__global__ void __launch_bounds__(128)
df2_draft_qk_prep_k(
    float* __restrict__ q_io,
    float* __restrict__ k_io,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ ctx_len_dev
) {
    const int t = blockIdx.x;  // 0..7
    const int hb = blockIdx.y; // 0..15 => Q head, 16..17 => K head
    const int d = threadIdx.x; // 0..127
    const bool is_q = (hb < DF2_Q_HEADS);
    const int h = is_q ? hb : (hb - DF2_Q_HEADS);
    const int pos = ctx_len_dev[0] + t;

    float* ptr = is_q
        ? (q_io + (size_t)t * DF2_HIDDEN + (size_t)h * DF2_HEAD_DIM)
        : (k_io + (size_t)t * DF2_KV_DIM + (size_t)h * DF2_HEAD_DIM);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    float val = ptr[d];
    float ss = warp_sum(val * val);
    __shared__ float sw[4];
    __shared__ float sh[DF2_HEAD_DIM];
    if ((d & 31) == 0) sw[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3];
        sw[0] = rsqrtf(tot * (1.0f / (float)DF2_HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();
    sh[d] = val * sw[0] * __bfloat162float(nw[d]);
    __syncthreads();

    const int j = d & 63;
    const float inv_freq = __expf((float)j * DF2_ROPE_EXP_STEP);
    float s, c;
    __sincosf((float)pos * inv_freq, &s, &c);
    const float x0 = sh[j];
    const float x1 = sh[j + 64];
    ptr[d] = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
}

// Tensor Core mma.sync.m16n8k16 (native BF16!) GQA-8 SWA-2048 FlashAttention for DFlash 2 draft!
// Grid: (2 KV heads, 8 draft slots) = 16 CTAs, Block: 256 threads (8 warps splitting KV context by 8!).
// Reads k_ring/v_ring 8x fewer times (1x per 8 Q heads), 16x fewer __expf, 0 __syncthreads() in KV loop,
// native BF16 MMA (zero BF16->FP32 conversion on KV ring!), 0 extra VRAM!
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256)
df2_swa_gqa_attn_k(
    const float* __restrict__ q_in,
    const float* __restrict__ k_draft,
    const float* __restrict__ v_draft,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ ctx_len_dev,
    __half* __restrict__ out_f16
) {
    const int kvh = blockIdx.x;  // 0 or 1
    const int t = blockIdx.y;    // 0..7
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int r0 = lane >> 2;         // 0..7
    const int c0 = (lane & 3) * 2;    // 0, 2, 4, 6
    const int qh_base = kvh * 8;

    const int ctx_len = ctx_len_dev[0];
    const int q_pos = ctx_len + t;
    const int c_start = (q_pos >= (DF2_WINDOW - 1)) ? (q_pos - (DF2_WINDOW - 1)) : 0;

    // Load all 8 Q heads [8, 128] scaled by 1/sqrt(128) into BF16 B-fragments (16 regs!)
    uint32_t q_frag[8][2];
    const float* q_row = q_in + (size_t)t * DF2_HIDDEN + (size_t)(qh_base + r0) * DF2_HEAD_DIM;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int d0 = kt * 16 + c0;
        __nv_bfloat162 h0 = __floats2bfloat162_rn(q_row[d0] * DF2_ATTN_SCALE, q_row[d0 + 1] * DF2_ATTN_SCALE);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(q_row[d0 + 8] * DF2_ATTN_SCALE, q_row[d0 + 9] * DF2_ATTN_SCALE);
        q_frag[kt][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[kt][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }

    float o_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        o_acc[mt][0] = 0.0f; o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f; o_acc[mt][3] = 0.0f;
    }
    float m_run0 = -1e30f, m_run1 = -1e30f;
    float l_run0 = 0.0f,   l_run1 = 0.0f;

    __shared__ __align__(16) __nv_bfloat16 s_p[8][8][16];  // 2,048 B
    __shared__ __align__(16) __nv_bfloat16 s_v[8][16][72]; // 18,432 B (64 + 8 pad -> 0 bank conflicts!)

    const int v_row = lane >> 1; // 0..15
    const int v_half = lane & 1; // 0 -> dims 0..31, 1 -> dims 32..63

    // 1. Context KV tiles [c_start, ctx_len) split across 8 warps in chunks of 16 keys!
    for (int p0 = c_start + warp * 16; p0 < ctx_len; p0 += 128) {
        const int pos0 = p0 + r0;
        const int pos1 = p0 + r0 + 8;
        const bool v0 = (pos0 < ctx_len);
        const bool v1 = (pos1 < ctx_len);
        const __nv_bfloat16* kp0 = v0 ? (k_ring + (size_t)(pos0 & DF2_WINDOW_MASK) * DF2_KV_DIM + (size_t)kvh * DF2_HEAD_DIM) : nullptr;
        const __nv_bfloat16* kp1 = v1 ? (k_ring + (size_t)(pos1 & DF2_WINDOW_MASK) * DF2_KV_DIM + (size_t)kvh * DF2_HEAD_DIM) : nullptr;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d0 = kt * 16 + c0;
            uint32_t a0 = kp0 ? __ldg(reinterpret_cast<const uint32_t*>(kp0 + d0)) : 0u;
            uint32_t a1 = kp1 ? __ldg(reinterpret_cast<const uint32_t*>(kp1 + d0)) : 0u;
            uint32_t a2 = kp0 ? __ldg(reinterpret_cast<const uint32_t*>(kp0 + d0 + 8)) : 0u;
            uint32_t a3 = kp1 ? __ldg(reinterpret_cast<const uint32_t*>(kp1 + d0 + 8)) : 0u;
            mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, a1, a2, a3, q_frag[kt][0], q_frag[kt][1]);
        }
        if (!v0) { s0 = -1e30f; s1 = -1e30f; }
        if (!v1) { s2 = -1e30f; s3 = -1e30f; }

        float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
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

        float p0v = v0 ? __expf(s0 - m_new0) : 0.0f;
        float p2v = v1 ? __expf(s2 - m_new0) : 0.0f;
        float p1v = v0 ? __expf(s1 - m_new1) : 0.0f;
        float p3v = v1 ? __expf(s3 - m_new1) : 0.0f;

        float lt0 = p0v + p2v, lt1 = p1v + p3v;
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
        for (int mt = 0; mt < 8; ++mt) {
            o_acc[mt][0] *= alpha0; o_acc[mt][2] *= alpha0;
            o_acc[mt][1] *= alpha1; o_acc[mt][3] *= alpha1;
        }

        s_p[warp][c0][r0]         = __float2bfloat16(p0v);
        s_p[warp][c0 + 1][r0]     = __float2bfloat16(p1v);
        s_p[warp][c0][r0 + 8]     = __float2bfloat16(p2v);
        s_p[warp][c0 + 1][r0 + 8] = __float2bfloat16(p3v);
        __syncwarp();

        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[warp][r0][c0]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[warp][r0][c0 + 8]);

        const int vp = p0 + v_row;
        const bool v_ok = (vp < ctx_len);
        const __nv_bfloat16* v_ptr = v_ok
            ? (v_ring + (size_t)(vp & DF2_WINDOW_MASK) * DF2_KV_DIM + (size_t)kvh * DF2_HEAD_DIM)
            : nullptr;

        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_v[warp][v_row][v_half * 32]);
            if (v_ptr) {
                const uint4* src4 = reinterpret_cast<const uint4*>(v_ptr + grp * 64 + v_half * 32);
                dst4[0] = __ldg(src4 + 0); dst4[1] = __ldg(src4 + 1);
                dst4[2] = __ldg(src4 + 2); dst4[3] = __ldg(src4 + 3);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
            }
            __syncwarp();
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int mt = grp * 4 + sub;
                const int d_lo = sub * 16 + r0;
                const int d_hi = d_lo + 8;
                __nv_bfloat162 b_a0 = __halves2bfloat162(s_v[warp][c0][d_lo],     s_v[warp][c0 + 1][d_lo]);
                __nv_bfloat162 b_a1 = __halves2bfloat162(s_v[warp][c0][d_hi],     s_v[warp][c0 + 1][d_hi]);
                __nv_bfloat162 b_a2 = __halves2bfloat162(s_v[warp][c0 + 8][d_lo], s_v[warp][c0 + 9][d_lo]);
                __nv_bfloat162 b_a3 = __halves2bfloat162(s_v[warp][c0 + 8][d_hi], s_v[warp][c0 + 9][d_hi]);
                mma_m16n8k16_f32_bf16(
                    o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                    *reinterpret_cast<const uint32_t*>(&b_a0),
                    *reinterpret_cast<const uint32_t*>(&b_a1),
                    *reinterpret_cast<const uint32_t*>(&b_a2),
                    *reinterpret_cast<const uint32_t*>(&b_a3),
                    pb0, pb1);
            }
            __syncwarp();
        }
    }

    // 2. Causal draft keys j in [0..t] handled by warp 0 in 1 single m16n8k16 tile!
    if (warp == 0) {
        const bool v0 = (r0 <= t);
        const float* kd0 = v0 ? (k_draft + (size_t)r0 * DF2_KV_DIM + (size_t)kvh * DF2_HEAD_DIM) : nullptr;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int d0 = kt * 16 + c0;
            uint32_t a0 = 0u, a2 = 0u;
            if (kd0) {
                __nv_bfloat162 h_lo = __floats2bfloat162_rn(kd0[d0], kd0[d0 + 1]);
                __nv_bfloat162 h_hi = __floats2bfloat162_rn(kd0[d0 + 8], kd0[d0 + 9]);
                a0 = *reinterpret_cast<const uint32_t*>(&h_lo);
                a2 = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
            mma_m16n8k16_f32_bf16(s0, s1, s2, s3, a0, 0u, a2, 0u, q_frag[kt][0], q_frag[kt][1]);
        }
        if (!v0) { s0 = -1e30f; s1 = -1e30f; }
        s2 = -1e30f; s3 = -1e30f;

        float mt0 = s0, mt1 = s1;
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

        float p0v = v0 ? __expf(s0 - m_new0) : 0.0f;
        float p1v = v0 ? __expf(s1 - m_new1) : 0.0f;

        float lt0 = p0v, lt1 = p1v;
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
        for (int mt = 0; mt < 8; ++mt) {
            o_acc[mt][0] *= alpha0; o_acc[mt][2] *= alpha0;
            o_acc[mt][1] *= alpha1; o_acc[mt][3] *= alpha1;
        }

        s_p[0][c0][r0]         = __float2bfloat16(p0v);
        s_p[0][c0 + 1][r0]     = __float2bfloat16(p1v);
        s_p[0][c0][r0 + 8]     = __float2bfloat16(0.0f);
        s_p[0][c0 + 1][r0 + 8] = __float2bfloat16(0.0f);
        __syncwarp();

        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[0][r0][c0]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[0][r0][c0 + 8]);

        const bool vd_ok = (v_row <= t);
        const float* vd_ptr = vd_ok ? (v_draft + (size_t)v_row * DF2_KV_DIM + (size_t)kvh * DF2_HEAD_DIM) : nullptr;
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&s_v[0][v_row][v_half * 32]);
            if (vd_ptr) {
                const float* vp = vd_ptr + grp * 64 + v_half * 32;
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst2[i] = __floats2bfloat162_rn(vp[i * 2], vp[i * 2 + 1]);
            } else {
                __nv_bfloat162 z = __floats2bfloat162_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst2[i] = z;
            }
            __syncwarp();
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int mt = grp * 4 + sub;
                const int d_lo = sub * 16 + r0;
                const int d_hi = d_lo + 8;
                __nv_bfloat162 b_a0 = __halves2bfloat162(s_v[0][c0][d_lo],     s_v[0][c0 + 1][d_lo]);
                __nv_bfloat162 b_a1 = __halves2bfloat162(s_v[0][c0][d_hi],     s_v[0][c0 + 1][d_hi]);
                __nv_bfloat162 b_a2 = __halves2bfloat162(s_v[0][c0 + 8][d_lo], s_v[0][c0 + 9][d_lo]);
                __nv_bfloat162 b_a3 = __halves2bfloat162(s_v[0][c0 + 8][d_hi], s_v[0][c0 + 9][d_hi]);
                mma_m16n8k16_f32_bf16(
                    o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3],
                    *reinterpret_cast<const uint32_t*>(&b_a0),
                    *reinterpret_cast<const uint32_t*>(&b_a1),
                    *reinterpret_cast<const uint32_t*>(&b_a2),
                    *reinterpret_cast<const uint32_t*>(&b_a3),
                    pb0, pb1);
            }
            __syncwarp();
        }
    }

    // 3. Merge 8 warps reusing s_v (18.4 KiB) & s_p (2 KiB) in 2 passes of 4 Q heads each!
    __syncthreads();
    float (*sm_m)[8] = reinterpret_cast<float (*)[8]>(&s_p[0][0][0]);
    float (*sm_l)[8] = reinterpret_cast<float (*)[8]>(&s_p[0][0][0]) + 8;
    float (*sm_o)[8][DF2_HEAD_DIM] = reinterpret_cast<float (*)[8][DF2_HEAD_DIM]>(&s_v[0][0][0]);

    if (r0 == 0) {
        sm_m[c0][warp] = m_run0;     sm_l[c0][warp] = l_run0;
        sm_m[c0 + 1][warp] = m_run1; sm_l[c0 + 1][warp] = l_run1;
    }

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h_base = pass * 4;
        if (c0 >= h_base && c0 < h_base + 4) {
            const int hl = c0 - h_base;
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const int d0 = mt * 16 + r0;
                const int d1 = d0 + 8;
                sm_o[hl][warp][d0]     = o_acc[mt][0];
                sm_o[hl + 1][warp][d0] = o_acc[mt][1];
                sm_o[hl][warp][d1]     = o_acc[mt][2];
                sm_o[hl + 1][warp][d1] = o_acc[mt][3];
            }
        }
        __syncthreads();

        // 256 threads merge 4 heads x 128 dims (2 heads per pass of 256 threads)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int hl = sub * 2 + (tid >> 7); // 0..3
            const int d = tid & 127;
            const int h = h_base + hl;
            float gm = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[h][w] > 0.0f) gm = fmaxf(gm, sm_m[h][w]);
            }
            float gl = 0.0f, go = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[h][w] > 0.0f) {
                    float sc = __expf(sm_m[h][w] - gm);
                    gl += sm_l[h][w] * sc;
                    go = fmaf(sm_o[hl][w][d], sc, go);
                }
            }
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            out_f16[(size_t)t * DF2_HIDDEN + (size_t)(qh_base + h) * DF2_HEAD_DIM + d] = f32_to_f16_safe(go * inv_l);
        }
        if (pass == 0) __syncthreads();
    }
}

// ---- 8. SwiGLU for B=8, INTER=6144 ----
__global__ void __launch_bounds__(256)
df2_swiglu_k(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out,
    int total
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < total) {
        float4 g = *reinterpret_cast<const float4*>(gate + i);
        float4 u = *reinterpret_cast<const float4*>(up + i);
        out[i + 0] = f32_to_f16_safe(silu_f32(g.x) * u.x);
        out[i + 1] = f32_to_f16_safe(silu_f32(g.y) * u.y);
        out[i + 2] = f32_to_f16_safe(silu_f32(g.z) * u.z);
        out[i + 3] = f32_to_f16_safe(silu_f32(g.w) * u.w);
    }
}

// ---- 9. Exact 2-Stage Top-16 over [7, vocab_size] (reads logits ONCE, tie-break to lowest ID!) ----
constexpr int TOPK_CTAS = 128; // vocab <= 248320 => <= 1940 elems/CTA => <= 8 elems/thread in registers!

__device__ __forceinline__ bool better_cand(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <int J_MAX>
__global__ void __launch_bounds__(256)
df2_topk16_stage1_k(
    const float* __restrict__ logits,
    float* __restrict__ pool_v,
    int32_t* __restrict__ pool_i,
    int vocab
) {
    const int cta = blockIdx.x; // 0..127
    const int row = blockIdx.y; // 0..6
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int chunk = (vocab + TOPK_CTAS - 1) / TOPK_CTAS;
    const int lo = cta * chunk;
    const int hi = min(lo + chunk, vocab);
    const float* lrow = logits + (size_t)row * vocab;

    float rv[J_MAX];
    int ri[J_MAX];
    #pragma unroll
    for (int j = 0; j < J_MAX; ++j) {
        int idx = lo + j * 256 + tid;
        if (idx < hi) {
            rv[j] = lrow[idx];
            ri[j] = idx;
        } else {
            rv[j] = -1e30f;
            ri[j] = 0x7fffffff;
        }
    }

    __shared__ float sw_v[8];
    __shared__ int sw_i[8];
    __shared__ int s_win_i;

    const size_t out_base = ((size_t)row * TOPK_CTAS + cta) * DF2_SEL_TOPK;

    for (int k = 0; k < DF2_SEL_TOPK; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int j = 1; j < J_MAX; ++j) {
            if (better_cand(rv[j], ri[j], bv, bi)) {
                bv = rv[j];
                bi = ri[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sw_v[lane] : -1e30f;
            int wi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (better_cand(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                pool_v[out_base + k] = wv;
                pool_i[out_base + k] = wi;
                s_win_i = wi;
            }
        }
        __syncthreads();
        const int win_i = s_win_i;
        #pragma unroll
        for (int j = 0; j < J_MAX; ++j) {
            if (ri[j] == win_i) rv[j] = -1e30f;
        }
    }
}

__global__ void __launch_bounds__(256)
df2_topk16_stage2_k(
    const float* __restrict__ pool_v,
    const int32_t* __restrict__ pool_i,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ unary_logits
) {
    const int row = blockIdx.x; // 0..6
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 128 * 16 = 2048 candidates -> exact 8 per thread!
    const size_t in_base = (size_t)row * (TOPK_CTAS * DF2_SEL_TOPK);
    float rv[8];
    int ri[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t idx = in_base + j * 256 + tid;
        rv[j] = pool_v[idx];
        ri[j] = pool_i[idx];
    }

    __shared__ float sw_v[8];
    __shared__ int sw_i[8];
    __shared__ int s_win_i;

    const size_t out_base = (size_t)row * DF2_SEL_TOPK;
    for (int k = 0; k < DF2_SEL_TOPK; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (better_cand(rv[j], ri[j], bv, bi)) { bv = rv[j]; bi = ri[j]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sw_v[warp] = bv; sw_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? sw_v[lane] : -1e30f;
            int wi = (lane < 8) ? sw_i[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (better_cand(ov, oi, wv, wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                cand_ids[out_base + k] = wi;
                unary_logits[out_base + k] = wv;
                s_win_i = wi;
            }
        }
        __syncthreads();
        const int win_i = s_win_i;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ri[j] == win_i) rv[j] = -1e30f;
        }
    }
}

// ---- 10. Candidate Path Selector (Zero-Copy Pinned Host Codebooks, Parallel Coalesced uint4 Burst!) ----
// Grid: 7 CTAs (one per slot e=0..6), Block: 256 threads (8 warps).
// Issues ALL 16 succ + n_p pred BF16 rows in ONE parallel coalesced 16B PCIe burst (1 barrier instead of 17!).
__global__ void __launch_bounds__(256)
df2_score_lattice_k(
    const float* __restrict__ h_proj,         // [7, 256] FP32
    const int32_t* __restrict__ cand_ids,     // [7, 16]
    const float* __restrict__ unary_logits,   // [7, 16]
    const int32_t* __restrict__ anchor_tok_dev,
    const __nv_bfloat16* __restrict__ pred_cb,// [248320, 256] BF16 (pinned host!)
    const __nv_bfloat16* __restrict__ succ_cb,// [248320, 256] BF16 (pinned host!)
    float* __restrict__ scores_out            // [7, 16, 16] FP32
) {
    const int e = blockIdx.x; // 0..6
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_h[DF2_SEL_RANK];                       //  1 KiB
    __shared__ __align__(16) __nv_bfloat16 sh_succ[DF2_SEL_TOPK][DF2_SEL_RANK]; // 8 KiB
    __shared__ __align__(16) __nv_bfloat16 sh_pred[DF2_SEL_TOPK][DF2_SEL_RANK]; // 8 KiB
    __shared__ float sh_unary[DF2_SEL_TOPK];

    sh_h[tid] = h_proj[(size_t)e * DF2_SEL_RANK + tid];
    if (tid < DF2_SEL_TOPK) {
        sh_unary[tid] = unary_logits[e * DF2_SEL_TOPK + tid];
    }

    // Coalesced 16B (uint4 = 8 BF16) parallel PCIe burst: 1 warp loads 1 full 512B row (32 lanes x 16B = 512B)!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c = pass * 8 + warp;
        const int32_t cid = cand_ids[e * DF2_SEL_TOPK + c];
        uint4* dst = reinterpret_cast<uint4*>(&sh_succ[c][0]);
        if (cid >= 0 && cid < VOCAB_SIZE) {
            const uint4* src = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * DF2_SEL_RANK);
            dst[lane] = src[lane];
        } else {
            dst[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int n_p = (e == 0) ? 1 : DF2_SEL_TOPK;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int p = pass * 8 + warp;
        if (p < n_p) {
            const int32_t pid = (e == 0) ? anchor_tok_dev[0] : cand_ids[(e - 1) * DF2_SEL_TOPK + p];
            uint4* dst = reinterpret_cast<uint4*>(&sh_pred[p][0]);
            if (pid >= 0 && pid < VOCAB_SIZE) {
                const uint4* src = reinterpret_cast<const uint4*>(pred_cb + (size_t)pid * DF2_SEL_RANK);
                dst[lane] = src[lane];
            } else {
                dst[lane] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads(); // Single barrier after ALL 32 PCIe rows arrive!

    // Compute all n_p x 16 scores purely in SMEM/registers with ZERO inner barriers!
    const int c_grp = tid >> 4; // 0..15
    const int sub = tid & 15;   // 0..15 -> 16 dims/thread (8 bf16 pairs)
    const float un_c = sh_unary[c_grp];
    float hs[16];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = k * 32 + sub * 2;
        const __nv_bfloat162 sb = *reinterpret_cast<const __nv_bfloat162*>(&sh_succ[c_grp][r]);
        float2 sf = __bfloat1622float2(sb);
        hs[2 * k + 0] = sf.x * sh_h[r + 0];
        hs[2 * k + 1] = sf.y * sh_h[r + 1];
    }

    for (int p = 0; p < n_p; ++p) {
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = k * 32 + sub * 2;
            const __nv_bfloat162 pb = *reinterpret_cast<const __nv_bfloat162*>(&sh_pred[p][r]);
            float2 pf = __bfloat1622float2(pb);
            dot = fmaf(pf.x, hs[2 * k + 0], fmaf(pf.y, hs[2 * k + 1], dot));
        }
        dot = half_warp_sum(dot);
        if (sub == 0) {
            scores_out[(e * DF2_SEL_TOPK + p) * DF2_SEL_TOPK + c_grp] = un_c + dot;
        }
    }
}

__device__ __forceinline__ void df2_write_tree_meta(
    TreeMeta* out,
    int fork_pos,
    int trunk_len,
    float tree_gain
) {
    if (out == nullptr) return;
    out->fork_pos = fork_pos;
    out->trunk_len = (fork_pos >= 0) ? trunk_len : DF2_GAMMA;
    out->branch_len = (fork_pos >= 0) ? (DF2_GAMMA - trunk_len) : 0;
    out->tree_gain = (fork_pos >= 0) ? tree_gain : 0.0f;
    out->_pad[0] = 0; out->_pad[1] = 0; out->_pad[2] = 0; out->_pad[3] = 0;
    if (fork_pos < 0) {
        #pragma unroll
        for (int t = 0; t < DF2_BLOCK; ++t) {
            out->parent[t] = (int8_t)(t - 1);
            out->pos_off[t] = (int8_t)t;
            out->attn_mask[t] = (uint8_t)((1u << (t + 1)) - 1u);
            out->lat_step[t] = (int8_t)(t - 1);
        }
        return;
    }
    const int b0 = trunk_len + 1;
    for (int t = 0; t <= trunk_len; ++t) {
        out->parent[t] = (int8_t)(t - 1);
        out->pos_off[t] = (int8_t)t;
        out->attn_mask[t] = (uint8_t)((1u << (t + 1)) - 1u);
        out->lat_step[t] = (int8_t)(t - 1);
    }
    uint8_t bmask = (uint8_t)((1u << (fork_pos + 1)) - 1u);
    for (int s = b0; s < DF2_BLOCK; ++s) {
        const int j = s - b0;
        out->parent[s] = (int8_t)((j == 0) ? fork_pos : (s - 1));
        out->pos_off[s] = (int8_t)(fork_pos + 1 + j);
        bmask |= (uint8_t)(1u << s);
        out->attn_mask[s] = bmask;
        out->lat_step[s] = (int8_t)(fork_pos + j);
    }
}

__device__ __forceinline__ void df2_build_stoch_q_row(
    const float* s_sc,
    const SampleConfig* cfg,
    float inv_temp,
    float draft_temp_alpha,
    float* s_q,
    int* ord0_out
) {
    int ord[DF2_SEL_TOPK];
    #pragma unroll
    for (int i = 0; i < DF2_SEL_TOPK; ++i) ord[i] = i;
    for (int i = 1; i < DF2_SEL_TOPK; ++i) {
        const int key = ord[i];
        const float kv = s_sc[key];
        int j = i - 1;
        while (j >= 0 && (s_sc[ord[j]] < kv || (s_sc[ord[j]] == kv && ord[j] > key))) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = key;
    }
    *ord0_out = ord[0];

    const float gmax = s_sc[ord[0]];
    const float top_p = cfg->top_p;
    const int top_k = cfg->top_k;
    const float min_p = cfg->min_p;
    const int eff_k = (top_k > 0 && top_k < DF2_SEL_TOPK) ? top_k : DF2_SEL_TOPK;
    const float alpha = fmaxf(0.25f, fminf(2.0f, draft_temp_alpha));
    const float cal_inv_t = inv_temp / alpha;

    float w_cal[DF2_SEL_TOPK];
    float sum_cal = 0.0f;
    int n_valid = 0;
    for (int k = 0; k < eff_k; ++k) {
        const float dv = s_sc[ord[k]] - gmax;
        if (k > 0 && min_p > 0.0f) {
            const float p_supp = __expf(dv * inv_temp);
            if (p_supp < min_p) break;
        }
        const float pc = __expf(dv * cal_inv_t);
        w_cal[k] = pc;
        sum_cal += pc;
        n_valid++;
    }

    float cum = 0.0f;
    float cut_sum = 0.0f;
    int cut_n = 0;
    const float inv_sum = (sum_cal > 0.0f) ? (1.0f / sum_cal) : 0.0f;
    for (int k = 0; k < n_valid; ++k) {
        cum += w_cal[k] * inv_sum;
        cut_sum += w_cal[k];
        cut_n = k + 1;
        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
    }

    #pragma unroll
    for (int c = 0; c < DF2_SEL_TOPK; ++c) s_q[c] = 0.0f;
    if (cut_n == 0 || cut_sum <= 0.0f) {
        s_q[ord[0]] = 1.0f;
    } else {
        const float inv_cut = 1.0f / cut_sum;
        for (int k = 0; k < cut_n; ++k) {
            s_q[ord[k]] = w_cal[k] * inv_cut;
        }
    }
}

// Single-warp path & 1-fork diffusion tree walker (CaDDTree-style optimal 1-fork inside B=8):
// - Greedy mode: exact M5 Expected-Prefix-Length Backward DP over [7, 16, 16] lattice, plus exact
//   evaluation of all 12 optimal 1-fork splits (f in [0..5], T in [max(4,f+1)..6], branch_len = 7-T <= T-f).
//   Emits a 1-fork tree ONLY when E[tree] > E[chain] + tree_margin; otherwise straight chain (0.00 ms overhead).
// - Stochastic mode: decides (f*, T*) deterministically from calibrated lattice BEFORE any RNG draw
//   (guaranteeing 0 conditioning bias -> exact TVD = 0 under Traversal Verification!), samples trunk y_0..y_{T-1},
//   then samples branch root y_{b0} WITHOUT REPLACEMENT from q_2(. | y_{f*}) and branch continuation y_{b0+1..7}.
__global__ void __launch_bounds__(32)
df2_walk_path_k(
    const float* __restrict__ scores,         // [7, 16, 16]
    const int32_t* __restrict__ cand_ids,     // [7, 16]
    const int32_t* __restrict__ anchor_tok_dev,
    const SampleConfig* __restrict__ cfg,
    float draft_temp_alpha,
    int tree_enable,
    float tree_margin,
    int32_t* __restrict__ out_draft_toks,     // [7]
    int32_t* __restrict__ out_verify_toks,    // [8]
    float* __restrict__ out_q_rows,           // [7, 16]
    int32_t* __restrict__ out_chosen_idx,     // [7]
    float* __restrict__ out_conf,             // [7]
    TreeMeta* __restrict__ out_tree_meta      // [1] nullable
) {
    const int lane = threadIdx.x; // 0..31
    const float inv_temp = (cfg != nullptr) ? cfg->inv_temp : 0.0f;
    const bool greedy = (inv_temp <= 0.0f);
    const uint64_t seed = (cfg != nullptr) ? cfg->seed : 0ULL;
    const float pres_pen = (cfg != nullptr) ? cfg->presence_penalty : 0.0f;
    const uint32_t* seen_bits = (cfg != nullptr && pres_pen != 0.0f) ? cfg->seen_bits : nullptr;
    const int n_extra = (seen_bits != nullptr) ? cfg->n_extra_seen : 0;

    __shared__ int32_t s_draft_hist[DF2_GAMMA];
    __shared__ int32_t s_branch_hist[4];
    __shared__ float s_sc[DF2_SEL_TOPK];
    __shared__ float s_q[DF2_SEL_TOPK];
    __shared__ float s_q_fork[DF2_SEL_TOPK];
    __shared__ float s_V[DF2_SEL_TOPK];
    __shared__ float s_V_next[DF2_SEL_TOPK];
    __shared__ uint8_t s_next[DF2_GAMMA][DF2_SEL_TOPK];
    __shared__ float s_prob[DF2_GAMMA][DF2_SEL_TOPK];
    // Horizon-1 and Horizon-2 exact continuation values for L_b in {1, 2, 3} branch evaluation (1.1 KiB)
    __shared__ float s_v1[DF2_GAMMA][DF2_SEL_TOPK];
    __shared__ float s_v2[DF2_GAMMA][DF2_SEL_TOPK];
    __shared__ uint8_t s_n1[DF2_GAMMA][DF2_SEL_TOPK];
    __shared__ uint8_t s_n2[DF2_GAMMA][DF2_SEL_TOPK];
    __shared__ int s_chain_idx[DF2_GAMMA];
    __shared__ float s_chain_prob[DF2_GAMMA];
    __shared__ float s_best_alt_val[6][3];   // [f=0..5][L_b-1 = 0..2]
    __shared__ uint8_t s_best_alt_c[6][3];   // [f=0..5][L_b-1 = 0..2]
    __shared__ int s_fork_f;
    __shared__ int s_fork_T;
    __shared__ int s_fork_alt_c;
    __shared__ float s_fork_gain;

    if (lane == 0) {
        out_verify_toks[0] = anchor_tok_dev[0];
        s_fork_f = -1;
        s_fork_T = DF2_GAMMA;
        s_fork_alt_c = 0;
        s_fork_gain = 0.0f;
    }

    const float dp_scale = greedy ? 1.0f : (inv_temp / fmaxf(0.25f, fminf(2.0f, draft_temp_alpha)));

    if (greedy || tree_enable != 0) {
        // Exact Backward DP over e = DF2_GAMMA-1 .. 0 (used directly for greedy path + tree selection,
        // and as deterministic ZERO-RNG lattice estimator for stochastic 1-fork topology selection!).
        const int hw = lane >> 4; // 0 or 1
        const int c  = lane & 15; // 0..15 candidate index at slot e
        if (lane < DF2_SEL_TOPK) {
            s_V[lane] = 0.0f;
        }
        __syncwarp();

        for (int e = DF2_GAMMA - 1; e >= 0; --e) {
            const float v_next_c = s_V[c];
            const float v1_next_c = (e + 1 < DF2_GAMMA) ? s_v1[e + 1][c] : 0.0f;
            const int32_t tok_c = cand_ids[e * DF2_SEL_TOPK + c];
            float pen_c = 0.0f;
            if (seen_bits != nullptr && tok_c >= 0 && tok_c < EOS_TOKEN) {
                bool seen = ((seen_bits[tok_c >> 5] >> (tok_c & 31)) & 1u) != 0u;
                if (!seen && n_extra > 0) {
                    #pragma unroll
                    for (int ex = 0; ex < 8; ++ex) {
                        if (ex < n_extra && cfg->extra_seen[ex] == tok_c) { seen = true; break; }
                    }
                }
                if (seen) pen_c = pres_pen;
            }

            const int n_p = (e == 0) ? 1 : DF2_SEL_TOPK;
            const int n_pairs = (n_p + 1) >> 1;
            for (int r = 0; r < n_pairs; ++r) {
                const int p = r * 2 + hw;
                const bool valid_p = (p < n_p);
                float sc = -1e30f;
                if (valid_p) {
                    sc = scores[(e * DF2_SEL_TOPK + p) * DF2_SEL_TOPK + c] - pen_c;
                    if (seen_bits != nullptr && pen_c == 0.0f && e > 0 && tok_c >= 0 && tok_c < EOS_TOKEN) {
                        if (cand_ids[(e - 1) * DF2_SEL_TOPK + p] == tok_c) sc -= pres_pen;
                    }
                    sc *= dp_scale;
                }

                float smax = sc;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, off));
                }
                const float ep = valid_p ? __expf(sc - smax) : 0.0f;
                float sum = ep;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                const float prob = (sum > 0.0f) ? (ep / sum) : ((c == 0) ? 1.0f : 0.0f);

                // Full-horizon Bellman step
                float bv = valid_p ? (prob * (1.0f + v_next_c)) : -1.0f;
                int bi = c;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                const float best_p = __shfl_sync(0xffffffffu, prob, (hw << 4) | bi);

                // Horizon-1 and Horizon-2 Bellman steps (for exact L_b in {1, 2, 3} branch continuations!)
                float b1v = valid_p ? prob : -1.0f;
                int b1i = c;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, b1v, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, b1i, off);
                    if (ov > b1v || (ov == b1v && oi < b1i)) { b1v = ov; b1i = oi; }
                }
                float b2v = valid_p ? (prob * (1.0f + v1_next_c)) : -1.0f;
                int b2i = c;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, b2v, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, b2i, off);
                    if (ov > b2v || (ov == b2v && oi < b2i)) { b2v = ov; b2i = oi; }
                }

                if (valid_p && c == 0) {
                    s_V_next[p] = bv;
                    s_next[e][p] = (uint8_t)bi;
                    s_prob[e][p] = best_p;
                    s_v1[e][p] = b1v;
                    s_n1[e][p] = (uint8_t)b1i;
                    s_v2[e][p] = b2v;
                    s_n2[e][p] = (uint8_t)b2i;
                }
            }
            __syncwarp();
            if (lane < n_p) {
                s_V[lane] = s_V_next[lane];
            }
            __syncwarp();
        }

        // Trace the DP-optimal straight chain e = 0..6
        if (lane == 0) {
            int prev = 0;
            for (int e = 0; e < DF2_GAMMA; ++e) {
                const int chosen = (int)s_next[e][prev];
                s_chain_idx[e] = chosen;
                s_chain_prob[e] = s_prob[e][prev];
                prev = chosen;
            }
        }
        __syncwarp();

        // Evaluate all 12 optimal 1-fork splits (f in 0..5, T in [max(4,f+1)..6], L_b = 7-T <= T-f)
        if (tree_enable != 0) {
            for (int f = 0; f < 6; ++f) {
                const int pf = (f == 0) ? 0 : s_chain_idx[f - 1];
                const int cf = s_chain_idx[f];
                float prob_c = 0.0f;
                if (lane < DF2_SEL_TOPK) {
                    const int32_t tok_c = cand_ids[f * DF2_SEL_TOPK + lane];
                    float pen_c = 0.0f;
                    if (seen_bits != nullptr && tok_c >= 0 && tok_c < EOS_TOKEN) {
                        bool seen = ((seen_bits[tok_c >> 5] >> (tok_c & 31)) & 1u) != 0u;
                        if (!seen && n_extra > 0) {
                            #pragma unroll
                            for (int ex = 0; ex < 8; ++ex) {
                                if (ex < n_extra && cfg->extra_seen[ex] == tok_c) { seen = true; break; }
                            }
                        }
                        if (!seen && f > 0 && cand_ids[(f - 1) * DF2_SEL_TOPK + pf] == tok_c) seen = true;
                        if (seen) pen_c = pres_pen;
                    }
                    float sc = (scores[(f * DF2_SEL_TOPK + pf) * DF2_SEL_TOPK + lane] - pen_c) * dp_scale;
                    float smax = sc;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) smax = fmaxf(smax, __shfl_xor_sync(0x0000ffffu, smax, off));
                    const float ep = __expf(sc - smax);
                    float sum = ep;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0x0000ffffu, sum, off);
                    prob_c = (sum > 0.0f) ? (ep / sum) : 0.0f;

                    const bool is_alt = (lane != cf);
                    // L_b = 1 (T = 6)
                    float v1 = is_alt ? prob_c : -1.0f;
                    int i1 = lane;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0x0000ffffu, v1, off);
                        int oi = __shfl_xor_sync(0x0000ffffu, i1, off);
                        if (ov > v1 || (ov == v1 && oi < i1)) { v1 = ov; i1 = oi; }
                    }
                    // L_b = 2 (T = 5)
                    float v2 = (is_alt && f + 1 < DF2_GAMMA) ? (prob_c * (1.0f + s_v1[f + 1][lane])) : -1.0f;
                    int i2 = lane;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0x0000ffffu, v2, off);
                        int oi = __shfl_xor_sync(0x0000ffffu, i2, off);
                        if (ov > v2 || (ov == v2 && oi < i2)) { v2 = ov; i2 = oi; }
                    }
                    // L_b = 3 (T = 4)
                    float v3 = (is_alt && f + 2 < DF2_GAMMA) ? (prob_c * (1.0f + s_v2[f + 1][lane])) : -1.0f;
                    int i3 = lane;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0x0000ffffu, v3, off);
                        int oi = __shfl_xor_sync(0x0000ffffu, i3, off);
                        if (ov > v3 || (ov == v3 && oi < i3)) { v3 = ov; i3 = oi; }
                    }
                    if (lane == 0) {
                        s_best_alt_val[f][0] = fmaxf(0.0f, v1); s_best_alt_c[f][0] = (uint8_t)i1;
                        s_best_alt_val[f][1] = fmaxf(0.0f, v2); s_best_alt_c[f][1] = (uint8_t)i2;
                        s_best_alt_val[f][2] = fmaxf(0.0f, v3); s_best_alt_c[f][2] = (uint8_t)i3;
                    }
                }
                __syncwarp();
            }

            if (lane == 0) {
                float Q[DF2_GAMMA + 1];
                Q[0] = 1.0f;
                for (int e = 0; e < DF2_GAMMA; ++e) {
                    const float pe = greedy ? s_chain_prob[e] : fminf(0.92f, 0.35f + 0.55f * s_chain_prob[e]);
                    Q[e + 1] = Q[e] * pe;
                }
                float best_delta = tree_margin;
                int best_f = -1, best_T = DF2_GAMMA, best_c = 0;
                float best_gain = 0.0f;
                for (int f = 0; f < 6; ++f) {
                    for (int T = 4; T <= 6; ++T) {
                        if (T <= f) continue;
                        const int lb = DF2_GAMMA - T; // 1..3
                        if (T - f < lb) continue;     // optimal symmetry invariant: trunk_after_f >= branch_len
                        float loss = 0.0f;
                        for (int k = T; k < DF2_GAMMA; ++k) loss += Q[k + 1];
                        float gain = 0.0f;
                        if (greedy) {
                            gain = Q[f] * s_best_alt_val[f][lb - 1];
                        } else {
                            // Stochastic expected recovery from 2nd draft y_2 ~ q_2(. | y_1)
                            const float pf_top = s_chain_prob[f];
                            const float p2_top = s_best_alt_val[f][0];
                            const float sf = fminf(0.92f, 0.35f + 0.55f * pf_top);
                            const float rem_mass = fmaxf(1.0f - pf_top, 1e-4f);
                            const float q2_conc = fminf(1.0f, p2_top / rem_mass);
                            const float a_b0 = (1.0f - sf) * fminf(0.85f, (0.20f + 0.65f * q2_conc) * fminf(1.0f, rem_mass * 1.6f));
                            float cont = 1.0f;
                            if (lb >= 2 && f + 1 < DF2_GAMMA) {
                                const float s1 = fminf(0.92f, 0.35f + 0.55f * s_chain_prob[f + 1]);
                                cont += s1;
                                if (lb >= 3 && f + 2 < DF2_GAMMA) {
                                    const float s2 = fminf(0.92f, 0.35f + 0.55f * s_chain_prob[f + 2]);
                                    cont += s1 * s2;
                                }
                            }
                            gain = Q[f] * a_b0 * cont;
                        }
                        const float delta = gain - loss;
                        if (delta > best_delta) {
                            best_delta = delta;
                            best_f = f;
                            best_T = T;
                            best_c = (int)s_best_alt_c[f][lb - 1];
                            best_gain = gain;
                        }
                    }
                }
                s_fork_f = best_f;
                s_fork_T = best_T;
                s_fork_alt_c = best_c;
                s_fork_gain = best_gain;
            }
            __syncwarp();
        }
    }

    if (greedy) {
        const int ff = s_fork_f;
        const int TT = s_fork_T;
        if (ff < 0) {
            // Straight chain (0.00 ms overhead!)
            for (int e = 0; e < DF2_GAMMA; ++e) {
                const int chosen = s_chain_idx[e];
                if (lane < DF2_SEL_TOPK) {
                    out_q_rows[e * DF2_SEL_TOPK + lane] = (lane == chosen) ? 1.0f : 0.0f;
                }
                if (lane == 0) {
                    const int32_t tok = cand_ids[e * DF2_SEL_TOPK + chosen];
                    out_chosen_idx[e] = chosen;
                    out_draft_toks[e] = tok;
                    out_verify_toks[1 + e] = tok;
                    out_conf[e] = s_chain_prob[e];
                }
            }
            if (lane == 0) df2_write_tree_meta(out_tree_meta, -1, DF2_GAMMA, 0.0f);
            return;
        }
        // Emit 1-fork greedy tree: trunk [0..TT-1], branch [TT..6] starting at (lat=ff, c=s_fork_alt_c)
        for (int e = 0; e < TT; ++e) {
            const int chosen = s_chain_idx[e];
            if (lane < DF2_SEL_TOPK) {
                out_q_rows[e * DF2_SEL_TOPK + lane] = (lane == chosen) ? 1.0f : 0.0f;
            }
            if (lane == 0) {
                const int32_t tok = cand_ids[e * DF2_SEL_TOPK + chosen];
                out_chosen_idx[e] = chosen;
                out_draft_toks[e] = tok;
                out_verify_toks[1 + e] = tok;
                out_conf[e] = s_chain_prob[e];
            }
        }
        const int lb = DF2_GAMMA - TT; // 1..3
        int prev_b = s_fork_alt_c;
        for (int j = 0; j < lb; ++j) {
            const int e = TT + j;
            const int lat = ff + j;
            int chosen = prev_b;
            if (j == 1) {
                chosen = (lb == 2) ? (int)s_n1[lat][prev_b] : (int)s_n2[lat][prev_b];
            } else if (j == 2) {
                chosen = (int)s_n1[lat][prev_b];
            }
            if (lane < DF2_SEL_TOPK) {
                out_q_rows[e * DF2_SEL_TOPK + lane] = (lane == chosen) ? 1.0f : 0.0f;
            }
            if (lane == 0) {
                const int32_t tok = cand_ids[lat * DF2_SEL_TOPK + chosen];
                out_chosen_idx[e] = chosen;
                out_draft_toks[e] = tok;
                out_verify_toks[1 + e] = tok;
                out_conf[e] = s_chain_prob[e]; // preserve straight-chain conf for M4/diagnostics
            }
            prev_b = chosen;
        }
        if (lane == 0) df2_write_tree_meta(out_tree_meta, ff, TT, s_fork_gain);
        return;
    }

    // ---- Stochastic mode (exact TVD = 0!): (s_fork_f, s_fork_T) was chosen with ZERO RNG ----
    int chosen_f = s_fork_f;
    int chosen_T = (chosen_f >= 0) ? s_fork_T : DF2_GAMMA;
    float chosen_gain = (chosen_f >= 0) ? s_fork_gain : 0.0f;
    int fork_chosen_1 = 0;

    int prev_idx = 0;
    for (int e = 0; e < chosen_T; ++e) {
        const int p = (e == 0) ? 0 : prev_idx;
        float sc = -1e30f;
        if (lane < DF2_SEL_TOPK) {
            sc = scores[(e * DF2_SEL_TOPK + p) * DF2_SEL_TOPK + lane];
            if (seen_bits != nullptr) {
                const int32_t tok = cand_ids[e * DF2_SEL_TOPK + lane];
                if (tok >= 0 && tok < EOS_TOKEN) {
                    bool seen = ((seen_bits[tok >> 5] >> (tok & 31)) & 1u) != 0u;
                    if (!seen && n_extra > 0) {
                        #pragma unroll
                        for (int ex = 0; ex < 8; ++ex) {
                            if (ex < n_extra && cfg->extra_seen[ex] == tok) { seen = true; break; }
                        }
                    }
                    if (!seen && e > 0) {
                        for (int prev = 0; prev < e; ++prev) {
                            if (s_draft_hist[prev] == tok) { seen = true; break; }
                        }
                    }
                    if (seen) sc -= pres_pen;
                }
            }
        }

        if (lane < DF2_SEL_TOPK) s_sc[lane] = sc;
        __syncwarp();
        int chosen = 0;
        if (lane == 0) {
            int ord0 = 0;
            df2_build_stoch_q_row(s_sc, cfg, inv_temp, draft_temp_alpha, s_q, &ord0);

            const float u = df2_rng_u01(seed ^ 0xD1F2A5B0ULL, (uint64_t)e);
            float acc = 0.0f;
            chosen = ord0;
            for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                if (s_q[c] <= 0.0f) continue;
                chosen = c;
                acc += s_q[c];
                if (acc >= u) break;
            }
            const int32_t tok = cand_ids[e * DF2_SEL_TOPK + chosen];
            s_draft_hist[e] = tok;
            out_chosen_idx[e] = chosen;
            out_draft_toks[e] = tok;
            out_verify_toks[1 + e] = tok;
            out_conf[e] = s_q[chosen];
            if (e == chosen_f) {
                for (int c = 0; c < DF2_SEL_TOPK; ++c) s_q_fork[c] = s_q[c];
            }
        }
        __syncwarp();
        if (lane < DF2_SEL_TOPK) {
            out_q_rows[e * DF2_SEL_TOPK + lane] = s_q[lane];
        }
        chosen = __shfl_sync(0xffffffffu, chosen, 0);
        if (e == chosen_f) fork_chosen_1 = chosen;
        prev_idx = chosen;
    }

    // Sample branch slots j = 0 .. (DF2_GAMMA - chosen_T) - 1 with (chosen_f, chosen_T) strictly invariant
    // to realized trunk draws y_0..y_{T-1} (guaranteeing exact TVD = 0 everywhere, even on degenerate point mass!).
    if (chosen_f >= 0) {
        const float rem_mass = 1.0f - s_q_fork[fork_chosen_1];
        const int lb = DF2_GAMMA - chosen_T;
        int prev_b = 0;
        for (int j = 0; j < lb; ++j) {
            const int e = chosen_T + j;
            const int lat = chosen_f + j;
            int chosen_b = 0;
            if (j == 0) {
                if (lane == 0) {
                    if (rem_mass > 1e-5f) {
                        const float inv_rem = 1.0f / rem_mass;
                        int first_nz = -1;
                        for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                            if (c == fork_chosen_1 || s_q_fork[c] <= 0.0f) {
                                s_q[c] = 0.0f;
                            } else {
                                s_q[c] = s_q_fork[c] * inv_rem;
                                if (first_nz < 0) first_nz = c;
                            }
                        }
                        const float u = df2_rng_u01(seed ^ 0xD1F2A5B0ULL, 0x100ULL + (uint64_t)e);
                        float acc = 0.0f;
                        chosen_b = (first_nz >= 0) ? first_nz : ((fork_chosen_1 + 1) & (DF2_SEL_TOPK - 1));
                        for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                            if (s_q[c] <= 0.0f) continue;
                            chosen_b = c;
                            acc += s_q[c];
                            if (acc >= u) break;
                        }
                    } else {
                        // Degenerate point mass (q_1[y_1] == 1.0): valid 1-hot proposal on alternate cand -> still exact TVD = 0!
                        chosen_b = (fork_chosen_1 + 1) & (DF2_SEL_TOPK - 1);
                        for (int c = 0; c < DF2_SEL_TOPK; ++c) s_q[c] = (c == chosen_b) ? 1.0f : 0.0f;
                    }
                    const int32_t tok = cand_ids[lat * DF2_SEL_TOPK + chosen_b];
                    s_branch_hist[0] = tok;
                    out_chosen_idx[e] = chosen_b;
                    out_draft_toks[e] = tok;
                    out_verify_toks[1 + e] = tok;
                    out_conf[e] = s_q[chosen_b];
                }
                __syncwarp();
            } else {
                float sc = -1e30f;
                if (lane < DF2_SEL_TOPK) {
                    sc = scores[(lat * DF2_SEL_TOPK + prev_b) * DF2_SEL_TOPK + lane];
                    if (seen_bits != nullptr) {
                        const int32_t tok = cand_ids[lat * DF2_SEL_TOPK + lane];
                        if (tok >= 0 && tok < EOS_TOKEN) {
                            bool seen = ((seen_bits[tok >> 5] >> (tok & 31)) & 1u) != 0u;
                            if (!seen && n_extra > 0) {
                                #pragma unroll
                                for (int ex = 0; ex < 8; ++ex) {
                                    if (ex < n_extra && cfg->extra_seen[ex] == tok) { seen = true; break; }
                                }
                            }
                            if (!seen) {
                                for (int prev = 0; prev < chosen_f; ++prev) {
                                    if (s_draft_hist[prev] == tok) { seen = true; break; }
                                }
                            }
                            if (!seen) {
                                for (int bj = 0; bj < j; ++bj) {
                                    if (s_branch_hist[bj] == tok) { seen = true; break; }
                                }
                            }
                            if (seen) sc -= pres_pen;
                        }
                    }
                }
                if (lane < DF2_SEL_TOPK) s_sc[lane] = sc;
                __syncwarp();
                if (lane == 0) {
                    int ord0 = 0;
                    df2_build_stoch_q_row(s_sc, cfg, inv_temp, draft_temp_alpha, s_q, &ord0);
                    const float u = df2_rng_u01(seed ^ 0xD1F2A5B0ULL, 0x100ULL + (uint64_t)e);
                    float acc = 0.0f;
                    chosen_b = ord0;
                    for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                        if (s_q[c] <= 0.0f) continue;
                        chosen_b = c;
                        acc += s_q[c];
                        if (acc >= u) break;
                    }
                    const int32_t tok = cand_ids[lat * DF2_SEL_TOPK + chosen_b];
                    s_branch_hist[j] = tok;
                    out_chosen_idx[e] = chosen_b;
                    out_draft_toks[e] = tok;
                    out_verify_toks[1 + e] = tok;
                    out_conf[e] = s_q[chosen_b];
                }
                __syncwarp();
            }
            if (lane < DF2_SEL_TOPK) {
                out_q_rows[e * DF2_SEL_TOPK + lane] = s_q[lane];
            }
            prev_b = __shfl_sync(0xffffffffu, chosen_b, 0);
        }
        if (lane == 0) df2_write_tree_meta(out_tree_meta, chosen_f, chosen_T, chosen_gain);
        return;
    }

    if (lane == 0) df2_write_tree_meta(out_tree_meta, -1, DF2_GAMMA, 0.0f);
}

// ---- 11. Lossless Stochastic Speculative Rejection Verification ----
constexpr int VER_CTAS = 64;
constexpr int VER_PER_CTA = 16; // 8 warps * top-2 = 16 => 1024 pool candidates per row (matches q4_sample_logits!)
constexpr int VER_KMAX = 64;

static float* g_ver_pool_v = nullptr;   // [8, 1024]
static int32_t* g_ver_pool_i = nullptr; // [8, 1024]
static float* g_ver_p_probs = nullptr;  // [8, 64]
static int32_t* g_ver_p_ids = nullptr;  // [8, 64]
static int32_t* g_ver_p_cnt = nullptr;  // [8]

__global__ void __launch_bounds__(256)
df2_ver_stage1_k(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_toks,
    const SampleConfig* __restrict__ cfg,
    const TreeMeta* __restrict__ tree_meta,
    float* __restrict__ pool_v,
    int32_t* __restrict__ pool_i,
    int vocab
) {
    const int cta = blockIdx.x;
    const int b = blockIdx.y; // 0..n_draft
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float pres_pen = cfg->presence_penalty;
    const uint32_t* seen_bits = (pres_pen != 0.0f) ? cfg->seen_bits : nullptr;
    const uint32_t anc_mask = (tree_meta != nullptr) ? (uint32_t)tree_meta->attn_mask[b] : ((1u << (b + 1)) - 1u);

    const float* row = logits + (size_t)b * vocab;
    const int chunk = (((vocab + VER_CTAS - 1) / VER_CTAS) + 3) & ~3;
    const int lo = cta * chunk;
    const int hi = min(lo + chunk, vocab);

    float tv0 = -1e30f, tv1 = -1e30f;
    int ti0 = 0, ti1 = -1;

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
                if (!seen && b > 0) {
                    #pragma unroll
                    for (int e = 0; e < 7; ++e) {
                        if (((anc_mask >> (e + 1)) & 1u) && draft_toks[e] == idx) { seen = true; break; }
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
                if (!seen && b > 0) {
                    #pragma unroll
                    for (int e = 0; e < 7; ++e) {
                        if (((anc_mask >> (e + 1)) & 1u) && draft_toks[e] == j) { seen = true; break; }
                    }
                }
                if (seen) v -= pres_pen;
            }
            if (v > tv0) { tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = j; }
            else if (v > tv1) { tv1 = v; ti1 = j; }
        }
    }

    float bv = tv0;
    int bi = ti0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const size_t base = ((size_t)b * VER_CTAS + cta) * VER_PER_CTA;
    if (lane == 0) {
        pool_v[base + warp * 2] = bv;
        pool_i[base + warp * 2] = bi;
    }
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
df2_ver_stage2_probs_k(
    const float* __restrict__ pool_v,
    const int32_t* __restrict__ pool_i,
    const SampleConfig* __restrict__ cfg,
    float* __restrict__ p_probs,
    int32_t* __restrict__ p_ids,
    int32_t* __restrict__ p_cnt
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int POOL_N = VER_CTAS * VER_PER_CTA; // 1024

    const float inv_temp = cfg->inv_temp;
    const float top_p = cfg->top_p;
    const int top_k = cfg->top_k;
    const float min_p = cfg->min_p;
    const int eff_k = (top_k > 0 && top_k < VER_KMAX) ? top_k : VER_KMAX;

    __shared__ float pv[POOL_N];
    __shared__ int pi[POOL_N];
    const size_t base = (size_t)b * POOL_N;
    for (int i = tid; i < POOL_N; i += blockDim.x) {
        pv[i] = pool_v[base + i];
        pi[i] = pool_i[base + i];
    }
    __syncthreads();

    __shared__ float cand_v[VER_KMAX];
    __shared__ int cand_i[VER_KMAX];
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
        if (n_valid == 0 || sum <= 0.0f) {
            p_ids[b * VER_KMAX + 0] = 0;
            p_probs[b * VER_KMAX + 0] = 1.0f;
            p_cnt[b] = 1;
            return;
        }
        float cum = 0.0f, cut_sum = 0.0f;
        int cut_n = 0;
        for (int k = 0; k < n_valid; ++k) {
            cum += cand_v[k] / sum;
            cut_sum += cand_v[k];
            cut_n = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        const float inv_cut = 1.0f / cut_sum;
        for (int k = 0; k < cut_n; ++k) {
            p_ids[b * VER_KMAX + k] = cand_i[k];
            p_probs[b * VER_KMAX + k] = cand_v[k] * inv_cut;
        }
        p_cnt[b] = cut_n;
    }
}

__device__ __forceinline__ int32_t df2_sample_residual(
    const int32_t* pids,
    const float* ppr,
    int cnt,
    float p_scale,
    const int32_t* cids,
    const float* qrow,
    uint64_t seed,
    uint64_t salt
) {
    float res[VER_KMAX];
    float rsum = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const int32_t tok = pids[k];
        float qv = 0.0f;
        for (int c = 0; c < DF2_SEL_TOPK; ++c) {
            if (cids[c] == tok) { qv = qrow[c]; break; }
        }
        float rv = fmaxf(0.0f, p_scale * ppr[k] - qv);
        res[k] = rv;
        rsum += rv;
    }
    int32_t bonus = pids[0];
    if (rsum > 1e-12f) {
        const float u_res = df2_rng_u01(seed, salt) * rsum;
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            acc += res[k];
            if (acc >= u_res) { bonus = pids[k]; break; }
        }
    } else {
        const float u_res = df2_rng_u01(seed, salt);
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            acc += ppr[k];
            if (acc >= u_res) { bonus = pids[k]; break; }
        }
    }
    return bonus;
}

__global__ void __launch_bounds__(32)
df2_ver_reject_k(
    const float* __restrict__ p_probs,
    const int32_t* __restrict__ p_ids,
    const int32_t* __restrict__ p_cnt,
    const int32_t* __restrict__ draft_toks,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ q_rows,
    const int32_t* __restrict__ chosen_idx,
    const SampleConfig* __restrict__ cfg,
    const TreeMeta* __restrict__ tree_meta,
    int32_t stop_token_id,
    int n_draft,
    int use_block_verify,
    int32_t* __restrict__ out_result // [4]: [n_accept, bonus_tok, accepted_branch, branch_accept]
) {
    if (threadIdx.x != 0) return;
    const uint64_t seed = cfg->seed;

    const bool forked = (tree_meta != nullptr && tree_meta->fork_pos >= 0 &&
                         tree_meta->branch_len > 0 && n_draft == DF2_GAMMA);
    const int fork_pos = forked ? tree_meta->fork_pos : -1;
    const int trunk_n = forked ? tree_meta->trunk_len : n_draft;
    const int branch_len = forked ? tree_meta->branch_len : 0;
    const int b0 = trunk_n + 1;

    int tau = 0;
    float p_tau = 1.0f;

    if (use_block_verify) {
        // Lossless Block Verification (Sun et al., ICLR 2025 / arXiv:2403.10444, Algorithm 2) along trunk 0..trunk_n-1
        float p_cur = 1.0f;
        for (int i = 1; i <= trunk_n; ++i) {
            const int e = i - 1;
            const int32_t d_tok = draft_toks[e];
            const int cnt = p_cnt[e];
            const int32_t* pids = p_ids + e * VER_KMAX;
            const float* ppr = p_probs + e * VER_KMAX;

            float p_d = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                if (pids[k] == d_tok) { p_d = ppr[k]; break; }
            }
            const int cidx = chosen_idx[e];
            const float q_d = (cidx >= 0 && cidx < DF2_SEL_TOPK) ? q_rows[e * DF2_SEL_TOPK + cidx] : 1.0f;

            p_cur = (p_d > 0.0f && q_d > 0.0f) ? fminf(p_cur * (p_d / q_d), 1.0f) : 0.0f;
            if (p_cur <= 0.0f) break;

            float h_i = p_cur;
            if (i < trunk_n) {
                const int ncnt = p_cnt[i];
                const int32_t* npids = p_ids + i * VER_KMAX;
                const float* nppr = p_probs + i * VER_KMAX;
                const int32_t* ncids = cand_ids + i * DF2_SEL_TOPK;
                const float* nqrow = q_rows + i * DF2_SEL_TOPK;
                float z_i = 0.0f;
                for (int k = 0; k < ncnt; ++k) {
                    const int32_t tok = npids[k];
                    float qv = 0.0f;
                    for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                        if (ncids[c] == tok) { qv = nqrow[c]; break; }
                    }
                    z_i += fmaxf(0.0f, p_cur * nppr[k] - qv);
                }
                const float denom = z_i + (1.0f - p_cur);
                h_i = (denom > 0.0f) ? (z_i / denom) : 0.0f;
            }

            const float eta_i = df2_rng_u01(seed, 0xA000ULL + (uint64_t)e);
            if (eta_i < h_i) {
                tau = i;
                p_tau = p_cur;
            }
        }
    } else {
        // Legacy Token Verification (Leviathan et al., Algorithm 1) along trunk 0..trunk_n-1
        tau = trunk_n;
        for (int e = 0; e < trunk_n; ++e) {
            const int32_t d_tok = draft_toks[e];
            const int cnt = p_cnt[e];
            const int32_t* pids = p_ids + e * VER_KMAX;
            const float* ppr = p_probs + e * VER_KMAX;

            float p_d = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                if (pids[k] == d_tok) { p_d = ppr[k]; break; }
            }
            const int cidx = chosen_idx[e];
            const float q_d = (cidx >= 0 && cidx < DF2_SEL_TOPK) ? q_rows[e * DF2_SEL_TOPK + cidx] : 1.0f;

            const float u_acc = df2_rng_u01(seed, 0xA000ULL + (uint64_t)e);
            const bool accept = (p_d > 0.0f) && (p_d >= q_d || (u_acc * q_d < p_d));
            if (!accept) {
                tau = e;
                p_tau = 1.0f;
                break;
            }
        }
    }

    // Stop early if any accepted trunk draft token is a stop/EOS token
    for (int e = 0; e < tau; ++e) {
        const int32_t d_tok = draft_toks[e];
        if (d_tok == stop_token_id || d_tok == EOS_TOKEN || d_tok == IM_END_TOKEN) {
            out_result[0] = e + 1;
            out_result[1] = d_tok;
            out_result[2] = 0;
            out_result[3] = 0;
            return;
        }
    }

    if (tau < trunk_n) {
        const int cnt = p_cnt[tau];
        const int32_t* pids = p_ids + tau * VER_KMAX;
        const float* ppr = p_probs + tau * VER_KMAX;
        const int32_t* cids = cand_ids + tau * DF2_SEL_TOPK;
        const float* qrow = q_rows + tau * DF2_SEL_TOPK;
        float res[VER_KMAX];
        float rsum = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const int32_t tok = pids[k];
            float qv = 0.0f;
            for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                if (cids[c] == tok) { qv = qrow[c]; break; }
            }
            float rv = fmaxf(0.0f, p_tau * ppr[k] - qv);
            res[k] = rv;
            rsum += rv;
        }

        // Exact TVD=0 Traversal Verification (arXiv:2505.12398) at fork node `fork_pos`!
        if (forked && tau == fork_pos && rsum > 1e-12f) {
            float p_res[VER_KMAX];
            const float inv_rsum = 1.0f / rsum;
            for (int k = 0; k < cnt; ++k) p_res[k] = res[k] * inv_rsum;

            int tau_b = 0;
            float p_tau_b = 1.0f;
            if (use_block_verify) {
                float p_cur_b = 1.0f;
                for (int ib = 1; ib <= branch_len; ++ib) {
                    const int j = ib - 1;
                    const int eb = trunk_n + j;
                    const int32_t d_tok = draft_toks[eb];
                    const int bcnt = (j == 0) ? cnt : p_cnt[b0 + j - 1];
                    const int32_t* bpids = (j == 0) ? pids : (p_ids + (b0 + j - 1) * VER_KMAX);
                    const float* bppr = (j == 0) ? p_res : (p_probs + (b0 + j - 1) * VER_KMAX);

                    float p_d = 0.0f;
                    for (int k = 0; k < bcnt; ++k) {
                        if (bpids[k] == d_tok) { p_d = bppr[k]; break; }
                    }
                    const int cidx = chosen_idx[eb];
                    const float q_d = (cidx >= 0 && cidx < DF2_SEL_TOPK) ? q_rows[eb * DF2_SEL_TOPK + cidx] : 1.0f;

                    p_cur_b = (p_d > 0.0f && q_d > 0.0f) ? fminf(p_cur_b * (p_d / q_d), 1.0f) : 0.0f;
                    if (p_cur_b <= 0.0f) break;

                    float h_ib = p_cur_b;
                    if (ib < branch_len) {
                        const int next_row = b0 + j; // verify slot of branch token j
                        const int next_eb = trunk_n + ib;
                        const int next_lat = fork_pos + ib;
                        const int ncnt = p_cnt[next_row];
                        const int32_t* npids = p_ids + next_row * VER_KMAX;
                        const float* nppr = p_probs + next_row * VER_KMAX;
                        const int32_t* ncids = cand_ids + next_lat * DF2_SEL_TOPK;
                        const float* nqrow = q_rows + next_eb * DF2_SEL_TOPK;
                        float z_ib = 0.0f;
                        for (int k = 0; k < ncnt; ++k) {
                            const int32_t tok = npids[k];
                            float qv = 0.0f;
                            for (int c = 0; c < DF2_SEL_TOPK; ++c) {
                                if (ncids[c] == tok) { qv = nqrow[c]; break; }
                            }
                            z_ib += fmaxf(0.0f, p_cur_b * nppr[k] - qv);
                        }
                        const float denom = z_ib + (1.0f - p_cur_b);
                        h_ib = (denom > 0.0f) ? (z_ib / denom) : 0.0f;
                    }

                    const float eta_ib = df2_rng_u01(seed, 0xD000ULL + (uint64_t)j);
                    if (eta_ib < h_ib) {
                        tau_b = ib;
                        p_tau_b = p_cur_b;
                    }
                }
            } else {
                tau_b = branch_len;
                for (int j = 0; j < branch_len; ++j) {
                    const int eb = trunk_n + j;
                    const int32_t d_tok = draft_toks[eb];
                    const int bcnt = (j == 0) ? cnt : p_cnt[b0 + j - 1];
                    const int32_t* bpids = (j == 0) ? pids : (p_ids + (b0 + j - 1) * VER_KMAX);
                    const float* bppr = (j == 0) ? p_res : (p_probs + (b0 + j - 1) * VER_KMAX);
                    float p_d = 0.0f;
                    for (int k = 0; k < bcnt; ++k) {
                        if (bpids[k] == d_tok) { p_d = bppr[k]; break; }
                    }
                    const int cidx = chosen_idx[eb];
                    const float q_d = (cidx >= 0 && cidx < DF2_SEL_TOPK) ? q_rows[eb * DF2_SEL_TOPK + cidx] : 1.0f;
                    const float u_acc = df2_rng_u01(seed, 0xD000ULL + (uint64_t)j);
                    const bool accept = (p_d > 0.0f) && (p_d >= q_d || (u_acc * q_d < p_d));
                    if (!accept) {
                        tau_b = j;
                        p_tau_b = 1.0f;
                        break;
                    }
                }
            }

            if (tau_b == 0) {
                // Both trunk & branch children rejected at fork_pos: exact 2nd residual norm(max(0, p_res - q_2))!
                const int32_t bonus = df2_sample_residual(
                    pids, p_res, cnt, 1.0f,
                    cand_ids + fork_pos * DF2_SEL_TOPK,
                    q_rows + trunk_n * DF2_SEL_TOPK,
                    seed, 0xE000ULL
                );
                out_result[0] = fork_pos;
                out_result[1] = bonus;
                out_result[2] = 0;
                out_result[3] = 0;
                return;
            }

            // Stop early if any accepted branch token is a stop/EOS token
            for (int j = 0; j < tau_b; ++j) {
                const int32_t d_tok = draft_toks[trunk_n + j];
                if (d_tok == stop_token_id || d_tok == EOS_TOKEN || d_tok == IM_END_TOKEN) {
                    out_result[0] = fork_pos + j + 1;
                    out_result[1] = d_tok;
                    out_result[2] = 1;
                    out_result[3] = j + 1;
                    return;
                }
            }

            if (tau_b < branch_len) {
                const int row = b0 + tau_b - 1;
                const int32_t bonus = df2_sample_residual(
                    p_ids + row * VER_KMAX,
                    p_probs + row * VER_KMAX,
                    p_cnt[row],
                    p_tau_b,
                    cand_ids + (fork_pos + tau_b) * DF2_SEL_TOPK,
                    q_rows + (trunk_n + tau_b) * DF2_SEL_TOPK,
                    seed, 0xE000ULL + (uint64_t)tau_b
                );
                out_result[0] = fork_pos + tau_b;
                out_result[1] = bonus;
                out_result[2] = 1;
                out_result[3] = tau_b;
                return;
            }

            // Full alternate branch accepted! Sample bonus token from final branch slot (b0 + branch_len - 1)!
            const int last_row = b0 + branch_len - 1;
            const int lcnt = p_cnt[last_row];
            const int32_t* lpids = p_ids + last_row * VER_KMAX;
            const float* lppr = p_probs + last_row * VER_KMAX;
            const float u_bon = df2_rng_u01(seed, 0xF000ULL + (uint64_t)branch_len);
            float acc = 0.0f;
            int32_t bonus = lpids[0];
            for (int k = 0; k < lcnt; ++k) {
                acc += lppr[k];
                if (acc >= u_bon) { bonus = lpids[k]; break; }
            }
            out_result[0] = fork_pos + branch_len;
            out_result[1] = bonus;
            out_result[2] = 1;
            out_result[3] = branch_len;
            return;
        }

        // Standard trunk rejection (not at fork_pos, or straight chain)
        int32_t bonus = pids[0];
        if (rsum > 1e-12f) {
            const float u_res = df2_rng_u01(seed, 0xB000ULL + (uint64_t)tau) * rsum;
            float acc = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                acc += res[k];
                if (acc >= u_res) { bonus = pids[k]; break; }
            }
        } else {
            const float u_res = df2_rng_u01(seed, 0xB000ULL + (uint64_t)tau);
            float acc = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                acc += ppr[k];
                if (acc >= u_res) { bonus = pids[k]; break; }
            }
        }
        out_result[0] = tau;
        out_result[1] = bonus;
        out_result[2] = 0;
        out_result[3] = 0;
        return;
    }

    // All trunk_n accepted! Sample bonus token from slot trunk_n!
    const int cnt = p_cnt[trunk_n];
    const int32_t* pids = p_ids + trunk_n * VER_KMAX;
    const float* ppr = p_probs + trunk_n * VER_KMAX;
    const float u_bon = df2_rng_u01(seed, 0xC000ULL + (uint64_t)trunk_n);
    float acc = 0.0f;
    int32_t bonus = pids[0];
    for (int k = 0; k < cnt; ++k) {
        acc += ppr[k];
        if (acc >= u_bon) { bonus = pids[k]; break; }
    }
    out_result[0] = trunk_n;
    out_result[1] = bonus;
    out_result[2] = 0;
    out_result[3] = 0;
}

} // namespace
} // namespace qwen4

extern "C" {

void q4_dflash2_capture_tap(
    const void* src_x_f16, void* dst_taps_f16,
    int B, int start_row, int dst_row_off, int tap_idx, void* stream
) {
    const int count = B - start_row;
    if (count <= 0) return;
    qwen4::df2_capture_tap_k<<<count, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __half*>(src_x_f16),
        reinterpret_cast<__half*>(dst_taps_f16),
        count, start_row, dst_row_off, tap_idx
    );
}

void q4_dflash2_rmsnorm_f32_to_f16(
    const float* x_f32, const void* w_bf16, void* y_f16, int B, void* stream
) {
    if (B <= 0) return;
    qwen4::df2_rmsnorm_f32_to_f16_k<<<B, 256, 0, (cudaStream_t)stream>>>(
        x_f32, reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__half*>(y_f16), B
    );
}

void q4_dflash2_embed_block(
    const void* embed_bf16, const int32_t* anchor_tok_dev, int32_t mask_token_id,
    const void* input_ln0_bf16, float* residual_f32, void* x_f16, void* stream
) {
    qwen4::df2_embed_block_k<<<qwen4::DF2_BLOCK, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(embed_bf16),
        anchor_tok_dev, mask_token_id,
        reinterpret_cast<const __nv_bfloat16*>(input_ln0_bf16),
        residual_f32, reinterpret_cast<__half*>(x_f16)
    );
}

void q4_dflash2_conv_prepare(
    const float* coeffs_f32, const void* x_f16, const void* base_bf16,
    void* y_f16, float* d1_out_f32, void* stream
) {
    qwen4::df2_conv_prepare_k<<<qwen4::DF2_BLOCK, 256, 0, (cudaStream_t)stream>>>(
        coeffs_f32, reinterpret_cast<const __half*>(x_f16),
        reinterpret_cast<const __nv_bfloat16*>(base_bf16),
        reinterpret_cast<__half*>(y_f16), d1_out_f32
    );
}

void q4_dflash2_conv_finish_add_rmsnorm(
    const float* x_f32, const float* d1_f32, const void* base_bf16,
    float* residual_inout_f32, const void* norm_w_bf16, void* y_f16, void* stream
) {
    qwen4::df2_conv_finish_add_rmsnorm_k<<<qwen4::DF2_BLOCK, 256, 0, (cudaStream_t)stream>>>(
        x_f32, d1_f32, reinterpret_cast<const __nv_bfloat16*>(base_bf16),
        residual_inout_f32, reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<__half*>(y_f16)
    );
}

void q4_dflash2_kv_store(
    const float* k_f32, const float* v_f32, const void* k_norm_bf16,
    void* k_ring_bf16, void* v_ring_bf16,
    const int32_t* pos_dev, int start_pos_host, int N, void* stream
) {
    if (N <= 0) return;
    dim3 grid(N, qwen4::DF2_KV_HEADS);
    qwen4::df2_kv_store_k<<<grid, 128, 0, (cudaStream_t)stream>>>(
        k_f32, v_f32, reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(v_ring_bf16),
        pos_dev, start_pos_host, N
    );
}

void q4_dflash2_gqa_attn(
    float* q_inout_f32, float* k_draft_inout_f32, const float* v_draft_f32,
    const void* q_norm_bf16, const void* k_norm_bf16,
    const void* k_ring_bf16, const void* v_ring_bf16,
    const int32_t* ctx_len_dev, void* out_f16, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g_prep(qwen4::DF2_BLOCK, qwen4::DF2_Q_HEADS + qwen4::DF2_KV_HEADS);
    qwen4::df2_draft_qk_prep_k<<<g_prep, 128, 0, s>>>(
        q_inout_f32, k_draft_inout_f32,
        reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        ctx_len_dev
    );
    dim3 g_attn(qwen4::DF2_KV_HEADS, qwen4::DF2_BLOCK);
    qwen4::df2_swa_gqa_attn_k<<<g_attn, 256, 0, s>>>(
        q_inout_f32, k_draft_inout_f32, v_draft_f32,
        reinterpret_cast<const __nv_bfloat16*>(k_ring_bf16),
        reinterpret_cast<const __nv_bfloat16*>(v_ring_bf16),
        ctx_len_dev, reinterpret_cast<__half*>(out_f16)
    );
}

void q4_dflash2_swiglu(
    const float* gate_f32, const float* up_f32, void* out_f16, void* stream
) {
    const int total = qwen4::DF2_BLOCK * qwen4::DF2_INTER;
    const int n4 = total / 4;
    qwen4::df2_swiglu_k<<<(n4 + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        gate_f32, up_f32, reinterpret_cast<__half*>(out_f16), total
    );
}

void q4_dflash2_topk16(
    const float* logits_f32, float* pool_v_scratch, int32_t* pool_i_scratch,
    int32_t* cand_ids_out, float* unary_logits_out, int vocab_size, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g1(qwen4::TOPK_CTAS, qwen4::DF2_GAMMA);
    if (vocab_size <= qwen4::TOPK_CTAS * 256 * 3) {
        qwen4::df2_topk16_stage1_k<3><<<g1, 256, 0, s>>>(
            logits_f32, pool_v_scratch, pool_i_scratch, vocab_size
        );
    } else if (vocab_size <= qwen4::TOPK_CTAS * 256 * 4) {
        qwen4::df2_topk16_stage1_k<4><<<g1, 256, 0, s>>>(
            logits_f32, pool_v_scratch, pool_i_scratch, vocab_size
        );
    } else {
        qwen4::df2_topk16_stage1_k<8><<<g1, 256, 0, s>>>(
            logits_f32, pool_v_scratch, pool_i_scratch, vocab_size
        );
    }
    qwen4::df2_topk16_stage2_k<<<qwen4::DF2_GAMMA, 256, 0, s>>>(
        pool_v_scratch, pool_i_scratch, cand_ids_out, unary_logits_out
    );
}

void q4_dflash2_select_path(
    const float* h_proj_f32, const int32_t* cand_ids, const float* unary_logits,
    const int32_t* anchor_tok_dev, const void* pred_cb_bf16, const void* succ_cb_bf16,
    float* scores_scratch, const qwen4::SampleConfig* cfg_dev, float draft_temp_alpha,
    int tree_enable, float tree_margin,
    int32_t* out_draft_toks, int32_t* out_verify_toks,
    float* out_q_rows, int32_t* out_chosen_idx, float* out_conf,
    qwen4::TreeMeta* out_tree_meta, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    qwen4::df2_score_lattice_k<<<qwen4::DF2_GAMMA, 256, 0, s>>>(
        h_proj_f32, cand_ids, unary_logits, anchor_tok_dev,
        reinterpret_cast<const __nv_bfloat16*>(pred_cb_bf16),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb_bf16),
        scores_scratch
    );
    qwen4::df2_walk_path_k<<<1, 32, 0, s>>>(
        scores_scratch, cand_ids, anchor_tok_dev, cfg_dev, draft_temp_alpha,
        tree_enable, tree_margin,
        out_draft_toks, out_verify_toks, out_q_rows, out_chosen_idx, out_conf, out_tree_meta
    );
}

void q4_dflash2_verify_stochastic(
    const float* target_logits, const int32_t* draft_toks,
    const int32_t* cand_ids, const float* q_rows, const int32_t* chosen_idx,
    const qwen4::SampleConfig* cfg_dev, const qwen4::TreeMeta* tree_meta_dev,
    int32_t stop_token_id, int n_draft, int vocab_size, int32_t* out_result, void* stream
) {
    if (n_draft <= 0 || n_draft > 7) {
        fprintf(stderr, "[df2] q4_dflash2_verify_stochastic: n_draft=%d out of range [1, 7]\n", n_draft);
        return;
    }
    cudaStream_t s = (cudaStream_t)stream;
    if (!qwen4::g_ver_pool_v) {
        size_t np = (size_t)8 * qwen4::VER_CTAS * qwen4::VER_PER_CTA;
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_ver_pool_v, np * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_ver_pool_i, np * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_ver_p_probs, 8 * qwen4::VER_KMAX * sizeof(float)));
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_ver_p_ids, 8 * qwen4::VER_KMAX * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMalloc(&qwen4::g_ver_p_cnt, 8 * sizeof(int32_t)));
    }
    const int B_ver = n_draft + 1;
    dim3 g1(qwen4::VER_CTAS, B_ver);
    qwen4::df2_ver_stage1_k<<<g1, 256, 0, s>>>(
        target_logits, draft_toks, cfg_dev, tree_meta_dev, qwen4::g_ver_pool_v, qwen4::g_ver_pool_i, vocab_size
    );
    qwen4::df2_ver_stage2_probs_k<<<B_ver, 256, 0, s>>>(
        qwen4::g_ver_pool_v, qwen4::g_ver_pool_i, cfg_dev,
        qwen4::g_ver_p_probs, qwen4::g_ver_p_ids, qwen4::g_ver_p_cnt
    );
    static int use_block_verify = -1;
    if (use_block_verify < 0) {
        const char* env = std::getenv("SQUID_DFLASH2_TOKEN_VERIFY");
        use_block_verify = (env && env[0] == '1') ? 0 : 1;
    }
    qwen4::df2_ver_reject_k<<<1, 32, 0, s>>>(
        qwen4::g_ver_p_probs, qwen4::g_ver_p_ids, qwen4::g_ver_p_cnt,
        draft_toks, cand_ids, q_rows, chosen_idx, cfg_dev, tree_meta_dev,
        stop_token_id, n_draft, use_block_verify, out_result
    );
}

} // extern "C"
