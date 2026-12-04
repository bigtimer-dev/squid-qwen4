// Qwen4-35B-A3B Vision Encoder (qwen4_moe_vision / unmodified Qwen3-VL ViT):
//   - 27-layer ViT: hidden=1152, 16 heads x head_dim=72, intermediate=4304 (gelu_pytorch_tanh), LayerNorm eps=1e-6
//   - Conv3D(3, 1152, k=(2,16,16), s=(2,16,16)) pre-summed over kt=2 for still images -> [1152, 768] + bias
//   - Learned 48x48 (2304) position grid bilinearly interpolated with align_corners=True
//   - 2D Vision RoPE (half-split rotate_half over head_dim=72: 18 y-freqs + 18 x-freqs, theta=10000)
//   - Patches ordered in 2x2 spatial-merge block order (ty, tx, dy, dx) so final merger is zero-copy reshape:
//     LayerNorm(1152) -> reshape [T, 4608] -> Linear(4608,4608) + GELU_erf -> Linear(4608,2048) -> [T, 2048] FP32
//
// Runs inside the engine's prefill scratch workspace (ZERO permanent VRAM overhead!).
// Weights stay in pinned host RAM (~855 MiB, loaded lazily on first image) and stream 1 layer ahead over PCIe.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace qwen4 {
void* get_cublas_handle_for_stream(cudaStream_t stream);
}

namespace {

constexpr int VD = 1152;
constexpr int VHEADS = 16;
constexpr int VHD = 72;
constexpr int VFF = 4304;
constexpr int VLAYERS = 27;
constexpr int VPATCH = 16;
constexpr int VPATCH_IN = 3 * VPATCH * VPATCH; // 768 (temporal kt=2 pre-summed!)
constexpr int VGRID = 48;                      // 48 * 48 = 2304
constexpr int VMERGED = 4 * VD;                // 4608
constexpr int VOUT = 2048;                     // Qwen4 text hidden_dim
constexpr float VLN_EPS = 1e-6f;
constexpr float VATTN_SCALE = 0.11785113019775793f; // 1 / sqrt(72)

constexpr uint64_t align256(uint64_t x) { return (x + 255) & ~uint64_t(255); }

// Host block layouts (bytes). Must match src/qwen4/vision.zig (checked at load time).
constexpr uint64_t L_QKV_W = 0;
constexpr uint64_t L_O_W   = L_QKV_W + uint64_t(3 * VD) * VD * 2;
constexpr uint64_t L_FC1_W = L_O_W   + uint64_t(VD) * VD * 2;
constexpr uint64_t L_FC2_W = L_FC1_W + uint64_t(VFF) * VD * 2;
constexpr uint64_t L_VEC   = L_FC2_W + uint64_t(VD) * VFF * 2; // fp32 vectors follow (8-byte aligned)

constexpr int LV_LN1_W = 0;
constexpr int LV_LN1_B = 1 * VD;
constexpr int LV_LN2_W = 2 * VD;
constexpr int LV_LN2_B = 3 * VD;
constexpr int LV_QKV_B = 4 * VD;
constexpr int LV_O_B   = 7 * VD;
constexpr int LV_FC1_B = 8 * VD;
constexpr int LV_FC2_B = 8 * VD + VFF;
constexpr int LV_COUNT = 9 * VD + VFF; // 14,672 floats
constexpr uint64_t LAYER_BYTES = L_VEC + uint64_t(LV_COUNT) * 4;

constexpr uint64_t G_PATCH_W = 0;                                         // fp16 [1152, 768]
constexpr uint64_t G_PATCH_B = G_PATCH_W + uint64_t(VD) * VPATCH_IN * 2;  // fp32 [1152]
constexpr uint64_t G_POS     = G_PATCH_B + uint64_t(VD) * 4;              // fp32 [2304, 1152]
constexpr uint64_t GLOB_BYTES = G_POS + uint64_t(VGRID * VGRID) * VD * 4;

constexpr uint64_t P_FC1_W = 0;                                           // fp16 [4608, 4608]
constexpr uint64_t P_FC2_W = P_FC1_W + uint64_t(VMERGED) * VMERGED * 2;   // fp16 [2048, 4608]
constexpr uint64_t P_VEC   = P_FC2_W + uint64_t(VOUT) * VMERGED * 2;      // fp32 vectors
constexpr int PV_LN_W  = 0;
constexpr int PV_LN_B  = VD;
constexpr int PV_FC1_B = 2 * VD;
constexpr int PV_FC2_B = 2 * VD + VMERGED;
constexpr int PV_COUNT = 2 * VD + VMERGED + VOUT; // 8,960 floats
constexpr uint64_t PROJ_BYTES = P_VEC + uint64_t(PV_COUNT) * 4;

constexpr uint64_t SLOT_BYTES = align256(LAYER_BYTES > (PROJ_BYTES + 1) / 2 ? LAYER_BYTES : (PROJ_BYTES + 1) / 2);
constexpr uint64_t ROPE_FLOATS_MAX = 4 * 18 * 1024; // cos/sin for h and w, up to 1024 patches/side

struct Scratch {
    uint8_t* slot[2];
    uint8_t* glob;
    float* rope;
    float* x;       // [P, 1152] residual stream
    __half* h16;    // [P, 1152] LN out; at merger also [T, 4608] merged tokens!
    __half* a16;    // [P, 1152] attention out
    float* qkv;     // [P, 3456]; at merger also [T, 2048] output embeddings
    float* y;       // [P, 1152] projection out
    float* fc32;    // [P, 4304]; first holds fp16 patches [P, 768]; at merger [T, 4608]
    __half* fc16;   // [P, 4304]; at merger [T, 4608]
    uint64_t total;
};

Scratch layout(uint8_t* base, int P) {
    Scratch s{};
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += align256(bytes);
        return p;
    };
    s.slot[0] = take(SLOT_BYTES);
    s.slot[1] = take(SLOT_BYTES);
    s.glob    = take(GLOB_BYTES);
    s.rope    = reinterpret_cast<float*>(take(ROPE_FLOATS_MAX * 4));
    s.x       = reinterpret_cast<float*>(take(uint64_t(P) * VD * 4));
    s.h16     = reinterpret_cast<__half*>(take(uint64_t(P) * VD * 2));
    s.a16     = reinterpret_cast<__half*>(take(uint64_t(P) * VD * 2));
    s.qkv     = reinterpret_cast<float*>(take(uint64_t(P) * 3 * VD * 4));
    s.y       = reinterpret_cast<float*>(take(uint64_t(P) * VD * 4));
    s.fc32    = reinterpret_cast<float*>(take(uint64_t(P) * VFF * 4));
    s.fc16    = reinterpret_cast<__half*>(take(uint64_t(P) * VFF * 2));
    s.total   = off;
    return s;
}

// Block sum over 288 threads (9 warps).
__device__ __forceinline__ float block_sum_288(float v, float* red) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = (l < 9) ? red[l] : 0.0f;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (threadIdx.x == 0) red[0] = t;
    __syncthreads();
    return red[0];
}

// LayerNorm over VD=1152: one row per block, 288 threads x float4 = 1152 elements.
template <typename OutT>
__global__ void __launch_bounds__(288) v_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    OutT* __restrict__ out
) {
    __shared__ float red[9];
    const size_t r = blockIdx.x;
    const int t = threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(x + r * VD)[t];
    const float mean = block_sum_288(v.x + v.y + v.z + v.w, red) * (1.0f / float(VD));
    const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
    const float var = block_sum_288(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, red) * (1.0f / float(VD));
    const float rs = rsqrtf(var + VLN_EPS);
    const float4 ww = reinterpret_cast<const float4*>(w)[t];
    const float4 bb = reinterpret_cast<const float4*>(b)[t];
    const float o0 = d0 * rs * ww.x + bb.x;
    const float o1 = d1 * rs * ww.y + bb.y;
    const float o2 = d2 * rs * ww.z + bb.z;
    const float o3 = d3 * rs * ww.w + bb.w;
    if constexpr (sizeof(OutT) == 4) {
        reinterpret_cast<float4*>(out + r * VD)[t] = make_float4(o0, o1, o2, o3);
    } else {
        __half2* o = reinterpret_cast<__half2*>(out + r * VD) + 2 * t;
        o[0] = __floats2half2_rn(o0, o1);
        o[1] = __floats2half2_rn(o2, o3);
    }
}

// Add patch_bias + bilinearly interpolated (align_corners=True) 48x48 pos_embed to patch rows [P, 1152].
// Patches are in 2x2 spatial-merge block order: blk=r>>2, q=r&3, ty=blk/mw, tx=blk%mw, py=2*ty+(q>>1), px=2*tx+(q&1).
__global__ void __launch_bounds__(288) v_embed_kernel(
    float* __restrict__ x,
    const float* __restrict__ patch_bias,
    const float* __restrict__ pos,
    int gw,
    int gh
) {
    const int r = blockIdx.x;
    const int mw = gw >> 1;
    const int blk = r >> 2;
    const int q = r & 3;
    const int py = (blk / mw) * 2 + (q >> 1);
    const int px = (blk % mw) * 2 + (q & 1);
    float* xr = x + size_t(r) * VD;
    const int t = threadIdx.x;

    if (gw == VGRID && gh == VGRID) {
        const float4* pr = reinterpret_cast<const float4*>(pos + size_t(py * VGRID + px) * VD);
        const float4* pb = reinterpret_cast<const float4*>(patch_bias);
        float4* xo = reinterpret_cast<float4*>(xr);
        float4 v = xo[t];
        float4 b = pb[t];
        float4 p = pr[t];
        xo[t] = make_float4(v.x + b.x + p.x, v.y + b.y + p.y, v.z + b.z + p.z, v.w + b.w + p.w);
        return;
    }

    const float fx = (gw > 1) ? (float(px) * float(VGRID - 1) / float(gw - 1)) : 0.0f;
    const float fy = (gh > 1) ? (float(py) * float(VGRID - 1) / float(gh - 1)) : 0.0f;
    int x0 = int(floorf(fx));
    int y0 = int(floorf(fy));
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x0 > VGRID - 1) x0 = VGRID - 1;
    if (y0 > VGRID - 1) y0 = VGRID - 1;
    const int x1 = min(x0 + 1, VGRID - 1);
    const int y1 = min(y0 + 1, VGRID - 1);
    const float dx = fminf(fmaxf(fx - float(x0), 0.0f), 1.0f);
    const float dy = fminf(fmaxf(fy - float(y0), 0.0f), 1.0f);
    const float w00 = (1.0f - dx) * (1.0f - dy);
    const float w01 = dx * (1.0f - dy);
    const float w10 = (1.0f - dx) * dy;
    const float w11 = dx * dy;

    const float4 a00 = reinterpret_cast<const float4*>(pos + size_t(y0 * VGRID + x0) * VD)[t];
    const float4 a01 = reinterpret_cast<const float4*>(pos + size_t(y0 * VGRID + x1) * VD)[t];
    const float4 a10 = reinterpret_cast<const float4*>(pos + size_t(y1 * VGRID + x0) * VD)[t];
    const float4 a11 = reinterpret_cast<const float4*>(pos + size_t(y1 * VGRID + x1) * VD)[t];
    const float4 pb  = reinterpret_cast<const float4*>(patch_bias)[t];
    float4* xo = reinterpret_cast<float4*>(xr);
    float4 v = xo[t];
    xo[t] = make_float4(
        v.x + pb.x + a00.x * w00 + a01.x * w01 + a10.x * w10 + a11.x * w11,
        v.y + pb.y + a00.y * w00 + a01.y * w01 + a10.y * w10 + a11.y * w11,
        v.z + pb.z + a00.z * w00 + a01.z * w01 + a10.z * w10 + a11.z * w11,
        v.w + pb.w + a00.w * w00 + a01.w * w01 + a10.w * w10 + a11.w * w11
    );
}

// qkv [P, 3*1152] += bias; apply Qwen3-VL / Qwen4 2D Vision RoPE to Q and K:
// half-split rotate_half over VHD=72 (pairs (k, k+36) for k in 0..35):
//   k in  0..17 -> row (py) angle with 18 frequencies
//   k in 18..35 -> col (px) angle with 18 frequencies
// rope layout: [cos_h (gh*18) | sin_h (gh*18) | cos_w (gw*18) | sin_w (gw*18)]
__global__ void __launch_bounds__(288) v_qkv_rope_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ bias,
    const float* __restrict__ rope,
    int gw,
    int gh
) {
    const int r = blockIdx.x;
    const int mw = gw >> 1;
    const int blk = r >> 2;
    const int q = r & 3;
    const int py = (blk / mw) * 2 + (q >> 1);
    const int px = (blk % mw) * 2 + (q & 1);

    const float* ch = rope;
    const float* sh = ch + gh * 18;
    const float* cw = sh + gh * 18;
    const float* sw = cw + gw * 18;

    float* row = qkv + size_t(r) * 3 * VD;
    // 16 heads * 36 pairs * 2 (Q & K) = 1152 pairs = 4 pairs per thread (288 threads)
    for (int pi = threadIdx.x; pi < 1152; pi += 288) {
        const int base = (pi < 576) ? 0 : VD;
        const int pp = (pi < 576) ? pi : (pi - 576);
        const int head = pp / 36;
        const int k = pp - head * 36;
        const int dim0 = head * VHD + k;
        const int dim1 = dim0 + 36;
        const float c = (k < 18) ? ch[py * 18 + k] : cw[px * 18 + (k - 18)];
        const float s = (k < 18) ? sh[py * 18 + k] : sw[px * 18 + (k - 18)];
        const float x0 = row[base + dim0] + bias[base + dim0];
        const float x1 = row[base + dim1] + bias[base + dim1];
        row[base + dim0] = x0 * c - x1 * s;
        row[base + dim1] = x0 * s + x1 * c;
    }
    for (int d = threadIdx.x; d < VD; d += 288) {
        row[2 * VD + d] += bias[2 * VD + d];
    }
}

// Full bidirectional self-attention, FP32 online softmax, VHD = 72 (18 float4s).
// 64 queries x 1 head per block; K/V tiles of 32 keys staged in shared memory.
constexpr int ATT_BQ = 64;
constexpr int ATT_BK = 32;
__global__ void __launch_bounds__(ATT_BQ) v_attn_kernel(
    const float* __restrict__ qkv,
    __half* __restrict__ out,
    int n
) {
    __shared__ __align__(16) float Ks[ATT_BK][VHD];
    __shared__ __align__(16) float Vs[ATT_BK][VHD];
    const int h = blockIdx.y;
    const int t = threadIdx.x;
    const int qi = blockIdx.x * ATT_BQ + t;
    const bool valid = qi < n;

    float q[VHD], acc[VHD];
    if (valid) {
        const float4* qp = reinterpret_cast<const float4*>(qkv + size_t(qi) * 3 * VD + h * VHD);
        #pragma unroll
        for (int i = 0; i < VHD / 4; ++i) {
            const float4 v = qp[i];
            q[4 * i + 0] = v.x * VATTN_SCALE;
            q[4 * i + 1] = v.y * VATTN_SCALE;
            q[4 * i + 2] = v.z * VATTN_SCALE;
            q[4 * i + 3] = v.w * VATTN_SCALE;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < VHD; ++i) q[i] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < VHD; ++i) acc[i] = 0.0f;

    float m = -1e30f, l = 0.0f;
    for (int k0 = 0; k0 < n; k0 += ATT_BK) {
        __syncthreads();
        // ATT_BK * (VHD/4) = 32 * 18 = 576 = 9 * 64 exact loads!
        for (int idx = t; idx < ATT_BK * (VHD / 4); idx += ATT_BQ) {
            const int rr = idx / (VHD / 4);
            const int c  = idx - rr * (VHD / 4);
            const int kr = k0 + rr;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = kv;
            if (kr < n) {
                const float* base = qkv + size_t(kr) * 3 * VD + h * VHD + c * 4;
                kv = *reinterpret_cast<const float4*>(base + VD);
                vv = *reinterpret_cast<const float4*>(base + 2 * VD);
            }
            *reinterpret_cast<float4*>(&Ks[rr][c * 4]) = kv;
            *reinterpret_cast<float4*>(&Vs[rr][c * 4]) = vv;
        }
        __syncthreads();
        const int kmax = min(ATT_BK, n - k0);
        #pragma unroll 1
        for (int j0 = 0; j0 < kmax; j0 += 16) {
            float s[16];
            float mx = m;
            #pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const float4* kr = reinterpret_cast<const float4*>(Ks[j0 + jj]);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                #pragma unroll
                for (int i = 0; i < VHD / 4; ++i) {
                    const float4 kv = kr[i];
                    a0 = fmaf(q[4 * i + 0], kv.x, a0);
                    a1 = fmaf(q[4 * i + 1], kv.y, a1);
                    a2 = fmaf(q[4 * i + 2], kv.z, a2);
                    a3 = fmaf(q[4 * i + 3], kv.w, a3);
                }
                s[jj] = (j0 + jj < kmax) ? ((a0 + a1) + (a2 + a3)) : -1e30f;
                mx = fmaxf(mx, s[jj]);
            }
            const float corr = __expf(m - mx);
            l *= corr;
            #pragma unroll
            for (int i = 0; i < VHD; ++i) acc[i] *= corr;
            #pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                const float p = (j0 + jj < kmax) ? __expf(s[jj] - mx) : 0.0f;
                l += p;
                const float4* vr = reinterpret_cast<const float4*>(Vs[j0 + jj]);
                #pragma unroll
                for (int i = 0; i < VHD / 4; ++i) {
                    const float4 vv = vr[i];
                    acc[4 * i + 0] = fmaf(p, vv.x, acc[4 * i + 0]);
                    acc[4 * i + 1] = fmaf(p, vv.y, acc[4 * i + 1]);
                    acc[4 * i + 2] = fmaf(p, vv.z, acc[4 * i + 2]);
                    acc[4 * i + 3] = fmaf(p, vv.w, acc[4 * i + 3]);
                }
            }
            m = mx;
        }
    }
    if (valid) {
        const float inv = 1.0f / l;
        __half2* o = reinterpret_cast<__half2*>(out + size_t(qi) * VD + h * VHD);
        #pragma unroll
        for (int i = 0; i < VHD / 2; ++i) {
            o[i] = __floats2half2_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv);
        }
    }
}

// x += y + bias (no LayerScale in Qwen4 ViT)
__global__ void v_resid_bias_kernel(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ bias,
    size_t count
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] += y[i] + bias[i % VD];
}

// out = gelu_pytorch_tanh(in + bias) as fp16 (used in ViT block MLPs)
__global__ void v_gelu_tanh_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    size_t count,
    int cols
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = in[i] + (bias ? bias[i % cols] : 0.0f);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = __float2half_rn(0.5f * v * (1.0f + tanhf(inner)));
}

// out = GELU_erf(in + bias) as fp16 (used in Qwen3-VL / Qwen4 PatchMerger nn.GELU())
__global__ void v_gelu_erf_kernel(
    const float* __restrict__ in,
    const float* __restrict__ bias,
    __half* __restrict__ out,
    size_t count,
    int cols
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = in[i] + (bias ? bias[i % cols] : 0.0f);
    out[i] = __float2half_rn(0.5f * v * (1.0f + erff(v * 0.70710678118654752f)));
}

// out[i] += bias[i % cols] (in-place fp32)
__global__ void v_add_bias_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ bias,
    size_t count,
    int cols
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] += bias[i % cols];
}

cublasStatus_t vgemm(cublasHandle_t h, const void* W, const __half* X, float* Y, int out, int n, int in, int ldy) {
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        out, n, in,
        &alpha,
        W, CUDA_R_16F, in,
        X, CUDA_R_16F, in,
        &beta,
        Y, CUDA_R_32F, ldy,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[vision] cublasGemmEx failed: %d (out=%d n=%d in=%d)\n", int(st), out, n, in);
    }
    return st;
}

inline unsigned blocks_for(size_t count, int bs) { return unsigned((count + bs - 1) / bs); }

cudaStream_t g_copy = nullptr;
cudaEvent_t g_start = nullptr, g_up[2] = {nullptr, nullptr}, g_free[2] = {nullptr, nullptr};

} // namespace

extern "C" {

struct Q4VisionArgs {
    const void* glob;     // pinned host, GLOB_BYTES
    const void* layers;   // pinned host, 27 x LAYER_BYTES
    const void* proj;     // pinned host, PROJ_BYTES
    const void* patches;  // pinned host fp16 [gw*gh, 768] in 2x2 block order
    const float* rope;    // pinned host fp32 [ch | sh | cw | sw], gh*18 and gw*18 each
    float* out;           // pinned host fp32 [tokens, 2048]
    float* dbg;           // optional pinned host fp32: embed [P,1152] | layer0 [P,1152] | enc_out [P,1152]
    void* scratch;
    uint64_t scratch_bytes;
    int32_t gw, gh;       // patch grid, both even
};

uint64_t q4_vision_layer_bytes(void) { return LAYER_BYTES; }
uint64_t q4_vision_glob_bytes(void)  { return GLOB_BYTES; }
uint64_t q4_vision_proj_bytes(void)  { return PROJ_BYTES; }
uint64_t q4_vision_scratch_bytes(int32_t n_patches) { return layout(nullptr, n_patches).total; }

int32_t q4_vision_forward(const Q4VisionArgs* a, void* stream_v) {
    cudaStream_t st = static_cast<cudaStream_t>(stream_v);
    const int gw = a->gw, gh = a->gh;
    const int P = gw * gh;
    const int T = P / 4;
    if (gw < 2 || gh < 2 || (gw & 1) || (gh & 1) || gw > 1024 || gh > 1024) return -1;
    const Scratch s = layout(static_cast<uint8_t*>(a->scratch), P);
    if (s.total > a->scratch_bytes) return -2;

    if (!g_copy) {
        bool ok = (cudaStreamCreateWithFlags(&g_copy, cudaStreamNonBlocking) == cudaSuccess) &&
                  (cudaEventCreateWithFlags(&g_start, cudaEventDisableTiming) == cudaSuccess);
        for (int i = 0; ok && i < 2; ++i) {
            ok = (cudaEventCreateWithFlags(&g_up[i], cudaEventDisableTiming) == cudaSuccess) &&
                 (cudaEventCreateWithFlags(&g_free[i], cudaEventDisableTiming) == cudaSuccess);
        }
        if (!ok) {
            for (int i = 0; i < 2; ++i) {
                if (g_free[i]) { cudaEventDestroy(g_free[i]); g_free[i] = nullptr; }
                if (g_up[i])   { cudaEventDestroy(g_up[i]);   g_up[i] = nullptr; }
            }
            if (g_start) { cudaEventDestroy(g_start); g_start = nullptr; }
            if (g_copy)  { cudaStreamDestroy(g_copy); g_copy = nullptr; }
            return -3;
        }
    }

    cublasHandle_t cb = static_cast<cublasHandle_t>(qwen4::get_cublas_handle_for_stream(st));
    const uint8_t* layers = static_cast<const uint8_t*>(a->layers);
    cudaError_t ce = cudaSuccess;
    cublasStatus_t cbe = CUBLAS_STATUS_SUCCESS;
    auto chk_cu = [&](cudaError_t e) { if (ce == cudaSuccess && e != cudaSuccess) ce = e; };
    auto chk_cb = [&](cublasStatus_t s_cb) { if (cbe == CUBLAS_STATUS_SUCCESS && s_cb != CUBLAS_STATUS_SUCCESS) cbe = s_cb; };

    // Wait on `st` before copy stream touches scratch; prefetch Layer 0 into slot[0].
    chk_cu(cudaEventRecord(g_start, st));
    chk_cu(cudaStreamWaitEvent(g_copy, g_start, 0));
    chk_cu(cudaMemcpyAsync(s.slot[0], layers, LAYER_BYTES, cudaMemcpyHostToDevice, g_copy));
    chk_cu(cudaEventRecord(g_up[0], g_copy));

    chk_cu(cudaMemcpyAsync(s.glob, a->glob, GLOB_BYTES, cudaMemcpyHostToDevice, st));
    chk_cu(cudaMemcpyAsync(s.rope, a->rope, size_t(gh + gw) * 36 * 4, cudaMemcpyHostToDevice, st));
    __half* patches16 = reinterpret_cast<__half*>(s.fc32);
    chk_cu(cudaMemcpyAsync(patches16, a->patches, size_t(P) * VPATCH_IN * 2, cudaMemcpyHostToDevice, st));

    const float* gpatch_b = reinterpret_cast<const float*>(s.glob + G_PATCH_B);
    const float* gpos     = reinterpret_cast<const float*>(s.glob + G_POS);

    // 1. Patch projection + bias + bilinear align_corners position embedding
    chk_cb(vgemm(cb, s.glob + G_PATCH_W, patches16, s.x, VD, P, VPATCH_IN, VD));
    v_embed_kernel<<<P, 288, 0, st>>>(s.x, gpatch_b, gpos, gw, gh);
    const size_t pd = size_t(P) * VD;
    if (a->dbg) chk_cu(cudaMemcpyAsync(a->dbg, s.x, pd * 4, cudaMemcpyDeviceToHost, st));

    // 2. 27 ViT blocks with double-buffered async layer streaming
    for (int l = 0; l < VLAYERS; ++l) {
        const int k = l & 1;
        if (l + 1 < VLAYERS) {
            if (l >= 1) chk_cu(cudaStreamWaitEvent(g_copy, g_free[k ^ 1], 0));
            chk_cu(cudaMemcpyAsync(s.slot[k ^ 1], layers + size_t(l + 1) * LAYER_BYTES, LAYER_BYTES, cudaMemcpyHostToDevice, g_copy));
            chk_cu(cudaEventRecord(g_up[k ^ 1], g_copy));
        }
        chk_cu(cudaStreamWaitEvent(st, g_up[k], 0));
        const uint8_t* lw = s.slot[k];
        const float* vec = reinterpret_cast<const float*>(lw + L_VEC);

        v_layernorm_kernel<__half><<<P, 288, 0, st>>>(s.x, vec + LV_LN1_W, vec + LV_LN1_B, s.h16);
        chk_cb(vgemm(cb, lw + L_QKV_W, s.h16, s.qkv, 3 * VD, P, VD, 3 * VD));
        v_qkv_rope_kernel<<<P, 288, 0, st>>>(s.qkv, vec + LV_QKV_B, s.rope, gw, gh);
        v_attn_kernel<<<dim3((P + ATT_BQ - 1) / ATT_BQ, VHEADS), ATT_BQ, 0, st>>>(s.qkv, s.a16, P);
        chk_cb(vgemm(cb, lw + L_O_W, s.a16, s.y, VD, P, VD, VD));
        v_resid_bias_kernel<<<blocks_for(pd, 256), 256, 0, st>>>(s.x, s.y, vec + LV_O_B, pd);

        v_layernorm_kernel<__half><<<P, 288, 0, st>>>(s.x, vec + LV_LN2_W, vec + LV_LN2_B, s.h16);
        chk_cb(vgemm(cb, lw + L_FC1_W, s.h16, s.fc32, VFF, P, VD, VFF));
        v_gelu_tanh_kernel<<<blocks_for(size_t(P) * VFF, 256), 256, 0, st>>>(s.fc32, vec + LV_FC1_B, s.fc16, size_t(P) * VFF, VFF);
        chk_cb(vgemm(cb, lw + L_FC2_W, s.fc16, s.y, VD, P, VFF, VD));
        v_resid_bias_kernel<<<blocks_for(pd, 256), 256, 0, st>>>(s.x, s.y, vec + LV_FC2_B, pd);

        chk_cu(cudaEventRecord(g_free[k], st));
        if (l == 0 && a->dbg) chk_cu(cudaMemcpyAsync(a->dbg + pd, s.x, pd * 4, cudaMemcpyDeviceToHost, st));
    }
    if (a->dbg) chk_cu(cudaMemcpyAsync(a->dbg + 2 * pd, s.x, pd * 4, cudaMemcpyDeviceToHost, st));

    // 3. PatchMerger: spans slot[0] + slot[1] (both free after layer 26 on `st`).
    chk_cu(cudaMemcpyAsync(s.slot[0], a->proj, PROJ_BYTES, cudaMemcpyHostToDevice, st));
    const float* pvec = reinterpret_cast<const float*>(s.slot[0] + P_VEC);
    // LayerNorm(1152) on each patch -> s.h16 [P, 1152] which IS [T, 4608] in 2x2 block order!
    v_layernorm_kernel<__half><<<P, 288, 0, st>>>(s.x, pvec + PV_LN_W, pvec + PV_LN_B, s.h16);
    chk_cb(vgemm(cb, s.slot[0] + P_FC1_W, s.h16, s.fc32, VMERGED, T, VMERGED, VMERGED));
    v_gelu_erf_kernel<<<blocks_for(size_t(T) * VMERGED, 256), 256, 0, st>>>(s.fc32, pvec + PV_FC1_B, s.fc16, size_t(T) * VMERGED, VMERGED);
    chk_cb(vgemm(cb, s.slot[0] + P_FC2_W, s.fc16, s.qkv, VOUT, T, VMERGED, VOUT));
    v_add_bias_f32_kernel<<<blocks_for(size_t(T) * VOUT, 256), 256, 0, st>>>(s.qkv, pvec + PV_FC2_B, size_t(T) * VOUT, VOUT);
    chk_cu(cudaMemcpyAsync(a->out, s.qkv, size_t(T) * VOUT * 4, cudaMemcpyDeviceToHost, st));

    chk_cu(cudaGetLastError());
    if (ce != cudaSuccess) {
        fprintf(stderr, "[vision] CUDA error: %s\n", cudaGetErrorString(ce));
        return -4;
    }
    if (cbe != CUBLAS_STATUS_SUCCESS) {
        return -5;
    }
    return 0;
}

} // extern "C"
