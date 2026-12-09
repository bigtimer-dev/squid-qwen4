#pragma once

#include "config.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4 {

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t ld_scale_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

// Pre-Blackwell Ada sm_89 fast register byte-permute FP4 (e2m1x8) -> 4x half2 (bit-exact!)
// Hardware PTX cvt.rn.f16x2.e2m1x2 automatically enabled on sm_100+/sm_120a+.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL))
#define Q4_HAS_HW_E2M1_CVT 1
#else
#define Q4_HAS_HW_E2M1_CVT 0
#endif

__device__ __forceinline__ void cvt_e2m1x8_to_half2x4(
    uint32_t w, __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
#if Q4_HAS_HW_E2M1_CVT
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(w));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    const uint32_t mag = w & 0x77777777u;
    const uint32_t w4 = w << 4;
    uint32_t lo = __byte_perm(0x3E3C3800u, 0x46444240u, mag);
    uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, mag >> 16);
    lo |= __byte_perm(w4, w, 0x5140) & 0x80808080u;
    hi |= __byte_perm(w4, w, 0x7362) & 0x80808080u;
    const uint32_t r0 = __byte_perm(lo, 0u, 0x1404), r1 = __byte_perm(lo, 0u, 0x3424);
    const uint32_t r2 = __byte_perm(hi, 0u, 0x1404), r3 = __byte_perm(hi, 0u, 0x3424);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
    h2 = *reinterpret_cast<const __half2*>(&r2);
    h3 = *reinterpret_cast<const __half2*>(&r3);
#endif
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_to_half2_u32(uint32_t byte) {
#if Q4_HAS_HW_E2M1_CVT
    uint32_t out;
    asm("{ .reg .b8 b0;\n"
        "  cvt.u8.u32 b0, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(out) : "r"(byte));
    return out;
#else
    uint32_t n0 = byte & 7u;
    uint32_t n1 = (byte >> 4) & 7u;
    uint32_t sel = (n0 << 4) | (n1 << 12);
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(0x3E3C3800u), "r"(0x46444240u), "r"(sel));
    return out | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
#endif
}

__device__ __forceinline__ __half2 cvt_e4m3x2_to_half2(uint16_t packed) {
    uint32_t out;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
#else
    __nv_fp8x2_e4m3 v;
    v.__x = packed;
    __half2 h = static_cast<__half2>(v);
    out = *reinterpret_cast<uint32_t*>(&h);
#endif
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ float cvt_e4m3_to_float(uint8_t c) {
    uint16_t p = static_cast<uint16_t>(c);
    __half2 h2 = cvt_e4m3x2_to_half2(p);
    return __low2float(h2);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

// Clamp to finite FP16 range [-65504, 65504] so outlier activations can never turn into +/-Inf -> NaN!
__device__ __forceinline__ __half f32_to_f16_safe(float v) {
    if (isnan(v)) return __float2half(0.0f);
    return __float2half(fmaxf(-65504.0f, fminf(65504.0f, v)));
}

// Fast FP16 __hfma2 dot product of 16 decoded half2 weights against 16 half2 activations,
// converting ONCE per micro-block to FP32 before block scaling (16x fewer F2F instructions!).
__device__ __forceinline__ float dot_half2x8_hfma2(
    const __half2* wh, const __half2* xb0, const __half2* xb1
) {
    __half2 h0 = __hmul2(wh[0], xb0[0]);
    __half2 h1 = __hmul2(wh[1], xb0[1]);
    h0 = __hfma2(wh[2], xb0[2], h0);
    h1 = __hfma2(wh[3], xb0[3], h1);
    h0 = __hfma2(wh[4], xb1[0], h0);
    h1 = __hfma2(wh[5], xb1[1], h1);
    h0 = __hfma2(wh[6], xb1[2], h0);
    h1 = __hfma2(wh[7], xb1[3], h1);
    float2 f = __half22float2(__hadd2(h0, h1));
    return f.x + f.y;
}

// Overflow-free FP32 dot product of 16 decoded half2 weights against 16 half2 activations.
__device__ __forceinline__ float dot_half2x8_f32(
    const __half2* wh, const __half2* xb0, const __half2* xb1
) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w = __half22float2(wh[i]);
        float2 x = __half22float2(xb0[i]);
        acc = fmaf(w.x, x.x, fmaf(w.y, x.y, acc));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w = __half22float2(wh[4 + i]);
        float2 x = __half22float2(xb1[i]);
        acc = fmaf(w.x, x.x, fmaf(w.y, x.y, acc));
    }
    return acc;
}

// Overflow-free FP32 dot product of 16 decoded half2 weights against 16 FP32 activations (vectorized float4 loads!).
__device__ __forceinline__ float dot_half2x8_f32_f32(
    const __half2* wh, const float* x16
) {
    const float4* x4 = reinterpret_cast<const float4*>(x16);
    float4 a0 = __ldg(x4 + 0);
    float4 a1 = __ldg(x4 + 1);
    float4 a2 = __ldg(x4 + 2);
    float4 a3 = __ldg(x4 + 3);
    float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
    float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
    float2 w4 = __half22float2(wh[4]), w5 = __half22float2(wh[5]);
    float2 w6 = __half22float2(wh[6]), w7 = __half22float2(wh[7]);
    float acc = 0.0f;
    acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, acc));
    acc = fmaf(w1.x, a0.z, fmaf(w1.y, a0.w, acc));
    acc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, acc));
    acc = fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, acc));
    acc = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, acc));
    acc = fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, acc));
    acc = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, acc));
    acc = fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, acc));
    return acc;
}

// Fast mma.m16n8k16 FP16->FP32 Tensor Core instruction (sm_80+, Ada sm_89!)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Asynchronous global->shared copies (sm_80+, Ada sm_89!) for double-buffered TC GEMM
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_8(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

} // namespace qwen4
