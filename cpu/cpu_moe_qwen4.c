// AVX-512 VNNI int16 CPU MoE engine for Qwen4-35B-A3B (HIDDEN=2048, INTER=512, 40L, 256E, top-8).
//
// Uses the exact ModelOpt NVFP4 e2m1 + E4M3 block-16 scale + per-expert F32 scale format.
// Dual gate/up tensor scales (es_gate, es_up) and exact standard SwiGLU (silu(gate) * up, no softcaps).
// Includes 8-thread pinned worker pool, atomic work stealing, AMD FCLK keepalive thread,
// multi-token verify/short-prefill (MODE_MULTI) sharing weights across tokens routing to the same expert,
// and an exact scalar reference path for unit tests.
#define _GNU_SOURCE
#include "cpu_moe_qwen4.h"

#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define HIDDEN Q4_CPU_MOE_HIDDEN
#define INTER Q4_CPU_MOE_INTER
#define TOPK Q4_CPU_MOE_TOPK
#define MAX_LAYERS Q4_CPU_MOE_NUM_LAYERS
#define MAX_EXPERTS Q4_CPU_MOE_NUM_EXPERTS
#define MAX_THREADS 16

static const int8_t k_e2m1_x2_s8[32] __attribute__((aligned(32))) = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
static const float k_e2m1_f[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
};

static inline float e4m3_to_f32(uint8_t c) {
    uint32_t bits = (uint32_t)(c & 0x7fu) << 20;
    float f;
    memcpy(&f, &bits, 4);
    f *= 0x1p120f;
    return (c & 0x80u) ? -f : f;
}

static float f16_to_f32_scalar(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3ffu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant ? (0x00400000u | (mant << 13)) : 0u);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static int g_have_vnni = 0;

static int detect_avx512_vnni(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    int avx512f    = (ebx >> 16) & 1;
    int avx512dq   = (ebx >> 17) & 1;
    int avx512bw   = (ebx >> 30) & 1;
    int avx512vl   = (ebx >> 31) & 1;
    int avx512vbmi = (ecx >> 1) & 1;
    int avx512vnni = (ecx >> 11) & 1;
    return avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi && avx512vnni;
}

int q4_cpu_moe_available(void) {
    return detect_avx512_vnni();
}

const char* q4_cpu_moe_kernel_name(void) {
    return g_have_vnni ? "avx512-vnni-i16" : "scalar-fp32";
}

size_t q4_cpu_moe_shared_bytes(void) {
    return sizeof(Q4CpuMoeShared);
}

// Per-layer / per-expert host pointers
typedef struct {
    const uint8_t* w13_codes;
    const uint8_t* w13_scales;
    const float* es13_pair; // [256 * 2]
    const uint8_t* w2_codes;
    const uint8_t* w2_scales;
    const float* es2;       // [256]
} LayerBank;

typedef struct {
    const uint8_t* w13_codes;
    const uint8_t* w13_scales;
    float es_gate;
    float es_up;
    const uint8_t* w2_codes;
    const uint8_t* w2_scales;
    float es2;
} ExpertOverride;

static LayerBank g_layers[MAX_LAYERS];
static ExpertOverride g_overrides[MAX_LAYERS][MAX_EXPERTS];

static const size_t kW13CodeStride = (size_t)(2 * INTER) * (HIDDEN / 2);  // 1,048,576 B
static const size_t kW13ScaleStride = (size_t)(2 * INTER) * (HIDDEN / 16); // 131,072 B
static const size_t kW2CodeStride = (size_t)HIDDEN * (INTER / 2);          // 524,288 B
static const size_t kW2ScaleStride = (size_t)HIDDEN * (INTER / 16);        // 65,536 B

void q4_cpu_moe_set_layer(
    int layer,
    const uint8_t* w13_codes,
    const uint8_t* w13_scales,
    const float* es13_pair,
    const uint8_t* w2_codes,
    const uint8_t* w2_scales,
    const float* es2
) {
    if (layer < 0 || layer >= MAX_LAYERS) return;
    g_layers[layer].w13_codes = w13_codes;
    g_layers[layer].w13_scales = w13_scales;
    g_layers[layer].es13_pair = es13_pair;
    g_layers[layer].w2_codes = w2_codes;
    g_layers[layer].w2_scales = w2_scales;
    g_layers[layer].es2 = es2;
}

void q4_cpu_moe_set_expert(
    int layer,
    int expert,
    const uint8_t* w13_codes,
    const uint8_t* w13_scales,
    float es_gate,
    float es_up,
    const uint8_t* w2_codes,
    const uint8_t* w2_scales,
    float es2
) {
    if (layer < 0 || layer >= MAX_LAYERS || expert < 0 || expert >= MAX_EXPERTS) return;
    g_overrides[layer][expert] = (ExpertOverride){
        .w13_codes = w13_codes,
        .w13_scales = w13_scales,
        .es_gate = es_gate,
        .es_up = es_up,
        .w2_codes = w2_codes,
        .w2_scales = w2_scales,
        .es2 = es2,
    };
}

static inline void get_expert_ptrs(
    int layer, int e,
    const uint8_t** w13_c, const uint8_t** w13_s, float* es_g, float* es_u,
    const uint8_t** w2_c, const uint8_t** w2_s, float* es2
) {
    const ExpertOverride* ov = &g_overrides[layer][e];
    if (ov->w13_codes) {
        *w13_c = ov->w13_codes;
        *w13_s = ov->w13_scales;
        *es_g = ov->es_gate;
        *es_u = ov->es_up;
        *w2_c = ov->w2_codes;
        *w2_s = ov->w2_scales;
        *es2 = ov->es2;
    } else {
        const LayerBank* lb = &g_layers[layer];
        if (!lb->w13_codes || !lb->w13_scales || !lb->es13_pair || !lb->w2_codes || !lb->w2_scales || !lb->es2) {
            *w13_c = NULL; *w13_s = NULL; *es_g = 0.f; *es_u = 0.f;
            *w2_c = NULL; *w2_s = NULL; *es2 = 0.f;
            return;
        }
        *w13_c = lb->w13_codes + (size_t)e * kW13CodeStride;
        *w13_s = lb->w13_scales + (size_t)e * kW13ScaleStride;
        *es_g = lb->es13_pair[2 * e + 0];
        *es_u = lb->es13_pair[2 * e + 1];
        *w2_c = lb->w2_codes + (size_t)e * kW2CodeStride;
        *w2_s = lb->w2_scales + (size_t)e * kW2ScaleStride;
        *es2 = lb->es2[e];
    }
}

// Quantized activation buffers (fits completely in L1d/L2!)
typedef struct {
    int16_t q16[HIDDEN];
    float sv[HIDDEN / 64][16];
} XQ2048;

typedef struct {
    int16_t q16[INTER];
    float sv[INTER / 64][16];
} AQ512;

#define AVX512_I16_TARGET __attribute__((target("avx2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512dq,avx512vnni,fma,f16c")))

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
static inline void quant_block_v_i16(int16_t* q16, float (*sv_out)[16], int b, __m512 x) {
    const float m = _mm512_reduce_max_ps(_mm512_abs_ps(x));
    const int q = b >> 2, o = 64 * q + 8 * (b & 3);
    if (!isfinite(m) || m < 0x1p-100f) {
        __m128i z = _mm_setzero_si128();
        _mm_storeu_si128((__m128i*)(q16 + o), z);
        _mm_storeu_si128((__m128i*)(q16 + o + 32), z);
        _mm_storeu_ps(&sv_out[q][4 * (b & 3)], _mm_setzero_ps());
        return;
    }
    int e = (int)_mm_cvtss_f32(_mm_getexp_ss(_mm_setzero_ps(), _mm_set_ss(m)));
    if (e < -100) e = -100;
    if (e > 22) e = 22;
    uint32_t fb = (uint32_t)(127 + 14 - e) << 23;
    uint32_t svb = (uint32_t)(127 + e + 105) << 23;
    float f, sv;
    memcpy(&f, &fb, 4);
    memcpy(&sv, &svb, 4);
    const __m512 xf = _mm512_mul_ps(x, _mm512_set1_ps(f));
    __m512i v = _mm512_cvtps_epi32(xf);
    v = _mm512_max_epi32(_mm512_min_epi32(v, _mm512_set1_epi32(32767)), _mm512_set1_epi32(-32767));
    const __m256i deint = _mm256_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i vq = _mm256_permutexvar_epi16(deint, _mm512_cvtepi32_epi16(v));
    _mm_storeu_si128((__m128i*)(q16 + o), _mm256_castsi256_si128(vq));
    _mm_storeu_si128((__m128i*)(q16 + o + 32), _mm256_extracti128_si256(vq, 1));
    _mm_storeu_ps(&sv_out[q][4 * (b & 3)], _mm_set1_ps(sv));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,f16c")))
static inline void quant_x_group64_f16(const uint16_t* xh, XQ2048* xq, int q) {
    const int b0 = 4 * q;
    for (int i = 0; i < 4; ++i) {
        const int b = b0 + i;
        __m512 xv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(xh + 16 * b)));
        quant_block_v_i16(xq->q16, xq->sv, b, xv);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
static void quant_a512_f32(const float* a, AQ512* aq) {
    for (int b = 0; b < INTER / 16; ++b) {
        quant_block_v_i16(aq->q16, aq->sv, b, _mm512_loadu_ps(a + 16 * b));
    }
}

// 16-wide AVX-512 polynomial SiLU(g) * u (<1 ULP vs IEEE expf; zero ABI ZMM clobbers!)
AVX512_I16_TARGET static inline __m512 silu_mul_16_avx512(__m512 g, __m512 u) {
    const __m512 neg_g = _mm512_sub_ps(_mm512_setzero_ps(), g);
    const __m512 x = _mm512_min_ps(_mm512_max_ps(neg_g, _mm512_set1_ps(-20.0f)), _mm512_set1_ps(89.0f));
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693147182464599609375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-1.904654299957768e-9f), r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.984126984126984e-4f), r, _mm512_set1_ps(1.388888888888889e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333333333333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666666666666664e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666666666666666e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512 e = _mm512_scalef_ps(p, n);
    const __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), e);
    return _mm512_mul_ps(_mm512_div_ps(g, denom), u);
}

AVX512_I16_TARGET static inline void rows2_dot_i16(
    const uint8_t* c0, const uint8_t* s0,
    const uint8_t* c1, const uint8_t* s1,
    const int16_t* q16, const float (*sv)[16],
    int K, float* out0, float* out1
) {
    const __m256i tbl = _mm256_load_si256((const __m256i*)k_e2m1_x2_s8);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m512i sidx_a = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m512i sidx_b = _mm512_set_epi32(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4);
    const __mmask64 m4 = 0x1111111111111111ull;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const int ng = K / 64;
    for (int q = 0; q < ng; q += 2) {
        uint64_t s0w, s1w;
        memcpy(&s0w, s0 + 4 * q, 8);
        memcpy(&s1w, s1 + 4 * q, 8);
        const __m512i sb0 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s0w & 0x7f7f7f7f7f7f7f7full)));
        const __m512i sb1 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s1w & 0x7f7f7f7f7f7f7f7full)));
#define GRP16(QQ, SIDX)                                                                                                  \
    {                                                                                                                    \
        const __m512i xe = _mm512_loadu_si512((const void*)(q16 + 64 * (QQ)));                                           \
        const __m512i xo = _mm512_loadu_si512((const void*)(q16 + 64 * (QQ) + 32));                                      \
        const __m512 svv = _mm512_loadu_ps(sv[QQ]);                                                                      \
        const __m256i cb0 = _mm256_loadu_si256((const __m256i*)(c0 + 32 * (QQ)));                                        \
        const __m256i cb1 = _mm256_loadu_si256((const __m256i*)(c1 + 32 * (QQ)));                                        \
        const __m512i w0e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb0, mask0f)));               \
        const __m512i w1e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb1, mask0f)));               \
        const __m512i w0o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb0, 4), mask0f))); \
        const __m512i w1o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb1, 4), mask0f))); \
        __m512i d0 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w0e, xe);                                               \
        __m512i d1 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w1e, xe);                                               \
        d0 = _mm512_dpwssd_epi32(d0, w0o, xo);                                                                           \
        d1 = _mm512_dpwssd_epi32(d1, w1o, xo);                                                                           \
        const __m512 sc0 = _mm512_mul_ps(                                                                                \
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb0), 20)), svv);              \
        const __m512 sc1 = _mm512_mul_ps(                                                                                \
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb1), 20)), svv);              \
        acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), sc0, acc0);                                                       \
        acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), sc1, acc1);                                                       \
    }
        GRP16(q, sidx_a)
        GRP16(q + 1, sidx_b)
#undef GRP16
    }
    *out0 = _mm512_reduce_add_ps(acc0);
    *out1 = _mm512_reduce_add_ps(acc1);
}

// Scalar reference dot product for unit tests & non-AVX512 fallback
static float row_dot_scalar(const uint8_t* codes, const uint8_t* sc, const float* x, int K) {
    double acc = 0.0;
    for (int b = 0; b < K / 16; ++b) {
        float s = e4m3_to_f32(sc[b]);
        double blk = 0.0;
        for (int i = 0; i < 16; ++i) {
            int k = b * 16 + i;
            uint8_t byte = codes[k >> 1];
            int nib = (k & 1) ? (byte >> 4) : (byte & 15);
            blk += (double)k_e2m1_f[nib] * x[k];
        }
        acc += blk * s;
    }
    return (float)acc;
}

void q4_cpu_moe_reference(int layer, const uint16_t* x16, const int32_t* ids, const float* wts, float* y_out) {
    float x[HIDDEN];
    for (int k = 0; k < HIDDEN; ++k) x[k] = f16_to_f32_scalar(x16[k]);
    memset(y_out, 0, HIDDEN * sizeof(float));
    float act[INTER];
    for (int s = 0; s < TOPK; ++s) {
        int e = ids[s];
        if (e < 0 || e >= MAX_EXPERTS) continue;
        const uint8_t *w13_c, *w13_s, *w2_c, *w2_s;
        float es_g, es_u, es2;
        get_expert_ptrs(layer, e, &w13_c, &w13_s, &es_g, &es_u, &w2_c, &w2_s, &es2);
        if (!w13_c || !w2_c) continue;
        for (int r = 0; r < INTER; ++r) {
            float g = row_dot_scalar(w13_c + (size_t)r * (HIDDEN / 2), w13_s + (size_t)r * (HIDDEN / 16), x, HIDDEN) * es_g;
            int ru = r + INTER;
            float u = row_dot_scalar(w13_c + (size_t)ru * (HIDDEN / 2), w13_s + (size_t)ru * (HIDDEN / 16), x, HIDDEN) * es_u;
            act[r] = (g / (1.0f + expf(-g))) * u;
        }
        const float wscale = wts[s] * es2;
        for (int r = 0; r < HIDDEN; ++r) {
            float v = row_dot_scalar(w2_c + (size_t)r * (INTER / 2), w2_s + (size_t)r * (INTER / 16), act, INTER);
            y_out[r] += wscale * v;
        }
    }
}

// Compute a single expert's full SwiGLU + down projection into thread-local y_acc[HIDDEN].
// Because one Qwen4 expert is only 1.69 MiB (512 gate + 512 up + 2048 down), assigning whole
// experts or row-tiles across 8 threads with work stealing saturates all 8 Zen 4 cores!
AVX512_I16_TARGET static void compute_expert_up_i16(
    const uint8_t* w13_c, const uint8_t* w13_s, float es_g, float es_u,
    const XQ2048* xq, float* act_out, int r_begin, int r_end
) {
    const __m512 v_es_g = _mm512_set1_ps(es_g);
    const __m512 v_es_u = _mm512_set1_ps(es_u);
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        float g_buf[16] __attribute__((aligned(64)));
        float u_buf[16] __attribute__((aligned(64)));
        for (int i = 0; i < 16; ++i) {
            const int ri = r + i;
            const uint8_t* cg = w13_c + (size_t)ri * (HIDDEN / 2);
            const uint8_t* sg = w13_s + (size_t)ri * (HIDDEN / 16);
            const uint8_t* cu = w13_c + (size_t)(ri + INTER) * (HIDDEN / 2);
            const uint8_t* su = w13_s + (size_t)(ri + INTER) * (HIDDEN / 16);
            if (ri + 2 < r_end) {
                _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2) * (HIDDEN / 2)), _MM_HINT_T0);
                _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2 + INTER) * (HIDDEN / 2)), _MM_HINT_T0);
            }
            rows2_dot_i16(cg, sg, cu, su, xq->q16, xq->sv, HIDDEN, &g_buf[i], &u_buf[i]);
        }
        const __m512 gv = _mm512_mul_ps(_mm512_load_ps(g_buf), v_es_g);
        const __m512 uv = _mm512_mul_ps(_mm512_load_ps(u_buf), v_es_u);
        _mm512_storeu_ps(act_out + r, silu_mul_16_avx512(gv, uv));
    }
    for (; r < r_end; ++r) {
        const uint8_t* cg = w13_c + (size_t)r * (HIDDEN / 2);
        const uint8_t* sg = w13_s + (size_t)r * (HIDDEN / 16);
        const uint8_t* cu = w13_c + (size_t)(r + INTER) * (HIDDEN / 2);
        const uint8_t* su = w13_s + (size_t)(r + INTER) * (HIDDEN / 16);
        float g, u;
        rows2_dot_i16(cg, sg, cu, su, xq->q16, xq->sv, HIDDEN, &g, &u);
        g *= es_g;
        u *= es_u;
        act_out[r] = (g / (1.0f + expf(-g))) * u;
    }
}

AVX512_I16_TARGET static void compute_expert_down_i16(
    const uint8_t* w2_c, const uint8_t* w2_s, float wscale,
    const AQ512* aq, float* y_acc, int r_begin, int r_end
) {
    for (int r = r_begin; r < r_end; r += 2) {
        const uint8_t* c0 = w2_c + (size_t)r * (INTER / 2);
        const uint8_t* s0 = w2_s + (size_t)r * (INTER / 16);
        const uint8_t* c1 = w2_c + (size_t)(r + 1) * (INTER / 2);
        const uint8_t* s1 = w2_s + (size_t)(r + 1) * (INTER / 16);
        if (r + 4 < r_end) {
            _mm_prefetch((const char*)(w2_c + (size_t)(r + 4) * (INTER / 2)), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2_c + (size_t)(r + 5) * (INTER / 2)), _MM_HINT_T0);
        }
        float v0, v1;
        rows2_dot_i16(c0, s0, c1, s1, aq->q16, aq->sv, INTER, &v0, &v1);
        y_acc[r]     += wscale * v0;
        y_acc[r + 1] += wscale * v1;
    }
}

// Specialized 2-token deduplicated 2-row dot (M == 2, 99.9% of verify steps):
// Keeps all 4 ZMM accumulators in registers (zero stack spills, zero inner loop!)
AVX512_I16_TARGET static inline void rows2_dot_2tok_i16(
    const uint8_t* c0, const uint8_t* s0,
    const uint8_t* c1, const uint8_t* s1,
    const int16_t* q16_0, const float (*sv_0)[16],
    const int16_t* q16_1, const float (*sv_1)[16],
    int K, float* out0_0, float* out1_0, float* out0_1, float* out1_1
) {
    const __m256i tbl = _mm256_load_si256((const __m256i*)k_e2m1_x2_s8);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m512i sidx_a = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m512i sidx_b = _mm512_set_epi32(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4);
    const __mmask64 m4 = 0x1111111111111111ull;
    __m512 a00 = _mm512_setzero_ps(), a10 = _mm512_setzero_ps();
    __m512 a01 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
    const int ng = K / 64;
    for (int q = 0; q < ng; q += 2) {
        uint64_t s0w, s1w;
        memcpy(&s0w, s0 + 4 * q, 8);
        memcpy(&s1w, s1 + 4 * q, 8);
        const __m512i sb0 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s0w & 0x7f7f7f7f7f7f7f7full)));
        const __m512i sb1 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s1w & 0x7f7f7f7f7f7f7f7full)));
#define GRP16_2T(QQ, SIDX)                                                                                               \
    {                                                                                                                    \
        const __m256i cb0 = _mm256_loadu_si256((const __m256i*)(c0 + 32 * (QQ)));                                        \
        const __m256i cb1 = _mm256_loadu_si256((const __m256i*)(c1 + 32 * (QQ)));                                        \
        const __m512i w0e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb0, mask0f)));               \
        const __m512i w0o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb0, 4), mask0f))); \
        const __m512i w1e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb1, mask0f)));               \
        const __m512i w1o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb1, 4), mask0f))); \
        const __m512 e4m3_0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb0), 20));  \
        const __m512 e4m3_1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb1), 20));  \
        {                                                                                                                \
            const __m512i xe = _mm512_loadu_si512((const void*)(q16_0 + 64 * (QQ)));                                     \
            const __m512i xo = _mm512_loadu_si512((const void*)(q16_0 + 64 * (QQ) + 32));                                \
            const __m512 svv = _mm512_loadu_ps(sv_0[QQ]);                                                                \
            __m512i d0 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w0e, xe);                                           \
            __m512i d1 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w1e, xe);                                           \
            d0 = _mm512_dpwssd_epi32(d0, w0o, xo);                                                                       \
            d1 = _mm512_dpwssd_epi32(d1, w1o, xo);                                                                       \
            a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(e4m3_0, svv), a00);                              \
            a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(e4m3_1, svv), a10);                              \
        }                                                                                                                \
        {                                                                                                                \
            const __m512i xe = _mm512_loadu_si512((const void*)(q16_1 + 64 * (QQ)));                                     \
            const __m512i xo = _mm512_loadu_si512((const void*)(q16_1 + 64 * (QQ) + 32));                                \
            const __m512 svv = _mm512_loadu_ps(sv_1[QQ]);                                                                \
            __m512i d0 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w0e, xe);                                           \
            __m512i d1 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w1e, xe);                                           \
            d0 = _mm512_dpwssd_epi32(d0, w0o, xo);                                                                       \
            d1 = _mm512_dpwssd_epi32(d1, w1o, xo);                                                                       \
            a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(e4m3_0, svv), a01);                              \
            a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(e4m3_1, svv), a11);                              \
        }                                                                                                                \
    }
        GRP16_2T(q, sidx_a)
        GRP16_2T(q + 1, sidx_b)
#undef GRP16_2T
    }
    *out0_0 = _mm512_reduce_add_ps(a00);
    *out1_0 = _mm512_reduce_add_ps(a10);
    *out0_1 = _mm512_reduce_add_ps(a01);
    *out1_1 = _mm512_reduce_add_ps(a11);
}

// Multi-token deduplicated 2-row dot: reads NVFP4 weights (c0,s0,c1,s1) ONCE from DDR5,
// decodes E2M1 nibbles ONCE into AVX-512 registers, and computes dots for all m=0..M-1 tokens!
AVX512_I16_TARGET static inline void rows2_dot_multi_i16(
    const uint8_t* c0, const uint8_t* s0,
    const uint8_t* c1, const uint8_t* s1,
    const int16_t* const* q16s, const float (* const* svs)[16],
    int M, int K, float* out0, float* out1
) {
    const __m256i tbl = _mm256_load_si256((const __m256i*)k_e2m1_x2_s8);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m512i sidx_a = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m512i sidx_b = _mm512_set_epi32(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4);
    const __mmask64 m4 = 0x1111111111111111ull;
    __m512 acc0[Q4_CPU_MOE_MT_MAX], acc1[Q4_CPU_MOE_MT_MAX];
    for (int m = 0; m < M; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }
    const int ng = K / 64;
    for (int q = 0; q < ng; q += 2) {
        uint64_t s0w, s1w;
        memcpy(&s0w, s0 + 4 * q, 8);
        memcpy(&s1w, s1 + 4 * q, 8);
        const __m512i sb0 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s0w & 0x7f7f7f7f7f7f7f7full)));
        const __m512i sb1 = _mm512_castsi128_si512(_mm_cvtsi64_si128((long long)(s1w & 0x7f7f7f7f7f7f7f7full)));
#define GRP16_M(QQ, SIDX)                                                                                                \
    {                                                                                                                    \
        const __m256i cb0 = _mm256_loadu_si256((const __m256i*)(c0 + 32 * (QQ)));                                        \
        const __m256i cb1 = _mm256_loadu_si256((const __m256i*)(c1 + 32 * (QQ)));                                        \
        const __m512i w0e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb0, mask0f)));               \
        const __m512i w0o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb0, 4), mask0f))); \
        const __m512i w1e = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(cb1, mask0f)));               \
        const __m512i w1o = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(cb1, 4), mask0f))); \
        const __m512 e4m3_0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb0), 20));  \
        const __m512 e4m3_1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_maskz_permutexvar_epi8(m4, SIDX, sb1), 20));  \
        for (int m = 0; m < M; ++m) {                                                                                    \
            const __m512i xe = _mm512_loadu_si512((const void*)(q16s[m] + 64 * (QQ)));                                   \
            const __m512i xo = _mm512_loadu_si512((const void*)(q16s[m] + 64 * (QQ) + 32));                              \
            const __m512 svv = _mm512_loadu_ps(svs[m][QQ]);                                                              \
            __m512i d0 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w0e, xe);                                           \
            __m512i d1 = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w1e, xe);                                           \
            d0 = _mm512_dpwssd_epi32(d0, w0o, xo);                                                                       \
            d1 = _mm512_dpwssd_epi32(d1, w1o, xo);                                                                       \
            acc0[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mul_ps(e4m3_0, svv), acc0[m]);                      \
            acc1[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mul_ps(e4m3_1, svv), acc1[m]);                      \
        }                                                                                                                \
    }
        GRP16_M(q, sidx_a)
        GRP16_M(q + 1, sidx_b)
#undef GRP16_M
    }
    for (int m = 0; m < M; ++m) {
        out0[m] = _mm512_reduce_add_ps(acc0[m]);
        out1[m] = _mm512_reduce_add_ps(acc1[m]);
    }
}

AVX512_I16_TARGET static void compute_expert_up_multi_i16(
    const uint8_t* w13_c, const uint8_t* w13_s, float es_g, float es_u,
    const XQ2048* xq_base, const uint8_t* toks, float (*act_base)[INTER], const uint8_t* job_idxs,
    int M, int r_begin, int r_end
) {
    const __m512 v_es_g = _mm512_set1_ps(es_g);
    const __m512 v_es_u = _mm512_set1_ps(es_u);
    if (M == 2) {
        const int16_t* q0 = xq_base[toks[0]].q16;
        const float (*sv0)[16] = xq_base[toks[0]].sv;
        const int16_t* q1 = xq_base[toks[1]].q16;
        const float (*sv1)[16] = xq_base[toks[1]].sv;
        float* a0 = act_base[job_idxs[0]];
        float* a1 = act_base[job_idxs[1]];
        int r = r_begin;
        for (; r + 16 <= r_end; r += 16) {
            float g0_buf[16] __attribute__((aligned(64)));
            float u0_buf[16] __attribute__((aligned(64)));
            float g1_buf[16] __attribute__((aligned(64)));
            float u1_buf[16] __attribute__((aligned(64)));
            for (int i = 0; i < 16; ++i) {
                const int ri = r + i;
                const uint8_t* cg = w13_c + (size_t)ri * (HIDDEN / 2);
                const uint8_t* sg = w13_s + (size_t)ri * (HIDDEN / 16);
                const uint8_t* cu = w13_c + (size_t)(ri + INTER) * (HIDDEN / 2);
                const uint8_t* su = w13_s + (size_t)(ri + INTER) * (HIDDEN / 16);
                if (ri + 2 < r_end) {
                    _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2) * (HIDDEN / 2)), _MM_HINT_T0);
                    _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2 + INTER) * (HIDDEN / 2)), _MM_HINT_T0);
                }
                rows2_dot_2tok_i16(cg, sg, cu, su, q0, sv0, q1, sv1, HIDDEN, &g0_buf[i], &u0_buf[i], &g1_buf[i], &u1_buf[i]);
            }
            _mm512_storeu_ps(a0 + r, silu_mul_16_avx512(_mm512_mul_ps(_mm512_load_ps(g0_buf), v_es_g), _mm512_mul_ps(_mm512_load_ps(u0_buf), v_es_u)));
            _mm512_storeu_ps(a1 + r, silu_mul_16_avx512(_mm512_mul_ps(_mm512_load_ps(g1_buf), v_es_g), _mm512_mul_ps(_mm512_load_ps(u1_buf), v_es_u)));
        }
        for (; r < r_end; ++r) {
            const uint8_t* cg = w13_c + (size_t)r * (HIDDEN / 2);
            const uint8_t* sg = w13_s + (size_t)r * (HIDDEN / 16);
            const uint8_t* cu = w13_c + (size_t)(r + INTER) * (HIDDEN / 2);
            const uint8_t* su = w13_s + (size_t)(r + INTER) * (HIDDEN / 16);
            float g0, u0, g1, u1;
            rows2_dot_2tok_i16(cg, sg, cu, su, q0, sv0, q1, sv1, HIDDEN, &g0, &u0, &g1, &u1);
            g0 *= es_g; u0 *= es_u;
            g1 *= es_g; u1 *= es_u;
            a0[r] = (g0 / (1.0f + expf(-g0))) * u0;
            a1[r] = (g1 / (1.0f + expf(-g1))) * u1;
        }
        return;
    }
    const int16_t* q16s[Q4_CPU_MOE_MT_MAX];
    const float (*svs[Q4_CPU_MOE_MT_MAX])[16];
    for (int m = 0; m < M; ++m) {
        q16s[m] = xq_base[toks[m]].q16;
        svs[m] = xq_base[toks[m]].sv;
    }
    int r = r_begin;
    for (; r + 16 <= r_end; r += 16) {
        float g_buf[Q4_CPU_MOE_MT_MAX][16] __attribute__((aligned(64)));
        float u_buf[Q4_CPU_MOE_MT_MAX][16] __attribute__((aligned(64)));
        for (int i = 0; i < 16; ++i) {
            const int ri = r + i;
            const uint8_t* cg = w13_c + (size_t)ri * (HIDDEN / 2);
            const uint8_t* sg = w13_s + (size_t)ri * (HIDDEN / 16);
            const uint8_t* cu = w13_c + (size_t)(ri + INTER) * (HIDDEN / 2);
            const uint8_t* su = w13_s + (size_t)(ri + INTER) * (HIDDEN / 16);
            if (ri + 2 < r_end) {
                _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2) * (HIDDEN / 2)), _MM_HINT_T0);
                _mm_prefetch((const char*)(w13_c + (size_t)(ri + 2 + INTER) * (HIDDEN / 2)), _MM_HINT_T0);
            }
            float gs[Q4_CPU_MOE_MT_MAX], us[Q4_CPU_MOE_MT_MAX];
            rows2_dot_multi_i16(cg, sg, cu, su, q16s, svs, M, HIDDEN, gs, us);
            for (int m = 0; m < M; ++m) {
                g_buf[m][i] = gs[m];
                u_buf[m][i] = us[m];
            }
        }
        for (int m = 0; m < M; ++m) {
            const __m512 gv = _mm512_mul_ps(_mm512_load_ps(g_buf[m]), v_es_g);
            const __m512 uv = _mm512_mul_ps(_mm512_load_ps(u_buf[m]), v_es_u);
            _mm512_storeu_ps(act_base[job_idxs[m]] + r, silu_mul_16_avx512(gv, uv));
        }
    }
    for (; r < r_end; ++r) {
        const uint8_t* cg = w13_c + (size_t)r * (HIDDEN / 2);
        const uint8_t* sg = w13_s + (size_t)r * (HIDDEN / 16);
        const uint8_t* cu = w13_c + (size_t)(r + INTER) * (HIDDEN / 2);
        const uint8_t* su = w13_s + (size_t)(r + INTER) * (HIDDEN / 16);
        float gs[Q4_CPU_MOE_MT_MAX], us[Q4_CPU_MOE_MT_MAX];
        rows2_dot_multi_i16(cg, sg, cu, su, q16s, svs, M, HIDDEN, gs, us);
        for (int m = 0; m < M; ++m) {
            float g = gs[m] * es_g;
            float u = us[m] * es_u;
            act_base[job_idxs[m]][r] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

AVX512_I16_TARGET static void compute_expert_down_multi_i16(
    const uint8_t* w2_c, const uint8_t* w2_s, float es2,
    const AQ512* aq_base, const uint8_t* job_idxs, const float* weights,
    float (*y_part)[HIDDEN], const uint8_t* toks,
    int M, int r_begin, int r_end
) {
    if (M == 2) {
        const int16_t* q0 = aq_base[job_idxs[0]].q16;
        const float (*sv0)[16] = aq_base[job_idxs[0]].sv;
        const int16_t* q1 = aq_base[job_idxs[1]].q16;
        const float (*sv1)[16] = aq_base[job_idxs[1]].sv;
        const float ws0 = weights[0] * es2;
        const float ws1 = weights[1] * es2;
        float* y0 = y_part[toks[0]];
        float* y1 = y_part[toks[1]];
        for (int r = r_begin; r < r_end; r += 2) {
            const uint8_t* c0 = w2_c + (size_t)r * (INTER / 2);
            const uint8_t* s0 = w2_s + (size_t)r * (INTER / 16);
            const uint8_t* c1 = w2_c + (size_t)(r + 1) * (INTER / 2);
            const uint8_t* s1 = w2_s + (size_t)(r + 1) * (INTER / 16);
            if (r + 4 < r_end) {
                _mm_prefetch((const char*)(w2_c + (size_t)(r + 4) * (INTER / 2)), _MM_HINT_T0);
                _mm_prefetch((const char*)(w2_c + (size_t)(r + 5) * (INTER / 2)), _MM_HINT_T0);
            }
            float v00, v10, v01, v11;
            rows2_dot_2tok_i16(c0, s0, c1, s1, q0, sv0, q1, sv1, INTER, &v00, &v10, &v01, &v11);
            y0[r]     += ws0 * v00;
            y0[r + 1] += ws0 * v10;
            y1[r]     += ws1 * v01;
            y1[r + 1] += ws1 * v11;
        }
        return;
    }
    const int16_t* q16s[Q4_CPU_MOE_MT_MAX];
    const float (*svs[Q4_CPU_MOE_MT_MAX])[16];
    float wscales[Q4_CPU_MOE_MT_MAX];
    for (int m = 0; m < M; ++m) {
        q16s[m] = aq_base[job_idxs[m]].q16;
        svs[m] = aq_base[job_idxs[m]].sv;
        wscales[m] = weights[m] * es2;
    }
    for (int r = r_begin; r < r_end; r += 2) {
        const uint8_t* c0 = w2_c + (size_t)r * (INTER / 2);
        const uint8_t* s0 = w2_s + (size_t)r * (INTER / 16);
        const uint8_t* c1 = w2_c + (size_t)(r + 1) * (INTER / 2);
        const uint8_t* s1 = w2_s + (size_t)(r + 1) * (INTER / 16);
        if (r + 4 < r_end) {
            _mm_prefetch((const char*)(w2_c + (size_t)(r + 4) * (INTER / 2)), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2_c + (size_t)(r + 5) * (INTER / 2)), _MM_HINT_T0);
        }
        float v0[Q4_CPU_MOE_MT_MAX], v1[Q4_CPU_MOE_MT_MAX];
        rows2_dot_multi_i16(c0, s0, c1, s1, q16s, svs, M, INTER, v0, v1);
        for (int m = 0; m < M; ++m) {
            float* ya = y_part[toks[m]];
            ya[r]     += wscales[m] * v0[m];
            ya[r + 1] += wscales[m] * v1[m];
        }
    }
}

// ============================================================================
// Worker pool with atomic work stealing & AMD FCLK keepalive
// ============================================================================

static Q4CpuMoeShared* g_sh = NULL;
static int g_n_threads = 0;
static int g_cpus[MAX_THREADS];
static pthread_t g_threads[MAX_THREADS];
static _Atomic int g_stop = 0;
static _Atomic uint32_t g_gen = 0;
static _Atomic int g_done_cnt = 0;
static _Atomic int g_up_next = 0;
static _Atomic int g_down_next = 0;
static _Atomic int g_phase1_done = 0;
static _Atomic int g_phase2_done = 0;
static _Atomic int g_quant_done = 0;
static _Atomic int g_xquant_done = 0;

// Shared request working state (filled by thread 0 before bumping g_gen)
static int g_cur_layer = 0;
static int g_cur_n_tok = 1;
static int g_cur_n_active_toks = 0;
static uint8_t g_active_toks[Q4_CPU_MOE_MT_MAX];
static int g_cur_n_jobs = 0;   // total (tok, slot) pairs to compute
static int g_cur_n_groups = 0; // unique experts (deduplicated across B tokens!)
typedef struct {
    uint8_t tok;
    uint8_t slot;
    int16_t expert;
    float weight;
} MoeJob;
typedef struct {
    int16_t expert;
    uint8_t n_toks;
    uint8_t toks[Q4_CPU_MOE_MT_MAX];
    uint8_t job_idx[Q4_CPU_MOE_MT_MAX];
    float weights[Q4_CPU_MOE_MT_MAX];
    float total_wt;
} ExpertGroup;

// Optional cache-aware MoE-Spec CPU expert budgeting (OFF by default = 0; strictly env-gated!)
static int g_moe_spec_budget = 0;      // SQUID_MOE_SPEC_BUDGET: max unique uncached CPU experts/layer (B > 1)
static float g_moe_spec_min_wt = 0.0f; // SQUID_MOE_SPEC_MIN_WT: min aggregate weight across B tokens to execute on CPU
static _Atomic uint64_t g_stat_groups_orig = 0;
static _Atomic uint64_t g_stat_groups_kept = 0;
static MoeJob g_jobs[Q4_CPU_MOE_MT_MAX * TOPK];
static ExpertGroup g_groups[Q4_CPU_MOE_MT_MAX * TOPK];
static XQ2048 g_xq[Q4_CPU_MOE_MT_MAX] __attribute__((aligned(64)));
static float g_act[Q4_CPU_MOE_MT_MAX * TOPK][INTER] __attribute__((aligned(64)));
static AQ512 g_aq[Q4_CPU_MOE_MT_MAX * TOPK] __attribute__((aligned(64)));
static float g_y_partial[MAX_THREADS][Q4_CPU_MOE_MT_MAX][HIDDEN] __attribute__((aligned(64)));
static struct {
    uint32_t mask;
    uint8_t pad[60];
} g_touched[MAX_THREADS] __attribute__((aligned(64)));

// Single-write AVX-512 reduction across only workers that actually touched `tok`!
__attribute__((target("avx512f")))
static void reduce_partials_avx512(float* dst, int tok, int n_threads) {
    int active_w[MAX_THREADS];
    int n_act = 0;
    const uint32_t bit = 1u << tok;
    for (int w = 0; w < n_threads; ++w) {
        if (g_touched[w].mask & bit) active_w[n_act++] = w;
    }
    if (n_act == 0) {
        memset(dst, 0, HIDDEN * sizeof(float));
        return;
    }
    if (n_act == 1) {
        memcpy(dst, g_y_partial[active_w[0]][tok], HIDDEN * sizeof(float));
        return;
    }
    for (int k = 0; k < HIDDEN; k += 16) {
        __m512 acc = _mm512_load_ps(g_y_partial[active_w[0]][tok] + k);
        for (int i = 1; i < n_act; ++i) {
            acc = _mm512_add_ps(acc, _mm512_load_ps(g_y_partial[active_w[i]][tok] + k));
        }
        _mm512_storeu_ps(dst + k, acc);
    }
}

static void reduce_partials_scalar(float* dst, int tok, int n_threads) {
    int active_w[MAX_THREADS];
    int n_act = 0;
    const uint32_t bit = 1u << tok;
    for (int w = 0; w < n_threads; ++w) {
        if (g_touched[w].mask & bit) active_w[n_act++] = w;
    }
    if (n_act == 0) {
        memset(dst, 0, HIDDEN * sizeof(float));
        return;
    }
    memcpy(dst, g_y_partial[active_w[0]][tok], HIDDEN * sizeof(float));
    for (int i = 1; i < n_act; ++i) {
        const float* src = g_y_partial[active_w[i]][tok];
        for (int k = 0; k < HIDDEN; ++k) dst[k] += src[k];
    }
}

// Stats
static _Atomic uint64_t g_stat_reqs = 0;
static _Atomic uint64_t g_stat_busy_ns = 0;
static _Atomic uint64_t g_stat_max_ns = 0;

// Sleep/wake idle handling
static pthread_mutex_t g_wake_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wake_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int g_asleep = 0;
static _Atomic int g_workers_asleep = 0;

// AMD FCLK keepalive thread
static pthread_t g_keepalive_thread;
static int g_keepalive_running = 0;
static _Atomic int g_keepalive_active = 0;
static _Atomic int g_keepalive_pause = 0;
static int g_keepalive_gbps = 0;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void pin_thread(int cpu) {
    if (cpu < 0) return;
    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_onln <= 0 || cpu >= n_onln) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void* keepalive_loop(void* unused) {
    (void)unused;
    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    pin_thread(n_onln > 15 ? 15 : (n_onln > 8 ? (int)(n_onln - 1) : -1)); // Keep FCLK keepalive off CPUs 0..7!
    const size_t sz = 64 * 1024 * 1024;
    uint8_t* buf = (uint8_t*)aligned_alloc(64, sz);
    if (!buf) return NULL;
    memset(buf, 1, sz);
    uint64_t sink = 0;
    size_t pos = 0;
    const size_t chunk = 2 * 1024 * 1024;
    const uint64_t target_ns = (g_keepalive_gbps > 0) ? (uint64_t)((double)chunk / ((double)g_keepalive_gbps)) : 100000ull;
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        if (!atomic_load_explicit(&g_keepalive_active, memory_order_relaxed) ||
            atomic_load_explicit(&g_keepalive_pause, memory_order_relaxed)) {
            usleep(2000);
            continue;
        }
        uint64_t t0 = mono_ns();
        for (size_t i = 0; i < chunk; i += 64) {
            sink += buf[(pos + i) & (sz - 1)];
        }
        pos = (pos + chunk) & (sz - 1);
        uint64_t dt = mono_ns() - t0;
        if (dt < target_ns) {
            struct timespec ts = { 0, (long)(target_ns - dt) };
            nanosleep(&ts, NULL);
        }
    }
    if (sink == 0xdeadbeefcafebabeULL) fprintf(stderr, "%llu", (unsigned long long)sink);
    free(buf);
    return NULL;
}

// Each job has INTER/64 = 8 up-tiles (64 rows each) and HIDDEN/128 = 16 down-tiles (128 rows each).
#define UP_TILE 64
#define UP_TILES_PER_JOB (INTER / UP_TILE)       // 8
#define DOWN_TILE 128
#define DOWN_TILES_PER_JOB (HIDDEN / DOWN_TILE)  // 16

static void worker_exec(int tid) {
    const int n_jobs = g_cur_n_jobs;
    const int n_groups = g_cur_n_groups;
    const int n_tok = g_cur_n_tok;
    const int layer = g_cur_layer;

    // Parallel FP16 -> INT16 input activation quantization across all workers (cache-line disjoint 64-elem groups!)
    if (g_have_vnni && g_cur_n_active_toks > 0) {
        const int total_q = g_cur_n_active_toks * (HIDDEN / 64);
        const int q_begin = (tid * total_q) / g_n_threads;
        const int q_end   = ((tid + 1) * total_q) / g_n_threads;
        const int is_multi = (g_sh->mode == Q4_CPU_MOE_MODE_MULTI);
        for (int idx = q_begin; idx < q_end; ++idx) {
            const int at  = idx / (HIDDEN / 64);
            const int q   = idx % (HIDDEN / 64);
            const int tok = g_active_toks[at];
            const uint16_t* xh = is_multi ? g_sh->mt_x[tok] : g_sh->x;
            quant_x_group64_f16(xh, &g_xq[tok], q);
        }
        if (g_n_threads > 1) {
            atomic_fetch_add_explicit(&g_xquant_done, 1, memory_order_acq_rel);
            while (atomic_load_explicit(&g_xquant_done, memory_order_acquire) < g_n_threads) {
                _mm_pause();
            }
        }
    }

    // Zero-barrier fast path: when B=1 and n_jobs == g_n_threads (e.g. 8 jobs on 8 cores!),
    // each thread owns 1 full expert end-to-end (Up -> L1d quant -> Down) with ZERO mid-layer barrier!
    if (n_tok == 1 && n_jobs == g_n_threads && g_have_vnni) {
        const MoeJob job = g_jobs[tid];
        const uint8_t *w13_c, *w13_s, *w2_c, *w2_s;
        float es_g, es_u, es2;
        get_expert_ptrs(layer, job.expert, &w13_c, &w13_s, &es_g, &es_u, &w2_c, &w2_s, &es2);
        if (!w13_c || !w2_c) {
            g_touched[tid].mask = 0u;
            return;
        }
        float local_act[INTER] __attribute__((aligned(64)));
        AQ512 local_aq __attribute__((aligned(64)));
        compute_expert_up_i16(w13_c, w13_s, es_g, es_u, &g_xq[0], local_act, 0, INTER);
        quant_a512_f32(local_act, &local_aq);
        memset(g_y_partial[tid][0], 0, HIDDEN * sizeof(float));
        compute_expert_down_i16(w2_c, w2_s, job.weight * es2, &local_aq, g_y_partial[tid][0], 0, HIDDEN);
        g_touched[tid].mask = 1u;
        return;
    }

    // Phase 1: Up + Gate + SwiGLU across deduplicated expert groups (8 tiles/unique expert!)
    const int total_up = n_groups * UP_TILES_PER_JOB;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&g_up_next, 1, memory_order_relaxed);
        if (idx >= total_up) break;
        int gidx = idx / UP_TILES_PER_JOB;
        int tile = idx % UP_TILES_PER_JOB;
        int r0 = tile * UP_TILE;
        const ExpertGroup* grp = &g_groups[gidx];
        const uint8_t *w13_c, *w13_s, *w2_c, *w2_s;
        float es_g, es_u, es2;
        get_expert_ptrs(layer, grp->expert, &w13_c, &w13_s, &es_g, &es_u, &w2_c, &w2_s, &es2);
        if (!w13_c) continue;
        if (g_have_vnni) {
            if (grp->n_toks == 1) {
                compute_expert_up_i16(w13_c, w13_s, es_g, es_u, &g_xq[grp->toks[0]], g_act[grp->job_idx[0]], r0, r0 + UP_TILE);
            } else {
                compute_expert_up_multi_i16(w13_c, w13_s, es_g, es_u, g_xq, grp->toks, g_act, grp->job_idx, grp->n_toks, r0, r0 + UP_TILE);
            }
        } else {
            for (int m = 0; m < grp->n_toks; ++m) {
                float xf[HIDDEN];
                int tok = grp->toks[m];
                int j = grp->job_idx[m];
                const uint16_t* xh = (g_sh->mode == Q4_CPU_MOE_MODE_MULTI) ? g_sh->mt_x[tok] : g_sh->x;
                for (int k = 0; k < HIDDEN; ++k) xf[k] = f16_to_f32_scalar(xh[k]);
                for (int r = r0; r < r0 + UP_TILE; ++r) {
                    float g = row_dot_scalar(w13_c + (size_t)r * (HIDDEN / 2), w13_s + (size_t)r * (HIDDEN / 16), xf, HIDDEN) * es_g;
                    float u = row_dot_scalar(w13_c + (size_t)(r + INTER) * (HIDDEN / 2), w13_s + (size_t)(r + INTER) * (HIDDEN / 16), xf, HIDDEN) * es_u;
                    g_act[j][r] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }

    // Barrier after Phase 1 -> parallel AQ512 quantization across all workers!
    if (atomic_fetch_add_explicit(&g_phase1_done, 1, memory_order_acq_rel) == g_n_threads - 1) {
        atomic_store_explicit(&g_quant_done, 0, memory_order_relaxed);
        atomic_store_explicit(&g_down_next, -2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_down_next, memory_order_acquire) == -1) {
            _mm_pause();
        }
    }
    if (g_have_vnni) {
        for (int j = tid; j < n_jobs; j += g_n_threads) {
            quant_a512_f32(g_act[j], &g_aq[j]);
        }
    }
    if (atomic_fetch_add_explicit(&g_quant_done, 1, memory_order_acq_rel) == g_n_threads - 1) {
        atomic_store_explicit(&g_down_next, 0, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_down_next, memory_order_acquire) < 0) {
            _mm_pause();
        }
    }

    // Phase 2: Down projection across deduplicated expert groups (16 tiles/unique expert!)
    // Lazily zero g_y_partial[tid][tok] only on first touch per worker!
    uint32_t touched = 0u;
    const int total_down = n_groups * DOWN_TILES_PER_JOB;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&g_down_next, 1, memory_order_relaxed);
        if (idx >= total_down) break;
        int gidx = idx / DOWN_TILES_PER_JOB;
        int tile = idx % DOWN_TILES_PER_JOB;
        int r0 = tile * DOWN_TILE;
        const ExpertGroup* grp = &g_groups[gidx];
        const uint8_t *w13_c, *w13_s, *w2_c, *w2_s;
        float es_g, es_u, es2;
        get_expert_ptrs(layer, grp->expert, &w13_c, &w13_s, &es_g, &es_u, &w2_c, &w2_s, &es2);
        if (!w2_c) continue;
        for (int m = 0; m < grp->n_toks; ++m) {
            const uint8_t tok = grp->toks[m];
            const uint32_t bit = 1u << tok;
            if (!(touched & bit)) {
                memset(g_y_partial[tid][tok], 0, HIDDEN * sizeof(float));
                touched |= bit;
            }
        }
        if (g_have_vnni) {
            if (grp->n_toks == 1) {
                compute_expert_down_i16(w2_c, w2_s, grp->weights[0] * es2, &g_aq[grp->job_idx[0]], g_y_partial[tid][grp->toks[0]], r0, r0 + DOWN_TILE);
            } else {
                compute_expert_down_multi_i16(w2_c, w2_s, es2, g_aq, grp->job_idx, grp->weights, g_y_partial[tid], grp->toks, grp->n_toks, r0, r0 + DOWN_TILE);
            }
        } else {
            for (int m = 0; m < grp->n_toks; ++m) {
                int tok = grp->toks[m];
                int j = grp->job_idx[m];
                const float wscale = grp->weights[m] * es2;
                for (int r = r0; r < r0 + DOWN_TILE; ++r) {
                    float v = row_dot_scalar(w2_c + (size_t)r * (INTER / 2), w2_s + (size_t)r * (INTER / 16), g_act[j], INTER);
                    g_y_partial[tid][tok][r] += wscale * v;
                }
            }
        }
    }
    g_touched[tid].mask = touched;

    // Barrier after Phase 2 -> parallel reduction across B tokens (1 token per core for B <= g_n_threads!)
    if (g_sh->mode == Q4_CPU_MOE_MODE_MULTI && n_tok > 1) {
        atomic_fetch_add_explicit(&g_phase2_done, 1, memory_order_acq_rel);
        while (atomic_load_explicit(&g_phase2_done, memory_order_acquire) < g_n_threads) {
            _mm_pause();
        }
        for (int t = tid; t < n_tok; t += g_n_threads) {
            if (g_sh->mt_mask[t] == 0) continue;
            float* dst = g_sh->mt_y[t];
            if (g_have_vnni) {
                reduce_partials_avx512(dst, t, g_n_threads);
            } else {
                reduce_partials_scalar(dst, t, g_n_threads);
            }
        }
    }
}

static void* worker_loop(void* argp) {
    const int tid = (int)(intptr_t)argp;
    pin_thread(g_cpus[tid]);

    if (tid > 0) {
        uint32_t seen = 0;
        while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
            uint32_t g;
            int spins = 0;
            while ((g = atomic_load_explicit(&g_gen, memory_order_seq_cst)) == seen) {
                if (atomic_load_explicit(&g_stop, memory_order_relaxed)) return NULL;
                if (++spins > 500000) {
                    pthread_mutex_lock(&g_wake_mu);
                    atomic_fetch_add_explicit(&g_workers_asleep, 1, memory_order_seq_cst);
                    if (atomic_load_explicit(&g_gen, memory_order_seq_cst) == seen &&
                        !atomic_load_explicit(&g_stop, memory_order_relaxed)) {
                        pthread_cond_wait(&g_wake_cv, &g_wake_mu);
                    }
                    atomic_fetch_sub_explicit(&g_workers_asleep, 1, memory_order_seq_cst);
                    pthread_mutex_unlock(&g_wake_mu);
                    spins = 0;
                } else {
                    _mm_pause();
                }
            }
            seen = g;
            worker_exec(tid);
            atomic_fetch_add_explicit(&g_done_cnt, 1, memory_order_release);
        }
        return NULL;
    }

    // Coordinator (tid == 0): polls g_sh->req_seq
    uint32_t last_seq = 0;
    uint64_t idle_start = mono_ns();
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        uint32_t seq = atomic_load_explicit((_Atomic uint32_t*)&g_sh->req_seq, memory_order_acquire);
        if (seq == last_seq) {
            if (mono_ns() - idle_start > 50000000ull) { // 50 ms idle -> sleep
                atomic_store_explicit(&g_keepalive_active, 0, memory_order_relaxed);
                pthread_mutex_lock(&g_wake_mu);
                atomic_store_explicit(&g_asleep, 1, memory_order_release);
                if (atomic_load_explicit((_Atomic uint32_t*)&g_sh->req_seq, memory_order_acquire) == last_seq &&
                    !atomic_load_explicit(&g_stop, memory_order_relaxed)) {
                    struct timespec ts;
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += 5000000L; // 5 ms fallback poll
                    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
                    pthread_cond_timedwait(&g_wake_cv, &g_wake_mu, &ts);
                }
                atomic_store_explicit(&g_asleep, 0, memory_order_release);
                pthread_mutex_unlock(&g_wake_mu);
            } else {
                _mm_pause();
            }
            continue;
        }
        last_seq = seq;
        atomic_store_explicit(&g_keepalive_active, 1, memory_order_relaxed);
        const uint64_t t0 = mono_ns();

        g_cur_layer = (int)g_sh->layer;
        int n_jobs = 0;
        int n_active_toks = 0;
        if (g_cur_layer < 0 || g_cur_layer >= MAX_LAYERS) {
            g_cur_n_tok = 0;
        } else if (g_sh->mode == Q4_CPU_MOE_MODE_MULTI) {
            int nt = (int)g_sh->n_tok;
            if (nt < 0) nt = 0;
            if (nt > Q4_CPU_MOE_MT_MAX) nt = Q4_CPU_MOE_MT_MAX;
            g_cur_n_tok = nt;
            for (int t = 0; t < nt; ++t) {
                uint32_t mask = g_sh->mt_mask[t];
                if (mask == 0) continue;
                g_active_toks[n_active_toks++] = (uint8_t)t;
                for (int s = 0; s < TOPK; ++s) {
                    if (!(mask & (1u << s))) continue;
                    int e = g_sh->mt_ids[t][s];
                    if (e < 0 || e >= MAX_EXPERTS) continue;
                    g_jobs[n_jobs++] = (MoeJob){ (uint8_t)t, (uint8_t)s, (int16_t)e, g_sh->mt_wts[t][s] };
                }
            }
        } else {
            g_cur_n_tok = 1;
            uint32_t mask = g_sh->slot_mask;
            if (mask == 0) mask = (1u << TOPK) - 1u;
            g_active_toks[n_active_toks++] = 0;
            for (int s = 0; s < TOPK; ++s) {
                if (!(mask & (1u << s))) continue;
                int e = g_sh->ids[s];
                if (e < 0 || e >= MAX_EXPERTS) continue;
                g_jobs[n_jobs++] = (MoeJob){ 0, (uint8_t)s, (int16_t)e, g_sh->wts[s] };
            }
        }
        g_cur_n_active_toks = n_active_toks;
        g_cur_n_jobs = n_jobs;

        // Deduplicate jobs into unique ExpertGroups (reads each uncached expert ONCE from DDR5 across all B tokens!)
        int n_groups = 0;
        if (g_cur_n_tok == 1) {
            for (int j = 0; j < n_jobs; ++j) {
                ExpertGroup* grp = &g_groups[n_groups++];
                grp->expert = g_jobs[j].expert;
                grp->n_toks = 1;
                grp->toks[0] = 0;
                grp->job_idx[0] = (uint8_t)j;
                grp->weights[0] = g_jobs[j].weight;
            }
        } else {
            for (int j = 0; j < n_jobs; ++j) {
                const int16_t e = g_jobs[j].expert;
                int found = -1;
                for (int gi = 0; gi < n_groups; ++gi) {
                    if (g_groups[gi].expert == e && g_groups[gi].n_toks < Q4_CPU_MOE_MT_MAX) {
                        found = gi;
                        break;
                    }
                }
                if (found >= 0) {
                    ExpertGroup* grp = &g_groups[found];
                    int m = grp->n_toks++;
                    grp->toks[m] = g_jobs[j].tok;
                    grp->job_idx[m] = (uint8_t)j;
                    grp->weights[m] = g_jobs[j].weight;
                    grp->total_wt += g_jobs[j].weight;
                } else {
                    ExpertGroup* grp = &g_groups[n_groups++];
                    grp->expert = e;
                    grp->n_toks = 1;
                    grp->toks[0] = g_jobs[j].tok;
                    grp->job_idx[0] = (uint8_t)j;
                    grp->weights[0] = g_jobs[j].weight;
                    grp->total_wt = g_jobs[j].weight;
                }
            }

            // Optional cache-aware MoE-Spec budgeting (only applies to uncached CPU experts during B > 1 verify!)
            if (g_moe_spec_budget > 0 || g_moe_spec_min_wt > 0.0f) {
                atomic_fetch_add_explicit(&g_stat_groups_orig, (uint64_t)n_groups, memory_order_relaxed);
                for (int a = 1; a < n_groups; ++a) {
                    ExpertGroup key = g_groups[a];
                    int b = a - 1;
                    while (b >= 0 && g_groups[b].total_wt < key.total_wt) {
                        g_groups[b + 1] = g_groups[b];
                        --b;
                    }
                    g_groups[b + 1] = key;
                }
                if (g_moe_spec_min_wt > 0.0f) {
                    int keep = 0;
                    while (keep < n_groups && g_groups[keep].total_wt >= g_moe_spec_min_wt) ++keep;
                    n_groups = keep;
                }
                if (g_moe_spec_budget > 0 && n_groups > g_moe_spec_budget) {
                    n_groups = g_moe_spec_budget;
                }
                atomic_fetch_add_explicit(&g_stat_groups_kept, (uint64_t)n_groups, memory_order_relaxed);
            }

            // Sort descending by n_toks so heaviest multi-token groups start first for tight tail load balance!
            for (int a = 1; a < n_groups; ++a) {
                ExpertGroup key = g_groups[a];
                int b = a - 1;
                while (b >= 0 && g_groups[b].n_toks < key.n_toks) {
                    g_groups[b + 1] = g_groups[b];
                    --b;
                }
                g_groups[b + 1] = key;
            }
        }
        g_cur_n_groups = n_groups;
        atomic_store_explicit(&g_keepalive_pause, (g_cur_n_tok > 1) ? 1 : 0, memory_order_relaxed);

        if (n_jobs > 0 && n_groups > 0) {
            atomic_store_explicit(&g_xquant_done, 0, memory_order_relaxed);
            atomic_store_explicit(&g_up_next, 0, memory_order_relaxed);
            atomic_store_explicit(&g_phase1_done, 0, memory_order_relaxed);
            atomic_store_explicit(&g_phase2_done, 0, memory_order_relaxed);
            atomic_store_explicit(&g_quant_done, 0, memory_order_relaxed);
            atomic_store_explicit(&g_down_next, -1, memory_order_relaxed);
            atomic_store_explicit(&g_done_cnt, 0, memory_order_relaxed);

            // Wake workers (zero-mutex fast path when workers are already spinning!)
            uint32_t next_g = atomic_load_explicit(&g_gen, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_gen, next_g, memory_order_seq_cst);
            if (atomic_load_explicit(&g_workers_asleep, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&g_wake_mu);
                pthread_cond_broadcast(&g_wake_cv);
                pthread_mutex_unlock(&g_wake_mu);
            }

            worker_exec(0);

            while (atomic_load_explicit(&g_done_cnt, memory_order_acquire) < g_n_threads - 1) {
                _mm_pause();
            }

            // Reduce partial outputs into g_sh->y (multi-token n_tok > 1 already reduced in parallel inside worker_exec!)
            if (g_sh->mode == Q4_CPU_MOE_MODE_MULTI) {
                if (g_cur_n_tok == 1 && g_sh->mt_mask[0] != 0) {
                    float* dst = g_sh->mt_y[0];
                    if (g_have_vnni) {
                        reduce_partials_avx512(dst, 0, g_n_threads);
                    } else {
                        reduce_partials_scalar(dst, 0, g_n_threads);
                    }
                }
            } else {
                float* dst = g_sh->y;
                if (g_have_vnni) {
                    reduce_partials_avx512(dst, 0, g_n_threads);
                } else {
                    reduce_partials_scalar(dst, 0, g_n_threads);
                }
            }
        } else {
            if (g_sh->mode == Q4_CPU_MOE_MODE_MULTI) {
                for (int t = 0; t < g_cur_n_tok; ++t) {
                    if (g_sh->mt_mask[t] != 0) memset(g_sh->mt_y[t], 0, HIDDEN * sizeof(float));
                }
            } else {
                memset(g_sh->y, 0, HIDDEN * sizeof(float));
            }
        }

        atomic_store_explicit((_Atomic uint32_t*)&g_sh->resp_seq, seq, memory_order_release);

        const uint64_t dt = mono_ns() - t0;
        atomic_fetch_add_explicit(&g_stat_reqs, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_stat_busy_ns, dt, memory_order_relaxed);
        uint64_t prev_max = atomic_load_explicit(&g_stat_max_ns, memory_order_relaxed);
        while (dt > prev_max && !atomic_compare_exchange_weak_explicit(&g_stat_max_ns, &prev_max, dt, memory_order_relaxed, memory_order_relaxed)) {}
        idle_start = mono_ns();
    }
    return NULL;
}

int q4_cpu_moe_start(Q4CpuMoeShared* shared_host, int n_threads, const int* cpus) {
    if (!shared_host || n_threads < 1) return -1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    g_have_vnni = detect_avx512_vnni();
    g_sh = shared_host;
    g_n_threads = n_threads;
    atomic_store(&g_stop, 0);
    atomic_store(&g_gen, 0);
    for (int i = 0; i < n_threads; ++i) {
        g_cpus[i] = cpus ? cpus[i] : i;
    }
    for (int i = 0; i < n_threads; ++i) {
        if (pthread_create(&g_threads[i], NULL, worker_loop, (void*)(intptr_t)i) != 0) {
            g_n_threads = i;
            if (i > 0) q4_cpu_moe_stop();
            g_n_threads = 0;
            return -2;
        }
    }
    const char* ka = getenv("SQUID_CPU_MOE_KEEPALIVE");
    if (ka && atoi(ka) > 0) {
        g_keepalive_gbps = atoi(ka);
        if (pthread_create(&g_keepalive_thread, NULL, keepalive_loop, NULL) == 0) {
            g_keepalive_running = 1;
        }
    }
    const char* msb = getenv("SQUID_MOE_SPEC_BUDGET");
    g_moe_spec_budget = (msb && atoi(msb) > 0) ? atoi(msb) : 0;
    const char* msw = getenv("SQUID_MOE_SPEC_MIN_WT");
    g_moe_spec_min_wt = (msw && atof(msw) > 0.0) ? (float)atof(msw) : 0.0f;
    atomic_store(&g_stat_groups_orig, 0);
    atomic_store(&g_stat_groups_kept, 0);
    if (g_moe_spec_budget > 0 || g_moe_spec_min_wt > 0.0f) {
        fprintf(stderr, "[cpu-moe] Cache-aware MoE-Spec enabled: budget=%d min_wt=%.4f\n", g_moe_spec_budget, g_moe_spec_min_wt);
    }
    return 0;
}

void q4_cpu_moe_kick(void) {
    if (atomic_load_explicit(&g_asleep, memory_order_acquire)) {
        pthread_mutex_lock(&g_wake_mu);
        pthread_cond_broadcast(&g_wake_cv);
        pthread_mutex_unlock(&g_wake_mu);
    }
}

void q4_cpu_moe_stop(void) {
    if (g_n_threads <= 0) return;
    atomic_store_explicit(&g_stop, 1, memory_order_release);
    pthread_mutex_lock(&g_wake_mu);
    pthread_cond_broadcast(&g_wake_cv);
    pthread_mutex_unlock(&g_wake_mu);
    for (int i = 0; i < g_n_threads; ++i) pthread_join(g_threads[i], NULL);
    g_n_threads = 0;
    if (g_keepalive_running) {
        pthread_join(g_keepalive_thread, NULL);
        g_keepalive_running = 0;
    }
    if (g_moe_spec_budget > 0 || g_moe_spec_min_wt > 0.0f) {
        uint64_t orig = atomic_load_explicit(&g_stat_groups_orig, memory_order_relaxed);
        uint64_t kept = atomic_load_explicit(&g_stat_groups_kept, memory_order_relaxed);
        if (orig > 0) {
            fprintf(stderr, "[cpu-moe] MoE-Spec kept %llu/%llu uncached CPU expert groups (%.1f%% kept, %.1f%% dropped)\n",
                    (unsigned long long)kept, (unsigned long long)orig,
                    100.0 * (double)kept / (double)orig,
                    100.0 * (double)(orig - kept) / (double)orig);
        }
    }
}

void q4_cpu_moe_stats(uint64_t* requests, uint64_t* busy_ns, uint64_t* max_ns) {
    if (requests) *requests = atomic_load_explicit(&g_stat_reqs, memory_order_relaxed);
    if (busy_ns) *busy_ns = atomic_load_explicit(&g_stat_busy_ns, memory_order_relaxed);
    if (max_ns) *max_ns = atomic_load_explicit(&g_stat_max_ns, memory_order_relaxed);
}
