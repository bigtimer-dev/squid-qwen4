// AVX-512 VNNI CPU expert compute for Qwen4-35B-A3B decode & multi-token verify.
// Shared between cuda/qwen4/ and src/qwen4/.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    Q4_CPU_MOE_MODE_FULL = 0,  // B = 1: x -> y for experts in slot_mask (or all 8 if slot_mask == 0)
    Q4_CPU_MOE_MODE_MULTI = 1, // B = 1..8: mt_x[t] -> mt_y[t] with per-token mt_mask[t]
};

#define Q4_CPU_MOE_HIDDEN 2048
#define Q4_CPU_MOE_INTER 512
#define Q4_CPU_MOE_TOPK 8
#define Q4_CPU_MOE_NUM_LAYERS 41
#define Q4_CPU_MOE_NUM_EXPERTS 256
#define Q4_CPU_MOE_MT_MAX 8

// Lives in mapped pinned host memory. Request and response sit on separate 4 KiB pages.
typedef struct Q4CpuMoeShared {
    // ---- GPU -> CPU (request) ----
    uint32_t req_seq;          // written last after __threadfence_system
    uint32_t layer;
    uint32_t mode;
    uint32_t slot_mask;        // bit k set => CPU computes slot k; 0 => all 8 slots
    int32_t ids[Q4_CPU_MOE_TOPK];
    float wts[Q4_CPU_MOE_TOPK];
    uint16_t x[Q4_CPU_MOE_HIDDEN] __attribute__((aligned(64))); // fp16 MoE input

    // ---- CPU -> GPU (response) ----
    float y[Q4_CPU_MOE_HIDDEN] __attribute__((aligned(4096)));
    uint32_t resp_seq __attribute__((aligned(64)));

    // ---- Multi-token verify / short prefill (GPU -> CPU) ----
    uint32_t n_tok __attribute__((aligned(4096)));
    uint32_t mt_mask[Q4_CPU_MOE_MT_MAX];
    int32_t mt_ids[Q4_CPU_MOE_MT_MAX][Q4_CPU_MOE_TOPK];
    float mt_wts[Q4_CPU_MOE_MT_MAX][Q4_CPU_MOE_TOPK];
    uint16_t mt_x[Q4_CPU_MOE_MT_MAX][Q4_CPU_MOE_HIDDEN] __attribute__((aligned(64)));

    // ---- Multi-token response (CPU -> GPU) ----
    float mt_y[Q4_CPU_MOE_MT_MAX][Q4_CPU_MOE_HIDDEN] __attribute__((aligned(4096)));
} Q4CpuMoeShared;

int q4_cpu_moe_available(void);
void q4_cpu_moe_set_layer(
    int layer,
    const uint8_t* w13_codes,
    const uint8_t* w13_scales,
    const float* es13_pair, // [256 * 2]: {es_gate, es_up} per expert
    const uint8_t* w2_codes,
    const uint8_t* w2_scales,
    const float* es2        // [256]
);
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
);
int q4_cpu_moe_start(Q4CpuMoeShared* shared_host, int n_threads, const int* cpus);
void q4_cpu_moe_kick(void);
void q4_cpu_moe_stop(void);
void q4_cpu_moe_stats(uint64_t* requests, uint64_t* busy_ns, uint64_t* max_ns);
size_t q4_cpu_moe_shared_bytes(void);
const char* q4_cpu_moe_kernel_name(void);
void q4_cpu_moe_reference(int layer, const uint16_t* x16, const int32_t* ids, const float* wts, float* y_out);

#ifdef __cplusplus
}
#endif
