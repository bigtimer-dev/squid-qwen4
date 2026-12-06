#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace qwen4 {

// Pinned Qwen4-35B-A3B geometry constants (verified against config.json & modeling_qwen4_moe.py)
constexpr int HIDDEN = 2048;
constexpr int HC_COUNT = 4;
constexpr int HC_DIM = HIDDEN * HC_COUNT;     // 8192
constexpr int HC_LOWRANK = 256;

constexpr int NUM_LAYERS = 40;
constexpr int FULL_ATTN_INTERVAL = 4;         // layers 3,7,11,15,19,23,27,31,35,39 (10 QSA, 30 GDN)
constexpr int NUM_GDN_LAYERS = 30;
constexpr int NUM_QSA_LAYERS = 10;
constexpr int PLE_LAYER_IDX = 1;              // 0-indexed (config.ple_layer_ids = [2], 1-indexed)
constexpr int PLE_EMBED_DIM = 2048;
constexpr int PLE_CONV_KERNEL = 4;
constexpr int PLE_CONV_DILATION = 3;          // ngram_size = 3
constexpr int PLE_CONV_STATE_LEN = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION; // 9

// Gated DeltaNet (30 layers)
constexpr int GDN_NUM_K_HEADS = 16;
constexpr int GDN_NUM_V_HEADS = 32;
constexpr int GDN_HEAD_DIM = 128;
constexpr int GDN_KEY_DIM = GDN_NUM_K_HEADS * GDN_HEAD_DIM;     // 2048
constexpr int GDN_VALUE_DIM = GDN_NUM_V_HEADS * GDN_HEAD_DIM;   // 4096
constexpr int GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;   // 8192
constexpr int GDN_CONV_KERNEL = 4;
constexpr int GDN_CONV_STATE_LEN = GDN_CONV_KERNEL - 1;         // 3
constexpr int GDN_CHUNK_SIZE = 64;

// Qwen Sparse Attention (10 layers)
constexpr int QSA_NUM_Q_HEADS = 16;
constexpr int QSA_NUM_KV_HEADS = 2;
constexpr int QSA_HEAD_DIM = 256;
constexpr int QSA_Q_DIM = QSA_NUM_Q_HEADS * QSA_HEAD_DIM;       // 4096
constexpr int QSA_QGATE_DIM = QSA_Q_DIM * 2;                    // 8192 ([Q | gate] interleaved per head)
constexpr int QSA_KV_DIM = QSA_NUM_KV_HEADS * QSA_HEAD_DIM;     // 512
constexpr int QSA_GQA_RATIO = QSA_NUM_Q_HEADS / QSA_NUM_KV_HEADS; // 8
constexpr int QSA_ROPE_DIM = 64;                                // partial_rotary_factor = 0.25 * 256
constexpr float QSA_ROPE_THETA = 10000000.0f;

// QSA Indexer (MQA with 4 Q heads, 1 K head, block-4 pooling, budget 2048 tokens = 512 blocks)
constexpr int IDX_NUM_Q_HEADS = 4;
constexpr int IDX_NUM_KV_HEADS = 1;
constexpr int IDX_HEAD_DIM = 128;
constexpr int IDX_QK_DIM = (IDX_NUM_Q_HEADS + IDX_NUM_KV_HEADS) * IDX_HEAD_DIM; // 640
constexpr int IDX_COMPRESS_RATIO = 4;
constexpr int IDX_BUDGET_TOKENS = 2048;
constexpr int IDX_BUDGET_BLOCKS = IDX_BUDGET_TOKENS / IDX_COMPRESS_RATIO; // 512

// Mixture of Experts (all 40 layers)
constexpr int NUM_EXPERTS = 256;
constexpr int TOP_K = 8;
constexpr int INTERMEDIATE = 512;
constexpr int SHARED_INTERMEDIATE = 512;

// Vocabulary
constexpr int VOCAB_SIZE = 248320;
constexpr int EOS_TOKEN = 248044;
constexpr int IM_START_TOKEN = 248045;
constexpr int IM_END_TOKEN = 248046;

constexpr float RMS_EPS = 1e-6f;
constexpr float INV_SQRT_HIDDEN = 0.02209708691207961f;     // 1/sqrt(2048)
constexpr float INV_SQRT_GDN_HD = 0.08838834764831845f;     // 1/sqrt(128)
constexpr float INV_SQRT_QSA_HD = 0.0625f;                  // 1/sqrt(256)
constexpr float INV_SQRT_IDX_HD = 0.08838834764831845f;     // 1/sqrt(128)

// Q4 KV quantization constants (group-64 per 256-dim head -> 4 groups/head, 8 scales/tok)
constexpr int KV_Q4_GROUP = 64;
constexpr int KV_Q4_GROUPS_PER_HEAD = QSA_HEAD_DIM / KV_Q4_GROUP; // 4
constexpr int KV_Q4_SCALES_PER_TOK = QSA_NUM_KV_HEADS * KV_Q4_GROUPS_PER_HEAD; // 8

// Decode cache slot tag bits (matching squid5090 decode_cache.zig)
constexpr int32_t MOE_HOST_TAG  = 1 << 16;
constexpr int32_t MOE_BANK2_TAG = 1 << 17;
constexpr int32_t MOE_TAIL_TAG  = 1 << 18;

constexpr bool is_full_attn_layer(int layer) {
    return ((layer + 1) % FULL_ATTN_INTERVAL) == 0;
}

enum class WeightKind : uint8_t {
    BF16  = 0,
    FP8   = 1,
    NVFP4 = 2,
};

enum class KVFormat : uint8_t {
    BF16   = 0,
    FP8    = 1,
    Q4     = 2,
    WHT_Q4 = 3,
};

struct SampleConfig {
    float inv_temp;
    float top_p;
    int32_t top_k;
    float min_p;
    uint64_t seed;
    float presence_penalty;
    int32_t n_extra_seen;
    const uint32_t* seen_bits;
    int32_t extra_seen[8];
};
static_assert(sizeof(SampleConfig) == 72, "SampleConfig ABI mismatch with Zig CSampleConfig");

#define Q4_CUDA_CHECK(call)                                                               \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err__));                                           \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

} // namespace qwen4
