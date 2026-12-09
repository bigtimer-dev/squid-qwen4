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

// Compact 64-byte 1-fork diffusion tree metadata (fits inside existing 256B aligned scalar slots -> 0 extra VRAM!)
// - Straight chain: fork_pos = -1, trunk_len = 7, branch_len = 0, parent={-1,0..6}, pos_off={0..7}, attn_mask={0x01..0xFF}
// - 1-Fork tree:    fork_pos = f in [0..5], trunk_len = T in [4..6], branch_len = 7 - T (>= 1), b0 = T + 1
struct TreeMeta {
    int32_t fork_pos;      // -1 = straight chain; 0..5 = fork slot f
    int32_t trunk_len;     // T in [4..6] when forked; 7 when straight chain (trunk slots 0..T)
    int32_t branch_len;    // 7 - T (1..3) when forked; 0 when straight chain (branch slots T+1..7)
    float   tree_gain;     // Expected extra accepted tokens over straight 7-token chain (for M4 adaptive_k)
    int8_t  parent[8];     // Parent slot index (-1 for root 0; t-1 on trunk; f for b0; b0+j-1 on branch)
    int8_t  pos_off[8];    // Position offset from base_pos (trunk t -> t; branch b0+j -> f+1+j)
    uint8_t attn_mask[8];  // 8-bit causal ancestor mask within slots 0..7
    int8_t  lat_step[8];   // DFlash2 lattice step 0..6 for draft slot s=1..7 (-1 for root 0)
    int32_t _pad[4];       // Pad to 64 bytes (1 cache line)
};
static_assert(sizeof(TreeMeta) == 64, "TreeMeta ABI mismatch with Zig CTreeMeta");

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
