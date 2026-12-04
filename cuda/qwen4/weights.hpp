#pragma once

#include "config.hpp"
#include <cstdint>

namespace qwen4 {

struct LinearWeight {
    uint8_t kind;        // 0=BF16, 1=FP8, 2=NVFP4
    int32_t rows;
    int32_t cols;
    const void* data;
    const uint8_t* scales;     // NVFP4 E4M3 [rows, cols/16]
    const float* row_scales;   // FP8 per-row F32 [rows]
    float global_scale;        // NVFP4 tensor scale
};

// Stacked [256] NVFP4 expert bank.
// For w13: rows = 2*INTER = 1024 ([gate(512) | up(512)]), cols = 2048,
//   expert_scales_pair has [256 * 2] floats = {es_gate, es_up}.
// For w2:  rows = 2048, cols = 512,
//   expert_scales has [256] floats.
struct ExpertBank {
    int32_t rows;
    int32_t cols;
    const uint8_t* data;
    const uint8_t* scales;
    const float* expert_scales; // [256*2] for w13, [256] for w2
};

struct HyperConnWeights {
    const void* hc_norm;      // BF16 [8192]
    LinearWeight down;        // [256, 8192]
    LinearWeight up;          // [8192, 256]
    const void* inject;       // BF16 [4, 8192] (null for final mixer)
};

struct GdnWeights {
    LinearWeight in_proj_qkv; // [8192, 2048]
    LinearWeight in_proj_z;   // [4096, 2048]
    const void* in_proj_a;    // BF16 [32, 2048]
    const void* in_proj_b;    // BF16 [32, 2048]
    const void* conv1d;       // BF16 [8192, 4]
    const float* a_log;       // FP32 [32] (converted at load for accuracy!)
    const float* dt_bias;     // FP32 [32]
    const void* norm;         // BF16 [128] (1-centered, standard weight!)
    LinearWeight out_proj;    // [2048, 4096]
};

struct QsaWeights {
    LinearWeight q_proj;      // [8192, 2048] ([Q | gate] interleaved per head)
    LinearWeight k_proj;      // [512, 2048]
    LinearWeight v_proj;      // [512, 2048]
    LinearWeight o_proj;      // [2048, 4096]
    const void* q_norm;       // BF16 [256] (zero-centered 1+w)
    const void* k_norm;       // BF16 [256] (zero-centered 1+w)
    // QSA Indexer (kept BF16 — only 2.5 MiB/layer!)
    const void* idx_qk_proj;  // BF16 [640, 2048]
    const void* idx_q_norm;   // BF16 [128] (zero-centered 1+w)
    const void* idx_k_norm;   // BF16 [128] (zero-centered 1+w)
};

struct PleLayerWeights {
    const void* key_proj;     // BF16 [8192, 2048]
    const void* value_proj;   // BF16 [2048, 2048]
    const void* norm_key;     // BF16 [8192]
    const void* norm_query;   // BF16 [8192]
    const void* norm_conv;    // BF16 [8192]
    const void* conv1d;       // BF16 [8192, 4]
};

struct LayerWeights {
    uint8_t is_full_attn;
    uint8_t on_host;          // 1 if w13/w2 live in pinned host RAM
    HyperConnWeights attn_hc;
    HyperConnWeights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    const void* router_w;     // BF16 [256, 2048]
    LinearWeight shared_gate; // [512, 2048]
    LinearWeight shared_up;   // [512, 2048]
    LinearWeight shared_down; // [2048, 512]
    const void* shared_s_gate;// BF16 [2048]
    ExpertBank w13;
    ExpertBank w2;
};

struct MtpWeights {
    uint8_t loaded;
    const void* pre_fc_norm_embed;  // BF16 [2048]
    const void* pre_fc_norm_hidden; // BF16 [2048]
    LinearWeight fc_embed;          // [2048, 2048]
    LinearWeight fc_hidden;         // [2048, 2048]
    LayerWeights layer;             // 1 QSA + MoE layer
    HyperConnWeights final_hc;      // final mixer before shared lm_head
};

} // namespace qwen4
