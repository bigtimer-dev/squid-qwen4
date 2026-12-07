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

// Loop4-HC v3.0 pre-folded Depth-AttnRes bridges (all FP32 on [B, 8192] HC stream)
struct Loop4HCEntryWeights {
    const float* q_proj;        // [4, 64, 2048] FP32 (transposed at load for coalesced dot)
    const float* k_proj;        // [4, 64, 2048] FP32 (transposed at load)
    const float* q_horizon_emb; // [4, 64] FP32 (pre-folded q_pass + q_rem)
    const float* slot_biases;   // [3, 4] FP32 ([anchor_bias, slot_bias[0], slot_bias[1]])
    const float* norm_s_w1;     // [4, 2048] FP32 (1.0 + norm_s.weight)
    const float* norm_a_w1;     // [4, 2048] FP32 (1.0 + norm_a.weight)
    const float* entry_a;       // [128, 16384] FP32 (row-major)
    const float* entry_b;       // [8192, 128] FP32 (row-major)
    const float* g_open_eff;    // [4, 2048] FP32 (tanh(base + pass + rem))
    const float* g_mix_eff;     // [4, 2048] FP32 (tanh(base + pass + rem))
};

struct Loop4HCMixerWeights {
    const float* q_proj;        // [4, 64, 2048] FP32 (transposed at load)
    const float* k_proj;        // [4, 64, 2048] FP32 (transposed at load)
    const float* q_horizon_emb; // [4, 64] FP32
    const float* slot_biases;   // [3, 4] FP32 ([self_bias, slot_bias[0], slot_bias[1]])
    const float* norm_w1;       // [4, 2048] FP32 (1.0 + norm.weight)
    const float* mix_a;         // [128, 8192] FP32 (row-major)
    const float* mix_b;         // [8192, 128] FP32 (row-major)
    const float* g_state_eff;   // [4, 2048] FP32 (tanh(base + pass + rem))
    const float* gamma_eff;     // [4, 2048] FP32 (tanh(base + pass + rem))
};

// Lightweight zero-init SwiGLU MTP residual adapter for Loop4-HC decode speed
struct Loop4HCMtpAdapterWeights {
    int32_t enabled;
    int32_t inter_dim;          // e.g. 512
    const void* norm_m_f16;     // [2048] FP16 (1.0 + w)
    const void* norm_t_f16;     // [2048] FP16 (1.0 + w)
    const void* w_gate_f16;     // [inter_dim, 4096] FP16
    const void* w_up_f16;       // [inter_dim, 4096] FP16
    const void* w_down_f16;     // [2048, inter_dim] FP16
};

// DFlash 2 parallel block-8 draft model (RadixArk/Qwen4-35B-A3B-Dflash2)
struct DFlash2ConvWeights {
    const void* base_kernel;    // BF16 [2, 2, 2048] ([side, tap, channel])
    LinearWeight kernel_proj;   // [512, 2048] ([2*2*128, 2048])
};

struct DFlash2LayerWeights {
    const void* input_ln;       // BF16 [2048] (1-centered standard RMSNorm)
    const void* post_attn_ln;   // BF16 [2048] (1-centered standard RMSNorm)
    LinearWeight q_proj;        // [2048, 2048]
    LinearWeight k_proj;        // [256, 2048]
    LinearWeight v_proj;        // [256, 2048]
    LinearWeight o_proj;        // [2048, 2048]
    const void* q_norm;         // BF16 [128] (1-centered standard RMSNorm)
    const void* k_norm;         // BF16 [128] (1-centered standard RMSNorm)
    LinearWeight gate_proj;     // [6144, 2048]
    LinearWeight up_proj;       // [6144, 2048]
    LinearWeight down_proj;     // [2048, 6144]
    DFlash2ConvWeights attn_conv;
    DFlash2ConvWeights mlp_conv;
};

struct DFlash2Weights {
    uint8_t loaded;
    LinearWeight fc;            // [2048, 10240]
    const void* hidden_norm;    // BF16 [2048] (1-centered)
    const void* final_norm;     // BF16 [2048] (1-centered)
    LinearWeight sel_hidden_proj; // [256, 2048]
    const void* pred_codebook;  // BF16 [248320, 256] (mapped pinned host RAM!)
    const void* succ_codebook;  // BF16 [248320, 256] (mapped pinned host RAM!)
    DFlash2LayerWeights layers[5];
};

} // namespace qwen4
