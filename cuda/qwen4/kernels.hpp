#pragma once

#include "config.hpp"
#include "weights.hpp"
#include "../../cpu/cpu_moe_qwen4.h"
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// ---- Runtime / Memory / Stream / Graph / cuBLAS Helpers ----
int q4_cuda_set_device(int dev);
int q4_cuda_get_mem_info(uint64_t* free_bytes, uint64_t* total_bytes);
int q4_cuda_malloc(void** ptr, size_t bytes);
int q4_cuda_free(void* ptr);
int q4_cuda_malloc_host_pinned(void** ptr, size_t bytes, unsigned int flags);
int q4_cuda_free_host(void* ptr);
int q4_cuda_host_get_device_pointer(void** dev_ptr, void* host_ptr);
int q4_cuda_malloc_host_thp(void** host_ptr, void** dev_ptr, size_t bytes);
int q4_cuda_free_host_thp(void* host_ptr, size_t bytes);
int q4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes);
int q4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes);
int q4_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream);
int q4_cuda_memset_async(void* dst, int val, size_t bytes, void* stream);
int q4_cuda_stream_create(void** stream);
int q4_cuda_stream_destroy(void* stream);
int q4_cuda_stream_sync(void* stream);
int q4_cuda_device_sync(void);
int q4_cuda_event_create(void** ev);
int q4_cuda_event_destroy(void* ev);
int q4_cuda_event_record(void* ev, void* stream);
int q4_cuda_event_query(void* ev);
int q4_cuda_stream_wait_event(void* stream, void* ev);
int q4_cuda_graph_begin_capture(void* stream);
int q4_cuda_graph_end_capture(void* stream, void** graph_out);
int q4_cuda_graph_instantiate(void** exec_out, void* graph);
int q4_cuda_graph_launch(void* exec, void* stream);
int q4_cuda_graph_destroy(void* graph);
int q4_cuda_graph_exec_destroy(void* exec);

// ---- Load-time Weight Packers ----
void q4_pack_bf16_to_fp8(const void* src_bf16, void* dst_fp8, float* dst_row_scales, int rows, int cols);
float q4_pack_bf16_to_nvfp4(const void* src_bf16, void* dst_u8, uint8_t* dst_scales, float* d_amax, int rows, int cols);
void q4_pack_bf16_to_nvfp4_with_scale(const void* src_bf16, void* dst_u8, uint8_t* dst_scales, int rows, int cols, float global_scale);
void q4_convert_bf16_to_f32(const void* src_bf16, float* dst_f32, int n, void* stream);

// ---- Embedding, Linear, Sampling ----
void q4_embed_init_hc(
    const void* embed_bf16,   // [248320, 2048] (VRAM or mapped pinned host)
    const int32_t* token_ids, // [B] device pointer
    float* hc_state,          // [B, 4, 2048] FP32
    int B,
    void* stream
);

void q4_hc_set_from_f32(
    float* hc_state,          // [n_tokens, 4, 2048] FP32
    const float* emb_f32,     // [n_tokens, 2048] FP32
    int n_tokens,
    void* stream
);

void q4_f32_to_f16(const float* src, void* dst_f16, int n, void* stream);

void q4_linear_forward(
    const qwen4::LinearWeight* w,
    const void* x_f16,   // [B, K] FP16
    float* y_f32,        // [B, N] FP32
    void* scratch_f16,   // [N * K] temp for dequantized GEMM when B > 8 (or tiled)
    int B,
    int add_residual,
    void* stream
);

void q4_linear_forward_pair(
    const qwen4::LinearWeight* w0, float* y0_f32,
    const qwen4::LinearWeight* w1, float* y1_f32,
    const void* x_f16, void* scratch_f16, int B, void* stream
);

void q4_linear_forward_triple(
    const qwen4::LinearWeight* w0, float* y0_f32,
    const qwen4::LinearWeight* w1, float* y1_f32,
    const qwen4::LinearWeight* w2, float* y2_f32,
    const void* x_f16, void* scratch_f16, int B, void* stream
);

void q4_linear_bf16_raw(
    const void* w_bf16,  // [N, K] BF16
    const void* x_f16,   // [B, K] FP16
    float* y_f32,        // [B, N] FP32
    int N, int K, int B,
    int add_residual,
    void* stream
);

void q4_lora_add(
    const float* a_f32,  // [R, K] FP32
    const float* b_f32,  // [N, R] FP32
    const void* x_f16,   // [B, K] FP16
    float* tmp_f32,      // [B, R] FP32 scratch
    float* y_f32,        // [B, N] FP32 (in-place +=)
    int N, int K, int R, int B,
    float scale,
    void* stream
);

void q4_sample_logits(
    const float* logits,       // [B, VOCAB_SIZE]
    const qwen4::SampleConfig* cfg_dev,
    int32_t* out_tokens,       // [B]
    int B,
    int vocab_size,
    void* stream
);

// ---- Hyper-Connections & Layer-1 PLE ----
void q4_hc_pre_mix(
    const qwen4::HyperConnWeights* hc,
    const float* H_in,          // [B, 8192] FP32
    void* h_norm_f16,           // [B, 8192] FP16 scratch
    float* mid_f32,             // [B, 256] FP32 scratch
    void* mid_f16,              // [B, 256] FP16 scratch
    float* up_f32,              // [B, 8192] FP32 scratch
    void* x_out_f16,            // [B, 2048] FP16 output
    float* inj_out_f32,         // [B, 4] FP32 output (null for final mixer)
    void* gemm_scratch,
    int B,
    void* stream
);

void q4_hc_post_combine(
    float* H_inout,             // [B, 8192] FP32
    const float* block_out,     // [B, 2048] FP32
    const float* inj_weights,   // [B, 4] FP32
    int B,
    void* stream
);

void q4_ple_layer_forward(
    const qwen4::PleLayerWeights* ple,
    const void* ple_emb_f16,    // [B, 2048] FP16 (from ple_reader)
    float* H_inout,             // [B, 8192] FP32
    float* conv_state_f32,      // [9, 8192] FP32 ring/history state
    float* scratch_f32,         // >= B * 47,104 floats
    int B,
    void* stream
);

void q4_ple_layer_forward_oop(
    const qwen4::PleLayerWeights* ple,
    const void* ple_emb_f16,    // [B, 2048] FP16 (mapped pinned host buffer!)
    float* H_inout,             // [B, 8192] FP32
    const float* conv_state_in, // [9, 8192] FP32
    float* conv_state_out,      // [9, 8192] FP32 (may alias conv_state_in)
    float* saved_norm_gated,    // optional [B, 8192] FP32 for speculative rollback
    const qwen4::TreeMeta* tree_meta, // optional 1-fork tree metadata
    float* scratch_f32,         // >= B * 47,104 floats FP32
    int B,
    void* stream
);

void q4_ple_conv_advance(
    const float* saved_norm_gated, // [B, 8192] FP32
    float* conv_state_f32,         // [9, 8192] FP32
    int n_commit,
    void* stream
);

void q4_ple_conv_advance_tree(
    const float* saved_norm_gated, // [B, 8192] FP32
    float* conv_state_f32,         // [9, 8192] FP32
    int n_prefix,
    int b0,
    int m_branch,
    void* stream
);

// ---- Gated DeltaNet (30 layers) ----
void q4_gdn_conv1d_silu(
    const float* qkv_in,        // [B, 8192] FP32
    const void* conv_w_bf16,    // [8192, 4] BF16
    float* conv_state_f32,      // [3, 8192] FP32
    float* qkv_out,             // [B, 8192] FP32
    int B,
    void* stream
);

void q4_gdn_conv1d_silu_oop(
    const float* qkv_in,        // [B, 8192] FP32
    const void* conv_w_bf16,    // [8192, 4] BF16
    const float* conv_state_in, // [3, 8192] FP32
    float* conv_state_out,      // [3, 8192] FP32
    float* qkv_out,             // [B, 8192] FP32
    const qwen4::TreeMeta* tree_meta, // optional 1-fork tree metadata
    int B,
    void* stream
);

void q4_gdn_conv1d_advance(
    const float* qkv_in,        // [B, 8192] FP32
    float* conv_state_f32,      // [3, 8192] FP32
    int n_commit,
    void* stream
);

void q4_gdn_conv1d_advance_tree(
    const float* qkv_in,        // [B, 8192] FP32
    float* conv_state_f32,      // [3, 8192] FP32
    int n_prefix,
    int b0,
    int m_branch,
    void* stream
);

void q4_gdn_compute_gates(
    const float* a_in,          // [B, 32] FP32
    const float* b_in,          // [B, 32] FP32
    const float* a_log,         // [32] FP32
    const float* dt_bias,       // [32] FP32
    float* g_out,               // [B, 32] FP32
    float* beta_out,            // [B, 32] FP32
    int B,
    void* stream
);

void q4_gdn_step(
    const float* qkv_conv,      // [B, 8192] FP32 ([Q(2048)|K(2048)|V(4096)])
    const float* g_in,          // [B, 32] FP32
    const float* beta_in,       // [B, 32] FP32
    const float* z_in,          // [B, 4096] FP32
    const void* norm_w_bf16,    // [128] BF16 (1-centered!)
    float* ssm_state_f32,       // [32, 128, 128] FP32
    void* out_f16,              // [B, 4096] FP16 (input to out_proj)
    float* scratch_f32,         // chunked prefill scratch when B > 8
    int B,
    void* stream
);

void q4_gdn_step_oop(
    const float* qkv_conv,      // [B, 8192] FP32
    const float* g_in,          // [B, 32] FP32
    const float* beta_in,       // [B, 32] FP32
    const float* z_in,          // [B, 4096] FP32
    const void* norm_w_bf16,    // [128] BF16
    const float* ssm_state_in,  // [32, 128, 128] FP32
    float* ssm_state_out,       // [32, 128, 128] FP32
    void* out_f16,              // [B, 4096] FP16
    float* scratch_f32,
    const qwen4::TreeMeta* tree_meta, // optional 1-fork tree metadata
    float* fork_ssm_tmp,        // optional [32, 128, 128] FP32 temp buffer (aliased to logits_f32!)
    int B,
    void* stream
);

void q4_gdn_ssm_replay(
    const float* qkv_conv,      // [B, 8192] FP32
    const float* g_in,          // [B, 32] FP32
    const float* beta_in,       // [B, 32] FP32
    float* ssm_state_f32,       // [32, 128, 128] FP32 (updated in-place by n_commit steps)
    int n_commit,
    void* stream
);

void q4_gdn_ssm_replay_tree(
    const float* qkv_conv,      // [B, 8192] FP32
    const float* g_in,          // [B, 32] FP32
    const float* beta_in,       // [B, 32] FP32
    float* ssm_state_f32,       // [32, 128, 128] FP32 (updated along [0..n_prefix-1] then [b0..b0+m_branch-1])
    int n_prefix,
    int b0,
    int m_branch,
    void* stream
);

// ---- Qwen Sparse Attention (10 layers) ----
void q4_qsa_prep_store_kv(
    const float* q_gate_in,     // [B, 8192] FP32 ([16, 512] interleaved [Q(256)|gate(256)])
    const float* k_in,          // [B, 512] FP32
    const float* v_in,          // [B, 512] FP32
    const void* q_norm_bf16,    // [256] BF16 (zero-centered 1+w)
    const void* k_norm_bf16,    // [256] BF16 (zero-centered 1+w)
    float* q_out,               // [B, 16, 256] FP32
    float* gate_out,            // [B, 4096] FP32
    void* k_cache,              // [max_ctx, 512] in kv_format (VRAM or mapped pinned host!)
    void* v_cache,              // [max_ctx, 512] in kv_format
    void* k_scales,             // FP16 scales for FP8/Q4 (nullable for BF16)
    void* v_scales,
    const int32_t* pos_dev,     // device pointer to [kv_pos, rope_pos] (for CUDA graphs!)
    int pos_host,               // >= 0 overrides pos_dev[0] (for prefill)
    int rope_pos_host,          // >= 0 overrides pos_dev[1] (for prefill)
    const int32_t* mrope_pos_dev, // optional [B, 3] (t, h, w) for chunks containing vision tokens
    int B,
    int kv_format,              // 0=BF16, 1=FP8, 2=Q4
    void* stream
);

void q4_qsa_prep_store_kv_tree(
    const float* q_gate_in,
    const float* k_in,
    const float* v_in,
    const void* q_norm_bf16,
    const void* k_norm_bf16,
    float* q_out,
    float* gate_out,
    void* k_cache,
    void* v_cache,
    void* k_scales,
    void* v_scales,
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* mrope_pos_dev,
    const qwen4::TreeMeta* tree_meta,
    int B,
    int kv_format,
    void* stream
);

void q4_qsa_indexer_and_select(
    const float* idx_qk_in,     // [B, 640] FP32 ([Q(512) | K(128)])
    const void* q_norm_bf16,    // [128] BF16 (zero-centered 1+w)
    const void* k_norm_bf16,    // [128] BF16 (zero-centered 1+w)
    float* idx_tail_k,          // [4, 128] FP32 running tail buffer (per QSA layer)
    int32_t* idx_tail_pos,      // [4, 3] (t, h, w) token positions of tail
    void* idx_k_pool_fp8,       // [max_blocks, 128] FP8 E4M3 compressed block keys
    float* idx_k_pool_scales,   // [max_blocks] FP32 per-block scale
    float* scores_scratch,      // [B, max_blocks] FP32
    int32_t* topk_blocks_out,   // [B, 512] selected block indices (-1 padded)
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* mrope_pos_dev,
    int B,
    int max_blocks,
    void* stream
);

void q4_qsa_indexer_and_select_tree(
    const float* idx_qk_in,
    const void* q_norm_bf16,
    const void* k_norm_bf16,
    float* idx_tail_k,
    int32_t* idx_tail_pos,
    void* idx_k_pool_fp8,
    float* idx_k_pool_scales,
    float* scores_scratch,
    int32_t* topk_blocks_out,
    const int32_t* pos_dev,
    int pos_host,
    int rope_pos_host,
    const int32_t* mrope_pos_dev,
    const qwen4::TreeMeta* tree_meta,
    void* branch_kpool_scratch, // >= 528 bytes scratch (aliased to ab.qkv_buf!)
    int B,
    int max_blocks,
    void* stream
);

void q4_qsa_indexer_update_kpool_only(
    const float* idx_qk_in,     // [B, 640] FP32
    const void* k_norm_bf16,    // [128] BF16 (zero-centered 1+w)
    float* idx_tail_k,          // [4, 128] FP32
    int32_t* idx_tail_pos,      // [4, 3]
    void* idx_k_pool_fp8,       // [max_blocks, 128]
    float* idx_k_pool_scales,   // [max_blocks]
    int pos_host,
    int rope_pos_host,
    int B,
    int max_blocks,
    void* stream
);

void q4_qsa_indexer_update_kpool_tree(
    const float* idx_qk_in,
    const void* k_norm_bf16,
    float* idx_tail_k,
    int32_t* idx_tail_pos,
    void* idx_k_pool_fp8,
    float* idx_k_pool_scales,
    int pos_host,
    int rope_pos_host,
    int n_prefix,
    int b0,
    int m_branch,
    int max_blocks,
    void* stream
);

void q4_qsa_compact_branch_kv(
    void* k_cache,
    void* v_cache,
    void* k_scales,
    void* v_scales,
    int base_kv,
    int fork_pos,
    int b0,
    int m_branch,
    int kv_format,
    void* stream
);

void q4_qsa_attention(
    const float* q_in,          // [B, 16, 256] FP32
    const float* gate_in,       // [B, 4096] FP32
    const void* k_cache,
    const void* v_cache,
    const void* k_scales,
    const void* v_scales,
    const int32_t* topk_blocks, // [B, 512] selected compressed blocks
    const int32_t* pos_dev,
    int pos_host,
    int B,
    int kv_format,
    void* o_gated_f16,          // [B, 4096] FP16 (o * sigmoid(gate), ready for o_proj!)
    float* split_scratch,       // FlashDecoding split workspace
    void* stream
);

void q4_qsa_attention_tree(
    const float* q_in,
    const float* gate_in,
    const void* k_cache,
    const void* v_cache,
    const void* k_scales,
    const void* v_scales,
    const int32_t* topk_blocks,
    const int32_t* pos_dev,
    int pos_host,
    const qwen4::TreeMeta* tree_meta,
    int B,
    int kv_format,
    void* o_gated_f16,
    float* split_scratch,
    void* stream
);

// ---- Sparse MoE (40 layers, GPU + CPU AVX-512 + Decode Cache + Prefill Staging) ----
void q4_moe_router_topk8(
    const void* router_w_bf16,  // [256, 2048] BF16
    const void* x_f16,          // [B, 2048] FP16
    int32_t* topk_ids,          // [B, 8]
    float* topk_wts,            // [B, 8]
    int B,
    void* stream
);

void q4_moe_shared_expert(
    const qwen4::LinearWeight* w_gate,
    const qwen4::LinearWeight* w_up,
    const qwen4::LinearWeight* w_down,
    const void* w_sgate_bf16,   // [2048] BF16
    const void* x_f16,          // [B, 2048] FP16
    float* act_f32,             // [B, 512] scratch
    void* act_f16,              // [B, 512] scratch
    float* y_out_f32,           // [B, 2048] FP32
    void* gemm_scratch,
    int B,
    void* stream
);

// GPU NVFP4 MoE forward (handles both VRAM-resident banks and decode-cached slots!)
// If `slot_map != nullptr`, slot_map[e] encodes:
//   -1               -> not cached on GPU (skip on GPU; handled by CPU)
//   MOE_HOST_TAG | e -> use layer's own bank (VRAM-resident)
//   c                -> use Bank A cache slot c
//   MOE_BANK2_TAG|c  -> use Bank B cache slot c
//   MOE_TAIL_TAG |c  -> use KV-tail cache slot c
void q4_moe_gpu_experts(
    const qwen4::ExpertBank* w13,
    const qwen4::ExpertBank* w2,
    const void* x_f16,          // [B, 2048] FP16
    const int32_t* topk_ids,    // [B, 8]
    const float* topk_wts,      // [B, 8]
    const int32_t* slot_map,    // [256] nullable (null => all experts in w13/w2)
    const uint8_t* cache_w13_a, const uint8_t* cache_s13_a, const float* cache_es13_a,
    const uint8_t* cache_w2_a,  const uint8_t* cache_s2_a,  const float* cache_es2_a,
    const uint8_t* cache_w13_b, const uint8_t* cache_s13_b, const float* cache_es13_b,
    const uint8_t* cache_w2_b,  const uint8_t* cache_s2_b,  const float* cache_es2_b,
    float* act_scratch,         // [B, 8, 512] FP32
    void* act_f16_scratch,      // [B, 8, 512] FP16
    float* y_out_f32,           // [B, 2048] FP32 (accumulated into y_out_f32!)
    int B,
    int add_to_out,
    void* stream
);

// GPU <-> CPU MoE handoff (runs inside CUDA Graph!)
void q4_moe_cpu_post(
    const void* x_f16,
    const int32_t* topk_ids,
    const float* topk_wts,
    const int32_t* slot_map,    // [256] nullable: if null, CPU runs all 8; else CPU runs uncached slots
    Q4CpuMoeShared* sh_dev,
    uint32_t* seq_ctr_dev,
    uint32_t* live_counts_layer, // [256] nullable: live routing counter for dynamic Bank-A
    int layer,
    int B,
    void* stream
);

void q4_moe_cpu_wait_add(
    Q4CpuMoeShared* sh_dev,
    const uint32_t* seq_ctr_dev,
    float* y_inout_f32,         // [B, 2048] FP32
    int32_t* err_dev,
    int B,
    void* stream
);

// Cross-layer L+1 prefill PCIe expert prefetch into unused upper phase_pool (0 extra VRAM)
void q4_moe_prefill_set_next_prefetch(
    const qwen4::ExpertBank* next_w13,
    const qwen4::ExpertBank* next_w2,
    const int32_t* next_slot_map_host,
    const float* next_prior,    // nullable [256] prior scores
    void* next_pf_vram,         // top of phase_pool (disjoint from L ring & L+1 Phase B/C)
    size_t next_pf_bytes,
    int next_max_experts,       // window-matched cap (e.g. 16 GDN / 24 QSA)
    int next_on_host
);

void q4_moe_prefill_prefetch_reset(void* copy_stream);

// Prefill expert staging over PCIe (reuses persistent Bank-B VRAM experts directly with 0 PCIe traffic!)
void q4_moe_prefill_staged(
    const qwen4::ExpertBank* w13_host_dev,
    const qwen4::ExpertBank* w2_host_dev,
    const void* x_f16,          // [B, 2048] FP16
    const int32_t* topk_ids,    // [B, 8]
    const float* topk_wts,      // [B, 8]
    const int32_t* slot_map_host, // [256] nullable host slot map (Bank-B entries run directly from VRAM!)
    const uint8_t* cache_w13_b, const uint8_t* cache_s13_b,
    const uint8_t* cache_w2_b,  const uint8_t* cache_s2_b,
    const float* host_es13, const float* host_es2, // nullable host scale arrays
    void* stage_vram,           // >= 48 MiB VRAM stage buffer
    size_t stage_bytes,
    float* y_out_f32,           // [B, 2048] FP32 (accumulated)
    int B,
    int is_on_host,
    void* compute_stream,
    void* copy_stream
);

// Routing trace helper (increments route_counts[layer][e] on GPU for routing prior building)
void q4_route_trace_accum(
    const int32_t* topk_ids,    // [B, 8]
    uint32_t* counts_dev,       // [256]
    int B,
    void* stream
);

// Utility: increment device position counter inside CUDA graph
void q4_advance_pos(int32_t* pos_dev, int delta, void* stream);

// MTP fusion: H_mtp[b, s, :] = fc_hidden(norm_h(last_hc_state)[b, s, :]) + fc_embed(norm_e(embed[next_tok[b]]))
void q4_mtp_fuse_inputs(
    const void* embed_bf16,
    const int32_t* next_tok_dev,
    const float* last_hc_state, // [B, 8192] FP32 (4 HC streams from Layer 39!)
    const void* norm_e_bf16,    // [2048] BF16 (zero-centered 1+w)
    const void* norm_h_bf16,    // [8192] BF16 (zero-centered 1+w across 4 HC streams)
    const qwen4::LinearWeight* fc_embed,
    const qwen4::LinearWeight* fc_hidden,
    void* scratch_buf,          // >= B * (2048*2 + 8192*2 + 2048*4) bytes
    void* gemm_scratch,         // nullable (prefill cuBLAS scratch for B > 8)
    float* H_mtp_out,           // [B, 8192] FP32
    int B,
    int global_h_norm,          // 0 = grouped per-stream RMSNorm, 1 = global 8192 RMSNorm
    void* stream
);

// ---- Loop4-HC v3.0 Recurrent-Depth Bridges & MTP Residual Adapter ----
void q4_loop4hc_workspace_entry(
    const qwen4::Loop4HCEntryWeights* w,
    const float* anchor_hc,     // [B, 8192] FP32
    const float* prev0_hc,      // [B, 8192] FP32 (m0)
    const float* prev1_hc,      // optional [B, 8192] FP32 (m1 when num_prev == 2)
    int num_prev,               // 1 or 2
    float* out_hc,              // [B, 8192] FP32
    float* scratch_f32,         // >= B * 33024 floats (fits inside ab.ple_scratch!)
    int B,
    void* stream
);

void q4_loop4hc_cross_pass_mixer(
    const qwen4::Loop4HCMixerWeights* w,
    const float* x_hc,          // [B, 8192] FP32 (current pass layer exit)
    const float* tap0_hc,       // [B, 8192] FP32 (pass 0 tap)
    const float* tap1_hc,       // optional [B, 8192] FP32 (pass 1 tap when num_prev == 2)
    int num_prev,               // 1 or 2
    float* out_hc,              // [B, 8192] FP32 (may alias x_hc)
    float* scratch_f32,         // >= B * 24832 floats (fits inside ab.ple_scratch!)
    int B,
    void* stream
);

void q4_loop4hc_cd_hidden(
    const float* final_hc,      // [B, 8192] FP32
    const float* ref_hc,        // [B, 8192] FP32 (m0)
    float omega,
    float* out_hc,              // [B, 8192] FP32 (may alias final_hc)
    int B,
    void* stream
);

void q4_loop4hc_mtp_adapter(
    const qwen4::Loop4HCMtpAdapterWeights* w,
    void* mtp_x_inout_f16,      // [2048] FP16 (in-place residual add)
    const void* target_x_f16,   // [2048] FP16 (saved target final_hc output)
    void* scratch_buf,          // >= (4096 + inter_dim) * 2 bytes (fits in ab.ple_scratch!)
    void* stream
);

// ---- DFlash 2 Parallel Block-8 Speculative Draft Kernels ----
void q4_dflash2_capture_tap(
    const void* src_x_f16,      // [B, 2048] FP16 (target attn_hc output)
    void* dst_taps_f16,         // [max_rows, 10240] FP16 (VRAM or mapped pinned host)
    int B,
    int start_row,              // first row in src to capture (0 <= start_row < B)
    int dst_row_off,            // row offset in dst_taps_f16
    int tap_idx,                // 0..4 (for layers 20, 24, 28, 32, 36)
    void* stream
);

void q4_dflash2_rmsnorm_f32_to_f16(
    const float* x_f32,         // [B, 2048] FP32
    const void* w_bf16,         // [2048] BF16 (1-centered!)
    void* y_f16,                // [B, 2048] FP16
    int B,
    void* stream
);

void q4_dflash2_embed_block(
    const void* embed_bf16,     // [248320, 2048] BF16 (VRAM or mapped pinned host)
    const int32_t* anchor_tok_dev, // [1] device pointer
    int32_t mask_token_id,      // 248077
    const void* input_ln0_bf16, // [2048] BF16 (1-centered)
    float* residual_f32,        // [8, 2048] FP32
    void* x_f16,                // [8, 2048] FP16
    void* stream
);

void q4_dflash2_conv_prepare(
    const float* coeffs_f32,    // [8, 512] FP32 ([side=2, tap=2, group=128])
    const void* x_f16,          // [8, 2048] FP16
    const void* base_bf16,      // [2, 2, 2048] BF16
    void* y_f16,                // [8, 2048] FP16
    float* d1_out_f32,          // [8, 2, 128] FP32 (rounded via BF16)
    void* stream
);

void q4_dflash2_conv_finish_add_rmsnorm(
    const float* x_f32,         // [8, 2048] FP32
    const float* d1_f32,        // [8, 2, 128] FP32
    const void* base_bf16,      // [2, 2, 2048] BF16
    float* residual_inout_f32,  // [8, 2048] FP32
    const void* norm_w_bf16,    // [2048] BF16 (1-centered)
    void* y_f16,                // [8, 2048] FP16
    void* stream
);

void q4_dflash2_kv_store(
    const float* k_f32,         // [N, 256] FP32
    const float* v_f32,         // [N, 256] FP32
    const void* k_norm_bf16,    // [128] BF16 (1-centered)
    void* k_ring_bf16,          // [2048, 256] BF16 circular ring
    void* v_ring_bf16,          // [2048, 256] BF16 circular ring
    const int32_t* pos_dev,     // optional device pointer to start_pos
    int start_pos_host,         // >= 0 overrides pos_dev[0]
    int N,
    void* stream
);

void q4_dflash2_gqa_attn(
    float* q_inout_f32,         // [8, 2048] FP32 (in-place q_norm + RoPE!)
    float* k_draft_inout_f32,   // [8, 256] FP32 (in-place k_norm + RoPE!)
    const float* v_draft_f32,   // [8, 256] FP32
    const void* q_norm_bf16,    // [128] BF16 (1-centered)
    const void* k_norm_bf16,    // [128] BF16 (1-centered)
    const void* k_ring_bf16,    // [2048, 256] BF16
    const void* v_ring_bf16,    // [2048, 256] BF16
    const int32_t* ctx_len_dev, // [1] device pointer to current context len
    void* out_f16,              // [8, 2048] FP16
    void* stream
);

void q4_dflash2_swiglu(
    const float* gate_f32,      // [8, 6144] FP32
    const float* up_f32,        // [8, 6144] FP32
    void* out_f16,              // [8, 6144] FP16
    void* stream
);

void q4_dflash2_topk16(
    const float* logits_f32,    // [7, vocab_size] FP32
    float* pool_v_scratch,      // [7, 128 * 16] FP32
    int32_t* pool_i_scratch,    // [7, 128 * 16] INT32
    int32_t* cand_ids_out,      // [7, 16] INT32
    float* unary_logits_out,    // [7, 16] FP32
    int vocab_size,
    void* stream
);

void q4_dflash2_select_path(
    const float* h_proj_f32,    // [7, 256] FP32
    const int32_t* cand_ids,    // [7, 16] INT32
    const float* unary_logits,  // [7, 16] FP32
    const int32_t* anchor_tok_dev, // [1] INT32
    const void* pred_cb_bf16,   // [248320, 256] BF16 (mapped pinned host)
    const void* succ_cb_bf16,   // [248320, 256] BF16 (mapped pinned host)
    float* scores_scratch,      // [7, 16, 16] FP32
    const qwen4::SampleConfig* cfg_dev, // nullable (null or inv_temp <= 0 => greedy)
    float draft_temp_alpha,     // post-hoc draft temp sharpening factor (default 0.90; 1.0 = uncalibrated)
    int tree_enable,            // 1 = enable optimal B=8 1-fork diffusion tree, 0 = straight chain only
    float tree_margin,          // minimum net expected token gain to emit a 1-fork tree
    int32_t* out_draft_toks,    // [7] INT32
    int32_t* out_verify_toks,   // [8] INT32 ([anchor_tok, draft[0..6]])
    float* out_q_rows,          // [7, 16] FP32
    int32_t* out_chosen_idx,    // [7] INT32
    float* out_conf,            // [7] FP32 (per-slot top-16 softmax confidence)
    qwen4::TreeMeta* out_tree_meta, // [1] compact 64-byte tree metadata
    void* stream
);

void q4_dflash2_verify_stochastic(
    const float* target_logits, // [B_ver, vocab_size] FP32
    const int32_t* draft_toks,  // [n_draft] INT32
    const int32_t* cand_ids,    // [7, 16] INT32
    const float* q_rows,        // [7, 16] FP32
    const int32_t* chosen_idx,  // [7] INT32
    const qwen4::SampleConfig* cfg_dev, // [1]
    const qwen4::TreeMeta* tree_meta_dev, // optional 1-fork tree metadata
    int32_t stop_token_id,
    int n_draft,
    int vocab_size,
    int32_t* out_result,        // [4] INT32: [n_accept, bonus_tok, accepted_branch, branch_accept]
    void* stream
);

} // extern "C"
