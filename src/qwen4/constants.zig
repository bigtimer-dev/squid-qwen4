// Comptime-verified Qwen4-35B-A3B architectural constants & VRAM byte sizing.
const tiger = @import("../tiger.zig");

pub const hidden_dim: u32 = 2048;
pub const hc_count: u32 = 4;
pub const hc_dim: u32 = hidden_dim * hc_count; // 8192
pub const hc_lowrank: u32 = 256;

pub const layer_count: u32 = 40;
pub const full_attn_interval: u32 = 4;
pub const gdn_layer_count: u32 = 30;
pub const qsa_layer_count: u32 = 10;
pub const ple_layer_idx: u32 = 1; // 0-indexed (config.ple_layer_ids = [2])
pub const ple_embed_dim: u32 = 2048;
pub const ple_conv_kernel: u32 = 4;
pub const ple_conv_dilation: u32 = 3;
pub const ple_conv_state_len: u32 = (ple_conv_kernel - 1) * ple_conv_dilation; // 9

// Gated DeltaNet
pub const gdn_num_k_heads: u32 = 16;
pub const gdn_num_v_heads: u32 = 32;
pub const gdn_head_dim: u32 = 128;
pub const gdn_key_dim: u32 = gdn_num_k_heads * gdn_head_dim; // 2048
pub const gdn_value_dim: u32 = gdn_num_v_heads * gdn_head_dim; // 4096
pub const gdn_conv_dim: u32 = 2 * gdn_key_dim + gdn_value_dim; // 8192
pub const gdn_conv_kernel: u32 = 4;
pub const gdn_conv_state_len: u32 = gdn_conv_kernel - 1; // 3

// Qwen Sparse Attention
pub const qsa_num_q_heads: u32 = 16;
pub const qsa_num_kv_heads: u32 = 2;
pub const qsa_head_dim: u32 = 256;
pub const qsa_q_dim: u32 = qsa_num_q_heads * qsa_head_dim; // 4096
pub const qsa_qgate_dim: u32 = qsa_q_dim * 2; // 8192
pub const qsa_kv_dim: u32 = qsa_num_kv_heads * qsa_head_dim; // 512
pub const qsa_rope_dim: u32 = 64;

// QSA Indexer
pub const idx_num_q_heads: u32 = 4;
pub const idx_num_kv_heads: u32 = 1;
pub const idx_head_dim: u32 = 128;
pub const idx_qk_dim: u32 = (idx_num_q_heads + idx_num_kv_heads) * idx_head_dim; // 640
pub const idx_compress_ratio: u32 = 4;
pub const idx_budget_tokens: u32 = 2048;
pub const idx_budget_blocks: u32 = idx_budget_tokens / idx_compress_ratio; // 512

// Sparse MoE
pub const expert_count: u32 = 256;
pub const top_k_experts: u32 = 8;
pub const intermediate_dim: u32 = 512;
pub const shared_intermediate_dim: u32 = 512;

// Vocabulary & Special Tokens
pub const vocab_size: u32 = 248320;
pub const eos_token_id: i32 = 248044;
pub const im_start_token_id: i32 = 248045;
pub const im_end_token_id: i32 = 248046;
pub const vision_start_token_id: i32 = 248053;
pub const vision_end_token_id: i32 = 248054;
pub const image_token_id: i32 = 248056;
pub const tool_call_open_id: i32 = 248058;
pub const tool_call_close_id: i32 = 248059;
pub const think_open_id: i32 = 248068;
pub const think_close_id: i32 = 248069;

pub const kv_q4_group_size: u32 = 64;
pub const kv_q4_groups_per_head: u32 = qsa_head_dim / kv_q4_group_size; // 4
pub const kv_q4_scales_per_tok: u32 = qsa_num_kv_heads * kv_q4_groups_per_head; // 8
pub const vram_alignment_bytes: u64 = 256;

pub const expert_w13_code_stride: u64 = @as(u64, 2 * intermediate_dim) * (hidden_dim / 2); // 1,048,576
pub const expert_w13_scale_stride: u64 = @as(u64, 2 * intermediate_dim) * (hidden_dim / 16); // 131,072
pub const expert_w2_code_stride: u64 = @as(u64, hidden_dim) * (intermediate_dim / 2); // 524,288
pub const expert_w2_scale_stride: u64 = @as(u64, hidden_dim) * (intermediate_dim / 16); // 65,536
pub const expert_total_bytes: u64 = expert_w13_code_stride + expert_w13_scale_stride + expert_w2_code_stride + expert_w2_scale_stride; // 1,769,472 = 1.6875 MiB

pub const QuantMode = enum(u8) {
    exact = 0, // BF16 dense + NVFP4 experts
    fp8 = 1,   // FP8 dense + NVFP4 experts
    nvfp4 = 2, // NVFP4 dense + NVFP4 experts (best for 8 GB VRAM!)

    pub fn name(self: QuantMode) []const u8 {
        return switch (self) {
            .exact => "exact",
            .fp8 => "fp8",
            .nvfp4 => "nvfp4",
        };
    }
};

pub const WeightKind = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    nvfp4 = 2,
};

pub const KVFormat = enum(u8) {
    bf16 = 0,
    fp8 = 1,
    q4 = 2,

    pub fn name(self: KVFormat) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .fp8 => "fp8",
            .q4 => "q4",
        };
    }
};

pub inline fn is_full_attn_layer(layer: u32) bool {
    tiger.assert(layer < layer_count);
    return ((layer + 1) % full_attn_interval) == 0;
}

pub fn qsa_slot_of_layer(layer: u32) u32 {
    tiger.assert(is_full_attn_layer(layer));
    return layer / full_attn_interval;
}

pub fn gdn_slot_of_layer(layer: u32) u32 {
    tiger.assert(!is_full_attn_layer(layer));
    return layer - (layer / full_attn_interval);
}

pub fn linear_weight_vram_bytes(rows: u32, cols: u32, kind: WeightKind) u64 {
    tiger.assert(rows > 0 and cols > 0 and cols % 16 == 0);
    return switch (kind) {
        .bf16 => tiger.align_up_u64(@as(u64, rows) * cols * 2, vram_alignment_bytes),
        .fp8 => tiger.align_up_u64(@as(u64, rows) * cols, vram_alignment_bytes) +
            tiger.align_up_u64(@as(u64, rows) * 4, vram_alignment_bytes),
        .nvfp4 => tiger.align_up_u64(@as(u64, rows) * (cols / 2), vram_alignment_bytes) +
            tiger.align_up_u64(@as(u64, rows) * (cols / 16), vram_alignment_bytes),
    };
}

pub fn expert_layer_vram_bytes() u64 {
    const w13_c = tiger.align_up_u64(expert_count * expert_w13_code_stride, vram_alignment_bytes);
    const w13_s = tiger.align_up_u64(expert_count * expert_w13_scale_stride, vram_alignment_bytes);
    const w13_e = tiger.align_up_u64(expert_count * 2 * 4, vram_alignment_bytes);
    const w2_c = tiger.align_up_u64(expert_count * expert_w2_code_stride, vram_alignment_bytes);
    const w2_s = tiger.align_up_u64(expert_count * expert_w2_scale_stride, vram_alignment_bytes);
    const w2_e = tiger.align_up_u64(expert_count * 4, vram_alignment_bytes);
    return w13_c + w13_s + w13_e + w2_c + w2_s + w2_e;
}

pub fn kv_pair_bytes(capacity_tokens: u32, fmt: KVFormat) u64 {
    const cap: u64 = capacity_tokens;
    return switch (fmt) {
        .bf16 => 2 * tiger.align_up_u64(cap * qsa_kv_dim * 2, vram_alignment_bytes),
        .fp8 => 2 * tiger.align_up_u64(cap * qsa_kv_dim, vram_alignment_bytes) +
            2 * tiger.align_up_u64(cap * qsa_num_kv_heads * 2, vram_alignment_bytes),
        .q4 => 2 * tiger.align_up_u64(cap * (qsa_kv_dim / 2), vram_alignment_bytes) +
            2 * tiger.align_up_u64(cap * kv_q4_scales_per_tok * 2, vram_alignment_bytes),
    };
}

comptime {
    if (hc_dim != 8192) @compileError("hc_dim must be 8192");
    if (gdn_conv_dim != 8192) @compileError("gdn_conv_dim must be 8192");
    if (qsa_qgate_dim != 8192) @compileError("qsa_qgate_dim must be 8192");
    if (idx_qk_dim != 640) @compileError("idx_qk_dim must be 640");
    if (expert_total_bytes != 1_769_472) @compileError("expert_total_bytes must be 1.6875 MiB");
    if (gdn_layer_count + qsa_layer_count != layer_count) @compileError("layer counts mismatch");
}
