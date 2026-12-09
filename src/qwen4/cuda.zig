// C ABI bindings to cuda/qwen4/*, cpu/cpu_moe_qwen4.c, and cpu/ple_reader.c.
const constants = @import("constants.zig");

pub const CLinearWeight = extern struct {
    kind: u8 = 0,
    rows: i32 = 0,
    cols: i32 = 0,
    data: ?*const anyopaque = null,
    scales: ?[*]const u8 = null,
    row_scales: ?[*]const f32 = null,
    global_scale: f32 = 1.0,
};

pub const CExpertBank = extern struct {
    rows: i32 = 0,
    cols: i32 = 0,
    data: ?[*]const u8 = null,
    scales: ?[*]const u8 = null,
    expert_scales: ?[*]const f32 = null,
};

pub const CHyperConnWeights = extern struct {
    hc_norm: ?*const anyopaque = null,
    down: CLinearWeight = .{},
    up: CLinearWeight = .{},
    inject: ?*const anyopaque = null,
};

pub const CGdnWeights = extern struct {
    in_proj_qkv: CLinearWeight = .{},
    in_proj_z: CLinearWeight = .{},
    in_proj_a: ?*const anyopaque = null,
    in_proj_b: ?*const anyopaque = null,
    conv1d: ?*const anyopaque = null,
    a_log: ?[*]const f32 = null,
    dt_bias: ?[*]const f32 = null,
    norm: ?*const anyopaque = null,
    out_proj: CLinearWeight = .{},
};

pub const CQsaWeights = extern struct {
    q_proj: CLinearWeight = .{},
    k_proj: CLinearWeight = .{},
    v_proj: CLinearWeight = .{},
    o_proj: CLinearWeight = .{},
    q_norm: ?*const anyopaque = null,
    k_norm: ?*const anyopaque = null,
    idx_qk_proj: ?*const anyopaque = null,
    idx_q_norm: ?*const anyopaque = null,
    idx_k_norm: ?*const anyopaque = null,
};

pub const CPleLayerWeights = extern struct {
    key_proj: ?*const anyopaque = null,
    value_proj: ?*const anyopaque = null,
    norm_key: ?*const anyopaque = null,
    norm_query: ?*const anyopaque = null,
    norm_conv: ?*const anyopaque = null,
    conv1d: ?*const anyopaque = null,
};

pub const CLayerWeights = extern struct {
    is_full_attn: u8 = 0,
    on_host: u8 = 0,
    attn_hc: CHyperConnWeights = .{},
    mlp_hc: CHyperConnWeights = .{},
    gdn: CGdnWeights = .{},
    qsa: CQsaWeights = .{},
    router_w: ?*const anyopaque = null,
    shared_gate: CLinearWeight = .{},
    shared_up: CLinearWeight = .{},
    shared_down: CLinearWeight = .{},
    shared_s_gate: ?*const anyopaque = null,
    w13: CExpertBank = .{},
    w2: CExpertBank = .{},
};

pub const CMtpWeights = extern struct {
    loaded: u8 = 0,
    pre_fc_norm_embed: ?*const anyopaque = null,
    pre_fc_norm_hidden: ?*const anyopaque = null,
    fc_embed: CLinearWeight = .{},
    fc_hidden: CLinearWeight = .{},
    layer: CLayerWeights = .{},
    final_hc: CHyperConnWeights = .{},
};

pub const CLoop4HCEntryWeights = extern struct {
    q_proj: ?[*]const f32 = null,
    k_proj: ?[*]const f32 = null,
    q_horizon_emb: ?[*]const f32 = null,
    slot_biases: ?[*]const f32 = null,
    norm_s_w1: ?[*]const f32 = null,
    norm_a_w1: ?[*]const f32 = null,
    entry_a: ?[*]const f32 = null,
    entry_b: ?[*]const f32 = null,
    g_open_eff: ?[*]const f32 = null,
    g_mix_eff: ?[*]const f32 = null,
};

pub const CLoop4HCMixerWeights = extern struct {
    q_proj: ?[*]const f32 = null,
    k_proj: ?[*]const f32 = null,
    q_horizon_emb: ?[*]const f32 = null,
    slot_biases: ?[*]const f32 = null,
    norm_w1: ?[*]const f32 = null,
    mix_a: ?[*]const f32 = null,
    mix_b: ?[*]const f32 = null,
    g_state_eff: ?[*]const f32 = null,
    gamma_eff: ?[*]const f32 = null,
};

pub const CLoop4HCMtpAdapterWeights = extern struct {
    enabled: i32 = 0,
    inter_dim: i32 = 0,
    norm_m_f16: ?*const anyopaque = null,
    norm_t_f16: ?*const anyopaque = null,
    w_gate_f16: ?*const anyopaque = null,
    w_up_f16: ?*const anyopaque = null,
    w_down_f16: ?*const anyopaque = null,
};

pub const CDFlash2ConvWeights = extern struct {
    base_kernel: ?*const anyopaque = null,
    kernel_proj: CLinearWeight = .{},
};

pub const CDFlash2LayerWeights = extern struct {
    input_ln: ?*const anyopaque = null,
    post_attn_ln: ?*const anyopaque = null,
    q_proj: CLinearWeight = .{},
    k_proj: CLinearWeight = .{},
    v_proj: CLinearWeight = .{},
    o_proj: CLinearWeight = .{},
    q_norm: ?*const anyopaque = null,
    k_norm: ?*const anyopaque = null,
    gate_proj: CLinearWeight = .{},
    up_proj: CLinearWeight = .{},
    down_proj: CLinearWeight = .{},
    attn_conv: CDFlash2ConvWeights = .{},
    mlp_conv: CDFlash2ConvWeights = .{},
};

pub const CDFlash2Weights = extern struct {
    loaded: u8 = 0,
    fc: CLinearWeight = .{},
    hidden_norm: ?*const anyopaque = null,
    final_norm: ?*const anyopaque = null,
    sel_hidden_proj: CLinearWeight = .{},
    pred_codebook: ?*const anyopaque = null,
    succ_codebook: ?*const anyopaque = null,
    layers: [5]CDFlash2LayerWeights = @splat(.{}),
};

pub const CSampleConfig = extern struct {
    inv_temp: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 0,
    presence_penalty: f32 = 0.0,
    n_extra_seen: i32 = 0,
    seen_bits: ?[*]const u32 = null,
    extra_seen: [8]i32 = @splat(0),
};
comptime {
    if (@sizeOf(CSampleConfig) != 72) @compileError("CSampleConfig ABI mismatch with C++ SampleConfig");
}

pub const CTreeMeta = extern struct {
    fork_pos: i32 = -1,
    trunk_len: i32 = 7,
    branch_len: i32 = 0,
    tree_gain: f32 = 0.0,
    parent: [8]i8 = .{ -1, 0, 1, 2, 3, 4, 5, 6 },
    pos_off: [8]i8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 },
    attn_mask: [8]u8 = .{ 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF },
    lat_step: [8]i8 = .{ -1, 0, 1, 2, 3, 4, 5, 6 },
    _pad: [4]i32 = @splat(0),

    pub fn straight() CTreeMeta {
        return .{};
    }

    pub fn init_fork(fork_pos: u32, trunk_len: u32, tree_gain: f32) CTreeMeta {
        var m = CTreeMeta{
            .fork_pos = @intCast(fork_pos),
            .trunk_len = @intCast(trunk_len),
            .branch_len = @intCast(7 - trunk_len),
            .tree_gain = tree_gain,
            .parent = @splat(-1),
            .pos_off = @splat(0),
            .attn_mask = @splat(0),
            .lat_step = @splat(-1),
            ._pad = @splat(0),
        };
        const b0: usize = trunk_len + 1;
        // Trunk slots 0..trunk_len
        var t: usize = 0;
        while (t <= trunk_len) : (t += 1) {
            m.parent[t] = if (t == 0) -1 else @intCast(t - 1);
            m.pos_off[t] = @intCast(t);
            m.attn_mask[t] = @intCast((@as(u16, 1) << @intCast(t + 1)) - 1);
            m.lat_step[t] = if (t == 0) -1 else @intCast(t - 1);
        }
        // Branch slots b0..7 (parent of b0 is fork_pos)
        const prefix_mask: u8 = @intCast((@as(u16, 1) << @intCast(fork_pos + 1)) - 1);
        var bmask: u8 = prefix_mask;
        var s: usize = b0;
        while (s < 8) : (s += 1) {
            const j = s - b0;
            m.parent[s] = if (j == 0) @intCast(fork_pos) else @intCast(s - 1);
            m.pos_off[s] = @intCast(fork_pos + 1 + j);
            bmask |= @as(u8, 1) << @intCast(s);
            m.attn_mask[s] = bmask;
            m.lat_step[s] = @intCast(fork_pos + j);
        }
        return m;
    }

    pub inline fn is_forked(self: *const CTreeMeta) bool {
        return self.fork_pos >= 0 and self.branch_len > 0;
    }
};
comptime {
    if (@sizeOf(CTreeMeta) != 64) @compileError("CTreeMeta ABI mismatch with C++ TreeMeta");
}

pub const Qwen4PleConfig = extern struct {
    layer_multipliers: [3]i64 = .{ 0, 0, 0 },
    head_vocab_sizes: [16]i64 = @splat(0),
    head_offsets: [16]i64 = @splat(0),
    total_rows: i64 = 0,
    weight_scale: f32 = 1.0,
    eos_token_id: i32 = constants.eos_token_id,
};

// ---- CUDA Runtime / Memory / Stream / Graph ----
pub extern "c" fn q4_cuda_set_device(dev: i32) i32;
pub extern "c" fn q4_cuda_get_mem_info(free_bytes: *u64, total_bytes: *u64) i32;
pub extern "c" fn q4_cuda_malloc(ptr: *?*anyopaque, bytes: usize) i32;
pub extern "c" fn q4_cuda_free(ptr: *anyopaque) i32;
pub extern "c" fn q4_cuda_malloc_host_pinned(ptr: *?*anyopaque, bytes: usize, flags: u32) i32;
pub extern "c" fn q4_cuda_free_host(ptr: *anyopaque) i32;
pub extern "c" fn q4_cuda_host_get_device_pointer(dev_ptr: *?*anyopaque, host_ptr: *anyopaque) i32;
pub extern "c" fn q4_cuda_malloc_host_thp(host_ptr: *?*anyopaque, dev_ptr: *?*anyopaque, bytes: usize) i32;
pub extern "c" fn q4_cuda_free_host_thp(host_ptr: *anyopaque, bytes: usize) i32;
pub extern "c" fn q4_cuda_memcpy_h2d(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn q4_cuda_memcpy_d2h(dst: *anyopaque, src: *const anyopaque, bytes: usize) i32;
pub extern "c" fn q4_cuda_memcpy_h2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn q4_cuda_memcpy_d2h_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn q4_cuda_memcpy_d2d_async(dst: *anyopaque, src: *const anyopaque, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn q4_cuda_memset_async(dst: *anyopaque, val: i32, bytes: usize, stream: ?*anyopaque) i32;
pub extern "c" fn q4_cuda_stream_create(stream: *?*anyopaque) i32;
pub extern "c" fn q4_cuda_stream_destroy(stream: *anyopaque) i32;
pub extern "c" fn q4_cuda_stream_sync(stream: *anyopaque) i32;
pub extern "c" fn q4_cuda_device_sync() i32;
pub extern "c" fn q4_cuda_event_create(ev: *?*anyopaque) i32;
pub extern "c" fn q4_cuda_event_destroy(ev: *anyopaque) i32;
pub extern "c" fn q4_cuda_event_record(ev: *anyopaque, stream: ?*anyopaque) i32;
pub extern "c" fn q4_cuda_event_query(ev: *anyopaque) i32;
pub extern "c" fn q4_cuda_stream_wait_event(stream: ?*anyopaque, ev: *anyopaque) i32;
pub extern "c" fn q4_cuda_graph_begin_capture(stream: *anyopaque) i32;
pub extern "c" fn q4_cuda_graph_end_capture(stream: *anyopaque, graph_out: *?*anyopaque) i32;
pub extern "c" fn q4_cuda_graph_instantiate(exec_out: *?*anyopaque, graph: *anyopaque) i32;
pub extern "c" fn q4_cuda_graph_launch(exec: *anyopaque, stream: *anyopaque) i32;
pub extern "c" fn q4_cuda_graph_destroy(graph: *anyopaque) i32;
pub extern "c" fn q4_cuda_graph_exec_destroy(exec: *anyopaque) i32;

// ---- Packers ----
pub extern "c" fn q4_pack_bf16_to_fp8(src_bf16: *const anyopaque, dst_fp8: *anyopaque, dst_row_scales: [*]f32, rows: i32, cols: i32) void;
pub extern "c" fn q4_pack_bf16_to_nvfp4(src_bf16: *const anyopaque, dst_u8: *anyopaque, dst_scales: [*]u8, d_amax: *f32, rows: i32, cols: i32) f32;
pub extern "c" fn q4_pack_bf16_to_nvfp4_with_scale(src_bf16: *const anyopaque, dst_u8: *anyopaque, dst_scales: [*]u8, rows: i32, cols: i32, global_scale: f32) void;
pub extern "c" fn q4_convert_bf16_to_f32(src_bf16: *const anyopaque, dst_f32: [*]f32, n: i32, stream: ?*anyopaque) void;

// ---- Forward Kernels ----
pub extern "c" fn q4_embed_init_hc(embed_bf16: *const anyopaque, token_ids: [*]const i32, hc_state: [*]f32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_hc_set_from_f32(hc_state: [*]f32, emb_f32: [*]const f32, n_tokens: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_f32_to_f16(src: [*]const f32, dst_f16: *anyopaque, n: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_linear_forward(w: *const CLinearWeight, x_f16: *const anyopaque, y_f32: [*]f32, scratch_f16: ?*anyopaque, B: i32, add_residual: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_linear_forward_pair(w0: *const CLinearWeight, y0_f32: [*]f32, w1: *const CLinearWeight, y1_f32: [*]f32, x_f16: *const anyopaque, scratch_f16: ?*anyopaque, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_linear_forward_triple(w0: *const CLinearWeight, y0_f32: [*]f32, w1: *const CLinearWeight, y1_f32: [*]f32, w2: *const CLinearWeight, y2_f32: [*]f32, x_f16: *const anyopaque, scratch_f16: ?*anyopaque, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_linear_bf16_raw(w_bf16: *const anyopaque, x_f16: *const anyopaque, y_f32: [*]f32, N: i32, K: i32, B: i32, add_residual: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_lora_add(a_f32: [*]const f32, b_f32: [*]const f32, x_f16: *const anyopaque, tmp_f32: [*]f32, y_f32: [*]f32, N: i32, K: i32, R: i32, B: i32, scale: f32, stream: ?*anyopaque) void;
pub extern "c" fn q4_sample_logits(logits: [*]const f32, cfg_dev: ?*const CSampleConfig, out_tokens: [*]i32, B: i32, vocab_size: i32, stream: ?*anyopaque) void;

pub extern "c" fn q4_hc_pre_mix(
    hc: *const CHyperConnWeights, H_in: [*]const f32, h_norm_f16: *anyopaque,
    mid_f32: [*]f32, mid_f16: *anyopaque, up_f32: [*]f32, x_out_f16: *anyopaque,
    inj_out_f32: ?[*]f32, gemm_scratch: ?*anyopaque, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_hc_post_combine(H_inout: [*]f32, block_out: [*]const f32, inj_weights: [*]const f32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_ple_layer_forward(
    ple: *const CPleLayerWeights, ple_emb_f16: *const anyopaque, H_inout: [*]f32,
    conv_state_f32: [*]f32, scratch_f32: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_ple_layer_forward_oop(
    ple: *const CPleLayerWeights, ple_emb_f16: *const anyopaque, H_inout: [*]f32,
    conv_state_in: [*]const f32, conv_state_out: [*]f32, saved_norm_gated: ?[*]f32,
    tree_meta: ?*const CTreeMeta, scratch_f32: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_ple_conv_advance(saved_norm_gated: [*]const f32, conv_state_f32: [*]f32, n_commit: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_ple_conv_advance_tree(saved_norm_gated: [*]const f32, conv_state_f32: [*]f32, n_prefix: i32, b0: i32, m_branch: i32, stream: ?*anyopaque) void;

pub extern "c" fn q4_gdn_conv1d_silu(qkv_in: [*]const f32, conv_w_bf16: *const anyopaque, conv_state_f32: [*]f32, qkv_out: [*]f32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_gdn_conv1d_silu_oop(qkv_in: [*]const f32, conv_w_bf16: *const anyopaque, conv_state_in: [*]const f32, conv_state_out: [*]f32, qkv_out: [*]f32, tree_meta: ?*const CTreeMeta, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_gdn_conv1d_advance(qkv_in: [*]const f32, conv_state_f32: [*]f32, n_commit: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_gdn_conv1d_advance_tree(qkv_in: [*]const f32, conv_state_f32: [*]f32, n_prefix: i32, b0: i32, m_branch: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_gdn_compute_gates(a_in: [*]const f32, b_in: [*]const f32, a_log: [*]const f32, dt_bias: [*]const f32, g_out: [*]f32, beta_out: [*]f32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_gdn_step(
    qkv_conv: [*]const f32, g_in: [*]const f32, beta_in: [*]const f32, z_in: [*]const f32,
    norm_w_bf16: *const anyopaque, ssm_state_f32: [*]f32, out_f16: *anyopaque,
    scratch_f32: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_gdn_step_oop(
    qkv_conv: [*]const f32, g_in: [*]const f32, beta_in: [*]const f32, z_in: [*]const f32,
    norm_w_bf16: *const anyopaque, ssm_state_in: [*]const f32, ssm_state_out: [*]f32, out_f16: *anyopaque,
    scratch_f32: [*]f32, tree_meta: ?*const CTreeMeta, fork_ssm_tmp: ?[*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_gdn_ssm_replay(
    qkv_conv: [*]const f32, g_in: [*]const f32, beta_in: [*]const f32,
    ssm_state_f32: [*]f32, n_commit: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_gdn_ssm_replay_tree(
    qkv_conv: [*]const f32, g_in: [*]const f32, beta_in: [*]const f32,
    ssm_state_f32: [*]f32, n_prefix: i32, b0: i32, m_branch: i32, stream: ?*anyopaque,
) void;

pub extern "c" fn q4_qsa_prep_store_kv(
    q_gate_in: [*]const f32, k_in: [*]const f32, v_in: [*]const f32,
    q_norm_bf16: *const anyopaque, k_norm_bf16: *const anyopaque,
    q_out: [*]f32, gate_out: [*]f32,
    k_cache: *anyopaque, v_cache: *anyopaque, k_scales: ?*anyopaque, v_scales: ?*anyopaque,
    pos_dev: ?[*]const i32, pos_host: i32, rope_pos_host: i32, mrope_pos_dev: ?[*]const i32,
    B: i32, kv_format: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_prep_store_kv_tree(
    q_gate_in: [*]const f32, k_in: [*]const f32, v_in: [*]const f32,
    q_norm_bf16: *const anyopaque, k_norm_bf16: *const anyopaque,
    q_out: [*]f32, gate_out: [*]f32,
    k_cache: *anyopaque, v_cache: *anyopaque, k_scales: ?*anyopaque, v_scales: ?*anyopaque,
    pos_dev: ?[*]const i32, pos_host: i32, rope_pos_host: i32, mrope_pos_dev: ?[*]const i32,
    tree_meta: ?*const CTreeMeta, B: i32, kv_format: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_indexer_and_select(
    idx_qk_in: [*]const f32, q_norm_bf16: *const anyopaque, k_norm_bf16: *const anyopaque,
    idx_tail_k: [*]f32, idx_tail_pos: [*]i32,
    idx_k_pool_fp8: *anyopaque, idx_k_pool_scales: [*]f32,
    scores_scratch: [*]f32, topk_blocks_out: [*]i32,
    pos_dev: ?[*]const i32, pos_host: i32, rope_pos_host: i32, mrope_pos_dev: ?[*]const i32,
    B: i32, max_blocks: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_indexer_and_select_tree(
    idx_qk_in: [*]const f32, q_norm_bf16: *const anyopaque, k_norm_bf16: *const anyopaque,
    idx_tail_k: [*]f32, idx_tail_pos: [*]i32,
    idx_k_pool_fp8: *anyopaque, idx_k_pool_scales: [*]f32,
    scores_scratch: [*]f32, topk_blocks_out: [*]i32,
    pos_dev: ?[*]const i32, pos_host: i32, rope_pos_host: i32, mrope_pos_dev: ?[*]const i32,
    tree_meta: ?*const CTreeMeta, branch_kpool_scratch: ?*anyopaque,
    B: i32, max_blocks: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_indexer_update_kpool_only(
    idx_qk_in: [*]const f32, k_norm_bf16: *const anyopaque,
    idx_tail_k: [*]f32, idx_tail_pos: [*]i32,
    idx_k_pool_fp8: *anyopaque, idx_k_pool_scales: [*]f32,
    pos_host: i32, rope_pos_host: i32, B: i32, max_blocks: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_indexer_update_kpool_tree(
    idx_qk_in: [*]const f32, k_norm_bf16: *const anyopaque,
    idx_tail_k: [*]f32, idx_tail_pos: [*]i32,
    idx_k_pool_fp8: *anyopaque, idx_k_pool_scales: [*]f32,
    pos_host: i32, rope_pos_host: i32, n_prefix: i32, b0: i32, m_branch: i32, max_blocks: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_compact_branch_kv(
    k_cache: *anyopaque, v_cache: *anyopaque, k_scales: ?*anyopaque, v_scales: ?*anyopaque,
    base_kv: i32, fork_pos: i32, b0: i32, m_branch: i32, kv_format: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_attention(
    q_in: [*]const f32, gate_in: [*]const f32,
    k_cache: *const anyopaque, v_cache: *const anyopaque,
    k_scales: ?*const anyopaque, v_scales: ?*const anyopaque,
    topk_blocks: [*]const i32, pos_dev: ?[*]const i32, pos_host: i32, B: i32, kv_format: i32,
    o_gated_f16: *anyopaque, split_scratch: ?[*]f32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_qsa_attention_tree(
    q_in: [*]const f32, gate_in: [*]const f32,
    k_cache: *const anyopaque, v_cache: *const anyopaque,
    k_scales: ?*const anyopaque, v_scales: ?*const anyopaque,
    topk_blocks: [*]const i32, pos_dev: ?[*]const i32, pos_host: i32,
    tree_meta: ?*const CTreeMeta, B: i32, kv_format: i32,
    o_gated_f16: *anyopaque, split_scratch: ?[*]f32, stream: ?*anyopaque,
) void;

pub extern "c" fn q4_moe_router_topk8(router_w_bf16: *const anyopaque, x_f16: *const anyopaque, topk_ids: [*]i32, topk_wts: [*]f32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_moe_shared_expert(
    w_gate: *const CLinearWeight, w_up: *const CLinearWeight, w_down: *const CLinearWeight,
    w_sgate_bf16: *const anyopaque, x_f16: *const anyopaque,
    act_f32: [*]f32, act_f16: *anyopaque, y_out_f32: [*]f32,
    gemm_scratch: ?*anyopaque, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_moe_gpu_experts(
    w13: *const CExpertBank, w2: *const CExpertBank,
    x_f16: *const anyopaque, topk_ids: [*]const i32, topk_wts: [*]const f32,
    slot_map: ?[*]const i32,
    cache_w13_a: ?[*]const u8, cache_s13_a: ?[*]const u8, cache_es13_a: ?[*]const f32,
    cache_w2_a: ?[*]const u8, cache_s2_a: ?[*]const u8, cache_es2_a: ?[*]const f32,
    cache_w13_b: ?[*]const u8, cache_s13_b: ?[*]const u8, cache_es13_b: ?[*]const f32,
    cache_w2_b: ?[*]const u8, cache_s2_b: ?[*]const u8, cache_es2_b: ?[*]const f32,
    act_scratch: ?[*]f32, act_f16_scratch: *anyopaque, y_out_f32: [*]f32,
    B: i32, add_to_out: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_moe_cpu_post(
    x_f16: *const anyopaque, topk_ids: [*]const i32, topk_wts: [*]const f32,
    slot_map: ?[*]const i32, sh_dev: *anyopaque, seq_ctr_dev: [*]u32,
    live_counts_layer: ?[*]u32, layer: i32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_moe_cpu_wait_add(
    sh_dev: *anyopaque, seq_ctr_dev: [*]const u32, y_inout_f32: [*]f32,
    err_dev: *i32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_moe_prefill_set_next_prefetch(
    next_w13: ?*const CExpertBank,
    next_w2: ?*const CExpertBank,
    next_slot_map_host: ?[*]const i32,
    next_prior: ?[*]const f32,
    next_pf_vram: ?*anyopaque,
    next_pf_bytes: usize,
    next_max_experts: i32,
    next_on_host: i32,
) void;
pub extern "c" fn q4_moe_prefill_prefetch_reset(copy_stream: ?*anyopaque) void;
pub extern "c" fn q4_moe_prefill_staged(
    w13_bank: *const CExpertBank, w2_bank: *const CExpertBank,
    x_f16: *const anyopaque, topk_ids: [*]const i32, topk_wts: [*]const f32,
    slot_map_host: ?[*]const i32,
    cache_w13_b: ?[*]const u8, cache_s13_b: ?[*]const u8,
    cache_w2_b: ?[*]const u8, cache_s2_b: ?[*]const u8,
    host_es13: ?[*]const f32, host_es2: ?[*]const f32,
    stage_vram: *anyopaque, stage_bytes: usize, y_out_f32: [*]f32,
    B: i32, is_on_host: i32, compute_stream: ?*anyopaque, copy_stream: ?*anyopaque,
) void;
pub extern "c" fn q4_route_trace_accum(topk_ids: [*]const i32, counts_dev: [*]u32, B: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_advance_pos(pos_dev: [*]i32, delta: i32, stream: ?*anyopaque) void;
pub extern "c" fn q4_mtp_fuse_inputs(
    embed_bf16: *const anyopaque, next_tok_dev: [*]const i32, last_hc_state: [*]const f32,
    norm_e_bf16: *const anyopaque, norm_h_bf16: *const anyopaque,
    fc_embed: *const CLinearWeight, fc_hidden: *const CLinearWeight,
    scratch_buf: *anyopaque, gemm_scratch: ?*anyopaque, H_mtp_out: [*]f32,
    B: i32, global_h_norm: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_loop4hc_workspace_entry(
    w: *const CLoop4HCEntryWeights,
    anchor_hc: [*]const f32, prev0_hc: [*]const f32, prev1_hc: ?[*]const f32, num_prev: i32,
    out_hc: [*]f32, scratch_f32: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_loop4hc_cross_pass_mixer(
    w: *const CLoop4HCMixerWeights,
    x_hc: [*]const f32, tap0_hc: [*]const f32, tap1_hc: ?[*]const f32, num_prev: i32,
    out_hc: [*]f32, scratch_f32: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_loop4hc_cd_hidden(
    final_hc: [*]const f32, ref_hc: [*]const f32, omega: f32,
    out_hc: [*]f32, B: i32, stream: ?*anyopaque,
) void;
pub extern "c" fn q4_loop4hc_mtp_adapter(
    w: *const CLoop4HCMtpAdapterWeights,
    mtp_x_inout_f16: *anyopaque, target_x_f16: *const anyopaque,
    scratch_buf: *anyopaque, stream: ?*anyopaque,
) void;

// ---- CPU AVX-512 VNNI MoE ----
pub extern "c" fn q4_cpu_moe_available() i32;
pub extern "c" fn q4_cpu_moe_set_layer(
    layer: i32,
    w13_codes: [*]const u8, w13_scales: [*]const u8, es13_pair: [*]const f32,
    w2_codes: [*]const u8, w2_scales: [*]const u8, es2: [*]const f32,
) void;
pub extern "c" fn q4_cpu_moe_set_expert(
    layer: i32, expert: i32,
    w13_codes: [*]const u8, w13_scales: [*]const u8, es_gate: f32, es_up: f32,
    w2_codes: [*]const u8, w2_scales: [*]const u8, es2: f32,
) void;
pub extern "c" fn q4_cpu_moe_start(shared_host: *anyopaque, n_threads: i32, cpus: ?[*]const i32) i32;
pub extern "c" fn q4_cpu_moe_kick() void;
pub extern "c" fn q4_cpu_moe_stop() void;
pub extern "c" fn q4_cpu_moe_stats(requests: *u64, busy_ns: *u64, max_ns: *u64) void;
pub extern "c" fn q4_cpu_moe_shared_bytes() usize;
pub extern "c" fn q4_cpu_moe_kernel_name() [*:0]const u8;

// ---- NVMe Async PLE Reader ----
pub extern "c" fn qwen4_ple_init(ple_fp8_path: [*:0]const u8, cfg: *const Qwen4PleConfig, n_prefill_threads: i32) i32;
pub extern "c" fn qwen4_ple_close() void;
pub extern "c" fn qwen4_ple_hash_tokens(cfg: *const Qwen4PleConfig, tokens: [*]const i32, n_tokens: i32, prev_ctx: *[2]i32, update_ctx: i32, out_rows: [*]i64) void;
pub extern "c" fn qwen4_ple_gather_f16(tokens: [*]const i32, n_tokens: i32, prev_ctx: *[2]i32, update_ctx: i32, out_f16: [*]u16) void;
pub extern "c" fn qwen4_ple_prefetch_start(tokens: [*]const i32, n_tokens: i32, prev_ctx: *[2]i32, update_ctx: i32, out_f16: [*]u16) void;
pub extern "c" fn qwen4_ple_prefetch_wait() void;
pub extern "c" fn qwen4_ple_stats(tokens_out: *u64, wait_ns_out: *u64) void;

// ---- Vision Encoder & Image Decoding ----
pub const Q4VisionArgs = extern struct {
    glob: *const anyopaque,
    layers: *const anyopaque,
    proj: *const anyopaque,
    patches: *const anyopaque,
    rope: [*]const f32,
    out: [*]f32,
    dbg: ?[*]f32,
    scratch: *anyopaque,
    scratch_bytes: u64,
    gw: i32,
    gh: i32,
};

pub extern "c" fn q4_vision_layer_bytes() u64;
pub extern "c" fn q4_vision_glob_bytes() u64;
pub extern "c" fn q4_vision_proj_bytes() u64;
pub extern "c" fn q4_vision_scratch_bytes(n_patches: i32) u64;
pub extern "c" fn q4_vision_forward(args: *const Q4VisionArgs, stream: ?*anyopaque) i32;

pub extern "c" fn squid_image_probe(buf: [*]const u8, len: usize, w: *c_int, h: *c_int) c_int;
pub extern "c" fn squid_image_decode_rgb(buf: [*]const u8, len: usize, w: *c_int, h: *c_int) ?[*]u8;
pub extern "c" fn squid_image_free(p: ?[*]u8) void;

// ---- DFlash 2 Parallel Block-8 Speculative Draft ----
pub extern "c" fn q4_dflash2_capture_tap(
    src_x_f16: *const anyopaque,
    dst_taps_f16: *anyopaque,
    B: i32,
    start_row: i32,
    dst_row_off: i32,
    tap_idx: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_rmsnorm_f32_to_f16(
    x_f32: [*]const f32,
    w_bf16: *const anyopaque,
    y_f16: *anyopaque,
    B: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_embed_block(
    embed_bf16: *const anyopaque,
    anchor_tok_dev: [*]const i32,
    mask_token_id: i32,
    input_ln0_bf16: *const anyopaque,
    residual_f32: [*]f32,
    x_f16: *anyopaque,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_conv_prepare(
    coeffs_f32: [*]const f32,
    x_f16: *const anyopaque,
    base_bf16: *const anyopaque,
    y_f16: *anyopaque,
    d1_out_f32: [*]f32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_conv_finish_add_rmsnorm(
    x_f32: [*]const f32,
    d1_f32: [*]const f32,
    base_bf16: *const anyopaque,
    residual_inout_f32: [*]f32,
    norm_w_bf16: *const anyopaque,
    y_f16: *anyopaque,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_kv_store(
    k_f32: [*]const f32,
    v_f32: [*]const f32,
    k_norm_bf16: *const anyopaque,
    k_ring_bf16: *anyopaque,
    v_ring_bf16: *anyopaque,
    pos_dev: ?[*]const i32,
    start_pos_host: i32,
    N: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_gqa_attn(
    q_inout_f32: [*]f32,
    k_draft_inout_f32: [*]f32,
    v_draft_f32: [*]const f32,
    q_norm_bf16: *const anyopaque,
    k_norm_bf16: *const anyopaque,
    k_ring_bf16: *const anyopaque,
    v_ring_bf16: *const anyopaque,
    ctx_len_dev: [*]const i32,
    out_f16: *anyopaque,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_swiglu(
    gate_f32: [*]const f32,
    up_f32: [*]const f32,
    out_f16: *anyopaque,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_topk16(
    logits_f32: [*]const f32,
    pool_v_scratch: [*]f32,
    pool_i_scratch: [*]i32,
    cand_ids_out: [*]i32,
    unary_logits_out: [*]f32,
    vocab_size: i32,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_select_path(
    h_proj_f32: [*]const f32,
    cand_ids: [*]const i32,
    unary_logits: [*]const f32,
    anchor_tok_dev: [*]const i32,
    pred_cb_bf16: *const anyopaque,
    succ_cb_bf16: *const anyopaque,
    scores_scratch: [*]f32,
    cfg_dev: ?*const CSampleConfig,
    draft_temp_alpha: f32,
    tree_enable: i32,
    tree_margin: f32,
    out_draft_toks: [*]i32,
    out_verify_toks: [*]i32,
    out_q_rows: [*]f32,
    out_chosen_idx: [*]i32,
    out_conf: [*]f32,
    out_tree_meta: ?*CTreeMeta,
    stream: ?*anyopaque,
) void;
pub extern "c" fn q4_dflash2_verify_stochastic(
    target_logits: [*]const f32,
    draft_toks: [*]const i32,
    cand_ids: [*]const i32,
    q_rows: [*]const f32,
    chosen_idx: [*]const i32,
    cfg_dev: *const CSampleConfig,
    tree_meta_dev: ?*const CTreeMeta,
    stop_token_id: i32,
    n_draft: i32,
    vocab_size: i32,
    out_result: [*]i32,
    stream: ?*anyopaque,
) void;
