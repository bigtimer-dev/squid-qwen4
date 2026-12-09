// DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2) parallel block-8 speculative draft module.
// Completely opt-in: when `enabled == false`, zero VRAM and zero host RAM are allocated.
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("../tiger.zig");
const vram_arena = @import("vram_arena.zig");

pub const num_layers: u32 = 5;
pub const hidden_dim: u32 = 2048;
pub const inter_dim: u32 = 6144;
pub const kv_dim: u32 = 256; // 2 KV heads * 128 head_dim
pub const head_dim: u32 = 128;
pub const block_size: u32 = 8; // 1 anchor + 7 parallel proposals
pub const gamma: u32 = block_size - 1; // 7
pub const mask_token_id: i32 = 248077;
pub const window_size: u32 = 2048;
pub const conv_proj_dim: u32 = 512; // 2 sides * 2 taps * 128 groups
pub const sel_rank: u32 = 256;
pub const sel_topk: u32 = 16;
pub const tap_count: u32 = 5;
pub const tap_concat_dim: u32 = tap_count * hidden_dim; // 10240
pub const ingest_chunk_max: u32 = 256;
pub const topk_ctas: u32 = 128;

// Target Qwen4 layers to tap (0-based): before attention of layer t+1 for target_layer_ids = [19, 23, 27, 31, 35].
pub const tap_layers = [tap_count]u32{ 20, 24, 28, 32, 36 };

pub inline fn tap_idx_of_layer(layer: u32) ?u32 {
    return switch (layer) {
        20 => 0,
        24 => 1,
        28 => 2,
        32 => 3,
        36 => 4,
        else => null,
    };
}

pub const DFlash2Config = struct {
    dir: []const u8 = "",
    mode: constants.QuantMode = .nvfp4,
    lm_vocab: u32 = 98304,
    max_draft_k: u32 = gamma, // 1..7 upper bound on verify width
    adaptive_k: bool = true,  // confidence-gated dynamic verify width (2 or max_draft_k)
    draft_temp_alpha: f32 = 0.90, // post-hoc draft calibration temperature multiplier (arXiv:2611.33111)

    pub inline fn is_active(self: DFlash2Config) bool {
        return self.dir.len > 0;
    }
};

pub const GreedyVerifyResult = struct {
    n_accept: u32 = 0,
    bonus_tok: i32 = 0,
    accepted_branch: bool = false,
    branch_accept: u32 = 0,
    committed_drafts: [gamma]i32 = @splat(0),
};

inline fn is_stop_tok(tok: i32, stop_token_id: i32) bool {
    return tok == stop_token_id or tok == constants.eos_token_id or tok == constants.im_end_token_id;
}

/// Exact 100% lossless greedy verification over either a straight chain or a B<=8 1-fork tree.
/// `verify_toks[0..B_ver]` = `[anchor, draft_0..draft_{B_ver-2}]`; `sampled[s]` = target argmax after slot `s`.
pub fn verify_greedy_tree(
    verify_toks: []const i32,
    sampled: []const i32,
    tree: *const cuda.CTreeMeta,
    stop_token_id: i32,
) GreedyVerifyResult {
    const B_ver: u32 = @intCast(verify_toks.len);
    const n_draft: u32 = B_ver - 1;
    var res: GreedyVerifyResult = .{};

    const forked = tree.is_forked() and B_ver == block_size;
    const trunk_n: u32 = if (forked) @intCast(tree.trunk_len) else n_draft;
    const f_u: u32 = if (forked) @intCast(tree.fork_pos) else 0;
    const b0: u32 = trunk_n + 1;

    var t: u32 = 0;
    var hit_stop = false;
    while (t < trunk_n) : (t += 1) {
        if (sampled[t] == verify_toks[t + 1]) {
            const d = verify_toks[t + 1];
            res.committed_drafts[res.n_accept] = d;
            res.n_accept += 1;
            if (is_stop_tok(d, stop_token_id)) {
                res.bonus_tok = d;
                hit_stop = true;
                break;
            }
            continue;
        }
        // Trunk rejected at slot t; if t == fork_pos, check exact greedy match on branch root b0!
        if (forked and t == f_u and sampled[t] == verify_toks[b0]) {
            res.accepted_branch = true;
            const d0 = verify_toks[b0];
            res.committed_drafts[res.n_accept] = d0;
            res.n_accept += 1;
            res.branch_accept = 1;
            if (is_stop_tok(d0, stop_token_id)) {
                res.bonus_tok = d0;
                hit_stop = true;
                break;
            }
            var j: u32 = 0;
            while (b0 + j + 1 < B_ver) : (j += 1) {
                if (sampled[b0 + j] != verify_toks[b0 + j + 1]) break;
                const db = verify_toks[b0 + j + 1];
                res.committed_drafts[res.n_accept] = db;
                res.n_accept += 1;
                res.branch_accept += 1;
                if (is_stop_tok(db, stop_token_id)) {
                    res.bonus_tok = db;
                    hit_stop = true;
                    break;
                }
            }
            if (!hit_stop) {
                res.bonus_tok = sampled[b0 + res.branch_accept - 1];
            }
        } else {
            res.bonus_tok = sampled[t];
        }
        return res;
    }

    if (!hit_stop) {
        res.bonus_tok = sampled[trunk_n];
    }
    return res;
}

/// Compute exact 2-token PLE predecessor context `[t-2, t-1]` immediately before branch slot `b0`
/// whose parent is trunk slot `fork_pos` (`0..5`). Preserves exact EOS cut semantics of `qwen4_ple_hash_tokens`.
pub fn branch_ple_prev_ctx(prev_ctx: [2]i32, verify_toks: []const i32, fork_pos: u32) [2]i32 {
    return .{
        if (fork_pos == 0) prev_ctx[1] else verify_toks[fork_pos - 1],
        verify_toks[fork_pos],
    };
}

/// Map a logical token position `gpos` along the alternate branch path to its physical KV cache index.
/// Must stay bit-identical to `tree_phys_pos()` in `cuda/qwen4/kernels_qsa.cu`.
pub inline fn tree_phys_pos(gpos: i32, base_kv: i32, fork_pos: i32, b0: i32) i32 {
    const rel = gpos - base_kv;
    if (rel <= fork_pos) return gpos;
    return base_kv + b0 + (rel - fork_pos - 1);
}

const df2_cache_magic: [8]u8 = "Q4DF2C01".*;
const df2_cache_version: u32 = 1;
const df2_cache_header_page: usize = 4096;
const df2_max_scales: usize = 128;

const DF2CacheHeader = extern struct {
    magic: [8]u8 = df2_cache_magic,
    version: u32 = df2_cache_version,
    quant_mode: u32 = 0,
    sf_file_bytes: u64 = 0,
    sf_header_hash: u64 = 0,
    weights_bytes: u64 = 0,
    scale_count: u32 = 0,
    reserved: [84]u8 = @splat(0),
};

comptime {
    if (@sizeOf(DF2CacheHeader) != 128) {
        @compileError("DF2CacheHeader must be exactly 128 bytes");
    }
}

const ScaleTracker = struct {
    replay: bool = false,
    count: u32 = 0,
    expected: u32 = 0,
    values: [df2_max_scales]f32 = @splat(1.0),

    fn record(self: *ScaleTracker, s: f32) void {
        tiger.assert(!self.replay);
        tiger.assert(self.count < df2_max_scales);
        self.values[self.count] = s;
        self.count += 1;
    }

    fn next(self: *ScaleTracker) f32 {
        tiger.assert(self.replay);
        tiger.assert(self.count < self.expected);
        const v = self.values[self.count];
        self.count += 1;
        return v;
    }
};

fn linear_vram_bytes(rows: u32, cols: u32, kind: constants.WeightKind) u64 {
    const A = constants.vram_alignment_bytes;
    return switch (kind) {
        .bf16 => tiger.align_up_u64(@as(u64, rows) * cols * 2, A),
        .fp8 => tiger.align_up_u64(@as(u64, rows) * cols, A) + tiger.align_up_u64(@as(u64, rows) * 4, A),
        .nvfp4 => tiger.align_up_u64(@as(u64, rows) * (cols / 2), A) + tiger.align_up_u64(@as(u64, rows) * (cols / 16), A),
    };
}

fn dense_kind_for(mode: constants.QuantMode) constants.WeightKind {
    return switch (mode) {
        .exact => .bf16,
        .fp8 => .fp8,
        .nvfp4 => .nvfp4,
    };
}

pub fn kv_ring_layer_bytes() u64 {
    return @as(u64, window_size) * kv_dim * 2; // 2048 * 256 * 2 = 1 MiB per K or V
}

pub fn kv_ring_total_bytes() u64 {
    return @as(u64, num_layers) * 2 * kv_ring_layer_bytes(); // 10 MiB total
}

pub fn predict_weights_vram_bytes(mode: constants.QuantMode) u64 {
    const A = constants.vram_alignment_bytes;
    const dk = dense_kind_for(mode);
    var total: u64 = 0;
    // Top-level: fc [2048, 10240], hidden_norm [2048], final_norm [2048], sel_hidden_proj [256, 2048] (always BF16 = 1 MiB)
    total += linear_vram_bytes(hidden_dim, tap_concat_dim, dk);
    total += tiger.align_up_u64(@as(u64, hidden_dim) * 2, A);
    total += tiger.align_up_u64(@as(u64, hidden_dim) * 2, A);
    total += linear_vram_bytes(sel_rank, hidden_dim, .bf16);

    // 5 decoder layers
    var per_layer: u64 = 0;
    per_layer += tiger.align_up_u64(@as(u64, hidden_dim) * 2, A); // input_ln
    per_layer += tiger.align_up_u64(@as(u64, hidden_dim) * 2, A); // post_attn_ln
    per_layer += linear_vram_bytes(hidden_dim, hidden_dim, dk);   // q_proj
    per_layer += linear_vram_bytes(kv_dim, hidden_dim, dk);       // k_proj
    per_layer += linear_vram_bytes(kv_dim, hidden_dim, dk);       // v_proj
    per_layer += linear_vram_bytes(hidden_dim, hidden_dim, dk);   // o_proj
    per_layer += tiger.align_up_u64(@as(u64, head_dim) * 2, A);   // q_norm
    per_layer += tiger.align_up_u64(@as(u64, head_dim) * 2, A);   // k_norm
    per_layer += linear_vram_bytes(inter_dim, hidden_dim, dk);    // gate_proj
    per_layer += linear_vram_bytes(inter_dim, hidden_dim, dk);    // up_proj
    per_layer += linear_vram_bytes(hidden_dim, inter_dim, dk);    // down_proj
    // attn_conv + mlp_conv
    per_layer += 2 * tiger.align_up_u64(@as(u64, 2 * 2) * hidden_dim * 2, A);
    per_layer += 2 * linear_vram_bytes(conv_proj_dim, hidden_dim, dk);

    total += @as(u64, num_layers) * per_layer;
    return total;
}

pub fn predict_runtime_vram_bytes() u64 {
    const A = constants.vram_alignment_bytes;
    var total: u64 = 0;
    // 5-layer circular BF16 KV ring (10 MiB)
    total += @as(u64, num_layers) * 2 * tiger.align_up_u64(kv_ring_layer_bytes(), A);
    // Verify tap buffer [8, 10240] FP16 (160 KiB)
    total += tiger.align_up_u64(@as(u64, block_size) * tap_concat_dim * 2, A);
    // Ingest chunk scratch (256 tokens)
    total += tiger.align_up_u64(@as(u64, ingest_chunk_max) * hidden_dim * 4, A); // ctx_f32
    total += tiger.align_up_u64(@as(u64, ingest_chunk_max) * hidden_dim * 2, A); // ctx_f16
    total += tiger.align_up_u64(@as(u64, ingest_chunk_max) * kv_dim * 4, A);     // kv_tmp_k
    total += tiger.align_up_u64(@as(u64, ingest_chunk_max) * kv_dim * 4, A);     // kv_tmp_v
    // Draft B=8 activations
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 4, A);       // residual_f32
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 2, A);       // x_f16
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 2, A);       // x_conv_f16
    total += tiger.align_up_u64(@as(u64, block_size) * conv_proj_dim * 4, A);    // conv_coeffs_f32
    total += tiger.align_up_u64(@as(u64, block_size) * 2 * 128 * 4, A);          // conv_d1_f32
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 4, A);       // q_f32
    total += tiger.align_up_u64(@as(u64, block_size) * kv_dim * 4, A);           // k_draft_f32
    total += tiger.align_up_u64(@as(u64, block_size) * kv_dim * 4, A);           // v_draft_f32
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 2, A);       // attn_out_f16
    total += tiger.align_up_u64(@as(u64, block_size) * hidden_dim * 4, A);       // sub_out_f32
    total += tiger.align_up_u64(@as(u64, block_size) * inter_dim * 4, A);        // mlp_gate_f32
    total += tiger.align_up_u64(@as(u64, block_size) * inter_dim * 4, A);        // mlp_up_f32
    total += tiger.align_up_u64(@as(u64, block_size) * inter_dim * 2, A);        // mlp_act_f16
    // Selector scratch & outputs
    total += tiger.align_up_u64(@as(u64, gamma) * sel_rank * 4, A);              // h_proj_f32
    total += tiger.align_up_u64(@as(u64, gamma) * topk_ctas * sel_topk * 4, A);  // topk_pool_v
    total += tiger.align_up_u64(@as(u64, gamma) * topk_ctas * sel_topk * 4, A);  // topk_pool_i
    total += tiger.align_up_u64(@as(u64, gamma) * sel_topk * 4, A);              // cand_ids
    total += tiger.align_up_u64(@as(u64, gamma) * sel_topk * 4, A);              // unary_logits
    total += tiger.align_up_u64(@as(u64, gamma) * sel_topk * sel_topk * 4, A);   // sel_scores
    total += tiger.align_up_u64(@as(u64, gamma) * sel_topk * 4, A);              // q_rows
    total += tiger.align_up_u64(@as(u64, gamma) * 4, A);                         // chosen_idx
    total += tiger.align_up_u64(@as(u64, gamma) * 4, A);                         // draft_conf_dev
    total += tiger.align_up_u64(@as(u64, gamma) * 4, A);                         // draft_toks_dev
    total += tiger.align_up_u64(@as(u64, block_size) * 4, A);                    // verify_toks_dev
    total += tiger.align_up_u64(4, A);                                           // anchor_tok_dev
    total += tiger.align_up_u64(4, A);                                           // ctx_len_dev
    total += tiger.align_up_u64(8, A);                                           // ver_result_dev
    return total;
}

pub fn predict_vram_bytes(cfg: DFlash2Config) u64 {
    if (!cfg.is_active()) return 0;
    return predict_weights_vram_bytes(cfg.mode) + predict_runtime_vram_bytes();
}

pub const DFlash2 = struct {
    enabled: bool = false,
    mode: constants.QuantMode = .nvfp4,
    lm_vocab: u32 = constants.vocab_size,
    draft_temp_alpha: f32 = 0.90,
    tree_enable: bool = true,
    tree_margin_greedy: f32 = 0.08,
    tree_margin_stoch: f32 = 0.06,
    ckpt_hash: u64 = 0,

    weights_arena: vram_arena.VRAMArena = .{},
    runtime_arena: vram_arena.VRAMArena = .{},
    w: cuda.CDFlash2Weights = .{},

    // Mapped pinned host RAM: codebooks (242.5 MiB) + prefill tap staging (40 MiB) = 0 MiB VRAM!
    pinned_codebooks: ?*anyopaque = null,
    pred_cb_dev: ?*anyopaque = null,
    succ_cb_dev: ?*anyopaque = null,
    pinned_prefill_taps: ?*anyopaque = null,
    prefill_tap_dev: ?*anyopaque = null,

    // Runtime VRAM buffers
    k_ring: [num_layers]?*anyopaque = @splat(null),
    v_ring: [num_layers]?*anyopaque = @splat(null),
    verify_tap_f16: ?*anyopaque = null,

    ctx_f32: ?[*]f32 = null,
    ctx_f16: ?*anyopaque = null,
    kv_tmp_k: ?[*]f32 = null,
    kv_tmp_v: ?[*]f32 = null,

    residual_f32: ?[*]f32 = null,
    x_f16: ?*anyopaque = null,
    x_conv_f16: ?*anyopaque = null,
    conv_coeffs_f32: ?[*]f32 = null,
    conv_d1_f32: ?[*]f32 = null,
    q_f32: ?[*]f32 = null,
    k_draft_f32: ?[*]f32 = null,
    v_draft_f32: ?[*]f32 = null,
    attn_out_f16: ?*anyopaque = null,
    sub_out_f32: ?[*]f32 = null,
    mlp_gate_f32: ?[*]f32 = null,
    mlp_up_f32: ?[*]f32 = null,
    mlp_act_f16: ?*anyopaque = null,

    h_proj_f32: ?[*]f32 = null,
    topk_pool_v: ?[*]f32 = null,
    topk_pool_i: ?[*]i32 = null,
    cand_ids: ?[*]i32 = null,
    unary_logits: ?[*]f32 = null,
    sel_scores: ?[*]f32 = null,
    q_rows: ?[*]f32 = null,
    chosen_idx: ?[*]i32 = null,
    draft_conf_dev: ?[*]f32 = null,
    draft_toks_dev: ?[*]i32 = null,
    verify_toks_dev: ?[*]i32 = null,
    anchor_tok_dev: ?[*]i32 = null,
    ctx_len_dev: ?[*]i32 = null,
    ver_result_dev: ?[*]i32 = null,
    tree_meta_dev: ?*cuda.CTreeMeta = null,

    // Captured draft CUDA Graphs: [0] = greedy (cfg=null), [1] = stochastic (cfg=sample_cfg_dev)
    draft_graph: [2]?*anyopaque = @splat(null),
    draft_graph_exec: [2]?*anyopaque = @splat(null),
    draft_graph_cfg_ptr: ?*const cuda.CSampleConfig = null,

    // Online empirical adaptive verify controller (M4):
    // t_hat_ms[B]: EWMA full step ms (draft + verify + ingest + commit) per verify width B = 1 + K.
    // slot_acc_ema / slot_conf_ema[mode][e]: per-slot conditional acceptance & confidence (0=greedy, 1=stochastic).
    t_hat_ms: [block_size + 1]f32 = default_t_hat_ms,
    t_obs_cnt: [block_size + 1]u32 = @splat(0),
    slot_acc_ema: [2][gamma]f32 = default_slot_acc_ema,
    slot_conf_ema: [2][gamma]f32 = default_slot_conf_ema,

    pub const default_t_hat_ms = [block_size + 1]f32{ 0.0, 17.0, 20.0, 23.0, 26.5, 29.5, 32.5, 35.0, 37.5 };
    pub const default_slot_acc_ema = [2][gamma]f32{
        .{ 0.86, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74 },
        .{ 0.78, 0.75, 0.72, 0.70, 0.68, 0.66, 0.64 },
    };
    pub const default_slot_conf_ema = [2][gamma]f32{
        .{ 0.88, 0.86, 0.84, 0.82, 0.80, 0.78, 0.76 },
        .{ 0.62, 0.58, 0.55, 0.52, 0.50, 0.48, 0.46 },
    };

    pub fn deinit(self: *DFlash2) void {
        for (0..2) |i| {
            if (self.draft_graph_exec[i]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
            if (self.draft_graph[i]) |g| _ = cuda.q4_cuda_graph_destroy(g);
        }
        self.weights_arena.deinit();
        self.runtime_arena.deinit();
        if (self.pinned_codebooks) |p| {
            _ = cuda.q4_cuda_free_host(p);
            self.pinned_codebooks = null;
        }
        if (self.pinned_prefill_taps) |p| {
            _ = cuda.q4_cuda_free_host(p);
            self.pinned_prefill_taps = null;
        }
        self.* = .{};
    }

    pub fn reset_state(self: *DFlash2, stream: ?*anyopaque) void {
        if (!self.enabled) return;
        const layer_b: usize = @intCast(kv_ring_layer_bytes());
        for (0..num_layers) |l| {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(self.k_ring[l].?, 0, layer_b, stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(self.v_ring[l].?, 0, layer_b, stream));
        }
        // Soft-blend per-slot acceptance priors on new conversation while preserving measured hardware T_hat[B].
        for (0..2) |m| {
            for (0..gamma) |e| {
                self.slot_acc_ema[m][e] = 0.5 * self.slot_acc_ema[m][e] + 0.5 * default_slot_acc_ema[m][e];
                self.slot_conf_ema[m][e] = 0.5 * self.slot_conf_ema[m][e] + 0.5 * default_slot_conf_ema[m][e];
            }
        }
    }

    pub fn load(self: *DFlash2, cfg: DFlash2Config) bool {
        self.* = .{};
        if (!cfg.is_active()) return true;
        const t0 = tiger.clock_monotonic_ns();

        var sf_buf: [1024]u8 = undefined;
        const sf_path = tiger.format_path_z(&sf_buf, cfg.dir, "/model.safetensors");
        var sf: safetensors.SafetensorsFile = .{};
        if (!sf.open_file(sf_path)) {
            tiger.print_stderr("[dflash2] Failed to open {s}/model.safetensors\n", .{cfg.dir});
            return false;
        }
        defer sf.close_file();

        self.mode = cfg.mode;
        const eff_v: u32 = if (cfg.lm_vocab == 0 or cfg.lm_vocab > constants.vocab_size)
            constants.vocab_size
        else
            (cfg.lm_vocab & ~@as(u32, 15));
        self.lm_vocab = @max(eff_v, 1024);
        self.draft_temp_alpha = cfg.draft_temp_alpha;
        if (std.c.getenv("SQUID_DFLASH2_DRAFT_ALPHA")) |env_p| {
            if (std.fmt.parseFloat(f32, std.mem.span(env_p))) |v| {
                if (v >= 0.25 and v <= 2.0) self.draft_temp_alpha = v;
            } else |_| {}
        }
        self.tree_enable = true;
        if (std.c.getenv("SQUID_DFLASH2_TREE")) |env_t| {
            const sv = std.mem.span(env_t);
            if (sv.len > 0 and sv[0] == '0') self.tree_enable = false;
        }
        if (std.c.getenv("SQUID_DFLASH2_TREE_MARGIN")) |env_m| {
            if (std.fmt.parseFloat(f32, std.mem.span(env_m))) |v| {
                if (v >= 0.0 and v <= 2.0) {
                    self.tree_margin_greedy = v;
                    self.tree_margin_stoch = v;
                }
            } else |_| {}
        }
        self.ckpt_hash = sf.header_hash();

        const dk = dense_kind_for(cfg.mode);
        const w_bytes = predict_weights_vram_bytes(cfg.mode);
        const r_bytes = predict_runtime_vram_bytes();
        self.weights_arena = vram_arena.VRAMArena.init(w_bytes);
        self.runtime_arena = vram_arena.VRAMArena.init(r_bytes);

        // Check packed disk cache for instant startup
        const use_cache = !tiger.env_flag_enabled("SQUID_NO_WEIGHT_CACHE");
        var cache_path_buf: [1024]u8 = undefined;
        var cache_tmp_buf: [1064]u8 = undefined;
        const cp_slice = std.fmt.bufPrint(&cache_path_buf, "{s}/qwen4-dflash2-{s}.cache\x00", .{ cfg.dir, cfg.mode.name() }) catch unreachable;
        const cache_path_z: [*:0]const u8 = @ptrCast(cp_slice.ptr);
        const ct_slice = std.fmt.bufPrint(&cache_tmp_buf, "{s}/qwen4-dflash2-{s}.cache.tmp.{d}\x00", .{ cfg.dir, cfg.mode.name(), tiger.getpid() }) catch unreachable;
        const cache_tmp_z: [*:0]const u8 = @ptrCast(ct_slice.ptr);

        const expected_hdr: DF2CacheHeader = .{
            .quant_mode = @intFromEnum(cfg.mode),
            .sf_file_bytes = sf.file_bytes,
            .sf_header_hash = sf.header_hash(),
            .weights_bytes = w_bytes,
            .scale_count = 0,
        };
        var scales: ScaleTracker = .{};
        var cache_hit = false;
        if (use_cache) {
            const fd = tiger.open(cache_path_z, tiger.O_RDONLY, @as(u32, 0));
            if (fd >= 0) {
                defer _ = tiger.close(fd);
                var page: [df2_cache_header_page]u8 align(8) = undefined;
                if (tiger.read_fd_exact(fd, &page)) {
                    const hdr: *const DF2CacheHeader = @ptrCast(@alignCast(&page[0]));
                    const fsize = tiger.lseek(fd, 0, tiger.SEEK_END);
                    if (std.mem.eql(u8, &hdr.magic, &df2_cache_magic) and
                        hdr.version == df2_cache_version and
                        hdr.quant_mode == expected_hdr.quant_mode and
                        hdr.sf_file_bytes == expected_hdr.sf_file_bytes and
                        hdr.sf_header_hash == expected_hdr.sf_header_hash and
                        hdr.weights_bytes == expected_hdr.weights_bytes and
                        hdr.scale_count <= df2_max_scales and
                        fsize == @as(i64, @intCast(df2_cache_header_page + w_bytes)))
                    {
                        const sc_bytes = @as(usize, hdr.scale_count) * @sizeOf(f32);
                        @memcpy(std.mem.sliceAsBytes(scales.values[0..hdr.scale_count]), page[128 .. 128 + sc_bytes]);
                        scales.replay = true;
                        scales.expected = hdr.scale_count;
                        cache_hit = true;
                    }
                }
            }
        }

        // Temp device staging buffer for FP8/NVFP4 quantization (max matrix: fc [2048, 10240] * 2 = 40 MiB)
        var d_stage: ?*anyopaque = null;
        var d_amax: ?*anyopaque = null;
        if (!cache_hit and dk != .bf16) {
            tiger.assert_cuda(cuda.q4_cuda_malloc(&d_stage, @as(usize, hidden_dim) * tap_concat_dim * 2));
            tiger.assert_cuda(cuda.q4_cuda_malloc(&d_amax, 256));
        }
        defer {
            if (d_stage) |p| _ = cuda.q4_cuda_free(p);
            if (d_amax) |p| _ = cuda.q4_cuda_free(p);
        }
        const dummy_ptr: *anyopaque = @ptrCast(self.weights_arena.base_ptr.?);
        const d_stage_p: *anyopaque = d_stage orelse dummy_ptr;
        const d_amax_p: *f32 = @ptrCast(@alignCast(d_amax orelse dummy_ptr));

        // 1. Load weights into weights_arena (exact order matches predict_weights_vram_bytes!)
        self.w.fc = self.load_linear(&sf, "fc.weight", hidden_dim, tap_concat_dim, dk, d_stage_p, d_amax_p, &scales);
        self.w.hidden_norm = self.upload_bf16(&sf, "hidden_norm.weight", hidden_dim, scales.replay);
        self.w.final_norm = self.upload_bf16(&sf, "norm.weight", hidden_dim, scales.replay);
        self.w.sel_hidden_proj = self.load_linear(&sf, "candidate_selector.hidden_projection.weight", sel_rank, hidden_dim, .bf16, d_stage_p, d_amax_p, &scales);

        for (0..num_layers) |l| {
            const lw = &self.w.layers[l];
            lw.input_ln = self.upload_bf16_fmt(&sf, "layers.{d}.input_layernorm.weight", .{l}, hidden_dim, scales.replay);
            lw.post_attn_ln = self.upload_bf16_fmt(&sf, "layers.{d}.post_attention_layernorm.weight", .{l}, hidden_dim, scales.replay);
            lw.q_proj = self.load_linear_fmt(&sf, "layers.{d}.self_attn.q_proj.weight", .{l}, hidden_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.k_proj = self.load_linear_fmt(&sf, "layers.{d}.self_attn.k_proj.weight", .{l}, kv_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.v_proj = self.load_linear_fmt(&sf, "layers.{d}.self_attn.v_proj.weight", .{l}, kv_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.o_proj = self.load_linear_fmt(&sf, "layers.{d}.self_attn.o_proj.weight", .{l}, hidden_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.q_norm = self.upload_bf16_fmt(&sf, "layers.{d}.self_attn.q_norm.weight", .{l}, head_dim, scales.replay);
            lw.k_norm = self.upload_bf16_fmt(&sf, "layers.{d}.self_attn.k_norm.weight", .{l}, head_dim, scales.replay);
            lw.gate_proj = self.load_linear_fmt(&sf, "layers.{d}.mlp.gate_proj.weight", .{l}, inter_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.up_proj = self.load_linear_fmt(&sf, "layers.{d}.mlp.up_proj.weight", .{l}, inter_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.down_proj = self.load_linear_fmt(&sf, "layers.{d}.mlp.down_proj.weight", .{l}, hidden_dim, inter_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.attn_conv.base_kernel = self.upload_bf16_fmt(&sf, "layers.{d}.attention_conv.base_kernel", .{l}, 2 * 2 * hidden_dim, scales.replay);
            lw.mlp_conv.base_kernel = self.upload_bf16_fmt(&sf, "layers.{d}.mlp_conv.base_kernel", .{l}, 2 * 2 * hidden_dim, scales.replay);
            lw.attn_conv.kernel_proj = self.load_linear_fmt(&sf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}, conv_proj_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
            lw.mlp_conv.kernel_proj = self.load_linear_fmt(&sf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}, conv_proj_dim, hidden_dim, dk, d_stage_p, d_amax_p, &scales);
        }

        self.weights_arena.assert_exact_fill();
        if (cache_hit) {
            tiger.assert(scales.count == scales.expected);
            load_arena_cache(cache_path_z, self.weights_arena.base_ptr.?, w_bytes, sf.bounce);
        } else {
            tiger.assert_cuda(cuda.q4_cuda_device_sync());
            if (use_cache) {
                var save_hdr = expected_hdr;
                save_hdr.scale_count = scales.count;
                save_arena_cache(cache_tmp_z, cache_path_z, &save_hdr, scales.values[0..scales.count], self.weights_arena.base_ptr.?, w_bytes, sf.bounce);
            }
        }

        // 2. Load selector codebooks [248320, 256] BF16 x 2 into mapped pinned host RAM (0 MiB VRAM!)
        const cb_bytes: u64 = @as(u64, constants.vocab_size) * sel_rank * 2;
        tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&self.pinned_codebooks, @intCast(2 * cb_bytes), 2)); // cudaHostAllocMapped = 2
        var cb_dev: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&cb_dev, self.pinned_codebooks.?));
        const cb_host_u8: [*]u8 = @ptrCast(self.pinned_codebooks.?);
        const cb_dev_u8: [*]u8 = @ptrCast(cb_dev.?);
        const pred_info = sf.lookup("candidate_selector.predecessor_codebook");
        const succ_info = sf.lookup("candidate_selector.successor_codebook");
        tiger.assert(pred_info.byte_length == cb_bytes and succ_info.byte_length == cb_bytes);
        var jobs = [_]safetensors.SafetensorsFile.HostCopyJob{
            .{ .file_off = sf.data_base_offset + pred_info.data_offset, .dst = cb_host_u8, .len = cb_bytes },
            .{ .file_off = sf.data_base_offset + succ_info.data_offset, .dst = cb_host_u8 + @as(usize, @intCast(cb_bytes)), .len = cb_bytes },
        };
        sf.copy_jobs_to_host_parallel(&jobs);
        self.pred_cb_dev = @ptrCast(cb_dev_u8);
        self.succ_cb_dev = @ptrCast(cb_dev_u8 + @as(usize, @intCast(cb_bytes)));
        self.w.pred_codebook = self.pred_cb_dev;
        self.w.succ_codebook = self.succ_cb_dev;

        // 3. Allocate mapped pinned host RAM for prefill taps [2048, 10240] FP16 (40 MiB host RAM, 0 MiB VRAM!)
        const pre_tap_bytes: usize = @as(usize, window_size) * tap_concat_dim * 2;
        tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&self.pinned_prefill_taps, pre_tap_bytes, 2)); // cudaHostAllocMapped = 2
        tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&self.prefill_tap_dev, self.pinned_prefill_taps.?));

        // 4. Allocate runtime VRAM buffers from runtime_arena
        const layer_b = kv_ring_layer_bytes();
        for (0..num_layers) |l| {
            self.k_ring[l] = self.runtime_arena.alloc_raw(layer_b);
            self.v_ring[l] = self.runtime_arena.alloc_raw(layer_b);
        }
        self.verify_tap_f16 = self.runtime_arena.alloc_raw(@as(u64, block_size) * tap_concat_dim * 2);

        self.ctx_f32 = self.runtime_arena.alloc_many(f32, ingest_chunk_max * hidden_dim);
        self.ctx_f16 = self.runtime_arena.alloc_raw(@as(u64, ingest_chunk_max) * hidden_dim * 2);
        self.kv_tmp_k = self.runtime_arena.alloc_many(f32, ingest_chunk_max * kv_dim);
        self.kv_tmp_v = self.runtime_arena.alloc_many(f32, ingest_chunk_max * kv_dim);

        self.residual_f32 = self.runtime_arena.alloc_many(f32, block_size * hidden_dim);
        self.x_f16 = self.runtime_arena.alloc_raw(@as(u64, block_size) * hidden_dim * 2);
        self.x_conv_f16 = self.runtime_arena.alloc_raw(@as(u64, block_size) * hidden_dim * 2);
        self.conv_coeffs_f32 = self.runtime_arena.alloc_many(f32, block_size * conv_proj_dim);
        self.conv_d1_f32 = self.runtime_arena.alloc_many(f32, block_size * 2 * 128);
        self.q_f32 = self.runtime_arena.alloc_many(f32, block_size * hidden_dim);
        self.k_draft_f32 = self.runtime_arena.alloc_many(f32, block_size * kv_dim);
        self.v_draft_f32 = self.runtime_arena.alloc_many(f32, block_size * kv_dim);
        self.attn_out_f16 = self.runtime_arena.alloc_raw(@as(u64, block_size) * hidden_dim * 2);
        self.sub_out_f32 = self.runtime_arena.alloc_many(f32, block_size * hidden_dim);
        self.mlp_gate_f32 = self.runtime_arena.alloc_many(f32, block_size * inter_dim);
        self.mlp_up_f32 = self.runtime_arena.alloc_many(f32, block_size * inter_dim);
        self.mlp_act_f16 = self.runtime_arena.alloc_raw(@as(u64, block_size) * inter_dim * 2);

        self.h_proj_f32 = self.runtime_arena.alloc_many(f32, gamma * sel_rank);
        self.topk_pool_v = self.runtime_arena.alloc_many(f32, gamma * topk_ctas * sel_topk);
        self.topk_pool_i = self.runtime_arena.alloc_many(i32, gamma * topk_ctas * sel_topk);
        self.cand_ids = self.runtime_arena.alloc_many(i32, gamma * sel_topk);
        self.unary_logits = self.runtime_arena.alloc_many(f32, gamma * sel_topk);
        self.sel_scores = self.runtime_arena.alloc_many(f32, gamma * sel_topk * sel_topk);
        self.q_rows = self.runtime_arena.alloc_many(f32, gamma * sel_topk);
        self.chosen_idx = self.runtime_arena.alloc_many(i32, gamma);
        self.draft_conf_dev = self.runtime_arena.alloc_many(f32, gamma);
        self.draft_toks_dev = self.runtime_arena.alloc_many(i32, gamma);
        self.verify_toks_dev = self.runtime_arena.alloc_many(i32, block_size);
        self.anchor_tok_dev = self.runtime_arena.alloc_many(i32, 1);
        self.ctx_len_dev = self.runtime_arena.alloc_many(i32, 1);
        // Pack ver_result_dev [4]i32 (+0) and tree_meta_dev CTreeMeta (+64) into the same 256B aligned slot (0 extra VRAM!)
        const ver_slot: [*]u8 = @ptrCast(self.runtime_arena.alloc_raw(128));
        self.ver_result_dev = @ptrCast(@alignCast(ver_slot));
        self.tree_meta_dev = @ptrCast(@alignCast(ver_slot + 64));

        self.runtime_arena.assert_exact_fill();
        self.w.loaded = 1;
        self.enabled = true;

        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;
        const w_mib = @as(f64, @floatFromInt(w_bytes)) / (1024.0 * 1024.0);
        const r_mib = @as(f64, @floatFromInt(r_bytes)) / (1024.0 * 1024.0);
        tiger.print_stdout(
            "[dflash2] Loaded block-8 draft mode={s} in {d:.2}s (cache={s}) | VRAM={d:.1} MiB (weights={d:.1} MiB + KV/scratch={d:.1} MiB) | pinned codebooks=242.5 MiB | lm_vocab={d} | 1-fork-tree={s}\n",
            .{ cfg.mode.name(), dt_s, if (cache_hit) "hit" else if (use_cache) "miss+saved" else "off", w_mib + r_mib, w_mib, r_mib, self.lm_vocab, if (self.tree_enable) "on" else "off" },
        );
        return true;
    }

    /// Project tapped target features [n_tokens, 10240] FP16 -> ctx_hidden -> 5-layer KV ring at start_pos..start_pos+n_tokens-1.
    pub fn ingest_context_kv(
        self: *DFlash2,
        taps_dev: *const anyopaque,
        n_tokens: u32,
        start_pos: u32,
        gemm_scratch: ?*anyopaque,
        stream: ?*anyopaque,
    ) void {
        if (!self.enabled or n_tokens == 0) return;
        const max_chunk: u32 = if (gemm_scratch != null) ingest_chunk_max else 8;
        const taps_u8: [*]const u8 = @ptrCast(taps_dev);
        const row_bytes: usize = @as(usize, tap_concat_dim) * 2;

        var off: u32 = 0;
        while (off < n_tokens) {
            const take: u32 = @min(n_tokens - off, max_chunk);
            const ti: i32 = @intCast(take);
            const row_ptr: *const anyopaque = @ptrCast(taps_u8 + @as(usize, off) * row_bytes);

            cuda.q4_linear_forward(&self.w.fc, row_ptr, self.ctx_f32.?, gemm_scratch, ti, 0, stream);
            cuda.q4_dflash2_rmsnorm_f32_to_f16(self.ctx_f32.?, self.w.hidden_norm.?, self.ctx_f16.?, ti, stream);

            for (0..num_layers) |l| {
                const lw = &self.w.layers[l];
                cuda.q4_linear_forward(&lw.k_proj, self.ctx_f16.?, self.kv_tmp_k.?, gemm_scratch, ti, 0, stream);
                cuda.q4_linear_forward(&lw.v_proj, self.ctx_f16.?, self.kv_tmp_v.?, gemm_scratch, ti, 0, stream);
                cuda.q4_dflash2_kv_store(
                    self.kv_tmp_k.?,
                    self.kv_tmp_v.?,
                    lw.k_norm.?,
                    self.k_ring[l].?,
                    self.v_ring[l].?,
                    null,
                    @intCast(start_pos + off),
                    ti,
                    stream,
                );
            }
            off += take;
        }
    }

    fn emit_draft_kernels(
        self: *DFlash2,
        embed_dev: *const anyopaque,
        lm_head: *const cuda.CLinearWeight,
        logits_f32: [*]f32,
        cfg_dev: ?*const cuda.CSampleConfig,
        stream: ?*anyopaque,
    ) void {
        const Bi: i32 = @intCast(block_size);
        const Gi: i32 = @intCast(gamma);

        // 1. Gather [anchor_tok, MASK x 7] -> residual_f32 + input_layernorm[0] -> x_f16
        cuda.q4_dflash2_embed_block(
            embed_dev,
            self.anchor_tok_dev.?,
            mask_token_id,
            self.w.layers[0].input_ln.?,
            self.residual_f32.?,
            self.x_f16.?,
            stream,
        );

        // 2. 5 causal SWA-2048 GQA + 2-tap dynamic conv + SwiGLU layers
        for (0..num_layers) |l| {
            const lw = &self.w.layers[l];
            // Attention grouped conv prepare
            cuda.q4_linear_forward(&lw.attn_conv.kernel_proj, self.x_f16.?, self.conv_coeffs_f32.?, null, Bi, 0, stream);
            cuda.q4_dflash2_conv_prepare(self.conv_coeffs_f32.?, self.x_f16.?, lw.attn_conv.base_kernel.?, self.x_conv_f16.?, self.conv_d1_f32.?, stream);

            // QKV + causal SWA-2048 GQA attention + O proj
            cuda.q4_linear_forward_triple(&lw.q_proj, self.q_f32.?, &lw.k_proj, self.k_draft_f32.?, &lw.v_proj, self.v_draft_f32.?, self.x_conv_f16.?, null, Bi, stream);
            cuda.q4_dflash2_gqa_attn(
                self.q_f32.?,
                self.k_draft_f32.?,
                self.v_draft_f32.?,
                lw.q_norm.?,
                lw.k_norm.?,
                self.k_ring[l].?,
                self.v_ring[l].?,
                self.ctx_len_dev.?,
                self.attn_out_f16.?,
                stream,
            );
            cuda.q4_linear_forward(&lw.o_proj, self.attn_out_f16.?, self.sub_out_f32.?, null, Bi, 0, stream);

            // Attention conv finish + residual add + post_attention_layernorm
            cuda.q4_dflash2_conv_finish_add_rmsnorm(
                self.sub_out_f32.?,
                self.conv_d1_f32.?,
                lw.attn_conv.base_kernel.?,
                self.residual_f32.?,
                lw.post_attn_ln.?,
                self.x_f16.?,
                stream,
            );

            // MLP grouped conv prepare
            cuda.q4_linear_forward(&lw.mlp_conv.kernel_proj, self.x_f16.?, self.conv_coeffs_f32.?, null, Bi, 0, stream);
            cuda.q4_dflash2_conv_prepare(self.conv_coeffs_f32.?, self.x_f16.?, lw.mlp_conv.base_kernel.?, self.x_conv_f16.?, self.conv_d1_f32.?, stream);

            // SwiGLU MLP
            cuda.q4_linear_forward_pair(&lw.gate_proj, self.mlp_gate_f32.?, &lw.up_proj, self.mlp_up_f32.?, self.x_conv_f16.?, null, Bi, stream);
            cuda.q4_dflash2_swiglu(self.mlp_gate_f32.?, self.mlp_up_f32.?, self.mlp_act_f16.?, stream);
            cuda.q4_linear_forward(&lw.down_proj, self.mlp_act_f16.?, self.sub_out_f32.?, null, Bi, 0, stream);

            // MLP conv finish + residual add + next layer's input_layernorm (or final_norm after layer 4!)
            const next_ln = if (l + 1 < num_layers) self.w.layers[l + 1].input_ln.? else self.w.final_norm.?;
            cuda.q4_dflash2_conv_finish_add_rmsnorm(
                self.sub_out_f32.?,
                self.conv_d1_f32.?,
                lw.mlp_conv.base_kernel.?,
                self.residual_f32.?,
                next_ln,
                self.x_f16.?,
                stream,
            );
        }

        // 3. Candidate Path Selector on slots 1..7 (skipping anchor slot 0!)
        const x_u8: [*]const u8 = @ptrCast(self.x_f16.?);
        const pred_hidden_f16: *const anyopaque = @ptrCast(x_u8 + @as(usize, hidden_dim) * 2);

        var draft_lm = lm_head.*;
        draft_lm.rows = @intCast(self.lm_vocab);
        cuda.q4_linear_forward(&draft_lm, pred_hidden_f16, logits_f32, null, Gi, 0, stream);
        cuda.q4_dflash2_topk16(
            logits_f32,
            self.topk_pool_v.?,
            self.topk_pool_i.?,
            self.cand_ids.?,
            self.unary_logits.?,
            @intCast(self.lm_vocab),
            stream,
        );
        cuda.q4_linear_forward(&self.w.sel_hidden_proj, pred_hidden_f16, self.h_proj_f32.?, null, Gi, 0, stream);
        const t_en: i32 = if (self.tree_enable) 1 else 0;
        const t_margin: f32 = if (cfg_dev == null) self.tree_margin_greedy else self.tree_margin_stoch;
        cuda.q4_dflash2_select_path(
            self.h_proj_f32.?,
            self.cand_ids.?,
            self.unary_logits.?,
            self.anchor_tok_dev.?,
            self.pred_cb_dev.?,
            self.succ_cb_dev.?,
            self.sel_scores.?,
            cfg_dev,
            self.draft_temp_alpha,
            t_en,
            t_margin,
            self.draft_toks_dev.?,
            self.verify_toks_dev.?,
            self.q_rows.?,
            self.chosen_idx.?,
            self.draft_conf_dev.?,
            self.tree_meta_dev,
            stream,
        );
    }

    pub fn draft_block(
        self: *DFlash2,
        anchor_tok: i32,
        ctx_len: u32,
        embed_dev: *const anyopaque,
        lm_head: *const cuda.CLinearWeight,
        logits_f32: [*]f32,
        sample_cfg_dev: ?*const cuda.CSampleConfig,
        use_graphs: bool,
        stream: ?*anyopaque,
        out_drafts: *[gamma]i32,
        out_conf: *[gamma]f32,
        out_tree_meta: *cuda.CTreeMeta,
    ) void {
        const ctx_i32: i32 = @intCast(ctx_len);
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.anchor_tok_dev.?), @ptrCast(&anchor_tok), 4, stream));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.ctx_len_dev.?), @ptrCast(&ctx_i32), 4, stream));

        const gslot: usize = if (sample_cfg_dev == null) 0 else 1;
        if (use_graphs and (gslot == 0 or self.draft_graph_cfg_ptr == null or self.draft_graph_cfg_ptr == sample_cfg_dev)) {
            if (self.draft_graph_exec[gslot] == null) {
                if (gslot == 1) self.draft_graph_cfg_ptr = sample_cfg_dev;
                tiger.assert_cuda(cuda.q4_cuda_stream_sync(stream.?));
                tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(stream.?));
                self.emit_draft_kernels(embed_dev, lm_head, logits_f32, sample_cfg_dev, stream);
                tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(stream.?, &self.draft_graph[gslot]));
                tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.draft_graph_exec[gslot], self.draft_graph[gslot].?));
            }
            tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.draft_graph_exec[gslot].?, stream.?));
        } else {
            self.emit_draft_kernels(embed_dev, lm_head, logits_f32, sample_cfg_dev, stream);
        }

        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(out_drafts), @ptrCast(self.draft_toks_dev.?), @as(usize, gamma) * 4, stream));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(out_conf), @ptrCast(self.draft_conf_dev.?), @as(usize, gamma) * 4, stream));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(out_tree_meta), @ptrCast(self.tree_meta_dev.?), @sizeOf(cuda.CTreeMeta), stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(stream.?));
    }

    /// Pick optimal verify draft width K from discrete 3-tier graph-friendly set {2, 4, max_k}
    /// (B in {3, 5, 8} x 2 parities = 6 verify graphs) maximizing E[commit(K)] / T_hat[1 + K].
    pub fn choose_adaptive_k(self: *const DFlash2, conf: *const [gamma]f32, max_k: u32, stochastic: bool) u32 {
        return self.choose_adaptive_k_tree(conf, max_k, stochastic, null);
    }

    pub fn choose_adaptive_k_tree(
        self: *const DFlash2,
        conf: *const [gamma]f32,
        max_k: u32,
        stochastic: bool,
        tree_meta: ?*const cuda.CTreeMeta,
    ) u32 {
        if (max_k <= 2) return max_k;
        var cand_buf: [3]u32 = .{ 2, 0, 0 };
        var n_cand: usize = 1;
        if (max_k > 4) {
            cand_buf[n_cand] = 4;
            n_cand += 1;
        }
        cand_buf[n_cand] = max_k;
        n_cand += 1;

        const m: usize = if (stochastic) 1 else 0;
        const beta: f32 = if (stochastic) 0.35 else 0.75;
        const forked_b8 = (max_k == gamma) and (tree_meta != null) and tree_meta.?.is_forked();
        var best_k: u32 = cand_buf[0];
        var best_rate: f32 = 0.0;
        for (cand_buf[0..n_cand]) |k| {
            const is_tree_k = forked_b8 and (k == gamma);
            const trunk_steps: u32 = if (is_tree_k) @intCast(tree_meta.?.trunk_len) else k;
            var prod: f32 = 1.0;
            var exp_commit: f32 = 1.0;
            var i: u32 = 0;
            while (i < trunk_steps) : (i += 1) {
                const p_emp = self.slot_acc_ema[m][i];
                const c_ref = @max(self.slot_conf_ema[m][i], 0.10);
                const c_cur = @min(@max(conf[i], 0.0), 1.0);
                const ratio_p = @min(@max(c_cur * (p_emp / c_ref), 0.02), 0.99);
                const p = @min(@max((1.0 - beta) * p_emp + beta * ratio_p, 0.02), 0.99);
                prod *= p;
                exp_commit += prod;
            }
            if (is_tree_k) {
                exp_commit += @max(tree_meta.?.tree_gain, 0.0);
            }
            const b: usize = @intCast(1 + k);
            // Price ~0.45 ms GDN single-fork checkpoint cost accurately so B=8 forks only when net tok/s wins
            const fork_cost_ms: f32 = if (is_tree_k) 0.45 else 0.0;
            const cost = @max(self.t_hat_ms[b] + fork_cost_ms, 0.5);
            const rate = exp_commit / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    /// Update online per-slot conditional acceptance p_hat[e] and EWMA step latency T_hat[B].
    /// Pass `step_ms <= 0.0` on graph-capture steps to update p_hat[e] without polluting T_hat[B].
    pub fn record_adaptive_obs(
        self: *DFlash2,
        b_ver: u32,
        n_draft: u32,
        n_accept: u32,
        conf: *const [gamma]f32,
        stochastic: bool,
        step_ms: f32,
    ) void {
        const m: usize = if (stochastic) 1 else 0;
        const reached: u32 = @min(@min(n_accept + 1, n_draft), gamma);
        const alpha_p: f32 = 0.08;
        var e: u32 = 0;
        while (e < reached) : (e += 1) {
            const y: f32 = if (e < n_accept) 1.0 else 0.0;
            const c_obs: f32 = @min(@max(conf[e], 0.0), 1.0);
            self.slot_acc_ema[m][e] = (1.0 - alpha_p) * self.slot_acc_ema[m][e] + alpha_p * y;
            self.slot_conf_ema[m][e] = (1.0 - alpha_p) * self.slot_conf_ema[m][e] + alpha_p * c_obs;
        }

        if (step_ms > 0.5 and step_ms < 250.0 and b_ver >= 2 and b_ver <= block_size) {
            const b: usize = @intCast(b_ver);
            if (self.t_obs_cnt[b] == 0) {
                self.t_hat_ms[b] = step_ms;
                // Anchor unvisited widths proportionally to the observed GPU/context speed.
                const base_ratio = default_t_hat_ms[b];
                var ub: usize = 2;
                while (ub <= block_size) : (ub += 1) {
                    if (ub != b and self.t_obs_cnt[ub] == 0) {
                        self.t_hat_ms[ub] = step_ms * (default_t_hat_ms[ub] / base_ratio);
                    }
                }
            } else {
                const cur = self.t_hat_ms[b];
                const clamped = @min(@max(step_ms, cur * 0.5), cur * 1.8);
                const alpha_t: f32 = if (self.t_obs_cnt[b] < 4) 0.30 else 0.12;
                self.t_hat_ms[b] = (1.0 - alpha_t) * cur + alpha_t * clamped;
            }
            self.t_obs_cnt[b] +|= 1;
            // Keep canonical 3-tier widths monotone against transient jitter.
            if (self.t_hat_ms[5] < self.t_hat_ms[3]) self.t_hat_ms[5] = self.t_hat_ms[3];
            if (self.t_hat_ms[8] < self.t_hat_ms[5]) self.t_hat_ms[8] = self.t_hat_ms[5];
        }
    }

    pub fn save_kv_ring(self: *const DFlash2, dst: []u8) void {
        tiger.assert(dst.len == kv_ring_total_bytes());
        const lb: usize = @intCast(kv_ring_layer_bytes());
        var off: usize = 0;
        for (0..num_layers) |l| {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(dst[off..].ptr), self.k_ring[l].?, lb));
            off += lb;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(dst[off..].ptr), self.v_ring[l].?, lb));
            off += lb;
        }
    }

    pub fn restore_kv_ring(self: *DFlash2, src: []const u8, stream: ?*anyopaque) void {
        tiger.assert(src.len == kv_ring_total_bytes());
        const lb: usize = @intCast(kv_ring_layer_bytes());
        var off: usize = 0;
        for (0..num_layers) |l| {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(self.k_ring[l].?, @ptrCast(src[off..].ptr), lb, stream));
            off += lb;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(self.v_ring[l].?, @ptrCast(src[off..].ptr), lb, stream));
            off += lb;
        }
    }

    // ---- Internal safetensors loaders ----

    fn upload_bf16(self: *DFlash2, sf: *const safetensors.SafetensorsFile, name: []const u8, elems: u64, skip_copy: bool) *anyopaque {
        const bytes = elems * 2;
        const dst = self.weights_arena.alloc_raw(bytes);
        if (!skip_copy) {
            const info = sf.lookup(name);
            tiger.assert(info.byte_length == bytes);
            sf.copy_to_device(info, dst, bytes);
        }
        return dst;
    }

    fn upload_bf16_fmt(self: *DFlash2, sf: *const safetensors.SafetensorsFile, comptime fmt: []const u8, args: anytype, elems: u64, skip_copy: bool) *anyopaque {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.upload_bf16(sf, name, elems, skip_copy);
    }

    fn load_linear(
        self: *DFlash2,
        sf: *const safetensors.SafetensorsFile,
        name: []const u8,
        rows: u32,
        cols: u32,
        kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CLinearWeight {
        const raw_bytes = @as(u64, rows) * cols * 2;
        var lw: cuda.CLinearWeight = .{
            .kind = @intFromEnum(kind),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .global_scale = 1.0,
        };
        switch (kind) {
            .bf16 => {
                const dst = self.weights_arena.alloc_raw(raw_bytes);
                if (!scales.replay) {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, dst, raw_bytes);
                }
                lw.data = dst;
            },
            .fp8 => {
                const dst = self.weights_arena.alloc_raw(@as(u64, rows) * cols);
                const rs = self.weights_arena.alloc_many(f32, rows);
                if (!scales.replay) {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, d_stage, raw_bytes);
                    cuda.q4_pack_bf16_to_fp8(d_stage, dst, rs, @intCast(rows), @intCast(cols));
                }
                lw.data = dst;
                lw.row_scales = rs;
            },
            .nvfp4 => {
                const dst = self.weights_arena.alloc_raw(@as(u64, rows) * (cols / 2));
                const sc = self.weights_arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
                if (scales.replay) {
                    lw.global_scale = scales.next();
                } else {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, d_stage, raw_bytes);
                    lw.global_scale = cuda.q4_pack_bf16_to_nvfp4(d_stage, dst, sc, d_amax, @intCast(rows), @intCast(cols));
                    scales.record(lw.global_scale);
                }
                lw.data = dst;
                lw.scales = sc;
            },
        }
        return lw;
    }

    fn load_linear_fmt(
        self: *DFlash2,
        sf: *const safetensors.SafetensorsFile,
        comptime fmt: []const u8,
        args: anytype,
        rows: u32,
        cols: u32,
        kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CLinearWeight {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.load_linear(sf, name, rows, cols, kind, d_stage, d_amax, scales);
    }
};

fn load_arena_cache(path_z: [*:0]const u8, dev_base: *anyopaque, total_bytes: u64, pinned_bounce: ?[*]u8) void {
    // Keep buffered O_RDONLY so warm page-cache hits stay fast (~0.3s on 150 MiB cache),
    // while double-buffering 2 x 16 MiB H2D chunks on independent CUDA streams.
    const fd = tiger.open(path_z, tiger.O_RDONLY, @as(u32, 0));
    tiger.assert(fd >= 0);
    defer _ = tiger.close(fd);

    const chunk_cap: usize = 16 * 1024 * 1024;
    var owned: []u8 = &.{};
    const base_buf: [*]u8 = if (pinned_bounce) |b| b else blk: {
        owned = tiger.alloc_host_zeroed(u8, 2 * chunk_cap);
        break :blk owned.ptr;
    };
    defer if (owned.len > 0) tiger.free_host_slice(u8, owned);
    const bufs = [2][*]u8{ base_buf, base_buf + chunk_cap };

    var streams = [2]?*anyopaque{ null, null };
    tiger.assert_cuda(cuda.q4_cuda_stream_create(&streams[0]));
    tiger.assert_cuda(cuda.q4_cuda_stream_create(&streams[1]));
    defer {
        _ = cuda.q4_cuda_stream_destroy(streams[0].?);
        _ = cuda.q4_cuda_stream_destroy(streams[1].?);
    }

    const dev_u8: [*]u8 = @ptrCast(dev_base);
    var off: u64 = 0;
    var chunk_idx: usize = 0;
    while (off < total_bytes) : (chunk_idx += 1) {
        const slot = chunk_idx & 1;
        if (chunk_idx >= 2) {
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[slot].?));
        }
        const take: usize = @intCast(@min(total_bytes - off, @as(u64, chunk_cap)));
        const foff: i64 = @intCast(@as(u64, df2_cache_header_page) + off);
        const buf = bufs[slot];
        var got: usize = 0;
        while (got < take) {
            const r = tiger.pread(fd, buf + got, take - got, foff + @as(i64, @intCast(got)));
            if (r < 0) {
                if (tiger.get_errno() == tiger.EINTR) continue;
                @panic("Failed reading dflash2 weight cache");
            }
            if (r == 0) break;
            got += @intCast(r);
        }
        tiger.assert(got == take);
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dev_u8 + @as(usize, @intCast(off))), @ptrCast(buf), take, streams[slot]));
        off += take;
    }
    tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[0].?));
    tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[1].?));
}

fn save_arena_cache(
    tmp_z: [*:0]const u8,
    final_z: [*:0]const u8,
    hdr: *const DF2CacheHeader,
    scales: []const f32,
    dev_base: *const anyopaque,
    total_bytes: u64,
    pinned_bounce: ?[*]u8,
) void {
    const fd = tiger.open(tmp_z, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
    if (fd < 0) return;
    const chunk_cap: usize = 16 * 1024 * 1024;
    var owned: []u8 = &.{};
    const buf: [*]u8 = if (pinned_bounce) |b| b else blk: {
        owned = tiger.alloc_host_zeroed(u8, chunk_cap);
        break :blk owned.ptr;
    };
    defer if (owned.len > 0) tiger.free_host_slice(u8, owned);

    var page: [df2_cache_header_page]u8 = @splat(0);
    @memcpy(page[0..@sizeOf(DF2CacheHeader)], std.mem.asBytes(hdr));
    const sc_bytes = scales.len * @sizeOf(f32);
    @memcpy(page[128 .. 128 + sc_bytes], std.mem.sliceAsBytes(scales));
    var ok = tiger.write_fd_exact(fd, &page);
    const dev_u8: [*]const u8 = @ptrCast(dev_base);
    var off: u64 = 0;
    while (ok and off < total_bytes) {
        const take: usize = @intCast(@min(total_bytes - off, @as(u64, chunk_cap)));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(buf), @ptrCast(dev_u8 + @as(usize, @intCast(off))), take));
        ok = tiger.write_fd_exact(fd, buf[0..take]);
        off += take;
    }
    _ = tiger.close(fd);
    if (ok) {
        if (tiger.rename(tmp_z, final_z) != 0) _ = tiger.unlink(tmp_z);
    } else {
        _ = tiger.unlink(tmp_z);
    }
}
