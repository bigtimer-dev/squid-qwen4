// TigerStyle Inference Engine for Qwen4-35B-A3B on RTX 4060 8 GB + Ryzen 9 8945HS.
//
// Features:
//   - Single-arena runtime VRAM with exact Pass-1/Pass-2 accounting
//   - 30 O(1) Gated DeltaNet layers (61.5 MiB total FP32 state for any context up to 1M!)
//   - 10 Qwen Sparse Attention layers with exact block-4 MQA indexer (2,048-token budget)
//   - BasinQSA (`--kv-basin`): keeps cold QSA KV in mapped pinned host RAM (< 100 MiB VRAM @ 256K-1M!)
//   - Hybrid GPU VRAM + Decode Cache + AVX-512 VNNI CPU MoE (overlapped with shared expert!)
//   - Async NVMe PLE n-gram prefetch overlapped with Layer 0 (0 MiB VRAM, 0 MiB pinned RAM!)
//   - CUDA Graph capture for B=1 decode, PromptLookupIndex + native 1-layer MTP speculative decoding
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const dcache_mod = @import("decode_cache.zig");
const tiger = @import("../tiger.zig");
const vision_mod = @import("vision.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

pub const TokenCallbackFn = *const fn (context: *anyopaque, token_id: i32) bool;

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 20,
    seed: u64 = 0,
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_steps: u32 = 0,
    total_drafts: u32 = 0,
    total_accepted: u32 = 0,
    last_token_id: i32 = -1,
    vision_error: bool = false,
};

const prefill_chunk_max: u32 = 1024; // 1024-token chunks double PCIe MoE amortization & alias ~411 dynamic Bank-A slots!
const decode_batch_max: u32 = 8;    // Permanent B<=8 decode/tail activations (~7 MiB, never aliases Bank-A!)
const prefill_gemm_scratch_bytes: u64 = 32 * 1024 * 1024; // 32 MiB FP16 weight tile for cuBLAS prefill
const prefill_stage_bytes: u64 = 128 * 1024 * 1024; // 128 MiB prefill expert stage

const ActBufs = struct {
    hc_state: [*]f32 = undefined,           // [B, 8192]
    h_norm_f16: *anyopaque = undefined,     // [B, 8192] FP16
    hc_mid_f32: [*]f32 = undefined,         // [B, 256]
    hc_mid_f16: *anyopaque = undefined,     // [B, 256] FP16
    hc_up_f32: [*]f32 = undefined,          // [B, 8192]
    x_f16: *anyopaque = undefined,          // [B, 2048] FP16
    inj_f32: [*]f32 = undefined,            // [B, 4]
    block_out: [*]f32 = undefined,          // [B, 2048]
    qkv_buf: [*]f32 = undefined,            // [B, 8192]
    qkv_conv: [*]f32 = undefined,           // [max(B*8192, 66560)] (also QSA split_scratch!)
    z_buf: [*]f32 = undefined,              // [B, 4096]
    gate_buf: [*]f32 = undefined,           // [B, 4096]
    kv_tmp_k: [*]f32 = undefined,           // [B, 512]
    kv_tmp_v: [*]f32 = undefined,           // [B, 512]
    ab_buf: [*]f32 = undefined,             // [B, 64]
    gb_buf: [*]f32 = undefined,             // [B, 64]
    idx_qk_buf: [*]f32 = undefined,         // [B, 640]
    idx_scores: [*]f32 = undefined,         // [B, max_blocks]
    topk_blocks: [*]i32 = undefined,        // [B, 512]
    attn_out_f16: *anyopaque = undefined,   // [B, 4096] FP16
    topk_ids: [*]i32 = undefined,           // [B, 8]
    topk_wts: [*]f32 = undefined,           // [B, 8]
    moe_act_f32: [*]f32 = undefined,        // [B, 8, 512]
    moe_act_f16: *anyopaque = undefined,    // [B, 8, 512] FP16
    ple_scratch: [*]f32 = undefined,        // [B, 5*8192 + 2048 + 4096]
    gemm_scratch: ?*anyopaque = null,       // 32 MiB cuBLAS FP16 weight tile (prefill only)
    prefill_stage: ?*anyopaque = null,      // 128 MiB prefill expert stage (prefill only)

    fn bytes(B: u64, max_blks: u64, with_prefill_scratch: bool) u64 {
        const A = constants.vram_alignment_bytes;
        var total: u64 = 0;
        total += tiger.align_up_u64(B * constants.hc_dim * 4, A);
        total += tiger.align_up_u64(B * constants.hc_dim * 2, A);
        total += tiger.align_up_u64(B * constants.hc_lowrank * 4, A);
        total += tiger.align_up_u64(B * constants.hc_lowrank * 2, A);
        total += tiger.align_up_u64(B * constants.hc_dim * 4, A);
        total += tiger.align_up_u64(B * constants.hidden_dim * 2, A);
        total += tiger.align_up_u64(B * constants.hc_count * 4, A);
        total += tiger.align_up_u64(B * constants.hidden_dim * 4, A);
        total += tiger.align_up_u64(B * constants.hc_dim * 4, A);
        total += tiger.align_up_u64(@max(B * constants.hc_dim, 66_560) * 4, A);
        total += tiger.align_up_u64(B * constants.qsa_q_dim * 4, A);
        total += tiger.align_up_u64(B * constants.qsa_q_dim * 4, A);
        total += tiger.align_up_u64(B * constants.qsa_kv_dim * 4, A);
        total += tiger.align_up_u64(B * constants.qsa_kv_dim * 4, A);
        total += tiger.align_up_u64(B * 64 * 4, A);
        total += tiger.align_up_u64(B * 64 * 4, A);
        total += tiger.align_up_u64(B * constants.idx_qk_dim * 4, A);
        total += tiger.align_up_u64(B * max_blks * 4, A);
        total += tiger.align_up_u64(B * constants.idx_budget_blocks * 4, A);
        total += tiger.align_up_u64(B * constants.qsa_q_dim * 2, A);
        total += tiger.align_up_u64(B * constants.top_k_experts * 4, A);
        total += tiger.align_up_u64(B * constants.top_k_experts * 4, A);
        total += tiger.align_up_u64(B * constants.top_k_experts * constants.intermediate_dim * 4, A);
        total += tiger.align_up_u64(B * constants.top_k_experts * constants.intermediate_dim * 2, A);
        total += tiger.align_up_u64(B * (5 * constants.hc_dim + constants.hidden_dim + 4096) * 4, A);
        if (with_prefill_scratch) {
            total += tiger.align_up_u64(prefill_gemm_scratch_bytes, A);
            total += tiger.align_up_u64(prefill_stage_bytes, A);
        }
        return total;
    }

    fn alloc(arena: *vram_arena.VRAMArena, B: u64, max_blks: u64, with_prefill_scratch: bool) ActBufs {
        var ab: ActBufs = .{};
        ab.hc_state = arena.alloc_many(f32, B * constants.hc_dim);
        ab.h_norm_f16 = arena.alloc_raw(B * constants.hc_dim * 2);
        ab.hc_mid_f32 = arena.alloc_many(f32, B * constants.hc_lowrank);
        ab.hc_mid_f16 = arena.alloc_raw(B * constants.hc_lowrank * 2);
        ab.hc_up_f32 = arena.alloc_many(f32, B * constants.hc_dim);
        ab.x_f16 = arena.alloc_raw(B * constants.hidden_dim * 2);
        ab.inj_f32 = arena.alloc_many(f32, B * constants.hc_count);
        ab.block_out = arena.alloc_many(f32, B * constants.hidden_dim);
        ab.qkv_buf = arena.alloc_many(f32, B * constants.hc_dim);
        ab.qkv_conv = arena.alloc_many(f32, @max(B * constants.hc_dim, 66_560));
        ab.z_buf = arena.alloc_many(f32, B * constants.qsa_q_dim);
        ab.gate_buf = arena.alloc_many(f32, B * constants.qsa_q_dim);
        ab.kv_tmp_k = arena.alloc_many(f32, B * constants.qsa_kv_dim);
        ab.kv_tmp_v = arena.alloc_many(f32, B * constants.qsa_kv_dim);
        ab.ab_buf = arena.alloc_many(f32, B * 64);
        ab.gb_buf = arena.alloc_many(f32, B * 64);
        ab.idx_qk_buf = arena.alloc_many(f32, B * constants.idx_qk_dim);
        ab.idx_scores = arena.alloc_many(f32, B * max_blks);
        ab.topk_blocks = arena.alloc_many(i32, B * constants.idx_budget_blocks);
        ab.attn_out_f16 = arena.alloc_raw(B * constants.qsa_q_dim * 2);
        ab.topk_ids = arena.alloc_many(i32, B * constants.top_k_experts);
        ab.topk_wts = arena.alloc_many(f32, B * constants.top_k_experts);
        ab.moe_act_f32 = arena.alloc_many(f32, B * constants.top_k_experts * constants.intermediate_dim);
        ab.moe_act_f16 = arena.alloc_raw(B * constants.top_k_experts * constants.intermediate_dim * 2);
        ab.ple_scratch = arena.alloc_many(f32, B * (5 * constants.hc_dim + constants.hidden_dim + 4096));
        if (with_prefill_scratch) {
            ab.gemm_scratch = arena.alloc_raw(prefill_gemm_scratch_bytes);
            ab.prefill_stage = arena.alloc_raw(prefill_stage_bytes);
        }
        return ab;
    }
};

/// Zero-malloc O(1) n-gram Prompt Lookup Drafter (0 VRAM, ~5 ns CPU lookup).
const PromptLookupIndex = struct {
    const hist_cap: usize = 8192;
    const hist_mask: usize = hist_cap - 1;
    const table_cap: usize = 16384;
    const table_mask: usize = table_cap - 1;
    const min_match: u32 = 12;

    hist: [hist_cap]i32 = @splat(0),
    count: u32 = 0,
    gen: u16 = 0,
    table_hash: [table_cap]u64 = @splat(0),
    table_pos0: [table_cap]u32 = @splat(0),
    table_pos1: [table_cap]u32 = @splat(0),
    table_gen: [table_cap]u16 = @splat(0),

    fn reset(self: *PromptLookupIndex) void {
        self.count = 0;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(&self.table_gen, 0);
            self.gen = 1;
        }
    }

    inline fn hash4(a: i32, b: i32, c: i32, d: i32) u64 {
        var h: u64 = @as(u64, @bitCast(@as(i64, a))) *% 0x9E3779B97F4A7C15;
        h = (h ^ @as(u64, @bitCast(@as(i64, b)))) *% 0xBF58476D1CE4E5B9;
        h = (h ^ @as(u64, @bitCast(@as(i64, c)))) *% 0x94D049BB133111EB;
        h = (h ^ @as(u64, @bitCast(@as(i64, d)))) *% 0x9E3779B97F4A7C15;
        return h ^ (h >> 31);
    }

    inline fn at(self: *const PromptLookupIndex, idx: u32) i32 {
        return self.hist[idx & hist_mask];
    }

    fn push(self: *PromptLookupIndex, tok: i32) void {
        const idx = self.count;
        self.hist[idx & hist_mask] = tok;
        self.count = idx + 1;
        if (self.count >= 4) {
            const h = hash4(self.at(self.count - 4), self.at(self.count - 3), self.at(self.count - 2), self.at(self.count - 1));
            const slot: usize = @intCast(h & table_mask);
            if (self.table_gen[slot] == self.gen and self.table_hash[slot] == h) {
                self.table_pos1[slot] = self.table_pos0[slot];
                self.table_pos0[slot] = self.count;
            } else {
                self.table_hash[slot] = h;
                self.table_pos0[slot] = self.count;
                self.table_pos1[slot] = 0;
                self.table_gen[slot] = self.gen;
            }
        }
    }

    fn match(self: *const PromptLookupIndex, out_drafts: []i32) bool {
        const k_draft: u32 = @intCast(out_drafts.len);
        const n = self.count;
        if (n < min_match + k_draft + 1) return false;
        const h = hash4(self.at(n - 4), self.at(n - 3), self.at(n - 2), self.at(n - 1));
        const slot: usize = @intCast(h & table_mask);
        if (self.table_gen[slot] != self.gen or self.table_hash[slot] != h) return false;
        const cand = if (self.table_pos0[slot] == n) self.table_pos1[slot] else self.table_pos0[slot];
        if (cand < min_match or cand + k_draft >= n) return false;
        const win_lo: u32 = if (n > hist_cap) (n - @as(u32, @intCast(hist_cap))) else 0;
        if (cand - min_match < win_lo) return false;
        var k: u32 = 1;
        while (k <= min_match) : (k += 1) {
            if (self.at(cand - k) != self.at(n - k)) return false;
        }
        var j: u32 = 0;
        while (j < k_draft) : (j += 1) {
            out_drafts[j] = self.at(cand + j);
        }
        return true;
    }
};

pub const Engine = struct {
    weights: *const weights_mod.ModelWeights = undefined,
    max_ctx: u32 = 65536,
    max_blocks: u32 = 16384,
    kv_format: constants.KVFormat = .q4,
    basin_kv_host: bool = false,
    use_cpu_moe: bool = true,
    use_graphs: bool = true,

    arena: vram_arena.VRAMArena = .{},
    stream: ?*anyopaque = null,
    copy_stream: ?*anyopaque = null,

    // BasinQSA host-backed cold KV (0 VRAM when basin_kv_host=true!)
    host_kv_pinned: ?*anyopaque = null,
    host_kv_dev: ?[*]u8 = null,
    host_kv_bytes: u64 = 0,

    // Persistent Layer States
    gdn_ssm: [constants.gdn_layer_count][*]f32 = undefined,      // [32, 128, 128] FP32
    gdn_conv: [constants.gdn_layer_count][*]f32 = undefined,     // [3, 8192] FP32
    ple_conv: [*]f32 = undefined,                                // [9, 8192] FP32
    ple_prev_ctx: [2]i32 = .{ constants.eos_token_id, constants.eos_token_id },

    qsa_k: [constants.qsa_layer_count]*anyopaque = undefined,
    qsa_v: [constants.qsa_layer_count]*anyopaque = undefined,
    qsa_ks: [constants.qsa_layer_count]?*anyopaque = @splat(null),
    qsa_vs: [constants.qsa_layer_count]?*anyopaque = @splat(null),
    idx_tail_k: [constants.qsa_layer_count][*]f32 = undefined,   // [4, 128] FP32
    idx_tail_pos: [constants.qsa_layer_count][*]i32 = undefined, // [4]
    idx_k_pool: [constants.qsa_layer_count]*anyopaque = undefined, // [max_blocks, 128] FP8
    idx_k_scales: [constants.qsa_layer_count][*]f32 = undefined, // [max_blocks] FP32

    // Optional MTP QSA cache (1 layer)
    mtp_k: ?*anyopaque = null,
    mtp_v: ?*anyopaque = null,
    mtp_ks: ?*anyopaque = null,
    mtp_vs: ?*anyopaque = null,
    mtp_idx_tail_k: ?[*]f32 = null,
    mtp_idx_tail_pos: ?[*]i32 = null,
    mtp_idx_k_pool: ?*anyopaque = null,
    mtp_idx_k_scales: ?[*]f32 = null,

    // Split Runtime Activation Buffers:
    //   - dec_bufs: permanent B<=8 buffers (~7 MiB, used by decode & CUDA Graphs, NEVER aliases Bank-A!)
    //   - pre_bufs: B=512 prefill-only workspace (~428 MiB contiguous slice, aliased IN FULL as ~253 Bank-A slots!)
    dec_bufs: ActBufs = .{},
    pre_bufs: ActBufs = .{},
    prefill_ws_ptr: ?*anyopaque = null,
    prefill_ws_bytes: u64 = 0,
    logits_f32: [*]f32 = undefined,         // [8, VOCAB_SIZE]

    // Small device scalars & mapped pinned host exchange buffers
    pos_dev: [*]i32 = undefined,            // [2]: [0]=kv_pos, [1]=rope_pos
    tok_in_dev: [*]i32 = undefined,         // [prefill_chunk_max]
    tok_out_dev: [*]i32 = undefined,        // [8]
    mrope_pos_dev: [*]i32 = undefined,      // [prefill_chunk_max * 3] (t, h, w) for vision chunks
    mrope_pos_host: []i32 = &.{},           // [prefill_chunk_max * 3] host staging
    sample_cfg_dev: *cuda.CSampleConfig = undefined,
    cpu_seq_ctr: [*]u32 = undefined,        // [2]: seq + active flag
    cpu_err_dev: *i32 = undefined,
    live_counts_dev: [*]u32 = undefined,    // [40 * 256] per-expert live counts for dynamic Bank-A
    route_counts_dev: ?[*]u32 = null,       // optional [40 * 256]

    // Mapped pinned host buffers (zero-copy for PLE & CPU MoE!)
    ple_host_f16: ?[*]u16 = null,
    ple_dev_f16: ?*anyopaque = null,
    cpu_moe_host: ?*anyopaque = null,
    cpu_moe_dev: ?*anyopaque = null,

    // Vision encoder (zero permanent VRAM; runs in prefill_ws_ptr on demand!)
    vision: vision_mod.Vision = .{},

    // Decode Cache & Split CUDA Graphs (graph_pre = Embed+L0, CPU PLE wait, graph_post = L1..L39+Sample+pos++)
    dcache: dcache_mod.DecodeCache = .{},
    graph_pre: ?*anyopaque = null,
    graph_pre_exec: ?*anyopaque = null,
    graph_post: ?*anyopaque = null,
    graph_post_exec: ?*anyopaque = null,
    graphs_captured: bool = false,
    route_trace_path: []const u8 = "",

    // Active sequence tracking (for PrefixCache reuse across turns!)
    seq_pos: u32 = 0,
    rope_pos: u32 = 0,
    cached_tokens: []i32 = &.{},
    cached_len: u32 = 0,
    cached_images: [vision_mod.images_per_request_max]vision_mod.SessionImage = @splat(.{}),
    cached_image_count: usize = 0,
    lookup: PromptLookupIndex = .{},

    pub fn predict_runtime_vram_bytes(max_ctx: u32, kv_fmt: constants.KVFormat, basin_kv_host: bool, has_mtp: bool) u64 {
        const A = constants.vram_alignment_bytes;
        const B: u64 = prefill_chunk_max;
        const max_blks: u64 = (max_ctx + constants.idx_compress_ratio - 1) / constants.idx_compress_ratio;
        var total: u64 = 0;

        // 30 GDN layers: SSM FP32 [32, 128, 128] + conv [3, 8192]
        total += constants.gdn_layer_count * tiger.align_up_u64(32 * 128 * 128 * 4, A);
        total += constants.gdn_layer_count * tiger.align_up_u64(constants.gdn_conv_state_len * constants.gdn_conv_dim * 4, A);
        // Layer-1 PLE conv state [9, 8192] FP32
        total += tiger.align_up_u64(constants.ple_conv_state_len * constants.hc_dim * 4, A);

        // 10 QSA layers (+ optional 1 MTP QSA layer)
        const n_qsa: u64 = constants.qsa_layer_count + @as(u64, @intFromBool(has_mtp));
        if (!basin_kv_host) {
            total += n_qsa * constants.kv_pair_bytes(max_ctx, kv_fmt);
        }
        // Indexer tail & FP8 K-pool always in VRAM (only 40 MiB @ 128K, 80 MiB @ 256K!)
        total += n_qsa * tiger.align_up_u64(4 * constants.idx_head_dim * 4, A);
        total += n_qsa * tiger.align_up_u64(4 * 3 * 4, A); // idx_tail_pos [4, 3] (t, h, w)
        total += n_qsa * tiger.align_up_u64(max_blks * constants.idx_head_dim, A);
        total += n_qsa * tiger.align_up_u64(max_blks * 4, A);

        // Activations & scratch: permanent B=8 dec_bufs + contiguous B=1024 pre_bufs (aliases Bank-A!)
        total += ActBufs.bytes(decode_batch_max, max_blks, false);
        total += ActBufs.bytes(B, max_blks, true);
        total += tiger.align_up_u64(8 * constants.vocab_size * 4, A); // logits_f32

        // Device scalars
        total += tiger.align_up_u64(2 * 4, A); // pos_dev [kv_pos, rope_pos]
        total += tiger.align_up_u64(B * 4, A); // tok_in_dev
        total += tiger.align_up_u64(8 * 4, A); // tok_out_dev
        total += tiger.align_up_u64(B * 3 * 4, A); // mrope_pos_dev [B, 3]
        total += tiger.align_up_u64(@sizeOf(cuda.CSampleConfig), A);
        total += tiger.align_up_u64(8, A); // cpu_seq_ctr [2]
        total += tiger.align_up_u64(4, A); // cpu_err_dev
        total += tiger.align_up_u64(constants.layer_count * constants.expert_count * 4, A); // live_counts_dev

        return total;
    }

    pub fn init(
        self: *Engine,
        w: *const weights_mod.ModelWeights,
        model_dir: []const u8,
        max_ctx: u32,
        kv_fmt: constants.KVFormat,
        basin_kv_host: bool,
        use_graphs: bool,
        prior_path: []const u8,
    ) void {
        self.* = .{};
        self.weights = w;
        self.max_ctx = max_ctx;
        self.max_blocks = (max_ctx + constants.idx_compress_ratio - 1) / constants.idx_compress_ratio;
        self.kv_format = kv_fmt;
        self.basin_kv_host = basin_kv_host;
        self.use_graphs = use_graphs;

        tiger.assert_cuda(cuda.q4_cuda_stream_create(&self.stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_create(&self.copy_stream));

        const has_mtp = (w.mtp.loaded != 0);
        const total_vram = predict_runtime_vram_bytes(max_ctx, kv_fmt, basin_kv_host, has_mtp);
        self.arena = vram_arena.VRAMArena.init(total_vram);

        // Allocate GDN & PLE states
        var gi: u32 = 0;
        while (gi < constants.gdn_layer_count) : (gi += 1) {
            self.gdn_ssm[gi] = self.arena.alloc_many(f32, 32 * 128 * 128);
            self.gdn_conv[gi] = self.arena.alloc_many(f32, constants.gdn_conv_state_len * constants.gdn_conv_dim);
        }
        self.ple_conv = self.arena.alloc_many(f32, constants.ple_conv_state_len * constants.hc_dim);

        // Allocate QSA KV (VRAM or BasinQSA mapped pinned host RAM!)
        const n_qsa: u64 = constants.qsa_layer_count + @as(u64, @intFromBool(has_mtp));
        var host_kv_off: u64 = 0;
        if (basin_kv_host) {
            self.host_kv_bytes = n_qsa * constants.kv_pair_bytes(max_ctx, kv_fmt);
            var hptr: ?*anyopaque = null;
            var dptr: ?*anyopaque = null;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hptr, @intCast(self.host_kv_bytes), 2));
            tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dptr, hptr.?));
            self.host_kv_pinned = hptr;
            self.host_kv_dev = @ptrCast(dptr.?);
        }

        var qi: u32 = 0;
        while (qi < constants.qsa_layer_count) : (qi += 1) {
            self.alloc_qsa_kv_slot(&self.qsa_k[qi], &self.qsa_v[qi], &self.qsa_ks[qi], &self.qsa_vs[qi], &host_kv_off);
            self.idx_tail_k[qi] = self.arena.alloc_many(f32, 4 * constants.idx_head_dim);
            self.idx_tail_pos[qi] = self.arena.alloc_many(i32, 4 * 3);
            self.idx_k_pool[qi] = self.arena.alloc_raw(@as(u64, self.max_blocks) * constants.idx_head_dim);
            self.idx_k_scales[qi] = self.arena.alloc_many(f32, self.max_blocks);
        }
        if (has_mtp) {
            var mk: *anyopaque = undefined;
            var mv: *anyopaque = undefined;
            self.alloc_qsa_kv_slot(&mk, &mv, &self.mtp_ks, &self.mtp_vs, &host_kv_off);
            self.mtp_k = mk;
            self.mtp_v = mv;
            self.mtp_idx_tail_k = self.arena.alloc_many(f32, 4 * constants.idx_head_dim);
            self.mtp_idx_tail_pos = self.arena.alloc_many(i32, 4 * 3);
            self.mtp_idx_k_pool = self.arena.alloc_raw(@as(u64, self.max_blocks) * constants.idx_head_dim);
            self.mtp_idx_k_scales = self.arena.alloc_many(f32, self.max_blocks);
        }

        // Activations & Scratch: permanent B=8 dec_bufs + contiguous B=1024 pre_bufs (Bank-A alias!)
        const B: u64 = prefill_chunk_max;
        self.dec_bufs = ActBufs.alloc(&self.arena, decode_batch_max, self.max_blocks, false);
        const ws_start = self.arena.offset_bytes;
        self.pre_bufs = ActBufs.alloc(&self.arena, B, self.max_blocks, true);
        self.prefill_ws_ptr = @ptrCast(self.arena.base_ptr.? + @as(usize, @intCast(ws_start)));
        self.prefill_ws_bytes = self.arena.offset_bytes - ws_start;
        self.logits_f32 = self.arena.alloc_many(f32, 8 * constants.vocab_size);

        self.pos_dev = self.arena.alloc_many(i32, 2);
        self.tok_in_dev = self.arena.alloc_many(i32, B);
        self.tok_out_dev = self.arena.alloc_many(i32, 8);
        self.mrope_pos_dev = self.arena.alloc_many(i32, B * 3);
        self.sample_cfg_dev = self.arena.alloc_one(cuda.CSampleConfig);
        self.cpu_seq_ctr = self.arena.alloc_many(u32, 2);
        self.cpu_err_dev = self.arena.alloc_one(i32);
        self.live_counts_dev = self.arena.alloc_many(u32, constants.layer_count * constants.expert_count);

        self.arena.assert_exact_fill();

        // Mapped pinned PLE transfer buffer [prefill_chunk_max, 2048] FP16 (2 MiB)
        {
            var hp: ?*anyopaque = null;
            var dp: ?*anyopaque = null;
            const nb: usize = @as(usize, prefill_chunk_max) * constants.ple_embed_dim * 2;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hp, nb, 2));
            tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dp, hp.?));
            self.ple_host_f16 = @ptrCast(@alignCast(hp.?));
            self.ple_dev_f16 = dp;
        }

        // Start AVX-512 VNNI CPU MoE worker pool if any layer is on host RAM
        self.use_cpu_moe = (w.host_layer_mask != 0);
        if (tiger.getenv("SQUID_CPU_MOE")) |v| {
            if (v[0] == '0') self.use_cpu_moe = false;
        }
        if (self.use_cpu_moe) {
            const sh_bytes = cuda.q4_cpu_moe_shared_bytes();
            var hp: ?*anyopaque = null;
            var dp: ?*anyopaque = null;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hp, sh_bytes, 2));
            tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dp, hp.?));
            @memset(@as([*]u8, @ptrCast(hp.?))[0..sh_bytes], 0);
            self.cpu_moe_host = hp;
            self.cpu_moe_dev = dp;
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.cpu_seq_ctr), 0, 8, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.cpu_err_dev), 0, 4, self.stream));
            const cpus = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
            tiger.assert(cuda.q4_cpu_moe_start(hp.?, 8, &cpus) == 0);
            tiger.print_stdout("[cpu-moe] Qwen4 CPU MoE started: 8 threads ({s})\n", .{cuda.q4_cpu_moe_kernel_name()});
        }

        // Initialize VRAM decode cache (Bank A inside prefill_stage + persistent Bank B from free VRAM!)
        var bank_b_slots: u32 = 0;
        if (tiger.getenv("SQUID_DECODE_CACHE_N2")) |v| {
            bank_b_slots = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
        } else if (w.host_layer_mask != 0) {
            // Auto-size persistent Bank B to leave ~128 MiB free VRAM headroom (supports global top-K up to 4096 slots!)
            var free_b: u64 = 0;
            var tot_b: u64 = 0;
            _ = cuda.q4_cuda_get_mem_info(&free_b, &tot_b);
            const keep: u64 = 128 * 1024 * 1024;
            if (free_b > keep) {
                bank_b_slots = @intCast(@min((free_b - keep) / dcache_mod.DecodeCache.slot_bytes(), 4096));
            }
        }
        self.dcache.init(w, self.prefill_ws_ptr, self.prefill_ws_bytes, bank_b_slots, prior_path);

        if (tiger.getenv("SQUID_ROUTE_TRACE")) |v| {
            self.route_trace_path = std.mem.span(v);
            var rc_raw: ?*anyopaque = null;
            if (cuda.q4_cuda_malloc(&rc_raw, constants.layer_count * constants.expert_count * @sizeOf(u32)) == 0 and rc_raw != null) {
                self.route_counts_dev = @ptrCast(@alignCast(rc_raw.?));
                tiger.assert_cuda(cuda.q4_cuda_memset_async(rc_raw.?, 0, constants.layer_count * constants.expert_count * 4, self.stream));
            }
        }

        self.cached_tokens = tiger.alloc_host_zeroed(i32, max_ctx);
        self.mrope_pos_host = tiger.alloc_host_zeroed(i32, @as(usize, prefill_chunk_max) * 3);
        self.vision.init(model_dir, self.prefill_ws_bytes);
        self.reset_state();

        var free_b: u64 = 0;
        var tot_b: u64 = 0;
        _ = cuda.q4_cuda_get_mem_info(&free_b, &tot_b);
        tiger.print_stdout(
            "[engine] Qwen4 initialized max_ctx={d} | kv={s}{s} | runtime VRAM={d:.2} GiB | free VRAM={d} MiB / {d} MiB\n",
            .{
                max_ctx, kv_fmt.name(),
                if (basin_kv_host) " (BasinQSA host-backed)" else "",
                @as(f64, @floatFromInt(self.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0),
                free_b / (1024 * 1024), tot_b / (1024 * 1024),
            },
        );
    }

    pub fn deinit(self: *Engine) void {
        if (self.route_counts_dev) |rc| {
            if (self.route_trace_path.len > 0) self.dump_route_trace();
            _ = cuda.q4_cuda_free(@ptrCast(rc));
        }
        if (self.graph_pre_exec) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
        if (self.graph_pre) |g| _ = cuda.q4_cuda_graph_destroy(g);
        if (self.graph_post_exec) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
        if (self.graph_post) |g| _ = cuda.q4_cuda_graph_destroy(g);
        if (self.use_cpu_moe) cuda.q4_cpu_moe_stop();
        self.vision.deinit();
        self.dcache.deinit();
        if (self.mrope_pos_host.len > 0) tiger.free_host_slice(i32, self.mrope_pos_host);
        if (self.cpu_moe_host) |p| _ = cuda.q4_cuda_free_host(p);
        if (self.ple_host_f16) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
        if (self.host_kv_pinned) |p| _ = cuda.q4_cuda_free_host(p);
        if (self.stream) |s| _ = cuda.q4_cuda_stream_destroy(s);
        if (self.copy_stream) |s| _ = cuda.q4_cuda_stream_destroy(s);
        if (self.cached_tokens.len > 0) tiger.free_host_slice(i32, self.cached_tokens);
        self.arena.deinit();
        self.* = .{};
    }

    fn alloc_qsa_kv_slot(
        self: *Engine,
        k_out: **anyopaque,
        v_out: **anyopaque,
        ks_out: *?*anyopaque,
        vs_out: *?*anyopaque,
        host_off: *u64,
    ) void {
        const cap: u64 = self.max_ctx;
        const A = constants.vram_alignment_bytes;
        const kv_bytes: u64 = switch (self.kv_format) {
            .bf16 => cap * constants.qsa_kv_dim * 2,
            .fp8 => cap * constants.qsa_kv_dim,
            .q4 => cap * (constants.qsa_kv_dim / 2),
        };
        const sc_bytes: u64 = switch (self.kv_format) {
            .bf16 => 0,
            .fp8 => cap * constants.qsa_num_kv_heads * 2,
            .q4 => cap * constants.kv_q4_scales_per_tok * 2,
        };

        if (self.basin_kv_host) {
            const base = self.host_kv_dev.?;
            k_out.* = @ptrCast(base + @as(usize, @intCast(host_off.*)));
            host_off.* += tiger.align_up_u64(kv_bytes, A);
            v_out.* = @ptrCast(base + @as(usize, @intCast(host_off.*)));
            host_off.* += tiger.align_up_u64(kv_bytes, A);
            if (sc_bytes > 0) {
                ks_out.* = @ptrCast(base + @as(usize, @intCast(host_off.*)));
                host_off.* += tiger.align_up_u64(sc_bytes, A);
                vs_out.* = @ptrCast(base + @as(usize, @intCast(host_off.*)));
                host_off.* += tiger.align_up_u64(sc_bytes, A);
            }
        } else {
            k_out.* = self.arena.alloc_raw(kv_bytes);
            v_out.* = self.arena.alloc_raw(kv_bytes);
            if (sc_bytes > 0) {
                ks_out.* = self.arena.alloc_raw(sc_bytes);
                vs_out.* = self.arena.alloc_raw(sc_bytes);
            }
        }
    }

    pub fn reset_state(self: *Engine) void {
        self.seq_pos = 0;
        self.rope_pos = 0;
        self.cached_len = 0;
        self.cached_image_count = 0;
        self.ple_prev_ctx = .{ constants.eos_token_id, constants.eos_token_id };
        self.lookup.reset();
        var gi: u32 = 0;
        while (gi < constants.gdn_layer_count) : (gi += 1) {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.gdn_ssm[gi]), 0, 32 * 128 * 128 * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.gdn_conv[gi]), 0, constants.gdn_conv_state_len * constants.gdn_conv_dim * 4, self.stream));
        }
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.ple_conv), 0, constants.ple_conv_state_len * constants.hc_dim * 4, self.stream));
        var qi: u32 = 0;
        while (qi < constants.qsa_layer_count) : (qi += 1) {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.idx_tail_k[qi]), 0, 4 * constants.idx_head_dim * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.idx_tail_pos[qi]), 0, 4 * 3 * 4, self.stream));
        }
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.pos_dev), 0, 2 * 4, self.stream));
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.live_counts_dev), 0, constants.layer_count * constants.expert_count * 4, self.stream));
        self.dcache.reset_dynamic();
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
    }

    fn forward_layer(
        self: *Engine,
        l: u32,
        B: u32,
        pos_host: i32,
        rope_pos_host: i32,
        mrope_pos_dev: ?[*]const i32,
        is_prefill_chunk: bool,
    ) void {
        const w = self.weights;
        const lw = &w.layers[l];
        const s = self.stream;
        const Bi: i32 = @intCast(B);
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;

        // Layer 1 (0-indexed): PLE injection before attention HC!
        if (l == constants.ple_layer_idx and w.ple_enabled) {
            if (!is_prefill_chunk) {
                // Wait for async background NVMe PLE read started before Layer 0!
                cuda.qwen4_ple_prefetch_wait();
            }
            cuda.q4_ple_layer_forward(
                &w.ple_layer,
                self.ple_dev_f16.?,
                ab.hc_state,
                self.ple_conv,
                ab.ple_scratch,
                Bi,
                s,
            );
        }

        // 1. Attention Hyper-Connection Pre-Mix
        cuda.q4_hc_pre_mix(
            &lw.attn_hc,
            ab.hc_state,
            ab.h_norm_f16,
            ab.hc_mid_f32,
            ab.hc_mid_f16,
            ab.hc_up_f32,
            ab.x_f16,
            ab.inj_f32,
            ab.gemm_scratch,
            Bi,
            s,
        );

        // 2. Token Mixer: Gated DeltaNet (30L) OR Qwen Sparse Attention (10L)
        if (lw.is_full_attn == 0) {
            const gi = constants.gdn_slot_of_layer(l);
            cuda.q4_linear_forward(&lw.gdn.in_proj_qkv, ab.x_f16, ab.qkv_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.gdn.in_proj_z, ab.x_f16, ab.z_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_a.?, ab.x_f16, ab.ab_buf, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            const b_ptr = ab.ab_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_b.?, ab.x_f16, b_ptr, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);

            cuda.q4_gdn_conv1d_silu(ab.qkv_buf, lw.gdn.conv1d.?, self.gdn_conv[gi], ab.qkv_conv, Bi, s);
            const beta_ptr = ab.gb_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_gdn_compute_gates(ab.ab_buf, b_ptr, lw.gdn.a_log.?, lw.gdn.dt_bias.?, ab.gb_buf, beta_ptr, Bi, s);

            cuda.q4_gdn_step(
                ab.qkv_conv,
                ab.gb_buf,
                beta_ptr,
                ab.z_buf,
                lw.gdn.norm.?,
                self.gdn_ssm[gi],
                ab.attn_out_f16,
                ab.gate_buf, // [B, 4096] core_out scratch
                Bi,
                s,
            );
            cuda.q4_linear_forward(&lw.gdn.out_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        } else {
            const qi = constants.qsa_slot_of_layer(l);
            cuda.q4_linear_forward(&lw.qsa.q_proj, ab.x_f16, ab.qkv_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.qsa.k_proj, ab.x_f16, ab.kv_tmp_k, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.qsa.v_proj, ab.x_f16, ab.kv_tmp_v, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_bf16_raw(lw.qsa.idx_qk_proj.?, ab.x_f16, ab.idx_qk_buf, constants.idx_qk_dim, constants.hidden_dim, Bi, 0, s);

            cuda.q4_qsa_prep_store_kv(
                ab.qkv_buf,
                ab.kv_tmp_k,
                ab.kv_tmp_v,
                lw.qsa.q_norm.?,
                lw.qsa.k_norm.?,
                ab.z_buf,
                ab.gate_buf,
                self.qsa_k[qi],
                self.qsa_v[qi],
                self.qsa_ks[qi],
                self.qsa_vs[qi],
                if (pos_host < 0) self.pos_dev else null,
                pos_host,
                rope_pos_host,
                mrope_pos_dev,
                Bi,
                @intFromEnum(self.kv_format),
                s,
            );
            cuda.q4_qsa_indexer_and_select(
                ab.idx_qk_buf,
                lw.qsa.idx_q_norm.?,
                lw.qsa.idx_k_norm.?,
                self.idx_tail_k[qi],
                self.idx_tail_pos[qi],
                self.idx_k_pool[qi],
                self.idx_k_scales[qi],
                ab.idx_scores,
                ab.topk_blocks,
                if (pos_host < 0) self.pos_dev else null,
                pos_host,
                rope_pos_host,
                mrope_pos_dev,
                Bi,
                @intCast(self.max_blocks),
                s,
            );
            cuda.q4_qsa_attention(
                ab.z_buf,
                ab.gate_buf,
                self.qsa_k[qi],
                self.qsa_v[qi],
                self.qsa_ks[qi],
                self.qsa_vs[qi],
                ab.topk_blocks,
                if (pos_host < 0) self.pos_dev else null,
                pos_host,
                Bi,
                @intFromEnum(self.kv_format),
                ab.attn_out_f16,
                ab.qkv_conv, // >= 66,560 floats (>= 16*16*256 + 16*16*2)
                s,
            );
            cuda.q4_linear_forward(&lw.qsa.o_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        }

        // 3. Attention Hyper-Connection Post-Combine
        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);

        // 4. MLP Hyper-Connection Pre-Mix
        cuda.q4_hc_pre_mix(
            &lw.mlp_hc,
            ab.hc_state,
            ab.h_norm_f16,
            ab.hc_mid_f32,
            ab.hc_mid_f16,
            ab.hc_up_f32,
            ab.x_f16,
            ab.inj_f32,
            ab.gemm_scratch,
            Bi,
            s,
        );

        // 5. Router Top-8
        cuda.q4_moe_router_topk8(lw.router_w.?, ab.x_f16, ab.topk_ids, ab.topk_wts, Bi, s);
        if (self.route_counts_dev) |rc| {
            cuda.q4_route_trace_accum(ab.topk_ids, rc + @as(usize, l) * constants.expert_count, Bi, s);
        }

        // 6. Sparse MoE + Shared Expert!
        if (is_prefill_chunk) {
            // Prefill (B > 8): shared expert into block_out, then staged PCIe MoE accumulated into block_out
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            self.dcache.invalidate_bank_a(self.copy_stream);
            const smap_host: ?[*]const i32 = if (self.dcache.active and self.dcache.nb > 0 and self.dcache.b_loaded)
                &self.dcache.slot_map_host[l]
            else
                null;
            cuda.q4_moe_prefill_staged(
                &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts,
                smap_host,
                self.dcache.b_w13_c, self.dcache.b_w13_s,
                self.dcache.b_w2_c, self.dcache.b_w2_s,
                w.host_es13[l], w.host_es2[l],
                ab.prefill_stage.?, prefill_stage_bytes, ab.block_out, Bi, lw.on_host, s, self.copy_stream,
            );
        } else if (lw.on_host != 0 and self.use_cpu_moe) {
            // Hybrid Decode (B=1..8):
            const smap = self.dcache.layer_slot_map_dev(l);
            const lc = self.live_counts_dev + @as(usize, l) * constants.expert_count;
            cuda.q4_moe_cpu_post(ab.x_f16, ab.topk_ids, ab.topk_wts, smap, self.cpu_moe_dev.?, self.cpu_seq_ctr, lc, @intCast(l), Bi, s);
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            if (smap != null) {
                cuda.q4_moe_gpu_experts(
                    &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts, smap,
                    self.dcache.a_w13_c, self.dcache.a_w13_s, self.dcache.a_es13,
                    self.dcache.a_w2_c, self.dcache.a_w2_s, self.dcache.a_es2,
                    self.dcache.b_w13_c, self.dcache.b_w13_s, self.dcache.b_es13,
                    self.dcache.b_w2_c, self.dcache.b_w2_s, self.dcache.b_es2,
                    ab.moe_act_f32, ab.moe_act_f16, ab.block_out, Bi, 1, s,
                );
            }
            cuda.q4_moe_cpu_wait_add(self.cpu_moe_dev.?, self.cpu_seq_ctr, ab.block_out, self.cpu_err_dev, Bi, s);
        } else {
            // VRAM-resident layer (or GPU-only fallback): shared expert + GPU NVFP4 MoE
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            cuda.q4_moe_gpu_experts(
                &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts, null,
                null, null, null, null, null, null,
                null, null, null, null, null, null,
                ab.moe_act_f32, ab.moe_act_f16, ab.block_out, Bi, 1, s,
            );
        }

        // 7. MLP Hyper-Connection Post-Combine
        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);
    }

    fn dump_route_trace(self: *Engine) void {
        const rc = self.route_counts_dev orelse return;
        var h_u32: [constants.layer_count * constants.expert_count]u32 = undefined;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&h_u32), @ptrCast(rc), @sizeOf(@TypeOf(h_u32))));
        var h_u64: [constants.layer_count * constants.expert_count]u64 = undefined;
        for (h_u32, 0..) |v, idx| h_u64[idx] = v;
        var pbuf: [1024]u8 = undefined;
        if (self.route_trace_path.len >= pbuf.len) return;
        @memcpy(pbuf[0..self.route_trace_path.len], self.route_trace_path);
        pbuf[self.route_trace_path.len] = 0;
        const cpath: [*:0]const u8 = @ptrCast(pbuf[0..self.route_trace_path.len :0]);
        if (tiger.getenv("SQUID_ROUTE_TRACE_ACCUM")) |v| {
            if (v[0] == '1') {
                const rfd = tiger.open(cpath, tiger.O_RDONLY, @as(u32, 0));
                if (rfd >= 0) {
                    var prev: [constants.layer_count * constants.expert_count]u64 = @splat(0);
                    if (tiger.read_fd_exact(rfd, std.mem.asBytes(&prev))) {
                        for (&h_u64, prev) |*cur, old| cur.* +|= old;
                    }
                    _ = tiger.close(rfd);
                }
            }
        }
        const fd = tiger.open(cpath, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
        if (fd >= 0) {
            _ = tiger.write_fd_exact(fd, std.mem.asBytes(&h_u64));
            _ = tiger.close(fd);
            tiger.print_stdout("[route-trace] Wrote Qwen4 routing prior -> {s}\n", .{self.route_trace_path});
        }
    }

    fn capture_decode_graphs(self: *Engine) void {
        if (!self.use_graphs or self.graphs_captured) return;
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));

        // Graph 1 (pre): Embed + Layer 0 (runs on GPU while CPU thread prefetches NVMe PLE!)
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        cuda.q4_embed_init_hc(w.embed_dev.?, self.tok_in_dev, ab.hc_state, 1, s);
        self.forward_layer(0, 1, -1, -1, null, false);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.graph_pre));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.graph_pre_exec, self.graph_pre.?));

        // Graph 2 (post): Layer 1 (with PLE!) .. Layer 39 + final HC + lm_head + sample + pos_dev++
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        if (w.ple_enabled) {
            cuda.q4_ple_layer_forward(
                &w.ple_layer, self.ple_dev_f16.?, ab.hc_state,
                self.ple_conv, ab.ple_scratch, 1, s,
            );
        }
        // Layer 1 body (skip duplicate PLE call inside forward_layer by running layers 1..39 directly)
        var l: u32 = 1;
        while (l < constants.layer_count) : (l += 1) {
            self.forward_layer_no_ple(l, 1, -1);
        }
        cuda.q4_hc_pre_mix(
            &w.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, ab.gemm_scratch, 1, s,
        );
        cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, ab.gemm_scratch, 1, 0, s);
        cuda.q4_sample_logits(self.logits_f32, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, s);
        cuda.q4_advance_pos(self.pos_dev, 1, s);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.graph_post));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.graph_post_exec, self.graph_post.?));

        self.graphs_captured = true;
    }

    fn forward_layer_no_ple(self: *Engine, l: u32, B: u32, pos_host: i32) void {
        const w = self.weights;
        const lw = &w.layers[l];
        const s = self.stream;
        const Bi: i32 = @intCast(B);
        const ab = &self.dec_bufs;

        cuda.q4_hc_pre_mix(
            &lw.attn_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, ab.gemm_scratch, Bi, s,
        );

        if (lw.is_full_attn == 0) {
            const gi = constants.gdn_slot_of_layer(l);
            cuda.q4_linear_forward(&lw.gdn.in_proj_qkv, ab.x_f16, ab.qkv_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.gdn.in_proj_z, ab.x_f16, ab.z_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_a.?, ab.x_f16, ab.ab_buf, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            const b_ptr = ab.ab_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_b.?, ab.x_f16, b_ptr, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            cuda.q4_gdn_conv1d_silu(ab.qkv_buf, lw.gdn.conv1d.?, self.gdn_conv[gi], ab.qkv_conv, Bi, s);
            const beta_ptr = ab.gb_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_gdn_compute_gates(ab.ab_buf, b_ptr, lw.gdn.a_log.?, lw.gdn.dt_bias.?, ab.gb_buf, beta_ptr, Bi, s);
            cuda.q4_gdn_step(ab.qkv_conv, ab.gb_buf, beta_ptr, ab.z_buf, lw.gdn.norm.?, self.gdn_ssm[gi], ab.attn_out_f16, ab.gate_buf, Bi, s);
            cuda.q4_linear_forward(&lw.gdn.out_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        } else {
            const qi = constants.qsa_slot_of_layer(l);
            cuda.q4_linear_forward(&lw.qsa.q_proj, ab.x_f16, ab.qkv_buf, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.qsa.k_proj, ab.x_f16, ab.kv_tmp_k, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_forward(&lw.qsa.v_proj, ab.x_f16, ab.kv_tmp_v, ab.gemm_scratch, Bi, 0, s);
            cuda.q4_linear_bf16_raw(lw.qsa.idx_qk_proj.?, ab.x_f16, ab.idx_qk_buf, constants.idx_qk_dim, constants.hidden_dim, Bi, 0, s);
            cuda.q4_qsa_prep_store_kv(
                ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, lw.qsa.q_norm.?, lw.qsa.k_norm.?,
                ab.z_buf, ab.gate_buf, self.qsa_k[qi], self.qsa_v[qi], self.qsa_ks[qi], self.qsa_vs[qi],
                if (pos_host < 0) self.pos_dev else null, pos_host, pos_host, null, Bi, @intFromEnum(self.kv_format), s,
            );
            cuda.q4_qsa_indexer_and_select(
                ab.idx_qk_buf, lw.qsa.idx_q_norm.?, lw.qsa.idx_k_norm.?,
                self.idx_tail_k[qi], self.idx_tail_pos[qi], self.idx_k_pool[qi], self.idx_k_scales[qi],
                ab.idx_scores, ab.topk_blocks, if (pos_host < 0) self.pos_dev else null,
                pos_host, pos_host, null, Bi, @intCast(self.max_blocks), s,
            );
            cuda.q4_qsa_attention(
                ab.z_buf, ab.gate_buf, self.qsa_k[qi], self.qsa_v[qi], self.qsa_ks[qi], self.qsa_vs[qi],
                ab.topk_blocks, if (pos_host < 0) self.pos_dev else null, pos_host, Bi,
                @intFromEnum(self.kv_format), ab.attn_out_f16, ab.qkv_conv, s,
            );
            cuda.q4_linear_forward(&lw.qsa.o_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        }

        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);
        cuda.q4_hc_pre_mix(
            &lw.mlp_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, ab.gemm_scratch, Bi, s,
        );
        cuda.q4_moe_router_topk8(lw.router_w.?, ab.x_f16, ab.topk_ids, ab.topk_wts, Bi, s);
        if (self.route_counts_dev) |rc| {
            cuda.q4_route_trace_accum(ab.topk_ids, rc + @as(usize, l) * constants.expert_count, Bi, s);
        }

        if (lw.on_host != 0 and self.use_cpu_moe) {
            const smap = self.dcache.layer_slot_map_dev(l);
            const lc = self.live_counts_dev + @as(usize, l) * constants.expert_count;
            cuda.q4_moe_cpu_post(ab.x_f16, ab.topk_ids, ab.topk_wts, smap, self.cpu_moe_dev.?, self.cpu_seq_ctr, lc, @intCast(l), Bi, s);
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            if (smap != null) {
                cuda.q4_moe_gpu_experts(
                    &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts, smap,
                    self.dcache.a_w13_c, self.dcache.a_w13_s, self.dcache.a_es13,
                    self.dcache.a_w2_c, self.dcache.a_w2_s, self.dcache.a_es2,
                    self.dcache.b_w13_c, self.dcache.b_w13_s, self.dcache.b_es13,
                    self.dcache.b_w2_c, self.dcache.b_w2_s, self.dcache.b_es2,
                    ab.moe_act_f32, ab.moe_act_f16, ab.block_out, Bi, 1, s,
                );
            }
            cuda.q4_moe_cpu_wait_add(self.cpu_moe_dev.?, self.cpu_seq_ctr, ab.block_out, self.cpu_err_dev, Bi, s);
        } else {
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            cuda.q4_moe_gpu_experts(
                &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts, null,
                null, null, null, null, null, null,
                null, null, null, null, null, null,
                ab.moe_act_f32, ab.moe_act_f16, ab.block_out, Bi, 1, s,
            );
        }
        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);
    }

    fn forward_pass_step(
        self: *Engine,
        tokens: []const i32,
        pos_host: i32,
        rope_pos_host: i32,
        mrope_pos_dev: ?[*]const i32,
        images: []const vision_mod.ImageRef,
        vis_embs: []const ?[*]const f32,
        compute_logits: bool,
        is_prefill_chunk: bool,
    ) void {
        const B: u32 = @intCast(tokens.len);
        const Bi: i32 = @intCast(B);
        const w = self.weights;
        const s = self.stream;
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;

        if (is_prefill_chunk) {
            self.dcache.invalidate_bank_a(self.copy_stream);
        }
        if (self.use_cpu_moe) cuda.q4_cpu_moe_kick();

        // Start PLE NVMe read!
        // For prefill chunks: gather synchronously (multi-threaded sorted pread) before running.
        // For decode/verify B<=8: start async prefetch BEFORE embedding + Layer 0 so I/O overlaps!
        if (w.ple_enabled) {
            if (is_prefill_chunk) {
                cuda.qwen4_ple_gather_f16(tokens.ptr, Bi, &self.ple_prev_ctx, 1, self.ple_host_f16.?);
            } else {
                cuda.qwen4_ple_prefetch_start(tokens.ptr, Bi, &self.ple_prev_ctx, 1, self.ple_host_f16.?);
            }
        }

        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tok_in_dev), @ptrCast(tokens.ptr), tokens.len * 4, s));
        cuda.q4_embed_init_hc(w.embed_dev.?, self.tok_in_dev, ab.hc_state, Bi, s);

        // Overwrite HC stream embeddings for any vision tokens overlapping this chunk [chunk_lo, chunk_hi).
        if (images.len > 0 and pos_host >= 0) {
            const chunk_lo: u32 = @intCast(pos_host);
            const chunk_hi: u32 = chunk_lo + B;
            for (images, 0..) |img, idx| {
                const img_lo = img.start;
                const img_hi = img.start + img.tokens;
                if (img_hi <= chunk_lo or img_lo >= chunk_hi) continue;
                const emb = vis_embs[idx] orelse continue;
                const ov_lo = @max(chunk_lo, img_lo);
                const ov_hi = @min(chunk_hi, img_hi);
                const n_ov: usize = ov_hi - ov_lo;
                const local_off: usize = ov_lo - chunk_lo;
                const img_off: usize = ov_lo - img_lo;
                // Stage [n_ov, 2048] FP32 in ab.hc_up_f32 (unused until Layer 0 HC pre-mix, 4x larger than needed).
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                    @ptrCast(ab.hc_up_f32),
                    @ptrCast(emb + img_off * constants.hidden_dim),
                    n_ov * constants.hidden_dim * 4,
                    s,
                ));
                cuda.q4_hc_set_from_f32(
                    ab.hc_state + local_off * constants.hc_dim,
                    ab.hc_up_f32,
                    @intCast(n_ov),
                    s,
                );
            }
        }

        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            self.forward_layer(l, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
        }

        if (compute_logits) {
            // Only need logits for last token (if prefill chunk) or all B tokens (if B <= 8 verify/decode)
            const last_only = (B > 8);
            const n_log: i32 = if (last_only) 1 else Bi;
            const hc_src = if (last_only) (ab.hc_state + @as(usize, B - 1) * constants.hc_dim) else ab.hc_state;
            cuda.q4_hc_pre_mix(
                &w.final_hc, hc_src, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
                ab.hc_up_f32, ab.x_f16, null, ab.gemm_scratch, n_log, s,
            );
            cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, ab.gemm_scratch, n_log, 0, s);
        }
    }

    pub fn generate(
        self: *Engine,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        sample: SampleParams,
        stop_token_id: i32,
        cb_ctx: *anyopaque,
        cb: ?TokenCallbackFn,
    ) GenerateStats {
        return self.generate_with_images(prompt_tokens, &.{}, max_new_tokens, sample, stop_token_id, cb_ctx, cb);
    }

    /// Compute exact Qwen4 3D M-RoPE (t, h, w) coordinates for chunk [chunk_start .. chunk_start + B).
    /// Returns true if the chunk overlaps at least one image (requiring `mrope_pos_host`), or false if
    /// all tokens in the chunk are 1D text tokens starting at `scalar_rope_out.*`.
    fn fill_chunk_mrope(
        self: *Engine,
        chunk_start: u32,
        B: u32,
        images: []const vision_mod.ImageRef,
        img_rope_base: []const u32,
        scalar_rope_out: *i32,
    ) bool {
        if (images.len == 0) {
            scalar_rope_out.* = @intCast(chunk_start);
            return false;
        }
        const chunk_end = chunk_start + B;
        var overlaps = false;
        var delta_before: u32 = 0;
        for (images) |img| {
            const img_end = img.start + img.tokens;
            if (img_end <= chunk_start) {
                delta_before += img.tokens - @max(img.mw, img.mh);
            } else if (img.start < chunk_end) {
                overlaps = true;
            }
        }
        scalar_rope_out.* = @intCast(chunk_start - delta_before);
        if (!overlaps) return false;

        var b: u32 = 0;
        while (b < B) : (b += 1) {
            const gpos = chunk_start + b;
            var matched = false;
            var d_prev: u32 = 0;
            for (images, 0..) |img, k| {
                const img_end = img.start + img.tokens;
                if (gpos >= img.start and gpos < img_end) {
                    const rel = gpos - img.start;
                    const base = img_rope_base[k];
                    self.mrope_pos_host[b * 3 + 0] = @intCast(base);
                    self.mrope_pos_host[b * 3 + 1] = @intCast(base + (rel / img.mw));
                    self.mrope_pos_host[b * 3 + 2] = @intCast(base + (rel % img.mw));
                    matched = true;
                    break;
                }
                if (img_end <= gpos) {
                    d_prev += img.tokens - @max(img.mw, img.mh);
                }
            }
            if (!matched) {
                const rp: i32 = @intCast(gpos - d_prev);
                self.mrope_pos_host[b * 3 + 0] = rp;
                self.mrope_pos_host[b * 3 + 1] = rp;
                self.mrope_pos_host[b * 3 + 2] = rp;
            }
        }
        return true;
    }

    pub fn generate_with_images(
        self: *Engine,
        prompt_tokens: []const i32,
        images: []const vision_mod.ImageRef,
        max_new_tokens: u32,
        sample: SampleParams,
        stop_token_id: i32,
        cb_ctx: *anyopaque,
        cb: ?TokenCallbackFn,
    ) GenerateStats {
        tiger.assert(prompt_tokens.len > 0);
        tiger.assert(prompt_tokens.len + max_new_tokens <= self.max_ctx);
        tiger.assert(images.len <= vision_mod.images_per_request_max);

        var stats: GenerateStats = .{ .prompt_tokens = @intCast(prompt_tokens.len) };
        const t_prefill_0 = tiger.clock_monotonic_ns();

        // Check exact prefix match with current KV/GDN state (including any prefix images!).
        var start_idx: usize = 0;
        if (self.cached_len > 0 and self.cached_len < prompt_tokens.len) {
            var match_all = true;
            var i: usize = 0;
            while (i < self.cached_len) : (i += 1) {
                if (self.cached_tokens[i] != prompt_tokens[i]) {
                    match_all = false;
                    break;
                }
            }
            if (match_all) {
                // Verify images inside [0..cached_len) match cached_images exactly and none straddle cached_len.
                var prefix_img_cnt: usize = 0;
                for (images) |img| {
                    if (img.start < self.cached_len) {
                        if (img.start + img.tokens > self.cached_len) {
                            match_all = false;
                            break;
                        }
                        if (prefix_img_cnt >= self.cached_image_count) {
                            match_all = false;
                            break;
                        }
                        const ci = self.cached_images[prefix_img_cnt];
                        if (ci.start != img.start or ci.tokens != img.tokens or ci.mw != img.mw or ci.mh != img.mh or ci.hash != img.hash) {
                            match_all = false;
                            break;
                        }
                        prefix_img_cnt += 1;
                    }
                }
                if (prefix_img_cnt != self.cached_image_count) match_all = false;
            }
            if (match_all) {
                start_idx = self.cached_len;
                stats.cached_tokens = self.cached_len;
            } else {
                self.reset_state();
            }
        } else {
            self.reset_state();
        }

        // Precompute M-RoPE base position for every image and encode any images needed for new_prompt.
        var img_rope_base: [vision_mod.images_per_request_max]u32 = @splat(0);
        var total_rope_delta: u32 = 0;
        for (images, 0..) |img, k| {
            img_rope_base[k] = img.start - total_rope_delta;
            total_rope_delta += img.tokens - @max(img.mw, img.mh);
        }

        var vis_embs: [vision_mod.images_per_request_max]?[*]const f32 = @splat(null);
        if (images.len > 0) {
            self.vision.begin_request();
            for (images, 0..) |img, k| {
                if (img.start + img.tokens <= start_idx) continue;
                // Vision encoder runs in prefill_ws_ptr (aliases Bank-A).
                self.dcache.invalidate_bank_a(self.copy_stream);
                const emb = self.vision.embeddings(&img, self.prefill_ws_ptr.?, self.prefill_ws_bytes, self.stream);
                if (emb == null) {
                    stats.vision_error = true;
                    return stats;
                }
                vis_embs[k] = emb;
            }
        }

        // Upload sampling config
        const cfg: cuda.CSampleConfig = .{
            .inv_temp = if (sample.temperature > 1e-6) (1.0 / sample.temperature) else 0.0,
            .top_p = sample.top_p,
            .top_k = sample.top_k,
            .seed = if (sample.seed != 0) sample.seed else tiger.clock_monotonic_ns(),
        };
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&cfg), @sizeOf(cuda.CSampleConfig), self.stream));

        // Prefill prompt tokens [start_idx .. prompt_tokens.len)
        const new_prompt = prompt_tokens[start_idx..];
        const cpu_tail_max: usize = if (self.use_cpu_moe) 160 else 0;
        var off: usize = 0;

        // Chunked prefill for bulk (> cpu_tail_max)
        var last_step_b: usize = 1;
        if (new_prompt.len - off > cpu_tail_max) {
            self.dcache.ensure_bank_b(self.weights, self.stream);
        }
        while (new_prompt.len - off > cpu_tail_max) {
            const rem = new_prompt.len - off;
            const take = @min(rem, @as(usize, prefill_chunk_max));
            const is_last = (off + take == new_prompt.len);
            var rope_scalar: i32 = 0;
            const use_mrope = self.fill_chunk_mrope(self.seq_pos, @intCast(take), images, img_rope_base[0..images.len], &rope_scalar);
            if (use_mrope) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mrope_pos_dev), @ptrCast(self.mrope_pos_host.ptr), take * 3 * 4, self.stream));
            }
            self.forward_pass_step(
                new_prompt[off .. off + take],
                @intCast(self.seq_pos),
                rope_scalar,
                if (use_mrope) self.mrope_pos_dev else null,
                images,
                vis_embs[0..images.len],
                is_last,
                take > 8,
            );
            self.seq_pos += @intCast(take);
            last_step_b = take;
            off += take;
        }

        // Ensure VRAM decode cache is populated before decode / fast tail!
        self.dcache.ensure_populated(self.weights, self.stream);

        // Fast 8-token tail prefill on CPU+GPU decode path
        while (off < new_prompt.len) {
            const take = @min(new_prompt.len - off, 8);
            const is_last = (off + take == new_prompt.len);
            var rope_scalar: i32 = 0;
            const use_mrope = self.fill_chunk_mrope(self.seq_pos, @intCast(take), images, img_rope_base[0..images.len], &rope_scalar);
            if (use_mrope) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mrope_pos_dev), @ptrCast(self.mrope_pos_host.ptr), take * 3 * 4, self.stream));
            }
            self.forward_pass_step(
                new_prompt[off .. off + take],
                @intCast(self.seq_pos),
                rope_scalar,
                if (use_mrope) self.mrope_pos_dev else null,
                images,
                vis_embs[0..images.len],
                is_last,
                false,
            );
            self.seq_pos += @intCast(take);
            last_step_b = take;
            off += take;
        }
        self.rope_pos = self.seq_pos - total_rope_delta;

        // Sample first generated token from the last prompt token's logits
        const last_logit_idx: usize = if (last_step_b <= 8) (last_step_b - 1) else 0;
        const logit_ptr = self.logits_f32 + last_logit_idx * constants.vocab_size;
        cuda.q4_sample_logits(logit_ptr, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, self.stream);
        var next_tok: i32 = 0;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&next_tok), @ptrCast(self.tok_out_dev), 4, self.stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));

        // Record prompt & images into prefix cache & PromptLookupIndex
        for (new_prompt) |t| {
            self.cached_tokens[self.cached_len] = t;
            self.cached_len += 1;
            self.lookup.push(t);
        }
        self.cached_image_count = images.len;
        for (images, 0..) |img, k| {
            self.cached_images[k] = .{
                .start = img.start,
                .tokens = img.tokens,
                .mw = img.mw,
                .mh = img.mh,
                .hash = img.hash,
            };
        }

        const t_prefill_1 = tiger.clock_monotonic_ns();
        stats.prefill_ms = @as(f64, @floatFromInt(t_prefill_1 - t_prefill_0)) / 1e6;

        // Sync device [kv_pos, rope_pos] before decode graph loop
        const cur_pos_pair = [2]i32{ @intCast(self.seq_pos), @intCast(self.rope_pos) };
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.pos_dev), @ptrCast(&cur_pos_pair), 8, self.stream));
        if (self.use_graphs and !self.graphs_captured) {
            self.capture_decode_graphs();
        }
        // Kick off initial async Bank-A adaptation from prefill routing counts!
        self.dcache.adapt_from_counts(self.weights, self.live_counts_dev, self.stream, self.copy_stream);

        // Decode loop!
        const t_dec_0 = tiger.clock_monotonic_ns();
        var gen: u32 = 0;
        while (gen < max_new_tokens) {
            stats.generated_tokens += 1;
            stats.last_token_id = next_tok;
            gen += 1;
            if (cb) |func| {
                if (!func(cb_ctx, next_tok)) break;
            }
            if (next_tok == stop_token_id or next_tok == constants.eos_token_id or next_tok == constants.im_end_token_id) break;
            if (gen >= max_new_tokens or self.seq_pos + 1 >= self.max_ctx) break;

            self.cached_tokens[self.cached_len] = next_tok;
            self.cached_len += 1;
            self.lookup.push(next_tok);

            // Dynamic online Bank-A adaptation: complete any finished async swap, and every 16 tokens promote hot misses!
            self.dcache.poll_async_swaps(self.stream);
            if ((gen & 15) == 0) {
                self.dcache.adapt_from_counts(self.weights, self.live_counts_dev, self.stream, self.copy_stream);
            }

            // Bump RNG seed each step for stochastic sampling
            if (cfg.inv_temp > 0.0) {
                var sc = cfg;
                sc.seed +%= @as(u64, gen) *% 0x9E3779B97F4A7C15;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&sc), @sizeOf(cuda.CSampleConfig), self.stream));
            }

            // Single-token decode step: split CUDA Graphs (Embed+L0 | PLE wait | L1..39+Sample+pos++)
            const tok_arr = [1]i32{next_tok};
            if (self.graphs_captured) {
                if (self.use_cpu_moe) cuda.q4_cpu_moe_kick();
                if (self.weights.ple_enabled) {
                    cuda.qwen4_ple_prefetch_start(&tok_arr, 1, &self.ple_prev_ctx, 1, self.ple_host_f16.?);
                }
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tok_in_dev), @ptrCast(&tok_arr), 4, self.stream));
                tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.graph_pre_exec.?, self.stream.?));
                if (self.weights.ple_enabled) {
                    cuda.qwen4_ple_prefetch_wait();
                }
                tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.graph_post_exec.?, self.stream.?));
                self.seq_pos += 1;
                self.rope_pos += 1;
            } else {
                self.forward_pass_step(&tok_arr, @intCast(self.seq_pos), @intCast(self.rope_pos), null, &.{}, &.{}, true, false);
                self.seq_pos += 1;
                self.rope_pos += 1;
                cuda.q4_sample_logits(self.logits_f32, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, self.stream);
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&next_tok), @ptrCast(self.tok_out_dev), 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
        }

        const t_dec_1 = tiger.clock_monotonic_ns();
        stats.decode_ms = @as(f64, @floatFromInt(t_dec_1 - t_dec_0)) / 1e6;
        return stats;
    }
};
