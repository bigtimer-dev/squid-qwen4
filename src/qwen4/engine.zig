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
const dflash2_mod = @import("dflash2.zig");
const loop4hc_mod = @import("loop4hc.zig");
const lora_mod = @import("lora.zig");
const prefix_store_mod = @import("prefix_store.zig");
const tiger = @import("../tiger.zig");
const vision_mod = @import("vision.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

pub const TokenCallbackFn = *const fn (context: *anyopaque, token_id: i32) bool;

pub const ThinkCutReason = enum(u8) {
    none = 0,
    budget = 1,
    loop = 2,

    pub fn name(self: ThinkCutReason) []const u8 {
        return switch (self) {
            .none => "none",
            .budget => "budget",
            .loop => "loop",
        };
    }
};

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 20,
    min_p: f32 = 0.0,
    presence_penalty: f32 = 0.0,
    max_think_tokens: u32 = 0, // 0 = unlimited; >0 = force </think> once thinking hits budget
    detect_think_loop: bool = false, // when true, force </think> on repeating n-gram loop inside <think>
    seed: u64 = 0,
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    think_tokens: u32 = 0,
    think_cut: ThinkCutReason = .none,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_steps: u32 = 0,
    lookup_steps: u32 = 0,
    total_drafts: u32 = 0,
    total_accepted: u32 = 0,
    last_token_id: i32 = -1,
    vision_error: bool = false,
};

/// Zero-allocation thinking loop & budget guard.
/// Observes generated tokens inside `<think>...</think>` and signals when to force `</think>`
/// either because `max_think_tokens` was reached or because a 12-token n-gram repeated >= 4 times
/// within the last 512 thinking tokens.
pub const ThinkGuard = struct {
    pub const ring_cap: usize = 512;
    pub const ngram_len: usize = 12;
    pub const min_prior_hits: u32 = 3; // 3 earlier non-overlapping matches + current tail = 4x repeat

    in_think: bool = false,
    forced: bool = false,
    max_think_tokens: u32 = 0,
    detect_loop: bool = false,
    think_tokens: u32 = 0,
    last_loop_check: u32 = 0,
    cut_reason: ThinkCutReason = .none,
    ring: [ring_cap]i32 = @splat(0),
    ring_pos: usize = 0,

    pub fn init(starts_in_think: bool, max_think_tokens: u32, detect_loop: bool) ThinkGuard {
        return .{
            .in_think = starts_in_think,
            .max_think_tokens = max_think_tokens,
            .detect_loop = detect_loop,
        };
    }

    pub fn observe(self: *ThinkGuard, tok: i32) void {
        if (tok == constants.think_close_id) {
            self.in_think = false;
            self.ring_pos = 0;
            return;
        }
        if (tok == constants.think_open_id) {
            self.in_think = true;
            self.ring_pos = 0;
            return;
        }
        if (!self.in_think) return;
        self.think_tokens += 1;
        self.ring[self.ring_pos & (ring_cap - 1)] = tok;
        self.ring_pos += 1;
    }

    inline fn ring_at(self: *const ThinkGuard, abs_idx: usize) i32 {
        return self.ring[abs_idx & (ring_cap - 1)];
    }

    pub fn should_force_close(self: *ThinkGuard) bool {
        if (!self.in_think or self.forced) return false;
        if (self.max_think_tokens > 0 and self.think_tokens >= self.max_think_tokens) {
            self.cut_reason = .budget;
            self.forced = true;
            return true;
        }
        if (self.detect_loop and self.ring_pos >= ngram_len * (min_prior_hits + 1) and (self.think_tokens - self.last_loop_check) >= 4) {
            self.last_loop_check = self.think_tokens;
            const tail_start = self.ring_pos - ngram_len;
            const win_start = if (self.ring_pos > ring_cap) (self.ring_pos - ring_cap) else 0;
            const t0 = self.ring_at(tail_start);
            const t_last = self.ring_at(tail_start + ngram_len - 1);
            var hits: u32 = 0;
            var pos: usize = win_start;
            while (pos + ngram_len <= tail_start) {
                if (self.ring_at(pos) == t0 and self.ring_at(pos + ngram_len - 1) == t_last) {
                    var matched = true;
                    var k: usize = 1;
                    while (k + 1 < ngram_len) : (k += 1) {
                        if (self.ring_at(pos + k) != self.ring_at(tail_start + k)) {
                            matched = false;
                            break;
                        }
                    }
                    if (matched) {
                        hits += 1;
                        if (hits >= min_prior_hits) {
                            self.cut_reason = .loop;
                            self.forced = true;
                            return true;
                        }
                        pos += ngram_len;
                        continue;
                    }
                }
                pos += 1;
            }
        }
        return false;
    }
};

const seen_bits_words: u32 = (constants.vocab_size + 31) / 32; // 7760 words = 31,040 bytes

const prefill_chunk_max: u32 = 2048; // 2048-token chunks via disjoint scratch aliasing (halves PCIe bytes/tok, 0 extra VRAM!)
const decode_batch_max: u32 = 8;    // Permanent B<=8 decode/tail activations (~7 MiB, never aliases Bank-A!)
const prefill_gemm_scratch_bytes: u64 = 32 * 1024 * 1024; // 32 MiB FP16 weight tile for cuBLAS prefill
const prefill_stage_min_bytes: u64 = 128 * 1024 * 1024; // >= 128 MiB prefill expert stage (aliased phase_pool gives ~384 MiB @ B=2048!)

// Pinned host exchange struct for small hot-loop H2D/D2H transfers (eliminates pageable driver staging!)
const PinnedIO = extern struct {
    pos_pair: [2]i32 = .{ 0, 0 },
    ver_res: [4]i32 = @splat(0),
    next_tok: i32 = 0,
    _pad0: i32 = 0,
    tok_in: [decode_batch_max]i32 = @splat(0),
    sampled: [decode_batch_max]i32 = @splat(0),
    tree_meta: cuda.CTreeMeta = .{},
    sample_cfg: cuda.CSampleConfig = .{},
    verify_cfg: cuda.CSampleConfig = .{},
    extra_cfgs: [decode_batch_max]cuda.CSampleConfig = @splat(.{}),
};

fn resolved_prefill_chunk(max_ctx: u32, loop_cfg: loop4hc_mod.Loop4HCConfig) u32 {
    var chunk: u32 = if (max_ctx <= 262_144) prefill_chunk_max else 1024;
    if (loop_cfg.is_active()) {
        chunk = if (loop_cfg.prompt_split) @min(chunk, 1024) else @min(chunk, 256);
    }
    if (tiger.getenv("SQUID_PREFILL_CHUNK")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |parsed| {
            const cap: u32 = if (loop_cfg.is_active() and !loop_cfg.prompt_split) 512 else prefill_chunk_max;
            chunk = @min(@max(parsed, 256), cap);
        } else |_| {}
    }
    return chunk;
}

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
    prefill_stage: ?*anyopaque = null,      // Aliased prefill expert ring-buffer stage (prefill only)
    prefill_stage_bytes: usize = 0,
    pool_base: ?[*]u8 = null,
    pool_bytes: usize = 0,
    stage_off: usize = 0,
    phase_b_end: usize = 0,
    gdn_end: usize = 0,
    qsa_tail_off: usize = 0,

    fn phase_pool_layout(B: u64, max_blks: u64) struct {
        pool_bytes: u64,
        phase_b_end: u64,
        gdn_end: u64,
        ple_off: u64,
        hc_mid_f32_off: u64,
        hc_mid_f16_off: u64,
        hc_up_off: u64,
        z_off: u64,
        gate_off: u64,
        attn_out_off: u64,
        kv_k_off: u64,
        kv_v_off: u64,
        idx_qk_off: u64,
        topk_blk_off: u64,
        ab_off: u64,
        gb_off: u64,
        gdn_qsa_tail_off: u64,
        topk_wts_off: u64,
        moe_act_f32_off: u64,
        moe_act_f16_off: u64,
        stage_off: u64,
    } {
        const A = constants.vram_alignment_bytes;
        const qkv_sz = tiger.align_up_u64(B * constants.hc_dim * 4, A);

        // Phase A: Layer-1 PLE & MTP fuse (qkv_buf @ 0, ple_scratch strictly after qkv_buf)
        const ple_off = qkv_sz;
        const phase_a_end = ple_off + tiger.align_up_u64(B * (5 * constants.hc_dim + constants.hidden_dim + 4096) * 4, A);

        // Phase B: HC Pre-Mix (h_norm_f16 @ 0 -> hc_mid_f32 -> hc_mid_f16 -> hc_up_f32)
        const hc_mid_f32_off = tiger.align_up_u64(B * constants.hc_dim * 2, A);
        const hc_mid_f16_off = hc_mid_f32_off + tiger.align_up_u64(B * constants.hc_lowrank * 4, A);
        const hc_up_off = hc_mid_f16_off + tiger.align_up_u64(B * constants.hc_lowrank * 2, A);
        const phase_b_end = hc_up_off + tiger.align_up_u64(B * constants.hc_dim * 4, A);

        // Phase C: Token Mixer (GDN or QSA; qkv_conv & idx_scores are mutually exclusive for B > 8!)
        const z_off = qkv_sz;
        const gate_off = z_off + tiger.align_up_u64(B * constants.qsa_q_dim * 4, A);
        const attn_out_off = gate_off + tiger.align_up_u64(B * constants.qsa_q_dim * 4, A);
        const kv_k_off = attn_out_off + tiger.align_up_u64(B * constants.qsa_q_dim * 2, A);
        const kv_v_off = kv_k_off + tiger.align_up_u64(B * constants.qsa_kv_dim * 4, A);
        const idx_qk_off = kv_v_off + tiger.align_up_u64(B * constants.qsa_kv_dim * 4, A);
        const topk_blk_off = idx_qk_off + tiger.align_up_u64(B * constants.idx_qk_dim * 4, A);
        const ab_off = topk_blk_off + tiger.align_up_u64(B * constants.idx_budget_blocks * 4, A);
        const gb_off = ab_off + tiger.align_up_u64(B * 64 * 4, A);
        const gdn_qsa_tail_off = gb_off + tiger.align_up_u64(B * 64 * 4, A);
        const qkv_conv_sz = tiger.align_up_u64(@max(B * constants.hc_dim, 66_560) * 4, A);
        const idx_scores_sz = tiger.align_up_u64(B * max_blks * 4, A);
        const phase_c_end = gdn_qsa_tail_off + @max(qkv_conv_sz, idx_scores_sz);

        // Phase D: MoE (topk_ids @ 0 -> topk_wts -> moe_act_f32 -> moe_act_f16 -> prefill_stage)
        const topk_wts_off = tiger.align_up_u64(B * constants.top_k_experts * 4, A);
        const moe_act_f32_off = topk_wts_off + tiger.align_up_u64(B * constants.top_k_experts * 4, A);
        const moe_act_f16_off = moe_act_f32_off + tiger.align_up_u64(B * constants.top_k_experts * constants.intermediate_dim * 4, A);
        const stage_off = moe_act_f16_off + tiger.align_up_u64(B * constants.top_k_experts * constants.intermediate_dim * 2, A);
        const phase_d_end = stage_off + tiger.align_up_u64(prefill_stage_min_bytes, A);

        return .{
            .pool_bytes = @max(@max(phase_a_end, phase_b_end), @max(phase_c_end, phase_d_end)),
            .phase_b_end = phase_b_end,
            .gdn_end = gdn_qsa_tail_off + qkv_conv_sz,
            .ple_off = ple_off,
            .hc_mid_f32_off = hc_mid_f32_off,
            .hc_mid_f16_off = hc_mid_f16_off,
            .hc_up_off = hc_up_off,
            .z_off = z_off,
            .gate_off = gate_off,
            .attn_out_off = attn_out_off,
            .kv_k_off = kv_k_off,
            .kv_v_off = kv_v_off,
            .idx_qk_off = idx_qk_off,
            .topk_blk_off = topk_blk_off,
            .ab_off = ab_off,
            .gb_off = gb_off,
            .gdn_qsa_tail_off = gdn_qsa_tail_off,
            .topk_wts_off = topk_wts_off,
            .moe_act_f32_off = moe_act_f32_off,
            .moe_act_f16_off = moe_act_f16_off,
            .stage_off = stage_off,
        };
    }

    fn bytes(B: u64, max_blks: u64, with_prefill_scratch: bool) u64 {
        const A = constants.vram_alignment_bytes;
        if (with_prefill_scratch) {
            var total: u64 = 0;
            // Live-always prefill buffers
            total += tiger.align_up_u64(B * constants.hc_dim * 4, A); // hc_state
            total += tiger.align_up_u64(B * constants.hidden_dim * 2, A); // x_f16
            total += tiger.align_up_u64(B * constants.hc_count * 4, A); // inj_f32
            total += tiger.align_up_u64(B * constants.hidden_dim * 4, A); // block_out
            total += tiger.align_up_u64(prefill_gemm_scratch_bytes, A); // gemm_scratch
            // Shared phase pool aliasing PLE/MTP, HC, GDN/QSA, and MoE staging!
            total += phase_pool_layout(B, max_blks).pool_bytes;
            return total;
        }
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
        return total;
    }

    fn alloc(arena: *vram_arena.VRAMArena, B: u64, max_blks: u64, with_prefill_scratch: bool) ActBufs {
        var ab: ActBufs = .{};
        if (with_prefill_scratch) {
            ab.hc_state = arena.alloc_many(f32, B * constants.hc_dim);
            ab.x_f16 = arena.alloc_raw(B * constants.hidden_dim * 2);
            ab.inj_f32 = arena.alloc_many(f32, B * constants.hc_count);
            ab.block_out = arena.alloc_many(f32, B * constants.hidden_dim);
            ab.gemm_scratch = arena.alloc_raw(prefill_gemm_scratch_bytes);

            const lay = phase_pool_layout(B, max_blks);
            const pool: [*]u8 = @ptrCast(arena.alloc_raw(lay.pool_bytes));

            // Phase A: PLE & MTP fuse
            ab.qkv_buf = @ptrCast(@alignCast(pool));
            ab.ple_scratch = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.ple_off))));

            // Phase B: HC Pre-Mix
            ab.h_norm_f16 = @ptrCast(pool);
            ab.hc_mid_f32 = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.hc_mid_f32_off))));
            ab.hc_mid_f16 = @ptrCast(pool + @as(usize, @intCast(lay.hc_mid_f16_off)));
            ab.hc_up_f32 = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.hc_up_off))));

            // Phase C: GDN & QSA Token Mixers
            ab.z_buf = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.z_off))));
            ab.gate_buf = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.gate_off))));
            ab.attn_out_f16 = @ptrCast(pool + @as(usize, @intCast(lay.attn_out_off)));
            ab.kv_tmp_k = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.kv_k_off))));
            ab.kv_tmp_v = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.kv_v_off))));
            ab.idx_qk_buf = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.idx_qk_off))));
            ab.topk_blocks = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.topk_blk_off))));
            ab.ab_buf = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.ab_off))));
            ab.gb_buf = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.gb_off))));
            ab.qkv_conv = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.gdn_qsa_tail_off))));
            ab.idx_scores = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.gdn_qsa_tail_off))));

            // Phase D: MoE Router + Shared Expert + Ring-Buffered PCIe Staging
            ab.topk_ids = @ptrCast(@alignCast(pool));
            ab.topk_wts = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.topk_wts_off))));
            ab.moe_act_f32 = @ptrCast(@alignCast(pool + @as(usize, @intCast(lay.moe_act_f32_off))));
            ab.moe_act_f16 = @ptrCast(pool + @as(usize, @intCast(lay.moe_act_f16_off)));
            ab.prefill_stage = @ptrCast(pool + @as(usize, @intCast(lay.stage_off)));
            ab.prefill_stage_bytes = @intCast(lay.pool_bytes - lay.stage_off);
            ab.pool_base = pool;
            ab.pool_bytes = @intCast(lay.pool_bytes);
            ab.stage_off = @intCast(lay.stage_off);
            ab.phase_b_end = @intCast(lay.phase_b_end);
            ab.gdn_end = @intCast(lay.gdn_end);
            ab.qsa_tail_off = @intCast(lay.gdn_qsa_tail_off);
            return ab;
        }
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
        return ab;
    }
};

/// Full-128K O(1)-amortized Suffix Automaton (SAM-Decoding / SuffixDecoding, ~14.5 MiB host RAM, 0 VRAM).
/// Supports O(1) instant reset(), exact longest-suffix match with recency preference, periodic continuation,
/// and exact rollback() for multi-turn PrefixStore restores or cancelled generations.
pub const PromptLookupIndex = struct {
    pub const hist_cap: usize = 131_072; // Full 128K context!
    const state_cap: usize = hist_cap * 2;
    const edge_cap: usize = hist_cap * 3;
    const ht_cap: usize = 524_288; // 512K open-addressed slots (<=32% load on real 128K text, <=75% worst case)
    const ht_mask: usize = ht_cap - 1;

    pub const min_match_standalone: u32 = 4;
    pub const min_match_df2_hybrid: u32 = 4;
    pub const min_match_df2_skip_greedy: u32 = 10;
    pub const min_match_df2_skip_stoch: u32 = 14;

    const SamState = struct {
        link: i32,
        len: u32,
        pos_last: u32,
        pos_prev: u32,
        edge_head: u32,
    };

    const SamEdge = struct {
        src: u32,
        tok: i32,
        dst: u32,
        next_edge: u32,
    };

    pub const MatchResult = struct {
        match_len: u32 = 0,
        cand_pos: u32 = 0,
    };

    allocated: bool = false,
    hist: []i32 = &.{},
    states: []SamState = &.{},
    edges: []SamEdge = &.{},
    ht_edge: []u32 = &.{},
    ht_gen: []u16 = &.{},
    count: u32 = 0,
    n_states: u32 = 1,
    n_edges: u32 = 0,
    last: u32 = 0,
    gen: u16 = 1,

    pub fn init(self: *PromptLookupIndex) void {
        if (self.allocated) return;
        self.hist = prefix_store_mod.alloc_host_uninit(i32, hist_cap);
        self.states = prefix_store_mod.alloc_host_uninit(SamState, state_cap);
        self.edges = prefix_store_mod.alloc_host_uninit(SamEdge, edge_cap + 1);
        self.ht_edge = prefix_store_mod.alloc_host_uninit(u32, ht_cap);
        self.ht_gen = tiger.alloc_host_zeroed(u16, ht_cap);
        self.allocated = true;
        self.gen = 0;
        self.reset();
    }

    pub fn deinit(self: *PromptLookupIndex) void {
        if (!self.allocated) return;
        tiger.free_host_slice(i32, self.hist);
        tiger.free_host_slice(SamState, self.states);
        tiger.free_host_slice(SamEdge, self.edges);
        tiger.free_host_slice(u32, self.ht_edge);
        tiger.free_host_slice(u16, self.ht_gen);
        self.* = .{};
    }

    pub fn reset(self: *PromptLookupIndex) void {
        self.count = 0;
        self.n_states = 1;
        self.n_edges = 0;
        self.last = 0;
        if (!self.allocated) return;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.ht_gen, 0);
            self.gen = 1;
        }
        self.states[0] = .{ .link = -1, .len = 0, .pos_last = 0, .pos_prev = 0, .edge_head = 0 };
    }

    /// Roll back SAM history cleanly to `new_len` tokens (rebuilds automaton from `hist[0..new_len]`).
    pub fn rollback(self: *PromptLookupIndex, new_len: u32) void {
        if (!self.allocated or new_len >= self.count) return;
        if (new_len == 0) {
            self.reset();
            return;
        }
        self.n_states = 1;
        self.n_edges = 0;
        self.last = 0;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.ht_gen, 0);
            self.gen = 1;
        }
        self.states[0] = .{ .link = -1, .len = 0, .pos_last = 0, .pos_prev = 0, .edge_head = 0 };
        self.count = new_len;
        var i: u32 = 0;
        while (i < new_len) : (i += 1) {
            self.sam_extend(self.hist[i], i + 1);
        }
    }

    inline fn ht_hash(state: u32, tok: i32) usize {
        const k: u64 = (@as(u64, state) << 32) | @as(u64, @as(u32, @bitCast(tok)));
        var h: u64 = k *% 0x9E3779B97F4A7C15;
        h = (h ^ (h >> 30)) *% 0xBF58476D1CE4E5B9;
        h = (h ^ (h >> 27)) *% 0x94D049BB133111EB;
        return @intCast((h ^ (h >> 31)) & ht_mask);
    }

    fn trans_find_edge(self: *const PromptLookupIndex, state: u32, tok: i32) u32 {
        var slot = ht_hash(state, tok);
        while (self.ht_gen[slot] == self.gen) {
            const ei = self.ht_edge[slot];
            const e = self.edges[ei];
            if (e.src == state and e.tok == tok) return ei;
            slot = (slot + 1) & ht_mask;
        }
        return 0;
    }

    fn trans_set(self: *PromptLookupIndex, state: u32, tok: i32, dst: u32) void {
        var slot = ht_hash(state, tok);
        while (self.ht_gen[slot] == self.gen) {
            const ei = self.ht_edge[slot];
            if (self.edges[ei].src == state and self.edges[ei].tok == tok) {
                self.edges[ei].dst = dst;
                return;
            }
            slot = (slot + 1) & ht_mask;
        }
        tiger.assert(self.n_edges < edge_cap);
        self.n_edges += 1;
        const ei = self.n_edges;
        self.edges[ei] = .{
            .src = state,
            .tok = tok,
            .dst = dst,
            .next_edge = self.states[state].edge_head,
        };
        self.states[state].edge_head = ei;
        self.ht_edge[slot] = ei;
        self.ht_gen[slot] = self.gen;
    }

    fn sam_extend(self: *PromptLookupIndex, tok: i32, endpos: u32) void {
        tiger.assert(self.n_states + 2 <= state_cap);
        const cur: u32 = self.n_states;
        self.n_states += 1;
        self.states[cur] = .{
            .link = 0,
            .len = self.states[self.last].len + 1,
            .pos_last = endpos,
            .pos_prev = 0,
            .edge_head = 0,
        };
        var p: i32 = @intCast(self.last);
        while (p != -1) {
            const pu: u32 = @intCast(p);
            if (self.trans_find_edge(pu, tok) != 0) break;
            self.trans_set(pu, tok, cur);
            p = self.states[pu].link;
        }
        if (p == -1) {
            self.states[cur].link = 0;
        } else {
            const pu: u32 = @intCast(p);
            const qe = self.trans_find_edge(pu, tok);
            const q: u32 = self.edges[qe].dst;
            if (self.states[pu].len + 1 == self.states[q].len) {
                self.states[cur].link = @intCast(q);
            } else {
                const clone: u32 = self.n_states;
                self.n_states += 1;
                self.states[clone] = .{
                    .link = self.states[q].link,
                    .len = self.states[pu].len + 1,
                    .pos_last = self.states[q].pos_last,
                    .pos_prev = self.states[q].pos_prev,
                    .edge_head = 0,
                };
                var ei = self.states[q].edge_head;
                while (ei != 0) {
                    const e = self.edges[ei];
                    self.trans_set(clone, e.tok, e.dst);
                    ei = e.next_edge;
                }
                while (p != -1) {
                    const p2: u32 = @intCast(p);
                    const pe = self.trans_find_edge(p2, tok);
                    if (pe == 0 or self.edges[pe].dst != q) break;
                    self.edges[pe].dst = clone;
                    p = self.states[p2].link;
                }
                self.states[q].link = @intCast(clone);
                self.states[cur].link = @intCast(clone);
            }
        }
        const lnk = self.states[cur].link;
        if (lnk > 0) {
            const lu: u32 = @intCast(lnk);
            if (self.states[lu].pos_last != endpos) {
                self.states[lu].pos_prev = self.states[lu].pos_last;
                self.states[lu].pos_last = endpos;
            }
        }
        self.last = cur;
    }

    pub fn push(self: *PromptLookupIndex, tok: i32) void {
        if (!self.allocated) return;
        if (self.count >= hist_cap) {
            // Sliding-half compaction if a stream ever exceeds 128K tokens.
            const keep: usize = hist_cap / 2;
            const drop: usize = hist_cap - keep;
            var i: usize = 0;
            while (i < keep) : (i += 1) {
                self.hist[i] = self.hist[drop + i];
            }
            self.rollback(@intCast(keep));
        }
        const idx = self.count;
        self.hist[idx] = tok;
        self.count = idx + 1;
        self.sam_extend(tok, self.count);
    }

    /// O(1) exact longest proper suffix match in the entire 128K token history.
    pub fn query_longest(self: *const PromptLookupIndex, min_len: u32) MatchResult {
        if (!self.allocated or self.count < min_len + 1) return .{};
        const lnk = self.states[self.last].link;
        if (lnk <= 0) return .{};
        const u: u32 = @intCast(lnk);
        const mlen = self.states[u].len;
        if (mlen < min_len) return .{};
        const cand = if (self.states[u].pos_last < self.count)
            self.states[u].pos_last
        else
            self.states[u].pos_prev;
        if (cand < mlen or cand >= self.count) return .{};
        return .{ .match_len = mlen, .cand_pos = cand };
    }

    /// Fill `out_drafts` from the continuation starting at `cand_pos` (supports periodic overlap cleanly).
    pub fn fill_drafts(self: *const PromptLookupIndex, cand_pos: u32, out_drafts: []i32) void {
        const n = self.count;
        tiger.assert(cand_pos < n);
        const period = n - cand_pos;
        var j: usize = 0;
        while (j < out_drafts.len) : (j += 1) {
            const src_idx: usize = if (cand_pos + j < n)
                (@as(usize, cand_pos) + j)
            else
                (@as(usize, cand_pos) + (j % period));
            out_drafts[j] = self.hist[src_idx];
        }
    }

    pub fn match(self: *const PromptLookupIndex, out_drafts: []i32) bool {
        const res = self.query_longest(min_match_standalone);
        if (res.match_len == 0) return false;
        self.fill_drafts(res.cand_pos, out_drafts);
        return true;
    }
};

pub const Engine = struct {
    weights: *const weights_mod.ModelWeights = undefined,
    max_ctx: u32 = 65536,
    max_blocks: u32 = 16384,
    prefill_chunk: u32 = prefill_chunk_max,
    kv_format: constants.KVFormat = .q4,
    basin_kv_host: bool = false,
    use_cpu_moe: bool = true,
    use_graphs: bool = true,
    mtp_draft_k: u32 = 0,
    mtp_lm_vocab: u32 = 65536,
    use_lookup: bool = false,
    use_spec: bool = false,
    mtp_global_h_norm: i32 = 0,
    state_parity: u1 = 0,

    arena: vram_arena.VRAMArena = .{},
    stream: ?*anyopaque = null,
    copy_stream: ?*anyopaque = null,
    df2_stream: ?*anyopaque = null,
    ev_df2_tap_ready: ?*anyopaque = null,
    ev_df2_kv_ready: ?*anyopaque = null,
    ev_commit_done: ?*anyopaque = null,
    commit_pending: bool = false,
    xpf_cur_bytes: usize = 0,

    // BasinQSA host-backed cold KV (0 VRAM when basin_kv_host=true!)
    host_kv_pinned: ?*anyopaque = null,
    host_kv_dev: ?[*]u8 = null,
    host_kv_bytes: u64 = 0,

    // Persistent Layer States (ping-pong [2] when use_spec == true for 0.00 ms full-accept swap!)
    // Base 30 GDN / 10 QSA when Loop4-HC is OFF; up to 54 GDN / 18 QSA when Loop4-HC T=3 is ON.
    n_gdn_slots: u32 = constants.gdn_layer_count,
    n_qsa_slots: u32 = constants.qsa_layer_count,
    gdn_ssm_bufs: [2][loop4hc_mod.max_gdn_slots]?[*]f32 = @splat(@splat(null)),
    gdn_conv_bufs: [2][loop4hc_mod.max_gdn_slots]?[*]f32 = @splat(@splat(null)),
    ple_conv_bufs: [2]?[*]f32 = @splat(null),
    ple_prev_ctx: [2]i32 = .{ constants.eos_token_id, constants.eos_token_id },

    // Speculative zero-copy replay buffers (allocated only when use_spec == true!)
    gdn_replay_qkv_in: [loop4hc_mod.max_gdn_slots]?[*]f32 = @splat(null),
    gdn_replay_qkv_conv: [loop4hc_mod.max_gdn_slots]?[*]f32 = @splat(null),
    gdn_replay_gb: [loop4hc_mod.max_gdn_slots]?[*]f32 = @splat(null),
    ple_replay_ng: ?[*]f32 = null,
    idx_tail_k_bak: [loop4hc_mod.max_qsa_slots]?[*]f32 = @splat(null),
    idx_tail_pos_bak: [loop4hc_mod.max_qsa_slots]?[*]i32 = @splat(null),
    idx_replay_qk: [loop4hc_mod.max_qsa_slots]?[*]f32 = @splat(null),

    qsa_k: [loop4hc_mod.max_qsa_slots]*anyopaque = undefined,
    qsa_v: [loop4hc_mod.max_qsa_slots]*anyopaque = undefined,
    qsa_ks: [loop4hc_mod.max_qsa_slots]?*anyopaque = @splat(null),
    qsa_vs: [loop4hc_mod.max_qsa_slots]?*anyopaque = @splat(null),
    idx_tail_k: [loop4hc_mod.max_qsa_slots][*]f32 = undefined,   // [4, 128] FP32
    idx_tail_pos: [loop4hc_mod.max_qsa_slots][*]i32 = undefined, // [4, 3]
    idx_k_pool: [loop4hc_mod.max_qsa_slots]*anyopaque = undefined, // [max_blocks, 128] FP8
    idx_k_scales: [loop4hc_mod.max_qsa_slots][*]f32 = undefined, // [max_blocks] FP32

    // Optional Loop4-HC v3.0 recurrent-depth state & MTP residual adapter (0 VRAM when disabled!)
    loop_cfg: loop4hc_mod.Loop4HCConfig = .{},
    loop_w: loop4hc_mod.Loop4HCWeights = .{},
    loop_mtp: loop4hc_mod.Loop4HCMtpAdapter = .{},
    loop_has_generated: bool = false,
    dec_loop_anchor: ?[*]f32 = null,
    dec_loop_exits: [loop4hc_mod.max_extra_passes]?[*]f32 = @splat(null),
    dec_loop_taps: [loop4hc_mod.core_qsa_count][loop4hc_mod.max_extra_passes]?[*]f32 = @splat(@splat(null)),
    pre_loop_anchor: ?[*]f32 = null,
    pre_loop_exits: [loop4hc_mod.max_extra_passes]?[*]f32 = @splat(null),
    pre_loop_taps: [loop4hc_mod.core_qsa_count][loop4hc_mod.max_extra_passes]?[*]f32 = @splat(@splat(null)),
    mtp_last_target_x: ?*anyopaque = null, // [2048] FP16 (saved target final_hc output for MTP adapter)
    mtp_tmp_target_x: ?*anyopaque = null,  // [2048] FP16
    mtp_dump_fd: i32 = -1,                 // optional SQUID_LOOP4HC_DUMP_MTP trajectory file
    mtp_dump_count: u64 = 0,
    mtp_dump_logits_host: []f32 = &.{},

    // Optional MTP QSA cache (1 layer) + drafting scratch
    mtp_k: ?*anyopaque = null,
    mtp_v: ?*anyopaque = null,
    mtp_ks: ?*anyopaque = null,
    mtp_vs: ?*anyopaque = null,
    mtp_idx_tail_k: ?[*]f32 = null,
    mtp_idx_tail_pos: ?[*]i32 = null,
    mtp_idx_k_pool: ?*anyopaque = null,
    mtp_idx_k_scales: ?[*]f32 = null,
    mtp_last_hc: ?[*]f32 = null,
    mtp_tmp_hc: ?[*]f32 = null,
    mtp_draft_hc: ?[*]f32 = null,
    mtp_idx_tail_k_post0: ?[*]f32 = null,
    mtp_idx_tail_pos_post0: ?[*]i32 = null,
    mtp_tok_dev: ?[*]i32 = null,
    mtp_pos_dev: ?[*]i32 = null,
    mtp_pos: u32 = 0,
    mtp_rope_pos: u32 = 0,

    // Split Runtime Activation Buffers:
    //   - dec_bufs: permanent B<=8 buffers (~7 MiB, used by decode & CUDA Graphs, NEVER aliases Bank-A!)
    //   - pre_bufs: B=512 prefill-only workspace (~428 MiB contiguous slice, aliased IN FULL as ~253 Bank-A slots!)
    dec_bufs: ActBufs = .{},
    pre_bufs: ActBufs = .{},
    prefill_ws_ptr: ?*anyopaque = null,
    prefill_ws_bytes: u64 = 0,
    logits_f32: [*]f32 = undefined,         // [8, VOCAB_SIZE]

    // Small device scalars & mapped pinned host exchange buffers
    pos_dev: [*]i32 = undefined,            // [2]: [0]=kv_pos, [1]=rope_pos (+64B inside same 256B slot: tree_meta_dev!)
    tree_meta_dev: *cuda.CTreeMeta = undefined,
    tree_meta_is_straight: bool = true,
    tok_in_dev: [*]i32 = undefined,         // [prefill_chunk_max]
    tok_out_dev: [*]i32 = undefined,        // [8]
    mrope_pos_dev: [*]i32 = undefined,      // [prefill_chunk_max * 3] (t, h, w) for vision chunks
    mrope_pos_host: []i32 = &.{},           // [prefill_chunk_max * 3] host staging
    sample_cfg_dev: *cuda.CSampleConfig = undefined,
    verify_sample_cfg_dev: *cuda.CSampleConfig = undefined,
    pinned_io: ?*PinnedIO = null,
    seen_bits_dev: [*]u32 = undefined,      // [seen_bits_words] device bitset for presence_penalty
    seen_bits_host: ?[*]u32 = null,         // [seen_bits_words] pinned host mirror for presence_penalty
    cpu_seq_ctr: [*]u32 = undefined,        // [2]: seq + active flag
    cpu_err_dev: *i32 = undefined,
    live_counts_dev: [*]u32 = undefined,    // [40 * 256] per-expert live counts for dynamic Bank-A
    route_counts_dev: ?[*]u32 = null,       // optional [40 * 256]

    // Mapped pinned host buffers (zero-copy for PLE & CPU MoE!)
    ple_host_f16: ?[*]u16 = null,
    ple_dev_f16: ?*anyopaque = null,
    cpu_moe_host: ?*anyopaque = null,
    cpu_moe_dev: ?*anyopaque = null,

    // Reusable 2 x 8 MiB = 16 MiB pinned ping-pong bounce buffer for PrefixStore D2H/H2D on copy_stream (0 VRAM!)
    prefix_bounce: ?[*]u8 = null,
    ev_prefix_bounce: [2]?*anyopaque = @splat(null),
    ev_prefix_fence: ?*anyopaque = null,

    // Vision encoder (zero permanent VRAM; runs in prefill_ws_ptr on demand!)
    vision: vision_mod.Vision = .{},

    // Optional DFlash 2 parallel block-8 speculative drafter
    dflash2_cfg: dflash2_mod.DFlash2Config = .{},
    dflash2: dflash2_mod.DFlash2 = .{},
    dflash2_tap_min_pos: u32 = 0,

    // Optional runtime PEFT LoRA adapter (e.g. AtomicChat/Qwen4-35B-A3B-Pi-LoRA)
    lora_cfg: lora_mod.LoraConfig = .{},
    lora: lora_mod.LoraAdapter = .{},

    // Decode Cache & Split CUDA Graphs (B=1 parity [2], verify B=2..8 parity [2], MTP draft/refresh!)
    dcache: dcache_mod.DecodeCache = .{},
    graph_pre: [2]?*anyopaque = @splat(null),
    graph_pre_exec: [2]?*anyopaque = @splat(null),
    graph_post: [2]?*anyopaque = @splat(null),
    graph_post_exec: [2]?*anyopaque = @splat(null),
    verify_graph_pre: [decode_batch_max + 1][2]?*anyopaque = @splat(@splat(null)),
    verify_graph_pre_exec: [decode_batch_max + 1][2]?*anyopaque = @splat(@splat(null)),
    verify_graph_post: [decode_batch_max + 1][2]?*anyopaque = @splat(@splat(null)),
    verify_graph_post_exec: [decode_batch_max + 1][2]?*anyopaque = @splat(@splat(null)),
    mtp_draft_graph: [decode_batch_max]?*anyopaque = @splat(null),
    mtp_draft_graph_exec: [decode_batch_max]?*anyopaque = @splat(null),
    mtp_refresh_graph: [decode_batch_max]?*anyopaque = @splat(null),
    mtp_refresh_graph_exec: [decode_batch_max]?*anyopaque = @splat(null),
    mtp_fused_graph: ?*anyopaque = null,
    mtp_fused_graph_exec: ?*anyopaque = null,
    mtp_pending_refresh: bool = false,
    mtp_pending_tok: i32 = 0,
    route_trace_path: []const u8 = "",

    // Active sequence tracking (for PrefixCache reuse across turns!)
    seq_pos: u32 = 0,
    rope_pos: u32 = 0,
    cached_tokens: []i32 = &.{},
    cached_len: u32 = 0,
    cached_images: [vision_mod.images_per_request_max]vision_mod.SessionImage = @splat(.{}),
    cached_image_count: usize = 0,
    lookup: PromptLookupIndex = .{},
    prefix_store: prefix_store_mod.PrefixStore = .{},

    pub fn predict_runtime_vram_bytes(
        max_ctx: u32,
        kv_fmt: constants.KVFormat,
        basin_kv_host: bool,
        has_mtp: bool,
        use_spec: bool,
        loop_cfg: loop4hc_mod.Loop4HCConfig,
    ) u64 {
        const A = constants.vram_alignment_bytes;
        const B: u64 = resolved_prefill_chunk(max_ctx, loop_cfg);
        const max_blks: u64 = (max_ctx + constants.idx_compress_ratio - 1) / constants.idx_compress_ratio;
        const n_gdn: u64 = loop_cfg.total_gdn_slots();
        const n_qsa_target: u64 = loop_cfg.total_qsa_slots();
        var total: u64 = 0;

        // GDN layers (30 base + 12*(T-1) looped core): SSM FP32 [32, 128, 128] + conv [3, 8192]
        total += n_gdn * tiger.align_up_u64(32 * 128 * 128 * 4, A);
        total += n_gdn * tiger.align_up_u64(constants.gdn_conv_state_len * constants.gdn_conv_dim * 4, A);
        // Layer-1 PLE conv state [9, 8192] FP32
        total += tiger.align_up_u64(constants.ple_conv_state_len * constants.hc_dim * 4, A);

        // Optional speculative rollback & replay buffers (~78.6 MiB base; +~62 MiB at Loop4-HC T=3)
        if (use_spec) {
            total += n_gdn * tiger.align_up_u64(32 * 128 * 128 * 4, A); // gdn_ssm_alt
            total += n_gdn * tiger.align_up_u64(constants.gdn_conv_state_len * constants.gdn_conv_dim * 4, A); // gdn_conv_alt
            total += n_gdn * tiger.align_up_u64(decode_batch_max * constants.gdn_conv_dim * 4, A); // gdn_replay_qkv_in
            total += n_gdn * tiger.align_up_u64(decode_batch_max * constants.gdn_conv_dim * 4, A); // gdn_replay_qkv_conv
            total += n_gdn * tiger.align_up_u64(decode_batch_max * 64 * 4, A); // gdn_replay_gb
            total += tiger.align_up_u64(constants.ple_conv_state_len * constants.hc_dim * 4, A); // ple_conv_alt
            total += tiger.align_up_u64(decode_batch_max * constants.hc_dim * 4, A); // ple_replay_ng
            total += n_qsa_target * tiger.align_up_u64(4 * constants.idx_head_dim * 4, A); // idx_tail_k_bak
            total += n_qsa_target * tiger.align_up_u64(4 * 3 * 4, A); // idx_tail_pos_bak
            total += n_qsa_target * tiger.align_up_u64(decode_batch_max * constants.idx_qk_dim * 4, A); // idx_replay_qk
        }

        // QSA layers (10 base + 4*(T-1) looped core + optional 1 MTP QSA layer)
        const n_qsa: u64 = n_qsa_target + @as(u64, @intFromBool(has_mtp));
        if (!basin_kv_host) {
            total += n_qsa * constants.kv_pair_bytes(max_ctx, kv_fmt);
        }
        // Indexer tail & FP8 K-pool always in VRAM
        total += n_qsa * tiger.align_up_u64(4 * constants.idx_head_dim * 4, A);
        total += n_qsa * tiger.align_up_u64(4 * 3 * 4, A); // idx_tail_pos [4, 3] (t, h, w)
        total += n_qsa * tiger.align_up_u64(max_blks * constants.idx_head_dim, A);
        total += n_qsa * tiger.align_up_u64(max_blks * 4, A);

        if (has_mtp) {
            total += 3 * tiger.align_up_u64(constants.hc_dim * 4, A); // mtp_last_hc, mtp_tmp_hc, mtp_draft_hc
            total += tiger.align_up_u64(4 * constants.idx_head_dim * 4, A); // mtp_idx_tail_k_post0
            total += tiger.align_up_u64(4 * 3 * 4, A); // mtp_idx_tail_pos_post0
            total += tiger.align_up_u64(decode_batch_max * 4, A); // mtp_tok_dev
            total += tiger.align_up_u64(2 * 4, A); // mtp_pos_dev
            if (loop_cfg.is_active()) {
                total += 2 * tiger.align_up_u64(constants.hidden_dim * 2, A); // mtp_last_target_x, mtp_tmp_target_x
            }
        }

        // Activations & scratch: permanent B=8 dec_bufs + contiguous pre_bufs (aliases Bank-A!)
        total += ActBufs.bytes(decode_batch_max, max_blks, false);
        if (loop_cfg.is_active()) {
            const n_ep: u64 = loop_cfg.extra_passes();
            const n_dec_taps: u64 = 1 + n_ep + loop4hc_mod.core_qsa_count * n_ep;
            total += n_dec_taps * tiger.align_up_u64(decode_batch_max * constants.hc_dim * 4, A);
        }
        total += ActBufs.bytes(B, max_blks, true);
        if (loop_cfg.is_active()) {
            const n_ep: u64 = loop_cfg.extra_passes();
            const n_pre_taps: u64 = if (loop_cfg.prompt_split) 2 else (1 + n_ep + loop4hc_mod.core_qsa_count * n_ep);
            total += n_pre_taps * tiger.align_up_u64(B * constants.hc_dim * 4, A);
        }
        total += tiger.align_up_u64(8 * constants.vocab_size * 4, A); // logits_f32

        // Device scalars
        total += tiger.align_up_u64(2 * 4, A); // pos_dev [kv_pos, rope_pos]
        total += tiger.align_up_u64(B * 4, A); // tok_in_dev
        total += tiger.align_up_u64(8 * 4, A); // tok_out_dev
        total += tiger.align_up_u64(B * 3 * 4, A); // mrope_pos_dev [B, 3]
        total += tiger.align_up_u64(@sizeOf(cuda.CSampleConfig), A);
        total += tiger.align_up_u64(@sizeOf(cuda.CSampleConfig), A); // verify_sample_cfg_dev
        total += tiger.align_up_u64(@as(u64, seen_bits_words) * 4, A); // seen_bits_dev
        total += tiger.align_up_u64(8, A); // cpu_seq_ctr [2]
        total += tiger.align_up_u64(4, A); // cpu_err_dev
        total += tiger.align_up_u64(constants.layer_count * constants.expert_count * 4, A); // live_counts_dev

        return total;
    }

    pub fn predict_total_reserve_vram_bytes(
        max_ctx: u32,
        kv_fmt: constants.KVFormat,
        basin_kv_host: bool,
        has_mtp: bool,
        use_spec: bool,
        loop_cfg: loop4hc_mod.Loop4HCConfig,
        dflash2_cfg: dflash2_mod.DFlash2Config,
        lora_cfg: lora_mod.LoraConfig,
    ) u64 {
        var total = predict_runtime_vram_bytes(max_ctx, kv_fmt, basin_kv_host, has_mtp, use_spec, loop_cfg);
        if (loop_cfg.is_active()) {
            total += loop4hc_mod.Loop4HCWeights.predict_vram_bytes(loop_cfg);
            total += loop4hc_mod.Loop4HCMtpAdapter.predict_vram_bytes(loop_cfg.mtp_adapter_path);
        }
        if (dflash2_cfg.is_active()) {
            total += dflash2_mod.predict_vram_bytes(dflash2_cfg);
        }
        if (lora_cfg.is_active()) {
            total += lora_mod.LoraAdapter.predict_vram_bytes(lora_cfg);
        }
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
        mtp_draft_k: u32,
        mtp_lm_vocab: u32,
        use_lookup: bool,
        loop_cfg: loop4hc_mod.Loop4HCConfig,
        dflash2_cfg: dflash2_mod.DFlash2Config,
        lora_cfg: lora_mod.LoraConfig,
        prefix_cache_dir_override: ?[]const u8,
    ) void {
        self.* = .{};
        self.weights = w;
        self.loop_cfg = loop_cfg;
        self.dflash2_cfg = dflash2_cfg;
        self.lora_cfg = lora_cfg;
        self.n_gdn_slots = loop_cfg.total_gdn_slots();
        self.n_qsa_slots = loop_cfg.total_qsa_slots();
        self.max_ctx = max_ctx;
        self.max_blocks = (max_ctx + constants.idx_compress_ratio - 1) / constants.idx_compress_ratio;
        self.prefill_chunk = resolved_prefill_chunk(max_ctx, loop_cfg);
        self.kv_format = kv_fmt;
        self.basin_kv_host = basin_kv_host;
        self.use_graphs = use_graphs;
        const has_mtp = (w.mtp.loaded != 0);
        self.mtp_draft_k = if (has_mtp) @min(mtp_draft_k, decode_batch_max - 1) else 0;
        const eff_v: u32 = if (mtp_lm_vocab == 0 or mtp_lm_vocab > constants.vocab_size) constants.vocab_size else (mtp_lm_vocab & ~@as(u32, 15));
        self.mtp_lm_vocab = @max(eff_v, 1024);
        self.use_lookup = use_lookup;
        self.use_spec = (self.mtp_draft_k > 0) or self.use_lookup or dflash2_cfg.is_active();
        self.mtp_global_h_norm = if (tiger.env_flag_enabled("SQUID_MTP_GLOBAL_NORM")) 1 else 0;

        tiger.assert_cuda(cuda.q4_cuda_stream_create(&self.stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_create(&self.copy_stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_create(&self.df2_stream));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_df2_tap_ready));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_df2_kv_ready));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_commit_done));

        if (loop_cfg.is_active()) {
            tiger.assert(self.loop_w.load(loop_cfg));
            if (has_mtp and loop_cfg.mtp_adapter_path.len > 0) {
                tiger.assert(self.loop_mtp.load(loop_cfg.mtp_adapter_path));
            }
        }
        if (dflash2_cfg.is_active()) {
            tiger.assert(self.dflash2.load(dflash2_cfg));
        }
        if (lora_cfg.is_active()) {
            if (!self.lora.load(lora_cfg, self.prefill_chunk)) {
                tiger.print_stderr("[engine] failed to load LoRA adapter from {s}\n", .{lora_cfg.path});
                tiger.exit(1);
            }
        }

        const total_vram = predict_runtime_vram_bytes(max_ctx, kv_fmt, basin_kv_host, has_mtp, self.use_spec, loop_cfg);
        self.arena = vram_arena.VRAMArena.init(total_vram);

        // Allocate GDN & PLE states (parity 0 always; parity 1 + replay buffers when use_spec == true)
        var gi: u32 = 0;
        while (gi < self.n_gdn_slots) : (gi += 1) {
            self.gdn_ssm_bufs[0][gi] = self.arena.alloc_many(f32, 32 * 128 * 128);
            self.gdn_conv_bufs[0][gi] = self.arena.alloc_many(f32, constants.gdn_conv_state_len * constants.gdn_conv_dim);
        }
        self.ple_conv_bufs[0] = self.arena.alloc_many(f32, constants.ple_conv_state_len * constants.hc_dim);

        if (self.use_spec) {
            gi = 0;
            while (gi < self.n_gdn_slots) : (gi += 1) {
                self.gdn_ssm_bufs[1][gi] = self.arena.alloc_many(f32, 32 * 128 * 128);
                self.gdn_conv_bufs[1][gi] = self.arena.alloc_many(f32, constants.gdn_conv_state_len * constants.gdn_conv_dim);
                self.gdn_replay_qkv_in[gi] = self.arena.alloc_many(f32, decode_batch_max * constants.gdn_conv_dim);
                self.gdn_replay_qkv_conv[gi] = self.arena.alloc_many(f32, decode_batch_max * constants.gdn_conv_dim);
                self.gdn_replay_gb[gi] = self.arena.alloc_many(f32, decode_batch_max * 64);
            }
            self.ple_conv_bufs[1] = self.arena.alloc_many(f32, constants.ple_conv_state_len * constants.hc_dim);
            self.ple_replay_ng = self.arena.alloc_many(f32, decode_batch_max * constants.hc_dim);
            var qi_s: u32 = 0;
            while (qi_s < self.n_qsa_slots) : (qi_s += 1) {
                self.idx_tail_k_bak[qi_s] = self.arena.alloc_many(f32, 4 * constants.idx_head_dim);
                self.idx_tail_pos_bak[qi_s] = self.arena.alloc_many(i32, 4 * 3);
                self.idx_replay_qk[qi_s] = self.arena.alloc_many(f32, decode_batch_max * constants.idx_qk_dim);
            }
        }

        // Allocate QSA KV (VRAM or BasinQSA mapped pinned host RAM!)
        const n_qsa: u64 = self.n_qsa_slots + @as(u64, @intFromBool(has_mtp));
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
        while (qi < self.n_qsa_slots) : (qi += 1) {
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
            self.mtp_last_hc = self.arena.alloc_many(f32, constants.hc_dim);
            self.mtp_tmp_hc = self.arena.alloc_many(f32, constants.hc_dim);
            self.mtp_draft_hc = self.arena.alloc_many(f32, constants.hc_dim);
            self.mtp_idx_tail_k_post0 = self.arena.alloc_many(f32, 4 * constants.idx_head_dim);
            self.mtp_idx_tail_pos_post0 = self.arena.alloc_many(i32, 4 * 3);
            self.mtp_tok_dev = self.arena.alloc_many(i32, decode_batch_max);
            self.mtp_pos_dev = self.arena.alloc_many(i32, 2);
            if (loop_cfg.is_active()) {
                self.mtp_last_target_x = self.arena.alloc_raw(constants.hidden_dim * 2);
                self.mtp_tmp_target_x = self.arena.alloc_raw(constants.hidden_dim * 2);
            }
        }

        // Activations & Scratch: permanent B=8 dec_bufs + contiguous aliased pre_bufs (Bank-A alias!)
        const B: u64 = self.prefill_chunk;
        self.dec_bufs = ActBufs.alloc(&self.arena, decode_batch_max, self.max_blocks, false);
        if (loop_cfg.is_active()) {
            const n_ep = loop_cfg.extra_passes();
            self.dec_loop_anchor = self.arena.alloc_many(f32, decode_batch_max * constants.hc_dim);
            var pi: u32 = 0;
            while (pi < n_ep) : (pi += 1) {
                self.dec_loop_exits[pi] = self.arena.alloc_many(f32, decode_batch_max * constants.hc_dim);
                var mi: u32 = 0;
                while (mi < loop4hc_mod.core_qsa_count) : (mi += 1) {
                    self.dec_loop_taps[mi][pi] = self.arena.alloc_many(f32, decode_batch_max * constants.hc_dim);
                }
            }
        }
        const ws_start = self.arena.offset_bytes;
        self.pre_bufs = ActBufs.alloc(&self.arena, B, self.max_blocks, true);
        if (loop_cfg.is_active()) {
            self.pre_loop_anchor = self.arena.alloc_many(f32, B * constants.hc_dim);
            if (loop_cfg.prompt_split) {
                self.pre_loop_exits[0] = self.arena.alloc_many(f32, B * constants.hc_dim);
            } else {
                const n_ep = loop_cfg.extra_passes();
                var pi: u32 = 0;
                while (pi < n_ep) : (pi += 1) {
                    self.pre_loop_exits[pi] = self.arena.alloc_many(f32, B * constants.hc_dim);
                    var mi: u32 = 0;
                    while (mi < loop4hc_mod.core_qsa_count) : (mi += 1) {
                        self.pre_loop_taps[mi][pi] = self.arena.alloc_many(f32, B * constants.hc_dim);
                    }
                }
            }
        }
        self.prefill_ws_ptr = @ptrCast(self.arena.base_ptr.? + @as(usize, @intCast(ws_start)));
        self.prefill_ws_bytes = self.arena.offset_bytes - ws_start;
        self.logits_f32 = self.arena.alloc_many(f32, 8 * constants.vocab_size);

        // Pack pos_dev [2]i32 (+0) and tree_meta_dev CTreeMeta (+64) into the same 256B aligned slot (0 extra VRAM!)
        const pos_slot: [*]u8 = @ptrCast(self.arena.alloc_raw(128));
        self.pos_dev = @ptrCast(@alignCast(pos_slot));
        self.tree_meta_dev = @ptrCast(@alignCast(pos_slot + 64));
        self.tok_in_dev = self.arena.alloc_many(i32, B);
        self.tok_out_dev = self.arena.alloc_many(i32, 8);
        self.mrope_pos_dev = self.arena.alloc_many(i32, B * 3);
        self.sample_cfg_dev = self.arena.alloc_one(cuda.CSampleConfig);
        self.verify_sample_cfg_dev = self.arena.alloc_one(cuda.CSampleConfig);
        self.seen_bits_dev = self.arena.alloc_many(u32, seen_bits_words);
        self.cpu_seq_ctr = self.arena.alloc_many(u32, 2);
        self.cpu_err_dev = self.arena.alloc_one(i32);
        self.live_counts_dev = self.arena.alloc_many(u32, constants.layer_count * constants.expert_count);

        self.arena.assert_exact_fill();

        // Mapped pinned PLE transfer buffer [prefill_chunk, 2048] FP16
        {
            var hp: ?*anyopaque = null;
            var dp: ?*anyopaque = null;
            const nb: usize = @as(usize, self.prefill_chunk) * constants.ple_embed_dim * 2;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hp, nb, 2));
            tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dp, hp.?));
            self.ple_host_f16 = @ptrCast(@alignCast(hp.?));
            self.ple_dev_f16 = dp;
        }
        // Pinned host mirror for presence_penalty token bitset (~30 KiB)
        {
            var hp: ?*anyopaque = null;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hp, @as(usize, seen_bits_words) * 4, 0));
            const ptr: [*]u32 = @ptrCast(@alignCast(hp.?));
            @memset(ptr[0..seen_bits_words], 0);
            self.seen_bits_host = ptr;
        }
        // Pinned host exchange struct for hot-loop scalars/configs
        {
            var hp: ?*anyopaque = null;
            tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hp, @sizeOf(PinnedIO), 0));
            const pio: *PinnedIO = @ptrCast(@alignCast(hp.?));
            pio.* = .{};
            self.pinned_io = pio;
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
            var n_cpu_threads: i32 = 8;
            if (tiger.getenv("SQUID_CPU_MOE_THREADS")) |v| {
                const parsed = std.fmt.parseInt(i32, std.mem.span(v), 10) catch 8;
                n_cpu_threads = @min(@max(parsed, 1), 16);
            }
            const cpus = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
            tiger.assert(cuda.q4_cpu_moe_start(hp.?, n_cpu_threads, &cpus) == 0);
            tiger.print_stdout("[cpu-moe] Qwen4 CPU MoE started: {d} threads ({s})\n", .{ n_cpu_threads, cuda.q4_cpu_moe_kernel_name() });
        }

        // Initialize VRAM decode cache (Bank A inside prefill_stage + persistent Bank B from free VRAM!)
        var bank_b_slots: u32 = 0;
        if (tiger.getenv("SQUID_DECODE_CACHE_N2")) |v| {
            bank_b_slots = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
        } else if (w.host_layer_mask != 0) {
            // Auto-size persistent Bank B while keeping >=45-50 MiB free VRAM AFTER steady-state
            // CUDA Graphs are captured (4 verify graphs = 68 MiB reserve; 3-tier {2,4,7} 6 graphs = 94 MiB).
            var free_b: u64 = 0;
            var tot_b: u64 = 0;
            _ = cuda.q4_cuda_get_mem_info(&free_b, &tot_b);
            const df2_three_tier: bool = self.dflash2.enabled and self.dflash2_cfg.adaptive_k and self.dflash2_cfg.max_draft_k > 4 and self.use_graphs;
            var keep_mb: u64 = if (df2_three_tier) 94 else 68;
            if (tiger.getenv("SQUID_DECODE_CACHE_KEEP_MB")) |kv| {
                if (std.fmt.parseInt(u64, std.mem.span(kv), 10)) |parsed| keep_mb = @max(parsed, 48) else |_| {}
            }
            const keep: u64 = keep_mb * 1024 * 1024;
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
        if (self.use_lookup) self.lookup.init();
        self.mrope_pos_host = tiger.alloc_host_zeroed(i32, @as(usize, self.prefill_chunk) * 3);
        self.vision.init(model_dir, self.prefill_ws_bytes);

        // Initialize multi-slot RAM (+ optional disk) prefix KV + GDN state store (0 extra VRAM!)
        var ram_mb: usize = 2048;
        if (tiger.getenv("SQUID_PREFIX_RAM_MB")) |v| {
            ram_mb = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 2048;
        }
        var cache_dir: []const u8 = "";
        if (prefix_cache_dir_override) |ov| {
            cache_dir = ov;
        } else if (tiger.getenv("SQUID_PREFIX_DIR")) |v| {
            cache_dir = std.mem.span(v);
        }
        var fp = tiger.hash_bytes_u64(model_dir);
        fp = tiger.hash_update_u64(fp, @intFromEnum(w.mode));
        fp = tiger.hash_update_u64(fp, @intFromEnum(kv_fmt));
        fp = tiger.hash_update_u64(fp, @intFromBool(has_mtp));
        fp = tiger.hash_update_u64(fp, @intFromBool(w.ple_enabled));
        if (self.loop_w.enabled) {
            fp = tiger.hash_update_u64(fp, self.loop_w.num_passes);
            fp = tiger.hash_update_u64(fp, @intFromBool(self.loop_w.prompt_split));
            fp = tiger.hash_update_u64(fp, @as(u32, @bitCast(self.loop_w.cd_omega)));
            fp = tiger.hash_update_u64(fp, self.loop_w.ckpt_hash);
        }
        if (self.dflash2.enabled) {
            fp = tiger.hash_update_u64(fp, 0xDF200001);
            fp = tiger.hash_update_u64(fp, @intFromEnum(self.dflash2.mode));
            fp = tiger.hash_update_u64(fp, self.dflash2.ckpt_hash);
        }
        if (self.lora.loaded) {
            fp = tiger.hash_update_u64(fp, 0x4C4F5241);
            fp = tiger.hash_update_u64(fp, self.lora.ckpt_hash);
            fp = tiger.hash_update_u64(fp, @as(u32, @bitCast(self.lora.scale)));
        }
        self.prefix_store.init(fp, ram_mb, cache_dir);

        // Optional offline Loop4-HC MTP distillation trajectory dumper
        if (self.loop_w.enabled and has_mtp) {
            if (tiger.getenv("SQUID_LOOP4HC_DUMP_MTP")) |dp| {
                const o_append: c_int = 0o2000;
                const fd = tiger.open(dp, tiger.O_WRONLY | tiger.O_CREAT | o_append, @as(u32, 0o644));
                if (fd >= 0) {
                    self.mtp_dump_fd = fd;
                    self.mtp_dump_logits_host = tiger.alloc_host_zeroed(f32, self.mtp_lm_vocab);
                    tiger.print_stdout("[loop4hc-mtp] Recording MTP training trajectories -> {s} (vocab={d})\n", .{ std.mem.span(dp), self.mtp_lm_vocab });
                }
            }
        }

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
        // Kick off Bank-B H2D on copy_stream AFTER reset_state() & cudaMemGetInfo() so it never stalls init syncs
        // while overlapping with server startup / prompt readiness (-370 ms first-request TTFT).
        self.dcache.start_bank_b_async(w, self.copy_stream);
    }

    pub fn deinit(self: *Engine) void {
        if (self.route_counts_dev) |rc| {
            if (self.route_trace_path.len > 0) self.dump_route_trace();
            _ = cuda.q4_cuda_free(@ptrCast(rc));
        }
        for (0..2) |p| {
            if (self.graph_pre_exec[p]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
            if (self.graph_pre[p]) |g| _ = cuda.q4_cuda_graph_destroy(g);
            if (self.graph_post_exec[p]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
            if (self.graph_post[p]) |g| _ = cuda.q4_cuda_graph_destroy(g);
            for (0..decode_batch_max + 1) |b| {
                if (self.verify_graph_pre_exec[b][p]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
                if (self.verify_graph_pre[b][p]) |g| _ = cuda.q4_cuda_graph_destroy(g);
                if (self.verify_graph_post_exec[b][p]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
                if (self.verify_graph_post[b][p]) |g| _ = cuda.q4_cuda_graph_destroy(g);
            }
        }
        for (0..decode_batch_max) |j| {
            if (self.mtp_draft_graph_exec[j]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
            if (self.mtp_draft_graph[j]) |g| _ = cuda.q4_cuda_graph_destroy(g);
            if (self.mtp_refresh_graph_exec[j]) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
            if (self.mtp_refresh_graph[j]) |g| _ = cuda.q4_cuda_graph_destroy(g);
        }
        if (self.mtp_fused_graph_exec) |e| _ = cuda.q4_cuda_graph_exec_destroy(e);
        if (self.mtp_fused_graph) |g| _ = cuda.q4_cuda_graph_destroy(g);
        if (self.use_cpu_moe) cuda.q4_cpu_moe_stop();
        self.vision.deinit();
        self.prefix_store.deinit();
        if (self.copy_stream) |s| _ = cuda.q4_cuda_stream_sync(s);
        self.dcache.deinit();
        if (self.df2_stream) |s| _ = cuda.q4_cuda_stream_sync(s);
        if (self.mrope_pos_host.len > 0) tiger.free_host_slice(i32, self.mrope_pos_host);
        if (self.cpu_moe_host) |p| _ = cuda.q4_cuda_free_host(p);
        if (self.pinned_io) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
        if (self.seen_bits_host) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
        if (self.ple_host_f16) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
        if (self.prefix_bounce) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
        if (self.ev_prefix_bounce[0]) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.ev_prefix_bounce[1]) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.ev_prefix_fence) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.host_kv_pinned) |p| _ = cuda.q4_cuda_free_host(p);
        if (self.ev_df2_tap_ready) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.ev_df2_kv_ready) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.ev_commit_done) |ev| _ = cuda.q4_cuda_event_destroy(ev);
        if (self.df2_stream) |s| _ = cuda.q4_cuda_stream_destroy(s);
        if (self.stream) |s| _ = cuda.q4_cuda_stream_destroy(s);
        if (self.copy_stream) |s| _ = cuda.q4_cuda_stream_destroy(s);
        if (self.mtp_dump_fd >= 0) {
            _ = tiger.close(self.mtp_dump_fd);
            tiger.print_stdout("[loop4hc-mtp] Wrote {d} MTP training samples\n", .{self.mtp_dump_count});
            self.mtp_dump_fd = -1;
        }
        if (self.mtp_dump_logits_host.len > 0) tiger.free_host_slice(f32, self.mtp_dump_logits_host);
        if (self.cached_tokens.len > 0) tiger.free_host_slice(i32, self.cached_tokens);
        self.lookup.deinit();
        self.lora.deinit();
        self.dflash2.deinit();
        self.loop_mtp.deinit();
        self.loop_w.deinit();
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

    inline fn cur_gdn_ssm(self: *const Engine, gi: u32) [*]f32 {
        return self.gdn_ssm_bufs[self.state_parity][gi].?;
    }
    inline fn alt_gdn_ssm(self: *const Engine, gi: u32) [*]f32 {
        return self.gdn_ssm_bufs[1 - self.state_parity][gi].?;
    }
    inline fn cur_gdn_conv(self: *const Engine, gi: u32) [*]f32 {
        return self.gdn_conv_bufs[self.state_parity][gi].?;
    }
    inline fn alt_gdn_conv(self: *const Engine, gi: u32) [*]f32 {
        return self.gdn_conv_bufs[1 - self.state_parity][gi].?;
    }
    inline fn cur_ple_conv(self: *const Engine) [*]f32 {
        return self.ple_conv_bufs[self.state_parity].?;
    }
    inline fn alt_ple_conv(self: *const Engine) [*]f32 {
        return self.ple_conv_bufs[1 - self.state_parity].?;
    }

    fn wait_pending_commit(self: *Engine) void {
        if (!self.commit_pending) return;
        tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(self.stream, self.ev_commit_done.?));
        self.commit_pending = false;
    }

    pub fn reset_state(self: *Engine) void {
        self.wait_pending_commit();
        self.seq_pos = 0;
        self.rope_pos = 0;
        self.state_parity = 0;
        self.cached_len = 0;
        self.cached_image_count = 0;
        self.loop_has_generated = false;
        self.ple_prev_ctx = .{ constants.eos_token_id, constants.eos_token_id };
        self.lookup.reset();
        var gi: u32 = 0;
        while (gi < self.n_gdn_slots) : (gi += 1) {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.gdn_ssm_bufs[0][gi].?), 0, 32 * 128 * 128 * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.gdn_conv_bufs[0][gi].?), 0, constants.gdn_conv_state_len * constants.gdn_conv_dim * 4, self.stream));
        }
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.ple_conv_bufs[0].?), 0, constants.ple_conv_state_len * constants.hc_dim * 4, self.stream));
        var qi: u32 = 0;
        while (qi < self.n_qsa_slots) : (qi += 1) {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.idx_tail_k[qi]), 0, 4 * constants.idx_head_dim * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.idx_tail_pos[qi]), 0, 4 * 3 * 4, self.stream));
        }
        self.mtp_pos = 0;
        self.mtp_rope_pos = 0;
        self.mtp_pending_refresh = false;
        self.mtp_pending_tok = 0;
        if (self.mtp_idx_tail_k) |tk| {
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(tk), 0, 4 * constants.idx_head_dim * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.mtp_idx_tail_pos.?), 0, 4 * 3 * 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.mtp_last_hc.?), 0, constants.hc_dim * 4, self.stream));
            if (self.mtp_last_target_x) |tx| {
                tiger.assert_cuda(cuda.q4_cuda_memset_async(tx, 0, constants.hidden_dim * 2, self.stream));
            }
        }
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.pos_dev), 0, 2 * 4, self.stream));
        if (self.pinned_io) |pio| {
            pio.tree_meta = cuda.CTreeMeta.straight();
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tree_meta_dev), @ptrCast(&pio.tree_meta), @sizeOf(cuda.CTreeMeta), self.stream));
            self.tree_meta_is_straight = true;
        }
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.live_counts_dev), 0, constants.layer_count * constants.expert_count * 4, self.stream));
        self.dflash2.reset_state(self.stream);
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
        self.forward_layer_pass(l, 0, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
    }

    fn forward_layer_pass(
        self: *Engine,
        l: u32,
        pass: u32,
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
        if (pass == 0 and l == constants.ple_layer_idx and w.ple_enabled) {
            if (!is_prefill_chunk) {
                // Wait for async background NVMe PLE read started before Layer 0!
                cuda.qwen4_ple_prefetch_wait();
            }
            cuda.q4_ple_layer_forward(
                &w.ple_layer,
                self.ple_dev_f16.?,
                ab.hc_state,
                self.cur_ple_conv(),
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

        // Optional DFlash 2 target hidden tap (before attention of layers 20, 24, 28, 32, 36!)
        if (pass == 0 and self.dflash2.enabled and pos_host >= 0) {
            if (dflash2_mod.tap_idx_of_layer(l)) |tap_idx| {
                const p0: u32 = @intCast(pos_host);
                const p1: u32 = p0 + B;
                if (p1 > self.dflash2_tap_min_pos) {
                    const start_row: u32 = if (self.dflash2_tap_min_pos > p0) (self.dflash2_tap_min_pos - p0) else 0;
                    const dst_buf = if (is_prefill_chunk) self.dflash2.prefill_tap_dev.? else self.dflash2.verify_tap_f16.?;
                    cuda.q4_dflash2_capture_tap(ab.x_f16, dst_buf, Bi, @intCast(start_row), 0, @intCast(tap_idx), s);
                }
            }
        }

        // 2. Token Mixer: Gated DeltaNet (30L) OR Qwen Sparse Attention (10L)
        if (lw.is_full_attn == 0) {
            const gi = loop4hc_mod.gdn_slot_for(l, pass);
            cuda.q4_linear_forward_pair(&lw.gdn.in_proj_qkv, ab.qkv_buf, &lw.gdn.in_proj_z, ab.z_buf, ab.x_f16, ab.gemm_scratch, Bi, s);
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_a.?, ab.x_f16, ab.ab_buf, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            const b_ptr = ab.ab_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_b.?, ab.x_f16, b_ptr, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);

            cuda.q4_gdn_conv1d_silu(ab.qkv_buf, lw.gdn.conv1d.?, self.cur_gdn_conv(gi), ab.qkv_conv, Bi, s);
            const beta_ptr = ab.gb_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_gdn_compute_gates(ab.ab_buf, b_ptr, lw.gdn.a_log.?, lw.gdn.dt_bias.?, ab.gb_buf, beta_ptr, Bi, s);

            cuda.q4_gdn_step(
                ab.qkv_conv,
                ab.gb_buf,
                beta_ptr,
                ab.z_buf,
                lw.gdn.norm.?,
                self.cur_gdn_ssm(gi),
                ab.attn_out_f16,
                ab.gate_buf, // [B, 4096] core_out scratch
                Bi,
                s,
            );
            cuda.q4_linear_forward(&lw.gdn.out_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        } else {
            const qi = loop4hc_mod.qsa_slot_for(l, pass);
            cuda.q4_linear_forward_triple(&lw.qsa.q_proj, ab.qkv_buf, &lw.qsa.k_proj, ab.kv_tmp_k, &lw.qsa.v_proj, ab.kv_tmp_v, ab.x_f16, ab.gemm_scratch, Bi, s);
            if (self.lora.loaded) self.lora.apply_qkv(l, ab.x_f16, ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, Bi, s);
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
                if (is_prefill_chunk) null else ab.qkv_conv, // split-K only for B<=8 (idx_scores aliases qkv_conv in prefill!)
                s,
            );
            cuda.q4_linear_forward(&lw.qsa.o_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
            if (self.lora.loaded) self.lora.apply_o(l, ab.attn_out_f16, ab.block_out, Bi, s);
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
            if (self.dcache.active) {
                cuda.q4_route_trace_accum(ab.topk_ids, self.live_counts_dev + @as(usize, l) * constants.expert_count, Bi, s);
            }
            // Prefill (B > 8): shared expert into block_out, then staged PCIe MoE accumulated into block_out
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            const smap_host: ?[*]const i32 = if (self.dcache.active and self.dcache.nb > 0 and self.dcache.b_loaded)
                &self.dcache.slot_map_host[l]
            else
                null;

            // Window-matched cross-layer L+1 PCIe expert prefetch into unused upper phase_pool (B >= 1536):
            //   - 16 experts (~27 MiB / ~2.2 ms) into GDN layers, 24 (~40.5 MiB / ~3.3 ms) into QSA layers
            //   - Finishes strictly inside L+1 HC/GDN/QSA/Router/Shared window (0 D2H contention, full 64-slot ring!)
            //   - Never prefetches into Layer 1 PLE (Phase A uses full 432 MiB) or Loop4-HC
            var next_pf_vram: ?*anyopaque = null;
            var next_pf_bytes: usize = 0;
            if (pass == 0 and !self.loop_w.enabled and B >= 1536 and l + 1 < constants.layer_count and ab.pool_base != null) {
                const next_l: u32 = l + 1;
                const next_lw = &w.layers[next_l];
                const next_is_ple = (next_l == constants.ple_layer_idx and w.ple_enabled);
                if (next_lw.on_host != 0 and !next_is_ple) {
                    const next_is_qsa = constants.is_full_attn_layer(next_l);
                    const next_used_end: usize = if (!next_is_qsa)
                        @max(ab.phase_b_end, ab.gdn_end)
                    else blk: {
                        const p_base: u64 = if (pos_host > 0) @intCast(pos_host) else 0;
                        const score_stride: u64 = @min(((p_base + @as(u64, B)) >> 2) + 4, @as(u64, self.max_blocks));
                        const cur_idx_sz: usize = @intCast(tiger.align_up_u64(@as(u64, B) * score_stride * 4, constants.vram_alignment_bytes));
                        break :blk @max(ab.phase_b_end, ab.qsa_tail_off + cur_idx_sz);
                    };
                    const slot_b: usize = @intCast(constants.expert_total_bytes);
                    const total_pairs: u64 = @as(u64, B) * constants.top_k_experts;
                    const ws_b: usize = @intCast(
                        tiger.align_up_u64(total_pairs * 4, 256) * 2 +
                            tiger.align_up_u64(@as(u64, B) * constants.intermediate_dim * 4, 256) +
                            tiger.align_up_u64(@as(u64, 2 * constants.intermediate_dim) * constants.hidden_dim * 2, 256) +
                            tiger.align_up_u64(@as(u64, B) * constants.hidden_dim * 2, 256) +
                            tiger.align_up_u64(@as(u64, B) * (2 * constants.intermediate_dim) * 4, 256) +
                            tiger.align_up_u64(@as(u64, B) * constants.intermediate_dim * 2, 256) +
                            tiger.align_up_u64(@as(u64, B) * 4, 256) +
                            tiger.align_up_u64(@as(u64, B) * constants.hidden_dim * 4, 256) +
                            4096,
                    );
                    const min_top_start: usize = @intCast(tiger.align_up_u64(
                        @as(u64, @max(next_used_end, ab.stage_off + ws_b + 64 * slot_b)),
                        constants.vram_alignment_bytes,
                    ));
                    if (ab.pool_bytes > min_top_start) {
                        const avail_top: usize = ab.pool_bytes - min_top_start;
                        const cap_slots: usize = if (next_is_qsa) 24 else 16;
                        const max_slots: usize = @min(avail_top / slot_b, cap_slots);
                        if (max_slots >= 4) {
                            next_pf_bytes = max_slots * slot_b;
                            next_pf_vram = @ptrCast(ab.pool_base.? + (ab.pool_bytes - next_pf_bytes));
                            const next_smap: ?[*]const i32 = if (self.dcache.active and self.dcache.nb > 0 and self.dcache.b_loaded)
                                &self.dcache.slot_map_host[next_l]
                            else
                                null;
                            const next_prior: ?[*]const f32 = if (self.dcache.active and self.dcache.has_prior)
                                &self.dcache.prior[next_l]
                            else
                                null;
                            cuda.q4_moe_prefill_set_next_prefetch(
                                &next_lw.w13,
                                &next_lw.w2,
                                next_smap,
                                next_prior,
                                next_pf_vram,
                                next_pf_bytes,
                                @intCast(max_slots),
                                next_lw.on_host,
                            );
                        }
                    }
                }
            }
            if (next_pf_bytes == 0) {
                cuda.q4_moe_prefill_set_next_prefetch(null, null, null, null, null, 0, 0, 0);
            }
            const reserved_top: usize = @max(self.xpf_cur_bytes, next_pf_bytes);
            const stage_bytes_for_l: usize = ab.prefill_stage_bytes - reserved_top;
            cuda.q4_moe_prefill_staged(
                &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts,
                smap_host,
                self.dcache.b_w13_c, self.dcache.b_w13_s,
                self.dcache.b_w2_c, self.dcache.b_w2_s,
                w.host_es13[l], w.host_es2[l],
                ab.prefill_stage.?, stage_bytes_for_l, ab.block_out, Bi, lw.on_host, s, self.copy_stream,
            );
            self.xpf_cur_bytes = next_pf_bytes;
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

    fn ensure_decode_graphs(self: *Engine, parity: u1) void {
        if (!self.use_graphs or self.graph_pre_exec[parity] != null) return;
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const saved_p = self.state_parity;
        self.state_parity = parity;
        defer self.state_parity = saved_p;
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));

        // Graph 1 (pre): Embed + Layer 0 (runs on GPU while CPU thread prefetches NVMe PLE!)
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        cuda.q4_embed_init_hc(w.embed_dev.?, self.tok_in_dev, ab.hc_state, 1, s);
        self.forward_layer(0, 1, -1, -1, null, false);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.graph_pre[parity]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.graph_pre_exec[parity], self.graph_pre[parity].?));

        // Graph 2 (post): Layer 1 (with PLE!) .. Layer 39 + final HC + lm_head + sample + pos_dev++
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        if (w.ple_enabled) {
            cuda.q4_ple_layer_forward(
                &w.ple_layer, self.ple_dev_f16.?, ab.hc_state,
                self.cur_ple_conv(), ab.ple_scratch, 1, s,
            );
        }
        if (!self.loop_w.enabled) {
            var l: u32 = 1;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_layer_no_ple_pass(l, 0, 1, -1);
            }
        } else {
            var l: u32 = 1;
            while (l < loop4hc_mod.core_start) : (l += 1) {
                self.forward_layer_no_ple_pass(l, 0, 1, -1);
            }
            self.run_core_loop_decode_graph(1, false);
            l = loop4hc_mod.core_end;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_layer_no_ple_pass(l, 0, 1, -1);
            }
        }
        cuda.q4_hc_pre_mix(
            &w.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, ab.gemm_scratch, 1, s,
        );
        cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, ab.gemm_scratch, 1, 0, s);
        cuda.q4_sample_logits(self.logits_f32, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, s);
        cuda.q4_advance_pos(self.pos_dev, 1, s);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.graph_post[parity]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.graph_post_exec[parity], self.graph_post[parity].?));
    }

    fn forward_layer_no_ple_pass(self: *Engine, l: u32, pass: u32, B: u32, pos_host: i32) void {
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
            const gi = loop4hc_mod.gdn_slot_for(l, pass);
            cuda.q4_linear_forward_pair(&lw.gdn.in_proj_qkv, ab.qkv_buf, &lw.gdn.in_proj_z, ab.z_buf, ab.x_f16, ab.gemm_scratch, Bi, s);
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_a.?, ab.x_f16, ab.ab_buf, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            const b_ptr = ab.ab_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_b.?, ab.x_f16, b_ptr, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            cuda.q4_gdn_conv1d_silu(ab.qkv_buf, lw.gdn.conv1d.?, self.cur_gdn_conv(gi), ab.qkv_conv, Bi, s);
            const beta_ptr = ab.gb_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_gdn_compute_gates(ab.ab_buf, b_ptr, lw.gdn.a_log.?, lw.gdn.dt_bias.?, ab.gb_buf, beta_ptr, Bi, s);
            cuda.q4_gdn_step(ab.qkv_conv, ab.gb_buf, beta_ptr, ab.z_buf, lw.gdn.norm.?, self.cur_gdn_ssm(gi), ab.attn_out_f16, ab.gate_buf, Bi, s);
            cuda.q4_linear_forward(&lw.gdn.out_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);
        } else {
            const qi = loop4hc_mod.qsa_slot_for(l, pass);
            cuda.q4_linear_forward_triple(&lw.qsa.q_proj, ab.qkv_buf, &lw.qsa.k_proj, ab.kv_tmp_k, &lw.qsa.v_proj, ab.kv_tmp_v, ab.x_f16, ab.gemm_scratch, Bi, s);
            if (self.lora.loaded) self.lora.apply_qkv(l, ab.x_f16, ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, Bi, s);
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
            if (self.lora.loaded) self.lora.apply_o(l, ab.attn_out_f16, ab.block_out, Bi, s);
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

    fn run_core_loop_decode_graph(self: *Engine, B: u32, is_verify: bool) void {
        const s = self.stream;
        const ab = &self.dec_bufs;
        const Bi: i32 = @intCast(B);
        const hc_bytes: usize = @as(usize, B) * constants.hc_dim * @sizeOf(f32);
        const T: u32 = self.loop_w.num_passes;
        const anchor = self.dec_loop_anchor.?;

        // Save anchor at L11 exit
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(anchor), @ptrCast(ab.hc_state), hc_bytes, s));

        // Pass 0: L12..27
        var l: u32 = loop4hc_mod.core_start;
        while (l < loop4hc_mod.core_end) : (l += 1) {
            if (is_verify) {
                self.forward_verify_layer_body_pass(l, 0, B, -1, -1);
            } else {
                self.forward_layer_no_ple_pass(l, 0, B, -1);
            }
            if (loop4hc_mod.mixer_idx_of_layer(l)) |mi| {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.dec_loop_taps[mi][0].?), @ptrCast(ab.hc_state), hc_bytes, s));
            }
        }
        // Save m0 = pass 0 exit
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.dec_loop_exits[0].?), @ptrCast(ab.hc_state), hc_bytes, s));

        // Passes p = 1..T-1
        var p: u32 = 1;
        while (p < T) : (p += 1) {
            const p_idx: u32 = p - 1;
            const prev1: ?[*]const f32 = if (p_idx >= 1) self.dec_loop_exits[1].? else null;
            cuda.q4_loop4hc_workspace_entry(
                &self.loop_w.entries[p_idx],
                anchor,
                self.dec_loop_exits[0].?,
                prev1,
                @intCast(p),
                ab.hc_state,
                ab.ple_scratch,
                Bi,
                s,
            );
            l = loop4hc_mod.core_start;
            while (l < loop4hc_mod.core_end) : (l += 1) {
                if (is_verify) {
                    self.forward_verify_layer_body_pass(l, p, B, -1, -1);
                } else {
                    self.forward_layer_no_ple_pass(l, p, B, -1);
                }
                if (loop4hc_mod.mixer_idx_of_layer(l)) |mi| {
                    const tap1: ?[*]const f32 = if (p_idx >= 1) self.dec_loop_taps[mi][1].? else null;
                    cuda.q4_loop4hc_cross_pass_mixer(
                        &self.loop_w.mixers[p_idx][mi],
                        ab.hc_state,
                        self.dec_loop_taps[mi][0].?,
                        tap1,
                        @intCast(p),
                        ab.hc_state,
                        ab.ple_scratch,
                        Bi,
                        s,
                    );
                    if (p + 1 < T) {
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.dec_loop_taps[mi][p].?), @ptrCast(ab.hc_state), hc_bytes, s));
                    }
                }
            }
            if (p + 1 < T) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.dec_loop_exits[p].?), @ptrCast(ab.hc_state), hc_bytes, s));
            }
        }

        if (self.loop_w.cd_omega != 0.0) {
            cuda.q4_loop4hc_cd_hidden(ab.hc_state, self.dec_loop_exits[0].?, self.loop_w.cd_omega, ab.hc_state, Bi, s);
        }
    }

    fn run_core_loop_step(
        self: *Engine,
        B: u32,
        pos_host: i32,
        rope_pos_host: i32,
        mrope_pos_dev: ?[*]const i32,
        is_prefill_chunk: bool,
        prompt_split_no_bridge: bool,
    ) void {
        const s = self.stream;
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;
        const Bi: i32 = @intCast(B);
        const hc_bytes: usize = @as(usize, B) * constants.hc_dim * @sizeOf(f32);
        const T: u32 = self.loop_w.num_passes;

        const anchor = if (is_prefill_chunk) self.pre_loop_anchor.? else self.dec_loop_anchor.?;
        const exits = if (is_prefill_chunk) &self.pre_loop_exits else &self.dec_loop_exits;
        const taps = if (is_prefill_chunk) &self.pre_loop_taps else &self.dec_loop_taps;

        // Save anchor at L11 exit
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(anchor), @ptrCast(ab.hc_state), hc_bytes, s));

        // Pass 0: L12..27
        var l: u32 = loop4hc_mod.core_start;
        while (l < loop4hc_mod.core_end) : (l += 1) {
            self.forward_layer_pass(l, 0, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
            if (!prompt_split_no_bridge) {
                if (loop4hc_mod.mixer_idx_of_layer(l)) |mi| {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(taps[mi][0].?), @ptrCast(ab.hc_state), hc_bytes, s));
                }
            }
        }
        // Save m0 = pass 0 exit
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(exits[0].?), @ptrCast(ab.hc_state), hc_bytes, s));

        var p: u32 = 1;
        while (p < T) : (p += 1) {
            const p_idx: u32 = p - 1;
            if (prompt_split_no_bridge) {
                // Prompt-Split multi-turn prefill: gen_mask == 0 -> enter pass p with exact anchor, no mixers
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.hc_state), @ptrCast(anchor), hc_bytes, s));
                l = loop4hc_mod.core_start;
                while (l < loop4hc_mod.core_end) : (l += 1) {
                    self.forward_layer_pass(l, p, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
                }
            } else {
                const prev1: ?[*]const f32 = if (p_idx >= 1) exits[1].? else null;
                cuda.q4_loop4hc_workspace_entry(
                    &self.loop_w.entries[p_idx],
                    anchor,
                    exits[0].?,
                    prev1,
                    @intCast(p),
                    ab.hc_state,
                    ab.ple_scratch,
                    Bi,
                    s,
                );
                l = loop4hc_mod.core_start;
                while (l < loop4hc_mod.core_end) : (l += 1) {
                    self.forward_layer_pass(l, p, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
                    if (loop4hc_mod.mixer_idx_of_layer(l)) |mi| {
                        const tap1: ?[*]const f32 = if (p_idx >= 1) taps[mi][1].? else null;
                        cuda.q4_loop4hc_cross_pass_mixer(
                            &self.loop_w.mixers[p_idx][mi],
                            ab.hc_state,
                            taps[mi][0].?,
                            tap1,
                            @intCast(p),
                            ab.hc_state,
                            ab.ple_scratch,
                            Bi,
                            s,
                        );
                        if (p + 1 < T) {
                            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(taps[mi][p].?), @ptrCast(ab.hc_state), hc_bytes, s));
                        }
                    }
                }
                if (p + 1 < T) {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(exits[p].?), @ptrCast(ab.hc_state), hc_bytes, s));
                }
            }
        }

        if (prompt_split_no_bridge) {
            // Prompt-Split prefill outputs m0 to Coda (L28..39)
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.hc_state), @ptrCast(exits[0].?), hc_bytes, s));
        } else if (self.loop_w.cd_omega != 0.0) {
            cuda.q4_loop4hc_cd_hidden(ab.hc_state, exits[0].?, self.loop_w.cd_omega, ab.hc_state, Bi, s);
        }
    }

    /// Prompt-Split fast prefill shortcut: clone pass-0 core (L12..27) GDN/QSA states into passes 1..T-1!
    fn clone_core_pass0_states(self: *Engine, seq_len: u32) void {
        if (!self.loop_w.enabled) return;
        const s = self.stream;
        const T = self.loop_w.num_passes;
        const gdn_ssm_b: usize = 32 * 128 * 128 * @sizeOf(f32);
        const gdn_conv_b: usize = constants.gdn_conv_state_len * constants.gdn_conv_dim * @sizeOf(f32);
        const qsa_kv = self.kv_slice_bytes(seq_len);
        const n_blks: usize = seq_len / constants.idx_compress_ratio;
        const tail_k_b: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_b: usize = 4 * 3 * @sizeOf(i32);

        var p: u32 = 1;
        while (p < T) : (p += 1) {
            var l: u32 = loop4hc_mod.core_start;
            while (l < loop4hc_mod.core_end) : (l += 1) {
                if (!constants.is_full_attn_layer(l)) {
                    const g0 = loop4hc_mod.gdn_slot_for(l, 0);
                    const gp = loop4hc_mod.gdn_slot_for(l, p);
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.cur_gdn_ssm(gp)), @ptrCast(self.cur_gdn_ssm(g0)), gdn_ssm_b, s));
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.cur_gdn_conv(gp)), @ptrCast(self.cur_gdn_conv(g0)), gdn_conv_b, s));
                } else {
                    const q0 = loop4hc_mod.qsa_slot_for(l, 0);
                    const qp = loop4hc_mod.qsa_slot_for(l, p);
                    if (qsa_kv.kv_b > 0) {
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(self.qsa_k[qp], self.qsa_k[q0], qsa_kv.kv_b, s));
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(self.qsa_v[qp], self.qsa_v[q0], qsa_kv.kv_b, s));
                    }
                    if (qsa_kv.sc_b > 0) {
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(self.qsa_ks[qp].?, self.qsa_ks[q0].?, qsa_kv.sc_b, s));
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(self.qsa_vs[qp].?, self.qsa_vs[q0].?, qsa_kv.sc_b, s));
                    }
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_k[qp]), @ptrCast(self.idx_tail_k[q0]), tail_k_b, s));
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_pos[qp]), @ptrCast(self.idx_tail_pos[q0]), tail_p_b, s));
                    if (n_blks > 0) {
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(self.idx_k_pool[qp], self.idx_k_pool[q0], n_blks * constants.idx_head_dim, s));
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_k_scales[qp]), @ptrCast(self.idx_k_scales[q0]), n_blks * @sizeOf(f32), s));
                    }
                }
            }
        }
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
        is_prompt: bool,
    ) void {
        const B: u32 = @intCast(tokens.len);
        const Bi: i32 = @intCast(B);
        const w = self.weights;
        const s = self.stream;
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;

        if (is_prefill_chunk) {
            self.dcache.invalidate_bank_a(self.copy_stream);
            cuda.q4_moe_prefill_prefetch_reset(self.copy_stream);
            self.xpf_cur_bytes = 0;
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

        const skip_loop_fast_ps = self.loop_w.enabled and is_prompt and self.loop_w.prompt_split and !self.loop_has_generated;
        if (!self.loop_w.enabled or skip_loop_fast_ps) {
            var l: u32 = 0;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_layer_pass(l, 0, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
            }
        } else {
            var l: u32 = 0;
            while (l < loop4hc_mod.core_start) : (l += 1) {
                self.forward_layer_pass(l, 0, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
            }
            const ps_no_bridge = is_prompt and self.loop_w.prompt_split;
            self.run_core_loop_step(B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk, ps_no_bridge);
            l = loop4hc_mod.core_end;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_layer_pass(l, 0, B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
            }
        }
        if (is_prefill_chunk) {
            cuda.q4_moe_prefill_prefetch_reset(self.copy_stream);
            self.xpf_cur_bytes = 0;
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
            if (self.mtp_last_target_x) |tx| {
                const x_bytes: usize = constants.hidden_dim * 2;
                const src_x: [*]const u8 = @ptrCast(ab.x_f16);
                const last_row: usize = if (last_only) 0 else @as(usize, B - 1);
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(tx, @ptrCast(src_x + last_row * x_bytes), x_bytes, s));
            }
            cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, ab.gemm_scratch, n_log, 0, s);
        }

        // Keep MTP QSA KV cache & mtp_last_hc in lockstep during prefill / non-spec B=1 steps!
        if (w.mtp.loaded != 0 and pos_host >= 0) {
            self.mtp_prefill_step(B, pos_host, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
        }
        // Keep DFlash 2 5-layer sliding-window KV ring in lockstep during prefill / B=1 fallback!
        if (self.dflash2.enabled and pos_host >= 0) {
            const p0: u32 = @intCast(pos_host);
            const p1: u32 = p0 + B;
            if (p1 > self.dflash2_tap_min_pos) {
                const start_row: u32 = if (self.dflash2_tap_min_pos > p0) (self.dflash2_tap_min_pos - p0) else 0;
                const n_cap: u32 = B - start_row;
                const src_buf = if (is_prefill_chunk) self.dflash2.prefill_tap_dev.? else self.dflash2.verify_tap_f16.?;
                self.dflash2.ingest_context_kv(src_buf, n_cap, p0 + start_row, if (is_prefill_chunk) ab.gemm_scratch else null, s);
            }
        }
    }

    fn forward_mtp_layer(
        self: *Engine,
        B: u32,
        pos_dev: ?[*]const i32,
        pos_host: i32,
        rope_pos_host: i32,
        mrope_pos_dev: ?[*]const i32,
        is_prefill_chunk: bool,
    ) void {
        const w = self.weights;
        const lw = &w.mtp.layer;
        const s = self.stream;
        const Bi: i32 = @intCast(B);
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;

        // 1. Attention HC Pre-Mix
        cuda.q4_hc_pre_mix(
            &lw.attn_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, ab.gemm_scratch, Bi, s,
        );

        // 2. QSA Full Attention (using MTP KV cache!)
        cuda.q4_linear_forward(&lw.qsa.q_proj, ab.x_f16, ab.qkv_buf, ab.gemm_scratch, Bi, 0, s);
        cuda.q4_linear_forward(&lw.qsa.k_proj, ab.x_f16, ab.kv_tmp_k, ab.gemm_scratch, Bi, 0, s);
        cuda.q4_linear_forward(&lw.qsa.v_proj, ab.x_f16, ab.kv_tmp_v, ab.gemm_scratch, Bi, 0, s);
        cuda.q4_linear_bf16_raw(lw.qsa.idx_qk_proj.?, ab.x_f16, ab.idx_qk_buf, constants.idx_qk_dim, constants.hidden_dim, Bi, 0, s);

        cuda.q4_qsa_prep_store_kv(
            ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, lw.qsa.q_norm.?, lw.qsa.k_norm.?,
            ab.z_buf, ab.gate_buf,
            self.mtp_k.?, self.mtp_v.?, self.mtp_ks, self.mtp_vs,
            pos_dev, pos_host, rope_pos_host, mrope_pos_dev,
            Bi, @intFromEnum(self.kv_format), s,
        );
        cuda.q4_qsa_indexer_and_select(
            ab.idx_qk_buf, lw.qsa.idx_q_norm.?, lw.qsa.idx_k_norm.?,
            self.mtp_idx_tail_k.?, self.mtp_idx_tail_pos.?,
            self.mtp_idx_k_pool.?, self.mtp_idx_k_scales.?,
            ab.idx_scores, ab.topk_blocks,
            pos_dev, pos_host, rope_pos_host, mrope_pos_dev,
            Bi, @intCast(self.max_blocks), s,
        );
        cuda.q4_qsa_attention(
            ab.z_buf, ab.gate_buf,
            self.mtp_k.?, self.mtp_v.?, self.mtp_ks, self.mtp_vs,
            ab.topk_blocks, pos_dev, pos_host, Bi,
            @intFromEnum(self.kv_format), ab.attn_out_f16, if (is_prefill_chunk) null else ab.qkv_conv, s,
        );
        cuda.q4_linear_forward(&lw.qsa.o_proj, ab.attn_out_f16, ab.block_out, ab.gemm_scratch, Bi, 0, s);

        // 3. Attention HC Post-Combine
        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);

        // 4. MLP HC Pre-Mix
        cuda.q4_hc_pre_mix(
            &lw.mlp_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, ab.gemm_scratch, Bi, s,
        );

        // 5. Router + Shared Expert + MTP MoE Experts (host CPU MoE when mtp_on_host -> +256 Target Bank-B slots!)
        cuda.q4_moe_router_topk8(lw.router_w.?, ab.x_f16, ab.topk_ids, ab.topk_wts, Bi, s);
        if (is_prefill_chunk) {
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
            cuda.q4_moe_prefill_staged(
                &lw.w13, &lw.w2, ab.x_f16, ab.topk_ids, ab.topk_wts,
                null, null, null, null, null,
                if (lw.on_host != 0) w.mtp_host_es13 else null,
                if (lw.on_host != 0) w.mtp_host_es2 else null,
                ab.prefill_stage.?, ab.prefill_stage_bytes, ab.block_out, Bi,
                @intCast(lw.on_host), s, self.copy_stream,
            );
        } else if (lw.on_host != 0 and self.use_cpu_moe) {
            cuda.q4_moe_cpu_post(ab.x_f16, ab.topk_ids, ab.topk_wts, null, self.cpu_moe_dev.?, self.cpu_seq_ctr, null, constants.layer_count, Bi, s);
            cuda.q4_moe_shared_expert(
                &lw.shared_gate, &lw.shared_up, &lw.shared_down, lw.shared_s_gate.?,
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, ab.gemm_scratch, Bi, s,
            );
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

        // 6. MLP HC Post-Combine
        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);
    }

    fn mtp_prefill_step(
        self: *Engine,
        B: u32,
        pos_host: i32,
        rope_pos_host: i32,
        mrope_pos_dev: ?[*]const i32,
        is_prefill_chunk: bool,
    ) void {
        const w = self.weights;
        const s = self.stream;
        const ab = if (is_prefill_chunk) &self.pre_bufs else &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);

        // Save H_{B-1} before overwriting ab.hc_state
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(
            @ptrCast(self.mtp_tmp_hc.?),
            @ptrCast(ab.hc_state + @as(usize, B - 1) * constants.hc_dim),
            hc_bytes,
            s,
        ));

        if (pos_host == 0) {
            if (B > 1) {
                const n_mtp: u32 = B - 1;
                cuda.q4_mtp_fuse_inputs(
                    w.embed_dev.?,
                    self.tok_in_dev + 1,
                    ab.hc_state,
                    w.mtp.pre_fc_norm_embed.?,
                    w.mtp.pre_fc_norm_hidden.?,
                    &w.mtp.fc_embed,
                    &w.mtp.fc_hidden,
                    @ptrCast(ab.ple_scratch),
                    ab.gemm_scratch,
                    ab.hc_state,
                    @intCast(n_mtp),
                    self.mtp_global_h_norm,
                    s,
                );
                self.forward_mtp_layer(n_mtp, null, 0, rope_pos_host, mrope_pos_dev, is_prefill_chunk);
                self.mtp_pos = n_mtp;
                self.mtp_rope_pos = @intCast(rope_pos_host + @as(i32, @intCast(n_mtp)));
            }
        } else {
            // Pair (mtp_last_hc, tok[0]) and (H[0..B-2], tok[1..B-1]) inside ab.qkv_buf [B, 8192]
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.qkv_buf), @ptrCast(self.mtp_last_hc.?), hc_bytes, s));
            if (B > 1) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(
                    @ptrCast(ab.qkv_buf + constants.hc_dim),
                    @ptrCast(ab.hc_state),
                    @as(usize, B - 1) * hc_bytes,
                    s,
                ));
            }
            cuda.q4_mtp_fuse_inputs(
                w.embed_dev.?,
                self.tok_in_dev,
                ab.qkv_buf,
                w.mtp.pre_fc_norm_embed.?,
                w.mtp.pre_fc_norm_hidden.?,
                &w.mtp.fc_embed,
                &w.mtp.fc_hidden,
                @ptrCast(ab.ple_scratch),
                ab.gemm_scratch,
                ab.hc_state,
                @intCast(B),
                self.mtp_global_h_norm,
                s,
            );
            self.forward_mtp_layer(B, null, @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos), null, is_prefill_chunk);
            self.mtp_pos += B;
            self.mtp_rope_pos += B;
        }

        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_last_hc.?), @ptrCast(self.mtp_tmp_hc.?), hc_bytes, s));
    }

    fn ensure_mtp_draft_graph(self: *Engine, step_idx: u32) void {
        if (!self.use_graphs or self.mtp_draft_graph_exec[step_idx] != null) return;
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);
        const tail_k_bytes: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_bytes: usize = 4 * 3 * @sizeOf(i32);

        var mtp_lm = w.lm_head;
        mtp_lm.rows = @intCast(self.mtp_lm_vocab);

        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        const tok_ptr: [*]const i32 = if (step_idx == 0) self.mtp_tok_dev.? else (self.tok_out_dev + (step_idx - 1));
        const src_hc: [*]const f32 = if (step_idx == 0) self.mtp_last_hc.? else self.mtp_draft_hc.?;
        cuda.q4_mtp_fuse_inputs(
            w.embed_dev.?,
            tok_ptr,
            src_hc,
            w.mtp.pre_fc_norm_embed.?,
            w.mtp.pre_fc_norm_hidden.?,
            &w.mtp.fc_embed,
            &w.mtp.fc_hidden,
            @ptrCast(ab.ple_scratch),
            null,
            ab.hc_state,
            1,
            self.mtp_global_h_norm,
            s,
        );
        self.forward_mtp_layer(1, self.mtp_pos_dev.?, -1, -1, null, false);
        if (step_idx == 0) {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_k_post0.?), @ptrCast(self.mtp_idx_tail_k.?), tail_k_bytes, s));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_pos_post0.?), @ptrCast(self.mtp_idx_tail_pos.?), tail_p_bytes, s));
        }
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_draft_hc.?), @ptrCast(ab.hc_state), hc_bytes, s));
        cuda.q4_hc_pre_mix(
            &w.mtp.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, null, 1, s,
        );
        if (step_idx == 0 and self.loop_mtp.loaded) {
            cuda.q4_loop4hc_mtp_adapter(&self.loop_mtp.c_weights, ab.x_f16, self.mtp_last_target_x.?, @ptrCast(ab.ple_scratch), s);
        }
        cuda.q4_linear_forward(&mtp_lm, ab.x_f16, self.logits_f32, null, 1, 0, s);
        cuda.q4_sample_logits(self.logits_f32, null, self.tok_out_dev + step_idx, 1, @intCast(self.mtp_lm_vocab), s);
        cuda.q4_advance_pos(self.mtp_pos_dev.?, 1, s);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.mtp_draft_graph[step_idx]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.mtp_draft_graph_exec[step_idx], self.mtp_draft_graph[step_idx].?));
    }

    fn ensure_mtp_refresh_graph(self: *Engine, n_accept: u32) void {
        if (!self.use_graphs or n_accept == 0 or self.mtp_refresh_graph_exec[n_accept] != null) return;
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;

        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        cuda.q4_mtp_fuse_inputs(
            w.embed_dev.?,
            self.mtp_tok_dev.?,
            ab.hc_state,
            w.mtp.pre_fc_norm_embed.?,
            w.mtp.pre_fc_norm_hidden.?,
            &w.mtp.fc_embed,
            &w.mtp.fc_hidden,
            @ptrCast(ab.ple_scratch),
            null,
            ab.hc_state,
            @intCast(n_accept),
            self.mtp_global_h_norm,
            s,
        );
        self.forward_mtp_layer(n_accept, self.mtp_pos_dev.?, -1, -1, null, false);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.mtp_refresh_graph[n_accept]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.mtp_refresh_graph_exec[n_accept], self.mtp_refresh_graph[n_accept].?));
    }

    /// Fused B=2 CUDA Graph: runs deferred refresh (H_prev[0], draft[0]) + new draft (H_prev[1], anchor_tok)
    /// in ONE single MTP layer pass (reads MTP weights & experts ONCE instead of TWICE on 92% of steps!).
    fn ensure_mtp_fused_graph(self: *Engine) void {
        if (!self.use_graphs or self.mtp_fused_graph_exec != null) return;
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);
        const tail_k_bytes: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_bytes: usize = 4 * 3 * @sizeOf(i32);

        var mtp_lm = w.lm_head;
        mtp_lm.rows = @intCast(self.mtp_lm_vocab);

        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.qkv_buf), @ptrCast(self.mtp_draft_hc.?), hc_bytes, s));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.qkv_buf + constants.hc_dim), @ptrCast(self.mtp_last_hc.?), hc_bytes, s));
        cuda.q4_mtp_fuse_inputs(
            w.embed_dev.?,
            self.mtp_tok_dev.?,
            ab.qkv_buf,
            w.mtp.pre_fc_norm_embed.?,
            w.mtp.pre_fc_norm_hidden.?,
            &w.mtp.fc_embed,
            &w.mtp.fc_hidden,
            @ptrCast(ab.ple_scratch),
            null,
            ab.hc_state,
            2,
            self.mtp_global_h_norm,
            s,
        );
        self.forward_mtp_layer(2, self.mtp_pos_dev.?, -1, -1, null, false);
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_k_post0.?), @ptrCast(self.mtp_idx_tail_k.?), tail_k_bytes, s));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_pos_post0.?), @ptrCast(self.mtp_idx_tail_pos.?), tail_p_bytes, s));
        // Only need final_hc + lm_head + sample on row 1 (the new anchor token)!
        cuda.q4_hc_pre_mix(
            &w.mtp.final_hc, ab.hc_state + constants.hc_dim, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, null, 1, s,
        );
        if (self.loop_mtp.loaded) {
            cuda.q4_loop4hc_mtp_adapter(&self.loop_mtp.c_weights, ab.x_f16, self.mtp_last_target_x.?, @ptrCast(ab.ple_scratch), s);
        }
        cuda.q4_linear_forward(&mtp_lm, ab.x_f16, self.logits_f32, null, 1, 0, s);
        cuda.q4_sample_logits(self.logits_f32, null, self.tok_out_dev, 1, @intCast(self.mtp_lm_vocab), s);
        cuda.q4_advance_pos(self.mtp_pos_dev.?, 2, s);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.mtp_fused_graph));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.mtp_fused_graph_exec, self.mtp_fused_graph.?));
    }

    fn flush_mtp_pending_refresh(self: *Engine) void {
        if (!self.mtp_pending_refresh) return;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.hc_state), @ptrCast(self.mtp_draft_hc.?), hc_bytes, s));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(&self.mtp_pending_tok), 4, s));
        if (self.use_graphs) {
            const mp = [2]i32{ @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos) };
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_pos_dev.?), @ptrCast(&mp), 8, s));
            self.ensure_mtp_refresh_graph(1);
            tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.mtp_refresh_graph_exec[1].?, s));
        } else {
            const w = self.weights;
            cuda.q4_mtp_fuse_inputs(
                w.embed_dev.?, self.mtp_tok_dev.?, ab.hc_state,
                w.mtp.pre_fc_norm_embed.?, w.mtp.pre_fc_norm_hidden.?,
                &w.mtp.fc_embed, &w.mtp.fc_hidden,
                @ptrCast(ab.ple_scratch), null, ab.hc_state, 1, self.mtp_global_h_norm, s,
            );
            self.forward_mtp_layer(1, null, @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos), null, false);
        }
        self.mtp_pos += 1;
        self.mtp_rope_pos += 1;
        self.mtp_pending_refresh = false;
    }

    fn mtp_draft_k_tokens(
        self: *Engine,
        anchor_tok: i32,
        out_drafts: []i32,
        stop_token_id: i32,
    ) u32 {
        const s = self.stream.?;
        const k: u32 = @intCast(out_drafts.len);
        if (self.use_cpu_moe and self.weights.mtp_on_host) cuda.q4_cpu_moe_kick();

        // Fused B=2 fast path: combines deferred 1-token refresh + k=1 draft in ONE single graph!
        if (self.mtp_pending_refresh and k == 1 and self.use_graphs) {
            const mp = [2]i32{ @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos) };
            const toks = [2]i32{ self.mtp_pending_tok, anchor_tok };
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_pos_dev.?), @ptrCast(&mp), 8, s));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(&toks), 8, s));
            self.ensure_mtp_fused_graph();
            tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.mtp_fused_graph_exec.?, s));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(out_drafts.ptr), @ptrCast(self.tok_out_dev), 4, s));
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
            self.mtp_pending_refresh = false;
            self.mtp_pos += 1;
            self.mtp_rope_pos += 1;
            return 1;
        }
        if (self.mtp_pending_refresh) {
            self.flush_mtp_pending_refresh();
        }

        const mp = [2]i32{ @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos) };
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_pos_dev.?), @ptrCast(&mp), 8, s));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(&anchor_tok), 4, s));

        if (self.use_graphs) {
            var j: u32 = 0;
            while (j < k) : (j += 1) {
                self.ensure_mtp_draft_graph(j);
                tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.mtp_draft_graph_exec[j].?, s));
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(out_drafts.ptr), @ptrCast(self.tok_out_dev), @as(usize, k) * 4, s));
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
            var valid: u32 = 0;
            while (valid < k) : (valid += 1) {
                const d = out_drafts[valid];
                if (d == stop_token_id or d == constants.eos_token_id or d == constants.im_end_token_id) {
                    valid += 1;
                    break;
                }
            }
            return valid;
        }

        // Non-graph fallback
        const w = self.weights;
        const ab = &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);
        const tail_k_bytes: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_bytes: usize = 4 * 3 * @sizeOf(i32);
        var mtp_lm = w.lm_head;
        mtp_lm.rows = @intCast(self.mtp_lm_vocab);

        var cur_tok = anchor_tok;
        var cur_pos: i32 = @intCast(self.mtp_pos);
        var cur_rope: i32 = @intCast(self.mtp_rope_pos);
        var drafted: u32 = 0;
        while (drafted < k) : (drafted += 1) {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(&cur_tok), 4, s));
            const src_hc: [*]const f32 = if (drafted == 0) self.mtp_last_hc.? else self.mtp_draft_hc.?;
            cuda.q4_mtp_fuse_inputs(
                w.embed_dev.?, self.mtp_tok_dev.?, src_hc,
                w.mtp.pre_fc_norm_embed.?, w.mtp.pre_fc_norm_hidden.?,
                &w.mtp.fc_embed, &w.mtp.fc_hidden,
                @ptrCast(ab.ple_scratch), null, ab.hc_state, 1, self.mtp_global_h_norm, s,
            );
            self.forward_mtp_layer(1, null, cur_pos, cur_rope, null, false);
            if (drafted == 0) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_k_post0.?), @ptrCast(self.mtp_idx_tail_k.?), tail_k_bytes, s));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_pos_post0.?), @ptrCast(self.mtp_idx_tail_pos.?), tail_p_bytes, s));
            }
            if (drafted + 1 < k) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_draft_hc.?), @ptrCast(ab.hc_state), hc_bytes, s));
            }
            cuda.q4_hc_pre_mix(&w.mtp.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16, ab.hc_up_f32, ab.x_f16, null, null, 1, s);
            if (drafted == 0 and self.loop_mtp.loaded) {
                cuda.q4_loop4hc_mtp_adapter(&self.loop_mtp.c_weights, ab.x_f16, self.mtp_last_target_x.?, @ptrCast(ab.ple_scratch), s);
            }
            cuda.q4_linear_forward(&mtp_lm, ab.x_f16, self.logits_f32, null, 1, 0, s);
            cuda.q4_sample_logits(self.logits_f32, null, self.tok_out_dev, 1, @intCast(self.mtp_lm_vocab), s);
            var d_tok: i32 = 0;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&d_tok), @ptrCast(self.tok_out_dev), 4, s));
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
            out_drafts[drafted] = d_tok;
            cur_tok = d_tok;
            cur_pos += 1;
            cur_rope += 1;
            if (d_tok == stop_token_id or d_tok == constants.eos_token_id or d_tok == constants.im_end_token_id) {
                drafted += 1;
                break;
            }
        }
        return drafted;
    }

    /// Single verify layer (zero-copy writes directly into replay buffers + out-of-place parity alt state!).
    fn forward_verify_layer_body_pass(self: *Engine, l: u32, pass: u32, B: u32, pos_host: i32, rope_pos_host: i32) void {
        const w = self.weights;
        const lw = &w.layers[l];
        const s = self.stream;
        const Bi: i32 = @intCast(B);
        const ab = &self.dec_bufs;
        const pdev: ?[*]const i32 = if (pos_host < 0) self.pos_dev else null;

        cuda.q4_hc_pre_mix(
            &lw.attn_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, null, Bi, s,
        );
        if (pass == 0 and self.dflash2.enabled) {
            if (dflash2_mod.tap_idx_of_layer(l)) |tap_idx| {
                cuda.q4_dflash2_capture_tap(ab.x_f16, self.dflash2.verify_tap_f16.?, Bi, 0, 0, @intCast(tap_idx), s);
                if (tap_idx == dflash2_mod.tap_count - 1) {
                    // All 5 taps [20, 24, 28, 32, 36] are ready: overlap DFlash 2 context K/V projections
                    // on df2_stream during Layers 36..39 exposed CPU MoE idle wait!
                    tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_df2_tap_ready.?, s));
                    tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(self.df2_stream, self.ev_df2_tap_ready.?));
                    cuda.q4_linear_forward(&self.dflash2.w.fc, self.dflash2.verify_tap_f16.?, self.dflash2.ctx_f32.?, null, Bi, 0, self.df2_stream);
                    cuda.q4_dflash2_rmsnorm_f32_to_f16(self.dflash2.ctx_f32.?, self.dflash2.w.hidden_norm.?, self.dflash2.ctx_f16.?, Bi, self.df2_stream);
                    for (0..dflash2_mod.num_layers) |dl| {
                        const dlw = &self.dflash2.w.layers[dl];
                        const kv_off: usize = dl * @as(usize, B) * dflash2_mod.kv_dim;
                        cuda.q4_linear_forward_pair(
                            &dlw.k_proj,
                            self.dflash2.kv_tmp_k.? + kv_off,
                            &dlw.v_proj,
                            self.dflash2.kv_tmp_v.? + kv_off,
                            self.dflash2.ctx_f16.?,
                            null,
                            Bi,
                            self.df2_stream,
                        );
                    }
                    tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_df2_kv_ready.?, self.df2_stream));
                }
            }
        }

        const tmeta: ?*const cuda.CTreeMeta = if (B == decode_batch_max) self.tree_meta_dev else null;
        // Alias 2.00 MiB GDN single-fork checkpoint scratch into logits_f32 (7.58 MiB, 100% unused during Layers 0..39 -> 0 VRAM!)
        const fork_ssm_tmp: ?[*]f32 = if (B == decode_batch_max) self.logits_f32 else null;

        if (lw.is_full_attn == 0) {
            const gi = loop4hc_mod.gdn_slot_for(l, pass);
            const qkv_in_buf = self.gdn_replay_qkv_in[gi].?;
            const qkv_conv_buf = self.gdn_replay_qkv_conv[gi].?;
            const gb_buf = self.gdn_replay_gb[gi].?;

            // Zero-copy: write directly into gdn_replay_* buffers!
            cuda.q4_linear_forward_pair(&lw.gdn.in_proj_qkv, qkv_in_buf, &lw.gdn.in_proj_z, ab.z_buf, ab.x_f16, null, Bi, s);
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_a.?, ab.x_f16, ab.ab_buf, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);
            const b_ptr = ab.ab_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_linear_bf16_raw(lw.gdn.in_proj_b.?, ab.x_f16, b_ptr, constants.gdn_num_v_heads, constants.hidden_dim, Bi, 0, s);

            cuda.q4_gdn_conv1d_silu_oop(qkv_in_buf, lw.gdn.conv1d.?, self.cur_gdn_conv(gi), self.alt_gdn_conv(gi), qkv_conv_buf, tmeta, Bi, s);
            const beta_ptr = gb_buf + @as(usize, B) * constants.gdn_num_v_heads;
            cuda.q4_gdn_compute_gates(ab.ab_buf, b_ptr, lw.gdn.a_log.?, lw.gdn.dt_bias.?, gb_buf, beta_ptr, Bi, s);

            cuda.q4_gdn_step_oop(
                qkv_conv_buf, gb_buf, beta_ptr, ab.z_buf, lw.gdn.norm.?,
                self.cur_gdn_ssm(gi), self.alt_gdn_ssm(gi),
                ab.attn_out_f16, ab.gate_buf, tmeta, fork_ssm_tmp, Bi, s,
            );
            cuda.q4_linear_forward(&lw.gdn.out_proj, ab.attn_out_f16, ab.block_out, null, Bi, 0, s);
        } else {
            const qi = loop4hc_mod.qsa_slot_for(l, pass);
            const idx_qk_dst = self.idx_replay_qk[qi].?;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_k_bak[qi].?), @ptrCast(self.idx_tail_k[qi]), 4 * constants.idx_head_dim * @sizeOf(f32), s));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_pos_bak[qi].?), @ptrCast(self.idx_tail_pos[qi]), 4 * 3 * @sizeOf(i32), s));

            cuda.q4_linear_forward_triple(&lw.qsa.q_proj, ab.qkv_buf, &lw.qsa.k_proj, ab.kv_tmp_k, &lw.qsa.v_proj, ab.kv_tmp_v, ab.x_f16, null, Bi, s);
            if (self.lora.loaded) self.lora.apply_qkv(l, ab.x_f16, ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, Bi, s);
            cuda.q4_linear_bf16_raw(lw.qsa.idx_qk_proj.?, ab.x_f16, idx_qk_dst, constants.idx_qk_dim, constants.hidden_dim, Bi, 0, s);

            cuda.q4_qsa_prep_store_kv_tree(
                ab.qkv_buf, ab.kv_tmp_k, ab.kv_tmp_v, lw.qsa.q_norm.?, lw.qsa.k_norm.?,
                ab.z_buf, ab.gate_buf, self.qsa_k[qi], self.qsa_v[qi], self.qsa_ks[qi], self.qsa_vs[qi],
                pdev, pos_host, rope_pos_host, null, tmeta, Bi, @intFromEnum(self.kv_format), s,
            );
            // ab.qkv_buf (256 KiB) is dead after qsa_prep_store_kv -> alias 528B branch K-pool scratch (0 extra VRAM!)
            cuda.q4_qsa_indexer_and_select_tree(
                idx_qk_dst, lw.qsa.idx_q_norm.?, lw.qsa.idx_k_norm.?,
                self.idx_tail_k[qi], self.idx_tail_pos[qi], self.idx_k_pool[qi], self.idx_k_scales[qi],
                ab.idx_scores, ab.topk_blocks, pdev, pos_host, rope_pos_host, null,
                tmeta, @ptrCast(ab.qkv_buf), Bi, @intCast(self.max_blocks), s,
            );
            cuda.q4_qsa_attention_tree(
                ab.z_buf, ab.gate_buf, self.qsa_k[qi], self.qsa_v[qi], self.qsa_ks[qi], self.qsa_vs[qi],
                ab.topk_blocks, pdev, pos_host, tmeta, Bi, @intFromEnum(self.kv_format),
                ab.attn_out_f16, ab.qkv_conv, s,
            );
            cuda.q4_linear_forward(&lw.qsa.o_proj, ab.attn_out_f16, ab.block_out, null, Bi, 0, s);
            if (self.lora.loaded) self.lora.apply_o(l, ab.attn_out_f16, ab.block_out, Bi, s);
        }

        cuda.q4_hc_post_combine(ab.hc_state, ab.block_out, ab.inj_f32, Bi, s);
        cuda.q4_hc_pre_mix(
            &lw.mlp_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, ab.inj_f32, null, Bi, s,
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
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, null, Bi, s,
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
                ab.x_f16, ab.moe_act_f32, ab.moe_act_f16, ab.block_out, null, Bi, s,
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

    fn ensure_verify_graphs(self: *Engine, B: u32, parity: u1) void {
        if (!self.use_graphs or self.verify_graph_pre_exec[B][parity] != null) return;
        const w = self.weights;
        const s = self.stream.?;
        const Bi: i32 = @intCast(B);
        const ab = &self.dec_bufs;
        const saved_p = self.state_parity;
        self.state_parity = parity;
        defer self.state_parity = saved_p;

        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
        // Pre-graph: Embed + Layer 0 (overlaps async NVMe PLE prefetch!)
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        cuda.q4_embed_init_hc(w.embed_dev.?, self.tok_in_dev, ab.hc_state, Bi, s);
        self.forward_verify_layer_body_pass(0, 0, B, -1, -1);
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.verify_graph_pre[B][parity]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.verify_graph_pre_exec[B][parity], self.verify_graph_pre[B][parity].?));

        // Post-graph: Layer 1 PLE (oop, tree-aware!) + Layers 1..39 (with Loop4-HC core loop if enabled!) + final HC + lm_head
        tiger.assert_cuda(cuda.q4_cuda_graph_begin_capture(s));
        if (w.ple_enabled) {
            const ple_tmeta: ?*const cuda.CTreeMeta = if (B == decode_batch_max) self.tree_meta_dev else null;
            cuda.q4_ple_layer_forward_oop(
                &w.ple_layer, self.ple_dev_f16.?, ab.hc_state,
                self.cur_ple_conv(), self.alt_ple_conv(), self.ple_replay_ng.?,
                ple_tmeta, ab.ple_scratch, Bi, s,
            );
        }
        if (!self.loop_w.enabled) {
            var l: u32 = 1;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, -1, -1);
            }
        } else {
            var l: u32 = 1;
            while (l < loop4hc_mod.core_start) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, -1, -1);
            }
            self.run_core_loop_decode_graph(B, true);
            l = loop4hc_mod.core_end;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, -1, -1);
            }
        }
        cuda.q4_hc_pre_mix(
            &w.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, null, Bi, s,
        );
        cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, null, Bi, 0, s);
        // Capture greedy argmax (with seen_bits when presence_penalty active!) inside verify_graph_post
        cuda.q4_sample_logits(self.logits_f32, self.verify_sample_cfg_dev, self.tok_out_dev, Bi, constants.vocab_size, s);
        if (self.dflash2.enabled) {
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(s, self.ev_df2_kv_ready.?));
        }
        tiger.assert_cuda(cuda.q4_cuda_graph_end_capture(s, &self.verify_graph_post[B][parity]));
        tiger.assert_cuda(cuda.q4_cuda_graph_instantiate(&self.verify_graph_post_exec[B][parity], self.verify_graph_post[B][parity].?));
    }

    /// Out-of-place verify forward pass for B=2..8 tokens (split CUDA Graphs when use_graphs == true!).
    /// Supports both straight chains (`!tree_meta.is_forked()`) and fixed-budget B=8 1-fork diffusion trees
    /// in the EXACT SAME captured CUDA Graphs (0 extra graphs, 0 extra VRAM, 0.00 ms straight-chain overhead!).
    fn forward_pass_step_verify(
        self: *Engine,
        tokens: []const i32,
        pos_host: i32,
        rope_pos_host: i32,
        tree_meta: *const cuda.CTreeMeta,
    ) void {
        const B: u32 = @intCast(tokens.len);
        const Bi: i32 = @intCast(B);
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const pio = self.pinned_io.?;
        const is_forked_b8 = (B == decode_batch_max) and tree_meta.is_forked();

        self.wait_pending_commit();
        @memcpy(pio.tok_in[0..tokens.len], tokens);
        if (B == decode_batch_max and (is_forked_b8 or !self.tree_meta_is_straight)) {
            pio.tree_meta = tree_meta.*;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tree_meta_dev), @ptrCast(&pio.tree_meta), @sizeOf(cuda.CTreeMeta), s));
            self.tree_meta_is_straight = !is_forked_b8;
        }

        // Only capture CUDA Graphs for the active steady-state verify widths (avoids OOM from capturing
        // 14+ rare tail widths on 8 GB GPUs! Rare 1-shot tail/EOS widths run eager cleanly).
        const df2_mid_b: u32 = if (self.dflash2_cfg.adaptive_k and self.dflash2_cfg.max_draft_k > 4) 5 else 0;
        const graph_ok_b: bool = if (self.dflash2.enabled)
            (B == 3 or B == df2_mid_b or B == self.dflash2_cfg.max_draft_k + 1)
        else
            (B == 2 or B == self.mtp_draft_k + 1 or !self.use_lookup);
        if (self.use_graphs and graph_ok_b) {
            self.ensure_verify_graphs(B, self.state_parity);
            if (self.use_cpu_moe) cuda.q4_cpu_moe_kick();
            if (w.ple_enabled) {
                if (is_forked_b8) {
                    const trunk_cnt: i32 = tree_meta.trunk_len + 1;
                    cuda.qwen4_ple_prefetch_start(tokens.ptr, trunk_cnt, &self.ple_prev_ctx, 0, self.ple_host_f16.?);
                } else {
                    cuda.qwen4_ple_prefetch_start(tokens.ptr, Bi, &self.ple_prev_ctx, 0, self.ple_host_f16.?);
                }
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tok_in_dev), @ptrCast(&pio.tok_in), tokens.len * 4, s));
            tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.verify_graph_pre_exec[B][self.state_parity].?, s));
            if (w.ple_enabled) {
                cuda.qwen4_ple_prefetch_wait();
                if (is_forked_b8) {
                    const b0: usize = @intCast(tree_meta.trunk_len + 1);
                    var br_prev = dflash2_mod.branch_ple_prev_ctx(self.ple_prev_ctx, tokens, @intCast(tree_meta.fork_pos));
                    cuda.qwen4_ple_gather_f16(
                        tokens[b0..].ptr,
                        @intCast(B - @as(u32, @intCast(b0))),
                        &br_prev,
                        0,
                        self.ple_host_f16.? + b0 * constants.ple_embed_dim,
                    );
                }
            }
            tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.verify_graph_post_exec[B][self.state_parity].?, s));
            return;
        }

        if (self.use_cpu_moe) cuda.q4_cpu_moe_kick();
        if (w.ple_enabled) {
            if (is_forked_b8) {
                const trunk_cnt: i32 = tree_meta.trunk_len + 1;
                cuda.qwen4_ple_prefetch_start(tokens.ptr, trunk_cnt, &self.ple_prev_ctx, 0, self.ple_host_f16.?);
            } else {
                cuda.qwen4_ple_prefetch_start(tokens.ptr, Bi, &self.ple_prev_ctx, 0, self.ple_host_f16.?);
            }
        }
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tok_in_dev), @ptrCast(&pio.tok_in), tokens.len * 4, s));
        cuda.q4_embed_init_hc(w.embed_dev.?, self.tok_in_dev, ab.hc_state, Bi, s);
        self.forward_verify_layer_body_pass(0, 0, B, pos_host, rope_pos_host);
        if (w.ple_enabled) {
            cuda.qwen4_ple_prefetch_wait();
            if (is_forked_b8) {
                const b0: usize = @intCast(tree_meta.trunk_len + 1);
                var br_prev = dflash2_mod.branch_ple_prev_ctx(self.ple_prev_ctx, tokens, @intCast(tree_meta.fork_pos));
                cuda.qwen4_ple_gather_f16(
                    tokens[b0..].ptr,
                    @intCast(B - @as(u32, @intCast(b0))),
                    &br_prev,
                    0,
                    self.ple_host_f16.? + b0 * constants.ple_embed_dim,
                );
            }
            const ple_tmeta: ?*const cuda.CTreeMeta = if (B == decode_batch_max) self.tree_meta_dev else null;
            cuda.q4_ple_layer_forward_oop(
                &w.ple_layer, self.ple_dev_f16.?, ab.hc_state,
                self.cur_ple_conv(), self.alt_ple_conv(), self.ple_replay_ng.?,
                ple_tmeta, ab.ple_scratch, Bi, s,
            );
        }
        if (!self.loop_w.enabled) {
            var l: u32 = 1;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, pos_host, rope_pos_host);
            }
        } else {
            var l: u32 = 1;
            while (l < loop4hc_mod.core_start) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, pos_host, rope_pos_host);
            }
            // Non-graph verify loop: sync pos_dev so run_core_loop_decode_graph uses exact pos_host
            const vp = [2]i32{ pos_host, rope_pos_host };
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.pos_dev), @ptrCast(&vp), 8, s));
            self.run_core_loop_decode_graph(B, true);
            l = loop4hc_mod.core_end;
            while (l < constants.layer_count) : (l += 1) {
                self.forward_verify_layer_body_pass(l, 0, B, pos_host, rope_pos_host);
            }
        }
        cuda.q4_hc_pre_mix(
            &w.final_hc, ab.hc_state, ab.h_norm_f16, ab.hc_mid_f32, ab.hc_mid_f16,
            ab.hc_up_f32, ab.x_f16, null, null, Bi, s,
        );
        cuda.q4_linear_forward(&w.lm_head, ab.x_f16, self.logits_f32, null, Bi, 0, s);
        if (self.use_graphs) {
            cuda.q4_sample_logits(self.logits_f32, self.verify_sample_cfg_dev, self.tok_out_dev, Bi, constants.vocab_size, s);
        }
        if (self.dflash2.enabled) {
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(s, self.ev_df2_kv_ready.?));
        }
    }

    fn commit_verify_state(
        self: *Engine,
        n_commit: u32,
        B: u32,
        pre_seq_pos: i32,
        pre_rope_pos: i32,
        committed_tokens: []const i32,
        accepted_branch: bool,
        fork_pos: i32,
        b0: i32,
        branch_accept: u32,
        commit_stream: ?*anyopaque,
    ) void {
        const w = self.weights;
        const s = commit_stream;

        for (committed_tokens) |t| {
            self.ple_prev_ctx[0] = self.ple_prev_ctx[1];
            self.ple_prev_ctx[1] = t;
        }

        if (accepted_branch) {
            const n_prefix: i32 = fork_pos + 1;
            const mb_i: i32 = @intCast(branch_accept);
            if (b0 + mb_i == @as(i32, @intCast(B))) {
                // Full alternate branch accepted (ended at slot B-1): alt GDN SSM/conv & PLE conv already hold exact state!
                self.state_parity ^= 1;
            } else {
                var gi: u32 = 0;
                while (gi < self.n_gdn_slots) : (gi += 1) {
                    cuda.q4_gdn_conv1d_advance_tree(self.gdn_replay_qkv_in[gi].?, self.cur_gdn_conv(gi), n_prefix, b0, mb_i, s);
                    const g_ptr = self.gdn_replay_gb[gi].?;
                    const beta_ptr = g_ptr + @as(usize, B) * constants.gdn_num_v_heads;
                    cuda.q4_gdn_ssm_replay_tree(self.gdn_replay_qkv_conv[gi].?, g_ptr, beta_ptr, self.cur_gdn_ssm(gi), n_prefix, b0, mb_i, s);
                }
                if (w.ple_enabled) {
                    cuda.q4_ple_conv_advance_tree(self.ple_replay_ng.?, self.cur_ple_conv(), n_prefix, b0, mb_i, s);
                }
            }
            var qi: u32 = 0;
            while (qi < self.n_qsa_slots) : (qi += 1) {
                const l = loop4hc_mod.layer_of_qsa_slot(qi);
                cuda.q4_qsa_compact_branch_kv(
                    self.qsa_k[qi], self.qsa_v[qi], self.qsa_ks[qi], self.qsa_vs[qi],
                    pre_seq_pos, fork_pos, b0, mb_i, @intFromEnum(self.kv_format), s,
                );
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_k[qi]), @ptrCast(self.idx_tail_k_bak[qi].?), 4 * constants.idx_head_dim * @sizeOf(f32), s));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_pos[qi]), @ptrCast(self.idx_tail_pos_bak[qi].?), 4 * 3 * @sizeOf(i32), s));
                cuda.q4_qsa_indexer_update_kpool_tree(
                    self.idx_replay_qk[qi].?,
                    w.layers[l].qsa.idx_k_norm.?,
                    self.idx_tail_k[qi],
                    self.idx_tail_pos[qi],
                    self.idx_k_pool[qi],
                    self.idx_k_scales[qi],
                    pre_seq_pos,
                    pre_rope_pos,
                    n_prefix,
                    b0,
                    mb_i,
                    @intCast(self.max_blocks),
                    s,
                );
            }
            return;
        }

        if (n_commit == B) {
            // Full accept (straight chain): 0.00 ms parity flip! Zero bytes copied!
            self.state_parity ^= 1;
        } else {
            // Partial accept (1 <= n_commit < B): exact replay from untouched cur parity states!
            const nc: i32 = @intCast(n_commit);
            var gi: u32 = 0;
            while (gi < self.n_gdn_slots) : (gi += 1) {
                cuda.q4_gdn_conv1d_advance(self.gdn_replay_qkv_in[gi].?, self.cur_gdn_conv(gi), nc, s);
                const g_ptr = self.gdn_replay_gb[gi].?;
                const beta_ptr = g_ptr + @as(usize, B) * constants.gdn_num_v_heads;
                cuda.q4_gdn_ssm_replay(self.gdn_replay_qkv_conv[gi].?, g_ptr, beta_ptr, self.cur_gdn_ssm(gi), nc, s);
            }
            if (w.ple_enabled) {
                cuda.q4_ple_conv_advance(self.ple_replay_ng.?, self.cur_ple_conv(), nc, s);
            }
            var qi: u32 = 0;
            while (qi < self.n_qsa_slots) : (qi += 1) {
                const l = loop4hc_mod.layer_of_qsa_slot(qi);
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_k[qi]), @ptrCast(self.idx_tail_k_bak[qi].?), 4 * constants.idx_head_dim * @sizeOf(f32), s));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.idx_tail_pos[qi]), @ptrCast(self.idx_tail_pos_bak[qi].?), 4 * 3 * @sizeOf(i32), s));
                cuda.q4_qsa_indexer_update_kpool_only(
                    self.idx_replay_qk[qi].?,
                    w.layers[l].qsa.idx_k_norm.?,
                    self.idx_tail_k[qi],
                    self.idx_tail_pos[qi],
                    self.idx_k_pool[qi],
                    self.idx_k_scales[qi],
                    pre_seq_pos,
                    pre_rope_pos,
                    nc,
                    @intCast(self.max_blocks),
                    s,
                );
            }
        }
    }

    fn sync_mtp_after_verify(
        self: *Engine,
        used_mtp: bool,
        verify_toks: []const i32,
        n_accept: u32,
    ) void {
        const w = self.weights;
        const s = self.stream.?;
        const ab = &self.dec_bufs;
        const hc_bytes: usize = constants.hc_dim * @sizeOf(f32);
        const tail_k_bytes: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_bytes: usize = 4 * 3 * @sizeOf(i32);
        const n_commit: u32 = n_accept + 1;

        // Save target H[n_accept] (and target_x[n_accept] for Loop4-HC MTP adapter) BEFORE forward_mtp_layer overwrites dec_bufs!
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(
            @ptrCast(self.mtp_tmp_hc.?),
            @ptrCast(ab.hc_state + @as(usize, n_accept) * constants.hc_dim),
            hc_bytes,
            s,
        ));
        if (self.mtp_tmp_target_x) |ttx| {
            const x_bytes: usize = constants.hidden_dim * 2;
            const src_x: [*]const u8 = @ptrCast(ab.x_f16);
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(ttx, @ptrCast(src_x + @as(usize, n_accept) * x_bytes), x_bytes, s));
        }

        if (used_mtp) {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_k.?), @ptrCast(self.mtp_idx_tail_k_post0.?), tail_k_bytes, s));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_idx_tail_pos.?), @ptrCast(self.mtp_idx_tail_pos_post0.?), tail_p_bytes, s));
            // Fast path: defer 1-token refresh so next step's k=1 draft fuses both into ONE B=2 MTP pass!
            if (n_accept == 1 and self.mtp_draft_k == 1 and self.use_graphs) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_draft_hc.?), @ptrCast(ab.hc_state), hc_bytes, s));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_last_hc.?), @ptrCast(self.mtp_tmp_hc.?), hc_bytes, s));
                if (self.mtp_last_target_x) |ltx| {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(ltx, self.mtp_tmp_target_x.?, constants.hidden_dim * 2, s));
                }
                self.mtp_pending_refresh = true;
                self.mtp_pending_tok = verify_toks[1];
                self.mtp_pos += 1;
                self.mtp_rope_pos += 1;
                return;
            }
            if (n_accept > 0) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(verify_toks[1..].ptr), @as(usize, n_accept) * 4, s));
                if (self.use_graphs) {
                    const mp = [2]i32{ @intCast(self.mtp_pos + 1), @intCast(self.mtp_rope_pos + 1) };
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_pos_dev.?), @ptrCast(&mp), 8, s));
                    self.ensure_mtp_refresh_graph(n_accept);
                    tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.mtp_refresh_graph_exec[n_accept].?, s));
                } else {
                    cuda.q4_mtp_fuse_inputs(
                        w.embed_dev.?, self.mtp_tok_dev.?, ab.hc_state,
                        w.mtp.pre_fc_norm_embed.?, w.mtp.pre_fc_norm_hidden.?,
                        &w.mtp.fc_embed, &w.mtp.fc_hidden,
                        @ptrCast(ab.ple_scratch), null, ab.hc_state, @intCast(n_accept), self.mtp_global_h_norm, s,
                    );
                    self.forward_mtp_layer(n_accept, null, @intCast(self.mtp_pos + 1), @intCast(self.mtp_rope_pos + 1), null, false);
                }
            }
        } else {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.qkv_buf), @ptrCast(self.mtp_last_hc.?), hc_bytes, s));
            if (n_accept > 0) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(ab.qkv_buf + constants.hc_dim), @ptrCast(ab.hc_state), @as(usize, n_accept) * hc_bytes, s));
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mtp_tok_dev.?), @ptrCast(verify_toks.ptr), @as(usize, n_commit) * 4, s));
            cuda.q4_mtp_fuse_inputs(
                w.embed_dev.?, self.mtp_tok_dev.?, ab.qkv_buf,
                w.mtp.pre_fc_norm_embed.?, w.mtp.pre_fc_norm_hidden.?,
                &w.mtp.fc_embed, &w.mtp.fc_hidden,
                @ptrCast(ab.ple_scratch), null, ab.hc_state, @intCast(n_commit), self.mtp_global_h_norm, s,
            );
            self.forward_mtp_layer(n_commit, null, @intCast(self.mtp_pos), @intCast(self.mtp_rope_pos), null, false);
        }

        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(@ptrCast(self.mtp_last_hc.?), @ptrCast(self.mtp_tmp_hc.?), hc_bytes, s));
        if (self.mtp_last_target_x) |ltx| {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2d_async(ltx, self.mtp_tmp_target_x.?, constants.hidden_dim * 2, s));
        }
        self.mtp_pos += n_commit;
        self.mtp_rope_pos += n_commit;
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

    pub fn configure_prefix_store(self: *Engine, model_dir: []const u8, ram_mb: usize, cache_dir: []const u8) void {
        self.prefix_store.deinit();
        var fp = tiger.hash_bytes_u64(model_dir);
        fp = tiger.hash_update_u64(fp, @intFromEnum(self.weights.mode));
        fp = tiger.hash_update_u64(fp, @intFromEnum(self.kv_format));
        fp = tiger.hash_update_u64(fp, @intFromBool(self.weights.mtp.loaded != 0));
        fp = tiger.hash_update_u64(fp, @intFromBool(self.weights.ple_enabled));
        if (self.loop_w.enabled) {
            fp = tiger.hash_update_u64(fp, self.loop_w.num_passes);
            fp = tiger.hash_update_u64(fp, @intFromBool(self.loop_w.prompt_split));
            fp = tiger.hash_update_u64(fp, @as(u32, @bitCast(self.loop_w.cd_omega)));
            fp = tiger.hash_update_u64(fp, self.loop_w.ckpt_hash);
        }
        if (self.dflash2.enabled) {
            fp = tiger.hash_update_u64(fp, 0xDF200001);
            fp = tiger.hash_update_u64(fp, @intFromEnum(self.dflash2.mode));
            fp = tiger.hash_update_u64(fp, self.dflash2.ckpt_hash);
        }
        if (self.lora.loaded) {
            fp = tiger.hash_update_u64(fp, 0x4C4F5241);
            fp = tiger.hash_update_u64(fp, self.lora.ckpt_hash);
            fp = tiger.hash_update_u64(fp, @as(u32, @bitCast(self.lora.scale)));
        }
        self.prefix_store.init(fp, ram_mb, cache_dir);
    }

    fn kv_slice_bytes(self: *const Engine, n_tok: u32) struct { kv_b: usize, sc_b: usize } {
        const n: usize = n_tok;
        return switch (self.kv_format) {
            .bf16 => .{ .kv_b = n * constants.qsa_kv_dim * 2, .sc_b = 0 },
            .fp8 => .{ .kv_b = n * constants.qsa_kv_dim, .sc_b = n * constants.qsa_num_kv_heads * 2 },
            .q4 => .{ .kv_b = n * (constants.qsa_kv_dim / 2), .sc_b = n * constants.kv_q4_scales_per_tok * 2 },
        };
    }

    fn snapshot_payload_bytes(self: *const Engine, seq_pos: u32, mtp_pos: u32) usize {
        const gdn_ssm_b: usize = 32 * 128 * 128 * @sizeOf(f32);
        const gdn_conv_b: usize = constants.gdn_conv_state_len * constants.gdn_conv_dim * @sizeOf(f32);
        const ple_conv_b: usize = constants.ple_conv_state_len * constants.hc_dim * @sizeOf(f32);
        const tail_k_b: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_b: usize = 4 * 3 * @sizeOf(i32);

        const qsa_kv = self.kv_slice_bytes(seq_pos);
        const n_blks: usize = seq_pos / constants.idx_compress_ratio;
        const per_qsa = 2 * qsa_kv.kv_b + 2 * qsa_kv.sc_b + tail_k_b + tail_p_b + n_blks * (constants.idx_head_dim + @sizeOf(f32));

        var total: usize = @as(usize, self.n_gdn_slots) * (gdn_ssm_b + gdn_conv_b) + ple_conv_b + @as(usize, self.n_qsa_slots) * per_qsa;
        if (self.weights.mtp.loaded != 0) {
            const mtp_kv = self.kv_slice_bytes(mtp_pos);
            const mtp_blks: usize = mtp_pos / constants.idx_compress_ratio;
            total += constants.hc_dim * @sizeOf(f32); // mtp_last_hc
            if (self.mtp_last_target_x != null) {
                total += constants.hidden_dim * 2; // mtp_last_target_x (FP16)
            }
            total += 2 * mtp_kv.kv_b + 2 * mtp_kv.sc_b + tail_k_b + tail_p_b + mtp_blks * (constants.idx_head_dim + @sizeOf(f32));
        }
        if (self.dflash2.enabled) {
            total += @intCast(dflash2_mod.kv_ring_total_bytes());
        }
        return total;
    }

    const prefix_bounce_half_bytes: usize = 8 * 1024 * 1024;

    fn ensure_prefix_bounce(self: *Engine) bool {
        if (self.prefix_bounce != null) return true;
        if (self.copy_stream == null) return false;
        var hp: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&hp, 2 * prefix_bounce_half_bytes, 0) != 0 or hp == null) {
            return false;
        }
        self.prefix_bounce = @ptrCast(hp.?);
        if (self.ev_prefix_bounce[0] == null) tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_prefix_bounce[0]));
        if (self.ev_prefix_bounce[1] == null) tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_prefix_bounce[1]));
        if (self.ev_prefix_fence == null) tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_prefix_fence));
        return true;
    }

    fn wait_event_host(ev: *anyopaque) void {
        while (true) {
            const rc = cuda.q4_cuda_event_query(ev);
            if (rc == 0) return;
            tiger.assert_cuda(if (rc == 600) 0 else rc); // 600 == cudaErrorNotReady
            std.atomic.spinLoopHint();
        }
    }

    const D2HBouncer = struct {
        dst_buf: []u8,
        bounce: [2][*]u8,
        ev: [2]*anyopaque,
        stream: ?*anyopaque,
        half: usize,
        cur: usize = 0,
        cur_used: usize = 0,
        cur_dst_off: usize = 0,
        total_off: usize = 0,
        inflight_len: [2]usize = .{ 0, 0 },
        inflight_dst_off: [2]usize = .{ 0, 0 },

        fn drain_slot(self: *D2HBouncer, slot: usize) void {
            const len = self.inflight_len[slot];
            if (len == 0) return;
            wait_event_host(self.ev[slot]);
            @memcpy(self.dst_buf[self.inflight_dst_off[slot]..][0..len], self.bounce[slot][0..len]);
            self.inflight_len[slot] = 0;
        }

        fn flush_cur(self: *D2HBouncer) void {
            if (self.cur_used == 0) return;
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev[self.cur], self.stream));
            self.inflight_len[self.cur] = self.cur_used;
            self.inflight_dst_off[self.cur] = self.cur_dst_off;
            self.cur = 1 - self.cur;
            self.cur_used = 0;
            self.cur_dst_off = self.total_off;
            if (self.inflight_len[self.cur] > 0) self.drain_slot(self.cur);
        }

        fn push(self: *D2HBouncer, src_dev: *const anyopaque, nbytes: usize) void {
            if (nbytes == 0) return;
            const src_u8: [*]const u8 = @ptrCast(src_dev);
            var src_off: usize = 0;
            var rem: usize = nbytes;
            while (rem > 0) {
                if (self.cur_used == self.half) self.flush_cur();
                const take = @min(rem, self.half - self.cur_used);
                tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(
                    @ptrCast(self.bounce[self.cur] + self.cur_used),
                    @ptrCast(src_u8 + src_off),
                    take,
                    self.stream,
                ));
                self.cur_used += take;
                src_off += take;
                self.total_off += take;
                rem -= take;
            }
        }

        fn finish(self: *D2HBouncer) usize {
            self.flush_cur();
            self.drain_slot(self.cur);
            self.drain_slot(1 - self.cur);
            return self.total_off;
        }
    };

    const H2DBouncer = struct {
        src_buf: []const u8,
        bounce: [2][*]u8,
        ev: [2]*anyopaque,
        stream: ?*anyopaque,
        half: usize,
        cur: usize = 0,
        cur_used: usize = 0,
        total_off: usize = 0,
        inflight: [2]bool = .{ false, false },

        fn flush_cur(self: *H2DBouncer) void {
            if (self.cur_used == 0) return;
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev[self.cur], self.stream));
            self.inflight[self.cur] = true;
            self.cur = 1 - self.cur;
            self.cur_used = 0;
            if (self.inflight[self.cur]) {
                wait_event_host(self.ev[self.cur]);
                self.inflight[self.cur] = false;
            }
        }

        fn push(self: *H2DBouncer, dst_dev: *anyopaque, nbytes: usize) void {
            if (nbytes == 0) return;
            const dst_u8: [*]u8 = @ptrCast(dst_dev);
            var dst_off: usize = 0;
            var rem: usize = nbytes;
            while (rem > 0) {
                if (self.cur_used == self.half) self.flush_cur();
                const take = @min(rem, self.half - self.cur_used);
                @memcpy(self.bounce[self.cur][self.cur_used..][0..take], self.src_buf[self.total_off..][0..take]);
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                    @ptrCast(dst_u8 + dst_off),
                    @ptrCast(self.bounce[self.cur] + self.cur_used),
                    take,
                    self.stream,
                ));
                self.cur_used += take;
                dst_off += take;
                self.total_off += take;
                rem -= take;
            }
        }

        fn finish(self: *H2DBouncer, compute_stream: ?*anyopaque, ev_done: *anyopaque) usize {
            tiger.assert_cuda(cuda.q4_cuda_event_record(ev_done, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(compute_stream, ev_done));
            return self.total_off;
        }
    };

    fn save_prefix_snapshot(
        self: *Engine,
        tokens: []const i32,
        images: []const vision_mod.ImageRef,
        rope_pos: u32,
    ) void {
        if (!self.prefix_store.enabled or tokens.len < 256) return;
        if (self.prefix_store.has_exact_prefix(tokens, images)) return;

        self.wait_pending_commit();
        const seq_pos: u32 = @intCast(tokens.len);
        const mtp_pos: u32 = self.mtp_pos;
        const total = self.snapshot_payload_bytes(seq_pos, mtp_pos);
        if (total > self.prefix_store.ram_budget_bytes and !self.prefix_store.disk_enabled) return;

        const buf = prefix_store_mod.alloc_host_uninit(u8, total);
        const use_bounce = self.ensure_prefix_bounce();
        var off: usize = 0;

        if (use_bounce) {
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_prefix_fence.?, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(self.copy_stream, self.ev_prefix_fence.?));
        } else {
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
        }

        var bouncer: D2HBouncer = if (use_bounce) .{
            .dst_buf = buf,
            .bounce = .{ self.prefix_bounce.?, self.prefix_bounce.? + prefix_bounce_half_bytes },
            .ev = .{ self.ev_prefix_bounce[0].?, self.ev_prefix_bounce[1].? },
            .stream = self.copy_stream,
            .half = prefix_bounce_half_bytes,
        } else undefined;

        const copy_d2h = struct {
            fn go(use_b: bool, bnc: *D2HBouncer, dst_buf: []u8, pos: *usize, src_dev: *const anyopaque, nbytes: usize) void {
                if (nbytes == 0) return;
                if (use_b) {
                    bnc.push(src_dev, nbytes);
                } else {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(dst_buf[pos.*..].ptr), src_dev, nbytes));
                    pos.* += nbytes;
                }
            }
        }.go;

        const gdn_ssm_b: usize = 32 * 128 * 128 * @sizeOf(f32);
        const gdn_conv_b: usize = constants.gdn_conv_state_len * constants.gdn_conv_dim * @sizeOf(f32);
        var gi: u32 = 0;
        while (gi < self.n_gdn_slots) : (gi += 1) {
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.cur_gdn_ssm(gi)), gdn_ssm_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.cur_gdn_conv(gi)), gdn_conv_b);
        }
        copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.cur_ple_conv()), constants.ple_conv_state_len * constants.hc_dim * @sizeOf(f32));

        const qsa_kv = self.kv_slice_bytes(seq_pos);
        const n_blks: usize = seq_pos / constants.idx_compress_ratio;
        const tail_k_b: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_b: usize = 4 * 3 * @sizeOf(i32);
        var qi: u32 = 0;
        while (qi < self.n_qsa_slots) : (qi += 1) {
            copy_d2h(use_bounce, &bouncer, buf, &off, self.qsa_k[qi], qsa_kv.kv_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, self.qsa_v[qi], qsa_kv.kv_b);
            if (qsa_kv.sc_b > 0) {
                copy_d2h(use_bounce, &bouncer, buf, &off, self.qsa_ks[qi].?, qsa_kv.sc_b);
                copy_d2h(use_bounce, &bouncer, buf, &off, self.qsa_vs[qi].?, qsa_kv.sc_b);
            }
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.idx_tail_k[qi]), tail_k_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.idx_tail_pos[qi]), tail_p_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, self.idx_k_pool[qi], n_blks * constants.idx_head_dim);
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.idx_k_scales[qi]), n_blks * @sizeOf(f32));
        }

        if (self.weights.mtp.loaded != 0) {
            const mtp_kv = self.kv_slice_bytes(mtp_pos);
            const mtp_blks: usize = mtp_pos / constants.idx_compress_ratio;
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.mtp_last_hc.?), constants.hc_dim * @sizeOf(f32));
            if (self.mtp_last_target_x) |ltx| {
                copy_d2h(use_bounce, &bouncer, buf, &off, ltx, constants.hidden_dim * 2);
            }
            copy_d2h(use_bounce, &bouncer, buf, &off, self.mtp_k.?, mtp_kv.kv_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, self.mtp_v.?, mtp_kv.kv_b);
            if (mtp_kv.sc_b > 0) {
                copy_d2h(use_bounce, &bouncer, buf, &off, self.mtp_ks.?, mtp_kv.sc_b);
                copy_d2h(use_bounce, &bouncer, buf, &off, self.mtp_vs.?, mtp_kv.sc_b);
            }
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.mtp_idx_tail_k.?), tail_k_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.mtp_idx_tail_pos.?), tail_p_b);
            copy_d2h(use_bounce, &bouncer, buf, &off, self.mtp_idx_k_pool.?, mtp_blks * constants.idx_head_dim);
            copy_d2h(use_bounce, &bouncer, buf, &off, @ptrCast(self.mtp_idx_k_scales.?), mtp_blks * @sizeOf(f32));
        }
        if (self.dflash2.enabled) {
            if (use_bounce) {
                const lb: usize = @intCast(dflash2_mod.kv_ring_layer_bytes());
                for (0..dflash2_mod.num_layers) |dl| {
                    bouncer.push(self.dflash2.k_ring[dl].?, lb);
                    bouncer.push(self.dflash2.v_ring[dl].?, lb);
                }
            } else {
                const ring_b: usize = @intCast(dflash2_mod.kv_ring_total_bytes());
                self.dflash2.save_kv_ring(buf[off .. off + ring_b]);
                off += ring_b;
            }
        }
        if (use_bounce) {
            off = bouncer.finish();
        }
        tiger.assert(off == total);

        var simgs: [vision_mod.images_per_request_max]vision_mod.SessionImage = @splat(.{});
        var scnt: usize = 0;
        for (images) |img| {
            if (img.start + img.tokens <= seq_pos and scnt < simgs.len) {
                simgs[scnt] = .{ .start = img.start, .tokens = img.tokens, .mw = img.mw, .mh = img.mh, .hash = img.hash };
                scnt += 1;
            }
        }
        self.prefix_store.save_slot(tokens, simgs[0..scnt], rope_pos, mtp_pos, self.mtp_rope_pos, self.ple_prev_ctx, buf);
    }

    fn restore_prefix_snapshot(self: *Engine, loaded: *const prefix_store_mod.LoadedSlot, prompt_tokens: []const i32) void {
        self.wait_pending_commit();
        const s = self.stream.?;
        const expected = self.snapshot_payload_bytes(loaded.seq_pos, loaded.mtp_pos);
        tiger.assert(loaded.payload.len == expected);

        self.state_parity = 0;
        const buf = loaded.payload;
        const use_bounce = self.ensure_prefix_bounce();
        var off: usize = 0;

        if (use_bounce) {
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_prefix_fence.?, s));
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(self.copy_stream, self.ev_prefix_fence.?));
        }

        var bouncer: H2DBouncer = if (use_bounce) .{
            .src_buf = buf,
            .bounce = .{ self.prefix_bounce.?, self.prefix_bounce.? + prefix_bounce_half_bytes },
            .ev = .{ self.ev_prefix_bounce[0].?, self.ev_prefix_bounce[1].? },
            .stream = self.copy_stream,
            .half = prefix_bounce_half_bytes,
        } else undefined;

        const copy_h2d = struct {
            fn go(use_b: bool, bnc: *H2DBouncer, dst_dev: *anyopaque, src_buf: []const u8, pos: *usize, nbytes: usize, st: ?*anyopaque) void {
                if (nbytes == 0) return;
                if (use_b) {
                    bnc.push(dst_dev, nbytes);
                } else {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(dst_dev, @ptrCast(src_buf[pos.*..].ptr), nbytes, st));
                    pos.* += nbytes;
                }
            }
        }.go;

        const gdn_ssm_b: usize = 32 * 128 * 128 * @sizeOf(f32);
        const gdn_conv_b: usize = constants.gdn_conv_state_len * constants.gdn_conv_dim * @sizeOf(f32);
        var gi: u32 = 0;
        while (gi < self.n_gdn_slots) : (gi += 1) {
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.gdn_ssm_bufs[0][gi].?), buf, &off, gdn_ssm_b, s);
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.gdn_conv_bufs[0][gi].?), buf, &off, gdn_conv_b, s);
        }
        copy_h2d(use_bounce, &bouncer, @ptrCast(self.ple_conv_bufs[0].?), buf, &off, constants.ple_conv_state_len * constants.hc_dim * @sizeOf(f32), s);

        const qsa_kv = self.kv_slice_bytes(loaded.seq_pos);
        const n_blks: usize = loaded.seq_pos / constants.idx_compress_ratio;
        const tail_k_b: usize = 4 * constants.idx_head_dim * @sizeOf(f32);
        const tail_p_b: usize = 4 * 3 * @sizeOf(i32);
        var qi: u32 = 0;
        while (qi < self.n_qsa_slots) : (qi += 1) {
            copy_h2d(use_bounce, &bouncer, self.qsa_k[qi], buf, &off, qsa_kv.kv_b, s);
            copy_h2d(use_bounce, &bouncer, self.qsa_v[qi], buf, &off, qsa_kv.kv_b, s);
            if (qsa_kv.sc_b > 0) {
                copy_h2d(use_bounce, &bouncer, self.qsa_ks[qi].?, buf, &off, qsa_kv.sc_b, s);
                copy_h2d(use_bounce, &bouncer, self.qsa_vs[qi].?, buf, &off, qsa_kv.sc_b, s);
            }
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.idx_tail_k[qi]), buf, &off, tail_k_b, s);
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.idx_tail_pos[qi]), buf, &off, tail_p_b, s);
            copy_h2d(use_bounce, &bouncer, self.idx_k_pool[qi], buf, &off, n_blks * constants.idx_head_dim, s);
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.idx_k_scales[qi]), buf, &off, n_blks * @sizeOf(f32), s);
        }

        if (self.weights.mtp.loaded != 0) {
            const mtp_kv = self.kv_slice_bytes(loaded.mtp_pos);
            const mtp_blks: usize = loaded.mtp_pos / constants.idx_compress_ratio;
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.mtp_last_hc.?), buf, &off, constants.hc_dim * @sizeOf(f32), s);
            if (self.mtp_last_target_x) |ltx| {
                copy_h2d(use_bounce, &bouncer, ltx, buf, &off, constants.hidden_dim * 2, s);
            }
            copy_h2d(use_bounce, &bouncer, self.mtp_k.?, buf, &off, mtp_kv.kv_b, s);
            copy_h2d(use_bounce, &bouncer, self.mtp_v.?, buf, &off, mtp_kv.kv_b, s);
            if (mtp_kv.sc_b > 0) {
                copy_h2d(use_bounce, &bouncer, self.mtp_ks.?, buf, &off, mtp_kv.sc_b, s);
                copy_h2d(use_bounce, &bouncer, self.mtp_vs.?, buf, &off, mtp_kv.sc_b, s);
            }
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.mtp_idx_tail_k.?), buf, &off, tail_k_b, s);
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.mtp_idx_tail_pos.?), buf, &off, tail_p_b, s);
            copy_h2d(use_bounce, &bouncer, self.mtp_idx_k_pool.?, buf, &off, mtp_blks * constants.idx_head_dim, s);
            copy_h2d(use_bounce, &bouncer, @ptrCast(self.mtp_idx_k_scales.?), buf, &off, mtp_blks * @sizeOf(f32), s);
        }
        if (self.dflash2.enabled) {
            if (use_bounce) {
                const lb: usize = @intCast(dflash2_mod.kv_ring_layer_bytes());
                for (0..dflash2_mod.num_layers) |dl| {
                    bouncer.push(self.dflash2.k_ring[dl].?, lb);
                    bouncer.push(self.dflash2.v_ring[dl].?, lb);
                }
            } else {
                const ring_b: usize = @intCast(dflash2_mod.kv_ring_total_bytes());
                self.dflash2.restore_kv_ring(buf[off .. off + ring_b], s);
                off += ring_b;
            }
        }
        if (use_bounce) {
            off = bouncer.finish(s, self.ev_prefix_fence.?);
        }
        tiger.assert(off == expected);

        self.seq_pos = loaded.seq_pos;
        self.rope_pos = loaded.rope_pos;
        self.mtp_pos = loaded.mtp_pos;
        self.mtp_rope_pos = loaded.mtp_rope_pos;
        self.mtp_pending_refresh = false;
        self.mtp_pending_tok = 0;
        self.loop_has_generated = true; // restored snapshot may already have diverged passes (or cloned passes)
        self.ple_prev_ctx = loaded.ple_prev_ctx;
        @memcpy(self.cached_tokens[0..loaded.seq_pos], prompt_tokens[0..loaded.seq_pos]);
        self.cached_len = loaded.seq_pos;
        self.cached_image_count = loaded.image_count;
        self.cached_images = loaded.images;
        self.lookup.reset();
        const win_start: usize = if (loaded.seq_pos > PromptLookupIndex.hist_cap) (loaded.seq_pos - PromptLookupIndex.hist_cap) else 0;
        for (prompt_tokens[win_start..loaded.seq_pos]) |t| self.lookup.push(t);
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.live_counts_dev), 0, constants.layer_count * constants.expert_count * 4, s));
        self.dcache.soft_decay_dynamic();
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(s));
    }

    fn prefill_token_range(
        self: *Engine,
        tokens: []const i32,
        images: []const vision_mod.ImageRef,
        img_rope_base: []const u32,
        vis_embs: []const ?[*]const f32,
        compute_last_logits: bool,
    ) usize {
        const cpu_tail_max: usize = if (self.use_cpu_moe) 160 else 0;
        const end_pos_target: u32 = self.seq_pos + @as(u32, @intCast(tokens.len));
        self.dflash2_tap_min_pos = if (end_pos_target > dflash2_mod.window_size)
            (end_pos_target - dflash2_mod.window_size)
        else
            0;
        defer self.dflash2_tap_min_pos = 0;
        var off: usize = 0;
        var last_step_b: usize = 1;
        if (tokens.len - off > cpu_tail_max) {
            self.dcache.ensure_bank_b(self.weights, self.stream);
        }
        while (tokens.len - off > cpu_tail_max) {
            const rem = tokens.len - off;
            const take = @min(rem, @as(usize, self.prefill_chunk));
            const is_last = compute_last_logits and (off + take == tokens.len);
            var rope_scalar: i32 = 0;
            const use_mrope = self.fill_chunk_mrope(self.seq_pos, @intCast(take), images, img_rope_base, &rope_scalar);
            if (use_mrope) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mrope_pos_dev), @ptrCast(self.mrope_pos_host.ptr), take * 3 * 4, self.stream));
            }
            self.forward_pass_step(
                tokens[off .. off + take],
                @intCast(self.seq_pos),
                rope_scalar,
                if (use_mrope) self.mrope_pos_dev else null,
                images,
                vis_embs,
                is_last,
                take > 8,
                true,
            );
            self.seq_pos += @intCast(take);
            last_step_b = take;
            off += take;
        }
        self.dcache.replan_bank_a_from_counts(self.weights, self.live_counts_dev, self.stream, self.copy_stream, off == tokens.len);
        self.dcache.ensure_populated(self.weights, self.stream);
        while (off < tokens.len) {
            self.dcache.poll_async_swaps(self.weights, self.stream, self.copy_stream);
            const take = @min(tokens.len - off, 8);
            const is_last = compute_last_logits and (off + take == tokens.len);
            var rope_scalar: i32 = 0;
            const use_mrope = self.fill_chunk_mrope(self.seq_pos, @intCast(take), images, img_rope_base, &rope_scalar);
            if (use_mrope) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.mrope_pos_dev), @ptrCast(self.mrope_pos_host.ptr), take * 3 * 4, self.stream));
            }
            self.forward_pass_step(
                tokens[off .. off + take],
                @intCast(self.seq_pos),
                rope_scalar,
                if (use_mrope) self.mrope_pos_dev else null,
                images,
                vis_embs,
                is_last,
                false,
                true,
            );
            self.seq_pos += @intCast(take);
            last_step_b = take;
            off += take;
        }
        if (self.loop_w.enabled and self.loop_w.prompt_split and !self.loop_has_generated) {
            self.clone_core_pass0_states(self.seq_pos);
        }
        return last_step_b;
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
        return self.generate_with_images_ckpt(prompt_tokens, images, max_new_tokens, sample, stop_token_id, cb_ctx, cb, 0);
    }

    fn mark_seen_token(self: *Engine, tok: i32, active: bool) void {
        if (!active) return;
        if (tok < 0 or tok >= constants.eos_token_id) return;
        const u: u32 = @intCast(tok);
        const word_idx: usize = u >> 5;
        const bit: u32 = @as(u32, 1) << @intCast(u & 31);
        const host = self.seen_bits_host.?;
        if ((host[word_idx] & bit) == 0) {
            host[word_idx] |= bit;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                @ptrCast(self.seen_bits_dev + word_idx),
                @ptrCast(host + word_idx),
                4,
                self.stream,
            ));
        }
    }

    pub fn generate_with_images_ckpt(
        self: *Engine,
        prompt_tokens: []const i32,
        images: []const vision_mod.ImageRef,
        max_new_tokens: u32,
        sample: SampleParams,
        stop_token_id: i32,
        cb_ctx: *anyopaque,
        cb: ?TokenCallbackFn,
        checkpoint_pos: u32,
    ) GenerateStats {
        tiger.assert(prompt_tokens.len > 0);
        tiger.assert(prompt_tokens.len + max_new_tokens <= self.max_ctx);
        tiger.assert(images.len <= vision_mod.images_per_request_max);

        var stats: GenerateStats = .{ .prompt_tokens = @intCast(prompt_tokens.len) };
        const t_prefill_0 = tiger.clock_monotonic_ns();

        // 1. Check exact linear prefix match with live GPU KV/GDN state
        var start_idx: usize = 0;
        var matched_live = false;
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
                var prefix_img_cnt: usize = 0;
                for (images) |img| {
                    if (img.start < self.cached_len) {
                        if (img.start + img.tokens > self.cached_len or prefix_img_cnt >= self.cached_image_count) {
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
                matched_live = true;
                if (self.use_lookup) {
                    if (self.lookup.count > self.cached_len) {
                        self.lookup.rollback(self.cached_len);
                    } else {
                        var li = self.lookup.count;
                        while (li < self.cached_len) : (li += 1) {
                            self.lookup.push(self.cached_tokens[li]);
                        }
                    }
                }
            }
        }
        // 2. On linear miss, query multi-slot RAM/disk PrefixStore (handles system prompts & branching threads!)
        if (!matched_live) {
            if (self.prefix_store.find_best_prefix(prompt_tokens, images)) |loaded_val| {
                var loaded = loaded_val;
                defer prefix_store_mod.PrefixStore.release_loaded(&loaded);
                const exp_bytes = self.snapshot_payload_bytes(loaded.seq_pos, loaded.mtp_pos);
                if (loaded.seq_pos <= self.max_ctx and loaded.payload.len == exp_bytes) {
                    self.restore_prefix_snapshot(&loaded, prompt_tokens);
                    start_idx = loaded.seq_pos;
                    stats.cached_tokens = loaded.seq_pos;
                } else {
                    tiger.print_stderr("[prefix-store] warning: ignoring snapshot with mismatched size/seq_pos\n", .{});
                    self.reset_state();
                }
            } else {
                self.reset_state();
            }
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
                self.dcache.invalidate_bank_a(self.copy_stream);
                const emb = self.vision.embeddings(&img, self.prefill_ws_ptr.?, self.prefill_ws_bytes, self.stream);
                if (emb == null) {
                    stats.vision_error = true;
                    return stats;
                }
                vis_embs[k] = emb;
            }
        }

        // Upload sampling config & reset presence_penalty bitset if enabled
        const use_presence = (sample.presence_penalty != 0.0);
        if (use_presence) {
            @memset(self.seen_bits_host.?[0..seen_bits_words], 0);
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.seen_bits_dev), 0, @as(usize, seen_bits_words) * 4, self.stream));
        }
        const cfg: cuda.CSampleConfig = .{
            .inv_temp = if (sample.temperature > 1e-6) (1.0 / sample.temperature) else 0.0,
            .top_p = sample.top_p,
            .top_k = sample.top_k,
            .min_p = sample.min_p,
            .seed = if (sample.seed != 0) sample.seed else tiger.clock_monotonic_ns(),
            .presence_penalty = sample.presence_penalty,
            .n_extra_seen = 0,
            .seen_bits = if (use_presence) self.seen_bits_dev else null,
            .extra_seen = @splat(0),
        };
        const pio = self.pinned_io.?;
        pio.sample_cfg = cfg;
        pio.verify_cfg = .{
            .inv_temp = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .seed = 0,
            .presence_penalty = if (cfg.inv_temp <= 0.0 and use_presence) sample.presence_penalty else 0.0,
            .n_extra_seen = 0,
            .seen_bits = if (cfg.inv_temp <= 0.0 and use_presence) self.seen_bits_dev else null,
            .extra_seen = @splat(0),
        };
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.sample_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.verify_sample_cfg_dev), @ptrCast(&pio.verify_cfg), @sizeOf(cuda.CSampleConfig), self.stream));

        // Optional checkpoint split (e.g. exact system+tools prompt boundary) for instant branching reuse!
        const new_prompt = prompt_tokens[start_idx..];
        var last_step_b: usize = 1;
        const do_ckpt = self.prefix_store.enabled and
            checkpoint_pos >= 256 and
            checkpoint_pos > start_idx and
            checkpoint_pos < prompt_tokens.len and
            !self.prefix_store.has_exact_prefix(prompt_tokens[0..checkpoint_pos], images);

        if (do_ckpt) {
            _ = self.prefill_token_range(prompt_tokens[start_idx..checkpoint_pos], images, img_rope_base[0..images.len], vis_embs[0..images.len], false);
            var ckpt_delta: u32 = 0;
            for (images) |img| {
                if (img.start + img.tokens <= checkpoint_pos) ckpt_delta += img.tokens - @max(img.mw, img.mh);
            }
            self.save_prefix_snapshot(prompt_tokens[0..checkpoint_pos], images, checkpoint_pos - ckpt_delta);
            last_step_b = self.prefill_token_range(prompt_tokens[checkpoint_pos..], images, img_rope_base[0..images.len], vis_embs[0..images.len], true);
        } else {
            last_step_b = self.prefill_token_range(new_prompt, images, img_rope_base[0..images.len], vis_embs[0..images.len], true);
        }
        self.rope_pos = self.seq_pos - total_rope_delta;

        // Sample first generated token from the last prompt token's logits
        const last_logit_idx: usize = if (last_step_b <= 8) (last_step_b - 1) else 0;
        const logit_ptr = self.logits_f32 + last_logit_idx * constants.vocab_size;
        cuda.q4_sample_logits(logit_ptr, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, self.stream);
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&pio.next_tok), @ptrCast(self.tok_out_dev), 4, self.stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
        var next_tok: i32 = pio.next_tok;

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
        pio.pos_pair = .{ @intCast(self.seq_pos), @intCast(self.rope_pos) };
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.pos_dev), @ptrCast(&pio.pos_pair), 8, self.stream));
        if (self.use_graphs and self.weights.mtp.loaded == 0 and !self.dflash2.enabled) {
            self.ensure_decode_graphs(self.state_parity);
        }
        // Kick off initial async Bank-A adaptation from prefill routing counts!
        self.dcache.adapt_from_counts(self.weights, self.live_counts_dev, self.stream, self.copy_stream);

        // Decode loop!
        const t_dec_0 = tiger.clock_monotonic_ns();
        const prof_df2 = self.dflash2.enabled and tiger.env_flag_enabled("SQUID_DF2_PROFILE");
        var prof_draft_ns: u64 = 0;
        var prof_verify_ns: u64 = 0;
        var prof_commit_ns: u64 = 0;
        var prof_ingest_ns: u64 = 0;
        var prof_steps: u64 = 0;
        var prof_tree_steps: u64 = 0;
        var prof_branch_hits: u64 = 0;
        var prof_branch_toks: u64 = 0;
        const starts_in_think = (prompt_tokens.len > 0 and prompt_tokens[prompt_tokens.len - 1] == constants.think_open_id);
        var think_guard = ThinkGuard.init(starts_in_think, sample.max_think_tokens, sample.detect_think_loop);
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
            self.mark_seen_token(next_tok, use_presence);
            think_guard.observe(next_tok);
            const force_close_think = think_guard.should_force_close();

            // Dynamic online Bank-A + Cold Bank-B adaptation: complete finished async D2H/swap waves
            // and sample per-step unique expert presence (16-slot waves, zero stall!).
            self.dcache.poll_async_swaps(self.weights, self.stream, self.copy_stream);
            self.dcache.adapt_from_counts(self.weights, self.live_counts_dev, self.stream, self.copy_stream);

            // Speculative decoding path: Prompt Lookup (0 VRAM) -> Native 1-Layer MTP!
            const rem_gen = max_new_tokens - gen;
            const rem_ctx = self.max_ctx - 1 - self.seq_pos;
            const max_k: u32 = if (self.use_spec and !force_close_think and rem_gen > 1 and rem_ctx >= 2)
                @intCast(@min(decode_batch_max - 1, @min(rem_gen - 1, rem_ctx - 1)))
            else
                0;

            var drafts: [decode_batch_max - 1]i32 = @splat(0);
            var n_draft: u32 = 0;
            var used_lookup = false;
            var used_mtp = false;
            var used_dflash2 = false;
            var active_tree = cuda.CTreeMeta.straight();
            var df2_conf: [dflash2_mod.gamma]f32 = @splat(1.0);
            var raw_df2_conf: [dflash2_mod.gamma]f32 = @splat(1.0);
            var t_df2_step0: u64 = 0;

            if (self.loop_w.enabled) self.loop_has_generated = true;

            var dump_mtp_x: [constants.hidden_dim]u16 = undefined;
            var dump_tgt_x: [constants.hidden_dim]u16 = undefined;
            var have_dump_inputs = false;

            if (max_k >= 1) {
                const sam_res: PromptLookupIndex.MatchResult = if (self.use_lookup)
                    self.lookup.query_longest(PromptLookupIndex.min_match_df2_hybrid)
                else
                    .{};

                if (self.use_lookup and sam_res.match_len > 0) {
                    if (self.dflash2.enabled) {
                        // High-confidence exact 128K SAM match skips DFlash2 draft_block (0 ms draft!)
                        // and clamps strictly onto captured CUDA Graph widths ({max_draft_k, 4, 2}).
                        const skip_thresh: u32 = if (cfg.inv_temp > 0.0)
                            PromptLookupIndex.min_match_df2_skip_stoch
                        else
                            PromptLookupIndex.min_match_df2_skip_greedy;
                        if (sam_res.match_len >= skip_thresh) {
                            const k_big = self.dflash2_cfg.max_draft_k;
                            const k_mid: u32 = if (self.dflash2_cfg.adaptive_k and k_big > 4) 4 else 0;
                            const k_use: u32 = if (self.use_graphs) blk: {
                                if (k_big <= max_k) break :blk k_big;
                                if (k_mid > 0 and k_mid <= max_k) break :blk k_mid;
                                if (2 <= max_k) break :blk 2;
                                break :blk 0;
                            } else max_k;
                            if (k_use > 0) {
                                self.lookup.fill_drafts(sam_res.cand_pos, drafts[0..k_use]);
                                n_draft = k_use;
                                used_lookup = true;
                            }
                        }
                    } else if (sam_res.match_len >= PromptLookupIndex.min_match_standalone) {
                        const k_use: u32 = if (sam_res.match_len >= 6) max_k else @min(max_k, 4);
                        self.lookup.fill_drafts(sam_res.cand_pos, drafts[0..k_use]);
                        n_draft = k_use;
                        used_lookup = true;
                    }
                }
                if (n_draft == 0 and self.dflash2.enabled) {
                    t_df2_step0 = tiger.clock_monotonic_ns();
                    const tp0 = if (prof_df2) t_df2_step0 else 0;
                    if (cfg.inv_temp > 0.0 or use_presence) {
                        pio.sample_cfg = cfg;
                        pio.sample_cfg.seed +%= @as(u64, gen) *% 0x9E3779B97F4A7C15;
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.sample_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
                    }
                    var df2_drafts: [dflash2_mod.gamma]i32 = @splat(0);
                    var df2_tree = cuda.CTreeMeta.straight();
                    self.dflash2.draft_block(
                        next_tok,
                        self.seq_pos,
                        self.weights.embed_dev.?,
                        &self.weights.lm_head,
                        self.logits_f32,
                        if (cfg.inv_temp > 0.0) self.sample_cfg_dev else null,
                        self.use_graphs,
                        self.stream,
                        &df2_drafts,
                        &raw_df2_conf,
                        &df2_tree,
                    );
                    if (self.weights.mtp.loaded != 0) df2_tree = cuda.CTreeMeta.straight();
                    if (prof_df2) prof_draft_ns += tiger.clock_monotonic_ns() - tp0;
                    df2_conf = raw_df2_conf;

                    // Lossless SAM + DFlash 2 Hybrid Agreement (zero OOD mask-seeding!):
                    // When SAM has a 4..9 token suffix match and agrees with DFlash2's trunk predictions,
                    // boost adaptive-width confidence on agreeing slots (100% TVD=0 in stochastic mode;
                    // in greedy straight-chain mode, confirmed >=2-tok agreement on >=6-tok suffix also strengthens low-conf tail).
                    if (self.use_lookup and sam_res.match_len >= PromptLookupIndex.min_match_df2_hybrid) {
                        var sam_drafts: [dflash2_mod.gamma]i32 = @splat(0);
                        self.lookup.fill_drafts(sam_res.cand_pos, &sam_drafts);
                        const trunk_lim: usize = if (df2_tree.is_forked()) @intCast(df2_tree.trunk_len) else dflash2_mod.gamma;
                        var si: usize = 0;
                        while (si < trunk_lim) : (si += 1) {
                            if (sam_drafts[si] == df2_drafts[si]) {
                                df2_conf[si] = @max(df2_conf[si], 0.96);
                            } else {
                                break;
                            }
                        }
                        if (!df2_tree.is_forked() and cfg.inv_temp <= 0.0 and sam_res.match_len >= 6 and si >= 2) {
                            var ti: usize = si;
                            while (ti < dflash2_mod.gamma) : (ti += 1) {
                                if (df2_conf[ti] < 0.72) {
                                    df2_drafts[ti] = sam_drafts[ti];
                                    df2_conf[ti] = 0.88;
                                }
                            }
                        }
                    }

                    const k_cap = @min(@min(dflash2_mod.gamma, self.dflash2_cfg.max_draft_k), max_k);
                    const k_df = if (self.dflash2_cfg.adaptive_k)
                        self.dflash2.choose_adaptive_k_tree(&df2_conf, k_cap, cfg.inv_temp > 0.0, &df2_tree)
                    else
                        k_cap;
                    if (k_df == dflash2_mod.gamma and df2_tree.is_forked()) {
                        // Check trunk [0..trunk_len-1] for stop/EOS; if none, verify full B=8 1-fork tree!
                        const t_len: u32 = @intCast(df2_tree.trunk_len);
                        var stop_in_trunk = false;
                        var valid: u32 = 0;
                        while (valid < t_len) : (valid += 1) {
                            const d = df2_drafts[valid];
                            drafts[valid] = d;
                            if (d == stop_token_id or d == constants.eos_token_id or d == constants.im_end_token_id) {
                                valid += 1;
                                stop_in_trunk = true;
                                break;
                            }
                        }
                        if (stop_in_trunk) {
                            n_draft = valid;
                            active_tree = cuda.CTreeMeta.straight();
                        } else {
                            var bi: u32 = t_len;
                            while (bi < dflash2_mod.gamma) : (bi += 1) drafts[bi] = df2_drafts[bi];
                            n_draft = dflash2_mod.gamma;
                            active_tree = df2_tree;
                        }
                    } else {
                        var valid: u32 = 0;
                        while (valid < k_df) : (valid += 1) {
                            const d = df2_drafts[valid];
                            drafts[valid] = d;
                            if (d == stop_token_id or d == constants.eos_token_id or d == constants.im_end_token_id) {
                                valid += 1;
                                break;
                            }
                        }
                        n_draft = valid;
                        active_tree = cuda.CTreeMeta.straight();
                    }
                    used_dflash2 = (n_draft > 0);
                }
                if (n_draft == 0 and self.mtp_draft_k > 0 and self.weights.mtp.loaded != 0) {
                    const k_mtp = @min(self.mtp_draft_k, max_k);
                    n_draft = self.mtp_draft_k_tokens(next_tok, drafts[0..k_mtp], stop_token_id);
                    used_mtp = (n_draft > 0);
                    if (used_mtp and self.mtp_dump_fd >= 0 and self.mtp_last_target_x != null) {
                        // dec_bufs.x_f16 holds exact mtp.final_hc output for step 0; mtp_last_target_x holds target_x[t]!
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&dump_mtp_x), self.dec_bufs.x_f16, constants.hidden_dim * 2));
                        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&dump_tgt_x), self.mtp_last_target_x.?, constants.hidden_dim * 2));
                        have_dump_inputs = true;
                    }
                }
            }

            if (n_draft > 0) {
                const B_ver: u32 = 1 + n_draft;
                var verify_toks: [decode_batch_max]i32 = @splat(0);
                verify_toks[0] = next_tok;
                var di: u32 = 0;
                while (di < n_draft) : (di += 1) verify_toks[1 + di] = drafts[di];

                if (self.mtp_pending_refresh) {
                    // Prompt Lookup matched instead of MTP: flush deferred MTP refresh before verify touches dec_bufs.hc_state!
                    self.flush_mtp_pending_refresh();
                }

                const pre_seq: i32 = @intCast(self.seq_pos);
                const pre_rope: i32 = @intCast(self.rope_pos);
                const was_graph_capture: bool = self.use_graphs and (self.verify_graph_pre_exec[B_ver][self.state_parity] == null);
                const tv0 = if (prof_df2) tiger.clock_monotonic_ns() else 0;
                self.forward_pass_step_verify(verify_toks[0..B_ver], pre_seq, pre_rope, &active_tree);

                var n_accept: u32 = 0;
                var bonus_tok: i32 = 0;
                var accepted_branch: bool = false;
                var branch_accept: u32 = 0;
                var accepted_drafts: [decode_batch_max - 1]i32 = @splat(0);

                if (used_dflash2 and cfg.inv_temp > 0.0) {
                    // Lossless speculative rejection / TVD=0 Traversal Verification using DFlash 2's sparse top-16 q_rows!
                    cuda.q4_dflash2_verify_stochastic(
                        self.logits_f32,
                        self.dflash2.draft_toks_dev.?,
                        self.dflash2.cand_ids.?,
                        self.dflash2.q_rows.?,
                        self.dflash2.chosen_idx.?,
                        self.sample_cfg_dev,
                        if (active_tree.is_forked()) self.tree_meta_dev else null,
                        stop_token_id,
                        @intCast(n_draft),
                        constants.vocab_size,
                        self.dflash2.ver_result_dev.?,
                        self.stream,
                    );
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&pio.ver_res), @ptrCast(self.dflash2.ver_result_dev.?), 16, self.stream));
                    tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
                    n_accept = @intCast(pio.ver_res[0]);
                    bonus_tok = pio.ver_res[1];
                    accepted_branch = (pio.ver_res[2] != 0);
                    branch_accept = @intCast(pio.ver_res[3]);
                    if (accepted_branch) {
                        const f_u: u32 = @intCast(active_tree.fork_pos);
                        const t_u: u32 = @intCast(active_tree.trunk_len);
                        var k: u32 = 0;
                        while (k < f_u) : (k += 1) accepted_drafts[k] = drafts[k];
                        var j: u32 = 0;
                        while (j < branch_accept) : (j += 1) accepted_drafts[f_u + j] = drafts[t_u + j];
                    } else {
                        var k: u32 = 0;
                        while (k < n_accept) : (k += 1) accepted_drafts[k] = drafts[k];
                    }
                } else {
                    // Exact distribution-preserving verification:
                    // When use_graphs && inv_temp <= 0, verify_graph_post ALREADY ran q4_sample_logits with
                    // verify_sample_cfg_dev (which includes seen_bits when presence_penalty != 0!).
                    if (cfg.inv_temp <= 0.0 and !use_presence) {
                        if (!self.use_graphs) {
                            cuda.q4_sample_logits(self.logits_f32, self.verify_sample_cfg_dev, self.tok_out_dev, @intCast(B_ver), constants.vocab_size, self.stream);
                        }
                    } else if (cfg.inv_temp <= 0.0 and use_presence) {
                        if (!self.use_graphs) {
                            cuda.q4_sample_logits(self.logits_f32, self.verify_sample_cfg_dev, self.tok_out_dev, @intCast(B_ver), constants.vocab_size, self.stream);
                        }
                        const sbits = self.seen_bits_host.?;
                        if (active_tree.is_forked()) {
                            // Tree-aware presence_penalty: each slot bi uses its exact ancestor path via attn_mask[bi]!
                            var cfg_slot: usize = 0;
                            var bi: u32 = 1;
                            while (bi < B_ver) : (bi += 1) {
                                const mask = active_tree.attn_mask[bi];
                                var unseen: [decode_batch_max]i32 = @splat(0);
                                var n_unseen: u32 = 0;
                                var e: u32 = 0;
                                while (e < n_draft) : (e += 1) {
                                    if (((mask >> @intCast(e + 1)) & 1) == 0) continue;
                                    const d = drafts[e];
                                    if (d >= 0 and d < constants.eos_token_id) {
                                        const u: u32 = @intCast(d);
                                        const already_seen = (sbits[u >> 5] & (@as(u32, 1) << @intCast(u & 31))) != 0;
                                        if (!already_seen) {
                                            var dup = false;
                                            var ui: u32 = 0;
                                            while (ui < n_unseen) : (ui += 1) {
                                                if (unseen[ui] == d) { dup = true; break; }
                                            }
                                            if (!dup) {
                                                unseen[n_unseen] = d;
                                                n_unseen += 1;
                                            }
                                        }
                                    }
                                }
                                if (n_unseen > 0) {
                                    var sc = pio.verify_cfg;
                                    sc.n_extra_seen = @intCast(n_unseen);
                                    var ui: u32 = 0;
                                    while (ui < n_unseen) : (ui += 1) sc.extra_seen[ui] = unseen[ui];
                                    pio.extra_cfgs[cfg_slot] = sc;
                                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.extra_cfgs[cfg_slot]), @sizeOf(cuda.CSampleConfig), self.stream));
                                    cuda.q4_sample_logits(
                                        self.logits_f32 + @as(usize, bi) * constants.vocab_size,
                                        self.sample_cfg_dev,
                                        self.tok_out_dev + bi,
                                        1,
                                        constants.vocab_size,
                                        self.stream,
                                    );
                                    cfg_slot += 1;
                                }
                            }
                        } else {
                            // Straight-chain fast batched presence_penalty re-sampling
                            var unseen: [decode_batch_max]i32 = @splat(0);
                            var n_unseen_at: [decode_batch_max]u32 = @splat(0);
                            var n_unseen: u32 = 0;
                            var bi: u32 = 1;
                            while (bi < B_ver) : (bi += 1) {
                                const d = drafts[bi - 1];
                                if (d >= 0 and d < constants.eos_token_id) {
                                    const u: u32 = @intCast(d);
                                    const already_seen = (sbits[u >> 5] & (@as(u32, 1) << @intCast(u & 31))) != 0;
                                    if (!already_seen) {
                                        var dup = false;
                                        var ui: u32 = 0;
                                        while (ui < n_unseen) : (ui += 1) {
                                            if (unseen[ui] == d) { dup = true; break; }
                                        }
                                        if (!dup) {
                                            unseen[n_unseen] = d;
                                            n_unseen += 1;
                                        }
                                    }
                                }
                                n_unseen_at[bi] = n_unseen;
                            }
                            if (n_unseen > 0) {
                                var run_start: u32 = 1;
                                while (run_start < B_ver and n_unseen_at[run_start] == 0) : (run_start += 1) {}
                                var cfg_slot: usize = 0;
                                while (run_start < B_ver) {
                                    const cur_u = n_unseen_at[run_start];
                                    var run_end: u32 = run_start + 1;
                                    while (run_end < B_ver and n_unseen_at[run_end] == cur_u) : (run_end += 1) {}
                                    var sc = pio.verify_cfg;
                                    sc.n_extra_seen = @intCast(cur_u);
                                    var ui: u32 = 0;
                                    while (ui < cur_u) : (ui += 1) sc.extra_seen[ui] = unseen[ui];
                                    pio.extra_cfgs[cfg_slot] = sc;
                                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.extra_cfgs[cfg_slot]), @sizeOf(cuda.CSampleConfig), self.stream));
                                    cuda.q4_sample_logits(
                                        self.logits_f32 + @as(usize, run_start) * constants.vocab_size,
                                        self.sample_cfg_dev,
                                        self.tok_out_dev + run_start,
                                        @intCast(run_end - run_start),
                                        constants.vocab_size,
                                        self.stream,
                                    );
                                    cfg_slot += 1;
                                    run_start = run_end;
                                }
                            }
                        }
                    } else {
                        var bi: u32 = 0;
                        while (bi < B_ver) : (bi += 1) {
                            var sc = cfg;
                            sc.seed +%= @as(u64, gen + bi) *% 0x9E3779B97F4A7C15;
                            if (use_presence) {
                                sc.n_extra_seen = @intCast(bi);
                                var ei: u32 = 0;
                                while (ei < bi) : (ei += 1) sc.extra_seen[ei] = drafts[ei];
                            }
                            pio.extra_cfgs[bi] = sc;
                            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.extra_cfgs[bi]), @sizeOf(cuda.CSampleConfig), self.stream));
                            cuda.q4_sample_logits(
                                self.logits_f32 + @as(usize, bi) * constants.vocab_size,
                                self.sample_cfg_dev,
                                self.tok_out_dev + bi,
                                1,
                                constants.vocab_size,
                                self.stream,
                            );
                        }
                    }
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&pio.sampled), @ptrCast(self.tok_out_dev), @as(usize, B_ver) * 4, self.stream));
                    tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));

                    if (have_dump_inputs and self.mtp_dump_fd >= 0) {
                        self.record_mtp_dump_sample(&dump_mtp_x, &dump_tgt_x);
                    }

                    const gres = dflash2_mod.verify_greedy_tree(verify_toks[0..B_ver], pio.sampled[0..B_ver], &active_tree, stop_token_id);
                    n_accept = gres.n_accept;
                    bonus_tok = gres.bonus_tok;
                    accepted_branch = gres.accepted_branch;
                    branch_accept = gres.branch_accept;
                    accepted_drafts = gres.committed_drafts;
                }
                const n_commit: u32 = n_accept + 1;
                var committed_toks: [decode_batch_max]i32 = @splat(0);
                committed_toks[0] = next_tok;
                {
                    var ci: u32 = 0;
                    while (ci < n_accept) : (ci += 1) committed_toks[1 + ci] = accepted_drafts[ci];
                }
                const br_b0: i32 = active_tree.trunk_len + 1;
                if (prof_df2) {
                    prof_verify_ns += tiger.clock_monotonic_ns() - tv0;
                    if (active_tree.is_forked()) prof_tree_steps += 1;
                    if (accepted_branch) {
                        prof_branch_hits += 1;
                        prof_branch_toks += branch_accept;
                    }
                }
                const ti0 = if (prof_df2) tiger.clock_monotonic_ns() else 0;
                if (self.dflash2.enabled) {
                    // Context K/V projections already ran overlapped with Layers 36..39 inside verify;
                    // store committed prefix (and compacted branch segment if branch accepted!) into 5-layer KV ring.
                    for (0..dflash2_mod.num_layers) |dl| {
                        const dlw = &self.dflash2.w.layers[dl];
                        const kv_off: usize = dl * @as(usize, B_ver) * dflash2_mod.kv_dim;
                        if (accepted_branch) {
                            const n_pref: i32 = active_tree.fork_pos + 1;
                            const b0_u: usize = @intCast(br_b0);
                            cuda.q4_dflash2_kv_store(
                                self.dflash2.kv_tmp_k.? + kv_off,
                                self.dflash2.kv_tmp_v.? + kv_off,
                                dlw.k_norm.?,
                                self.dflash2.k_ring[dl].?,
                                self.dflash2.v_ring[dl].?,
                                null,
                                pre_seq,
                                n_pref,
                                self.stream,
                            );
                            cuda.q4_dflash2_kv_store(
                                self.dflash2.kv_tmp_k.? + kv_off + b0_u * dflash2_mod.kv_dim,
                                self.dflash2.kv_tmp_v.? + kv_off + b0_u * dflash2_mod.kv_dim,
                                dlw.k_norm.?,
                                self.dflash2.k_ring[dl].?,
                                self.dflash2.v_ring[dl].?,
                                null,
                                pre_seq + n_pref,
                                @intCast(branch_accept),
                                self.stream,
                            );
                        } else {
                            cuda.q4_dflash2_kv_store(
                                self.dflash2.kv_tmp_k.? + kv_off,
                                self.dflash2.kv_tmp_v.? + kv_off,
                                dlw.k_norm.?,
                                self.dflash2.k_ring[dl].?,
                                self.dflash2.v_ring[dl].?,
                                null,
                                pre_seq,
                                @intCast(n_commit),
                                self.stream,
                            );
                        }
                    }
                }
                if (prof_df2) {
                    tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
                    prof_ingest_ns += tiger.clock_monotonic_ns() - ti0;
                }
                const tc0 = if (prof_df2) tiger.clock_monotonic_ns() else 0;
                if (self.dflash2.enabled and (n_commit < B_ver or accepted_branch) and self.weights.mtp.loaded == 0) {
                    // Overlap partial-accept / branch-compact target state replay on df2_stream with next step's draft_block!
                    self.commit_verify_state(n_commit, B_ver, pre_seq, pre_rope, committed_toks[0..n_commit], accepted_branch, active_tree.fork_pos, br_b0, branch_accept, self.df2_stream);
                    tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_commit_done.?, self.df2_stream));
                    self.commit_pending = true;
                } else {
                    self.commit_verify_state(n_commit, B_ver, pre_seq, pre_rope, committed_toks[0..n_commit], accepted_branch, active_tree.fork_pos, br_b0, branch_accept, self.stream);
                }
                if (prof_df2) {
                    if (!self.commit_pending) tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
                    prof_commit_ns += tiger.clock_monotonic_ns() - tc0;
                    prof_steps += 1;
                }
                if (used_dflash2) {
                    const step_ms: f32 = if (was_graph_capture)
                        0.0
                    else
                        @floatCast(@as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_df2_step0)) / 1e6);
                    const obs_n_draft: u32 = if (active_tree.is_forked()) @intCast(active_tree.trunk_len) else n_draft;
                    const obs_n_accept: u32 = if (accepted_branch) @intCast(active_tree.fork_pos) else n_accept;
                    self.dflash2.record_adaptive_obs(B_ver, obs_n_draft, obs_n_accept, &raw_df2_conf, cfg.inv_temp > 0.0, step_ms);
                }
                if (self.weights.mtp.loaded != 0) {
                    self.sync_mtp_after_verify(used_mtp, committed_toks[0..n_commit], n_accept);
                }

                self.seq_pos += n_commit;
                self.rope_pos += n_commit;
                pio.pos_pair = .{ @intCast(self.seq_pos), @intCast(self.rope_pos) };
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.pos_dev), @ptrCast(&pio.pos_pair), 8, self.stream));

                // Record all committed draft tokens in cached_tokens BEFORE callbacks/stop checks
                // so GPU KV/GDN/PLE state and cached_len stay strictly in sync even on early break.
                for (accepted_drafts[0..n_accept]) |cdt| {
                    self.cached_tokens[self.cached_len] = cdt;
                    self.cached_len += 1;
                }

                stats.spec_steps += 1;
                stats.total_drafts += n_draft;
                stats.total_accepted += n_accept;
                if (used_lookup) stats.lookup_steps += 1;

                // Emit all accepted draft tokens
                var stopped = false;
                var ai: u32 = 0;
                while (ai < n_accept) : (ai += 1) {
                    const dt = accepted_drafts[ai];
                    stats.generated_tokens += 1;
                    stats.last_token_id = dt;
                    gen += 1;
                    if (cb) |func| {
                        if (!func(cb_ctx, dt)) {
                            stopped = true;
                            break;
                        }
                    }
                    self.lookup.push(dt);
                    self.mark_seen_token(dt, use_presence);
                    think_guard.observe(dt);
                    if (dt == stop_token_id or dt == constants.eos_token_id or dt == constants.im_end_token_id or gen >= max_new_tokens) {
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
                if (think_guard.should_force_close()) {
                    next_tok = constants.think_close_id;
                } else {
                    next_tok = bonus_tok;
                }
                continue;
            }

            // Wait for any overlapped partial-accept target state replay before single-token fallback!
            self.wait_pending_commit();
            // Flush any deferred MTP refresh before single-token fallback step!
            if (self.mtp_pending_refresh) {
                self.flush_mtp_pending_refresh();
            }

            // Bump RNG seed each step for stochastic sampling (and reset n_extra_seen=0 for presence_penalty)
            if (cfg.inv_temp > 0.0 or use_presence) {
                pio.sample_cfg = cfg;
                pio.sample_cfg.seed +%= @as(u64, gen) *% 0x9E3779B97F4A7C15;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.sample_cfg_dev), @ptrCast(&pio.sample_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
            }

            // Single-token decode step: split CUDA Graphs (Embed+L0 | PLE wait | L1..39+Sample+pos++)
            const tok_arr = [1]i32{next_tok};
            if (self.use_graphs and self.weights.mtp.loaded == 0 and !self.dflash2.enabled) {
                self.ensure_decode_graphs(self.state_parity);
                if (self.use_cpu_moe) cuda.q4_cpu_moe_kick();
                if (self.weights.ple_enabled) {
                    cuda.qwen4_ple_prefetch_start(&tok_arr, 1, &self.ple_prev_ctx, 1, self.ple_host_f16.?);
                }
                pio.tok_in[0] = next_tok;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.tok_in_dev), @ptrCast(&pio.tok_in), 4, self.stream));
                tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.graph_pre_exec[self.state_parity].?, self.stream.?));
                if (self.weights.ple_enabled) {
                    cuda.qwen4_ple_prefetch_wait();
                }
                tiger.assert_cuda(cuda.q4_cuda_graph_launch(self.graph_post_exec[self.state_parity].?, self.stream.?));
                self.seq_pos += 1;
                self.rope_pos += 1;
            } else {
                self.forward_pass_step(&tok_arr, @intCast(self.seq_pos), @intCast(self.rope_pos), null, &.{}, &.{}, true, false, false);
                self.seq_pos += 1;
                self.rope_pos += 1;
                pio.pos_pair = .{ @intCast(self.seq_pos), @intCast(self.rope_pos) };
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.pos_dev), @ptrCast(&pio.pos_pair), 8, self.stream));
                cuda.q4_sample_logits(self.logits_f32, self.sample_cfg_dev, self.tok_out_dev, 1, constants.vocab_size, self.stream);
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(&pio.next_tok), @ptrCast(self.tok_out_dev), 4, self.stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
            next_tok = pio.next_tok;
            if (force_close_think) {
                next_tok = constants.think_close_id;
            }
        }

        const t_dec_1 = tiger.clock_monotonic_ns();
        stats.decode_ms = @as(f64, @floatFromInt(t_dec_1 - t_dec_0)) / 1e6;
        if (prof_df2 and prof_steps > 0) {
            const ns_to_ms = 1.0 / (@as(f64, @floatFromInt(prof_steps)) * 1e6);
            tiger.print_stdout(
                "[df2-prof] steps={d} trees={d} br_hits={d} (+{d} tok) | avg/step: draft={d:.2}ms verify={d:.2}ms commit={d:.2}ms ingest={d:.2}ms total={d:.2}ms\n",
                .{
                    prof_steps,
                    prof_tree_steps,
                    prof_branch_hits,
                    prof_branch_toks,
                    @as(f64, @floatFromInt(prof_draft_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(prof_verify_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(prof_commit_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(prof_ingest_ns)) * ns_to_ms,
                    stats.decode_ms / @as(f64, @floatFromInt(prof_steps)),
                },
            );
        }
        stats.think_tokens = think_guard.think_tokens;
        stats.think_cut = think_guard.cut_reason;

        self.wait_pending_commit();
        if (self.use_cpu_moe) {
            var cpu_err: i32 = 0;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&cpu_err), @ptrCast(self.cpu_err_dev), 4));
            if (cpu_err != 0) {
                tiger.print_stderr("[cpu_moe] ERROR: GPU timed out waiting for CPU MoE worker! Invalidating live cache.\n", .{});
                tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(self.cpu_err_dev), 0, 4, self.stream));
                tiger.assert_cuda(cuda.q4_cuda_stream_sync(self.stream.?));
                self.reset_state();
                return stats;
            }
        }

        // Snapshot finished multi-turn prefix into RAM/disk PrefixStore (zero overhead for short prompts < 256!)
        if (self.mtp_pending_refresh) {
            self.flush_mtp_pending_refresh();
        }
        if (self.prefix_store.enabled and self.seq_pos >= 256 and self.cached_len == self.seq_pos) {
            self.save_prefix_snapshot(self.cached_tokens[0..self.seq_pos], images, self.rope_pos);
        }
        return stats;
    }

    fn record_mtp_dump_sample(
        self: *Engine,
        mtp_x_f16: *const [constants.hidden_dim]u16,
        tgt_x_f16: *const [constants.hidden_dim]u16,
    ) void {
        const V: usize = self.mtp_lm_vocab;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(
            @ptrCast(self.mtp_dump_logits_host.ptr),
            @ptrCast(self.logits_f32),
            V * @sizeOf(f32),
        ));
        const K: usize = 64;
        var top_ids: [K]i32 = @splat(0);
        var top_vals: [K]f32 = @splat(-1e30);
        var min_idx: usize = 0;
        var min_val: f32 = -1e30;
        for (self.mtp_dump_logits_host[0..V], 0..) |val, tok_i| {
            if (val > min_val) {
                top_vals[min_idx] = val;
                top_ids[min_idx] = @intCast(tok_i);
                min_val = top_vals[0];
                min_idx = 0;
                for (top_vals[1..], 1..) |tv, j| {
                    if (tv < min_val) {
                        min_val = tv;
                        min_idx = j;
                    }
                }
            }
        }
        // Sort descending so index 0 is exact argmax
        var a: usize = 0;
        while (a < K) : (a += 1) {
            var best = a;
            var b: usize = a + 1;
            while (b < K) : (b += 1) {
                if (top_vals[b] > top_vals[best]) best = b;
            }
            if (best != a) {
                const tv = top_vals[a];
                top_vals[a] = top_vals[best];
                top_vals[best] = tv;
                const ti = top_ids[a];
                top_ids[a] = top_ids[best];
                top_ids[best] = ti;
            }
        }
        _ = tiger.write_fd_exact(self.mtp_dump_fd, std.mem.sliceAsBytes(mtp_x_f16[0..]));
        _ = tiger.write_fd_exact(self.mtp_dump_fd, std.mem.sliceAsBytes(tgt_x_f16[0..]));
        _ = tiger.write_fd_exact(self.mtp_dump_fd, std.mem.sliceAsBytes(top_ids[0..]));
        _ = tiger.write_fd_exact(self.mtp_dump_fd, std.mem.sliceAsBytes(top_vals[0..]));
        self.mtp_dump_count += 1;
    }
};
