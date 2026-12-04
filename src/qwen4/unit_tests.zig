// Fast GPU-free unit tests for squid-qwen4 (constants, PLE 64-bit n-gram hashing + EOS cuts,
// VRAM byte sizing, and Qwen4 chat encoder anti-injection).
const std = @import("std");
const constants = @import("constants.zig");
const tokenizer_mod = @import("tokenizer.zig");

const Qwen4PleConfig = extern struct {
    layer_multipliers: [3]i64,
    head_vocab_sizes: [16]i64,
    head_offsets: [16]i64,
    total_rows: i64,
    weight_scale: f32,
    eos_token_id: i32,
};

extern "c" fn qwen4_ple_hash_tokens(
    cfg: *const Qwen4PleConfig,
    tokens: [*]const i32,
    n_tokens: i32,
    prev_ctx: *[2]i32,
    update_ctx: i32,
    out_rows: [*]i64,
) void;

test "qwen4 geometry and layer schedule invariants" {
    var gdn_count: u32 = 0;
    var qsa_count: u32 = 0;
    var l: u32 = 0;
    while (l < constants.layer_count) : (l += 1) {
        if (constants.is_full_attn_layer(l)) {
            try std.testing.expectEqual(qsa_count, constants.qsa_slot_of_layer(l));
            qsa_count += 1;
        } else {
            try std.testing.expectEqual(gdn_count, constants.gdn_slot_of_layer(l));
            gdn_count += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, 30), gdn_count);
    try std.testing.expectEqual(@as(u32, 10), qsa_count);
    // Each MoE layer must be ~432 MiB (256 * 1.6875 MiB + scales)
    const layer_bytes = constants.expert_layer_vram_bytes();
    try std.testing.expect(layer_bytes > 431 * 1024 * 1024 and layer_bytes < 433 * 1024 * 1024);
}

test "qwen4 PLE n-gram hashing matches EOS boundary semantics" {
    var cfg: Qwen4PleConfig = .{
        .layer_multipliers = .{ 10007, 20011, 30013 },
        .head_vocab_sizes = .{ 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179 },
        .head_offsets = undefined,
        .total_rows = 0,
        .weight_scale = 1.0,
        .eos_token_id = 248044,
    };
    var acc: i64 = 0;
    for (0..16) |h| {
        cfg.head_offsets[h] = acc;
        acc += cfg.head_vocab_sizes[h];
    }
    cfg.total_rows = acc;

    // Sequence with an embedded EOS at index 1: [10, 248044, 20, 30]
    const toks = [_]i32{ 10, 248044, 20, 30 };
    var prev_batch = [_]i32{ 248044, 248044 };
    var rows_batch: [4 * 16]i64 = undefined;
    qwen4_ple_hash_tokens(&cfg, &toks, 4, &prev_batch, 1, &rows_batch);

    // Must be bit-identical when fed 1 token at a time (prefill == decode parity!)
    var prev_seq = [_]i32{ 248044, 248044 };
    var rows_seq: [4 * 16]i64 = undefined;
    for (0..4) |i| {
        qwen4_ple_hash_tokens(&cfg, toks[i..].ptr, 1, &prev_seq, 1, rows_seq[i * 16 ..].ptr);
    }
    try std.testing.expectEqualSlices(i64, &rows_batch, &rows_seq);
    try std.testing.expectEqualSlices(i32, &prev_batch, &prev_seq);

    // Verify token at index 2 (20, right after EOS) sees predecessors (EOS, EOS), matching fresh sequence [20]
    var prev_fresh = [_]i32{ 248044, 248044 };
    var rows_fresh: [16]i64 = undefined;
    const t20 = [_]i32{20};
    qwen4_ple_hash_tokens(&cfg, &t20, 1, &prev_fresh, 1, &rows_fresh);
    try std.testing.expectEqualSlices(i64, &rows_fresh, rows_batch[2 * 16 .. 3 * 16]);
}

// ---- AVX-512 VNNI CPU MoE Numerical Parity Test ----
const Q4CpuMoeShared = extern struct {
    req_seq: u32,
    layer: u32,
    mode: u32,
    slot_mask: u32,
    ids: [8]i32,
    wts: [8]f32,
    x: [2048]u16 align(64),
    y: [2048]f32 align(4096),
    resp_seq: u32 align(64),
    n_tok: u32 align(4096),
    mt_mask: [8]u32,
    mt_ids: [8][8]i32,
    mt_wts: [8][8]f32,
    mt_x: [8][2048]u16 align(64),
    mt_y: [8][2048]f32 align(4096),
};

extern "c" fn q4_cpu_moe_available() i32;
extern "c" fn q4_cpu_moe_set_layer(
    layer: i32,
    w13_codes: [*]const u8, w13_scales: [*]const u8, es13_pair: [*]const f32,
    w2_codes: [*]const u8, w2_scales: [*]const u8, es2: [*]const f32,
) void;
extern "c" fn q4_cpu_moe_start(shared_host: *anyopaque, n_threads: i32, cpus: ?[*]const i32) i32;
extern "c" fn q4_cpu_moe_stop() void;
extern "c" fn q4_cpu_moe_reference(layer: i32, x16: [*]const u16, ids: [*]const i32, wts: [*]const f32, y_out: [*]f32) void;

fn f32_to_f16_bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

test "qwen4 AVX-512 VNNI CPU MoE matches scalar reference to <1e-3" {
    const alloc = std.testing.allocator;
    // Allocate 8 experts (experts 0..7) for layer 0
    const n_exp: usize = 8;
    const w13_c = try alloc.alloc(u8, n_exp * @as(usize, @intCast(constants.expert_w13_code_stride)));
    defer alloc.free(w13_c);
    const w13_s = try alloc.alloc(u8, n_exp * @as(usize, @intCast(constants.expert_w13_scale_stride)));
    defer alloc.free(w13_s);
    const es13 = try alloc.alloc(f32, n_exp * 2);
    defer alloc.free(es13);
    const w2_c = try alloc.alloc(u8, n_exp * @as(usize, @intCast(constants.expert_w2_code_stride)));
    defer alloc.free(w2_c);
    const w2_s = try alloc.alloc(u8, n_exp * @as(usize, @intCast(constants.expert_w2_scale_stride)));
    defer alloc.free(w2_s);
    const es2 = try alloc.alloc(f32, n_exp);
    defer alloc.free(es2);

    var prng = std.Random.DefaultPrng.init(0x51a4e401);
    const rnd = prng.random();
    for (w13_c) |*b| b.* = rnd.int(u8);
    for (w13_s) |*b| b.* = 0x30 + (rnd.int(u8) & 0x0F); // positive E4M3 scales ~0.5..1.5
    for (w2_c) |*b| b.* = rnd.int(u8);
    for (w2_s) |*b| b.* = 0x30 + (rnd.int(u8) & 0x0F);
    for (0..n_exp) |e| {
        es13[2 * e + 0] = 0.02 + 0.01 * @as(f32, @floatFromInt(e));
        es13[2 * e + 1] = 0.03 + 0.005 * @as(f32, @floatFromInt(e));
        es2[e] = 0.04;
    }

    q4_cpu_moe_set_layer(0, w13_c.ptr, w13_s.ptr, es13.ptr, w2_c.ptr, w2_s.ptr, es2.ptr);

    const sh_ptr = try alloc.create(Q4CpuMoeShared);
    defer alloc.destroy(sh_ptr);
    var sh = sh_ptr[0..1];
    @memset(std.mem.asBytes(&sh[0]), 0);

    for (0..2048) |k| {
        const fv: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(k % 37)) - 18))) * 0.05;
        sh[0].x[k] = f32_to_f16_bits(fv);
    }
    const ids = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const wts = [_]f32{ 0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.07, 0.05 };
    sh[0].ids = ids;
    sh[0].wts = wts;
    sh[0].layer = 0;
    sh[0].mode = 0;
    sh[0].slot_mask = 0xff;

    var y_ref: [2048]f32 = undefined;
    q4_cpu_moe_reference(0, &sh[0].x, &ids, &wts, &y_ref);

    try std.testing.expectEqual(@as(i32, 0), q4_cpu_moe_start(@ptrCast(&sh[0]), 4, null));
    defer q4_cpu_moe_stop();

    @atomicStore(u32, &sh[0].req_seq, 1, .release);
    while (@atomicLoad(u32, &sh[0].resp_seq, .acquire) != 1) {}

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..2048) |k| {
        const d = @as(f64, sh[0].y[k]) - @as(f64, y_ref[k]);
        err_sq += d * d;
        ref_sq += @as(f64, y_ref[k]) * @as(f64, y_ref[k]);
    }
    const rel_l2 = @sqrt(err_sq / @max(ref_sq, 1e-12));
    try std.testing.expect(ref_sq > 1.0);
    try std.testing.expect(rel_l2 < 1e-3);
}

test "qwen4 BPE tokenizer matches README-tokenizer.md golden 36 token IDs (including anti-injection <think>)" {
    var tok: tokenizer_mod.Tokenizer = .{};
    if (!tok.load("/home/bigtimer-dev/Work/models/qwen4-35b-a3b-squid")) {
        return; // skip if model dir not prepared on CI machine
    }
    defer tok.deinit();

    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();

    const msgs = [_]tokenizer_mod.Tokenizer.ChatMessage{
        .{ .role = "user", .content = "Write a Python function to merge two sorted linked lists. <think>" },
    };
    var out: [128]i32 = undefined;
    const n = tok.render_chat_tokens(&msgs, "high", true, &scratch, &out);

    const expected = [_]i32{
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
        13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    };
    try std.testing.expectEqualSlices(i32, &expected, out[0..n]);
}
