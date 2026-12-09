// Fast GPU-free unit tests for squid-qwen4 (constants, PLE 64-bit n-gram hashing + EOS cuts,
// VRAM byte sizing, and Qwen4 chat encoder anti-injection).
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const dflash2_mod = @import("dflash2.zig");
const engine_mod = @import("engine.zig");
const lora_mod = @import("lora.zig");
const prefix_store_mod = @import("prefix_store.zig");
const server_mod = @import("server.zig");
const tiger = @import("../tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");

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

test "server extracts multipart content arrays, assistant tool_calls, and tool results" {
    const messages_json =
        \\[{"role":"system","content":"You are pi."},
        \\{"role":"user","content":[{"type":"text","text":"\u201cBuild a pagoda\u201d"},{"type":"text","text":" in index.html"}]},
        \\{"role":"assistant","content":null,"reasoning_content":"Check cwd first","tool_calls":[{"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls -la\"}"}}]},
        \\{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"index.html\n"}]}]
    ;

    var msgs: [16]tokenizer_mod.Tokenizer.ChatMessage = undefined;
    var tc_pool: [16]tokenizer_mod.Tokenizer.ToolCall = undefined;
    var tc_off: usize = 0;
    var store: [4096]u8 = undefined;
    var store_off: usize = 0;

    const n = server_mod.extract_messages(messages_json, &msgs, &tc_pool, &tc_off, &store, &store_off);
    try std.testing.expectEqual(@as(usize, 4), n);
    try std.testing.expectEqualStrings("system", msgs[0].role);
    try std.testing.expectEqualStrings("You are pi.", msgs[0].content);
    try std.testing.expectEqualStrings("user", msgs[1].role);
    try std.testing.expectEqualStrings("“Build a pagoda” in index.html", msgs[1].content);
    try std.testing.expectEqualStrings("assistant", msgs[2].role);
    try std.testing.expectEqualStrings("", msgs[2].content);
    try std.testing.expectEqualStrings("Check cwd first", msgs[2].reasoning);
    try std.testing.expectEqual(@as(usize, 1), msgs[2].tool_calls.len);
    try std.testing.expectEqualStrings("call_1", msgs[2].tool_calls[0].id);
    try std.testing.expectEqualStrings("bash", msgs[2].tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", msgs[2].tool_calls[0].arguments_json);
    try std.testing.expectEqualStrings("tool", msgs[3].role);
    try std.testing.expectEqualStrings("call_1", msgs[3].tool_call_id);
    try std.testing.expectEqualStrings("index.html\n", msgs[3].content);
}

test "server parses Qwen4 XML tool calls with schema-aware JSON typing" {
    const tools_json =
        \\[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
        \\{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array"}}}}},
        \\{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"number"},"limit":{"type":"integer"}}}}},
        \\{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]
    ;

    var items: [16][]const u8 = undefined;
    var schema_store: [4096]u8 = undefined;
    var schema_off: usize = 0;
    var param_entries: [64]server_mod.ToolParamEntry = undefined;
    var table: server_mod.ToolSchemaTable = .{ .entries = &param_entries };

    const n_tools = server_mod.extract_tools(tools_json, &items, &schema_store, &schema_off, &table);
    try std.testing.expectEqual(@as(usize, 4), n_tools);
    try std.testing.expectEqual(server_mod.ParamKind.string, table.lookup("write", "content"));
    try std.testing.expectEqual(server_mod.ParamKind.array, table.lookup("edit", "edits"));
    try std.testing.expectEqual(server_mod.ParamKind.number, table.lookup("read", "offset"));
    try std.testing.expectEqual(server_mod.ParamKind.integer, table.lookup("read", "limit"));

    var out_buf: [8192]u8 = undefined;
    var out_bw = tiger.ByteWriter.init(&out_buf);

    // 1. write(content) with JSON payload must STAY a JSON string!
    const write_xml = "\n<function=write>\n<parameter=path>\npkg.json\n</parameter>\n<parameter=content>\n{\"a\": 1}\n</parameter>\n</function>\n";
    const write_tc = server_mod.parse_qwen4_tool_call(write_xml, &table, &out_bw) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("write", write_tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"pkg.json\",\"content\":\"{\\\"a\\\": 1}\"}", write_tc.arguments_json);

    // 2. edit(edits) array + read(offset, limit) numbers must be emitted as JSON array/numbers!
    const edit_xml = "\n<function=edit>\n<parameter=path>\nindex.html\n</parameter>\n<parameter=edits>\n[{\"oldText\":\"a\",\"newText\":\"b\"}]\n</parameter>\n</function>\n";
    const edit_tc = server_mod.parse_qwen4_tool_call(edit_xml, &table, &out_bw) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("edit", edit_tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"index.html\",\"edits\":[{\"oldText\":\"a\",\"newText\":\"b\"}]}", edit_tc.arguments_json);

    const read_xml = "\n<function=read>\n<parameter=path>\nmain.zig\n</parameter>\n<parameter=offset>\n10\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n";
    const read_tc = server_mod.parse_qwen4_tool_call(read_xml, &table, &out_bw) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("read", read_tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"main.zig\",\"offset\":10,\"limit\":50}", read_tc.arguments_json);

    // 3. Literal </parameter> inside a bash command does not truncate prematurely
    const bash_xml = "\n<function=bash>\n<parameter=command>\necho '</parameter>' && ls\n</parameter>\n</function>\n";
    const bash_tc = server_mod.parse_qwen4_tool_call(bash_xml, &table, &out_bw) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("bash", bash_tc.name);
    try std.testing.expectEqualStrings("{\"command\":\"echo '</parameter>' && ls\"}", bash_tc.arguments_json);
}

test "qwen4 stream parser and chat renderer round-trip tool calls and reorder tool results" {
    var tok: tokenizer_mod.Tokenizer = .{};
    if (!tok.load("/home/bigtimer-dev/Work/models/qwen4-35b-a3b-squid")) {
        return;
    }
    defer tok.deinit();

    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();

    // Render with tools + multi-turn assistant tool_calls + out-of-order tool results
    const tools = [_][]const u8{
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}}",
    };
    const tcs = [_]tokenizer_mod.Tokenizer.ToolCall{
        .{ .id = "c1", .name = "bash", .arguments_json = "{\"command\":\"echo first\"}" },
        .{ .id = "c2", .name = "bash", .arguments_json = "{\"command\":\"echo second\"}" },
    };
    const msgs = [_]tokenizer_mod.Tokenizer.ChatMessage{
        .{ .role = "user", .content = "Run both." },
        .{ .role = "assistant", .content = "", .reasoning = "Running two commands.", .tool_calls = &tcs },
        .{ .role = "tool", .tool_call_id = "c2", .content = "SECOND_OUT" },
        .{ .role = "tool", .tool_call_id = "c1", .content = "FIRST_OUT" },
    };

    var out: [2048]i32 = undefined;
    const n = tok.render_chat_tokens_with_tools(&msgs, &tools, "high", true, &scratch, &out);
    try std.testing.expect(n > 50);

    // Decode rendered tokens to verify <tools>, <tool_call>, and reordered FIRST_OUT before SECOND_OUT
    var dec_buf: [16384]u8 = undefined;
    var dec_bw = tiger.ByteWriter.init(&dec_buf);
    for (out[0..n]) |tid| {
        _ = dec_bw.try_append_slice(tok.token_bytes(tid));
    }
    const rendered = dec_bw.slice();
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<tools>\n{\"type\":\"function\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<tool_call>\n<function=bash>\n<parameter=command>\necho first\n</parameter>\n</function>\n</tool_call>") != null);
    const first_pos = std.mem.indexOf(u8, rendered, "FIRST_OUT") orelse return error.TestUnexpectedResult;
    const second_pos = std.mem.indexOf(u8, rendered, "SECOND_OUT") orelse return error.TestUnexpectedResult;
    try std.testing.expect(first_pos < second_pos);

    // Stream-parse a generated assistant response containing <think>, content, and <tool_call>
    var gen_ids: [256]i32 = undefined;
    var gen_len: usize = 0;
    tok.encode_segment("Checking files.</think>Sure!<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call><|im_end|>", true, &scratch, &gen_ids, &gen_len);

    var param_entries: [8]server_mod.ToolParamEntry = undefined;
    var table: server_mod.ToolSchemaTable = .{ .entries = &param_entries };
    table.add("bash", "command", .string);

    var content_buf: [1024]u8 = undefined;
    var reason_buf: [1024]u8 = undefined;
    var tool_raw_buf: [1024]u8 = undefined;
    var tool_store_buf: [1024]u8 = undefined;
    var prng: u64 = 12345;
    var parser = server_mod.Qwen4StreamParser.init(&tok, true, &table, &content_buf, &reason_buf, &tool_raw_buf, &tool_store_buf, &prng);

    var stopped = false;
    var completed_calls: usize = 0;
    for (gen_ids[0..gen_len]) |tid| {
        const ev = parser.feed(tid);
        if (ev.completed_tool_idx != null) completed_calls += 1;
        if (ev.stop) {
            stopped = true;
            break;
        }
    }
    try std.testing.expect(stopped);
    try std.testing.expectEqual(@as(usize, 1), completed_calls);
    try std.testing.expectEqual(@as(usize, 1), parser.tool_call_count);
    try std.testing.expectEqualStrings("Checking files.", parser.reasoning_writer.slice());
    try std.testing.expectEqualStrings("Sure!", parser.content_writer.slice());
    try std.testing.expectEqualStrings("bash", parser.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", parser.tool_calls[0].arguments_json);
}

fn expectPretokPieces(input: []const u8, expected: []const []const u8) !void {
    var pos: usize = 0;
    var idx: usize = 0;
    while (pos < input.len) {
        const end = tokenizer_mod.Tokenizer.next_pretok_piece(input, pos);
        try std.testing.expect(end > pos);
        try std.testing.expect(idx < expected.len);
        try std.testing.expectEqualStrings(expected[idx], input[pos..end]);
        pos = end;
        idx += 1;
    }
    try std.testing.expectEqual(expected.len, idx);
}

test "qwen4 pre-tokenizer matches tokenization_qwen4.py pat_str" {
    // Paths: leading '/', '-', '.' attach to the following word
    try expectPretokPieces(
        "/home/bigtimer-dev/Work/sakura-pagoda-garden/index.html",
        &.{ "/home", "/bigtimer", "-dev", "/Work", "/sakura", "-pagoda", "-garden", "/index", ".html" },
    );
    // Code: '.', '(', '_' attach to following letters; punctuation + trailing newline stay grouped; digits split
    try expectPretokPieces(
        "pData.push(p); Math.min(x, 0.05);\n",
        &.{ "pData", ".push", "(p", ");", " Math", ".min", "(x", ",", " ", "0", ".", "0", "5", ");\n" },
    );
    // Contractions (case-insensitive)
    try expectPretokPieces(
        "it's DON'T they'll",
        &.{ "it", "'s", " DON", "'T", " they", "'ll" },
    );
    // Indentation: \s+(?!\S) leaves 1 space before word or punctuation
    try expectPretokPieces(
        "   foo   // bar\n  5",
        &.{ "  ", " foo", "  ", " //", " bar", "\n", " ", " ", "5" },
    );
    // Non-ASCII letters (sōrin) and non-ASCII punctuation (—)
    try expectPretokPieces(
        "sōrin — hello",
        &.{ "sōrin", " —", " hello" },
    );

    // If Qwen4 tokenizer.json is present locally, verify merged vocab IDs are actually emitted
    var tok: tokenizer_mod.Tokenizer = .{};
    if (!tok.load("/home/bigtimer-dev/Work/models/qwen4-35b-a3b-squid")) {
        return;
    }
    defer tok.deinit();
    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();

    var ids: [64]i32 = undefined;
    var n: usize = 0;
    tok.encode_segment("/home/index.html", false, &scratch, &ids, &n);
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(@as(i32, 17674), ids[0]); // "/home"
    try std.testing.expectEqual(@as(i32, 2480), ids[2]); // ".html"

    n = 0;
    tok.encode_segment("pData.push(p) Math.min", false, &scratch, &ids, &n);
    var has_push = false;
    var has_lp = false;
    var has_min = false;
    for (ids[0..n]) |id| {
        if (id == 2470) has_push = true; // ".push"
        if (id == 1250) has_lp = true; // "(p"
        if (id == 4217) has_min = true; // ".min"
    }
    try std.testing.expect(has_push);
    try std.testing.expect(has_lp);
    try std.testing.expect(has_min);
}

test "qwen4 vision smart_resize plan, base64_decode, PNG probe, and multipart image parsing" {
    // 1. smart_resize exact multiples of 32 and token cap
    const p1 = vision_mod.plan(640, 480, 1600);
    try std.testing.expectEqual(@as(u32, 640), p1.tw);
    try std.testing.expectEqual(@as(u32, 480), p1.th);
    try std.testing.expectEqual(@as(u32, 40), p1.gw);
    try std.testing.expectEqual(@as(u32, 30), p1.gh);
    try std.testing.expectEqual(@as(u32, 20), p1.mw);
    try std.testing.expectEqual(@as(u32, 15), p1.mh);
    try std.testing.expectEqual(@as(u32, 300), p1.tokens);

    // Upscale tiny image to meet min_pixels=65536 (64 tokens)
    const p_small = vision_mod.plan(32, 32, 1600);
    try std.testing.expectEqual(@as(u32, 256), p_small.tw);
    try std.testing.expectEqual(@as(u32, 256), p_small.th);
    try std.testing.expectEqual(@as(u32, 64), p_small.tokens);

    // Downscale huge 4K image to stay within max_tokens=1600
    const p_4k = vision_mod.plan(3840, 2160, 1600);
    try std.testing.expect(p_4k.tokens <= 1600 and p_4k.tokens > 1000);
    try std.testing.expectEqual(@as(u32, 0), p_4k.tw % 32);
    try std.testing.expectEqual(@as(u32, 0), p_4k.th % 32);

    // 2. Base64 decode + probe a minimal valid 1x1 red PNG
    const png_1x1_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    var raw_buf: [256]u8 = undefined;
    const raw_n = vision_mod.base64_decode(png_1x1_b64, &raw_buf) orelse return error.TestUnexpectedResult;
    switch (vision_mod.probe(raw_buf[0..raw_n])) {
        .ok => |d| {
            try std.testing.expectEqual(@as(u32, 1), d.w);
            try std.testing.expectEqual(@as(u32, 1), d.h);
        },
        else => return error.TestUnexpectedResult,
    }

    // 3. OpenAI multipart image_url parsing + token rendering
    const req_msgs =
        "[{\"role\":\"user\",\"content\":[" ++
        "{\"type\":\"text\",\"text\":\"Look at this:\"}," ++
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," ++ png_1x1_b64 ++ "\"}}," ++
        "{\"type\":\"text\",\"text\":\" What color is it?\"}" ++
        "]}]";
    var msgs: [4]tokenizer_mod.Tokenizer.ChatMessage = undefined;
    var tcs: [4]tokenizer_mod.Tokenizer.ToolCall = undefined;
    var tc_off: usize = 0;
    var parts: [16]tokenizer_mod.Tokenizer.ContentPart = undefined;
    var parts_off: usize = 0;
    var store: [4096]u8 = undefined;
    var store_off: usize = 0;
    var img_bytes: [4096]u8 = undefined;
    var img_refs: [4]vision_mod.ImageRef = undefined;
    var ic: server_mod.ImageCollector = .{
        .max_tokens = 1600,
        .bytes_buf = &img_bytes,
        .refs = &img_refs,
    };
    const nm = server_mod.extract_messages_with_images(req_msgs, &msgs, &tcs, &tc_off, &parts, &parts_off, &store, &store_off, &ic);
    try std.testing.expect(ic.err == null);
    try std.testing.expectEqual(@as(usize, 1), nm);
    try std.testing.expectEqual(@as(usize, 1), ic.count);
    try std.testing.expectEqual(@as(usize, 3), msgs[0].parts.len);
    try std.testing.expect(!msgs[0].parts[0].is_image);
    try std.testing.expect(msgs[0].parts[1].is_image);
    try std.testing.expect(!msgs[0].parts[2].is_image);

    var tok: tokenizer_mod.Tokenizer = .{};
    if (!tok.load("/home/bigtimer-dev/Work/models/qwen4-35b-a3b-squid")) return;
    defer tok.deinit();
    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();
    var ids: [512]i32 = undefined;
    const n_tok = tok.render_chat_tokens_with_tools_and_images(msgs[0..nm], &.{}, ic.refs[0..ic.count], "off", true, &scratch, &ids);
    try std.testing.expect(n_tok > ic.refs[0].tokens);
    const s = ic.refs[0].start;
    try std.testing.expectEqual(constants.vision_start_token_id, ids[s - 1]);
    try std.testing.expectEqual(constants.image_token_id, ids[s]);
    try std.testing.expectEqual(constants.image_token_id, ids[s + ic.refs[0].tokens - 1]);
    try std.testing.expectEqual(constants.vision_end_token_id, ids[s + ic.refs[0].tokens]);
}

test "ThinkGuard enforces thinking budget and catches repeating n-gram loops" {
    // 1. Budget cap triggers cleanly once and never re-triggers after </think>
    var g_budget = engine_mod.ThinkGuard.init(true, 10, true);
    for (0..9) |k| {
        g_budget.observe(@intCast(100 + k));
        try std.testing.expect(!g_budget.should_force_close());
    }
    g_budget.observe(109);
    try std.testing.expect(g_budget.should_force_close());
    try std.testing.expectEqual(engine_mod.ThinkCutReason.budget, g_budget.cut_reason);
    try std.testing.expect(!g_budget.should_force_close()); // never fires twice
    g_budget.observe(constants.think_close_id);
    try std.testing.expect(!g_budget.in_think);

    // 2. Non-repeating tokens inside <think> do NOT trigger loop detector
    var g_clean = engine_mod.ThinkGuard.init(true, 0, true);
    for (0..300) |k| {
        g_clean.observe(@intCast(1000 + k));
        try std.testing.expect(!g_clean.should_force_close());
    }
    try std.testing.expectEqual(engine_mod.ThinkCutReason.none, g_clean.cut_reason);

    // 3. Exact 16-token repeating phrase triggers loop detector by the 4th repetition
    var g_loop = engine_mod.ThinkGuard.init(true, 0, true);
    var triggered = false;
    var step: usize = 0;
    while (step < 128) : (step += 1) {
        g_loop.observe(@intCast(500 + (step % 16)));
        if (g_loop.should_force_close()) {
            triggered = true;
            break;
        }
    }
    try std.testing.expect(triggered);
    try std.testing.expectEqual(engine_mod.ThinkCutReason.loop, g_loop.cut_reason);
    try std.testing.expect(step < 80); // triggers promptly on 4th repeat (<= 64 tokens)
}

test "lora adapter_config.json number parsing" {
    const sample =
        \\{
        \\  "lora_alpha": 16,
        \\  "lora_dropout": 0,
        \\  "r": 8,
        \\  "target_modules": ".*layers\\.39\\.self_attn\\.(q_proj|v_proj)$"
        \\}
    ;
    try std.testing.expectEqual(@as(?f64, 8.0), lora_mod.parse_json_number(sample, "r"));
    try std.testing.expectEqual(@as(?f64, 16.0), lora_mod.parse_json_number(sample, "lora_alpha"));
    try std.testing.expectEqual(@as(?f64, null), lora_mod.parse_json_number(sample, "missing_key"));
    try std.testing.expectEqual(@as(u64, 0), lora_mod.LoraAdapter.predict_vram_bytes(.{}));
    try std.testing.expect(lora_mod.LoraAdapter.predict_vram_bytes(.{ .path = "/tmp/pi-lora" }) > 0);
}

test "parse_json_str handles invalid UTF-16 surrogate pairs without underflow" {
    var out: [64]u8 = undefined;
    var pos: usize = 0;
    const n1 = tokenizer_mod.parse_json_str("\"\\uD800\\u0041\"", &pos, &out);
    try std.testing.expect(n1 > 0);
    // Valid surrogate pair U+1F600 = \uD83D\uDE00 -> 4-byte UTF-8 F0 9F 98 80
    pos = 0;
    const n2 = tokenizer_mod.parse_json_str("\"\\uD83D\\uDE00\"", &pos, &out);
    try std.testing.expectEqualSlices(u8, "\xf0\x9f\x98\x80", out[0..n2]);
}

test "lora path resolution and rank>64 rejection" {
    var st_buf: [1024]u8 = undefined;
    var cfg_buf: [1024]u8 = undefined;
    const p_dir = lora_mod.resolve_paths("/tmp/my-lora/", &st_buf, &cfg_buf).?;
    try std.testing.expectEqualStrings("/tmp/my-lora/adapter_model.safetensors", std.mem.span(p_dir.st_z));
    try std.testing.expectEqualStrings("/tmp/my-lora/adapter_config.json", std.mem.span(p_dir.cfg_z));

    const p_file = lora_mod.resolve_paths("/tmp/my-lora/custom.safetensors", &st_buf, &cfg_buf).?;
    try std.testing.expectEqualStrings("/tmp/my-lora/custom.safetensors", std.mem.span(p_file.st_z));
    try std.testing.expectEqualStrings("/tmp/my-lora/adapter_config.json", std.mem.span(p_file.cfg_z));

    const ok_cfg = lora_mod.parse_adapter_config("{\"r\": 8, \"lora_alpha\": 16}").?;
    try std.testing.expectEqual(@as(u32, 8), ok_cfg.r);
    try std.testing.expectEqual(@as(f32, 16.0), ok_cfg.alpha);
    try std.testing.expectEqual(@as(?lora_mod.AdapterConfig, null), lora_mod.parse_adapter_config("{\"r\": 128, \"lora_alpha\": 16}"));
    try std.testing.expectEqual(@as(?lora_mod.AdapterConfig, null), lora_mod.parse_adapter_config("{\"r\": 0, \"lora_alpha\": 16}"));
    try std.testing.expectEqual(@as(?lora_mod.AdapterConfig, null), lora_mod.parse_adapter_config("{\"r\": 8.5, \"lora_alpha\": 16}"));
}

test "prefix_store rejects corrupt .q4kv headers safely" {
    var dir_buf: [128]u8 = undefined;
    const dir_s = std.fmt.bufPrint(&dir_buf, "/tmp/q4_ut_ps_{d}\x00", .{tiger.getpid()}) catch unreachable;
    const dir_z: [*:0]const u8 = @ptrCast(dir_s.ptr);
    _ = tiger.mkdir(dir_z, 0o755);

    const fp: u64 = 0x123456789ABCDEF0;
    var file_buf: [256]u8 = undefined;
    const file_s = std.fmt.bufPrint(&file_buf, "/tmp/q4_ut_ps_{d}/q4_{x:0>16}_slot_00.q4kv\x00", .{ tiger.getpid(), fp }) catch unreachable;
    const file_z: [*:0]const u8 = @ptrCast(file_s.ptr);

    var bad_hdr: prefix_store_mod.FileHeader = .{
        .fingerprint = fp,
        .seq_pos = 99_999_999,
        .payload_bytes = 4096,
    };
    const fd = tiger.open(file_z, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
    try std.testing.expect(fd >= 0);
    _ = tiger.write_fd_exact(fd, std.mem.asBytes(&bad_hdr));
    _ = tiger.close(fd);
    defer _ = tiger.unlink(file_z);

    var ps: prefix_store_mod.PrefixStore = .{};
    ps.init(fp, 0, dir_s[0 .. dir_s.len - 1]);
    defer ps.deinit();
    try std.testing.expect(!ps.slots[0].used);
}

test "M6 suffix automaton exact longest-suffix match, recency, periodic overlap, and rollback" {
    var sam: engine_mod.PromptLookupIndex = .{};
    sam.init();
    defer sam.deinit();

    // 1. No match on distinct tokens
    const prefix1 = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
    for (prefix1) |t| sam.push(t);
    try std.testing.expectEqual(@as(u32, 0), sam.query_longest(4).match_len);

    // 2. Exact longest suffix match + continuation
    // Push [20, 30, 40, 50] -> longest prior suffix is length 4 ending at pos 5 (continuation: 60, 70, 80, 90)
    const q1 = [_]i32{ 20, 30, 40, 50 };
    for (q1) |t| sam.push(t);
    const r1 = sam.query_longest(4);
    try std.testing.expectEqual(@as(u32, 4), r1.match_len);
    var d1: [4]i32 = @splat(0);
    sam.fill_drafts(r1.cand_pos, &d1);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 60, 70, 80, 90 }, &d1);

    // 3. Recency preference: push different continuation [999, 888, 777], then re-query [20, 30, 40, 50]
    for ([_]i32{ 999, 888, 777, 111, 20, 30, 40, 50 }) |t| sam.push(t);
    const r2 = sam.query_longest(4);
    try std.testing.expectEqual(@as(u32, 4), r2.match_len);
    var d2: [3]i32 = @splat(0);
    sam.fill_drafts(r2.cand_pos, &d2);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 999, 888, 777 }, &d2);

    // 4. Long-range >8K distance match (verifies full-128K range beyond old 8K window!)
    var tok: i32 = 10000;
    while (tok < 20000) : (tok += 1) sam.push(tok);
    // Re-trigger the very first 6 tokens [10, 20, 30, 40, 50, 60] from >10K tokens ago!
    for ([_]i32{ 10, 20, 30, 40, 50, 60 }) |t| sam.push(t);
    const r_far = sam.query_longest(4);
    try std.testing.expectEqual(@as(u32, 6), r_far.match_len);
    var d_far: [4]i32 = @splat(0);
    sam.fill_drafts(r_far.cand_pos, &d_far);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 70, 80, 90, 100 }, &d_far);

    // 5. Rollback safety: roll back to right after q1 (len 14) -> must restore exact pre-999 match!
    sam.rollback(14);
    try std.testing.expectEqual(@as(u32, 14), sam.count);
    const r_rb = sam.query_longest(4);
    try std.testing.expectEqual(@as(u32, 4), r_rb.match_len);
    var d_rb: [4]i32 = @splat(0);
    sam.fill_drafts(r_rb.cand_pos, &d_rb);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 60, 70, 80, 90 }, &d_rb);

    // 6. Periodic self-overlap continuation: [5, 6, 7, 5, 6, 7, 5, 6] -> predicts [7, 5, 6, 7, 5, 6, 7]
    sam.reset();
    for ([_]i32{ 5, 6, 7, 5, 6, 7, 5, 6 }) |t| sam.push(t);
    const r_per = sam.query_longest(4);
    try std.testing.expectEqual(@as(u32, 5), r_per.match_len);
    var d_per: [7]i32 = @splat(0);
    sam.fill_drafts(r_per.cand_pos, &d_per);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 7, 5, 6, 7, 5, 6, 7 }, &d_per);
}

test "M4 online adaptive verify width {2,4,7} and T_hat/p_hat calibration" {
    var df2: dflash2_mod.DFlash2 = .{};
    // High greedy confidence -> K=7
    const hi_conf = [dflash2_mod.gamma]f32{ 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90 };
    try std.testing.expectEqual(@as(u32, 7), df2.choose_adaptive_k(&hi_conf, 7, false));
    // Low greedy confidence -> K=2
    const lo_conf = [dflash2_mod.gamma]f32{ 0.35, 0.30, 0.25, 0.20, 0.20, 0.20, 0.20 };
    try std.testing.expectEqual(@as(u32, 2), df2.choose_adaptive_k(&lo_conf, 7, false));
    // Medium greedy confidence (strong first 4, weak tail 5..7) -> K=4 intermediate tier!
    const mid_conf = [dflash2_mod.gamma]f32{ 0.95, 0.95, 0.92, 0.90, 0.20, 0.15, 0.15 };
    try std.testing.expectEqual(@as(u32, 4), df2.choose_adaptive_k(&mid_conf, 7, false));

    // Online latency observation anchors unvisited widths proportionally
    df2.record_adaptive_obs(8, 7, 6, &hi_conf, false, 18.75); // 2x faster GPU than default 37.5 ms
    try std.testing.expectApproxEqAbs(@as(f32, 18.75), df2.t_hat_ms[8], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 11.5), df2.t_hat_ms[3], 0.05);
    try std.testing.expectApproxEqAbs(@as(f32, 14.75), df2.t_hat_ms[5], 0.05);
}

test "R1 1-fork tree topology, causal masks, QSA phys mapping, and exact PLE ancestor hashing" {
    // 1. Check all 11 optimal (fork_pos, trunk_len) 1-fork tree configurations (T >= 4, T - f >= 7 - T)
    const configs = [_][2]u32{
        .{ 0, 4 }, .{ 0, 5 }, .{ 0, 6 },
        .{ 1, 4 }, .{ 1, 5 }, .{ 1, 6 },
        .{ 2, 5 }, .{ 2, 6 },
        .{ 3, 5 }, .{ 3, 6 },
        .{ 4, 6 }, .{ 5, 6 },
    };
    for (configs) |pair| {
        const f = pair[0];
        const T = pair[1];
        const b0 = T + 1;
        const m = cuda.CTreeMeta.init_fork(f, T, 0.25);
        try std.testing.expect(m.is_forked());
        try std.testing.expectEqual(@as(i32, @intCast(f)), m.fork_pos);
        try std.testing.expectEqual(@as(i32, @intCast(T)), m.trunk_len);
        try std.testing.expectEqual(@as(i32, @intCast(7 - T)), m.branch_len);

        // Trunk invariants: slots 0..T
        for (0..T + 1) |t| {
            try std.testing.expectEqual(@as(i8, if (t == 0) -1 else @intCast(t - 1)), m.parent[t]);
            try std.testing.expectEqual(@as(i8, @intCast(t)), m.pos_off[t]);
            try std.testing.expectEqual(@as(i8, if (t == 0) -1 else @intCast(t - 1)), m.lat_step[t]);
            const exp_mask: u8 = @intCast((@as(u16, 1) << @intCast(t + 1)) - 1);
            try std.testing.expectEqual(exp_mask, m.attn_mask[t]);
        }
        // Branch invariants: slots b0..7 NEVER attend to non-ancestor trunk slots [f+1..T]
        for (b0..8) |s| {
            const j = s - b0;
            try std.testing.expectEqual(@as(i8, if (j == 0) @intCast(f) else @intCast(s - 1)), m.parent[s]);
            try std.testing.expectEqual(@as(i8, @intCast(f + 1 + j)), m.pos_off[s]);
            try std.testing.expectEqual(@as(i8, @intCast(f + j)), m.lat_step[s]);
            // Must attend to 0..f
            for (0..f + 1) |anc| {
                try std.testing.expect(((m.attn_mask[s] >> @intCast(anc)) & 1) == 1);
            }
            // Must NEVER attend to trunk f+1..T
            for (f + 1..T + 1) |non_anc| {
                try std.testing.expect(((m.attn_mask[s] >> @intCast(non_anc)) & 1) == 0);
            }
            // Must attend to branch ancestors b0..s, never future s+1..7
            for (b0..8) |bs| {
                const bit = (m.attn_mask[s] >> @intCast(bs)) & 1;
                try std.testing.expectEqual(@as(u8, if (bs <= s) 1 else 0), bit);
            }
        }
        // Check QSA tree_phys_pos across all 4 base_kv % 4 alignments
        for ([_]i32{ 4096, 4097, 4098, 4099 }) |base_kv| {
            // Committed tokens < base_kv stay unchanged
            try std.testing.expectEqual(base_kv - 1, dflash2_mod.tree_phys_pos(base_kv - 1, base_kv, @intCast(f), @intCast(b0)));
            // Shared prefix 0..f stays at base_kv + 0..f
            for (0..f + 1) |k| {
                const ki: i32 = @intCast(k);
                try std.testing.expectEqual(base_kv + ki, dflash2_mod.tree_phys_pos(base_kv + ki, base_kv, @intCast(f), @intCast(b0)));
            }
            // Branch depth f+1+j maps to base_kv + b0 + j (disjoint from f+1..T!)
            for (0..(7 - T)) |j| {
                const ji: i32 = @intCast(j);
                const gpos = base_kv + @as(i32, @intCast(f)) + 1 + ji;
                const phys = dflash2_mod.tree_phys_pos(gpos, base_kv, @intCast(f), @intCast(b0));
                try std.testing.expectEqual(base_kv + @as(i32, @intCast(b0)) + ji, phys);
            }
        }
    }

    // 2. Exact PLE n-gram hashing parity on branch slots (including EOS boundary right at fork!)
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

    const test_cases = [_]struct { prev: [2]i32, toks: [8]i32, f: u32, T: u32 }{
        .{ .prev = .{ 11, 22 }, .toks = .{ 100, 101, 102, 103, 104, 201, 202, 203 }, .f = 0, .T = 4 },
        .{ .prev = .{ 11, 22 }, .toks = .{ 100, 101, 102, 103, 104, 201, 202, 203 }, .f = 1, .T = 4 },
        .{ .prev = .{ 11, 248044 }, .toks = .{ 100, 101, 102, 103, 104, 105, 201, 202 }, .f = 0, .T = 5 },
        .{ .prev = .{ 11, 22 }, .toks = .{ 100, 248044, 102, 103, 104, 105, 201, 202 }, .f = 1, .T = 5 },
        .{ .prev = .{ 11, 22 }, .toks = .{ 100, 101, 102, 103, 104, 105, 106, 201 }, .f = 4, .T = 6 },
    };
    for (test_cases) |tc| {
        const b0 = tc.T + 1;
        const b_len = 8 - b0;
        // Reference: hash true sequential path [toks[0..f+1], toks[b0..8]]
        var seq_toks: [8]i32 = undefined;
        var seq_len: usize = 0;
        for (0..tc.f + 1) |i| {
            seq_toks[seq_len] = tc.toks[i];
            seq_len += 1;
        }
        for (b0..8) |i| {
            seq_toks[seq_len] = tc.toks[i];
            seq_len += 1;
        }
        var p_ref = tc.prev;
        var rows_ref: [8 * 16]i64 = undefined;
        qwen4_ple_hash_tokens(&cfg, &seq_toks, @intCast(seq_len), &p_ref, 0, &rows_ref);

        // Tree helper: hash branch [b0..8] starting from branch_ple_prev_ctx
        var p_br = dflash2_mod.branch_ple_prev_ctx(tc.prev, &tc.toks, tc.f);
        var rows_br: [8 * 16]i64 = undefined;
        qwen4_ple_hash_tokens(&cfg, tc.toks[b0..].ptr, @intCast(b_len), &p_br, 0, &rows_br);

        const ref_branch_off = (tc.f + 1) * 16;
        try std.testing.expectEqualSlices(i64, rows_ref[ref_branch_off .. ref_branch_off + b_len * 16], rows_br[0 .. b_len * 16]);
    }
}

test "R1 exact greedy 1-fork tree verification matches non-tree autoregressive parity" {
    const stop_id: i32 = 99999;
    // Tree: fork_pos=1, T=4 (trunk slots 0..4, branch slots 5,6,7 with parent(5)=1)
    // Trunk tokens:  [10, 11, 12, 13, 14]
    // Branch tokens: [10, 11] -> [22, 23, 24]
    const tree = cuda.CTreeMeta.init_fork(1, 4, 0.30);
    const vtoks = [_]i32{ 10, 11, 12, 13, 14, 22, 23, 24 };

    // Case 1: Full trunk accept (sampled[0..4] = 11, 12, 13, 14, bonus=15)
    const s_trunk = [_]i32{ 11, 12, 13, 14, 15, 99, 99, 99 };
    const r1 = dflash2_mod.verify_greedy_tree(&vtoks, &s_trunk, &tree, stop_id);
    try std.testing.expect(!r1.accepted_branch);
    try std.testing.expectEqual(@as(u32, 4), r1.n_accept);
    try std.testing.expectEqual(@as(i32, 15), r1.bonus_tok);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 11, 12, 13, 14 }, r1.committed_drafts[0..r1.n_accept]);

    // Case 2: Trunk rejects at fork_pos=1 (sampled[1]=22 != 12), matches branch root 22 + full branch (23, 24) + bonus=25!
    const s_br_full = [_]i32{ 11, 22, 99, 99, 99, 23, 24, 25 };
    const r2 = dflash2_mod.verify_greedy_tree(&vtoks, &s_br_full, &tree, stop_id);
    try std.testing.expect(r2.accepted_branch);
    try std.testing.expectEqual(@as(u32, 4), r2.n_accept); // 11 + 22, 23, 24
    try std.testing.expectEqual(@as(u32, 3), r2.branch_accept);
    try std.testing.expectEqual(@as(i32, 25), r2.bonus_tok);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 11, 22, 23, 24 }, r2.committed_drafts[0..r2.n_accept]);

    // Case 3: Branch partial accept (22, 23 accepted, sampled[6]=77 != 24 -> bonus=77)
    const s_br_part = [_]i32{ 11, 22, 99, 99, 99, 23, 77, 88 };
    const r3 = dflash2_mod.verify_greedy_tree(&vtoks, &s_br_part, &tree, stop_id);
    try std.testing.expect(r3.accepted_branch);
    try std.testing.expectEqual(@as(u32, 3), r3.n_accept); // 11 + 22, 23
    try std.testing.expectEqual(@as(u32, 2), r3.branch_accept);
    try std.testing.expectEqual(@as(i32, 77), r3.bonus_tok);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 11, 22, 23 }, r3.committed_drafts[0..r3.n_accept]);

    // Case 4: Trunk rejects at fork_pos=1 with token 55 (neither 12 nor 22) -> no branch, bonus=55
    const s_miss = [_]i32{ 11, 55, 99, 99, 99, 23, 24, 25 };
    const r4 = dflash2_mod.verify_greedy_tree(&vtoks, &s_miss, &tree, stop_id);
    try std.testing.expect(!r4.accepted_branch);
    try std.testing.expectEqual(@as(u32, 1), r4.n_accept);
    try std.testing.expectEqual(@as(i32, 55), r4.bonus_tok);

    // Case 5: Stop token inside branch halts cleanly at stop token
    const vtoks_eos = [_]i32{ 10, 11, 12, 13, 14, 22, stop_id, 24 };
    const s_br_eos = [_]i32{ 11, 22, 99, 99, 99, stop_id, 24, 25 };
    const r5 = dflash2_mod.verify_greedy_tree(&vtoks_eos, &s_br_eos, &tree, stop_id);
    try std.testing.expect(r5.accepted_branch);
    try std.testing.expectEqual(@as(u32, 3), r5.n_accept); // 11, 22, stop_id
    try std.testing.expectEqual(@as(u32, 2), r5.branch_accept);
    try std.testing.expectEqual(stop_id, r5.bonus_tok);
}

test "R1 Traversal Verification (arXiv:2505.12398) has exact analytical TVD < 1e-12 (1-step and 2-step Block+Traversal)" {
    // Part A: Exact 1-step 2-draft Traversal Verification with sampling without replacement (y1 ~ q1, y2 ~ q2(.|y1))
    const V = 6;
    const cases = [_]struct { p: [V]f64, q1: [V]f64 }{
        // Bimodal target, skewed draft
        .{ .p = .{ 0.40, 0.35, 0.15, 0.06, 0.03, 0.01 }, .q1 = .{ 0.30, 0.45, 0.10, 0.10, 0.05, 0.00 } },
        // Heavily mismatched support (zeros in both p and q1)
        .{ .p = .{ 0.00, 0.50, 0.30, 0.00, 0.15, 0.05 }, .q1 = .{ 0.40, 0.20, 0.00, 0.30, 0.10, 0.00 } },
        // Near-deterministic q1 with mass 0.99 on one token
        .{ .p = .{ 0.25, 0.25, 0.25, 0.15, 0.05, 0.05 }, .q1 = .{ 0.99, 0.004, 0.003, 0.002, 0.001, 0.00 } },
        // Identical p == q1
        .{ .p = .{ 0.30, 0.25, 0.20, 0.15, 0.07, 0.03 }, .q1 = .{ 0.30, 0.25, 0.20, 0.15, 0.07, 0.03 } },
        // Flat uniform target, peaked draft
        .{ .p = .{ 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0 }, .q1 = .{ 0.55, 0.35, 0.05, 0.03, 0.02, 0.00 } },
    };

    for (cases) |tc| {
        var r1: [V]f64 = undefined;
        var z1: f64 = 0.0;
        for (0..V) |x| {
            r1[x] = @max(0.0, tc.p[x] - tc.q1[x]);
            z1 += r1[x];
        }
        var p_res: [V]f64 = @splat(0.0);
        if (z1 > 0.0) {
            for (0..V) |x| p_res[x] = r1[x] / z1;
        }

        var out_p: [V]f64 = @splat(0.0);
        for (0..V) |y1| {
            const py1 = tc.q1[y1];
            if (py1 <= 0.0) continue;
            const alpha1 = @min(1.0, tc.p[y1] / py1);
            // Stage 1 accept
            out_p[y1] += py1 * alpha1;
            // Stage 1 reject -> Stage 2 verify y2 ~ q2(. | y1) against p_res
            const rej1 = py1 * (1.0 - alpha1);
            if (rej1 <= 0.0) continue;

            const rem = 1.0 - py1;
            var q2: [V]f64 = @splat(0.0);
            if (rem > 1e-12) {
                for (0..V) |x| {
                    if (x != y1) q2[x] = tc.q1[x] / rem;
                }
            }
            var r2: [V]f64 = undefined;
            var z2: f64 = 0.0;
            for (0..V) |x| {
                r2[x] = @max(0.0, p_res[x] - q2[x]);
                z2 += r2[x];
            }
            for (0..V) |y2| {
                const py2 = q2[y2];
                if (py2 <= 0.0) continue;
                const alpha2 = @min(1.0, p_res[y2] / py2);
                // Stage 2 accept
                out_p[y2] += rej1 * py2 * alpha2;
                // Stage 2 reject -> sample from norm(r2)
                const rej2 = rej1 * py2 * (1.0 - alpha2);
                if (rej2 > 0.0 and z2 > 0.0) {
                    for (0..V) |x| out_p[x] += rej2 * (r2[x] / z2);
                }
            }
        }
        var tvd: f64 = 0.0;
        for (0..V) |x| tvd += @abs(out_p[x] - tc.p[x]);
        tvd *= 0.5;
        try std.testing.expect(tvd < 1e-12);
    }

    // Part B: Exact 2-step 1-fork Block Verification + Traversal Verification composition!
    // Tree at fork_pos=0: trunk (y1, z1) of length 2, branch (y2, z2) of length 2 with y2 ~ q2(. | y1).
    // Check FULL JOINT DISTRIBUTION P(X1=a, X2=b) against exact target p1(a) * p2(b | a) -> TVD < 1e-12!
    const W = 4;
    const p1 = [W]f64{ 0.42, 0.33, 0.18, 0.07 };
    const q1 = [W]f64{ 0.30, 0.48, 0.14, 0.08 };
    // Non-Markovian / context-dependent step-2 target p2[a][b] and draft q2_step[a][b]
    const p2 = [W][W]f64{
        .{ 0.50, 0.25, 0.15, 0.10 },
        .{ 0.10, 0.55, 0.25, 0.10 },
        .{ 0.20, 0.20, 0.40, 0.20 },
        .{ 0.05, 0.15, 0.30, 0.50 },
    };
    const q2_step = [W][W]f64{
        .{ 0.35, 0.40, 0.15, 0.10 },
        .{ 0.25, 0.35, 0.30, 0.10 },
        .{ 0.10, 0.30, 0.50, 0.10 },
        .{ 0.20, 0.20, 0.20, 0.40 },
    };

    // Helper: 2-step Block Verification joint output distribution P_bv(X1, X2) for initial target t1 and draft d1
    const run_bv2 = struct {
        fn eval(
            t1: *const [W]f64,
            d1: *const [W]f64,
            t2: *const [W][W]f64,
            d2: *const [W][W]f64,
            out_joint: *[W][W]f64,
            out_stop0_prob: *f64,
            out_stop0_by_y1: *[W]f64,
        ) void {
            out_stop0_prob.* = 0.0;
            for (0..W) |i| {
                out_stop0_by_y1[i] = 0.0;
                for (0..W) |j| out_joint[i][j] = 0.0;
            }
            for (0..W) |y1| {
                if (d1[y1] <= 0.0) continue;
                const p_cur1 = @min(1.0, t1[y1] / d1[y1]);
                // Z_1 = sum_x max(p_cur1 * t2[y1][x] - d2[y1][x], 0)
                var r_step2: [W]f64 = undefined;
                var z_1: f64 = 0.0;
                for (0..W) |x| {
                    r_step2[x] = @max(0.0, p_cur1 * t2[y1][x] - d2[y1][x]);
                    z_1 += r_step2[x];
                }
                const denom1 = z_1 + (1.0 - p_cur1);
                const h1: f64 = if (p_cur1 <= 0.0) 0.0 else if (denom1 > 0.0) (z_1 / denom1) else 0.0;

                for (0..W) |z1| {
                    const prob_yz = d1[y1] * d2[y1][z1];
                    if (prob_yz <= 0.0) continue;
                    const p_cur2 = if (p_cur1 <= 0.0 or d2[y1][z1] <= 0.0) 0.0 else @min(1.0, p_cur1 * (t2[y1][z1] / d2[y1][z1]));
                    const h2 = p_cur2; // final slot i == 2

                    // Block Verification Algorithm 2:
                    // tau = 2 with prob h2
                    // tau = 1 with prob (1 - h2) * h1
                    // tau = 0 with prob (1 - h2) * (1 - h1)
                    const w_tau2 = prob_yz * h2;
                    const w_tau1 = prob_yz * (1.0 - h2) * h1;
                    const w_tau0 = prob_yz * (1.0 - h2) * (1.0 - h1);

                    // tau == 2: accept (y1, z1)
                    out_joint[y1][z1] += w_tau2;
                    // tau == 1: accept y1, sample X2 ~ norm(r_step2)
                    if (w_tau1 > 0.0 and z_1 > 0.0) {
                        for (0..W) |x2| out_joint[y1][x2] += w_tau1 * (r_step2[x2] / z_1);
                    }
                    // tau == 0: rejected at root (record prob by y1 for branch traversal!)
                    out_stop0_prob.* += w_tau0;
                    out_stop0_by_y1[y1] += w_tau0;
                }
            }
        }
    }.eval;

    // 1. Run trunk 2-step Block Verification
    var joint_total: [W][W]f64 = undefined;
    var stop0_total: f64 = 0.0;
    var stop0_by_y1: [W]f64 = undefined;
    run_bv2(&p1, &q1, &p2, &q2_step, &joint_total, &stop0_total, &stop0_by_y1);

    // 2. When trunk stops at fork_pos=0 (tau == 0), compute exact residual target p_res = norm(max(0, p1 - q1))
    var r1: [W]f64 = undefined;
    var z1: f64 = 0.0;
    for (0..W) |x| {
        r1[x] = @max(0.0, p1[x] - q1[x]);
        z1 += r1[x];
    }
    var p_res: [W]f64 = @splat(0.0);
    for (0..W) |x| p_res[x] = r1[x] / z1;

    // 3. Conditioned on each rejected y1, traverse branch (y2 ~ q2(. | y1), z2 ~ q2_step(. | y2)) with 2-step Block Verification!
    for (0..W) |y1| {
        const w0 = stop0_by_y1[y1];
        if (w0 <= 0.0) continue;
        const rem = 1.0 - q1[y1];
        var q_br1: [W]f64 = @splat(0.0);
        for (0..W) |x| {
            if (x != y1) q_br1[x] = q1[x] / rem;
        }
        var br_joint: [W][W]f64 = undefined;
        var br_stop0: f64 = 0.0;
        var br_stop0_y2: [W]f64 = undefined;
        run_bv2(&p_res, &q_br1, &p2, &q2_step, &br_joint, &br_stop0, &br_stop0_y2);

        // Add accepted branch (tau_b >= 1) joint probabilities
        for (0..W) |a| {
            for (0..W) |b| joint_total[a][b] += w0 * br_joint[a][b];
        }
        // When branch also stops at root (tau_b == 0): sample X1 ~ norm(max(0, p_res - q_br1)), then X2 ~ p2(. | X1)
        var r2: [W]f64 = undefined;
        var z2: f64 = 0.0;
        for (0..W) |x| {
            r2[x] = @max(0.0, p_res[x] - q_br1[x]);
            z2 += r2[x];
        }
        if (br_stop0 > 0.0 and z2 > 0.0) {
            for (0..W) |a| {
                const pa = r2[a] / z2;
                for (0..W) |b| joint_total[a][b] += w0 * br_stop0 * pa * p2[a][b];
            }
        }
    }

    // Verify full 4x4 joint distribution matches exact p1[a] * p2[a][b] to TVD < 1e-12!
    var joint_tvd: f64 = 0.0;
    for (0..W) |a| {
        for (0..W) |b| {
            const exact = p1[a] * p2[a][b];
            joint_tvd += @abs(joint_total[a][b] - exact);
        }
    }
    joint_tvd *= 0.5;
    try std.testing.expect(joint_tvd < 1e-12);

    // Part C: Non-root fork (fork_pos = 1) with Block Verification p_tau < 1!
    // Trunk accepts y0 (with p_tau = min(1, p0(y0)/q0(y0))), rejects at fork_pos=1, traverses branch y2 ~ q2(.|y1)
    // against p_res = norm(max(0, p_tau * p2(.|y0) - q2_step(.|y0))) -> check exact full joint P(X0, X1) TVD < 1e-12!
    var nonroot_joint: [W][W]f64 = @splat(@splat(0.0));
    for (0..W) |y0| {
        if (q1[y0] <= 0.0) continue;
        const p_cur1 = @min(1.0, p1[y0] / q1[y0]);
        var r_step1: [W]f64 = undefined;
        var z_1: f64 = 0.0;
        for (0..W) |x| {
            r_step1[x] = @max(0.0, p_cur1 * p2[y0][x] - q2_step[y0][x]);
            z_1 += r_step1[x];
        }
        const denom1 = z_1 + (1.0 - p_cur1);
        const h1: f64 = if (p_cur1 <= 0.0) 0.0 else if (denom1 > 0.0) (z_1 / denom1) else 0.0;

        for (0..W) |y1| {
            const prob_y01 = q1[y0] * q2_step[y0][y1];
            const p_cur2 = if (p_cur1 <= 0.0 or q2_step[y0][y1] <= 0.0) 0.0 else @min(1.0, p_cur1 * (p2[y0][y1] / q2_step[y0][y1]));
            const h2 = p_cur2;

            // tau == 2: accept (y0, y1)
            nonroot_joint[y0][y1] += prob_y01 * h2;

            // tau == 1 (fork_pos == 1!): accept y0, traverse branch y2 ~ q2(. | y1) against p_res = norm(r_step1)!
            const w_tau1 = prob_y01 * (1.0 - h2) * h1;
            if (w_tau1 > 0.0 and z_1 > 0.0) {
                var p_res1: [W]f64 = undefined;
                for (0..W) |x| p_res1[x] = r_step1[x] / z_1;
                const rem1 = 1.0 - q2_step[y0][y1];
                var q_br: [W]f64 = @splat(0.0);
                for (0..W) |x| {
                    if (x != y1) q_br[x] = q2_step[y0][x] / rem1;
                }
                var acc_sum: f64 = 0.0;
                for (0..W) |y2| {
                    if (q_br[y2] <= 0.0) continue;
                    const a2 = @min(1.0, p_res1[y2] / q_br[y2]);
                    nonroot_joint[y0][y2] += w_tau1 * q_br[y2] * a2;
                    acc_sum += q_br[y2] * a2;
                }
                var r_b: [W]f64 = undefined;
                var z_b: f64 = 0.0;
                for (0..W) |x| {
                    r_b[x] = @max(0.0, p_res1[x] - q_br[x]);
                    z_b += r_b[x];
                }
                if (z_b > 0.0) {
                    for (0..W) |x| nonroot_joint[y0][x] += w_tau1 * (1.0 - acc_sum) * (r_b[x] / z_b);
                }
            }

            // tau == 0: reject at root -> sample X0 ~ norm(max(0, p1 - q1)), X1 ~ p2(. | X0)
            const w_tau0 = prob_y01 * (1.0 - h2) * (1.0 - h1);
            if (w_tau0 > 0.0) {
                for (0..W) |a| {
                    for (0..W) |b| nonroot_joint[a][b] += w_tau0 * p_res[a] * p2[a][b];
                }
            }
        }
    }
    var nonroot_tvd: f64 = 0.0;
    for (0..W) |a| {
        for (0..W) |b| {
            nonroot_tvd += @abs(nonroot_joint[a][b] - p1[a] * p2[a][b]);
        }
    }
    nonroot_tvd *= 0.5;
    try std.testing.expect(nonroot_tvd < 1e-12);
}

test "R1 DFlash2 adaptive width selector with 1-fork tree gain pricing" {
    var df2: dflash2_mod.DFlash2 = .{};
    // Case 1: Uncertain slot 1 (0.50) with strong 1-fork tree_gain = +0.90 -> selects full B=8 (K=7) tree!
    const fork_high = cuda.CTreeMeta.init_fork(1, 5, 0.90);
    const conf_uncertain = [dflash2_mod.gamma]f32{ 0.92, 0.50, 0.70, 0.70, 0.70, 0.70, 0.70 };
    const k_high = df2.choose_adaptive_k_tree(&conf_uncertain, 7, false, &fork_high);
    try std.testing.expectEqual(@as(u32, 7), k_high);

    // Case 2: Low confidence across all slots + tiny tree_gain -> skips B=8 fork, drops to K=2!
    const fork_tiny = cuda.CTreeMeta.init_fork(0, 5, 0.02);
    const conf_low = [dflash2_mod.gamma]f32{ 0.30, 0.25, 0.20, 0.20, 0.20, 0.20, 0.20 };
    const k_low = df2.choose_adaptive_k_tree(&conf_low, 7, false, &fork_tiny);
    try std.testing.expectEqual(@as(u32, 2), k_low);

    // Case 3: Straight chain (no fork) with high confidence -> selects K=7!
    const straight = cuda.CTreeMeta.straight();
    const conf_high = [dflash2_mod.gamma]f32{ 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89 };
    const k_str = df2.choose_adaptive_k_tree(&conf_high, 7, false, &straight);
    try std.testing.expectEqual(@as(u32, 7), k_str);
}
