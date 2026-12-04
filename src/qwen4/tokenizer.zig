// Zero-malloc 248K BPE Tokenizer + Qwen4 Segment-Based Chat Encoder (`encoding_qwen4.py`).
//
// Matches Qwen/Qwen4-35B-A3B's official tokenizer & chat encoding protocol:
//   - Byte-level BPE over 248,320 vocab loaded from `tokenizer.json`
//   - Segment-based `allow_special` encoding so user/tool data NEVER injects control tokens
//     (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, etc.)
//   - Full `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `enable_thinking`, `preserve_thinking`
const std = @import("std");
const constants = @import("constants.zig");
const tiger = @import("../tiger.zig");

pub const vocab_id_capacity: u32 = 262_144; // > 248,320
pub const vocab_hash_slots: u32 = 524_288;
pub const merge_hash_slots: u32 = 1_048_576;
pub const byte_arena_capacity: u32 = 12 * 1024 * 1024;
pub const special_tokens_max: u32 = 128;
pub const encode_piece_max_bytes: u32 = 65_536;

pub const TokenSlice = struct {
    offset: u32 = 0,
    length: u16 = 0,
    is_special: u8 = 0,
};

pub const VocabHashSlot = struct {
    hash: u64 = 0,
    token_id: i32 = -1,
};

pub const MergeHashSlot = struct {
    pair_key: u64 = empty_pair_key,
    rank: u32 = 0,
    merged_id: i32 = -1,
    pub const empty_pair_key: u64 = std.math.maxInt(u64);
};

pub const SpecialTokenEntry = struct {
    offset: u32 = 0,
    length: u16 = 0,
    token_id: i32 = -1,
};

const ByteLevelTable = struct {
    cp_to_byte: [512]i16,

    fn build() ByteLevelTable {
        var table: ByteLevelTable = .{ .cp_to_byte = @splat(-1) };
        var direct: [256]bool = @splat(false);
        var b: u32 = 33;
        while (b <= 126) : (b += 1) direct[b] = true;
        b = 161;
        while (b <= 172) : (b += 1) direct[b] = true;
        b = 174;
        while (b <= 255) : (b += 1) direct[b] = true;
        var next_cp: u32 = 256;
        b = 0;
        while (b < 256) : (b += 1) {
            const cp: u32 = if (direct[b]) b else blk: {
                const a = next_cp;
                next_cp += 1;
                break :blk a;
            };
            table.cp_to_byte[cp] = @intCast(b);
        }
        return table;
    }
};

const byte_level_table: ByteLevelTable = ByteLevelTable.build();

pub const BpeHeapEntry = struct { rank: u32, pos: u32 };

pub const TokenizerScratch = struct {
    bpe_ids: []i32,
    bpe_prev: []u32,
    bpe_next: []u32,
    bpe_heap: []BpeHeapEntry,

    pub fn init() TokenizerScratch {
        return .{
            .bpe_ids = tiger.alloc_host_zeroed(i32, encode_piece_max_bytes),
            .bpe_prev = tiger.alloc_host_zeroed(u32, encode_piece_max_bytes),
            .bpe_next = tiger.alloc_host_zeroed(u32, encode_piece_max_bytes),
            .bpe_heap = tiger.alloc_host_zeroed(BpeHeapEntry, encode_piece_max_bytes * 3),
        };
    }

    pub fn deinit(self: *TokenizerScratch) void {
        tiger.free_host_slice(i32, self.bpe_ids);
        tiger.free_host_slice(u32, self.bpe_prev);
        tiger.free_host_slice(u32, self.bpe_next);
        tiger.free_host_slice(BpeHeapEntry, self.bpe_heap);
    }
};

pub const Tokenizer = struct {
    byte_arena: []u8 = &.{},
    byte_arena_used: u32 = 0,
    id_to_slice: []TokenSlice = &.{},
    vocab_table: []VocabHashSlot = &.{},
    merge_table: []MergeHashSlot = &.{},
    byte_to_id: [256]i32 = @splat(0),
    special_tokens: [special_tokens_max]SpecialTokenEntry = @splat(.{}),
    special_count: u32 = 0,
    vocab_count: u32 = 0,
    merge_count: u32 = 0,

    // Qwen4 control token IDs
    id_eos: i32 = constants.eos_token_id,
    id_im_start: i32 = constants.im_start_token_id,
    id_im_end: i32 = constants.im_end_token_id,
    id_tool_open: i32 = constants.tool_call_open_id,
    id_tool_close: i32 = constants.tool_call_close_id,
    id_think_open: i32 = constants.think_open_id,
    id_think_close: i32 = constants.think_close_id,

    pub fn load(self: *Tokenizer, model_dir: []const u8) bool {
        const t0 = tiger.clock_monotonic_ns();
        var path_buf: [1024]u8 = undefined;
        const path_z = tiger.format_path_z(&path_buf, model_dir, "/tokenizer.json");
        const fd = tiger.open(path_z, tiger.O_RDONLY);
        if (fd < 0) {
            tiger.print_stderr("[tokenizer] Failed to open {s}/tokenizer.json\n", .{model_dir});
            return false;
        }
        defer _ = tiger.close(fd);
        const sz_i64 = tiger.lseek(fd, 0, tiger.SEEK_END);
        if (sz_i64 <= 0) return false;
        const sz: usize = @intCast(sz_i64);
        const mapped = tiger.mmap(null, sz, tiger.PROT_READ, tiger.MAP_PRIVATE, fd, 0);
        if (@intFromPtr(mapped) == tiger.MAP_FAILED_ADDR) return false;
        defer _ = tiger.munmap(mapped, sz);
        const json_bytes: []const u8 = @as([*]const u8, @ptrCast(mapped))[0..sz];

        self.byte_arena = tiger.alloc_host_zeroed(u8, byte_arena_capacity);
        self.id_to_slice = tiger.alloc_host_zeroed(TokenSlice, vocab_id_capacity);
        self.vocab_table = tiger.alloc_host_zeroed(VocabHashSlot, vocab_hash_slots);
        self.merge_table = tiger.alloc_host_zeroed(MergeHashSlot, merge_hash_slots);
        for (self.merge_table) |*m| m.* = .{};
        for (self.vocab_table) |*v| v.* = .{};

        self.parse_added_tokens(json_bytes);
        self.parse_model_vocab_and_merges(json_bytes);

        // Cache key control IDs if present
        if (self.lookup_special("<|endoftext|>")) |id| self.id_eos = id;
        if (self.lookup_special("<|im_start|>")) |id| self.id_im_start = id;
        if (self.lookup_special("<|im_end|>")) |id| self.id_im_end = id;
        if (self.lookup_special("<tool_call>")) |id| self.id_tool_open = id;
        if (self.lookup_special("</tool_call>")) |id| self.id_tool_close = id;
        if (self.lookup_special("<think>")) |id| self.id_think_open = id;
        if (self.lookup_special("</think>")) |id| self.id_think_close = id;

        const dt_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e6;
        tiger.print_stdout("[tokenizer] Loaded Qwen4 BPE in {d:.1} ms | vocab={d} merges={d} specials={d}\n", .{ dt_ms, self.vocab_count, self.merge_count, self.special_count });
        return self.vocab_count > 0;
    }

    pub fn deinit(self: *Tokenizer) void {
        if (self.byte_arena.len > 0) tiger.free_host_slice(u8, self.byte_arena);
        if (self.id_to_slice.len > 0) tiger.free_host_slice(TokenSlice, self.id_to_slice);
        if (self.vocab_table.len > 0) tiger.free_host_slice(VocabHashSlot, self.vocab_table);
        if (self.merge_table.len > 0) tiger.free_host_slice(MergeHashSlot, self.merge_table);
        self.* = .{};
    }

    pub fn token_bytes(self: *const Tokenizer, id: i32) []const u8 {
        if (id < 0 or @as(u32, @intCast(id)) >= vocab_id_capacity) return "";
        const sl = self.id_to_slice[@intCast(id)];
        if (sl.length == 0) return "";
        return self.byte_arena[sl.offset .. sl.offset + sl.length];
    }

    pub fn lookup_special(self: *const Tokenizer, s: []const u8) ?i32 {
        var i: u32 = 0;
        while (i < self.special_count) : (i += 1) {
            const e = self.special_tokens[i];
            if (std.mem.eql(u8, self.byte_arena[e.offset .. e.offset + e.length], s)) return e.token_id;
        }
        return null;
    }

    fn append_arena(self: *Tokenizer, raw: []const u8) u32 {
        tiger.assert(self.byte_arena_used + raw.len <= byte_arena_capacity);
        const off = self.byte_arena_used;
        @memcpy(self.byte_arena[off .. off + raw.len], raw);
        self.byte_arena_used += @intCast(raw.len);
        return off;
    }

    fn insert_vocab(self: *Tokenizer, raw: []const u8, id: i32, is_special: bool) void {
        if (id < 0 or @as(u32, @intCast(id)) >= vocab_id_capacity) return;
        const off = self.append_arena(raw);
        self.id_to_slice[@intCast(id)] = .{ .offset = off, .length = @intCast(raw.len), .is_special = @intFromBool(is_special) };
        if (is_special) {
            if (self.special_count < special_tokens_max) {
                self.special_tokens[self.special_count] = .{ .offset = off, .length = @intCast(raw.len), .token_id = id };
                self.special_count += 1;
            }
            return;
        }
        if (raw.len == 1) self.byte_to_id[raw[0]] = id;
        const h = tiger.hash_bytes_u64(raw);
        var slot: usize = @intCast(h & (vocab_hash_slots - 1));
        while (self.vocab_table[slot].hash != 0) slot = (slot + 1) & (vocab_hash_slots - 1);
        self.vocab_table[slot] = .{ .hash = h, .token_id = id };
        self.vocab_count += 1;
    }

    fn lookup_vocab(self: *const Tokenizer, raw: []const u8) ?i32 {
        const h = tiger.hash_bytes_u64(raw);
        var slot: usize = @intCast(h & (vocab_hash_slots - 1));
        while (true) {
            const e = self.vocab_table[slot];
            if (e.hash == 0) return null;
            if (e.hash == h) {
                const sl = self.id_to_slice[@intCast(e.token_id)];
                if (sl.length == raw.len and std.mem.eql(u8, self.byte_arena[sl.offset .. sl.offset + sl.length], raw)) {
                    return e.token_id;
                }
            }
            slot = (slot + 1) & (vocab_hash_slots - 1);
        }
    }

    fn insert_merge(self: *Tokenizer, a: i32, b: i32, merged: i32, rank: u32) void {
        const key: u64 = (@as(u64, @intCast(a)) << 32) | @as(u64, @intCast(b));
        var slot: usize = @intCast(tiger.hash_pair_u64(key) & (merge_hash_slots - 1));
        while (self.merge_table[slot].pair_key != MergeHashSlot.empty_pair_key) {
            slot = (slot + 1) & (merge_hash_slots - 1);
        }
        self.merge_table[slot] = .{ .pair_key = key, .rank = rank, .merged_id = merged };
        self.merge_count += 1;
    }

    fn lookup_merge(self: *const Tokenizer, a: i32, b: i32) ?MergeHashSlot {
        const key: u64 = (@as(u64, @intCast(a)) << 32) | @as(u64, @intCast(b));
        var slot: usize = @intCast(tiger.hash_pair_u64(key) & (merge_hash_slots - 1));
        while (true) {
            const e = self.merge_table[slot];
            if (e.pair_key == MergeHashSlot.empty_pair_key) return null;
            if (e.pair_key == key) return e;
            slot = (slot + 1) & (merge_hash_slots - 1);
        }
    }

    /// Encode a text segment; when `allow_special == false` (user/tool content!), control tokens are
    /// NEVER recognized — matching Qwen4's anti-injection `encoding_qwen4.py` contract.
    pub fn encode_segment(
        self: *const Tokenizer,
        text: []const u8,
        allow_special: bool,
        scratch: *TokenizerScratch,
        out: []i32,
        out_len: *usize,
    ) void {
        var pos: usize = 0;
        while (pos < text.len) {
            if (allow_special) {
                var matched: ?SpecialTokenEntry = null;
                var i: u32 = 0;
                while (i < self.special_count) : (i += 1) {
                    const sp = self.special_tokens[i];
                    const s = self.byte_arena[sp.offset .. sp.offset + sp.length];
                    if (s.len > 0 and pos + s.len <= text.len and std.mem.eql(u8, text[pos .. pos + s.len], s)) {
                        if (matched == null or s.len > matched.?.length) matched = sp;
                    }
                }
                if (matched) |sp| {
                    if (out_len.* < out.len) {
                        out[out_len.*] = sp.token_id;
                        out_len.* += 1;
                    }
                    pos += sp.length;
                    continue;
                }
            }
            // Find end of ordinary span (up to next potential special start if allow_special)
            var end = text.len;
            if (allow_special) {
                var j = pos + 1;
                while (j < text.len) : (j += 1) {
                    if (text[j] == '<') {
                        end = j;
                        break;
                    }
                }
            }
            self.encode_ordinary_cl100k(text[pos..end], scratch, out, out_len);
            pos = end;
        }
    }

    // Qwen4 / Qwen3.5 / cl100k-style pre-tokenization pieces (splits whitespace, contractions, words, single digits, punctuation)
    fn encode_ordinary_cl100k(
        self: *const Tokenizer,
        text: []const u8,
        scratch: *TokenizerScratch,
        out: []i32,
        out_len: *usize,
    ) void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            const c = text[i];
            if (c == '\r' or c == '\n') {
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            } else if (c >= '0' and c <= '9') {
                // Qwen3.5 / Qwen4 splits digits individually (\p{N})!
                i += 1;
            } else if (c == ' ' or c == '\t') {
                i += 1;
                if (i < text.len and is_ascii_letter(text[i])) {
                    while (i < text.len and is_ascii_letter(text[i])) i += 1;
                } else if (i < text.len and (text[i] == ' ' or text[i] == '\t')) {
                    while (i < text.len and (text[i] == ' ' or text[i] == '\t')) i += 1;
                } else if (i < text.len and !(text[i] >= '0' and text[i] <= '9') and text[i] != '\n' and text[i] != '\r') {
                    // space + punctuation run
                    while (i < text.len and !is_ascii_letter(text[i]) and !(text[i] >= '0' and text[i] <= '9') and text[i] != ' ' and text[i] != '\t' and text[i] != '\n' and text[i] != '\r') i += 1;
                }
            } else if (is_ascii_letter(c)) {
                while (i < text.len and is_ascii_letter(text[i])) i += 1;
            } else if (c >= 0x80) {
                // UTF-8 multibyte sequence run
                while (i < text.len and text[i] >= 0x80) i += 1;
            } else {
                // Punctuation/symbol run
                while (i < text.len and !is_ascii_letter(text[i]) and !(text[i] >= '0' and text[i] <= '9') and text[i] != ' ' and text[i] != '\t' and text[i] != '\n' and text[i] != '\r' and text[i] < 0x80) i += 1;
            }
            if (i == start) i += 1;
            self.encode_bpe_piece(text[start..i], scratch, out, out_len);
        }
    }

    fn encode_bpe_piece(
        self: *const Tokenizer,
        piece: []const u8,
        scratch: *TokenizerScratch,
        out: []i32,
        out_len: *usize,
    ) void {
        if (piece.len == 0) return;
        if (piece.len == 1) {
            if (out_len.* < out.len) {
                out[out_len.*] = self.byte_to_id[piece[0]];
                out_len.* += 1;
            }
            return;
        }
        if (self.lookup_vocab(piece)) |id| {
            if (out_len.* < out.len) {
                out[out_len.*] = id;
                out_len.* += 1;
            }
            return;
        }

        // Chunk huge pieces safely
        if (piece.len > encode_piece_max_bytes) {
            var p: usize = 0;
            while (p < piece.len) {
                const take = @min(piece.len - p, encode_piece_max_bytes);
                self.encode_bpe_piece(piece[p .. p + take], scratch, out, out_len);
                p += take;
            }
            return;
        }

        const n: u32 = @intCast(piece.len);
        const none: u32 = std.math.maxInt(u32);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            scratch.bpe_ids[i] = self.byte_to_id[piece[i]];
            scratch.bpe_prev[i] = if (i == 0) none else i - 1;
            scratch.bpe_next[i] = if (i + 1 == n) none else i + 1;
        }

        // Min-heap BPE merges
        var heap_len: usize = 0;
        i = 0;
        while (i + 1 < n) : (i += 1) {
            if (self.lookup_merge(scratch.bpe_ids[i], scratch.bpe_ids[i + 1])) |m| {
                heap_push(scratch.bpe_heap, &heap_len, .{ .rank = m.rank, .pos = i });
            }
        }

        while (heap_len > 0) {
            const top = heap_pop(scratch.bpe_heap, &heap_len);
            const p = top.pos;
            const nxt = scratch.bpe_next[p];
            if (nxt == none or scratch.bpe_ids[p] < 0 or scratch.bpe_ids[nxt] < 0) continue;
            const m = self.lookup_merge(scratch.bpe_ids[p], scratch.bpe_ids[nxt]) orelse continue;
            if (m.rank != top.rank) continue;

            scratch.bpe_ids[p] = m.merged_id;
            scratch.bpe_ids[nxt] = -1;
            const nn = scratch.bpe_next[nxt];
            scratch.bpe_next[p] = nn;
            if (nn != none) scratch.bpe_prev[nn] = p;

            const prv = scratch.bpe_prev[p];
            if (prv != none) {
                if (self.lookup_merge(scratch.bpe_ids[prv], scratch.bpe_ids[p])) |pm| {
                    heap_push(scratch.bpe_heap, &heap_len, .{ .rank = pm.rank, .pos = prv });
                }
            }
            if (nn != none) {
                if (self.lookup_merge(scratch.bpe_ids[p], scratch.bpe_ids[nn])) |nm| {
                    heap_push(scratch.bpe_heap, &heap_len, .{ .rank = nm.rank, .pos = p });
                }
            }
        }

        var cur: u32 = 0;
        while (cur != none) : (cur = scratch.bpe_next[cur]) {
            if (scratch.bpe_ids[cur] >= 0 and out_len.* < out.len) {
                out[out_len.*] = scratch.bpe_ids[cur];
                out_len.* += 1;
            }
        }
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
        reasoning: []const u8 = "",
    };

    /// Render a conversation into exact Qwen4 token IDs (matching `encoding_qwen4.py`).
    pub fn render_chat_tokens(
        self: *const Tokenizer,
        messages: []const ChatMessage,
        reasoning_effort: []const u8, // "xhigh", "high", "low", "off"
        preserve_thinking: bool,
        scratch: *TokenizerScratch,
        out: []i32,
    ) usize {
        var out_len: usize = 0;
        const eff = if (reasoning_effort.len == 0) "high" else reasoning_effort;

        // Leading system turn with reasoning effort instruction (matches Qwen4ChatEncoder.encode)
        self.encode_segment("<|im_start|>system\n", true, scratch, out, &out_len);
        if (std.mem.eql(u8, eff, "xhigh")) {
            self.encode_segment("Reasoning effort is set to xhigh.", false, scratch, out, &out_len);
        } else if (std.mem.eql(u8, eff, "low")) {
            self.encode_segment("Reasoning effort is set to low.", false, scratch, out, &out_len);
        } else if (std.mem.eql(u8, eff, "off")) {
            self.encode_segment("Reasoning effort is set to off.", false, scratch, out, &out_len);
        } else {
            self.encode_segment("Reasoning effort is set to high.", false, scratch, out, &out_len);
        }
        self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);

        // Find last user message for preserve_thinking=false stripping
        var last_user: usize = 0;
        var has_user = false;
        for (messages, 0..) |m, idx| {
            if (std.mem.eql(u8, m.role, "user")) {
                last_user = idx;
                has_user = true;
            }
        }

        for (messages, 0..) |m, idx| {
            const role = if (std.mem.eql(u8, m.role, "developer")) "system" else m.role;
            if (std.mem.eql(u8, role, "system")) {
                self.encode_segment("<|im_start|>system\n", true, scratch, out, &out_len);
                self.encode_segment(m.content, false, scratch, out, &out_len);
                self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "user")) {
                self.encode_segment("<|im_start|>user\n", true, scratch, out, &out_len);
                self.encode_segment(m.content, false, scratch, out, &out_len);
                self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "tool")) {
                self.encode_segment("<|im_start|>tool\n", true, scratch, out, &out_len);
                self.encode_segment(m.content, false, scratch, out, &out_len);
                self.encode_segment("\n<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "assistant")) {
                self.encode_segment("<|im_start|>assistant\n", true, scratch, out, &out_len);
                const keep_r = preserve_thinking or !has_user or idx >= last_user;
                if (keep_r and m.reasoning.len > 0 and !std.mem.eql(u8, eff, "off")) {
                    self.encode_segment("<think>", true, scratch, out, &out_len);
                    self.encode_segment(m.reasoning, false, scratch, out, &out_len);
                    self.encode_segment("</think>", true, scratch, out, &out_len);
                } else {
                    self.encode_segment("<think></think>", true, scratch, out, &out_len);
                }
                self.encode_segment(m.content, false, scratch, out, &out_len);
                self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);
            }
        }

        // Generation prompt: <|im_start|>assistant\n<think> (or <think></think> if effort=="off")
        self.encode_segment("<|im_start|>assistant\n<think>", true, scratch, out, &out_len);
        if (std.mem.eql(u8, eff, "off")) {
            self.encode_segment("</think>", true, scratch, out, &out_len);
        }
        return out_len;
    }

    // ---- JSON Parsers for HF tokenizer.json ----

    fn parse_added_tokens(self: *Tokenizer, data: []const u8) void {
        const key_idx = std.mem.indexOf(u8, data, "\"added_tokens\"") orelse return;
        var pos = key_idx + "\"added_tokens\"".len;
        while (pos < data.len and data[pos] != '[') pos += 1;
        if (pos >= data.len) return;
        pos += 1;
        var tmp: [256]u8 = undefined;
        while (pos < data.len) {
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] == ']') break;
            if (data[pos] == ',') { pos += 1; continue; }
            if (data[pos] != '{') break;
            pos += 1;
            var id: i32 = -1;
            var clen: usize = 0;
            while (pos < data.len) {
                skip_ws(data, &pos);
                if (data[pos] == '}') { pos += 1; break; }
                if (data[pos] == ',') { pos += 1; continue; }
                var kbuf: [64]u8 = undefined;
                const klen = parse_json_str(data, &pos, &kbuf);
                const k = kbuf[0..klen];
                skip_ws(data, &pos);
                if (pos < data.len and data[pos] == ':') pos += 1;
                skip_ws(data, &pos);
                if (std.mem.eql(u8, k, "id")) {
                    id = @intCast(parse_i64(data, &pos));
                } else if (std.mem.eql(u8, k, "content")) {
                    clen = parse_json_str(data, &pos, &tmp);
                } else {
                    skip_json_val(data, &pos);
                }
            }
            if (id >= 0 and clen > 0) {
                self.insert_vocab(tmp[0..clen], id, true);
            }
        }
    }

    fn parse_model_vocab_and_merges(self: *Tokenizer, data: []const u8) void {
        const midx = std.mem.indexOf(u8, data, "\"model\"") orelse return;
        const vidx = std.mem.indexOfPos(u8, data, midx, "\"vocab\"") orelse return;
        var pos = vidx + "\"vocab\"".len;
        while (pos < data.len and data[pos] != '{') pos += 1;
        if (pos >= data.len) return;
        pos += 1;

        var ubuf: [2048]u8 = undefined;
        var raw_buf: [2048]u8 = undefined;
        while (pos < data.len) {
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] == '}') { pos += 1; break; }
            if (data[pos] == ',') { pos += 1; continue; }
            const ulen = parse_json_str(data, &pos, &ubuf);
            skip_ws(data, &pos);
            if (pos < data.len and data[pos] == ':') pos += 1;
            skip_ws(data, &pos);
            const id: i32 = @intCast(parse_i64(data, &pos));
            const rlen = decode_byte_level(ubuf[0..ulen], &raw_buf);
            if (rlen > 0) {
                self.insert_vocab(raw_buf[0..rlen], id, false);
            }
        }

        // Parse merges (supports both "a b" string form and ["a", "b"] array form!)
        const mrg_idx = std.mem.indexOfPos(u8, data, pos, "\"merges\"") orelse return;
        pos = mrg_idx + "\"merges\"".len;
        while (pos < data.len and data[pos] != '[') pos += 1;
        if (pos >= data.len) return;
        pos += 1;

        var rank: u32 = 0;
        var a_u: [1024]u8 = undefined;
        var b_u: [1024]u8 = undefined;
        var a_r: [1024]u8 = undefined;
        var b_r: [1024]u8 = undefined;
        var cat: [2048]u8 = undefined;

        while (pos < data.len) {
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] == ']') break;
            if (data[pos] == ',') { pos += 1; continue; }
            var alen: usize = 0;
            var blen: usize = 0;
            if (data[pos] == '[') {
                pos += 1;
                skip_ws(data, &pos);
                alen = parse_json_str(data, &pos, &a_u);
                skip_ws(data, &pos);
                if (pos < data.len and data[pos] == ',') pos += 1;
                skip_ws(data, &pos);
                blen = parse_json_str(data, &pos, &b_u);
                skip_ws(data, &pos);
                if (pos < data.len and data[pos] == ']') pos += 1;
            } else if (data[pos] == '"') {
                const full_len = parse_json_str(data, &pos, &ubuf);
                const full = ubuf[0..full_len];
                if (std.mem.indexOfScalar(u8, full, ' ')) |sp| {
                    @memcpy(a_u[0..sp], full[0..sp]);
                    alen = sp;
                    const rem = full.len - sp - 1;
                    @memcpy(b_u[0..rem], full[sp + 1 ..]);
                    blen = rem;
                }
            } else break;

            if (alen > 0 and blen > 0) {
                const ar = decode_byte_level(a_u[0..alen], &a_r);
                const br = decode_byte_level(b_u[0..blen], &b_r);
                if (ar > 0 and br > 0 and ar + br <= cat.len) {
                    @memcpy(cat[0..ar], a_r[0..ar]);
                    @memcpy(cat[ar .. ar + br], b_r[0..br]);
                    if (self.lookup_vocab(a_r[0..ar])) |ida| {
                        if (self.lookup_vocab(b_r[0..br])) |idb| {
                            if (self.lookup_vocab(cat[0 .. ar + br])) |idm| {
                                self.insert_merge(ida, idb, idm, rank);
                            }
                        }
                    }
                }
            }
            rank += 1;
        }
    }
};

fn is_ascii_letter(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn decode_byte_level(utf8: []const u8, out: []u8) usize {
    var i: usize = 0;
    var o: usize = 0;
    while (i < utf8.len and o < out.len) {
        const len = std.unicode.utf8ByteSequenceLength(utf8[i]) catch break;
        if (i + len > utf8.len) break;
        const cp = std.unicode.utf8Decode(utf8[i .. i + len]) catch break;
        i += len;
        if (cp < 512 and byte_level_table.cp_to_byte[cp] >= 0) {
            out[o] = @intCast(byte_level_table.cp_to_byte[cp]);
            o += 1;
        } else {
            return 0;
        }
    }
    return o;
}

fn heap_push(heap: []BpeHeapEntry, len: *usize, item: BpeHeapEntry) void {
    var i = len.*;
    if (i >= heap.len) return;
    heap[i] = item;
    len.* = i + 1;
    while (i > 0) {
        const p = (i - 1) >> 1;
        if (heap[p].rank < heap[i].rank or (heap[p].rank == heap[i].rank and heap[p].pos <= heap[i].pos)) break;
        const tmp = heap[p];
        heap[p] = heap[i];
        heap[i] = tmp;
        i = p;
    }
}

fn heap_pop(heap: []BpeHeapEntry, len: *usize) BpeHeapEntry {
    const top = heap[0];
    len.* -= 1;
    const n = len.*;
    if (n > 0) {
        heap[0] = heap[n];
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            const r = l + 1;
            var best = i;
            if (l < n and (heap[l].rank < heap[best].rank or (heap[l].rank == heap[best].rank and heap[l].pos < heap[best].pos))) best = l;
            if (r < n and (heap[r].rank < heap[best].rank or (heap[r].rank == heap[best].rank and heap[r].pos < heap[best].pos))) best = r;
            if (best == i) break;
            const tmp = heap[i];
            heap[i] = heap[best];
            heap[best] = tmp;
            i = best;
        }
    }
    return top;
}

fn skip_ws(s: []const u8, pos: *usize) void {
    while (pos.* < s.len) {
        const c = s[pos.*];
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') pos.* += 1 else break;
    }
}

fn parse_i64(s: []const u8, pos: *usize) i64 {
    var neg = false;
    if (pos.* < s.len and s[pos.*] == '-') { neg = true; pos.* += 1; }
    var v: i64 = 0;
    while (pos.* < s.len and s[pos.*] >= '0' and s[pos.*] <= '9') {
        v = v * 10 + (s[pos.*] - '0');
        pos.* += 1;
    }
    return if (neg) -v else v;
}

fn hex_val(c: u8) u21 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return 0;
}

fn parse_json_str(s: []const u8, pos: *usize, out: []u8) usize {
    if (pos.* >= s.len or s[pos.*] != '"') return 0;
    pos.* += 1;
    var o: usize = 0;
    while (pos.* < s.len) {
        const c = s[pos.*];
        pos.* += 1;
        if (c == '"') break;
        if (c == '\\' and pos.* < s.len) {
            const e = s[pos.*];
            pos.* += 1;
            switch (e) {
                '"', '\\', '/' => if (o < out.len) { out[o] = e; o += 1; },
                'n' => if (o < out.len) { out[o] = '\n'; o += 1; },
                'r' => if (o < out.len) { out[o] = '\r'; o += 1; },
                't' => if (o < out.len) { out[o] = '\t'; o += 1; },
                'b' => if (o < out.len) { out[o] = 0x08; o += 1; },
                'f' => if (o < out.len) { out[o] = 0x0c; o += 1; },
                'u' => {
                    if (pos.* + 4 <= s.len) {
                        var cp: u21 = (hex_val(s[pos.*]) << 12) | (hex_val(s[pos.* + 1]) << 8) | (hex_val(s[pos.* + 2]) << 4) | hex_val(s[pos.* + 3]);
                        pos.* += 4;
                        if (cp >= 0xD800 and cp <= 0xDBFF and pos.* + 6 <= s.len and s[pos.*] == '\\' and s[pos.* + 1] == 'u') {
                            const lo: u21 = (hex_val(s[pos.* + 2]) << 12) | (hex_val(s[pos.* + 3]) << 8) | (hex_val(s[pos.* + 4]) << 4) | hex_val(s[pos.* + 5]);
                            pos.* += 6;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        var enc: [4]u8 = undefined;
                        if (std.unicode.utf8Encode(cp, &enc)) |n| {
                            if (o + n <= out.len) {
                                @memcpy(out[o .. o + n], enc[0..n]);
                                o += n;
                            }
                        } else |_| {}
                    }
                },
                else => {},
            }
        } else {
            if (o < out.len) { out[o] = c; o += 1; }
        }
    }
    return o;
}

fn skip_json_val(s: []const u8, pos: *usize) void {
    skip_ws(s, pos);
    if (pos.* >= s.len) return;
    if (s[pos.*] == '"') {
        var dummy: [4]u8 = undefined;
        _ = parse_json_str(s, pos, &dummy);
        return;
    }
    if (s[pos.*] == '{' or s[pos.*] == '[') {
        var d: i32 = 0;
        while (pos.* < s.len) {
            const c = s[pos.*];
            if (c == '"') {
                var dummy: [4]u8 = undefined;
                _ = parse_json_str(s, pos, &dummy);
                continue;
            }
            if (c == '{' or c == '[') d += 1 else if (c == '}' or c == ']') {
                d -= 1;
                pos.* += 1;
                if (d == 0) return;
                continue;
            }
            pos.* += 1;
        }
        return;
    }
    while (pos.* < s.len) {
        const c = s[pos.*];
        if (c == ',' or c == '}' or c == ']' or c == ' ' or c == '\n' or c == '\r' or c == '\t') break;
        pos.* += 1;
    }
}
