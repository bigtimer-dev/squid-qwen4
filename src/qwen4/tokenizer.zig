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
const vision_mod = @import("vision.zig");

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
    tc_buf: []u8,

    pub fn init() TokenizerScratch {
        return .{
            .bpe_ids = tiger.alloc_host_zeroed(i32, encode_piece_max_bytes),
            .bpe_prev = tiger.alloc_host_zeroed(u32, encode_piece_max_bytes),
            .bpe_next = tiger.alloc_host_zeroed(u32, encode_piece_max_bytes),
            .bpe_heap = tiger.alloc_host_zeroed(BpeHeapEntry, encode_piece_max_bytes * 3),
            .tc_buf = tiger.alloc_host_zeroed(u8, 1024 * 1024),
        };
    }

    pub fn deinit(self: *TokenizerScratch) void {
        tiger.free_host_slice(i32, self.bpe_ids);
        tiger.free_host_slice(u32, self.bpe_prev);
        tiger.free_host_slice(u32, self.bpe_next);
        tiger.free_host_slice(BpeHeapEntry, self.bpe_heap);
        tiger.free_host_slice(u8, self.tc_buf);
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
    id_vision_start: i32 = constants.vision_start_token_id,
    id_vision_end: i32 = constants.vision_end_token_id,
    id_image_pad: i32 = constants.image_token_id,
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
        if (self.lookup_special("<|vision_start|>")) |id| self.id_vision_start = id;
        if (self.lookup_special("<|vision_end|>")) |id| self.id_vision_end = id;
        if (self.lookup_special("<|image_pad|>")) |id| self.id_image_pad = id;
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

    /// Qwen4 / cl100k pre-tokenizer matching `tokenization_qwen4.py`:
    ///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    ///   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    ///   |\p{N}
    ///   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    ///   |\s*[\r\n]+
    ///   |\s+(?!\S)
    ///   |\s+
    pub fn next_pretok_piece(text: []const u8, start: usize) usize {
        if (start >= text.len) return text.len;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (text[start] == '\'') {
            if (start + 2 < text.len) {
                const a = to_ascii_lower(text[start + 1]);
                const b = to_ascii_lower(text[start + 2]);
                if ((a == 'r' and b == 'e') or (a == 'v' and b == 'e') or (a == 'l' and b == 'l')) {
                    return start + 3;
                }
            }
            if (start + 1 < text.len) {
                const a = to_ascii_lower(text[start + 1]);
                if (a == 's' or a == 't' or a == 'm' or a == 'd') {
                    return start + 2;
                }
            }
        }

        const first = decode_utf8_cp(text, start);

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(first.cp)) {
            var i = start + first.len;
            while (i < text.len) {
                const nxt = decode_utf8_cp(text, i);
                if (!is_letter_or_mark(nxt.cp)) break;
                i += nxt.len;
            }
            return i;
        }
        if (!is_newline(first.cp) and !is_digit(first.cp) and start + first.len < text.len) {
            const second = decode_utf8_cp(text, start + first.len);
            if (is_letter_or_mark(second.cp)) {
                var i = start + first.len + second.len;
                while (i < text.len) {
                    const nxt = decode_utf8_cp(text, i);
                    if (!is_letter_or_mark(nxt.cp)) break;
                    i += nxt.len;
                }
                return i;
            }
        }

        // Branch 3: \p{N} (Qwen3.5 / Qwen4 splits digits individually)
        if (is_digit(first.cp)) {
            return start + first.len;
        }

        // Branch 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        if (first.cp == ' ' and start + 1 < text.len) {
            const second = decode_utf8_cp(text, start + 1);
            if (is_punct_or_symbol(second.cp)) {
                var i = start + 1 + second.len;
                while (i < text.len) {
                    const nxt = decode_utf8_cp(text, i);
                    if (!is_punct_or_symbol(nxt.cp)) break;
                    i += nxt.len;
                }
                while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
                return i;
            }
        }
        if (is_punct_or_symbol(first.cp)) {
            var i = start + first.len;
            while (i < text.len) {
                const nxt = decode_utf8_cp(text, i);
                if (!is_punct_or_symbol(nxt.cp)) break;
                i += nxt.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }

        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_ws(first.cp)) {
            var i = start;
            var last_nl_end: usize = start;
            var prev_ws_start: usize = start;
            while (i < text.len) {
                const nxt = decode_utf8_cp(text, i);
                if (!is_ws(nxt.cp)) break;
                prev_ws_start = i;
                i += nxt.len;
                if (is_newline(nxt.cp)) last_nl_end = i;
            }
            // Branch 5: \s*[\r\n]+
            if (last_nl_end > start) return last_nl_end;
            // Branch 6: \s+(?!\S)
            if (i == text.len) return i;
            if (prev_ws_start > start) return prev_ws_start;
            // Branch 7: \s+
            return i;
        }

        return start + first.len;
    }

    fn encode_ordinary_cl100k(
        self: *const Tokenizer,
        text: []const u8,
        scratch: *TokenizerScratch,
        out: []i32,
        out_len: *usize,
    ) void {
        var i: usize = 0;
        while (i < text.len) {
            const end = next_pretok_piece(text, i);
            const next_i = if (end > i) end else i + 1;
            self.encode_bpe_piece(text[i..next_i], scratch, out, out_len);
            i = next_i;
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

    pub const ContentPart = struct {
        is_image: bool = false,
        text: []const u8 = "",
        image_idx: u32 = 0,
    };

    pub const ToolCall = struct {
        id: []const u8 = "",
        name: []const u8 = "",
        arguments_json: []const u8 = "",
    };

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
        parts: []const ContentPart = &.{},
        reasoning: []const u8 = "",
        tool_calls: []const ToolCall = &.{},
        tool_call_id: []const u8 = "",
    };

    fn emit_one(out: []i32, out_len: *usize, tok: i32) void {
        if (out_len.* < out.len) {
            out[out_len.*] = tok;
            out_len.* += 1;
        }
    }

    fn encode_message_content(
        self: *const Tokenizer,
        m: ChatMessage,
        images: []vision_mod.ImageRef,
        scratch: *TokenizerScratch,
        out: []i32,
        out_len: *usize,
    ) void {
        if (m.parts.len == 0) {
            self.encode_segment(m.content, false, scratch, out, out_len);
            return;
        }
        for (m.parts) |part| {
            if (!part.is_image) {
                if (part.text.len > 0) self.encode_segment(part.text, false, scratch, out, out_len);
            } else if (part.image_idx < images.len) {
                emit_one(out, out_len, self.id_vision_start);
                images[part.image_idx].start = @intCast(out_len.*);
                var k: u32 = 0;
                while (k < images[part.image_idx].tokens) : (k += 1) {
                    emit_one(out, out_len, self.id_image_pad);
                }
                emit_one(out, out_len, self.id_vision_end);
            }
        }
    }

    pub fn normalize_reasoning_effort(effort: []const u8) []const u8 {
        if (std.mem.eql(u8, effort, "off") or std.mem.eql(u8, effort, "none")) return "off";
        if (std.mem.eql(u8, effort, "low")) return "low";
        if (std.mem.eql(u8, effort, "xhigh") or std.mem.eql(u8, effort, "max")) return "xhigh";
        return "high";
    }

    /// Render a conversation into exact Qwen4 token IDs (matching `encoding_qwen4.py`).
    pub fn render_chat_tokens(
        self: *const Tokenizer,
        messages: []const ChatMessage,
        reasoning_effort: []const u8, // "xhigh", "high", "low", "off"
        preserve_thinking: bool,
        scratch: *TokenizerScratch,
        out: []i32,
    ) usize {
        return self.render_chat_tokens_with_tools_and_images(messages, &.{}, &.{}, reasoning_effort, preserve_thinking, scratch, out);
    }

    /// Render a conversation + optional OpenAI tool definitions into exact Qwen4 token IDs.
    pub fn render_chat_tokens_with_tools(
        self: *const Tokenizer,
        messages: []const ChatMessage,
        tools_json_items: []const []const u8,
        reasoning_effort: []const u8, // "xhigh", "high", "low", "off"
        preserve_thinking: bool,
        scratch: *TokenizerScratch,
        out: []i32,
    ) usize {
        return self.render_chat_tokens_with_tools_and_images(messages, tools_json_items, &.{}, reasoning_effort, preserve_thinking, scratch, out);
    }

    /// Render a multimodal conversation + optional OpenAI tool definitions into exact Qwen4 token IDs
    /// (matching `encoding_qwen4.py` + `processing_qwen4.py`: expands each image part to
    /// `<|vision_start|> + N * <|image_pad|> + <|vision_end|>` in token space and records `img.start`).
    pub fn render_chat_tokens_with_tools_and_images(
        self: *const Tokenizer,
        messages: []const ChatMessage,
        tools_json_items: []const []const u8,
        images: []vision_mod.ImageRef,
        reasoning_effort: []const u8, // "xhigh", "high", "low", "off"
        preserve_thinking: bool,
        scratch: *TokenizerScratch,
        out: []i32,
    ) usize {
        var out_len: usize = 0;
        const eff = normalize_reasoning_effort(reasoning_effort);

        // Leading system turn with reasoning effort instruction + optional # Tools block
        // (matches Qwen4ChatEncoder.encode in encoding_qwen4.py)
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
        if (tools_json_items.len > 0) {
            self.encode_segment("\n\n", true, scratch, out, &out_len);
            self.encode_segment(
                "# Tools\n\n" ++
                    "You may call one or more functions to assist with the user query.\n\n" ++
                    "You are provided with function signatures within <tools></tools> XML tags:\n" ++
                    "<tools>\n",
                true,
                scratch,
                out,
                &out_len,
            );
            for (tools_json_items) |tool_json| {
                self.encode_segment(tool_json, false, scratch, out, &out_len);
                self.encode_segment("\n", true, scratch, out, &out_len);
            }
            self.encode_segment(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                true,
                scratch,
                out,
                &out_len,
            );
            self.encode_segment("<tool_call>\n", true, scratch, out, &out_len);
            self.encode_segment(
                "<function={function-name}>\n" ++
                    "<parameter={parameter-name}>\n" ++
                    "{parameter-value}\n" ++
                    "</parameter>\n" ++
                    "</function>\n",
                false,
                scratch,
                out,
                &out_len,
            );
            self.encode_segment("</tool_call>", true, scratch, out, &out_len);
        }
        self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);

        // Compute message order with consecutive tool-result reordering by tool_call_id
        var order_buf: [1024]usize = undefined;
        const use_order = messages.len <= order_buf.len;
        if (use_order) {
            for (0..messages.len) |i| order_buf[i] = i;
            var prev_tcs: []const ToolCall = &.{};
            var i: usize = 0;
            while (i < messages.len) {
                const role = messages[i].role;
                if (std.mem.eql(u8, role, "assistant")) {
                    prev_tcs = messages[i].tool_calls;
                    i += 1;
                    continue;
                }
                if (!std.mem.eql(u8, role, "tool")) {
                    i += 1;
                    continue;
                }
                const run_start = i;
                while (i < messages.len and std.mem.eql(u8, messages[i].role, "tool")) : (i += 1) {}
                const run_len = i - run_start;
                if (run_len > 1 and prev_tcs.len > 0) {
                    var pos_buf: [1024]usize = undefined;
                    var unresolved = false;
                    var r: usize = 0;
                    while (r < run_len) : (r += 1) {
                        const tm = messages[run_start + r];
                        // Do not reorder media runs (keeps image indices strictly monotonic!).
                        if (tm.parts.len > 0) {
                            unresolved = true;
                            break;
                        }
                        const cid = tm.tool_call_id;
                        var matched: ?usize = null;
                        if (cid.len > 0) {
                            for (prev_tcs, 0..) |tc, ti| {
                                if (tc.id.len > 0 and std.mem.eql(u8, tc.id, cid)) {
                                    matched = ti;
                                    break;
                                }
                            }
                        }
                        if (matched) |mp| {
                            pos_buf[r] = mp;
                        } else {
                            unresolved = true;
                            break;
                        }
                    }
                    if (!unresolved) {
                        // Stable insertion sort on (matched_pos, original_offset)
                        var a: usize = 1;
                        while (a < run_len) : (a += 1) {
                            const key_pos = pos_buf[a];
                            const key_ord = order_buf[run_start + a];
                            var b: usize = a;
                            while (b > 0 and pos_buf[b - 1] > key_pos) : (b -= 1) {
                                pos_buf[b] = pos_buf[b - 1];
                                order_buf[run_start + b] = order_buf[run_start + b - 1];
                            }
                            pos_buf[b] = key_pos;
                            order_buf[run_start + b] = key_ord;
                        }
                    }
                }
            }
        }

        // Find last user message for preserve_thinking=false stripping
        var last_user: usize = 0;
        var has_user = false;
        for (0..messages.len) |idx| {
            const m = messages[if (use_order) order_buf[idx] else idx];
            if (std.mem.eql(u8, m.role, "user")) {
                last_user = idx;
                has_user = true;
            }
        }

        for (0..messages.len) |idx| {
            const m = messages[if (use_order) order_buf[idx] else idx];
            const role = if (std.mem.eql(u8, m.role, "developer")) "system" else m.role;
            if (std.mem.eql(u8, role, "system")) {
                self.encode_segment("<|im_start|>system\n", true, scratch, out, &out_len);
                self.encode_segment(m.content, false, scratch, out, &out_len);
                self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "user")) {
                self.encode_segment("<|im_start|>user\n", true, scratch, out, &out_len);
                self.encode_message_content(m, images, scratch, out, &out_len);
                self.encode_segment("<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "tool")) {
                self.encode_segment("<|im_start|>tool\n", true, scratch, out, &out_len);
                self.encode_message_content(m, images, scratch, out, &out_len);
                self.encode_segment("\n<|im_end|>\n", true, scratch, out, &out_len);
            } else if (std.mem.eql(u8, role, "assistant")) {
                self.encode_segment("<|im_start|>assistant\n", true, scratch, out, &out_len);
                const keep_r = preserve_thinking or !has_user or idx >= last_user;
                const trimmed_r = std.mem.trim(u8, m.reasoning, " \t\r\n");
                if (keep_r and trimmed_r.len > 0 and !std.mem.eql(u8, eff, "off")) {
                    self.encode_segment("<think>", true, scratch, out, &out_len);
                    self.encode_segment(trimmed_r, false, scratch, out, &out_len);
                    self.encode_segment("</think>", true, scratch, out, &out_len);
                } else {
                    self.encode_segment("<think></think>", true, scratch, out, &out_len);
                }
                const trimmed_c = std.mem.trim(u8, m.content, " \t\r\n");
                if (trimmed_c.len > 0) {
                    self.encode_segment(trimmed_c, false, scratch, out, &out_len);
                }
                for (m.tool_calls) |tc| {
                    self.encode_segment("<tool_call>\n", true, scratch, out, &out_len);
                    const tc_body = format_tool_call_body(tc, scratch.tc_buf);
                    self.encode_segment(tc_body, false, scratch, out, &out_len);
                    self.encode_segment("</tool_call>", true, scratch, out, &out_len);
                }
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

    fn format_tool_call_body(tc: ToolCall, buf: []u8) []const u8 {
        var bw = tiger.ByteWriter.init(buf);
        _ = bw.try_append_slice("<function=");
        _ = bw.try_append_slice(tc.name);
        _ = bw.try_append_slice(">\n");
        append_tool_call_args_xml(tc.arguments_json, &bw);
        _ = bw.try_append_slice("</function>\n");
        return bw.slice();
    }

    fn append_tool_call_args_xml(args_json: []const u8, bw: *tiger.ByteWriter) void {
        var pos: usize = 0;
        skip_ws(args_json, &pos);
        if (pos >= args_json.len) return;
        if (args_json[pos] == '{') {
            append_json_obj_params(args_json, &pos, bw);
        } else if (args_json[pos] == '[') {
            pos += 1;
            while (pos < args_json.len) {
                skip_ws(args_json, &pos);
                if (pos >= args_json.len or args_json[pos] == ']') break;
                if (args_json[pos] == ',') {
                    pos += 1;
                    continue;
                }
                if (args_json[pos] == '{') {
                    append_json_obj_params(args_json, &pos, bw);
                } else {
                    skip_json_val(args_json, &pos);
                }
            }
        }
    }

    fn append_json_obj_params(s: []const u8, pos: *usize, bw: *tiger.ByteWriter) void {
        if (pos.* >= s.len or s[pos.*] != '{') return;
        pos.* += 1;
        var kbuf: [256]u8 = undefined;
        while (pos.* < s.len) {
            skip_ws(s, pos);
            if (pos.* >= s.len) break;
            if (s[pos.*] == '}') {
                pos.* += 1;
                break;
            }
            if (s[pos.*] == ',') {
                pos.* += 1;
                continue;
            }
            if (s[pos.*] != '"') break;
            const klen = parse_json_str(s, pos, &kbuf);
            skip_ws(s, pos);
            if (pos.* >= s.len or s[pos.*] != ':') break;
            pos.* += 1;
            skip_ws(s, pos);
            if (pos.* >= s.len) break;

            _ = bw.try_append_slice("<parameter=");
            _ = bw.try_append_slice(kbuf[0..klen]);
            _ = bw.try_append_slice(">\n");
            if (s[pos.*] == '"') {
                // String parameter value -> unescaped text directly (matches encoding_qwen4.py._as_text)
                const n = parse_json_str(s, pos, bw.buffer[bw.length..]);
                bw.length += n;
            } else {
                // Non-string JSON value (number, bool, null, object, array) -> raw JSON
                const vstart = pos.*;
                skip_json_val(s, pos);
                const raw = std.mem.trim(u8, s[vstart..pos.*], " \t\r\n");
                _ = bw.try_append_slice(raw);
            }
            _ = bw.try_append_slice("\n</parameter>\n");
        }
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

const Utf8Cp = struct {
    cp: u21,
    len: usize,
};

fn decode_utf8_cp(text: []const u8, pos: usize) Utf8Cp {
    const b0 = text[pos];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    const seq_len = std.unicode.utf8ByteSequenceLength(b0) catch return .{ .cp = b0, .len = 1 };
    if (pos + seq_len > text.len) return .{ .cp = b0, .len = 1 };
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch return .{ .cp = b0, .len = 1 };
    return .{ .cp = cp, .len = seq_len };
}

fn to_ascii_lower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + ('a' - 'A') else c;
}

fn is_newline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn is_ws(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or
        cp == 0xA0 or cp == 0x3000 or (cp >= 0x2000 and cp <= 0x200A);
}

fn is_digit(cp: u21) bool {
    return (cp >= '0' and cp <= '9') or (cp >= 0xFF10 and cp <= 0xFF19);
}

fn is_letter_or_mark(cp: u21) bool {
    if (cp < 0x80) {
        return (cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z');
    }
    if (is_ws(cp) or is_digit(cp)) return false;
    // Exclude common non-ASCII punctuation, symbols, box-drawing, arrows, and emoji.
    if (cp <= 0x00BF or cp == 0x00D7 or cp == 0x00F7) return false;
    if (cp >= 0x2000 and cp <= 0x2BFF) return false;
    if (cp >= 0x3000 and cp <= 0x303F) return false;
    if (cp >= 0xFE30 and cp <= 0xFE6F) return false;
    if ((cp >= 0xFF00 and cp <= 0xFF0F) or (cp >= 0xFF1A and cp <= 0xFF20) or
        (cp >= 0xFF3B and cp <= 0xFF40) or (cp >= 0xFF5B and cp <= 0xFF65)) return false;
    if (cp >= 0x1F000 and cp <= 0x1FFFF) return false;
    return true;
}

fn is_punct_or_symbol(cp: u21) bool {
    return !is_ws(cp) and !is_letter_or_mark(cp) and !is_digit(cp);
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

pub fn skip_ws(s: []const u8, pos: *usize) void {
    while (pos.* < s.len) {
        const c = s[pos.*];
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') pos.* += 1 else break;
    }
}

pub fn parse_i64(s: []const u8, pos: *usize) i64 {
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

pub fn parse_json_str(s: []const u8, pos: *usize, out: []u8) usize {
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
                            if (lo >= 0xDC00 and lo <= 0xDFFF) {
                                pos.* += 6;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xD800 and cp <= 0xDFFF) {
                            cp = 0xFFFD;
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

pub fn skip_json_val(s: []const u8, pos: *usize) void {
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
