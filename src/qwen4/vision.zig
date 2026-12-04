// Qwen4-35B-A3B Vision Encoder host controller (matching Qwen4VLProcessor + qwen4_moe_vision / Qwen3-VL ViT).
//
// - Probes PNG / JPEG / WebP images in memory, plans smart_resize dimensions (multiples of 32 px: 16x16 patch x 2x2 merge),
//   and emits `<|vision_start|> + N * <|image_pad|> + <|vision_end|>` in token space.
// - Lazily loads the 333 `model.visual.*` BF16 tensors from `qwen4-model.safetensors` into pinned host RAM (~855 MiB)
//   on the first image, pre-summing the temporal kt=2 Conv3D patch kernel for still images.
// - Streams 1 ViT layer ahead over PCIe into the engine's prefill scratch workspace (ZERO permanent VRAM overhead!).
// - Caches encoded [tokens, 2048] FP32 embeddings in pinned host RAM (LRU, 8 entries kept) keyed by image bytes hash.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("../tiger.zig");

pub const embed_dim: usize = constants.hidden_dim; // 2048
pub const vision_start_token: i32 = constants.vision_start_token_id; // 248053
pub const vision_end_token: i32 = constants.vision_end_token_id; // 248054
pub const image_pad_token: i32 = constants.image_token_id; // 248056

pub const images_per_request_max: usize = 64;
pub const request_pixels_max: u64 = 64 * 1024 * 1024;
pub const max_tokens_default: u32 = 1600;
pub const min_pixels_default: u64 = 65536; // preprocessor_config.json shortest_edge = 65536 (64 tokens = 256x256)
pub const max_pixels_model: u64 = 16777216; // preprocessor_config.json longest_edge = 16777216

const vd: usize = 1152;
const vff: usize = 4304;
const vlayers: usize = 27;
const patch: usize = 16;
const merge_size: u32 = 2;
const factor: u32 = patch * merge_size; // 32 pixels per merged visual token
const patch_in: usize = 3 * patch * patch; // 768 (temporal kt=2 pre-summed)
const vgrid: usize = 48; // 48 * 48 = 2304
const vmerged: usize = 4 * vd; // 4608

// Host block layouts (bytes): MUST match cuda/qwen4/kernels_vision.cu (asserted at load time).
const l_qkv_w: usize = 0;
const l_o_w: usize = l_qkv_w + 3 * vd * vd * 2;
const l_fc1_w: usize = l_o_w + vd * vd * 2;
const l_fc2_w: usize = l_fc1_w + vff * vd * 2;
const l_vec: usize = l_fc2_w + vd * vff * 2;
const lv_ln1_w: usize = 0;
const lv_ln1_b: usize = 1 * vd;
const lv_ln2_w: usize = 2 * vd;
const lv_ln2_b: usize = 3 * vd;
const lv_qkv_b: usize = 4 * vd;
const lv_o_b: usize = 7 * vd;
const lv_fc1_b: usize = 8 * vd;
const lv_fc2_b: usize = 8 * vd + vff;
const lv_count: usize = 9 * vd + vff; // 14,672 floats
const layer_bytes: usize = l_vec + lv_count * 4;

const g_patch_w: usize = 0;
const g_patch_b: usize = g_patch_w + vd * patch_in * 2;
const g_pos: usize = g_patch_b + vd * 4;
const glob_bytes: usize = g_pos + vgrid * vgrid * vd * 4;

const p_fc1_w: usize = 0;
const p_fc2_w: usize = p_fc1_w + vmerged * vmerged * 2;
const p_vec: usize = p_fc2_w + embed_dim * vmerged * 2;
const pv_ln_w: usize = 0;
const pv_ln_b: usize = vd;
const pv_fc1_b: usize = 2 * vd;
const pv_fc2_b: usize = 2 * vd + vmerged;
const pv_count: usize = 2 * vd + vmerged + embed_dim; // 8,960 floats
const proj_bytes: usize = p_vec + pv_count * 4;

/// One image of a request, as parsed and planned by the server/CLI.
pub const ImageRef = struct {
    hash: u64 = 0,
    bytes: []const u8 = &.{}, // encoded file bytes (PNG/JPEG/WebP), valid for the request
    w: u32 = 0,
    h: u32 = 0,
    tw: u32 = 0, // smart_resize target width (multiple of 32)
    th: u32 = 0, // smart_resize target height (multiple of 32)
    gw: u32 = 0, // patch grid width (tw / 16, even)
    gh: u32 = 0, // patch grid height (th / 16, even)
    mw: u32 = 0, // merged token grid width (gw / 2)
    mh: u32 = 0, // merged token grid height (gh / 2)
    tokens: u32 = 0, // mw * mh
    start: u32 = 0, // first <|image_pad|> token position in the prompt
};

pub const SessionImage = struct {
    start: u32 = 0,
    tokens: u32 = 0,
    mw: u32 = 0,
    mh: u32 = 0,
    hash: u64 = 0,
};

pub const Plan = struct {
    tw: u32,
    th: u32,
    gw: u32,
    gh: u32,
    mw: u32,
    mh: u32,
    tokens: u32,
};

/// Python-style round-half-to-even (matches `round()` in Qwen3VL smart_resize / `std::nearbyint`).
fn round_half_even(x: f64) u64 {
    if (x <= 0.0) return 0;
    const fl = @floor(x);
    const frac = x - fl;
    const base: u64 = @intFromFloat(fl);
    if (frac > 0.5) return base + 1;
    if (frac < 0.5) return base;
    return if ((base & 1) == 1) base + 1 else base;
}

/// Qwen3-VL / Qwen4 `smart_resize`: picks target (tw, th) multiples of 32 within [min_pixels, max_pixels]
/// while respecting `max_tokens` and max 1024 patches/side.
pub fn plan(w: u32, h: u32, max_tokens: u32) Plan {
    tiger.assert(w > 0 and h > 0 and max_tokens >= 1);
    const f_u64: u64 = factor;
    const f_f64: f64 = @floatFromInt(factor);
    const w_f: f64 = @floatFromInt(w);
    const h_f: f64 = @floatFromInt(h);
    const max_px: u64 = @min(max_pixels_model, @as(u64, max_tokens) * f_u64 * f_u64);
    const min_px: u64 = @min(min_pixels_default, max_px);

    var h_bar: u64 = round_half_even(h_f / f_f64) * f_u64;
    var w_bar: u64 = round_half_even(w_f / f_f64) * f_u64;
    if (h_bar * w_bar > max_px) {
        const beta = @sqrt((h_f * w_f) / @as(f64, @floatFromInt(max_px)));
        h_bar = @max(@as(u64, 1), @as(u64, @intFromFloat(@floor(h_f / beta / f_f64)))) * f_u64;
        w_bar = @max(@as(u64, 1), @as(u64, @intFromFloat(@floor(w_f / beta / f_f64)))) * f_u64;
    } else if (h_bar * w_bar < min_px) {
        const beta = @sqrt(@as(f64, @floatFromInt(min_px)) / (h_f * w_f));
        h_bar = @max(@as(u64, 1), @as(u64, @intFromFloat(@ceil(h_f * beta / f_f64)))) * f_u64;
        w_bar = @max(@as(u64, 1), @as(u64, @intFromFloat(@ceil(w_f * beta / f_f64)))) * f_u64;
    }

    var mw: u64 = @max(@as(u64, 1), @min(@as(u64, 512), w_bar / f_u64));
    var mh: u64 = @max(@as(u64, 1), @min(@as(u64, 512), h_bar / f_u64));
    while (mw * mh > max_tokens) {
        if (mw >= mh and mw > 1) {
            mw -= 1;
        } else if (mh > 1) {
            mh -= 1;
        } else {
            break;
        }
    }
    const mw_u32: u32 = @intCast(mw);
    const mh_u32: u32 = @intCast(mh);
    return .{
        .tw = mw_u32 * factor,
        .th = mh_u32 * factor,
        .gw = mw_u32 * merge_size,
        .gh = mh_u32 * merge_size,
        .mw = mw_u32,
        .mh = mh_u32,
        .tokens = mw_u32 * mh_u32,
    };
}

pub const ProbeResult = union(enum) {
    ok: struct { w: u32, h: u32 },
    unsupported,
    broken,
};

pub fn probe(bytes: []const u8) ProbeResult {
    var w: c_int = 0;
    var h: c_int = 0;
    const fmt = cuda.squid_image_probe(bytes.ptr, bytes.len, &w, &h);
    if (fmt == 0) return .unsupported;
    if (fmt < 0) return .broken;
    return .{ .ok = .{ .w = @intCast(w), .h = @intCast(h) } };
}

fn hex_nibble_u8(c: u8) ?u8 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return null;
}

/// Base64 decoder (standard or URL-safe alphabet); skips whitespace, JSON `\/`, `\n`, `\r`, `\t`, `\u00XX`
/// escapes and validates trailing `=` padding.
pub fn base64_decode(src: []const u8, out: []u8) ?usize {
    var acc: u32 = 0;
    var bits: u5 = 0;
    var n: usize = 0;
    var pad_count: u8 = 0;
    var i: usize = 0;
    while (i < src.len) : (i += 1) {
        var c: u8 = src[i];
        if (c == '\\') {
            if (i + 1 >= src.len) return null;
            switch (src[i + 1]) {
                '/' => {
                    i += 1;
                    c = '/';
                },
                'n', 'r', 't' => {
                    i += 1;
                    continue;
                },
                'u' => {
                    if (i + 5 >= src.len) return null;
                    const h0 = hex_nibble_u8(src[i + 2]) orelse return null;
                    const h1 = hex_nibble_u8(src[i + 3]) orelse return null;
                    const h2 = hex_nibble_u8(src[i + 4]) orelse return null;
                    const h3 = hex_nibble_u8(src[i + 5]) orelse return null;
                    if (h0 != 0 or h1 != 0) return null;
                    c = (h2 << 4) | h3;
                    i += 5;
                },
                else => return null,
            }
        }
        if (c == ' ' or c == '\n' or c == '\r' or c == '\t') continue;
        if (c == '=') {
            pad_count += 1;
            if (pad_count > 2) return null;
            continue;
        }
        if (pad_count > 0) return null;
        const v: u32 = switch (c) {
            'A'...'Z' => c - 'A',
            'a'...'z' => c - 'a' + 26,
            '0'...'9' => c - '0' + 52,
            '+', '-' => 62,
            '/', '_' => 63,
            else => return null,
        };
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (n >= out.len) return null;
            out[n] = @truncate(acc >> bits);
            n += 1;
            acc &= (@as(u32, 1) << bits) - 1;
        }
    }
    if (bits == 6) return null;
    if (pad_count == 1 and bits != 2) return null;
    if (pad_count == 2 and bits != 4) return null;
    return n;
}

const CacheEntry = struct {
    hash: u64 = 0,
    tokens: u32 = 0,
    cap: u32 = 0,
    data: ?[*]f32 = null,
    stamp: u64 = 0,
    request: u64 = 0,
};
const cache_keep: usize = 8;

pub const Vision = struct {
    model_dir: []const u8 = "",
    max_tokens: u32 = max_tokens_default,
    host: ?[*]u8 = null, // pinned: glob | 27 layers | proj
    stage: ?[*]u8 = null, // pinned: fp16 patches | rope tables
    stage_bytes: usize = 0,
    load_failed: bool = false,
    cache: [images_per_request_max]CacheEntry = @splat(.{}),
    clock: u64 = 0,
    request: u64 = 0,
    dbg: ?[*]f32 = null, // SQUID_VISION_DUMP
    encodes: u64 = 0,
    cache_hits: u64 = 0,

    pub fn init(self: *Vision, model_dir: []const u8, scratch_bytes: u64) void {
        self.* = .{};
        self.model_dir = model_dir;

        if (tiger.getenv("SQUID_VISION")) |v| {
            if (v[0] == '0') {
                self.max_tokens = 0;
                self.load_failed = true;
                tiger.print_stdout("[vision] disabled by SQUID_VISION=0\n", .{});
                return;
            }
        }

        var mt: u32 = max_tokens_default;
        if (tiger.getenv("SQUID_IMAGE_MAX_TOKENS")) |v| {
            mt = std.fmt.parseInt(u32, std.mem.span(v), 10) catch mt;
        }
        var fit: u32 = 0;
        while (fit < 16384 and cuda.q4_vision_scratch_bytes(@intCast(4 * (fit + 1))) <= scratch_bytes) {
            fit += 1;
        }
        if (fit == 0) {
            self.max_tokens = 0;
            self.load_failed = true;
            tiger.print_stdout("[vision] prefill scratch ({d} MiB) cannot hold 1 image token; images off\n", .{scratch_bytes >> 20});
            return;
        }
        self.max_tokens = @max(1, @min(mt, fit));
        tiger.print_stdout(
            "[vision] Qwen4 vision on: up to {d} tokens/image (SQUID_IMAGE_MAX_TOKENS; prefill scratch fits {d}); encoder weights load lazily on first image\n",
            .{ self.max_tokens, fit },
        );
    }

    pub fn deinit(self: *Vision) void {
        for (&self.cache) |*e| {
            if (e.data) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
            e.* = .{};
        }
        if (self.dbg) |p| {
            _ = cuda.q4_cuda_free_host(@ptrCast(p));
            self.dbg = null;
        }
        if (self.stage) |p| {
            _ = cuda.q4_cuda_free_host(@ptrCast(p));
            self.stage = null;
        }
        if (self.host) |p| {
            _ = cuda.q4_cuda_free_host(@ptrCast(p));
            self.host = null;
        }
        self.* = .{};
    }

    pub fn begin_request(self: *Vision) void {
        self.trim();
        self.request += 1;
    }

    fn lookup(self: *Vision, hash: u64, tokens: u32) ?[*]const f32 {
        for (&self.cache) |*e| {
            if (e.data) |p| {
                if (e.tokens == tokens and e.hash == hash and e.tokens > 0) {
                    self.clock += 1;
                    e.stamp = self.clock;
                    e.request = self.request;
                    return p;
                }
            }
        }
        return null;
    }

    fn take_slot(self: *Vision, tokens: u32) ?*CacheEntry {
        var allocated: usize = 0;
        for (&self.cache) |*e| {
            if (e.data != null) allocated += 1;
        }
        var victim: ?*CacheEntry = null;
        for (&self.cache) |*e| {
            if (e.data != null and e.request == self.request) continue;
            if (allocated < cache_keep and e.data == null) {
                victim = e;
                break;
            }
            if (e.data == null) {
                if (victim == null) victim = e;
                continue;
            }
            if (victim) |v| {
                if (v.data == null or e.stamp < v.stamp) victim = e;
            } else {
                victim = e;
            }
        }
        const e = victim orelse return null;
        e.hash = 0;
        e.tokens = 0;
        e.stamp = 0;
        e.request = 0;
        if (e.data) |old_ptr| {
            if (e.cap < tokens) {
                _ = cuda.q4_cuda_free_host(@ptrCast(old_ptr));
                e.data = null;
                e.cap = 0;
            }
        }
        if (e.data == null) {
            var p: ?*anyopaque = null;
            if (cuda.q4_cuda_malloc_host_pinned(&p, @as(usize, tokens) * embed_dim * 4, 0) != 0) return null;
            const raw = p orelse return null;
            e.data = @ptrCast(@alignCast(raw));
            e.cap = tokens;
        }
        return e;
    }

    fn trim(self: *Vision) void {
        while (true) {
            var allocated: usize = 0;
            var lru: ?*CacheEntry = null;
            for (&self.cache) |*e| {
                if (e.data == null) continue;
                allocated += 1;
                if (lru) |cur| {
                    if (e.stamp < cur.stamp) lru = e;
                } else {
                    lru = e;
                }
            }
            if (allocated <= cache_keep) return;
            const victim = lru orelse return;
            if (victim.data) |p| _ = cuda.q4_cuda_free_host(@ptrCast(p));
            victim.* = .{};
        }
    }

    fn ensure_loaded(self: *Vision) bool {
        if (self.max_tokens == 0) return false;
        if (self.host != null) return true;
        if (self.load_failed) return false;
        self.load_failed = !self.load();
        return !self.load_failed;
    }

    pub fn ready(self: *Vision) bool {
        return self.ensure_loaded();
    }

    fn load(self: *Vision) bool {
        const t0 = tiger.clock_monotonic_ns();
        if (cuda.q4_vision_layer_bytes() != layer_bytes or
            cuda.q4_vision_glob_bytes() != glob_bytes or
            cuda.q4_vision_proj_bytes() != proj_bytes)
        {
            tiger.print_stdout("[vision] host layout mismatch with CUDA encoder; images off\n", .{});
            return false;
        }

        var path_buf: [1024]u8 = undefined;
        const path_z = tiger.format_path_z(&path_buf, self.model_dir, "/qwen4-model.safetensors");
        const sf = std.heap.page_allocator.create(safetensors.SafetensorsFile) catch return false;
        defer std.heap.page_allocator.destroy(sf);
        sf.* = .{};
        if (!sf.open_file(path_z)) {
            tiger.print_stdout("[vision] cannot open {s}; images off\n", .{path_z});
            return false;
        }
        defer sf.close_file();
        if (sf.lookup_optional("model.visual.patch_embed.proj.weight") == null) {
            tiger.print_stdout("[vision] model has no vision encoder (model.visual.*); images off\n", .{});
            return false;
        }

        const total: usize = glob_bytes + vlayers * layer_bytes + proj_bytes;
        var hp: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&hp, total, 0) != 0) {
            tiger.print_stdout("[vision] cannot pin {d} MiB host RAM for vision encoder; images off\n", .{total >> 20});
            return false;
        }
        const hp_raw = hp orelse return false;
        const host: [*]u8 = @ptrCast(hp_raw);
        const tmp = std.heap.page_allocator.alloc(u8, vmerged * vmerged * 2) catch {
            _ = cuda.q4_cuda_free_host(hp_raw);
            return false;
        };
        defer std.heap.page_allocator.free(tmp);

        var ld: Loader = .{ .sf = sf, .tmp = tmp };

        // Globals: pre-sum patch_embed.proj.weight [1152, 3, 2, 16, 16] across kt=2 -> [1152, 3, 16, 16] FP16!
        ld.put_patch_conv3d_summed(host + g_patch_w, "model.visual.patch_embed.proj.weight");
        ld.put_f32(host + g_patch_b, "model.visual.patch_embed.proj.bias", vd);
        ld.put_f32(host + g_pos, "model.visual.pos_embed.weight", vgrid * vgrid * vd);

        var name_buf: [160]u8 = undefined;
        for (0..vlayers) |l| {
            const lb: [*]u8 = host + glob_bytes + l * layer_bytes;
            const Item = struct { off: usize, suffix: []const u8, n: usize, half: bool };
            const items = [_]Item{
                .{ .off = l_qkv_w, .suffix = "attn.qkv.weight", .n = 3 * vd * vd, .half = true },
                .{ .off = l_o_w, .suffix = "attn.proj.weight", .n = vd * vd, .half = true },
                .{ .off = l_fc1_w, .suffix = "mlp.linear_fc1.weight", .n = vff * vd, .half = true },
                .{ .off = l_fc2_w, .suffix = "mlp.linear_fc2.weight", .n = vd * vff, .half = true },
                .{ .off = l_vec + lv_ln1_w * 4, .suffix = "norm1.weight", .n = vd, .half = false },
                .{ .off = l_vec + lv_ln1_b * 4, .suffix = "norm1.bias", .n = vd, .half = false },
                .{ .off = l_vec + lv_ln2_w * 4, .suffix = "norm2.weight", .n = vd, .half = false },
                .{ .off = l_vec + lv_ln2_b * 4, .suffix = "norm2.bias", .n = vd, .half = false },
                .{ .off = l_vec + lv_qkv_b * 4, .suffix = "attn.qkv.bias", .n = 3 * vd, .half = false },
                .{ .off = l_vec + lv_o_b * 4, .suffix = "attn.proj.bias", .n = vd, .half = false },
                .{ .off = l_vec + lv_fc1_b * 4, .suffix = "mlp.linear_fc1.bias", .n = vff, .half = false },
                .{ .off = l_vec + lv_fc2_b * 4, .suffix = "mlp.linear_fc2.bias", .n = vd, .half = false },
            };
            for (items) |it| {
                const name = std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.{s}", .{ l, it.suffix }) catch unreachable;
                if (it.half) ld.put_f16(lb + it.off, name, it.n) else ld.put_f32(lb + it.off, name, it.n);
            }
        }

        // PatchMerger
        const pb: [*]u8 = host + glob_bytes + vlayers * layer_bytes;
        ld.put_f16(pb + p_fc1_w, "model.visual.merger.linear_fc1.weight", vmerged * vmerged);
        ld.put_f16(pb + p_fc2_w, "model.visual.merger.linear_fc2.weight", embed_dim * vmerged);
        ld.put_f32(pb + p_vec + pv_ln_w * 4, "model.visual.merger.norm.weight", vd);
        ld.put_f32(pb + p_vec + pv_ln_b * 4, "model.visual.merger.norm.bias", vd);
        ld.put_f32(pb + p_vec + pv_fc1_b * 4, "model.visual.merger.linear_fc1.bias", vmerged);
        ld.put_f32(pb + p_vec + pv_fc2_b * 4, "model.visual.merger.linear_fc2.bias", embed_dim);

        if (!ld.ok) {
            _ = cuda.q4_cuda_free_host(hp_raw);
            tiger.print_stdout("[vision] encoder weights did not match expected shapes; images off\n", .{});
            return false;
        }

        const p_max: usize = 4 * @as(usize, self.max_tokens);
        self.stage_bytes = p_max * patch_in * 2 + 4 * 18 * 1024 * 4;
        var sp: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&sp, self.stage_bytes, 0) != 0) {
            _ = cuda.q4_cuda_free_host(hp_raw);
            return false;
        }
        const sp_raw = sp orelse {
            _ = cuda.q4_cuda_free_host(hp_raw);
            return false;
        };
        self.stage = @ptrCast(sp_raw);

        if (tiger.getenv("SQUID_VISION_DUMP") != null) {
            var dp: ?*anyopaque = null;
            if (cuda.q4_cuda_malloc_host_pinned(&dp, 3 * p_max * vd * 4, 0) == 0) {
                if (dp) |dp_raw| self.dbg = @ptrCast(@alignCast(dp_raw));
            }
        }

        self.host = host;
        const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e6;
        tiger.print_stdout(
            "[vision] Qwen4 ViT weights loaded: {d} MiB pinned host RAM in {d:.0} ms{s}\n",
            .{ total >> 20, ms, if (ld.f16_overflow) " (WARNING: fp16 overflow)" else "" },
        );
        return true;
    }

    /// Encode `img` (or hit LRU cache) into pinned host `[tokens, 2048]` FP32 embeddings.
    pub fn embeddings(
        self: *Vision,
        img: *const ImageRef,
        scratch: *anyopaque,
        scratch_bytes: u64,
        stream: ?*anyopaque,
    ) ?[*]const f32 {
        if (self.lookup(img.hash, img.tokens)) |p| {
            self.cache_hits += 1;
            return p;
        }
        if (!self.ensure_loaded()) return null;
        const t0 = tiger.clock_monotonic_ns();
        var w: c_int = 0;
        var h: c_int = 0;
        const rgb = cuda.squid_image_decode_rgb(img.bytes.ptr, img.bytes.len, &w, &h) orelse {
            tiger.print_stdout("[vision] image decode failed\n", .{});
            return null;
        };
        defer cuda.squid_image_free(rgb);
        if (w != img.w or h != img.h or img.tokens > self.max_tokens) return null;
        const t1 = tiger.clock_monotonic_ns();

        const stage = self.stage orelse return null;
        const patches: [*]f16 = @ptrCast(@alignCast(stage));
        const P: usize = @as(usize, img.gw) * img.gh;
        const rope: [*]f32 = @ptrCast(@alignCast(stage + 4 * @as(usize, self.max_tokens) * patch_in * 2));
        if (img.tw == img.w and img.th == img.h) {
            fill_patches_u8(rgb[0 .. @as(usize, img.w) * img.h * 3], img.tw, img.gw, img.gh, patches[0 .. P * patch_in]);
        } else {
            const rs = resize_bicubic(rgb[0 .. @as(usize, img.w) * img.h * 3], img.w, img.h, img.tw, img.th) orelse return null;
            defer std.heap.page_allocator.free(rs);
            fill_patches_f32(rs, img.tw, img.gw, img.gh, patches[0 .. P * patch_in]);
        }
        fill_rope(rope, img.gw, img.gh);
        const t2 = tiger.clock_monotonic_ns();

        const slot = self.take_slot(img.tokens) orelse return null;
        const out_ptr = slot.data orelse return null;
        const host = self.host orelse return null;
        const args: cuda.Q4VisionArgs = .{
            .glob = @ptrCast(host),
            .layers = @ptrCast(host + glob_bytes),
            .proj = @ptrCast(host + glob_bytes + vlayers * layer_bytes),
            .patches = @ptrCast(patches),
            .rope = rope,
            .out = out_ptr,
            .dbg = self.dbg,
            .scratch = scratch,
            .scratch_bytes = scratch_bytes,
            .gw = @intCast(img.gw),
            .gh = @intCast(img.gh),
        };
        const rc = cuda.q4_vision_forward(&args, stream);
        if (rc != 0 or cuda.q4_cuda_stream_sync(stream.?) != 0) {
            tiger.print_stdout("[vision] encoder failed ({d})\n", .{rc});
            return null;
        }
        const t3 = tiger.clock_monotonic_ns();
        self.clock += 1;
        slot.* = .{
            .hash = img.hash,
            .tokens = img.tokens,
            .cap = slot.cap,
            .data = out_ptr,
            .stamp = self.clock,
            .request = self.request,
        };
        self.encodes += 1;
        tiger.print_stdout(
            "[vision] image {d}x{d} -> {d}x{d} ({d} tokens): decode {d:.0} ms, preprocess {d:.0} ms, encoder {d:.0} ms\n",
            .{
                img.w, img.h, img.tw, img.th, img.tokens,
                @as(f64, @floatFromInt(t1 - t0)) / 1e6,
                @as(f64, @floatFromInt(t2 - t1)) / 1e6,
                @as(f64, @floatFromInt(t3 - t2)) / 1e6,
            },
        );
        if (self.dbg) |d| dump_debug(d, out_ptr, img);
        return out_ptr;
    }
};

const Loader = struct {
    sf: *safetensors.SafetensorsFile,
    tmp: []u8,
    ok: bool = true,
    f16_overflow: bool = false,

    fn bf16(self: *Loader, name: []const u8, n: usize) ?[]const u16 {
        const info = self.sf.lookup_optional(name) orelse {
            tiger.print_stdout("[vision] missing tensor {s}\n", .{name});
            self.ok = false;
            return null;
        };
        if (info.dtype != .bf16) {
            tiger.print_stdout("[vision] tensor {s}: dtype {s}, expected BF16\n", .{ name, @tagName(info.dtype) });
            self.ok = false;
            return null;
        }
        if (info.byte_length != n * 2 or n * 2 > self.tmp.len) {
            tiger.print_stdout("[vision] tensor {s}: {d} bytes, expected {d}\n", .{ name, info.byte_length, n * 2 });
            self.ok = false;
            return null;
        }
        self.sf.copy_to_host(info, self.tmp.ptr, n * 2);
        const p: [*]const u16 = @ptrCast(@alignCast(self.tmp.ptr));
        return p[0..n];
    }

    /// Pre-sum Conv3D weight [1152, 3, 2, 16, 16] BF16 along kt=2 -> [1152, 3 * 16 * 16] FP16 (exact for still images!).
    fn put_patch_conv3d_summed(self: *Loader, dst: [*]u8, name: []const u8) void {
        const n_raw = vd * 3 * 2 * patch * patch;
        const src = self.bf16(name, n_raw) orelse return;
        const out: [*]f16 = @ptrCast(@alignCast(dst));
        const p2 = patch * patch; // 256
        var big: bool = false;
        for (0..vd) |o| {
            for (0..3) |c| {
                const base_t0 = ((o * 3 + c) * 2 + 0) * p2;
                const base_t1 = ((o * 3 + c) * 2 + 1) * p2;
                const dst_base = o * patch_in + c * p2;
                for (0..p2) |k| {
                    const f0: f32 = @bitCast(@as(u32, src[base_t0 + k]) << 16);
                    const f1: f32 = @bitCast(@as(u32, src[base_t1 + k]) << 16);
                    const s = f0 + f1;
                    if (@abs(s) > 65504.0) big = true;
                    out[dst_base + k] = @floatCast(s);
                }
            }
        }
        if (big) self.f16_overflow = true;
    }

    fn put_f16(self: *Loader, dst: [*]u8, name: []const u8, n: usize) void {
        const src = self.bf16(name, n) orelse return;
        const out: [*]f16 = @ptrCast(@alignCast(dst));
        const V = 16;
        var i: usize = 0;
        var big: bool = false;
        while (i + V <= n) : (i += V) {
            const b: @Vector(V, u16) = src[i..][0..V].*;
            const b32: @Vector(V, u32) = b;
            const sh: @Vector(V, u5) = @splat(16);
            const f: @Vector(V, f32) = @bitCast(b32 << sh);
            big = big or @reduce(.Max, @abs(f)) > 65504.0;
            const hv: @Vector(V, f16) = @floatCast(f);
            out[i..][0..V].* = hv;
        }
        while (i < n) : (i += 1) {
            const f: f32 = @bitCast(@as(u32, src[i]) << 16);
            big = big or @abs(f) > 65504.0;
            out[i] = @floatCast(f);
        }
        if (big) self.f16_overflow = true;
    }

    fn put_f32(self: *Loader, dst: [*]u8, name: []const u8, n: usize) void {
        const src = self.bf16(name, n) orelse return;
        const out: [*]f32 = @ptrCast(@alignCast(dst));
        for (0..n) |i| out[i] = @bitCast(@as(u32, src[i]) << 16);
    }
};

// Patches [P][3, 16, 16] (CHW inside each patch) ordered in 2x2 spatial-merge block order (ty, tx, dy, dx),
// normalized with mean=0.5, std=0.5 -> (x - 127.5) / 127.5.
fn fill_patches_u8(rgb: []const u8, tw: u32, gw: u32, gh: u32, out: []f16) void {
    const mw: usize = gw / 2;
    const mh: usize = gh / 2;
    const p2: usize = patch * patch;
    var p: usize = 0;
    for (0..mh) |ty| {
        for (0..mw) |tx| {
            for (0..2) |dy| {
                for (0..2) |dx| {
                    const gy = ty * 2 + dy;
                    const gx = tx * 2 + dx;
                    const o = out[p * patch_in ..][0..patch_in];
                    for (0..patch) |py| {
                        const y = gy * patch + py;
                        for (0..patch) |px| {
                            const x = gx * patch + px;
                            const s = (y * tw + x) * 3;
                            const k = py * patch + px;
                            inline for (0..3) |c| {
                                o[c * p2 + k] = @floatCast((@as(f32, @floatFromInt(rgb[s + c])) - 127.5) / 127.5);
                            }
                        }
                    }
                    p += 1;
                }
            }
        }
    }
}

fn fill_patches_f32(rgb: []const f32, tw: u32, gw: u32, gh: u32, out: []f16) void {
    const mw: usize = gw / 2;
    const mh: usize = gh / 2;
    const p2: usize = patch * patch;
    var p: usize = 0;
    for (0..mh) |ty| {
        for (0..mw) |tx| {
            for (0..2) |dy| {
                for (0..2) |dx| {
                    const gy = ty * 2 + dy;
                    const gx = tx * 2 + dx;
                    const o = out[p * patch_in ..][0..patch_in];
                    for (0..patch) |py| {
                        const y = gy * patch + py;
                        for (0..patch) |px| {
                            const x = gx * patch + px;
                            const s = (y * tw + x) * 3;
                            const k = py * patch + px;
                            inline for (0..3) |c| {
                                o[c * p2 + k] = @floatCast((rgb[s + c] - 127.5) / 127.5);
                            }
                        }
                    }
                    p += 1;
                }
            }
        }
    }
}

// Qwen3-VL / Qwen4 2D Vision RoPE tables in double:
//   inv_freq[i] = 10000^(-2*i / 36) for i in 0..18
//   layout: [cos_h (gh*18) | sin_h (gh*18) | cos_w (gw*18) | sin_w (gw*18)]
pub fn fill_rope(out: [*]f32, gw: u32, gh: u32) void {
    var inv: [18]f64 = undefined;
    for (0..18) |i| {
        inv[i] = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(2 * i)) / 36.0);
    }
    var o: usize = 0;
    const dims = [2]usize{ gh, gw };
    inline for (0..2) |axis| {
        const n = dims[axis];
        for (0..n) |p| {
            for (0..18) |i| out[o + p * 18 + i] = @floatCast(@cos(@as(f64, @floatFromInt(p)) * inv[i]));
        }
        o += n * 18;
        for (0..n) |p| {
            for (0..18) |i| out[o + p * 18 + i] = @floatCast(@sin(@as(f64, @floatFromInt(p)) * inv[i]));
        }
        o += n * 18;
    }
}

// Catmull-Rom / PIL bicubic filter kernel (a = -0.5).
inline fn cubic_weight(x_in: f64) f64 {
    const x = @abs(x_in);
    if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

// Antialiased separable bicubic resize of RGB8 [h][w][3] to f32 [th][tw][3] (matches PIL/torchvision BICUBIC).
fn resize_bicubic(rgb: []const u8, w: u32, h: u32, tw: u32, th: u32) ?[]f32 {
    const pa = std.heap.page_allocator;
    const mid = pa.alloc(f32, @as(usize, tw) * h * 3) catch return null;
    defer pa.free(mid);
    const out = pa.alloc(f32, @as(usize, tw) * th * 3) catch return null;

    const sx: f64 = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(tw));
    const sy: f64 = @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(th));
    const filter_x: f64 = @max(1.0, sx);
    const filter_y: f64 = @max(1.0, sy);
    const support_x: f64 = 2.0 * filter_x;
    const support_y: f64 = 2.0 * filter_y;

    // Horizontal pass
    for (0..tw) |ox| {
        const center: f64 = (@as(f64, @floatFromInt(ox)) + 0.5) * sx - 0.5;
        const left: i64 = @max(@as(i64, 0), @as(i64, @intFromFloat(@ceil(center - support_x))));
        const right: i64 = @min(@as(i64, @intCast(w)) - 1, @as(i64, @intFromFloat(@floor(center + support_x))));
        var wsum: f64 = 0.0;
        var xi = left;
        while (xi <= right) : (xi += 1) {
            wsum += cubic_weight((@as(f64, @floatFromInt(xi)) - center) / filter_x);
        }
        const inv_w = if (wsum != 0.0) 1.0 / wsum else 0.0;
        for (0..h) |y| {
            var acc: [3]f64 = .{ 0, 0, 0 };
            xi = left;
            while (xi <= right) : (xi += 1) {
                const wt = cubic_weight((@as(f64, @floatFromInt(xi)) - center) / filter_x) * inv_w;
                const s = (y * w + @as(usize, @intCast(xi))) * 3;
                inline for (0..3) |c| acc[c] += wt * @as(f64, @floatFromInt(rgb[s + c]));
            }
            inline for (0..3) |c| {
                mid[(y * tw + ox) * 3 + c] = @floatCast(@min(255.0, @max(0.0, acc[c])));
            }
        }
    }

    // Vertical pass
    for (0..th) |oy| {
        const center: f64 = (@as(f64, @floatFromInt(oy)) + 0.5) * sy - 0.5;
        const top: i64 = @max(@as(i64, 0), @as(i64, @intFromFloat(@ceil(center - support_y))));
        const bot: i64 = @min(@as(i64, @intCast(h)) - 1, @as(i64, @intFromFloat(@floor(center + support_y))));
        var wsum: f64 = 0.0;
        var yi = top;
        while (yi <= bot) : (yi += 1) {
            wsum += cubic_weight((@as(f64, @floatFromInt(yi)) - center) / filter_y);
        }
        const inv_w = if (wsum != 0.0) 1.0 / wsum else 0.0;
        for (0..tw) |ox| {
            var acc: [3]f64 = .{ 0, 0, 0 };
            yi = top;
            while (yi <= bot) : (yi += 1) {
                const wt = cubic_weight((@as(f64, @floatFromInt(yi)) - center) / filter_y) * inv_w;
                const s = (@as(usize, @intCast(yi)) * tw + ox) * 3;
                inline for (0..3) |c| acc[c] += wt * mid[s + c];
            }
            inline for (0..3) |c| {
                out[(oy * tw + ox) * 3 + c] = @floatCast(@min(255.0, @max(0.0, acc[c])));
            }
        }
    }
    return out;
}

// SQUID_VISION_DUMP=<prefix>: write <prefix>.embed/.l0/.enc ([P,1152] f32) and .emb ([tokens,2048] f32).
fn dump_debug(dbg: [*]const f32, emb: [*]const f32, img: *const ImageRef) void {
    const env = tiger.getenv("SQUID_VISION_DUMP") orelse return;
    const prefix = std.mem.span(env);
    if (prefix.len == 0) return;
    const P: usize = @as(usize, img.gw) * img.gh;
    const parts = [_]struct { ext: []const u8, data: []const f32 }{
        .{ .ext = ".embed", .data = dbg[0 .. P * vd] },
        .{ .ext = ".l0", .data = dbg[P * vd .. 2 * P * vd] },
        .{ .ext = ".enc", .data = dbg[2 * P * vd .. 3 * P * vd] },
        .{ .ext = ".emb", .data = emb[0 .. @as(usize, img.tokens) * embed_dim] },
    };
    for (parts) |part| {
        var buf: [1024]u8 = undefined;
        const path = std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ prefix, part.ext }, 0) catch continue;
        const fd = tiger.open(path, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
        if (fd < 0) continue;
        _ = tiger.write_fd_exact(fd, std.mem.sliceAsBytes(part.data));
        _ = tiger.close(fd);
    }
}
