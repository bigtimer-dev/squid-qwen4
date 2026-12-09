// Runtime PEFT LoRA adapter for Qwen4-35B-A3B QSA attention projections (q_proj, k_proj, v_proj, o_proj).
// Designed for zero-overhead, full-FP32 runtime application of lightweight adapters such as
// AtomicChat/Qwen4-35B-A3B-Pi-LoRA (layer 39 q_proj + v_proj, r=8, alpha=16, ~400 KiB VRAM).
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors_mod = @import("safetensors.zig");
const tiger = @import("../tiger.zig");

pub const max_rank: u32 = 64;

pub const LoraConfig = struct {
    path: []const u8 = "",
    scale: f32 = 1.0, // multiplier applied on top of (lora_alpha / r)

    pub fn is_active(self: LoraConfig) bool {
        return self.path.len > 0;
    }
};

pub const LoraProj = struct {
    rank: u32 = 0,
    a_dev: ?[*]f32 = null, // [R, K] FP32
    b_dev: ?[*]f32 = null, // [N, R] FP32
};

pub const LayerLora = struct {
    q_proj: LoraProj = .{},
    k_proj: LoraProj = .{},
    v_proj: LoraProj = .{},
    o_proj: LoraProj = .{},
};

pub const LoraAdapter = struct {
    loaded: bool = false,
    rank: u32 = 0,
    alpha: f32 = 0.0,
    scale: f32 = 1.0, // effective scale = (alpha / rank) * user_scale
    n_adapters: u32 = 0,
    vram_bytes: u64 = 0,
    ckpt_hash: u64 = 0,
    max_batch: u32 = 0,
    tmp_dev: ?[*]f32 = null, // [max_batch * rank] FP32
    layers: [constants.layer_count]LayerLora = @splat(.{}),

    pub fn predict_vram_bytes(cfg: LoraConfig) u64 {
        if (!cfg.is_active()) return 0;
        var st_buf: [1024]u8 = undefined;
        var cfg_buf: [1024]u8 = undefined;
        if (resolve_paths(cfg.path, &st_buf, &cfg_buf)) |paths| {
            const fd = tiger.open(paths.st_z, tiger.O_RDONLY);
            if (fd >= 0) {
                defer _ = tiger.close(fd);
                const sz = tiger.lseek(fd, 0, tiger.SEEK_END);
                if (sz > 0) {
                    const est: u64 = @as(u64, @intCast(sz)) * 2 + 2 * 1024 * 1024;
                    return @max(est, 2 * 1024 * 1024);
                }
            }
        }
        return 2 * 1024 * 1024;
    }

    const LoadProjResult = union(enum) {
        absent,
        ok: LoraProj,
        err,
    };

    pub fn load(self: *LoraAdapter, cfg: LoraConfig, max_batch: u32) bool {
        self.* = .{};
        if (!cfg.is_active()) return true;

        var st_path_buf: [1024]u8 = undefined;
        var cfg_path_buf: [1024]u8 = undefined;
        const paths = resolve_paths(cfg.path, &st_path_buf, &cfg_path_buf) orelse {
            tiger.print_stderr("[lora] path too long: {s}\n", .{cfg.path});
            return false;
        };

        var r: u32 = 8;
        var alpha: f32 = 16.0;
        if (read_small_file(paths.cfg_z)) |cfg_bytes| {
            defer tiger.free_host_slice(u8, cfg_bytes);
            if (parse_adapter_config(cfg_bytes)) |parsed| {
                r = parsed.r;
                alpha = parsed.alpha;
            } else {
                tiger.print_stderr("[lora] unsupported rank in adapter_config.json (must be integer in 1..{d})\n", .{max_rank});
                return false;
            }
        } else {
            tiger.print_stderr("[lora] warning: adapter_config.json not found at {s}; using defaults r=8 alpha=16\n", .{std.mem.span(paths.cfg_z)});
        }

        tiger.assert(r >= 1 and r <= max_rank);

        var sf: safetensors_mod.SafetensorsFile = .{};
        if (!sf.open_file(paths.st_z)) {
            tiger.print_stderr("[lora] failed to open adapter safetensors: {s}\n", .{std.mem.span(paths.st_z)});
            return false;
        }
        defer sf.close_file();

        self.rank = r;
        self.alpha = alpha;
        self.scale = (alpha / @as(f32, @floatFromInt(r))) * cfg.scale;
        self.max_batch = @max(max_batch, 8);
        self.ckpt_hash = tiger.hash_bytes_u64(cfg.path);
        if (sf.mapped_ptr) |p| {
            const fbytes: usize = @intCast(sf.file_bytes);
            if (fbytes <= 64 * 1024 * 1024) {
                self.ckpt_hash = tiger.hash_update_u64(self.ckpt_hash, tiger.hash_bytes_u64(p[0..fbytes]));
            } else {
                const chunk: usize = 1024 * 1024;
                self.ckpt_hash = tiger.hash_update_u64(self.ckpt_hash, tiger.hash_bytes_u64(p[0..chunk]));
                self.ckpt_hash = tiger.hash_update_u64(self.ckpt_hash, tiger.hash_bytes_u64(p[fbytes - chunk .. fbytes]));
                self.ckpt_hash = tiger.hash_update_u64(self.ckpt_hash, sf.file_bytes);
            }
        }

        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            switch (self.load_proj(&sf, l, "q_proj", constants.qsa_qgate_dim, constants.hidden_dim, r)) {
                .ok => |p| { self.layers[l].q_proj = p; self.n_adapters += 1; },
                .absent => {},
                .err => { self.deinit(); return false; },
            }
            switch (self.load_proj(&sf, l, "k_proj", constants.qsa_kv_dim, constants.hidden_dim, r)) {
                .ok => |p| { self.layers[l].k_proj = p; self.n_adapters += 1; },
                .absent => {},
                .err => { self.deinit(); return false; },
            }
            switch (self.load_proj(&sf, l, "v_proj", constants.qsa_kv_dim, constants.hidden_dim, r)) {
                .ok => |p| { self.layers[l].v_proj = p; self.n_adapters += 1; },
                .absent => {},
                .err => { self.deinit(); return false; },
            }
            switch (self.load_proj(&sf, l, "o_proj", constants.hidden_dim, constants.qsa_q_dim, r)) {
                .ok => |p| { self.layers[l].o_proj = p; self.n_adapters += 1; },
                .absent => {},
                .err => { self.deinit(); return false; },
            }
        }

        if (self.n_adapters == 0) {
            tiger.print_stderr("[lora] no matching Qwen4 QSA LoRA tensors found in {s}\n", .{std.mem.span(paths.st_z)});
            self.deinit();
            return false;
        }

        const tmp_bytes: u64 = @as(u64, self.max_batch) * @as(u64, r) * @sizeOf(f32);
        var tmp_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_raw, @intCast(tmp_bytes)));
        self.tmp_dev = @ptrCast(@alignCast(tmp_raw.?));
        self.vram_bytes += tmp_bytes;
        self.loaded = true;

        tiger.print_stdout(
            "[lora] loaded {d} QSA adapter(s) (r={d}, alpha={d:.1}, scale={d:.3}, {d:.2} MiB VRAM) from {s}\n",
            .{ self.n_adapters, self.rank, self.alpha, self.scale, @as(f64, @floatFromInt(self.vram_bytes)) / (1024.0 * 1024.0), std.mem.span(paths.st_z) },
        );
        return true;
    }

    pub fn deinit(self: *LoraAdapter) void {
        for (&self.layers) |*ll| {
            free_proj(&ll.q_proj);
            free_proj(&ll.k_proj);
            free_proj(&ll.v_proj);
            free_proj(&ll.o_proj);
        }
        if (self.tmp_dev) |p| {
            _ = cuda.q4_cuda_free(@ptrCast(p));
            self.tmp_dev = null;
        }
        self.loaded = false;
        self.n_adapters = 0;
        self.vram_bytes = 0;
    }

    pub inline fn apply_qkv(
        self: *const LoraAdapter,
        layer_idx: u32,
        x_f16: *const anyopaque,
        q_buf: [*]f32,
        k_buf: [*]f32,
        v_buf: [*]f32,
        B: i32,
        stream: ?*anyopaque,
    ) void {
        if (!self.loaded) return;
        const ll = &self.layers[layer_idx];
        const tmp = self.tmp_dev orelse return;
        if (ll.q_proj.rank > 0) {
            cuda.q4_lora_add(ll.q_proj.a_dev.?, ll.q_proj.b_dev.?, x_f16, tmp, q_buf, constants.qsa_qgate_dim, constants.hidden_dim, @intCast(ll.q_proj.rank), B, self.scale, stream);
        }
        if (ll.k_proj.rank > 0) {
            cuda.q4_lora_add(ll.k_proj.a_dev.?, ll.k_proj.b_dev.?, x_f16, tmp, k_buf, constants.qsa_kv_dim, constants.hidden_dim, @intCast(ll.k_proj.rank), B, self.scale, stream);
        }
        if (ll.v_proj.rank > 0) {
            cuda.q4_lora_add(ll.v_proj.a_dev.?, ll.v_proj.b_dev.?, x_f16, tmp, v_buf, constants.qsa_kv_dim, constants.hidden_dim, @intCast(ll.v_proj.rank), B, self.scale, stream);
        }
    }

    pub inline fn apply_o(
        self: *const LoraAdapter,
        layer_idx: u32,
        attn_out_f16: *const anyopaque,
        block_out: [*]f32,
        B: i32,
        stream: ?*anyopaque,
    ) void {
        if (!self.loaded) return;
        const ll = &self.layers[layer_idx];
        if (ll.o_proj.rank == 0) return;
        const tmp = self.tmp_dev orelse return;
        cuda.q4_lora_add(ll.o_proj.a_dev.?, ll.o_proj.b_dev.?, attn_out_f16, tmp, block_out, constants.hidden_dim, constants.qsa_q_dim, @intCast(ll.o_proj.rank), B, self.scale, stream);
    }

    fn load_proj(
        self: *LoraAdapter,
        sf: *const safetensors_mod.SafetensorsFile,
        layer_idx: u32,
        proj_name: []const u8,
        out_dim: u32,
        in_dim: u32,
        rank: u32,
    ) LoadProjResult {
        const prefixes = [_][]const u8{
            "base_model.model.model.layers",
            "base_model.model.layers",
            "model.layers",
            "layers",
        };
        var name_a: [256]u8 = undefined;
        var name_b: [256]u8 = undefined;
        var info_a: ?*const safetensors_mod.TensorInfo = null;
        var info_b: ?*const safetensors_mod.TensorInfo = null;

        for (prefixes) |pfx| {
            const sa = std.fmt.bufPrint(&name_a, "{s}.{d}.self_attn.{s}.lora_A.weight", .{ pfx, layer_idx, proj_name }) catch continue;
            const sb = std.fmt.bufPrint(&name_b, "{s}.{d}.self_attn.{s}.lora_B.weight", .{ pfx, layer_idx, proj_name }) catch continue;
            const oa = sf.lookup_optional(sa);
            const ob = sf.lookup_optional(sb);
            if (oa != null and ob != null) {
                info_a = oa;
                info_b = ob;
                break;
            }
            if (oa != null or ob != null) {
                tiger.print_stderr("[lora] layer {d} {s}: incomplete lora_A/lora_B pair\n", .{ layer_idx, proj_name });
                return .err;
            }
        }
        const ia = info_a orelse return .absent;
        const ib = info_b orelse return .absent;

        const elems_a: usize = @as(usize, rank) * @as(usize, in_dim);
        const elems_b: usize = @as(usize, out_dim) * @as(usize, rank);
        const a_dev = upload_tensor_f32(sf, ia, elems_a) orelse return .err;
        const b_dev = upload_tensor_f32(sf, ib, elems_b) orelse {
            _ = cuda.q4_cuda_free(@ptrCast(a_dev));
            return .err;
        };
        self.vram_bytes += @as(u64, elems_a + elems_b) * @sizeOf(f32);
        return .{ .ok = .{
            .rank = rank,
            .a_dev = a_dev,
            .b_dev = b_dev,
        } };
    }
};

fn free_proj(p: *LoraProj) void {
    if (p.a_dev) |d| {
        _ = cuda.q4_cuda_free(@ptrCast(d));
        p.a_dev = null;
    }
    if (p.b_dev) |d| {
        _ = cuda.q4_cuda_free(@ptrCast(d));
        p.b_dev = null;
    }
    p.rank = 0;
}

fn upload_tensor_f32(sf: *const safetensors_mod.SafetensorsFile, info: *const safetensors_mod.TensorInfo, expected_elems: usize) ?[*]f32 {
    const raw = sf.data_slice(info);
    const dst_bytes: usize = expected_elems * @sizeOf(f32);

    var dev_raw: ?*anyopaque = null;
    if (cuda.q4_cuda_malloc(&dev_raw, dst_bytes) != 0 or dev_raw == null) return null;

    switch (info.dtype) {
        .f32 => {
            if (raw.len != dst_bytes) {
                _ = cuda.q4_cuda_free(dev_raw.?);
                tiger.print_stderr("[lora] tensor F32 byte mismatch: got {d}, expected {d}\n", .{ raw.len, dst_bytes });
                return null;
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(dev_raw.?, @ptrCast(raw.ptr), dst_bytes));
        },
        .bf16 => {
            if (raw.len != expected_elems * 2) {
                _ = cuda.q4_cuda_free(dev_raw.?);
                tiger.print_stderr("[lora] tensor BF16 byte mismatch: got {d}, expected {d}\n", .{ raw.len, expected_elems * 2 });
                return null;
            }
            const host_f32 = tiger.alloc_host_zeroed(f32, expected_elems);
            defer tiger.free_host_slice(f32, host_f32);
            for (0..expected_elems) |i| {
                const bits: u16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                host_f32[i] = @bitCast(@as(u32, bits) << 16);
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(dev_raw.?, @ptrCast(host_f32.ptr), dst_bytes));
        },
        .f16 => {
            if (raw.len != expected_elems * 2) {
                _ = cuda.q4_cuda_free(dev_raw.?);
                tiger.print_stderr("[lora] tensor F16 byte mismatch: got {d}, expected {d}\n", .{ raw.len, expected_elems * 2 });
                return null;
            }
            const host_f32 = tiger.alloc_host_zeroed(f32, expected_elems);
            defer tiger.free_host_slice(f32, host_f32);
            for (0..expected_elems) |i| {
                const bits: u16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                host_f32[i] = @floatCast(h);
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(dev_raw.?, @ptrCast(host_f32.ptr), dst_bytes));
        },
        else => {
            _ = cuda.q4_cuda_free(dev_raw.?);
            tiger.print_stderr("[lora] unsupported adapter tensor dtype\n", .{});
            return null;
        },
    }
    return @ptrCast(@alignCast(dev_raw.?));
}

pub const ResolvedPaths = struct {
    st_z: [*:0]const u8,
    cfg_z: [*:0]const u8,
};

fn buf_print_z(buf: *[1024]u8, comptime fmt: []const u8, args: anytype) ?[*:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return null;
    buf[s.len] = 0;
    return @ptrCast(buf[0..s.len :0].ptr);
}

pub fn resolve_paths(input: []const u8, st_buf: *[1024]u8, cfg_buf: *[1024]u8) ?ResolvedPaths {
    if (std.mem.endsWith(u8, input, ".safetensors")) {
        const st_z = buf_print_z(st_buf, "{s}", .{input}) orelse return null;
        const dir = std.fs.path.dirname(input) orelse ".";
        const cfg_z = buf_print_z(cfg_buf, "{s}/adapter_config.json", .{dir}) orelse return null;
        return .{ .st_z = st_z, .cfg_z = cfg_z };
    }
    const trimmed = std.mem.trimEnd(u8, input, "/");
    const st_z = buf_print_z(st_buf, "{s}/adapter_model.safetensors", .{trimmed}) orelse return null;
    const cfg_z = buf_print_z(cfg_buf, "{s}/adapter_config.json", .{trimmed}) orelse return null;
    return .{ .st_z = st_z, .cfg_z = cfg_z };
}

fn read_small_file(path_z: [*:0]const u8) ?[]u8 {
    const fd = tiger.open(path_z, tiger.O_RDONLY);
    if (fd < 0) return null;
    defer _ = tiger.close(fd);
    const sz = tiger.lseek(fd, 0, tiger.SEEK_END);
    if (sz <= 0 or sz > 1024 * 1024) return null;
    _ = tiger.lseek(fd, 0, tiger.SEEK_SET);
    const buf = tiger.alloc_host_zeroed(u8, @intCast(sz));
    if (!tiger.read_fd_exact(fd, buf)) {
        tiger.free_host_slice(u8, buf);
        return null;
    }
    return buf;
}

pub fn parse_json_number(json: []const u8, key: []const u8) ?f64 {
    var needle_buf: [128]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\"", .{key}) catch return null;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, json, pos, needle)) |idx| {
        var p = idx + needle.len;
        while (p < json.len and (json[p] == ' ' or json[p] == '\t' or json[p] == '\r' or json[p] == '\n')) : (p += 1) {}
        if (p < json.len and json[p] == ':') {
            p += 1;
            while (p < json.len and (json[p] == ' ' or json[p] == '\t' or json[p] == '\r' or json[p] == '\n')) : (p += 1) {}
            const start = p;
            while (p < json.len) : (p += 1) {
                const c = json[p];
                if (!((c >= '0' and c <= '9') or c == '-' or c == '+' or c == '.' or c == 'e' or c == 'E')) break;
            }
            if (p > start) {
                return std.fmt.parseFloat(f64, json[start..p]) catch null;
            }
        }
        pos = idx + needle.len;
    }
    return null;
}

pub const AdapterConfig = struct {
    r: u32 = 8,
    alpha: f32 = 16.0,
};

pub fn parse_adapter_config(cfg_bytes: []const u8) ?AdapterConfig {
    var out: AdapterConfig = .{};
    if (parse_json_number(cfg_bytes, "r")) |rv| {
        if (!std.math.isFinite(rv) or rv < 1.0 or rv > @as(f64, max_rank) or @floor(rv) != rv) {
            return null;
        }
        out.r = @intFromFloat(rv);
    }
    if (parse_json_number(cfg_bytes, "lora_alpha")) |av| {
        out.alpha = @floatCast(av);
    }
    return out;
}
