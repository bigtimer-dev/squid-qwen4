// Loop4-HC v3.0 zero-LoRA Depth-AttnRes sidecar & optional MTP residual adapter for squid-qwen4.
// Completely opt-in: when `enabled == false`, zero VRAM is allocated and the base 40-layer path is untouched.
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const sf_mod = @import("safetensors.zig");
const tiger = @import("../tiger.zig");
const vram_arena = @import("vram_arena.zig");

pub const core_start: u32 = 12;
pub const core_end: u32 = 28; // exclusive: L12..L27 (16 layers = 12 GDN + 4 QSA)
pub const core_gdn_count: u32 = 12;
pub const core_qsa_count: u32 = 4;
pub const mixer_layers = [_]u32{ 15, 19, 23, 27 };

pub const max_passes: u32 = 3;
pub const max_extra_passes: u32 = max_passes - 1; // 2
pub const max_gdn_slots: u32 = constants.gdn_layer_count + max_extra_passes * core_gdn_count; // 54
pub const max_qsa_slots: u32 = constants.qsa_layer_count + max_extra_passes * core_qsa_count; // 18

pub const rank: u32 = 128;
pub const query_dim: u32 = 64;

pub const Loop4HCConfig = struct {
    ckpt_path: []const u8 = "",
    mtp_adapter_path: []const u8 = "",
    num_passes: u32 = 1, // 1 = disabled (stock identity), 2 or 3 = active
    prompt_split: bool = true,
    cd_omega: f32 = 0.0,

    pub inline fn is_active(self: Loop4HCConfig) bool {
        return self.ckpt_path.len > 0 and self.num_passes > 1;
    }

    pub inline fn extra_passes(self: Loop4HCConfig) u32 {
        return if (self.is_active()) (self.num_passes - 1) else 0;
    }

    pub inline fn total_gdn_slots(self: Loop4HCConfig) u32 {
        return constants.gdn_layer_count + self.extra_passes() * core_gdn_count;
    }

    pub inline fn total_qsa_slots(self: Loop4HCConfig) u32 {
        return constants.qsa_layer_count + self.extra_passes() * core_qsa_count;
    }
};

pub inline fn is_core_layer(layer: u32) bool {
    return layer >= core_start and layer < core_end;
}

pub inline fn mixer_idx_of_layer(layer: u32) ?u32 {
    return switch (layer) {
        15 => 0,
        19 => 1,
        23 => 2,
        27 => 3,
        else => null,
    };
}

pub inline fn gdn_slot_for(layer: u32, pass: u32) u32 {
    const base = constants.gdn_slot_of_layer(layer);
    if (pass == 0) return base;
    tiger.assert(is_core_layer(layer));
    tiger.assert(pass <= max_extra_passes);
    // Core GDN layers start at gdn_slot_of_layer(12) = 9
    const core_local = base - constants.gdn_slot_of_layer(core_start);
    return constants.gdn_layer_count + (pass - 1) * core_gdn_count + core_local;
}

pub inline fn qsa_slot_for(layer: u32, pass: u32) u32 {
    const base = constants.qsa_slot_of_layer(layer);
    if (pass == 0) return base;
    tiger.assert(is_core_layer(layer));
    tiger.assert(pass <= max_extra_passes);
    // Core QSA layers start at qsa_slot_of_layer(15) = 3
    const core_local = base - constants.qsa_slot_of_layer(15);
    return constants.qsa_layer_count + (pass - 1) * core_qsa_count + core_local;
}

/// Map an extra GDN slot back to its physical layer index in [12..27].
pub fn layer_of_gdn_slot(slot: u32) u32 {
    if (slot < constants.gdn_layer_count) {
        // Group of 3 GDN + 1 QSA: block = slot / 3, rem = slot % 3
        return (slot / 3) * 4 + (slot % 3);
    }
    const local = (slot - constants.gdn_layer_count) % core_gdn_count;
    return core_start + (local / 3) * 4 + (local % 3);
}

/// Map a QSA slot (base or extra pass) back to its physical layer index.
pub fn layer_of_qsa_slot(slot: u32) u32 {
    if (slot < constants.qsa_layer_count) {
        return slot * constants.full_attn_interval + (constants.full_attn_interval - 1);
    }
    const local = (slot - constants.qsa_layer_count) % core_qsa_count;
    return mixer_layers[local];
}

fn bf16_to_f32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn read_tensor_f32(sf: *const sf_mod.SafetensorsFile, name: []const u8, dst: []f32) void {
    const info = sf.lookup_optional(name) orelse {
        tiger.print_stderr("[loop4hc] Missing required tensor: {s}\n", .{name});
        tiger.assert(false);
        unreachable;
    };
    const raw = sf.data_slice(info);
    switch (info.dtype) {
        .f32 => {
            tiger.assert(raw.len == dst.len * 4);
            @memcpy(std.mem.sliceAsBytes(dst), raw);
        },
        .bf16 => {
            tiger.assert(raw.len == dst.len * 2);
            for (dst, 0..) |*out, idx| {
                const bits: u16 = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
                out.* = bf16_to_f32(bits);
            }
        },
        else => {
            tiger.print_stderr("[loop4hc] Unsupported dtype for {s}\n", .{name});
            tiger.assert(false);
            unreachable;
        },
    }
}

fn upload_f32(arena: *vram_arena.VRAMArena, host: []const f32) [*]const f32 {
    const dst = arena.alloc_many(f32, host.len);
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(dst), @ptrCast(host.ptr), host.len * @sizeOf(f32)));
    return dst;
}

fn transpose_qk_proj(src: []const f32, dst: []f32) void {
    // src: [4, 2048, 64] -> dst: [4, 64, 2048]
    const H: usize = constants.hc_count;
    const D: usize = constants.hidden_dim;
    const Q: usize = query_dim;
    tiger.assert(src.len == H * D * Q and dst.len == H * Q * D);
    var h: usize = 0;
    while (h < H) : (h += 1) {
        var d: usize = 0;
        while (d < D) : (d += 1) {
            var q: usize = 0;
            while (q < Q) : (q += 1) {
                dst[(h * Q + q) * D + d] = src[(h * D + d) * Q + q];
            }
        }
    }
}

pub const Loop4HCWeights = struct {
    enabled: bool = false,
    num_passes: u32 = 1,
    prompt_split: bool = true,
    cd_omega: f32 = 0.0,
    ckpt_hash: u64 = 0,
    arena: vram_arena.VRAMArena = .{},

    entries: [max_extra_passes]cuda.CLoop4HCEntryWeights = @splat(.{}),
    mixers: [max_extra_passes][core_qsa_count]cuda.CLoop4HCMixerWeights = @splat(@splat(.{})),

    pub fn predict_vram_bytes(cfg: Loop4HCConfig) u64 {
        if (!cfg.is_active()) return 0;
        const A = constants.vram_alignment_bytes;
        const n_ep: u64 = cfg.extra_passes();
        var total: u64 = 0;

        // Shared WorkspaceEntry matrices: q_proj, k_proj, norm_s_w1, norm_a_w1, entry_a, entry_b
        total += 2 * tiger.align_up_u64(@as(u64, constants.hc_count) * query_dim * constants.hidden_dim * 4, A);
        total += 2 * tiger.align_up_u64(@as(u64, constants.hc_dim) * 4, A);
        total += tiger.align_up_u64(@as(u64, rank) * (2 * constants.hc_dim) * 4, A);
        total += tiger.align_up_u64(@as(u64, constants.hc_dim) * rank * 4, A);
        // Per-pass WorkspaceEntry folded vectors: q_horizon_emb, slot_biases, g_open_eff, g_mix_eff
        total += n_ep * (
            tiger.align_up_u64(@as(u64, constants.hc_count) * query_dim * 4, A) +
            tiger.align_up_u64(@as(u64, max_passes) * constants.hc_count * 4, A) +
            2 * tiger.align_up_u64(@as(u64, constants.hc_dim) * 4, A)
        );

        // 4 CrossPassMixers (shared matrices per mixer layer + per-pass folded vectors)
        const per_mixer_shared: u64 =
            2 * tiger.align_up_u64(@as(u64, constants.hc_count) * query_dim * constants.hidden_dim * 4, A) +
            tiger.align_up_u64(@as(u64, constants.hc_dim) * 4, A) +
            tiger.align_up_u64(@as(u64, rank) * constants.hc_dim * 4, A) +
            tiger.align_up_u64(@as(u64, constants.hc_dim) * rank * 4, A);
        const per_mixer_pass: u64 =
            tiger.align_up_u64(@as(u64, constants.hc_count) * query_dim * 4, A) +
            tiger.align_up_u64(@as(u64, max_passes) * constants.hc_count * 4, A) +
            2 * tiger.align_up_u64(@as(u64, constants.hc_dim) * 4, A);
        total += core_qsa_count * (per_mixer_shared + n_ep * per_mixer_pass);
        return total;
    }

    pub fn load(self: *Loop4HCWeights, cfg: Loop4HCConfig) bool {
        self.* = .{};
        if (!cfg.is_active()) return true;
        tiger.assert(cfg.num_passes >= 2 and cfg.num_passes <= max_passes);

        var pbuf: [1024]u8 = undefined;
        if (cfg.ckpt_path.len >= pbuf.len) return false;
        @memcpy(pbuf[0..cfg.ckpt_path.len], cfg.ckpt_path);
        pbuf[cfg.ckpt_path.len] = 0;

        var sf: sf_mod.SafetensorsFile = .{};
        if (!sf.open_file(@ptrCast(pbuf[0 .. cfg.ckpt_path.len :0]))) {
            tiger.print_stderr("[loop4hc] Failed to open sidecar: {s}\n", .{cfg.ckpt_path});
            return false;
        }
        defer sf.close_file();

        self.ckpt_hash = sf.header_hash();
        const total_vram = predict_vram_bytes(cfg);
        self.arena = vram_arena.VRAMArena.init(total_vram);

        const n_ep: u32 = cfg.extra_passes();
        const T: u32 = cfg.num_passes;

        // Scratch host buffers for loading & folding
        const qk_len: usize = constants.hc_count * constants.hidden_dim * query_dim;
        const hc_len: usize = constants.hc_dim;
        const entry_a_len: usize = rank * (2 * constants.hc_dim);
        const mix_a_len: usize = rank * constants.hc_dim;
        const tmp_qk = tiger.alloc_host_zeroed(f32, qk_len);
        defer tiger.free_host_slice(f32, tmp_qk);
        const tmp_qk_t = tiger.alloc_host_zeroed(f32, qk_len);
        defer tiger.free_host_slice(f32, tmp_qk_t);
        const tmp_big = tiger.alloc_host_zeroed(f32, entry_a_len);
        defer tiger.free_host_slice(f32, tmp_big);
        const tmp_hc = tiger.alloc_host_zeroed(f32, hc_len);
        defer tiger.free_host_slice(f32, tmp_hc);
        const tmp_hc_pass = tiger.alloc_host_zeroed(f32, 3 * hc_len);
        defer tiger.free_host_slice(f32, tmp_hc_pass);
        const tmp_hc_rem = tiger.alloc_host_zeroed(f32, 3 * hc_len);
        defer tiger.free_host_slice(f32, tmp_hc_rem);
        const tmp_hc_fold = tiger.alloc_host_zeroed(f32, hc_len);
        defer tiger.free_host_slice(f32, tmp_hc_fold);

        // ---- 1. WorkspaceEntry ----
        read_tensor_f32(&sf, "workspace_entry.q_proj", tmp_qk);
        transpose_qk_proj(tmp_qk, tmp_qk_t);
        const we_q = upload_f32(&self.arena, tmp_qk_t);

        read_tensor_f32(&sf, "workspace_entry.k_proj", tmp_qk);
        transpose_qk_proj(tmp_qk, tmp_qk_t);
        const we_k = upload_f32(&self.arena, tmp_qk_t);

        read_tensor_f32(&sf, "workspace_entry.norm_s.weight", tmp_hc);
        for (tmp_hc) |*v| v.* += 1.0;
        const we_ns = upload_f32(&self.arena, tmp_hc);

        read_tensor_f32(&sf, "workspace_entry.norm_a.weight", tmp_hc);
        for (tmp_hc) |*v| v.* += 1.0;
        const we_na = upload_f32(&self.arena, tmp_hc);

        read_tensor_f32(&sf, "workspace_entry.entry_a", tmp_big[0..entry_a_len]);
        const we_a = upload_f32(&self.arena, tmp_big[0..entry_a_len]);

        read_tensor_f32(&sf, "workspace_entry.entry_b", tmp_big[0..mix_a_len]);
        const we_b = upload_f32(&self.arena, tmp_big[0..mix_a_len]);

        var q_pass: [3 * constants.hc_count * query_dim]f32 = undefined;
        var q_rem: [3 * constants.hc_count * query_dim]f32 = undefined;
        var anchor_b: [constants.hc_count]f32 = undefined;
        var slot_b: [3 * constants.hc_count]f32 = undefined;
        read_tensor_f32(&sf, "workspace_entry.q_pass_emb", &q_pass);
        read_tensor_f32(&sf, "workspace_entry.q_rem_emb", &q_rem);
        read_tensor_f32(&sf, "workspace_entry.anchor_logit_bias", &anchor_b);
        read_tensor_f32(&sf, "workspace_entry.slot_bias", &slot_b);

        var we_g_open_base: [constants.hc_dim]f32 = undefined;
        var we_g_mix_base: [constants.hc_dim]f32 = undefined;
        read_tensor_f32(&sf, "workspace_entry.g_open_base", &we_g_open_base);
        read_tensor_f32(&sf, "workspace_entry.g_open_pass", tmp_hc_pass);
        read_tensor_f32(&sf, "workspace_entry.g_open_rem", tmp_hc_rem);

        var we_g_open_dev: [max_extra_passes][*]const f32 = undefined;
        var we_qhor_dev: [max_extra_passes][*]const f32 = undefined;
        var we_sb_dev: [max_extra_passes][*]const f32 = undefined;
        var p_idx: u32 = 0;
        while (p_idx < n_ep) : (p_idx += 1) {
            const p: u32 = p_idx + 1;
            const rem_idx: u32 = T - 1 - p;
            var qhor: [constants.hc_count * query_dim]f32 = undefined;
            const q_stride: usize = constants.hc_count * query_dim;
            for (&qhor, 0..) |*dst_v, idx| {
                dst_v.* = q_pass[@as(usize, p_idx) * q_stride + idx] + q_rem[@as(usize, rem_idx) * q_stride + idx];
            }
            we_qhor_dev[p_idx] = upload_f32(&self.arena, &qhor);

            var sb: [max_passes * constants.hc_count]f32 = @splat(0.0);
            @memcpy(sb[0..constants.hc_count], &anchor_b);
            @memcpy(sb[constants.hc_count .. 2 * constants.hc_count], slot_b[0..constants.hc_count]);
            @memcpy(sb[2 * constants.hc_count .. 3 * constants.hc_count], slot_b[constants.hc_count .. 2 * constants.hc_count]);
            we_sb_dev[p_idx] = upload_f32(&self.arena, &sb);

            for (tmp_hc_fold, 0..) |*dst_v, idx| {
                const raw_v = we_g_open_base[idx] +
                    tmp_hc_pass[@as(usize, p_idx) * hc_len + idx] +
                    tmp_hc_rem[@as(usize, rem_idx) * hc_len + idx];
                dst_v.* = std.math.tanh(raw_v);
            }
            we_g_open_dev[p_idx] = upload_f32(&self.arena, tmp_hc_fold);
        }

        read_tensor_f32(&sf, "workspace_entry.g_mix_base", &we_g_mix_base);
        read_tensor_f32(&sf, "workspace_entry.g_mix_pass", tmp_hc_pass);
        read_tensor_f32(&sf, "workspace_entry.g_mix_rem", tmp_hc_rem);
        p_idx = 0;
        while (p_idx < n_ep) : (p_idx += 1) {
            const p: u32 = p_idx + 1;
            const rem_idx: u32 = T - 1 - p;
            for (tmp_hc_fold, 0..) |*dst_v, idx| {
                const raw_v = we_g_mix_base[idx] +
                    tmp_hc_pass[@as(usize, p_idx) * hc_len + idx] +
                    tmp_hc_rem[@as(usize, rem_idx) * hc_len + idx];
                dst_v.* = std.math.tanh(raw_v);
            }
            const g_mix_dev = upload_f32(&self.arena, tmp_hc_fold);
            self.entries[p_idx] = .{
                .q_proj = we_q,
                .k_proj = we_k,
                .q_horizon_emb = we_qhor_dev[p_idx],
                .slot_biases = we_sb_dev[p_idx],
                .norm_s_w1 = we_ns,
                .norm_a_w1 = we_na,
                .entry_a = we_a,
                .entry_b = we_b,
                .g_open_eff = we_g_open_dev[p_idx],
                .g_mix_eff = g_mix_dev,
            };
        }

        // ---- 2. CrossPassMixers for L15, L19, L23, L27 ----
        var nbuf: [128]u8 = undefined;
        for (mixer_layers, 0..) |mlid, mi| {
            const fmt = struct {
                fn go(buf: []u8, lid: u32, sfx: []const u8) []const u8 {
                    return std.fmt.bufPrint(buf, "cross_pass_mixers.{d}.{s}", .{ lid, sfx }) catch unreachable;
                }
            }.go;

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "q_proj"), tmp_qk);
            transpose_qk_proj(tmp_qk, tmp_qk_t);
            const mx_q = upload_f32(&self.arena, tmp_qk_t);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "k_proj"), tmp_qk);
            transpose_qk_proj(tmp_qk, tmp_qk_t);
            const mx_k = upload_f32(&self.arena, tmp_qk_t);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "norm.weight"), tmp_hc);
            for (tmp_hc) |*v| v.* += 1.0;
            const mx_norm = upload_f32(&self.arena, tmp_hc);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "mix_a"), tmp_big[0..mix_a_len]);
            const mx_a = upload_f32(&self.arena, tmp_big[0..mix_a_len]);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "mix_b"), tmp_big[0..mix_a_len]);
            const mx_b = upload_f32(&self.arena, tmp_big[0..mix_a_len]);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "q_pass_emb"), &q_pass);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "q_rem_emb"), &q_rem);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "self_logit_bias"), &anchor_b);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "slot_bias"), &slot_b);

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "g_state_base"), &we_g_open_base);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "g_state_pass"), tmp_hc_pass);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "g_state_rem"), tmp_hc_rem);

            p_idx = 0;
            while (p_idx < n_ep) : (p_idx += 1) {
                const p: u32 = p_idx + 1;
                const rem_idx: u32 = T - 1 - p;
                var qhor: [constants.hc_count * query_dim]f32 = undefined;
                const q_stride: usize = constants.hc_count * query_dim;
                for (&qhor, 0..) |*dst_v, idx| {
                    dst_v.* = q_pass[@as(usize, p_idx) * q_stride + idx] + q_rem[@as(usize, rem_idx) * q_stride + idx];
                }
                we_qhor_dev[p_idx] = upload_f32(&self.arena, &qhor);

                var sb: [max_passes * constants.hc_count]f32 = @splat(0.0);
                @memcpy(sb[0..constants.hc_count], &anchor_b);
                @memcpy(sb[constants.hc_count .. 2 * constants.hc_count], slot_b[0..constants.hc_count]);
                @memcpy(sb[2 * constants.hc_count .. 3 * constants.hc_count], slot_b[constants.hc_count .. 2 * constants.hc_count]);
                we_sb_dev[p_idx] = upload_f32(&self.arena, &sb);

                for (tmp_hc_fold, 0..) |*dst_v, idx| {
                    const raw_v = we_g_open_base[idx] +
                        tmp_hc_pass[@as(usize, p_idx) * hc_len + idx] +
                        tmp_hc_rem[@as(usize, rem_idx) * hc_len + idx];
                    dst_v.* = std.math.tanh(raw_v);
                }
                we_g_open_dev[p_idx] = upload_f32(&self.arena, tmp_hc_fold);
            }

            read_tensor_f32(&sf, fmt(&nbuf, mlid, "gamma_base"), &we_g_mix_base);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "gamma_pass"), tmp_hc_pass);
            read_tensor_f32(&sf, fmt(&nbuf, mlid, "gamma_rem"), tmp_hc_rem);
            p_idx = 0;
            while (p_idx < n_ep) : (p_idx += 1) {
                const p: u32 = p_idx + 1;
                const rem_idx: u32 = T - 1 - p;
                for (tmp_hc_fold, 0..) |*dst_v, idx| {
                    const raw_v = we_g_mix_base[idx] +
                        tmp_hc_pass[@as(usize, p_idx) * hc_len + idx] +
                        tmp_hc_rem[@as(usize, rem_idx) * hc_len + idx];
                    dst_v.* = std.math.tanh(raw_v);
                }
                const gamma_dev = upload_f32(&self.arena, tmp_hc_fold);
                self.mixers[p_idx][mi] = .{
                    .q_proj = mx_q,
                    .k_proj = mx_k,
                    .q_horizon_emb = we_qhor_dev[p_idx],
                    .slot_biases = we_sb_dev[p_idx],
                    .norm_w1 = mx_norm,
                    .mix_a = mx_a,
                    .mix_b = mx_b,
                    .g_state_eff = we_g_open_dev[p_idx],
                    .gamma_eff = gamma_dev,
                };
            }
        }

        self.arena.assert_exact_fill();
        self.enabled = true;
        self.num_passes = cfg.num_passes;
        self.prompt_split = cfg.prompt_split;
        self.cd_omega = cfg.cd_omega;

        tiger.print_stdout(
            "[loop4hc] Loaded sidecar ({d:.2} MiB VRAM) | T={d} | mode={s} | cd_omega={d:.2}\n",
            .{
                @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0),
                self.num_passes,
                if (self.prompt_split) "prompt-split" else "uniform",
                self.cd_omega,
            },
        );
        return true;
    }

    pub fn deinit(self: *Loop4HCWeights) void {
        self.arena.deinit();
        self.* = .{};
    }
};

pub const Loop4HCMtpAdapter = struct {
    loaded: bool = false,
    arena: vram_arena.VRAMArena = .{},
    c_weights: cuda.CLoop4HCMtpAdapterWeights = .{},

    pub fn predict_vram_bytes(path: []const u8) u64 {
        if (path.len == 0) return 0;
        var pbuf: [1024]u8 = undefined;
        if (path.len >= pbuf.len) return 0;
        @memcpy(pbuf[0..path.len], path);
        pbuf[path.len] = 0;
        var sf: sf_mod.SafetensorsFile = .{};
        if (!sf.open_file(@ptrCast(pbuf[0..path.len :0]))) return 0;
        defer sf.close_file();
        const wg = sf.lookup_optional("w_gate") orelse return 0;
        const inter_dim: u64 = wg.byte_length / (4096 * 2);
        const A = constants.vram_alignment_bytes;
        return 2 * tiger.align_up_u64(constants.hidden_dim * 2, A) +
            2 * tiger.align_up_u64(inter_dim * 4096 * 2, A) +
            tiger.align_up_u64(constants.hidden_dim * inter_dim * 2, A);
    }

    pub fn load(self: *Loop4HCMtpAdapter, path: []const u8) bool {
        self.* = .{};
        if (path.len == 0) return true;

        var pbuf: [1024]u8 = undefined;
        if (path.len >= pbuf.len) return false;
        @memcpy(pbuf[0..path.len], path);
        pbuf[path.len] = 0;

        var sf: sf_mod.SafetensorsFile = .{};
        if (!sf.open_file(@ptrCast(pbuf[0..path.len :0]))) {
            tiger.print_stderr("[loop4hc-mtp] Failed to open MTP adapter: {s}\n", .{path});
            return false;
        }
        defer sf.close_file();

        const nm = sf.lookup_optional("norm_m") orelse return false;
        const nt = sf.lookup_optional("norm_t") orelse return false;
        const wg = sf.lookup_optional("w_gate") orelse return false;
        const wu = sf.lookup_optional("w_up") orelse return false;
        const wd = sf.lookup_optional("w_down") orelse return false;
        tiger.assert(nm.dtype == .f16 and nt.dtype == .f16 and wg.dtype == .f16 and wu.dtype == .f16 and wd.dtype == .f16);
        tiger.assert(nm.byte_length == constants.hidden_dim * 2 and nt.byte_length == constants.hidden_dim * 2);
        const inter_dim: u64 = wg.byte_length / (4096 * 2);
        tiger.assert(inter_dim > 0 and (inter_dim % 8) == 0);
        tiger.assert(wu.byte_length == inter_dim * 4096 * 2);
        tiger.assert(wd.byte_length == constants.hidden_dim * inter_dim * 2);

        const A = constants.vram_alignment_bytes;
        const total = 2 * tiger.align_up_u64(constants.hidden_dim * 2, A) +
            2 * tiger.align_up_u64(inter_dim * 4096 * 2, A) +
            tiger.align_up_u64(constants.hidden_dim * inter_dim * 2, A);
        self.arena = vram_arena.VRAMArena.init(total);

        const upload_raw = struct {
            fn go(arena: *vram_arena.VRAMArena, data: []const u8) *const anyopaque {
                const dst = arena.alloc_raw(data.len);
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(dst, @ptrCast(data.ptr), data.len));
                return dst;
            }
        }.go;

        self.c_weights = .{
            .enabled = 1,
            .inter_dim = @intCast(inter_dim),
            .norm_m_f16 = upload_raw(&self.arena, sf.data_slice(nm)),
            .norm_t_f16 = upload_raw(&self.arena, sf.data_slice(nt)),
            .w_gate_f16 = upload_raw(&self.arena, sf.data_slice(wg)),
            .w_up_f16 = upload_raw(&self.arena, sf.data_slice(wu)),
            .w_down_f16 = upload_raw(&self.arena, sf.data_slice(wd)),
        };
        self.arena.assert_exact_fill();
        self.loaded = true;
        tiger.print_stdout(
            "[loop4hc-mtp] Loaded MTP residual adapter (inter={d}, {d:.2} MiB VRAM)\n",
            .{ inter_dim, @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0) },
        );
        return true;
    }

    pub fn deinit(self: *Loop4HCMtpAdapter) void {
        self.arena.deinit();
        self.* = .{};
    }
};
