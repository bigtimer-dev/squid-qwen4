// Dynamic VRAM Expert Decode Cache for Qwen4-35B-A3B.
//
// Each Qwen4 NVFP4 expert is only 1.6875 MiB (1,769,472 B) — 2.5x smaller than Inkling-2-Mini.
// Reusing the idle prefill workspace (Bank A) + optional persistent VRAM slots (Bank B) caches
// 150-400+ hot host-layer experts directly in VRAM during B=1..8 decode, cutting CPU MoE traffic!
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("../tiger.zig");
const weights_mod = @import("weights.zig");

pub const moe_bank2_tag: i32 = 1 << 17;

pub const SlotAssign = struct { layer: u8, expert: u8 };
pub const PendingSwap = struct { slot: u32, layer: u8, expert: u8, is_bank_b: bool };
const max_wave_swaps_cap: usize = 32; // Max wave size (default 16 = 27 MiB / ~2.1 ms PCIe -> fits draft window!)
const default_wave_swaps: usize = 16;
const max_fill_wave: usize = 128;     // 128 experts/wave (~16 ms) -> finishes post-prefill Bank-A fill in 1-2 steps!
const b_pin_default: u32 = 1024;      // Pin top-1024 universal prior experts in Bank-B; open rest to session EWMA/Least-Stale

pub const DecodeCache = struct {
    active: bool = false,
    // Bank A (aliases prefill scratch buffer -> 0 extra VRAM, overwritten during B>8 prefill!)
    na: u32 = 0,
    a_w13_c: ?[*]u8 = null,
    a_w13_s: ?[*]u8 = null,
    a_es13: ?[*]f32 = null,
    a_w2_c: ?[*]u8 = null,
    a_w2_s: ?[*]u8 = null,
    a_es2: ?[*]f32 = null,

    // Bank B (persistent VRAM allocation, never overwritten by prefill!)
    nb: u32 = 0,
    b_pin_count: u32 = 0,
    b_raw: ?*anyopaque = null,
    b_w13_c: ?[*]u8 = null,
    b_w13_s: ?[*]u8 = null,
    b_es13: ?[*]f32 = null,
    b_w2_c: ?[*]u8 = null,
    b_w2_s: ?[*]u8 = null,
    b_es2: ?[*]f32 = null,

    // Per-layer device slot map [40][256]: -1 = CPU, slot = Bank A, (moe_bank2_tag | slot) = Bank B
    slot_map_dev: ?[*]i32 = null,
    slot_map_host: [constants.layer_count][constants.expert_count]i32 = @splat(@splat(-1)),

    // Which (layer, expert) currently occupies each Bank A / Bank B slot
    a_dirty: bool = true,
    b_loaded: bool = false,
    b_uploading: bool = false,
    ev_bank_b_done: ?*anyopaque = null,
    b_scales_pinned: ?[*]f32 = null,

    // Prior weights [40][256] (from routing prior file or uniform fallback)
    prior: [constants.layer_count][constants.expert_count]f32 = @splat(@splat(1.0)),
    has_prior: bool = false,

    // Selected top-(na + nb) (layer, expert) assignments
    assign_a: []SlotAssign = &.{},
    assign_b: []SlotAssign = &.{},

    // Dynamic online Bank-A + Cold Bank-B hot-expert adaptation (unique-step EWMA + SpecMD Least-Stale + zero-stall async swaps!)
    ewma: [constants.layer_count][constants.expert_count]f32 = @splat(@splat(0.0)),
    last_seen_step: [constants.layer_count][constants.expert_count]u32 = @splat(@splat(0)),
    step_tick: u32 = 0,
    ev_fill_done: ?*anyopaque = null,
    ev_unmap_done: ?*anyopaque = null,
    ev_counts_done: ?*anyopaque = null,
    counts_pinned: ?*[constants.layer_count][constants.expert_count]u32 = null,
    slot_map_pinned: ?*[constants.layer_count][constants.expert_count]i32 = null,
    counts_in_flight: bool = false,
    a_fill_active: bool = false,
    a_fill_cursor: u32 = 0,
    wave_swaps: usize = default_wave_swaps,
    pipeline_counts: bool = true,
    pending: [max_fill_wave]PendingSwap = undefined,
    pending_n: u32 = 0,

    pub fn slot_bytes() u64 {
        // w13_c + w13_s + es13(8 B) + w2_c + w2_s + es2(4 B), rounded up
        return constants.expert_total_bytes + 256;
    }

    pub fn init(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        prefill_buf: ?*anyopaque,
        prefill_buf_bytes: u64,
        bank_b_slots: u32,
        prior_path: []const u8,
    ) void {
        self.* = .{};

        // Load optional routing prior ([40][256]u64 counts)
        if (prior_path.len > 0) {
            self.load_prior(prior_path);
        }

        // Count host layers
        var n_host: u32 = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host != 0) n_host += 1;
        }
        if (n_host == 0) return;

        // Partition Bank A inside prefill_buf
        if (prefill_buf != null and prefill_buf_bytes >= slot_bytes() * 8) {
            var max_a: u32 = @intCast(@min(prefill_buf_bytes / slot_bytes(), @as(u64, n_host) * constants.expert_count));
            while (max_a > 0 and bank_total_bytes(max_a) > prefill_buf_bytes) : (max_a -= 1) {}
            if (max_a > 0) {
                self.na = max_a;
                partition_bank(
                    @ptrCast(prefill_buf.?), max_a,
                    &self.a_w13_c, &self.a_w13_s, &self.a_es13,
                    &self.a_w2_c, &self.a_w2_s, &self.a_es2,
                );
            }
        }

        // Optional persistent Bank B
        if (bank_b_slots > 0) {
            const nb: u32 = @min(bank_b_slots, n_host * constants.expert_count -| self.na);
            if (nb > 0) {
                const b_bytes: u64 = bank_total_bytes(nb);
                var raw: ?*anyopaque = null;
                if (cuda.q4_cuda_malloc(&raw, @intCast(b_bytes)) == 0 and raw != null) {
                    self.nb = nb;
                    self.b_raw = raw;
                    partition_bank(
                        @ptrCast(raw.?), nb,
                        &self.b_w13_c, &self.b_w13_s, &self.b_es13,
                        &self.b_w2_c, &self.b_w2_s, &self.b_es2,
                    );
                }
            }
        }

        if (self.na == 0 and self.nb == 0) return;

        // Allocate device slot_map [40 * 256] i32
        var sm_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_malloc(&sm_raw, constants.layer_count * constants.expert_count * @sizeOf(i32)));
        self.slot_map_dev = @ptrCast(@alignCast(sm_raw.?));

        if (self.na > 0) self.assign_a = tiger.alloc_host_zeroed(SlotAssign, self.na);
        if (self.nb > 0) self.assign_b = tiger.alloc_host_zeroed(SlotAssign, self.nb);

        self.plan_assignments(w);
        self.reset_dynamic();
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_fill_done));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_unmap_done));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_counts_done));
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_bank_b_done));
        if (self.nb > 0 and self.nb <= 4096) {
            var bs_raw: ?*anyopaque = null;
            if (cuda.q4_cuda_malloc_host_pinned(&bs_raw, @as(usize, self.nb) * 3 * @sizeOf(f32), 0) == 0 and bs_raw != null) {
                self.b_scales_pinned = @ptrCast(@alignCast(bs_raw.?));
            }
        }
        var cp_raw: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&cp_raw, @sizeOf([constants.layer_count][constants.expert_count]u32), 0) == 0 and cp_raw != null) {
            self.counts_pinned = @ptrCast(@alignCast(cp_raw.?));
        }
        var smp_raw: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&smp_raw, @sizeOf([constants.layer_count][constants.expert_count]i32), 0) == 0 and smp_raw != null) {
            self.slot_map_pinned = @ptrCast(@alignCast(smp_raw.?));
        }
        if (tiger.getenv("SQUID_DCACHE_WAVE_SWAPS")) |v| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_wave_swaps;
            self.wave_swaps = @min(@max(parsed, 1), max_wave_swaps_cap);
        }
        if (tiger.getenv("SQUID_DCACHE_PIPELINE")) |v| {
            if (v[0] == '0') self.pipeline_counts = false;
        }
        self.active = true;

        tiger.print_stdout(
            "[dcache] Qwen4 decode cache: {d} host experts cached ({d} Bank-A + {d} Bank-B [{d} pinned + {d} adaptive], prior={s})\n",
            .{ self.na + self.nb, self.na, self.nb, self.b_pin_count, self.nb - self.b_pin_count, if (self.has_prior) "loaded" else "uniform" },
        );
    }

    pub fn deinit(self: *DecodeCache) void {
        if (self.ev_fill_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_fill_done = null;
        }
        if (self.ev_unmap_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_unmap_done = null;
        }
        if (self.ev_counts_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_counts_done = null;
        }
        if (self.ev_bank_b_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_bank_b_done = null;
        }
        if (self.b_scales_pinned) |bsp| {
            _ = cuda.q4_cuda_free_host(@ptrCast(bsp));
            self.b_scales_pinned = null;
        }
        if (self.counts_pinned) |cp| {
            _ = cuda.q4_cuda_free_host(@ptrCast(cp));
            self.counts_pinned = null;
        }
        if (self.slot_map_pinned) |smp| {
            _ = cuda.q4_cuda_free_host(@ptrCast(smp));
            self.slot_map_pinned = null;
        }
        if (self.b_raw) |p| {
            _ = cuda.q4_cuda_free(p);
            self.b_raw = null;
        }
        if (self.slot_map_dev) |p| {
            _ = cuda.q4_cuda_free(@ptrCast(p));
            self.slot_map_dev = null;
        }
        if (self.assign_a.len > 0) tiger.free_host_slice(SlotAssign, self.assign_a);
        if (self.assign_b.len > 0) tiger.free_host_slice(SlotAssign, self.assign_b);
        self.* = .{};
    }

    fn upload_slot_map(self: *DecodeCache, stream: ?*anyopaque) void {
        if (self.slot_map_pinned) |smp| {
            smp.* = self.slot_map_host;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                @ptrCast(self.slot_map_dev.?),
                @ptrCast(smp),
                @sizeOf(@TypeOf(self.slot_map_host)),
                stream,
            ));
        } else {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                @ptrCast(self.slot_map_dev.?),
                @ptrCast(&self.slot_map_host),
                @sizeOf(@TypeOf(self.slot_map_host)),
                stream,
            ));
        }
    }

    pub fn reset_dynamic(self: *DecodeCache) void {
        self.counts_in_flight = false;
        self.step_tick = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                self.ewma[l][e] = if (self.has_prior) (self.prior[l][e] * 128.0) else 0.25;
                self.last_seen_step[l][e] = 0;
            }
        }
    }

    /// Preserve learned session working set across multi-turn PrefixStore restores (soft decay instead of wipe).
    pub fn soft_decay_dynamic(self: *DecodeCache) void {
        self.counts_in_flight = false;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                self.ewma[l][e] *= 0.5;
            }
        }
    }

    pub fn invalidate_bank_a(self: *DecodeCache, copy_stream: ?*anyopaque) void {
        if (self.pending_n > 0) {
            if (copy_stream) |cs| _ = cuda.q4_cuda_stream_sync(cs);
            // Commit any completed Bank-B swaps so slot_map_host/assign_b stay 100% consistent during prefill!
            var i: u32 = 0;
            while (i < self.pending_n) : (i += 1) {
                const p = self.pending[i];
                if (p.is_bank_b) {
                    self.assign_b[p.slot] = .{ .layer = p.layer, .expert = p.expert };
                    self.slot_map_host[p.layer][p.expert] = moe_bank2_tag | @as(i32, @intCast(p.slot));
                }
            }
            self.pending_n = 0;
        }
        // Unmap Bank-A entries in slot_map_host (Bank-B stays intact!)
        for (self.assign_a) |old| {
            if (self.slot_map_host[old.layer][old.expert] >= 0 and
                (self.slot_map_host[old.layer][old.expert] & moe_bank2_tag) == 0)
            {
                self.slot_map_host[old.layer][old.expert] = -1;
            }
        }
        self.a_fill_active = false;
        self.a_fill_cursor = 0;
        self.counts_in_flight = false;
        self.a_dirty = true;
    }

    fn launch_next_a_fill_wave(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque, copy_stream: ?*anyopaque) void {
        if (!self.a_fill_active or self.a_fill_cursor >= self.na) {
            self.a_fill_active = false;
            return;
        }
        // Wait for compute stream to finish any prior work touching prefill_ws_ptr on wave 0
        if (self.a_fill_cursor == 0 and stream != null and copy_stream != null) {
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_unmap_done.?, stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(copy_stream, self.ev_unmap_done.?));
        }
        const wave_end: u32 = @min(self.na, self.a_fill_cursor + @as(u32, max_fill_wave));
        self.pending_n = 0;
        var slot: u32 = self.a_fill_cursor;
        while (slot < wave_end) : (slot += 1) {
            const as = self.assign_a[slot];
            // Guard against any expert that is already in Bank-B
            if (self.slot_map_host[as.layer][as.expert] >= 0) continue;
            self.pending[self.pending_n] = .{ .slot = slot, .layer = as.layer, .expert = as.expert, .is_bank_b = false };
            self.pending_n += 1;
            copy_expert_to_slot(
                w, as.layer, as.expert, slot,
                self.a_w13_c.?, self.a_w13_s.?, self.a_es13.?,
                self.a_w2_c.?, self.a_w2_s.?, self.a_es2.?,
                copy_stream,
            );
        }
        self.a_fill_cursor = wave_end;
        if (self.pending_n > 0) {
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_fill_done.?, copy_stream));
        } else if (self.a_fill_cursor >= self.na) {
            self.a_fill_active = false;
        }
    }

    pub fn poll_async_swaps(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque, copy_stream: ?*anyopaque) void {
        if (!self.active) return;
        var need_upload_slot_map: bool = false;
        if (self.pending_n > 0) {
            if (cuda.q4_cuda_event_query(self.ev_fill_done.?) != 0) return;
            var i: u32 = 0;
            while (i < self.pending_n) : (i += 1) {
                const p = self.pending[i];
                if (p.is_bank_b) {
                    self.assign_b[p.slot] = .{ .layer = p.layer, .expert = p.expert };
                    self.slot_map_host[p.layer][p.expert] = moe_bank2_tag | @as(i32, @intCast(p.slot));
                } else {
                    self.assign_a[p.slot] = .{ .layer = p.layer, .expert = p.expert };
                    self.slot_map_host[p.layer][p.expert] = @intCast(p.slot);
                }
            }
            self.pending_n = 0;
            need_upload_slot_map = true;
            if (self.a_fill_active) {
                self.upload_slot_map(stream);
                self.launch_next_a_fill_wave(w, stream, copy_stream);
                return;
            }
        }
        if (self.counts_in_flight and !self.a_dirty and !self.a_fill_active and self.pending_n == 0) {
            if (cuda.q4_cuda_event_query(self.ev_counts_done.?) == 0) {
                self.counts_in_flight = false;
                if (self.apply_counts_and_launch_swaps(w, self.counts_pinned.?, stream, copy_stream)) {
                    need_upload_slot_map = false;
                }
            }
        }
        if (need_upload_slot_map) {
            self.upload_slot_map(stream);
        }
    }

    /// Re-seed ALL Bank-A slots from prompt prefill routing counts blended with the global prior
    /// right before dirty Bank-A is uploaded. When `async_fill == true`, streams Bank-A in 64-slot
    /// waves on `copy_stream` (saving ~48 ms TTFT!) instead of blocking first-token sampling.
    pub fn replan_bank_a_from_counts(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts_dev: [*]u32,
        stream: ?*anyopaque,
        copy_stream: ?*anyopaque,
        async_fill: bool,
    ) void {
        if (!self.active or self.na == 0 or !self.a_dirty) return;
        if (self.b_uploading) self.ensure_bank_b(w, stream);
        var counts_stack: [constants.layer_count][constants.expert_count]u32 = undefined;
        const counts = if (self.counts_pinned) |cp| cp else &counts_stack;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(counts), @ptrCast(counts_dev), @sizeOf(@TypeOf(counts.*)), stream));
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(counts_dev), 0, @sizeOf(@TypeOf(counts.*)), stream));
        tiger.assert_cuda(cuda.q4_cuda_stream_sync(stream.?));

        var total_hits: u64 = 0;
        for (0..constants.layer_count) |l| {
            for (0..constants.expert_count) |e| total_hits += counts[l][e];
        }
        if (total_hits < 64) return;

        // Clear previous Bank-A entries in slot_map_host (Bank-B stays intact!)
        for (self.assign_a) |old| {
            if (self.slot_map_host[old.layer][old.expert] >= 0 and
                (self.slot_map_host[old.layer][old.expert] & moe_bank2_tag) == 0)
            {
                self.slot_map_host[old.layer][old.expert] = -1;
            }
        }

        self.step_tick +|= 1;
        const Cand = struct { score: f32, layer: u8, expert: u8 };
        var cands: [constants.layer_count * constants.expert_count]Cand = undefined;
        var n: usize = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host == 0) continue;
            var lsum: f64 = 0.0;
            for (0..constants.expert_count) |e| lsum += @floatFromInt(counts[l][e]);
            const inv_l: f64 = if (lsum > 0.0) (1.0 / lsum) else 0.0;
            // Adaptive prompt weight: small prompts lean on prior, >=128-tok prompts lean 85% on live prompt!
            const n_tok_est: f32 = @floatCast(lsum / 8.0);
            const alpha: f32 = @min(0.85, n_tok_est / (n_tok_est + 24.0));
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                const p_live: f32 = @floatCast(@as(f64, @floatFromInt(counts[l][e])) * inv_l);
                const p_base: f32 = if (self.has_prior) self.prior[l][e] else (1.0 / 256.0);
                const blended = alpha * p_live + (1.0 - alpha) * p_base;
                // Seed EWMA on the same scale as unique-step decode presence (~128 hits/layer scale)
                self.ewma[l][e] = blended * 128.0;
                if (counts[l][e] > 0) self.last_seen_step[l][e] = self.step_tick;
                if (self.slot_map_host[l][e] < 0) {
                    cands[n] = .{ .score = blended, .layer = @intCast(l), .expert = @intCast(e) };
                    n += 1;
                }
            }
        }
        std.sort.pdq(Cand, cands[0..n], {}, struct {
            fn gt(_: void, a: Cand, b: Cand) bool { return a.score > b.score; }
        }.gt);

        for (self.assign_a, 0..) |*slot, i| {
            if (i >= n) break;
            const c = cands[i];
            slot.* = .{ .layer = c.layer, .expert = c.expert };
            if (!async_fill) {
                self.slot_map_host[c.layer][c.expert] = @intCast(i);
            }
        }

        if (async_fill and copy_stream != null) {
            // Keep unuploaded Bank-A slots unmapped (-1) in slot_map_dev until each 64-slot wave completes!
            self.upload_slot_map(stream);
            self.a_dirty = false;
            self.a_fill_active = true;
            self.a_fill_cursor = 0;
            self.launch_next_a_fill_wave(w, stream, copy_stream);
        }
    }

    pub fn adapt_from_counts(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts_dev: [*]u32,
        stream: ?*anyopaque,
        copy_stream: ?*anyopaque,
    ) void {
        if (!self.active or (self.na == 0 and self.nb <= self.b_pin_count) or self.a_dirty or self.a_fill_active or self.counts_in_flight) return;
        if (!self.pipeline_counts and self.pending_n > 0) return;
        if (self.counts_pinned) |cp| {
            // Zero-stall async D2H copy + memset; poll_async_swaps() applies it once ready!
            // When pipeline_counts is enabled, overlaps 40 KiB D2H on stream with copy_stream swap wave
            // so adaptation runs every single decode step (3x faster working-set convergence)!
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(cp), @ptrCast(counts_dev), @sizeOf(@TypeOf(cp.*)), stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(counts_dev), 0, @sizeOf(@TypeOf(cp.*)), stream));
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_counts_done.?, stream));
            self.counts_in_flight = true;
            return;
        }
        if (self.pending_n > 0) return;
        var counts: [constants.layer_count][constants.expert_count]u32 = undefined;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&counts), @ptrCast(counts_dev), @sizeOf(@TypeOf(counts))));
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(counts_dev), 0, @sizeOf(@TypeOf(counts)), stream));
        _ = self.apply_counts_and_launch_swaps(w, &counts, stream, copy_stream);
    }

    fn apply_counts_and_launch_swaps(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts: *const [constants.layer_count][constants.expert_count]u32,
        stream: ?*anyopaque,
        copy_stream: ?*anyopaque,
    ) bool {
        // Unique-step presence EWMA (matches ExpertGroup DDR5 read cost!) + SpecMD Least-Stale across Bank-A & Cold Bank-B!
        self.step_tick +|= 1;
        const tick = self.step_tick;
        const wave_cap = self.wave_swaps;

        const Hot = struct { score: f32, layer: u8, expert: u8 };
        var top_hot: [max_wave_swaps_cap]Hot = undefined;
        var n_hot: usize = 0;

        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host == 0) continue;
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                const c = counts[l][e];
                var sc: f32 = self.ewma[l][e] * 0.92;
                if (c > 0) {
                    self.last_seen_step[l][e] = tick;
                    // Deduplicated unique-step presence (1.0) + small tie-break for multi-token reuse
                    const extra: f32 = @floatFromInt(@min(c - 1, 7));
                    sc += 1.0 + 0.05 * extra;
                }
                self.ewma[l][e] = sc;
                if (c > 0 and sc >= 1.45 and self.slot_map_host[l][e] < 0) {
                    if (n_hot < wave_cap) {
                        top_hot[n_hot] = .{ .score = sc, .layer = @intCast(l), .expert = @intCast(e) };
                        n_hot += 1;
                    } else {
                        var min_i: usize = 0;
                        var k: usize = 1;
                        while (k < wave_cap) : (k += 1) {
                            if (top_hot[k].score < top_hot[min_i].score) min_i = k;
                        }
                        if (sc > top_hot[min_i].score) {
                            top_hot[min_i] = .{ .score = sc, .layer = @intCast(l), .expert = @intCast(e) };
                        }
                    }
                }
            }
        }
        if (n_hot == 0) return false;

        std.sort.pdq(Hot, top_hot[0..n_hot], {}, struct {
            fn gt(_: void, a: Hot, b: Hot) bool { return a.score > b.score; }
        }.gt);

        // Select up to `n_hot` coldest (SpecMD Least-Stale + EWMA) victims across Bank-A + unpinned Cold Bank-B!
        const Cold = struct { score: f32, slot: u32, is_bank_b: bool };
        var cold_top: [max_wave_swaps_cap]Cold = undefined;
        var n_cold: usize = 0;
        const consider_victim = struct {
            fn push(buf: *[max_wave_swaps_cap]Cold, count: *usize, cap: usize, sc: f32, slot: u32, is_b: bool) void {
                if (count.* < cap) {
                    buf[count.*] = .{ .score = sc, .slot = slot, .is_bank_b = is_b };
                    count.* += 1;
                } else {
                    var max_i: usize = 0;
                    var i: usize = 1;
                    while (i < cap) : (i += 1) {
                        if (buf[i].score > buf[max_i].score) max_i = i;
                    }
                    if (sc < buf[max_i].score) {
                        buf[max_i] = .{ .score = sc, .slot = slot, .is_bank_b = is_b };
                    }
                }
            }
        }.push;

        if (!self.a_dirty and !self.a_fill_active) {
            var s: u32 = 0;
            while (s < self.na) : (s += 1) {
                const as = self.assign_a[s];
                if (self.slot_map_host[as.layer][as.expert] != @as(i32, @intCast(s))) continue;
                const age = tick -| self.last_seen_step[as.layer][as.expert];
                const ret = self.ewma[as.layer][as.expert] / (1.0 + 0.06 * @as(f32, @floatFromInt(age)));
                consider_victim(&cold_top, &n_cold, n_hot, ret, s, false);
            }
        }
        if (self.b_loaded and self.nb > self.b_pin_count) {
            var s: u32 = self.b_pin_count;
            while (s < self.nb) : (s += 1) {
                const as = self.assign_b[s];
                if (self.slot_map_host[as.layer][as.expert] != (moe_bank2_tag | @as(i32, @intCast(s)))) continue;
                const age = tick -| self.last_seen_step[as.layer][as.expert];
                const ret = self.ewma[as.layer][as.expert] / (1.0 + 0.06 * @as(f32, @floatFromInt(age)));
                consider_victim(&cold_top, &n_cold, n_hot, ret, s, true);
            }
        }
        if (n_cold == 0) return false;

        std.sort.pdq(Cold, cold_top[0..n_cold], {}, struct {
            fn lt(_: void, a: Cold, b: Cold) bool { return a.score < b.score; }
        }.lt);

        const max_k = @min(n_hot, n_cold);
        var k: usize = 0;
        while (k < max_k) : (k += 1) {
            const h = top_hot[k];
            const c = cold_top[k];
            if (h.score <= c.score * 1.25 + 0.35) break;
            const old = if (c.is_bank_b) self.assign_b[c.slot] else self.assign_a[c.slot];
            self.slot_map_host[old.layer][old.expert] = -1;
            self.pending[self.pending_n] = .{ .slot = c.slot, .layer = h.layer, .expert = h.expert, .is_bank_b = c.is_bank_b };
            self.pending_n += 1;
        }
        if (self.pending_n == 0) return false;

        // Phase 1: push evicted slot_map_dev on main stream & fence copy_stream until unmap completes!
        self.upload_slot_map(stream);
        if (stream != null and copy_stream != null) {
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_unmap_done.?, stream));
            tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(copy_stream, self.ev_unmap_done.?));
        }
        // Phase 2: stream <=wave_cap new experts into now-unmapped Bank-A / Cold Bank-B slots on copy_stream!
        var i: u32 = 0;
        while (i < self.pending_n) : (i += 1) {
            const p = self.pending[i];
            if (p.is_bank_b) {
                copy_expert_to_slot(
                    w, p.layer, p.expert, p.slot,
                    self.b_w13_c.?, self.b_w13_s.?, self.b_es13.?,
                    self.b_w2_c.?, self.b_w2_s.?, self.b_es2.?,
                    copy_stream,
                );
            } else {
                copy_expert_to_slot(
                    w, p.layer, p.expert, p.slot,
                    self.a_w13_c.?, self.a_w13_s.?, self.a_es13.?,
                    self.a_w2_c.?, self.a_w2_s.?, self.a_es2.?,
                    copy_stream,
                );
            }
        }
        tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_fill_done.?, copy_stream));
        return true;
    }

    fn enqueue_bank_b_h2d(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque) void {
        const can_batch_pinned = (self.b_scales_pinned != null and self.nb <= 4096);
        const p_es13: ?[*]f32 = if (can_batch_pinned) self.b_scales_pinned.? else null;
        const p_es2: ?[*]f32 = if (can_batch_pinned) (self.b_scales_pinned.? + @as(usize, self.nb) * 2) else null;
        for (self.assign_b, 0..) |as, idx| {
            copy_expert_weights_only(
                w, as.layer, as.expert, @intCast(idx),
                self.b_w13_c.?, self.b_w13_s.?,
                self.b_w2_c.?, self.b_w2_s.?,
                stream,
            );
            const e: usize = as.expert;
            if (can_batch_pinned) {
                p_es13.?[idx * 2 + 0] = w.host_es13[as.layer].?[e * 2 + 0];
                p_es13.?[idx * 2 + 1] = w.host_es13[as.layer].?[e * 2 + 1];
                p_es2.?[idx] = w.host_es2[as.layer].?[e];
            } else {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.b_es13.? + idx * 2), @ptrCast(w.host_es13[as.layer].? + e * 2), 8, stream));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.b_es2.? + idx), @ptrCast(w.host_es2[as.layer].? + e), 4, stream));
            }
        }
        if (can_batch_pinned) {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.b_es13.?), @ptrCast(p_es13.?), @as(usize, self.nb) * 8, stream));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.b_es2.?), @ptrCast(p_es2.?), @as(usize, self.nb) * 4, stream));
        }
    }

    /// Kick off Bank-B H2D upload asynchronously on `copy_stream` right after engine init
    /// so first-request TTFT overlaps with startup/server readiness instead of eating ~410 ms.
    pub fn start_bank_b_async(self: *DecodeCache, w: *const weights_mod.ModelWeights, copy_stream: ?*anyopaque) void {
        if (!self.active or self.nb == 0 or self.b_loaded or self.b_uploading or copy_stream == null) return;
        self.enqueue_bank_b_h2d(w, copy_stream);
        tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_bank_b_done.?, copy_stream));
        self.b_uploading = true;
    }

    pub fn ensure_bank_b(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque) void {
        if (!self.active or self.nb == 0 or self.b_loaded) return;
        if (self.b_uploading) {
            if (stream != null) {
                tiger.assert_cuda(cuda.q4_cuda_stream_wait_event(stream, self.ev_bank_b_done.?));
            } else {
                tiger.assert_cuda(cuda.q4_cuda_device_sync());
            }
            self.b_uploading = false;
            self.b_loaded = true;
            self.upload_slot_map(stream);
            return;
        }
        self.enqueue_bank_b_h2d(w, stream);
        self.b_loaded = true;
        self.upload_slot_map(stream);
    }

    pub fn ensure_populated(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque) void {
        if (!self.active) return;

        // Upload persistent Bank B once
        self.ensure_bank_b(w, stream);

        // Upload Bank A synchronously whenever prefill didn't already kick off async Bank-A streaming
        if (self.na > 0 and self.a_dirty) {
            var h_es13: [1024 * 2]f32 = undefined;
            var h_es2: [1024]f32 = undefined;
            const can_batch = (self.na <= 1024);
            for (self.assign_a, 0..) |as, idx| {
                const cur_map = self.slot_map_host[as.layer][as.expert];
                if (cur_map >= 0 and (cur_map & moe_bank2_tag) != 0) continue;
                self.slot_map_host[as.layer][as.expert] = @intCast(idx);
                copy_expert_weights_only(
                    w, as.layer, as.expert, @intCast(idx),
                    self.a_w13_c.?, self.a_w13_s.?,
                    self.a_w2_c.?, self.a_w2_s.?,
                    stream,
                );
                const e: usize = as.expert;
                if (can_batch) {
                    h_es13[idx * 2 + 0] = w.host_es13[as.layer].?[e * 2 + 0];
                    h_es13[idx * 2 + 1] = w.host_es13[as.layer].?[e * 2 + 1];
                    h_es2[idx] = w.host_es2[as.layer].?[e];
                } else {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.a_es13.? + idx * 2), @ptrCast(w.host_es13[as.layer].? + e * 2), 8, stream));
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(self.a_es2.? + idx), @ptrCast(w.host_es2[as.layer].? + e), 4, stream));
                }
            }
            if (can_batch) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(self.a_es13.?), @ptrCast(&h_es13), @as(usize, self.na) * 8));
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(self.a_es2.?), @ptrCast(&h_es2), @as(usize, self.na) * 4));
            }
            self.a_dirty = false;
            self.upload_slot_map(stream);
        }
    }

    pub fn layer_slot_map_dev(self: *const DecodeCache, layer: u32) ?[*]const i32 {
        if (!self.active or self.slot_map_dev == null) return null;
        return self.slot_map_dev.? + @as(usize, layer) * constants.expert_count;
    }

    fn load_prior(self: *DecodeCache, path: []const u8) void {
        var buf: [1024]u8 = undefined;
        if (path.len >= buf.len) return;
        @memcpy(buf[0..path.len], path);
        buf[path.len] = 0;
        const fd = tiger.open(@ptrCast(buf[0..path.len :0]), tiger.O_RDONLY);
        if (fd < 0) return;
        defer _ = tiger.close(fd);
        var raw: [constants.layer_count * constants.expert_count]u64 = undefined;
        if (!tiger.read_fd_exact(fd, std.mem.asBytes(&raw))) return;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            var sum: f64 = 0.0;
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                sum += @floatFromInt(raw[l * constants.expert_count + e]);
            }
            if (sum <= 0.0) sum = 1.0;
            e = 0;
            while (e < constants.expert_count) : (e += 1) {
                self.prior[l][e] = @floatCast(@as(f64, @floatFromInt(raw[l * constants.expert_count + e])) / sum);
            }
        }
        self.has_prior = true;
    }

    fn plan_assignments(self: *DecodeCache, w: *const weights_mod.ModelWeights) void {
        const Cand = struct { score: f32, layer: u8, expert: u8 };
        var cands: [constants.layer_count * constants.expert_count]Cand = undefined;
        var n: usize = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host == 0) continue;
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                // Slight tie-breaker across layers so without a prior, slots spread evenly across all host layers
                const sc = if (self.has_prior) self.prior[l][e] else (1.0 - @as(f32, @floatFromInt(e)) * 0.001 - @as(f32, @floatFromInt(l)) * 0.00001);
                cands[n] = .{ .score = sc, .layer = @intCast(l), .expert = @intCast(e) };
                n += 1;
            }
        }
        std.sort.pdq(Cand, cands[0..n], {}, struct {
            fn gt(_: void, a: Cand, b: Cand) bool {
                return a.score > b.score;
            }
        }.gt);

        // Reset slot_map_host to -1
        for (&self.slot_map_host) |*row| @memset(row, -1);

        // Pin only top-1024 universal prior experts in Bank-B; open remaining Bank-B slots to session EWMA/Least-Stale!
        self.b_pin_count = if (self.has_prior) @min(self.nb, b_pin_default) else 0;

        // Highest-ranked experts go into persistent Bank B first (never evicted by prefill!)
        var idx: usize = 0;
        for (self.assign_b, 0..) |*slot, i| {
            if (idx >= n) break;
            const c = cands[idx];
            slot.* = .{ .layer = c.layer, .expert = c.expert };
            self.slot_map_host[c.layer][c.expert] = moe_bank2_tag | @as(i32, @intCast(i));
            idx += 1;
        }
        for (self.assign_a, 0..) |*slot, i| {
            if (idx >= n) break;
            const c = cands[idx];
            slot.* = .{ .layer = c.layer, .expert = c.expert };
            self.slot_map_host[c.layer][c.expert] = @intCast(i);
            idx += 1;
        }
    }
};

fn bank_total_bytes(n_slots: u32) u64 {
    const n: u64 = n_slots;
    return tiger.align_up_u64(n * constants.expert_w13_code_stride, 256) +
        tiger.align_up_u64(n * constants.expert_w13_scale_stride, 256) +
        tiger.align_up_u64(n * 2 * 4, 256) +
        tiger.align_up_u64(n * constants.expert_w2_code_stride, 256) +
        tiger.align_up_u64(n * constants.expert_w2_scale_stride, 256) +
        tiger.align_up_u64(n * 4, 256);
}

fn partition_bank(
    base: [*]u8,
    n_slots: u32,
    w13_c: *?[*]u8,
    w13_s: *?[*]u8,
    es13: *?[*]f32,
    w2_c: *?[*]u8,
    w2_s: *?[*]u8,
    es2: *?[*]f32,
) void {
    const n: u64 = n_slots;
    var off: u64 = 0;
    w13_c.* = base + @as(usize, @intCast(off));
    off += tiger.align_up_u64(n * constants.expert_w13_code_stride, 256);
    w13_s.* = base + @as(usize, @intCast(off));
    off += tiger.align_up_u64(n * constants.expert_w13_scale_stride, 256);
    es13.* = @ptrCast(@alignCast(base + @as(usize, @intCast(off))));
    off += tiger.align_up_u64(n * 2 * 4, 256);
    w2_c.* = base + @as(usize, @intCast(off));
    off += tiger.align_up_u64(n * constants.expert_w2_code_stride, 256);
    w2_s.* = base + @as(usize, @intCast(off));
    off += tiger.align_up_u64(n * constants.expert_w2_scale_stride, 256);
    es2.* = @ptrCast(@alignCast(base + @as(usize, @intCast(off))));
}

fn copy_expert_weights_only(
    w: *const weights_mod.ModelWeights,
    layer: u8,
    expert: u8,
    slot: u32,
    dst_w13_c: [*]u8,
    dst_w13_s: [*]u8,
    dst_w2_c: [*]u8,
    dst_w2_s: [*]u8,
    stream: ?*anyopaque,
) void {
    const e: usize = expert;
    const s: usize = slot;
    const w13c_src = w.host_w13_c[layer].? + e * @as(usize, @intCast(constants.expert_w13_code_stride));
    const w13s_src = w.host_w13_s[layer].? + e * @as(usize, @intCast(constants.expert_w13_scale_stride));
    const w2c_src = w.host_w2_c[layer].? + e * @as(usize, @intCast(constants.expert_w2_code_stride));
    const w2s_src = w.host_w2_s[layer].? + e * @as(usize, @intCast(constants.expert_w2_scale_stride));

    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w13_c + s * @as(usize, @intCast(constants.expert_w13_code_stride))), @ptrCast(w13c_src), @intCast(constants.expert_w13_code_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w13_s + s * @as(usize, @intCast(constants.expert_w13_scale_stride))), @ptrCast(w13s_src), @intCast(constants.expert_w13_scale_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w2_c + s * @as(usize, @intCast(constants.expert_w2_code_stride))), @ptrCast(w2c_src), @intCast(constants.expert_w2_code_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w2_s + s * @as(usize, @intCast(constants.expert_w2_scale_stride))), @ptrCast(w2s_src), @intCast(constants.expert_w2_scale_stride), stream));
}

fn copy_expert_to_slot(
    w: *const weights_mod.ModelWeights,
    layer: u8,
    expert: u8,
    slot: u32,
    dst_w13_c: [*]u8,
    dst_w13_s: [*]u8,
    dst_es13: [*]f32,
    dst_w2_c: [*]u8,
    dst_w2_s: [*]u8,
    dst_es2: [*]f32,
    stream: ?*anyopaque,
) void {
    const e: usize = expert;
    const s: usize = slot;
    copy_expert_weights_only(w, layer, expert, slot, dst_w13_c, dst_w13_s, dst_w2_c, dst_w2_s, stream);
    const es13_src = w.host_es13[layer].? + e * 2;
    const es2_src = w.host_es2[layer].? + e;
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_es13 + s * 2), @ptrCast(es13_src), 8, stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_es2 + s), @ptrCast(es2_src), 4, stream));
}
