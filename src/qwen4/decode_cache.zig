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
pub const PendingSwap = struct { slot: u32, layer: u8, expert: u8 };
const max_async_swaps: usize = 48;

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

    // Prior weights [40][256] (from routing prior file or uniform fallback)
    prior: [constants.layer_count][constants.expert_count]f32 = @splat(@splat(1.0)),
    has_prior: bool = false,

    // Selected top-(na + nb) (layer, expert) assignments
    assign_a: []SlotAssign = &.{},
    assign_b: []SlotAssign = &.{},

    // Dynamic online Bank-A hot-expert adaptation (EWMA + zero-stall async D2H + async copy_stream swap!)
    ewma: [constants.layer_count][constants.expert_count]f32 = @splat(@splat(0.0)),
    ev_fill_done: ?*anyopaque = null,
    ev_counts_done: ?*anyopaque = null,
    counts_pinned: ?*[constants.layer_count][constants.expert_count]u32 = null,
    counts_in_flight: bool = false,
    pending: [max_async_swaps]PendingSwap = undefined,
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
        tiger.assert_cuda(cuda.q4_cuda_event_create(&self.ev_counts_done));
        var cp_raw: ?*anyopaque = null;
        if (cuda.q4_cuda_malloc_host_pinned(&cp_raw, @sizeOf([constants.layer_count][constants.expert_count]u32), 0) == 0 and cp_raw != null) {
            self.counts_pinned = @ptrCast(@alignCast(cp_raw.?));
        }
        self.active = true;

        tiger.print_stdout(
            "[dcache] Qwen4 decode cache: {d} host experts cached ({d} Bank-A in prefill buf + {d} persistent Bank-B, prior={s})\n",
            .{ self.na + self.nb, self.na, self.nb, if (self.has_prior) "loaded" else "uniform" },
        );
    }

    pub fn deinit(self: *DecodeCache) void {
        if (self.ev_fill_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_fill_done = null;
        }
        if (self.ev_counts_done) |ev| {
            _ = cuda.q4_cuda_event_destroy(ev);
            self.ev_counts_done = null;
        }
        if (self.counts_pinned) |cp| {
            _ = cuda.q4_cuda_free_host(@ptrCast(cp));
            self.counts_pinned = null;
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

    pub fn reset_dynamic(self: *DecodeCache) void {
        self.counts_in_flight = false;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                self.ewma[l][e] = if (self.has_prior) (self.prior[l][e] * 128.0) else 0.5;
            }
        }
    }

    pub fn invalidate_bank_a(self: *DecodeCache, copy_stream: ?*anyopaque) void {
        if (self.pending_n > 0) {
            if (copy_stream) |cs| _ = cuda.q4_cuda_stream_sync(cs);
            // Restore evicted slots in slot_map_host to match assign_a so next ensure_populated is consistent
            var i: u32 = 0;
            while (i < self.pending_n) : (i += 1) {
                const slot = self.pending[i].slot;
                const old = self.assign_a[slot];
                self.slot_map_host[old.layer][old.expert] = @intCast(slot);
            }
            self.pending_n = 0;
        }
        self.counts_in_flight = false;
        self.a_dirty = true;
    }

    pub fn poll_async_swaps(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque, copy_stream: ?*anyopaque) void {
        if (!self.active) return;
        if (self.pending_n > 0) {
            if (cuda.q4_cuda_event_query(self.ev_fill_done.?) != 0) return;
            var i: u32 = 0;
            while (i < self.pending_n) : (i += 1) {
                const p = self.pending[i];
                self.assign_a[p.slot] = .{ .layer = p.layer, .expert = p.expert };
                self.slot_map_host[p.layer][p.expert] = @intCast(p.slot);
            }
            self.pending_n = 0;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                @ptrCast(self.slot_map_dev.?),
                @ptrCast(&self.slot_map_host),
                @sizeOf(@TypeOf(self.slot_map_host)),
                stream,
            ));
        }
        if (self.counts_in_flight and !self.a_dirty and self.pending_n == 0) {
            if (cuda.q4_cuda_event_query(self.ev_counts_done.?) == 0) {
                self.counts_in_flight = false;
                self.apply_counts_and_launch_swaps(w, self.counts_pinned.?, stream, copy_stream);
            }
        }
    }

    /// Re-seed ALL Bank-A slots from prompt prefill routing counts blended with the global prior
    /// right before dirty Bank-A is uploaded (0 extra PCIe traffic, 100% session-adapted Bank-A!).
    pub fn replan_bank_a_from_counts(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts_dev: [*]u32,
        stream: ?*anyopaque,
    ) void {
        if (!self.active or self.na == 0 or !self.a_dirty) return;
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

        const Cand = struct { score: f32, layer: u8, expert: u8 };
        var cands: [constants.layer_count * constants.expert_count]Cand = undefined;
        var n: usize = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host == 0) continue;
            var lsum: f64 = 0.0;
            for (0..constants.expert_count) |e| lsum += @floatFromInt(counts[l][e]);
            const inv_l: f64 = if (lsum > 0.0) (1.0 / lsum) else 0.0;
            // Adaptive prompt weight: small prompts lean on prior, >=128-tok prompts lean 80% on live prompt!
            const n_tok_est: f32 = @floatCast(lsum / 8.0);
            const alpha: f32 = @min(0.85, n_tok_est / (n_tok_est + 24.0));
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                const p_live: f32 = @floatCast(@as(f64, @floatFromInt(counts[l][e])) * inv_l);
                const p_base: f32 = if (self.has_prior) self.prior[l][e] else (1.0 / 256.0);
                const blended = alpha * p_live + (1.0 - alpha) * p_base;
                // Seed EWMA on the same scale as decode counts (~16 tokens * 8 experts = 128 hits/layer)
                self.ewma[l][e] = blended * 256.0;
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
            self.slot_map_host[c.layer][c.expert] = @intCast(i);
        }
    }

    pub fn adapt_from_counts(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts_dev: [*]u32,
        stream: ?*anyopaque,
        copy_stream: ?*anyopaque,
    ) void {
        if (!self.active or self.na == 0 or self.a_dirty or self.pending_n > 0 or self.counts_in_flight) return;
        if (self.counts_pinned) |cp| {
            // Zero-stall async D2H copy + memset; poll_async_swaps() applies it once ready!
            tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h_async(@ptrCast(cp), @ptrCast(counts_dev), @sizeOf(@TypeOf(cp.*)), stream));
            tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(counts_dev), 0, @sizeOf(@TypeOf(cp.*)), stream));
            tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_counts_done.?, stream));
            self.counts_in_flight = true;
            return;
        }
        var counts: [constants.layer_count][constants.expert_count]u32 = undefined;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(&counts), @ptrCast(counts_dev), @sizeOf(@TypeOf(counts))));
        tiger.assert_cuda(cuda.q4_cuda_memset_async(@ptrCast(counts_dev), 0, @sizeOf(@TypeOf(counts)), stream));
        self.apply_counts_and_launch_swaps(w, &counts, stream, copy_stream);
    }

    fn apply_counts_and_launch_swaps(
        self: *DecodeCache,
        w: *const weights_mod.ModelWeights,
        counts: *const [constants.layer_count][constants.expert_count]u32,
        stream: ?*anyopaque,
        copy_stream: ?*anyopaque,
    ) void {
        // Update EWMA & collect top-48 hot uncached experts (hit >= 2 times or strong EWMA)
        const Hot = struct { score: f32, layer: u8, expert: u8 };
        var top_hot: [max_async_swaps]Hot = undefined;
        var n_hot: usize = 0;

        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (w.layers[l].on_host == 0) continue;
            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                const c = counts[l][e];
                const sc = self.ewma[l][e] * 0.80 + @as(f32, @floatFromInt(c));
                self.ewma[l][e] = sc;
                if (c > 0 and sc >= 1.0 and self.slot_map_host[l][e] < 0) {
                    if (n_hot < max_async_swaps) {
                        top_hot[n_hot] = .{ .score = sc, .layer = @intCast(l), .expert = @intCast(e) };
                        n_hot += 1;
                    } else {
                        var min_i: usize = 0;
                        var k: usize = 1;
                        while (k < max_async_swaps) : (k += 1) {
                            if (top_hot[k].score < top_hot[min_i].score) min_i = k;
                        }
                        if (sc > top_hot[min_i].score) {
                            top_hot[min_i] = .{ .score = sc, .layer = @intCast(l), .expert = @intCast(e) };
                        }
                    }
                }
            }
        }
        if (n_hot == 0) return;

        std.sort.pdq(Hot, top_hot[0..n_hot], {}, struct {
            fn gt(_: void, a: Hot, b: Hot) bool { return a.score > b.score; }
        }.gt);

        const Cold = struct { score: f32, slot: u32 };
        var cold_buf: [1024]Cold = undefined;
        const na_use: usize = @min(@as(usize, self.na), cold_buf.len);
        var s: usize = 0;
        while (s < na_use) : (s += 1) {
            const as = self.assign_a[s];
            cold_buf[s] = .{ .score = self.ewma[as.layer][as.expert], .slot = @intCast(s) };
        }
        std.sort.pdq(Cold, cold_buf[0..na_use], {}, struct {
            fn lt(_: void, a: Cold, b: Cold) bool { return a.score < b.score; }
        }.lt);

        const max_k = @min(n_hot, na_use);
        var k: usize = 0;
        while (k < max_k) : (k += 1) {
            const h = top_hot[k];
            const c = cold_buf[k];
            if (h.score <= c.score * 1.15 + 0.25) break;
            const old = self.assign_a[c.slot];
            self.slot_map_host[old.layer][old.expert] = -1;
            self.pending[self.pending_n] = .{ .slot = c.slot, .layer = h.layer, .expert = h.expert };
            self.pending_n += 1;
        }
        if (self.pending_n == 0) return;

        // Phase 1: push evicted slot_map_dev on main stream BEFORE next decode graph runs!
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
            @ptrCast(self.slot_map_dev.?),
            @ptrCast(&self.slot_map_host),
            @sizeOf(@TypeOf(self.slot_map_host)),
            stream,
        ));
        // Phase 2: stream new experts into now-unmapped Bank-A slots on copy_stream in parallel with decode!
        var i: u32 = 0;
        while (i < self.pending_n) : (i += 1) {
            const p = self.pending[i];
            copy_expert_to_slot(
                w, p.layer, p.expert, p.slot,
                self.a_w13_c.?, self.a_w13_s.?, self.a_es13.?,
                self.a_w2_c.?, self.a_w2_s.?, self.a_es2.?,
                copy_stream,
            );
        }
        tiger.assert_cuda(cuda.q4_cuda_event_record(self.ev_fill_done.?, copy_stream));
    }

    pub fn ensure_bank_b(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque) void {
        if (!self.active or self.nb == 0 or self.b_loaded) return;
        for (self.assign_b, 0..) |as, idx| {
            copy_expert_to_slot(
                w, as.layer, as.expert, @intCast(idx),
                self.b_w13_c.?, self.b_w13_s.?, self.b_es13.?,
                self.b_w2_c.?, self.b_w2_s.?, self.b_es2.?,
                stream,
            );
        }
        self.b_loaded = true;
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
            @ptrCast(self.slot_map_dev.?),
            @ptrCast(&self.slot_map_host),
            @sizeOf(@TypeOf(self.slot_map_host)),
            stream,
        ));
    }

    pub fn ensure_populated(self: *DecodeCache, w: *const weights_mod.ModelWeights, stream: ?*anyopaque) void {
        if (!self.active) return;

        // Upload persistent Bank B once
        self.ensure_bank_b(w, stream);

        // Upload Bank A whenever prefill has overwritten the shared prefill buffer
        if (self.na > 0 and self.a_dirty) {
            for (self.assign_a, 0..) |as, idx| {
                copy_expert_to_slot(
                    w, as.layer, as.expert, @intCast(idx),
                    self.a_w13_c.?, self.a_w13_s.?, self.a_es13.?,
                    self.a_w2_c.?, self.a_w2_s.?, self.a_es2.?,
                    stream,
                );
            }
            self.a_dirty = false;
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(
                @ptrCast(self.slot_map_dev.?),
                @ptrCast(&self.slot_map_host),
                @sizeOf(@TypeOf(self.slot_map_host)),
                stream,
            ));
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
        const need = @sizeOf(@TypeOf(raw));
        const got = tiger.read(fd, @ptrCast(&raw), need);
        if (got != need) return;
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
    const w13c_src = w.host_w13_c[layer].? + e * @as(usize, @intCast(constants.expert_w13_code_stride));
    const w13s_src = w.host_w13_s[layer].? + e * @as(usize, @intCast(constants.expert_w13_scale_stride));
    const es13_src = w.host_es13[layer].? + e * 2;
    const w2c_src = w.host_w2_c[layer].? + e * @as(usize, @intCast(constants.expert_w2_code_stride));
    const w2s_src = w.host_w2_s[layer].? + e * @as(usize, @intCast(constants.expert_w2_scale_stride));
    const es2_src = w.host_es2[layer].? + e;

    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w13_c + s * @as(usize, @intCast(constants.expert_w13_code_stride))), @ptrCast(w13c_src), @intCast(constants.expert_w13_code_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w13_s + s * @as(usize, @intCast(constants.expert_w13_scale_stride))), @ptrCast(w13s_src), @intCast(constants.expert_w13_scale_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_es13 + s * 2), @ptrCast(es13_src), 8, stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w2_c + s * @as(usize, @intCast(constants.expert_w2_code_stride))), @ptrCast(w2c_src), @intCast(constants.expert_w2_code_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_w2_s + s * @as(usize, @intCast(constants.expert_w2_scale_stride))), @ptrCast(w2s_src), @intCast(constants.expert_w2_scale_stride), stream));
    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(dst_es2 + s), @ptrCast(es2_src), 4, stream));
}
