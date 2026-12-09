// Multi-slot host-RAM + optional disk-backed prefix KV + GDN state snapshot store for squid-qwen4.
// Preserves shared system prompts, tool definitions, and concurrent diverging agent conversations.
// Zero extra VRAM; atomic disk persistence (<cache_dir>/q4_slot_XX.q4kv).
const std = @import("std");
const constants = @import("constants.zig");
const tiger = @import("../tiger.zig");
const vision_mod = @import("vision.zig");

pub const max_slots: usize = 16;
pub const magic_bytes: [8]u8 = "Q4KV0001".*;
pub const format_version: u32 = 1;

pub const StoredImage = extern struct {
    start: u32 = 0,
    tokens: u32 = 0,
    mw: u32 = 0,
    mh: u32 = 0,
    hash: u64 = 0,
};

pub const FileHeader = extern struct {
    magic: [8]u8 = magic_bytes,
    version: u32 = format_version,
    flags: u32 = 0,
    fingerprint: u64 = 0,
    seq_pos: u32 = 0,
    rope_pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_rope_pos: u32 = 0,
    ple_prev0: i32 = constants.eos_token_id,
    ple_prev1: i32 = constants.eos_token_id,
    image_count: u32 = 0,
    reserved0: u32 = 0,
    payload_bytes: u64 = 0,
    tokens_hash: u64 = 0,
    payload_hash: u64 = 0,
    last_used_epoch: i64 = 0,
    reserved: [40]u8 = @splat(0),
};

comptime {
    if (@sizeOf(StoredImage) != 24) @compileError("StoredImage must be 24 bytes");
    if (@sizeOf(FileHeader) != 128) @compileError("FileHeader must be 128 bytes");
}

/// Allocate uninitialized host memory for snapshot buffers that are immediately overwritten
/// (avoids zero-page-faulting every 4 KiB page before D2H or file-read overwrite).
pub fn alloc_host_uninit(comptime T: type, count: usize) []T {
    tiger.assert(count > 0);
    const raw: ?*anyopaque = tiger.malloc(count * @sizeOf(T));
    tiger.assert(raw != null);
    const typed: [*]T = @ptrCast(@alignCast(raw.?));
    return typed[0..count];
}

const PayloadBuf = struct {
    data: []u8,
    refs: std.atomic.Value(u32),

    fn create(data: []u8) *PayloadBuf {
        const raw = tiger.malloc(@sizeOf(PayloadBuf));
        tiger.assert(raw != null);
        const p: *PayloadBuf = @ptrCast(@alignCast(raw.?));
        p.* = .{
            .data = data,
            .refs = std.atomic.Value(u32).init(1),
        };
        return p;
    }

    fn retain(self: *PayloadBuf) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn release(self: *PayloadBuf) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            if (self.data.len > 0) tiger.free_host_slice(u8, self.data);
            tiger.free(@ptrCast(self));
        }
    }
};

const DiskWriteJob = struct {
    slot_idx: usize = 0,
    slot_gen: u64 = 0,
    seq_pos: u32 = 0,
    rope_pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_rope_pos: u32 = 0,
    ple_prev_ctx: [2]i32 = .{ constants.eos_token_id, constants.eos_token_id },
    tokens_hash: u64 = 0,
    last_used_epoch: i64 = 0,
    image_count: usize = 0,
    images: [vision_mod.images_per_request_max]vision_mod.SessionImage = @splat(.{}),
    tokens: []i32 = &.{},
    pbuf: *PayloadBuf = undefined,
};

const BgWriter = struct {
    const queue_cap: usize = 32;

    owner: *PrefixStore,
    mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work_cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    done_cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    thread: usize = 0,
    started: bool = false,
    shutdown: bool = false,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    queue: [queue_cap]DiskWriteJob = undefined,

    fn create_and_start(owner: *PrefixStore) *BgWriter {
        const raw = tiger.malloc(@sizeOf(BgWriter));
        tiger.assert(raw != null);
        const bg: *BgWriter = @ptrCast(@alignCast(raw.?));
        bg.* = .{ .owner = owner };
        tiger.assert(tiger.pthread_create(&bg.thread, null, worker_entry, @ptrCast(bg)) == 0);
        bg.started = true;
        return bg;
    }

    fn stop_and_destroy(self: *BgWriter) void {
        _ = std.c.pthread_mutex_lock(&self.mutex);
        self.shutdown = true;
        _ = std.c.pthread_cond_broadcast(&self.work_cond);
        _ = std.c.pthread_mutex_unlock(&self.mutex);
        if (self.started) {
            _ = tiger.pthread_join(self.thread, null);
            self.started = false;
        }
        _ = std.c.pthread_cond_destroy(&self.done_cond);
        _ = std.c.pthread_cond_destroy(&self.work_cond);
        _ = std.c.pthread_mutex_destroy(&self.mutex);
        tiger.free(@ptrCast(self));
    }

    fn worker_entry(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
        const self: *BgWriter = @ptrCast(@alignCast(arg.?));
        const ps = self.owner;
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            while (self.count == 0 and !self.shutdown) {
                _ = std.c.pthread_cond_wait(&self.work_cond, &self.mutex);
            }
            if (self.count == 0 and self.shutdown) {
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                break;
            }
            const job = self.queue[self.head];
            self.head = (self.head + 1) % queue_cap;
            self.count -= 1;
            const still_valid = ps.slots[job.slot_idx].used and ps.slots[job.slot_idx].gen == job.slot_gen;
            _ = std.c.pthread_cond_broadcast(&self.done_cond);
            _ = std.c.pthread_mutex_unlock(&self.mutex);

            if (still_valid) {
                const ph = compute_payload_hash(job.pbuf.data);
                var tmp_buf: [640]u8 = undefined;
                var fin_buf: [640]u8 = undefined;
                const tmp_z = ps.format_slot_path_gen(&tmp_buf, job.slot_idx, job.slot_gen);
                const fin_z = ps.format_slot_path(&fin_buf, job.slot_idx, false);
                const wrote_tmp = ps.write_tmp_disk(tmp_z, &job, ph);

                var unlink_tmp = !wrote_tmp;
                _ = std.c.pthread_mutex_lock(&self.mutex);
                const sl = &ps.slots[job.slot_idx];
                if (sl.used and sl.gen == job.slot_gen) {
                    if (wrote_tmp) {
                        if (tiger.rename(tmp_z, fin_z) == 0) {
                            sl.payload_hash = ph;
                            sl.on_disk = true;
                        } else {
                            unlink_tmp = true;
                        }
                    }
                    sl.disk_pending = false;
                    // If RAM was evicted while disk write was in flight and disk write failed, reclaim slot metadata.
                    if (!sl.on_disk and sl.ram_buf == null) {
                        if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
                        const next_gen = sl.gen + 1;
                        sl.* = .{ .gen = next_gen };
                    }
                } else if (wrote_tmp) {
                    unlink_tmp = true;
                }
                _ = std.c.pthread_cond_broadcast(&self.done_cond);
                _ = std.c.pthread_mutex_unlock(&self.mutex);

                if (unlink_tmp) _ = tiger.unlink(tmp_z);
            } else {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                const sl = &ps.slots[job.slot_idx];
                if (sl.gen == job.slot_gen) sl.disk_pending = false;
                _ = std.c.pthread_cond_broadcast(&self.done_cond);
                _ = std.c.pthread_mutex_unlock(&self.mutex);
            }

            if (job.tokens.len > 0) tiger.free_host_slice(i32, job.tokens);
            job.pbuf.release();
        }
        return null;
    }
};

pub const Slot = struct {
    used: bool = false,
    slot_id: u32 = 0,
    gen: u64 = 1,
    seq_pos: u32 = 0,
    rope_pos: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_rope_pos: u32 = 0,
    ple_prev_ctx: [2]i32 = .{ constants.eos_token_id, constants.eos_token_id },
    tokens_hash: u64 = 0,
    payload_hash: u64 = 0,
    last_used_seq: u64 = 0,
    last_used_epoch: i64 = 0,
    tokens: []i32 = &.{},
    image_count: usize = 0,
    images: [vision_mod.images_per_request_max]vision_mod.SessionImage = @splat(.{}),
    ram_payload: []u8 = &.{},
    ram_buf: ?*PayloadBuf = null,
    payload_bytes: usize = 0,
    on_disk: bool = false,
    disk_pending: bool = false,
};

pub const LoadedSlot = struct {
    slot_idx: usize,
    seq_pos: u32,
    rope_pos: u32,
    mtp_pos: u32,
    mtp_rope_pos: u32,
    ple_prev_ctx: [2]i32,
    image_count: usize,
    images: [vision_mod.images_per_request_max]vision_mod.SessionImage,
    payload: []u8,
    owned_temp: bool,
    from_disk: bool,
};

pub const PrefixStore = struct {
    enabled: bool = false,
    disk_enabled: bool = false,
    fingerprint: u64 = 0,
    ram_budget_bytes: usize = 2048 * 1024 * 1024,
    ram_used_bytes: usize = 0,
    use_counter: u64 = 0,
    cache_dir_buf: [512]u8 = @splat(0),
    cache_dir_len: usize = 0,
    slots: [max_slots]Slot = @splat(.{}),
    bg: ?*BgWriter = null,

    pub fn init(
        self: *PrefixStore,
        fingerprint: u64,
        ram_budget_mb: usize,
        cache_dir: []const u8,
    ) void {
        self.* = .{};
        self.fingerprint = fingerprint;
        self.ram_budget_bytes = ram_budget_mb * 1024 * 1024;
        self.enabled = (ram_budget_mb > 0 or cache_dir.len > 0);
        if (cache_dir.len > 0 and cache_dir.len < self.cache_dir_buf.len - 64) {
            @memcpy(self.cache_dir_buf[0..cache_dir.len], cache_dir);
            self.cache_dir_len = cache_dir.len;
            self.cache_dir_buf[cache_dir.len] = 0;
            const dir_z: [*:0]const u8 = @ptrCast(self.cache_dir_buf[0 .. cache_dir.len + 1].ptr);
            if (tiger.mkdir(dir_z, 0o755) == 0 or tiger.get_errno() == tiger.EEXIST) {
                self.disk_enabled = true;
                self.scan_disk_slots();
                self.bg = BgWriter.create_and_start(self);
            } else {
                tiger.print_stderr("[prefix-store] warning: mkdir({s}) failed (errno={d}); disk cache disabled\n", .{ cache_dir, tiger.get_errno() });
            }
        }
        if (self.enabled) {
            var n_disk: usize = 0;
            for (&self.slots) |*sl| {
                if (sl.used and sl.on_disk) n_disk += 1;
            }
            tiger.print_stdout(
                "[prefix-store] Enabled: up to {d} slots | RAM cap={d} MiB | disk={s} ({d} warm slots)\n",
                .{ max_slots, ram_budget_mb, if (self.disk_enabled) cache_dir else "off", n_disk },
            );
        }
    }

    pub fn deinit(self: *PrefixStore) void {
        if (self.bg) |bg| {
            bg.stop_and_destroy();
            self.bg = null;
        }
        for (&self.slots) |*sl| {
            if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
            if (sl.ram_buf) |rb| {
                rb.release();
            } else if (sl.ram_payload.len > 0) {
                tiger.free_host_slice(u8, sl.ram_payload);
            }
            sl.* = .{};
        }
        self.* = .{};
    }

    pub fn release_loaded(loaded: *LoadedSlot) void {
        if (loaded.owned_temp and loaded.payload.len > 0) {
            tiger.free_host_slice(u8, loaded.payload);
        }
        loaded.payload = &.{};
        loaded.owned_temp = false;
    }

    fn format_slot_path(self: *const PrefixStore, buf: []u8, slot_idx: usize, tmp: bool) [*:0]const u8 {
        const dir = self.cache_dir_buf[0..self.cache_dir_len];
        const s = if (tmp)
            std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/q4_{x:0>16}_slot_{d:0>2}.q4kv.tmp.{d}", .{ dir, self.fingerprint, slot_idx, tiger.getpid() }) catch unreachable
        else
            std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/q4_{x:0>16}_slot_{d:0>2}.q4kv", .{ dir, self.fingerprint, slot_idx }) catch unreachable;
        buf[s.len] = 0;
        return @ptrCast(buf[0 .. s.len + 1].ptr);
    }

    fn format_slot_path_gen(self: *const PrefixStore, buf: []u8, slot_idx: usize, gen: u64) [*:0]const u8 {
        const dir = self.cache_dir_buf[0..self.cache_dir_len];
        const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/q4_{x:0>16}_slot_{d:0>2}.q4kv.tmp.{d}.{d}", .{ dir, self.fingerprint, slot_idx, tiger.getpid(), gen }) catch unreachable;
        buf[s.len] = 0;
        return @ptrCast(buf[0 .. s.len + 1].ptr);
    }

    fn lock_bg(self: *PrefixStore) void {
        if (self.bg) |bg| _ = std.c.pthread_mutex_lock(&bg.mutex);
    }

    fn unlock_bg(self: *PrefixStore) void {
        if (self.bg) |bg| _ = std.c.pthread_mutex_unlock(&bg.mutex);
    }

    fn scan_disk_slots(self: *PrefixStore) void {
        var pbuf: [640]u8 = undefined;
        var idx: usize = 0;
        while (idx < max_slots) : (idx += 1) {
            const path_z = self.format_slot_path(&pbuf, idx, false);
            const fd = tiger.open(path_z, tiger.O_RDONLY);
            if (fd < 0) continue;
            defer _ = tiger.close(fd);

            var hdr: FileHeader = undefined;
            if (!tiger.read_fd_exact(fd, std.mem.asBytes(&hdr))) continue;
            if (!std.mem.eql(u8, &hdr.magic, &magic_bytes)) continue;
            if (hdr.version != format_version or hdr.fingerprint != self.fingerprint) continue;
            if (hdr.seq_pos == 0 or hdr.seq_pos > 1_048_576 or hdr.image_count > vision_mod.images_per_request_max or hdr.payload_bytes == 0) continue;
            const fsz = tiger.lseek(fd, 0, tiger.SEEK_END);
            const exp_sz = @sizeOf(FileHeader) + @as(u64, hdr.seq_pos) * @sizeOf(i32) + @as(u64, hdr.image_count) * @sizeOf(StoredImage) + hdr.payload_bytes;
            if (fsz <= 0 or @as(u64, @intCast(fsz)) != exp_sz) continue;
            if (tiger.lseek(fd, @intCast(@sizeOf(FileHeader)), tiger.SEEK_SET) != @as(i64, @intCast(@sizeOf(FileHeader)))) continue;

            const tok_buf = alloc_host_uninit(i32, hdr.seq_pos);
            if (!tiger.read_fd_exact(fd, std.mem.sliceAsBytes(tok_buf))) {
                tiger.free_host_slice(i32, tok_buf);
                continue;
            }
            if (hash_tokens(tok_buf) != hdr.tokens_hash) {
                tiger.free_host_slice(i32, tok_buf);
                continue;
            }
            var sl: Slot = .{
                .used = true,
                .slot_id = @intCast(idx),
                .seq_pos = hdr.seq_pos,
                .rope_pos = hdr.rope_pos,
                .mtp_pos = hdr.mtp_pos,
                .mtp_rope_pos = hdr.mtp_rope_pos,
                .ple_prev_ctx = .{ hdr.ple_prev0, hdr.ple_prev1 },
                .tokens_hash = hdr.tokens_hash,
                .payload_hash = hdr.payload_hash,
                .last_used_seq = 0,
                .last_used_epoch = hdr.last_used_epoch,
                .tokens = tok_buf,
                .image_count = hdr.image_count,
                .payload_bytes = @intCast(hdr.payload_bytes),
                .on_disk = true,
            };
            var ok_imgs = true;
            var k: usize = 0;
            while (k < hdr.image_count) : (k += 1) {
                var si: StoredImage = undefined;
                if (!tiger.read_fd_exact(fd, std.mem.asBytes(&si))) {
                    ok_imgs = false;
                    break;
                }
                sl.images[k] = .{ .start = si.start, .tokens = si.tokens, .mw = si.mw, .mh = si.mh, .hash = si.hash };
            }
            if (!ok_imgs) {
                tiger.free_host_slice(i32, tok_buf);
                continue;
            }
            self.slots[idx] = sl;
        }
    }

    pub fn has_exact_prefix(self: *const PrefixStore, tokens: []const i32, images: []const vision_mod.ImageRef) bool {
        if (!self.enabled or tokens.len == 0) return false;
        const th = hash_tokens(tokens);
        if (self.bg) |bg| _ = std.c.pthread_mutex_lock(&bg.mutex);
        defer if (self.bg) |bg| {
            _ = std.c.pthread_mutex_unlock(&bg.mutex);
        };
        for (&self.slots) |*sl| {
            if (!sl.used or sl.seq_pos != tokens.len or sl.tokens_hash != th) continue;
            if (std.mem.eql(u8, std.mem.sliceAsBytes(sl.tokens), std.mem.sliceAsBytes(tokens)) and
                images_match_prefix(sl.images[0..sl.image_count], images, sl.seq_pos))
            {
                return true;
            }
        }
        return false;
    }

    pub fn find_best_prefix(
        self: *PrefixStore,
        prompt_tokens: []const i32,
        images: []const vision_mod.ImageRef,
    ) ?LoadedSlot {
        if (!self.enabled or prompt_tokens.len <= 1) return null;
        var best_idx: ?usize = null;
        var best_len: u32 = 0;

        self.lock_bg();
        for (&self.slots, 0..) |*sl, idx| {
            if (!sl.used) continue;
            if (sl.seq_pos == 0 or sl.seq_pos >= prompt_tokens.len) continue;
            if (sl.seq_pos <= best_len) continue;
            if (sl.ram_payload.len == 0 and !sl.on_disk and !sl.disk_pending) continue;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(sl.tokens), std.mem.sliceAsBytes(prompt_tokens[0..sl.seq_pos]))) continue;
            if (!images_match_prefix(sl.images[0..sl.image_count], images, sl.seq_pos)) continue;
            best_len = sl.seq_pos;
            best_idx = idx;
        }

        const idx = best_idx orelse {
            self.unlock_bg();
            return null;
        };
        const sl = &self.slots[idx];
        self.use_counter += 1;
        sl.last_used_seq = self.use_counter;
        sl.last_used_epoch = tiger.epoch_seconds();

        if (sl.ram_payload.len > 0) {
            const res: LoadedSlot = .{
                .slot_idx = idx,
                .seq_pos = sl.seq_pos,
                .rope_pos = sl.rope_pos,
                .mtp_pos = sl.mtp_pos,
                .mtp_rope_pos = sl.mtp_rope_pos,
                .ple_prev_ctx = sl.ple_prev_ctx,
                .image_count = sl.image_count,
                .images = sl.images,
                .payload = sl.ram_payload,
                .owned_temp = false,
                .from_disk = false,
            };
            self.unlock_bg();
            return res;
        }

        // Wait if an async disk write for this slot is still in flight
        if (self.bg) |bg| {
            while (sl.disk_pending) {
                _ = std.c.pthread_cond_wait(&bg.done_cond, &bg.mutex);
            }
        }
        const can_load_disk = self.disk_enabled and sl.used and sl.on_disk;
        const expected_payload_hash = sl.payload_hash;
        const payload_bytes = sl.payload_bytes;
        const seq_pos = sl.seq_pos;
        const image_count = sl.image_count;
        self.unlock_bg();

        // Load payload from disk!
        if (!can_load_disk) return null;
        var pbuf_path: [640]u8 = undefined;
        const path_z = self.format_slot_path(&pbuf_path, idx, false);
        const fd = tiger.open(path_z, tiger.O_RDONLY);
        if (fd < 0) return null;
        defer _ = tiger.close(fd);

        const payload_off: i64 = @intCast(@sizeOf(FileHeader) + @as(usize, seq_pos) * @sizeOf(i32) + image_count * @sizeOf(StoredImage));
        if (tiger.lseek(fd, payload_off, tiger.SEEK_SET) != payload_off) return null;
        const buf = alloc_host_uninit(u8, payload_bytes);
        if (!tiger.read_fd_exact(fd, buf) or compute_payload_hash(buf) != expected_payload_hash) {
            tiger.free_host_slice(u8, buf);
            return null;
        }

        // Promote into RAM if within budget
        if (self.ram_budget_bytes >= payload_bytes) {
            self.evict_ram_for(payload_bytes, idx);
            const pbuf = PayloadBuf.create(buf);
            sl.ram_buf = pbuf;
            sl.ram_payload = pbuf.data;
            self.ram_used_bytes += payload_bytes;
            return .{
                .slot_idx = idx,
                .seq_pos = sl.seq_pos,
                .rope_pos = sl.rope_pos,
                .mtp_pos = sl.mtp_pos,
                .mtp_rope_pos = sl.mtp_rope_pos,
                .ple_prev_ctx = sl.ple_prev_ctx,
                .image_count = sl.image_count,
                .images = sl.images,
                .payload = sl.ram_payload,
                .owned_temp = false,
                .from_disk = true,
            };
        }
        return .{
            .slot_idx = idx,
            .seq_pos = sl.seq_pos,
            .rope_pos = sl.rope_pos,
            .mtp_pos = sl.mtp_pos,
            .mtp_rope_pos = sl.mtp_rope_pos,
            .ple_prev_ctx = sl.ple_prev_ctx,
            .image_count = sl.image_count,
            .images = sl.images,
            .payload = buf,
            .owned_temp = true,
            .from_disk = true,
        };
    }

    pub fn save_slot(
        self: *PrefixStore,
        tokens: []const i32,
        images: []const vision_mod.SessionImage,
        rope_pos: u32,
        mtp_pos: u32,
        mtp_rope_pos: u32,
        ple_prev_ctx: [2]i32,
        payload_owned: []u8, // caller allocates with alloc_host_uninit/zeroed; PrefixStore takes ownership!
    ) void {
        if (!self.enabled or tokens.len == 0 or payload_owned.len == 0) {
            if (payload_owned.len > 0) tiger.free_host_slice(u8, payload_owned);
            return;
        }
        const th = hash_tokens(tokens);

        // Deduplicate: if exact same (tokens, images) already exists, update timestamp & drop duplicate
        for (&self.slots) |*sl| {
            if (!sl.used or sl.seq_pos != tokens.len or sl.tokens_hash != th) continue;
            if (std.mem.eql(u8, std.mem.sliceAsBytes(sl.tokens), std.mem.sliceAsBytes(tokens)) and
                session_images_equal(sl.images[0..sl.image_count], images))
            {
                self.use_counter += 1;
                sl.last_used_seq = self.use_counter;
                sl.last_used_epoch = tiger.epoch_seconds();
                tiger.free_host_slice(u8, payload_owned);
                return;
            }
        }

        // Choose empty slot or LRU victim
        var dst_idx: usize = 0;
        var found_empty = false;
        self.lock_bg();
        for (&self.slots, 0..) |*sl, idx| {
            if (!sl.used) {
                dst_idx = idx;
                found_empty = true;
                break;
            }
        }
        if (!found_empty) {
            var oldest_seq: u64 = std.math.maxInt(u64);
            for (&self.slots, 0..) |*sl, idx| {
                if (sl.last_used_seq < oldest_seq) {
                    oldest_seq = sl.last_used_seq;
                    dst_idx = idx;
                }
            }
            self.clear_slot_locked(dst_idx);
        }

        const sl = &self.slots[dst_idx];
        const next_gen = sl.gen + 1;
        self.use_counter += 1;
        const tok_copy = alloc_host_uninit(i32, tokens.len);
        @memcpy(tok_copy, tokens);
        const now_epoch = tiger.epoch_seconds();

        sl.* = .{
            .used = true,
            .slot_id = @intCast(dst_idx),
            .gen = next_gen,
            .seq_pos = @intCast(tokens.len),
            .rope_pos = rope_pos,
            .mtp_pos = mtp_pos,
            .mtp_rope_pos = mtp_rope_pos,
            .ple_prev_ctx = ple_prev_ctx,
            .tokens_hash = th,
            .payload_hash = 0,
            .last_used_seq = self.use_counter,
            .last_used_epoch = now_epoch,
            .tokens = tok_copy,
            .image_count = images.len,
            .payload_bytes = payload_owned.len,
            .on_disk = false,
            .disk_pending = false,
        };
        for (images, 0..) |img, k| sl.images[k] = img;

        const pbuf = PayloadBuf.create(payload_owned);
        const fit_ram = (self.ram_budget_bytes >= payload_owned.len);
        if (fit_ram) {
            self.evict_ram_for_locked(payload_owned.len, dst_idx);
            sl.ram_buf = pbuf;
            sl.ram_payload = pbuf.data;
            self.ram_used_bytes += payload_owned.len;
        }

        if (self.disk_enabled and self.bg != null) {
            const bg = self.bg.?;
            while (bg.count == BgWriter.queue_cap) {
                _ = std.c.pthread_cond_wait(&bg.done_cond, &bg.mutex);
            }
            const job_toks = alloc_host_uninit(i32, tokens.len);
            @memcpy(job_toks, tokens);
            if (fit_ram) pbuf.retain();
            var job: DiskWriteJob = .{
                .slot_idx = dst_idx,
                .slot_gen = next_gen,
                .seq_pos = @intCast(tokens.len),
                .rope_pos = rope_pos,
                .mtp_pos = mtp_pos,
                .mtp_rope_pos = mtp_rope_pos,
                .ple_prev_ctx = ple_prev_ctx,
                .tokens_hash = th,
                .last_used_epoch = now_epoch,
                .image_count = images.len,
                .tokens = job_toks,
                .pbuf = pbuf,
            };
            for (images, 0..) |img, k| job.images[k] = img;
            sl.disk_pending = true;
            bg.queue[bg.tail] = job;
            bg.tail = (bg.tail + 1) % BgWriter.queue_cap;
            bg.count += 1;
            _ = std.c.pthread_cond_signal(&bg.work_cond);
        } else if (!fit_ram) {
            pbuf.release();
            self.clear_slot_locked(dst_idx);
        }
        self.unlock_bg();
    }

    fn clear_slot_locked(self: *PrefixStore, idx: usize) void {
        const sl = &self.slots[idx];
        const next_gen = sl.gen + 1;
        if (sl.ram_buf) |rb| {
            self.ram_used_bytes -|= sl.ram_payload.len;
            rb.release();
        } else if (sl.ram_payload.len > 0) {
            self.ram_used_bytes -|= sl.ram_payload.len;
            tiger.free_host_slice(u8, sl.ram_payload);
        }
        if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
        if (sl.on_disk and self.disk_enabled) {
            var pbuf: [640]u8 = undefined;
            _ = tiger.unlink(self.format_slot_path(&pbuf, idx, false));
        }
        sl.* = .{ .gen = next_gen };
    }

    fn evict_ram_for(self: *PrefixStore, need_bytes: usize, keep_idx: usize) void {
        self.lock_bg();
        self.evict_ram_for_locked(need_bytes, keep_idx);
        self.unlock_bg();
    }

    fn evict_ram_for_locked(self: *PrefixStore, need_bytes: usize, keep_idx: usize) void {
        while (self.ram_used_bytes + need_bytes > self.ram_budget_bytes) {
            var victim: ?usize = null;
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.slots, 0..) |*sl, idx| {
                if (idx == keep_idx or !sl.used or sl.ram_payload.len == 0) continue;
                if (sl.last_used_seq < oldest) {
                    oldest = sl.last_used_seq;
                    victim = idx;
                }
            }
            const v = victim orelse break;
            const sl = &self.slots[v];
            self.ram_used_bytes -|= sl.ram_payload.len;
            if (sl.ram_buf) |rb| {
                rb.release();
                sl.ram_buf = null;
            } else {
                tiger.free_host_slice(u8, sl.ram_payload);
            }
            sl.ram_payload = &.{};
            if (!sl.on_disk and !sl.disk_pending) {
                if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
                const next_gen = sl.gen + 1;
                sl.* = .{ .gen = next_gen };
            }
        }
    }

    fn write_tmp_disk(self: *const PrefixStore, tmp_z: [*:0]const u8, job: *const DiskWriteJob, payload_hash: u64) bool {
        const fd = tiger.open(tmp_z, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
        if (fd < 0) return false;

        const hdr: FileHeader = .{
            .fingerprint = self.fingerprint,
            .seq_pos = job.seq_pos,
            .rope_pos = job.rope_pos,
            .mtp_pos = job.mtp_pos,
            .mtp_rope_pos = job.mtp_rope_pos,
            .ple_prev0 = job.ple_prev_ctx[0],
            .ple_prev1 = job.ple_prev_ctx[1],
            .image_count = @intCast(job.image_count),
            .payload_bytes = job.pbuf.data.len,
            .tokens_hash = job.tokens_hash,
            .payload_hash = payload_hash,
            .last_used_epoch = job.last_used_epoch,
        };
        var ok = tiger.write_fd_exact(fd, std.mem.asBytes(&hdr)) and
            tiger.write_fd_exact(fd, std.mem.sliceAsBytes(job.tokens));
        var k: usize = 0;
        while (ok and k < job.image_count) : (k += 1) {
            const img = job.images[k];
            const si: StoredImage = .{ .start = img.start, .tokens = img.tokens, .mw = img.mw, .mh = img.mh, .hash = img.hash };
            if (!tiger.write_fd_exact(fd, std.mem.asBytes(&si))) ok = false;
        }
        if (ok and !tiger.write_fd_exact(fd, job.pbuf.data)) ok = false;
        _ = tiger.close(fd);
        return ok;
    }
};

pub fn hash_tokens(tokens: []const i32) u64 {
    const h = std.hash.Wyhash.hash(0x5134_544f_4b53_0001, std.mem.sliceAsBytes(tokens));
    return if (h == 0) 1 else h;
}

pub fn compute_payload_hash(payload: []const u8) u64 {
    const h = std.hash.Wyhash.hash(0x5134_5041_594c_0001, payload);
    return if (h == 0) 1 else h;
}

fn images_match_prefix(
    stored: []const vision_mod.SessionImage,
    req_imgs: []const vision_mod.ImageRef,
    prefix_len: u32,
) bool {
    var cnt: usize = 0;
    for (req_imgs) |img| {
        if (img.start < prefix_len) {
            if (img.start + img.tokens > prefix_len) return false;
            if (cnt >= stored.len) return false;
            const ci = stored[cnt];
            if (ci.start != img.start or ci.tokens != img.tokens or ci.mw != img.mw or ci.mh != img.mh or ci.hash != img.hash) {
                return false;
            }
            cnt += 1;
        }
    }
    return cnt == stored.len;
}

fn session_images_equal(a: []const vision_mod.SessionImage, b: []const vision_mod.SessionImage) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.start != y.start or x.tokens != y.tokens or x.mw != y.mw or x.mh != y.mh or x.hash != y.hash) return false;
    }
    return true;
}
