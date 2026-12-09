// TigerStyle POSIX mmap + O_DIRECT Safetensors loader for packed qwen4-model.safetensors.
const std = @import("std");
const tiger = @import("../tiger.zig");
const cuda = @import("cuda.zig");

pub const tensor_count_max: u32 = 4096;
pub const hash_slot_count: u32 = 8192;
pub const header_bytes_max: u64 = 16 * 1024 * 1024;

pub const DType = enum(u8) {
    unknown = 0,
    bf16,
    f16,
    f32,
    f64,
    u8,
    i8,
    i16,
    i32,
    i64,
    f8_e4m3,
    f8_e5m2,
};

pub const TensorInfo = struct {
    name_offset: u32 = 0,
    name_length: u16 = 0,
    dtype: DType = .unknown,
    data_offset: u64 = 0,
    byte_length: u64 = 0,
};

pub const SafetensorsFile = struct {
    file_descriptor: i32 = -1,
    direct_fd: i32 = -1,
    bounce: ?[*]u8 = null,
    mapped_ptr: ?[*]const u8 = null,
    file_bytes: u64 = 0,
    data_base_offset: u64 = 0,
    header_bytes: u64 = 0,
    tensor_count: u32 = 0,
    tensors: [tensor_count_max]TensorInfo = @splat(.{}),
    hash_table: [hash_slot_count]u16 = @splat(empty_slot),

    const empty_slot: u16 = 0xffff;
    const bounce_bytes: usize = 64 * 1024 * 1024;
    const dio_align: u64 = 4096;
    const chunk_bytes_max: u64 = bounce_bytes - 2 * dio_align;

    pub fn open_file(self: *SafetensorsFile, path_z: [*:0]const u8) bool {
        tiger.assert(self.mapped_ptr == null);
        const fd: i32 = tiger.open(path_z, tiger.O_RDONLY);
        if (fd < 0) return false;

        const size_i64: i64 = tiger.lseek(fd, 0, tiger.SEEK_END);
        if (size_i64 <= 8) {
            _ = tiger.close(fd);
            return false;
        }
        const file_bytes: u64 = @intCast(size_i64);
        const mapped_raw: *anyopaque = tiger.mmap(null, @intCast(file_bytes), tiger.PROT_READ, tiger.MAP_PRIVATE, fd, 0);
        if (@intFromPtr(mapped_raw) == tiger.MAP_FAILED_ADDR) {
            _ = tiger.close(fd);
            return false;
        }

        const base: [*]const u8 = @ptrCast(mapped_raw);
        const header_len: u64 = std.mem.readInt(u64, base[0..8], .little);
        tiger.assert(header_len > 0 and header_len <= header_bytes_max and 8 + header_len <= file_bytes);

        self.file_descriptor = fd;
        self.mapped_ptr = base;
        self.file_bytes = file_bytes;
        self.header_bytes = header_len;
        self.data_base_offset = 8 + header_len;
        self.tensor_count = 0;
        @memset(&self.hash_table, empty_slot);

        self.parse_header(base[8 .. 8 + @as(usize, @intCast(header_len))]);
        tiger.assert(self.tensor_count > 0);

        if (file_bytes > 256 * 1024 * 1024) {
            const dfd: i32 = tiger.open(path_z, tiger.O_RDONLY | tiger.O_DIRECT);
            if (dfd >= 0) {
                var b: ?*anyopaque = null;
                if (cuda.q4_cuda_malloc_host_pinned(&b, bounce_bytes, 0) == 0 and b != null) {
                    self.direct_fd = dfd;
                    self.bounce = @ptrCast(b.?);
                } else {
                    _ = tiger.close(dfd);
                }
            }
        }
        return true;
    }

    pub fn close_file(self: *SafetensorsFile) void {
        if (self.bounce) |b| {
            _ = cuda.q4_cuda_free_host(@ptrCast(b));
            self.bounce = null;
        }
        if (self.direct_fd >= 0) {
            _ = tiger.close(self.direct_fd);
            self.direct_fd = -1;
        }
        if (self.mapped_ptr) |p| {
            _ = tiger.munmap(@ptrCast(@constCast(p)), @intCast(self.file_bytes));
            self.mapped_ptr = null;
        }
        if (self.file_descriptor >= 0) {
            _ = tiger.close(self.file_descriptor);
            self.file_descriptor = -1;
        }
        self.tensor_count = 0;
    }

    fn read_chunk(self: *const SafetensorsFile, file_off: u64, n: u64) []const u8 {
        tiger.assert(n > 0 and n <= chunk_bytes_max);
        const a0: u64 = file_off & ~(dio_align - 1);
        const end: u64 = file_off + n;
        const a1: u64 = tiger.align_up_u64(end, dio_align);
        const span: usize = @intCast(a1 - a0);
        const buf: [*]u8 = self.bounce.?;
        var got: usize = 0;
        while (got < span) {
            const r: isize = tiger.pread(self.direct_fd, buf + got, span - got, @intCast(a0 + got));
            if (r < 0) {
                if (tiger.get_errno() == tiger.EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += @intCast(r);
        }
        tiger.assert(a0 + got >= end);
        const skip: usize = @intCast(file_off - a0);
        return buf[skip .. skip + @as(usize, @intCast(n))];
    }

    pub fn data_slice(self: *const SafetensorsFile, info: *const TensorInfo) []const u8 {
        const base = self.mapped_ptr.?;
        const off: usize = @intCast(self.data_base_offset + info.data_offset);
        return base[off .. off + @as(usize, @intCast(info.byte_length))];
    }

    pub fn header_hash(self: *const SafetensorsFile) u64 {
        const hdr = self.mapped_ptr.?[8 .. 8 + @as(usize, @intCast(self.header_bytes))];
        return tiger.hash_bytes_u64(hdr);
    }

    pub const HostCopyJob = struct {
        file_off: u64,
        dst: [*]u8,
        len: u64,
    };

    const ParallelCtx = struct {
        fd: i32,
        mapped: ?[*]const u8,
        chunks: []const HostCopyJob,
        next_idx: std.atomic.Value(usize),
    };

    fn parallel_worker(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
        const ctx: *ParallelCtx = @ptrCast(@alignCast(arg.?));
        const sub_max: usize = 8 * 1024 * 1024;
        const buf_cap: usize = sub_max + 2 * dio_align;
        var raw_buf: ?*anyopaque = null;
        if (ctx.fd >= 0) {
            tiger.assert(tiger.posix_memalign(&raw_buf, dio_align, buf_cap) == 0 and raw_buf != null);
        }
        defer if (raw_buf) |p| tiger.free(p);
        const buf: ?[*]u8 = if (raw_buf) |p| @ptrCast(p) else null;

        while (true) {
            const idx = ctx.next_idx.fetchAdd(1, .monotonic);
            if (idx >= ctx.chunks.len) break;
            const c = ctx.chunks[idx];
            if (ctx.fd < 0 or buf == null) {
                const src = ctx.mapped.?[@intCast(c.file_off)..][0..@intCast(c.len)];
                @memcpy(c.dst[0..@intCast(c.len)], src);
                continue;
            }
            // Zero-copy O_DIRECT fast path when file offset, destination pointer, and length are 4K-aligned.
            const direct_dst: bool = ((c.file_off & (dio_align - 1)) == 0) and
                ((@intFromPtr(c.dst) & (dio_align - 1)) == 0) and
                ((c.len & (dio_align - 1)) == 0);
            if (direct_dst) {
                const span: usize = @intCast(c.len);
                var got: usize = 0;
                while (got < span) {
                    const r: isize = tiger.pread(ctx.fd, c.dst + got, span - got, @intCast(c.file_off + got));
                    if (r < 0) {
                        if (tiger.get_errno() == tiger.EINTR) continue;
                        break;
                    }
                    if (r == 0) break;
                    got += @intCast(r);
                }
                tiger.assert(got == span);
                continue;
            }
            const a0: u64 = c.file_off & ~(dio_align - 1);
            const end: u64 = c.file_off + c.len;
            const a1: u64 = tiger.align_up_u64(end, dio_align);
            const span: usize = @intCast(a1 - a0);
            var got: usize = 0;
            while (got < span) {
                const r: isize = tiger.pread(ctx.fd, buf.? + got, span - got, @intCast(a0 + got));
                if (r < 0) {
                    if (tiger.get_errno() == tiger.EINTR) continue;
                    break;
                }
                if (r == 0) break;
                got += @intCast(r);
            }
            tiger.assert(a0 + got >= end);
            const skip: usize = @intCast(c.file_off - a0);
            @memcpy(c.dst[0..@intCast(c.len)], buf.?[skip .. skip + @as(usize, @intCast(c.len))]);
        }
        return null;
    }

    pub fn copy_jobs_to_host_parallel(self: *const SafetensorsFile, jobs: []const HostCopyJob) void {
        if (jobs.len == 0) return;
        const sub_max: u64 = 8 * 1024 * 1024;
        var total_chunks: usize = 0;
        for (jobs) |j| {
            if (j.len == 0) continue;
            total_chunks += @intCast((j.len + sub_max - 1) / sub_max);
        }
        if (total_chunks == 0) return;

        const chunks = tiger.alloc_host_zeroed(HostCopyJob, total_chunks);
        defer tiger.free_host_slice(HostCopyJob, chunks);

        var k: usize = 0;
        for (jobs) |j| {
            var off: u64 = 0;
            while (off < j.len) {
                const n = @min(j.len - off, sub_max);
                chunks[k] = .{
                    .file_off = j.file_off + off,
                    .dst = j.dst + @as(usize, @intCast(off)),
                    .len = n,
                };
                k += 1;
                off += n;
            }
        }
        std.sort.pdq(HostCopyJob, chunks[0..k], {}, struct {
            fn lt(_: void, a: HostCopyJob, b: HostCopyJob) bool {
                return a.file_off < b.file_off;
            }
        }.lt);

        var ctx: ParallelCtx = .{
            .fd = self.direct_fd,
            .mapped = self.mapped_ptr,
            .chunks = chunks[0..k],
            .next_idx = std.atomic.Value(usize).init(0),
        };

        const n_threads: usize = @min(4, k);
        var threads: [4]usize = @splat(0);
        var t: usize = 0;
        while (t + 1 < n_threads) : (t += 1) {
            tiger.assert(tiger.pthread_create(&threads[t], null, parallel_worker, @ptrCast(&ctx)) == 0);
        }
        _ = parallel_worker(@ptrCast(&ctx));
        t = 0;
        while (t + 1 < n_threads) : (t += 1) {
            _ = tiger.pthread_join(threads[t], null);
        }
    }

    pub fn copy_to_host(self: *const SafetensorsFile, info: *const TensorInfo, dst: [*]u8, len: u64) void {
        tiger.assert(len <= info.byte_length);
        if (self.bounce == null) {
            @memcpy(dst[0..@intCast(len)], self.data_slice(info)[0..@intCast(len)]);
            return;
        }
        const start: u64 = self.data_base_offset + info.data_offset;
        var done: u64 = 0;
        while (done < len) {
            const n: u64 = @min(len - done, chunk_bytes_max);
            const src = self.read_chunk(start + done, n);
            @memcpy(dst[@intCast(done)..][0..@intCast(n)], src);
            done += n;
        }
    }

    pub fn copy_to_device(self: *const SafetensorsFile, info: *const TensorInfo, dst_dev: *anyopaque, len: u64) void {
        tiger.assert(len <= info.byte_length);
        if (self.bounce == null) {
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(dst_dev, @ptrCast(self.data_slice(info).ptr), @intCast(len)));
            return;
        }
        const start: u64 = self.data_base_offset + info.data_offset;
        const dst_u8: [*]u8 = @ptrCast(dst_dev);
        var done: u64 = 0;
        while (done < len) {
            const n: u64 = @min(len - done, chunk_bytes_max);
            const src = self.read_chunk(start + done, n);
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(dst_u8 + @as(usize, @intCast(done))), @ptrCast(src.ptr), @intCast(n)));
            done += n;
        }
    }

    pub fn lookup_optional(self: *const SafetensorsFile, name: []const u8) ?*const TensorInfo {
        const hdr = self.mapped_ptr.?[8 .. 8 + @as(usize, @intCast(self.header_bytes))];
        const h: u64 = tiger.hash_bytes_u64(name);
        var slot: usize = @intCast(h & (hash_slot_count - 1));
        var probes: usize = 0;
        while (probes < hash_slot_count) : (probes += 1) {
            const idx = self.hash_table[slot];
            if (idx == empty_slot) return null;
            const info = &self.tensors[idx];
            if (info.name_length == name.len) {
                const tname = hdr[info.name_offset .. info.name_offset + info.name_length];
                if (std.mem.eql(u8, tname, name)) return info;
            }
            slot = (slot + 1) & (hash_slot_count - 1);
        }
        return null;
    }

    pub fn lookup(self: *const SafetensorsFile, name: []const u8) *const TensorInfo {
        return self.lookup_optional(name) orelse {
            tiger.print_stderr("[safetensors] Missing required tensor: {s}\n", .{name});
            @panic("Missing safetensors tensor");
        };
    }

    fn insert_tensor(self: *SafetensorsFile, hdr: []const u8, info: TensorInfo) void {
        tiger.assert(self.tensor_count < tensor_count_max);
        const idx: u16 = @intCast(self.tensor_count);
        self.tensors[idx] = info;
        self.tensor_count += 1;
        const name = hdr[info.name_offset .. info.name_offset + info.name_length];
        var slot: usize = @intCast(tiger.hash_bytes_u64(name) & (hash_slot_count - 1));
        while (self.hash_table[slot] != empty_slot) {
            slot = (slot + 1) & (hash_slot_count - 1);
        }
        self.hash_table[slot] = idx;
    }

    fn parse_header(self: *SafetensorsFile, hdr: []const u8) void {
        var pos: usize = 0;
        skip_ws(hdr, &pos);
        tiger.assert(pos < hdr.len and hdr[pos] == '{');
        pos += 1;
        while (pos < hdr.len) {
            skip_ws(hdr, &pos);
            if (pos >= hdr.len or hdr[pos] == '}') break;
            if (hdr[pos] == ',') {
                pos += 1;
                continue;
            }
            const key = parse_string(hdr, &pos);
            skip_ws(hdr, &pos);
            tiger.assert(pos < hdr.len and hdr[pos] == ':');
            pos += 1;
            skip_ws(hdr, &pos);
            if (std.mem.eql(u8, hdr[key.off .. key.off + key.len], "__metadata__")) {
                skip_value(hdr, &pos);
                continue;
            }
            tiger.assert(pos < hdr.len and hdr[pos] == '{');
            pos += 1;
            var dtype: DType = .unknown;
            var off0: u64 = 0;
            var off1: u64 = 0;
            while (pos < hdr.len) {
                skip_ws(hdr, &pos);
                tiger.assert(pos < hdr.len);
                if (hdr[pos] == '}') {
                    pos += 1;
                    break;
                }
                if (hdr[pos] == ',') {
                    pos += 1;
                    continue;
                }
                const fkey = parse_string(hdr, &pos);
                const fname = hdr[fkey.off .. fkey.off + fkey.len];
                skip_ws(hdr, &pos);
                tiger.assert(pos < hdr.len and hdr[pos] == ':');
                pos += 1;
                skip_ws(hdr, &pos);
                tiger.assert(pos < hdr.len);
                if (std.mem.eql(u8, fname, "dtype")) {
                    const ds = parse_string(hdr, &pos);
                    dtype = parse_dtype(hdr[ds.off .. ds.off + ds.len]);
                } else if (std.mem.eql(u8, fname, "data_offsets")) {
                    tiger.assert(pos < hdr.len and hdr[pos] == '[');
                    pos += 1;
                    skip_ws(hdr, &pos);
                    off0 = parse_u64(hdr, &pos);
                    skip_ws(hdr, &pos);
                    tiger.assert(pos < hdr.len and hdr[pos] == ',');
                    pos += 1;
                    skip_ws(hdr, &pos);
                    off1 = parse_u64(hdr, &pos);
                    skip_ws(hdr, &pos);
                    tiger.assert(pos < hdr.len and hdr[pos] == ']');
                    pos += 1;
                    tiger.assert(off1 >= off0);
                    tiger.assert(self.data_base_offset + off1 <= self.file_bytes);
                } else {
                    skip_value(hdr, &pos);
                }
            }
            self.insert_tensor(hdr, .{
                .name_offset = @intCast(key.off),
                .name_length = @intCast(key.len),
                .dtype = dtype,
                .data_offset = off0,
                .byte_length = off1 - off0,
            });
        }
    }

    const StrSpan = struct { off: usize, len: usize };

    fn skip_ws(s: []const u8, pos: *usize) void {
        while (pos.* < s.len) {
            const c = s[pos.*];
            if (c == ' ' or c == '\t' or c == '\n' or c == '\r') pos.* += 1 else break;
        }
    }

    fn parse_string(s: []const u8, pos: *usize) StrSpan {
        tiger.assert(pos.* < s.len and s[pos.*] == '"');
        pos.* += 1;
        const start = pos.*;
        while (pos.* < s.len) {
            if (s[pos.*] == '\\') {
                pos.* += 2;
                continue;
            }
            if (s[pos.*] == '"') {
                const len = pos.* - start;
                pos.* += 1;
                return .{ .off = start, .len = len };
            }
            pos.* += 1;
        }
        @panic("Unterminated JSON string in safetensors header");
    }

    fn parse_u64(s: []const u8, pos: *usize) u64 {
        var v: u64 = 0;
        while (pos.* < s.len and s[pos.*] >= '0' and s[pos.*] <= '9') {
            v = v * 10 + (s[pos.*] - '0');
            pos.* += 1;
        }
        return v;
    }

    fn skip_value(s: []const u8, pos: *usize) void {
        skip_ws(s, pos);
        if (pos.* >= s.len) return;
        const c = s[pos.*];
        if (c == '"') {
            _ = parse_string(s, pos);
            return;
        }
        if (c == '{' or c == '[') {
            var depth: i32 = 0;
            while (pos.* < s.len) {
                const ch = s[pos.*];
                if (ch == '"') {
                    _ = parse_string(s, pos);
                    continue;
                }
                if (ch == '{' or ch == '[') depth += 1 else if (ch == '}' or ch == ']') {
                    depth -= 1;
                    pos.* += 1;
                    if (depth == 0) return;
                    continue;
                }
                pos.* += 1;
            }
            return;
        }
        while (pos.* < s.len) {
            const ch = s[pos.*];
            if (ch == ',' or ch == '}' or ch == ']' or ch == ' ' or ch == '\n' or ch == '\r' or ch == '\t') break;
            pos.* += 1;
        }
    }

    fn parse_dtype(s: []const u8) DType {
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .f8_e5m2;
        return .unknown;
    }
};
