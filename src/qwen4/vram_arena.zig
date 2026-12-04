// TigerStyle single-allocation VRAM bump arena for squid-qwen4.
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("../tiger.zig");

pub const VRAMArena = struct {
    base_ptr: ?[*]u8 = null,
    capacity_bytes: u64 = 0,
    offset_bytes: u64 = 0,
    allocation_count: u32 = 0,

    pub fn init(capacity_bytes: u64) VRAMArena {
        tiger.assert(capacity_bytes > 0);
        const aligned_capacity: u64 = tiger.align_up_u64(capacity_bytes, constants.vram_alignment_bytes);
        var raw_ptr: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_malloc(&raw_ptr, @intCast(aligned_capacity)));
        tiger.assert(raw_ptr != null);
        return .{
            .base_ptr = @ptrCast(raw_ptr.?),
            .capacity_bytes = aligned_capacity,
            .offset_bytes = 0,
            .allocation_count = 0,
        };
    }

    pub fn deinit(self: *VRAMArena) void {
        if (self.base_ptr) |base| {
            tiger.assert_cuda(cuda.q4_cuda_free(@ptrCast(base)));
        }
        self.* = .{};
    }

    pub fn alloc_raw(self: *VRAMArena, bytes: u64) *anyopaque {
        tiger.assert(self.base_ptr != null);
        tiger.assert(bytes > 0);
        const aligned_bytes: u64 = tiger.align_up_u64(bytes, constants.vram_alignment_bytes);
        tiger.assert(aligned_bytes <= self.capacity_bytes - self.offset_bytes);
        const ptr: [*]u8 = self.base_ptr.? + @as(usize, @intCast(self.offset_bytes));
        self.offset_bytes += aligned_bytes;
        self.allocation_count += 1;
        return @ptrCast(ptr);
    }

    pub fn alloc_many(self: *VRAMArena, comptime T: type, count: u64) [*]T {
        tiger.assert(count > 0);
        return @ptrCast(@alignCast(self.alloc_raw(count * @sizeOf(T))));
    }

    pub fn alloc_one(self: *VRAMArena, comptime T: type) *T {
        return @ptrCast(@alignCast(self.alloc_raw(@sizeOf(T))));
    }

    pub fn assert_exact_fill(self: *const VRAMArena) void {
        tiger.assert(self.base_ptr != null);
        tiger.assert(self.offset_bytes == self.capacity_bytes);
    }
};
