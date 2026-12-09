// Two-pass TigerStyle ModelWeights loader for Qwen4-35B-A3B.
//
// Pass 0: Computes exact fixed VRAM (dense GDN/QSA/HC/PLE/router/shared/lm_head/MTP) + runtime reserve,
//         decides how many of the 40 MoE layers fit directly in VRAM (10-12 layers on 8 GB RTX 4060!),
//         and places the rest in ONE contiguous 2 MiB THP mapped pinned host buffer for AVX-512 VNNI CPU MoE.
// Pass 1: Computes exact 256-byte-aligned VRAM arena size.
// Pass 2: Allocates ONE contiguous VRAMArena, packs/uploads every tensor, asserts exact fill,
//         registers host expert layers with cpu_moe_qwen4, and opens flat NVMe qwen4-ple.fp8.
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("../tiger.zig");
const vram_arena = @import("vram_arena.zig");

const dense_cache_magic: [8]u8 = "Q4WTC001".*;
const dense_cache_version: u32 = 1;
const dense_cache_header_page: usize = 4096;
const dense_cache_max_scales: usize = (dense_cache_header_page - 128) / @sizeOf(f32); // 992

const DenseCacheHeader = extern struct {
    magic: [8]u8 = dense_cache_magic,
    version: u32 = dense_cache_version,
    quant_mode: u32 = 0,
    embed_on_host: u32 = 0,
    has_mtp: u32 = 0,
    host_layer_mask: u64 = 0,
    sf_file_bytes: u64 = 0,
    sf_header_hash: u64 = 0,
    arena_bytes: u64 = 0,
    scale_count: u32 = 0,
    reserved: [68]u8 = @splat(0),
};

comptime {
    if (@sizeOf(DenseCacheHeader) != 128) {
        @compileError("DenseCacheHeader must be exactly 128 bytes");
    }
}

const ScaleTracker = struct {
    replay: bool = false,
    count: u32 = 0,
    expected: u32 = 0,
    values: [dense_cache_max_scales]f32 = @splat(1.0),

    fn record(self: *ScaleTracker, s: f32) void {
        tiger.assert(!self.replay);
        tiger.assert(self.count < dense_cache_max_scales);
        self.values[self.count] = s;
        self.count += 1;
    }

    fn next(self: *ScaleTracker) f32 {
        tiger.assert(self.replay);
        tiger.assert(self.count < self.expected);
        const v = self.values[self.count];
        self.count += 1;
        return v;
    }
};

const HostJobList = struct {
    items: [constants.layer_count * 6 + 4]safetensors.SafetensorsFile.HostCopyJob = undefined,
    len: usize = 0,

    fn add(self: *HostJobList, sf: *const safetensors.SafetensorsFile, info: *const safetensors.TensorInfo, dst: [*]u8, bytes: u64) void {
        tiger.assert(bytes <= info.byte_length);
        tiger.assert(self.len < self.items.len);
        self.items[self.len] = .{
            .file_off = sf.data_base_offset + info.data_offset,
            .dst = dst,
            .len = bytes,
        };
        self.len += 1;
    }
};

pub const ModelWeights = struct {
    mode: constants.QuantMode = .nvfp4,
    arena: vram_arena.VRAMArena = .{},

    // Pinned host embed_tokens (970 MiB -> 0 MiB VRAM!)
    pinned_host_embed: ?*anyopaque = null,
    embed_dev: ?*anyopaque = null,

    // Mapped pinned host MoE experts (one 2 MiB THP allocation for all host layers)
    host_layer_mask: u64 = 0, // bit L set => layer L experts live in pinned host RAM
    pinned_host_experts: ?*anyopaque = null,
    host_expert_dev: ?[*]u8 = null,
    host_expert_capacity: u64 = 0,
    host_expert_offset: u64 = 0,
    host_experts_thp: bool = false,

    // Host pointers to host-resident expert banks (for CPU MoE & decode cache H2D refill)
    host_w13_c: [constants.layer_count]?[*]const u8 = @splat(null),
    host_w13_s: [constants.layer_count]?[*]const u8 = @splat(null),
    host_es13: [constants.layer_count]?[*]const f32 = @splat(null),
    host_w2_c: [constants.layer_count]?[*]const u8 = @splat(null),
    host_w2_s: [constants.layer_count]?[*]const u8 = @splat(null),
    host_es2: [constants.layer_count]?[*]const f32 = @splat(null),

    // Top-level weights
    lm_head: cuda.CLinearWeight = .{},
    final_hc: cuda.CHyperConnWeights = .{},
    ple_layer: cuda.CPleLayerWeights = .{},
    ple_enabled: bool = false,
    ple_cfg: cuda.Qwen4PleConfig = .{},

    layers: [constants.layer_count]cuda.CLayerWeights = @splat(.{}),
    mtp: cuda.CMtpWeights = .{},
    mtp_on_host: bool = false,
    mtp_host_es13: ?[*]const f32 = null,
    mtp_host_es2: ?[*]const f32 = null,

    pub fn deinit(self: *ModelWeights) void {
        if (self.ple_enabled) {
            cuda.qwen4_ple_close();
            self.ple_enabled = false;
        }
        self.arena.deinit();
        if (self.pinned_host_embed) |p| {
            tiger.assert_cuda(cuda.q4_cuda_free_host(p));
            self.pinned_host_embed = null;
        }
        if (self.pinned_host_experts) |p| {
            if (self.host_experts_thp) {
                tiger.assert_cuda(cuda.q4_cuda_free_host_thp(p, @intCast(self.host_expert_capacity)));
            } else {
                tiger.assert_cuda(cuda.q4_cuda_free_host(p));
            }
            self.pinned_host_experts = null;
        }
        self.* = .{};
    }

    pub fn load(
        self: *ModelWeights,
        model_dir: []const u8,
        quant_mode: constants.QuantMode,
        embed_on_host: bool,
        load_mtp: bool,
        enable_ple: bool,
        runtime_reserve_bytes: u64,
    ) bool {
        tiger.assert(model_dir.len > 0);
        const t0 = tiger.clock_monotonic_ns();
        self.mode = quant_mode;

        var path_buf: [1024]u8 = undefined;
        const sf_path = tiger.format_path_z(&path_buf, model_dir, "/qwen4-model.safetensors");
        var sf: safetensors.SafetensorsFile = .{};
        if (!sf.open_file(sf_path)) {
            tiger.print_stderr("[weights] Failed to open {s}/qwen4-model.safetensors (run tools/pack-qwen4/pack_qwen4.py first)\n", .{model_dir});
            return false;
        }
        defer sf.close_file();

        const dense_kind: constants.WeightKind = switch (quant_mode) {
            .exact => .bf16,
            .fp8 => .fp8,
            .nvfp4 => .nvfp4,
        };
        const has_mtp = load_mtp and (sf.lookup_optional("mtp.fc_embedding.weight") != null);

        // Pass 0: Decide how many of the 40 MoE layers fit in VRAM!
        const all_host_mask: u64 = (@as(u64, 1) << constants.layer_count) - 1;
        const force_mtp_vram = tiger.env_flag_enabled("SQUID_MTP_VRAM_EXPERTS");
        const base_vram = compute_vram_bytes(dense_kind, embed_on_host, has_mtp, has_mtp and !force_mtp_vram, all_host_mask);
        // Temporary staging buffer for lm_head BF16 [248320, 2048] (~970 MiB -> chunked or staged in 128 MiB)
        // We pack lm_head in 32768-row chunks (128 MiB stage) so peak load scratch is only 128 MiB!
        const stage_bytes: u64 = 128 * 1024 * 1024;
        self.host_layer_mask = plan_host_layers(base_vram, @max(runtime_reserve_bytes, stage_bytes));
        self.mtp_on_host = has_mtp and (self.host_layer_mask != 0) and !force_mtp_vram;

        const t_alloc0 = tiger.clock_monotonic_ns();
        // Pass 1: Exact VRAM arena capacity
        const total_vram = compute_vram_bytes(dense_kind, embed_on_host, has_mtp, self.mtp_on_host, self.host_layer_mask);
        self.arena = vram_arena.VRAMArena.init(total_vram);

        // Allocate pinned host buffer for host-resident MoE layers (+ optional MTP experts on host!)
        var n_host_layers: u32 = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (is_layer_on_host(self.host_layer_mask, l)) n_host_layers += 1;
        }
        const total_host_banks: u32 = n_host_layers + @as(u32, @intFromBool(self.mtp_on_host));
        if (total_host_banks > 0) {
            self.host_expert_capacity = @as(u64, total_host_banks) * constants.expert_layer_vram_bytes();
            var hptr: ?*anyopaque = null;
            var dptr: ?*anyopaque = null;
            if (cuda.q4_cuda_malloc_host_thp(&hptr, &dptr, @intCast(self.host_expert_capacity)) == 0 and hptr != null and dptr != null) {
                self.pinned_host_experts = hptr;
                self.host_expert_dev = @ptrCast(dptr.?);
                self.host_experts_thp = true;
            } else {
                tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hptr, @intCast(self.host_expert_capacity), 2)); // cudaHostAllocMapped = 2
                tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dptr, hptr.?));
                self.pinned_host_experts = hptr;
                self.host_expert_dev = @ptrCast(dptr.?);
                self.host_experts_thp = false;
            }
        }
        const t_alloc1 = tiger.clock_monotonic_ns();

        // Check for valid pre-quantized dense VRAM arena disk cache!
        const use_cache = !tiger.env_flag_enabled("SQUID_NO_WEIGHT_CACHE");
        var cache_path_buf: [1024]u8 = undefined;
        var cache_tmp_buf: [1040]u8 = undefined;
        const cache_path_z = format_dense_cache_path(&cache_path_buf, model_dir, quant_mode, has_mtp, self.mtp_on_host, embed_on_host);
        const cache_tmp_z = format_dense_cache_tmp_path(&cache_tmp_buf, std.mem.span(cache_path_z));

        var scales: ScaleTracker = .{};
        const expected_hdr: DenseCacheHeader = .{
            .quant_mode = @intFromEnum(quant_mode),
            .embed_on_host = @intFromBool(embed_on_host),
            .has_mtp = if (!has_mtp) 0 else if (self.mtp_on_host) 2 else 1,
            .host_layer_mask = self.host_layer_mask,
            .sf_file_bytes = sf.file_bytes,
            .sf_header_hash = sf.header_hash(),
            .arena_bytes = self.arena.capacity_bytes,
            .scale_count = 0,
        };
        const cache_hit = use_cache and try_open_dense_cache_header(cache_path_z, &expected_hdr, &scales);

        // Load scratch on GPU (only needed on cache miss!)
        var d_stage_raw: ?*anyopaque = null;
        var d_amax_raw: ?*anyopaque = null;
        if (!cache_hit) {
            tiger.assert_cuda(cuda.q4_cuda_malloc(&d_stage_raw, @intCast(stage_bytes)));
            tiger.assert_cuda(cuda.q4_cuda_malloc(&d_amax_raw, 256));
        }
        defer if (d_stage_raw) |p| { _ = cuda.q4_cuda_free(p); };
        defer if (d_amax_raw) |p| { _ = cuda.q4_cuda_free(p); };
        const d_stage_or_dummy: *anyopaque = d_stage_raw orelse @ptrCast(self.arena.base_ptr.?);
        const d_amax_or_dummy: *f32 = if (d_amax_raw) |p| @ptrCast(@alignCast(p)) else @ptrCast(@alignCast(self.arena.base_ptr.?));

        var host_jobs: HostJobList = .{};
        const t_dense0 = tiger.clock_monotonic_ns();

        // 1. embed_tokens [248320, 2048] BF16 (host pinned by default -> saves 970 MiB VRAM!)
        {
            const ei = sf.lookup("model.language_model.embed_tokens.weight");
            const emb_bytes: u64 = @as(u64, constants.vocab_size) * constants.hidden_dim * 2;
            tiger.assert(ei.byte_length == emb_bytes);
            if (embed_on_host) {
                var hptr: ?*anyopaque = null;
                var dptr: ?*anyopaque = null;
                tiger.assert_cuda(cuda.q4_cuda_malloc_host_pinned(&hptr, @intCast(emb_bytes), 2));
                tiger.assert_cuda(cuda.q4_cuda_host_get_device_pointer(&dptr, hptr.?));
                host_jobs.add(&sf, ei, @ptrCast(hptr.?), emb_bytes);
                self.pinned_host_embed = hptr;
                self.embed_dev = dptr;
            } else {
                const dst = self.arena.alloc_raw(emb_bytes);
                if (!cache_hit) sf.copy_to_device(ei, dst, emb_bytes);
                self.embed_dev = dst;
            }
        }

        // 2. lm_head [248320, 2048]
        self.lm_head = self.load_large_linear(&sf, "lm_head.weight", constants.vocab_size, constants.hidden_dim, dense_kind, d_stage_or_dummy, stage_bytes, d_amax_or_dummy, &scales);

        // 3. Final hyper-connection mixer
        self.final_hc = self.load_hc(&sf, "model.language_model.hyper_connection_mixer", false, dense_kind, d_stage_or_dummy, d_amax_or_dummy, &scales);

        // 4. Layer-1 PLE weights + flat NVMe ple.fp8 table
        {
            const pfx = "model.language_model.layers.1.ple";
            self.ple_layer.key_proj = self.upload_bf16_fmt(&sf, "{s}.key_proj.weight", .{pfx}, @as(u64, constants.hc_dim) * constants.ple_embed_dim, cache_hit);
            self.ple_layer.value_proj = self.upload_bf16_fmt(&sf, "{s}.value_proj.weight", .{pfx}, @as(u64, constants.hidden_dim) * constants.ple_embed_dim, cache_hit);
            self.ple_layer.norm_key = self.upload_bf16_fmt(&sf, "{s}.norm_key.weight", .{pfx}, constants.hc_dim, cache_hit);
            self.ple_layer.norm_query = self.upload_bf16_fmt(&sf, "{s}.norm_query.weight", .{pfx}, constants.hc_dim, cache_hit);
            self.ple_layer.norm_conv = self.upload_bf16_fmt(&sf, "{s}.norm_conv.weight", .{pfx}, constants.hc_dim, cache_hit);
            self.ple_layer.conv1d = self.upload_bf16_fmt(&sf, "{s}.conv1d.weight", .{pfx}, @as(u64, constants.hc_dim) * constants.ple_conv_kernel, cache_hit);

            if (enable_ple) {
                self.init_ple_reader(&sf, model_dir);
            }
        }

        // 5. All 40 decoder layers
        l = 0;
        while (l < constants.layer_count) : (l += 1) {
            self.load_decoder_layer(&sf, l, dense_kind, d_stage_or_dummy, d_amax_or_dummy, &scales, &host_jobs);
        }

        // 6. Optional native 1-layer MTP (dense in VRAM; experts on host pinned RAM when 40L are on host -> +256 Bank-B slots!)
        if (has_mtp) {
            self.load_mtp_weights(&sf, model_dir, use_cache, dense_kind, d_stage_or_dummy, d_amax_or_dummy, &scales);
        }

        self.arena.assert_exact_fill();
        tiger.assert(self.host_expert_offset == self.host_expert_capacity);
        if (cache_hit) {
            tiger.assert(scales.count == scales.expected);
            load_dense_arena_from_cache(cache_path_z, self.arena.base_ptr.?, self.arena.capacity_bytes, sf.bounce);
        } else {
            tiger.assert_cuda(cuda.q4_cuda_device_sync());
            if (use_cache) {
                var save_hdr = expected_hdr;
                save_hdr.scale_count = scales.count;
                save_dense_arena_to_cache(cache_tmp_z, cache_path_z, &save_hdr, scales.values[0..scales.count], self.arena.base_ptr.?, self.arena.capacity_bytes, sf.bounce);
            }
        }
        const t_dense1 = tiger.clock_monotonic_ns();

        // 7. Parallel multi-threaded O_DIRECT load for embed_tokens + all host-resident MoE layers!
        const t_host0 = tiger.clock_monotonic_ns();
        sf.copy_jobs_to_host_parallel(host_jobs.items[0..host_jobs.len]);
        const t_host1 = tiger.clock_monotonic_ns();

        tiger.assert_cuda(cuda.q4_cuda_device_sync());

        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;
        const dt_alloc = @as(f64, @floatFromInt(t_alloc1 - t_alloc0)) / 1e9;
        const dt_dense = @as(f64, @floatFromInt(t_dense1 - t_dense0)) / 1e9;
        const dt_host = @as(f64, @floatFromInt(t_host1 - t_host0)) / 1e9;
        const vram_gib = @as(f64, @floatFromInt(self.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const host_gib = @as(f64, @floatFromInt(self.host_expert_capacity)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "[weights] Qwen4-35B-A3B loaded mode={s} in {d:.2}s (alloc={d:.2}s dense={d:.2}s host={d:.2}s cache={s}) | VRAM={d:.2} GiB ({d}/40 MoE layers in VRAM, {d} in pinned RAM {d:.2} GiB, THP={s}) | PLE={s} | MTP={s}\n",
            .{
                quant_mode.name(), dt_s, dt_alloc, dt_dense, dt_host,
                if (cache_hit) "hit" else if (use_cache) "miss+saved" else "off",
                vram_gib,
                constants.layer_count - n_host_layers, n_host_layers, host_gib,
                if (self.host_experts_thp) "on" else "off",
                if (self.ple_enabled) "nvme-fp8" else "off",
                if (self.mtp.loaded == 0) "off" else if (self.mtp_on_host) "on(host-moe)" else "on",
            },
        );
        return true;
    }

    fn init_ple_reader(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, model_dir: []const u8) void {
        const mult_info = sf.lookup("model.language_model.layers.1.ple.ple_embedding.layer_multipliers");
        const vsz_info = sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const off_info = sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets");
        sf.copy_to_host(mult_info, @ptrCast(&self.ple_cfg.layer_multipliers), 3 * 8);
        sf.copy_to_host(vsz_info, @ptrCast(&self.ple_cfg.head_vocab_sizes), 16 * 8);
        sf.copy_to_host(off_info, @ptrCast(&self.ple_cfg.head_offsets), 16 * 8);

        self.ple_cfg.eos_token_id = constants.eos_token_id;
        self.ple_cfg.weight_scale = 1.0;
        self.ple_cfg.total_rows = 160_003_584;

        // Parse qwen4-ple.json for exact total_rows and weight_scale
        var meta_buf: [1024]u8 = undefined;
        const meta_path = tiger.format_path_z(&meta_buf, model_dir, "/qwen4-ple.json");
        const fd = tiger.open(meta_path, tiger.O_RDONLY);
        if (fd >= 0) {
            var jbuf: [4096]u8 = undefined;
            const n = tiger.read(fd, &jbuf, jbuf.len);
            _ = tiger.close(fd);
            if (n > 0) {
                const text = jbuf[0..@intCast(n)];
                if (parse_json_i64(text, "\"total_rows\"")) |tr| self.ple_cfg.total_rows = tr;
                if (parse_json_f32(text, "\"weight_scale\"")) |ws| self.ple_cfg.weight_scale = ws;
            }
        }

        var fp8_buf: [1024]u8 = undefined;
        const fp8_path = tiger.format_path_z(&fp8_buf, model_dir, "/qwen4-ple.fp8");
        if (cuda.qwen4_ple_init(fp8_path, &self.ple_cfg, 8) == 0) {
            self.ple_enabled = true;
            tiger.print_stdout("[ple] Mapped NVMe table: {d} rows x 128 FP8 (scale={d:.6}, 0 MiB VRAM / 0 MiB pinned RAM)\n", .{ self.ple_cfg.total_rows, self.ple_cfg.weight_scale });
        } else {
            tiger.print_stderr("[ple] Warning: qwen4-ple.fp8 not found; running with PLE disabled\n", .{});
        }
    }

    fn load_decoder_layer(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        l: u32,
        dense_kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
        host_jobs: *HostJobList,
    ) void {
        const skip_copy = scales.replay;
        var pfx_buf: [96]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.language_model.layers.{d}", .{l}) catch unreachable;
        const lw = &self.layers[l];
        const full_attn = constants.is_full_attn_layer(l);
        lw.is_full_attn = @intFromBool(full_attn);
        lw.on_host = @intFromBool(is_layer_on_host(self.host_layer_mask, l));

        var hc_buf: [128]u8 = undefined;
        const attn_hc_pfx = std.fmt.bufPrint(&hc_buf, "{s}.attn_hyper_connection", .{pfx}) catch unreachable;
        lw.attn_hc = self.load_hc(sf, attn_hc_pfx, true, dense_kind, d_stage, d_amax, scales);
        const mlp_hc_pfx = std.fmt.bufPrint(&hc_buf, "{s}.mlp_hyper_connection", .{pfx}) catch unreachable;
        lw.mlp_hc = self.load_hc(sf, mlp_hc_pfx, true, dense_kind, d_stage, d_amax, scales);

        if (full_attn) {
            lw.qsa.q_proj = self.load_linear_fmt(sf, "{s}.self_attn.q_proj.weight", .{pfx}, constants.qsa_qgate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
            lw.qsa.k_proj = self.load_linear_fmt(sf, "{s}.self_attn.k_proj.weight", .{pfx}, constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
            lw.qsa.v_proj = self.load_linear_fmt(sf, "{s}.self_attn.v_proj.weight", .{pfx}, constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
            lw.qsa.o_proj = self.load_linear_fmt(sf, "{s}.self_attn.o_proj.weight", .{pfx}, constants.hidden_dim, constants.qsa_q_dim, dense_kind, d_stage, d_amax, scales);
            lw.qsa.q_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.q_norm.weight", .{pfx}, constants.qsa_head_dim, skip_copy);
            lw.qsa.k_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.k_norm.weight", .{pfx}, constants.qsa_head_dim, skip_copy);
            lw.qsa.idx_qk_proj = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}, @as(u64, constants.idx_qk_dim) * constants.hidden_dim, skip_copy);
            lw.qsa.idx_q_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}, constants.idx_head_dim, skip_copy);
            lw.qsa.idx_k_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}, constants.idx_head_dim, skip_copy);
        } else {
            lw.gdn.in_proj_qkv = self.load_linear_fmt(sf, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}, constants.gdn_conv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
            lw.gdn.in_proj_z = self.load_linear_fmt(sf, "{s}.linear_attn.in_proj_z.weight", .{pfx}, constants.gdn_value_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
            lw.gdn.in_proj_a = self.upload_bf16_fmt(sf, "{s}.linear_attn.in_proj_a.weight", .{pfx}, @as(u64, constants.gdn_num_v_heads) * constants.hidden_dim, skip_copy);
            lw.gdn.in_proj_b = self.upload_bf16_fmt(sf, "{s}.linear_attn.in_proj_b.weight", .{pfx}, @as(u64, constants.gdn_num_v_heads) * constants.hidden_dim, skip_copy);
            lw.gdn.conv1d = self.upload_bf16_fmt(sf, "{s}.linear_attn.conv1d.weight", .{pfx}, @as(u64, constants.gdn_conv_dim) * constants.gdn_conv_kernel, skip_copy);
            lw.gdn.a_log = self.upload_as_f32_fmt(sf, "{s}.linear_attn.A_log", .{pfx}, constants.gdn_num_v_heads, d_stage, skip_copy);
            lw.gdn.dt_bias = self.upload_as_f32_fmt(sf, "{s}.linear_attn.dt_bias", .{pfx}, constants.gdn_num_v_heads, d_stage, skip_copy);
            lw.gdn.norm = self.upload_bf16_fmt(sf, "{s}.linear_attn.norm.weight", .{pfx}, constants.gdn_head_dim, skip_copy);
            lw.gdn.out_proj = self.load_linear_fmt(sf, "{s}.linear_attn.out_proj.weight", .{pfx}, constants.hidden_dim, constants.gdn_value_dim, dense_kind, d_stage, d_amax, scales);
        }

        // Router & Shared Expert
        lw.router_w = self.upload_bf16_fmt(sf, "{s}.mlp.gate.weight", .{pfx}, @as(u64, constants.expert_count) * constants.hidden_dim, skip_copy);
        lw.shared_gate = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}, constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_up = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}, constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_down = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}, constants.hidden_dim, constants.shared_intermediate_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_s_gate = self.upload_bf16_fmt(sf, "{s}.mlp.shared_expert_gate.weight", .{pfx}, constants.hidden_dim, skip_copy);

        // Stacked NVFP4 Expert Banks (VRAM or pinned host RAM!)
        self.load_expert_layer_banks(sf, l, lw, skip_copy, host_jobs);
    }

    fn load_expert_layer_banks(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        l: u32,
        lw: *cuda.CLayerWeights,
        skip_vram_copy: bool,
        host_jobs: *HostJobList,
    ) void {
        var nb: [96]u8 = undefined;
        const n_w13_c = std.fmt.bufPrint(&nb, "model.layers.{d}.w13.weight", .{l}) catch unreachable;
        const i_w13_c = sf.lookup(n_w13_c);
        const n_w13_s = std.fmt.bufPrint(&nb, "model.layers.{d}.w13.weight_scale", .{l}) catch unreachable;
        const i_w13_s = sf.lookup(n_w13_s);
        const n_w13_e = std.fmt.bufPrint(&nb, "model.layers.{d}.w13.weight_scale_2", .{l}) catch unreachable;
        const i_w13_e = sf.lookup(n_w13_e);
        const n_w2_c = std.fmt.bufPrint(&nb, "model.layers.{d}.w2.weight", .{l}) catch unreachable;
        const i_w2_c = sf.lookup(n_w2_c);
        const n_w2_s = std.fmt.bufPrint(&nb, "model.layers.{d}.w2.weight_scale", .{l}) catch unreachable;
        const i_w2_s = sf.lookup(n_w2_s);
        const n_w2_e = std.fmt.bufPrint(&nb, "model.layers.{d}.w2.weight_scale_2", .{l}) catch unreachable;
        const i_w2_e = sf.lookup(n_w2_e);

        const sz_w13_c = constants.expert_count * constants.expert_w13_code_stride;
        const sz_w13_s = constants.expert_count * constants.expert_w13_scale_stride;
        const sz_w13_e = @as(u64, constants.expert_count) * 2 * 4;
        const sz_w2_c = constants.expert_count * constants.expert_w2_code_stride;
        const sz_w2_s = constants.expert_count * constants.expert_w2_scale_stride;
        const sz_w2_e = @as(u64, constants.expert_count) * 4;

        lw.w13.rows = 2 * constants.intermediate_dim;
        lw.w13.cols = constants.hidden_dim;
        lw.w2.rows = constants.hidden_dim;
        lw.w2.cols = constants.intermediate_dim;

        if (lw.on_host != 0) {
            const w13c = self.alloc_host_expert(sz_w13_c);
            const w13s = self.alloc_host_expert(sz_w13_s);
            const w13e = self.alloc_host_expert(sz_w13_e);
            const w2c = self.alloc_host_expert(sz_w2_c);
            const w2s = self.alloc_host_expert(sz_w2_s);
            const w2e = self.alloc_host_expert(sz_w2_e);

            host_jobs.add(sf, i_w13_c, w13c.host, sz_w13_c);
            host_jobs.add(sf, i_w13_s, w13s.host, sz_w13_s);
            host_jobs.add(sf, i_w13_e, w13e.host, sz_w13_e);
            host_jobs.add(sf, i_w2_c, w2c.host, sz_w2_c);
            host_jobs.add(sf, i_w2_s, w2s.host, sz_w2_s);
            host_jobs.add(sf, i_w2_e, w2e.host, sz_w2_e);

            lw.w13.data = w13c.dev;
            lw.w13.scales = w13s.dev;
            lw.w13.expert_scales = @ptrCast(@alignCast(w13e.dev));
            lw.w2.data = w2c.dev;
            lw.w2.scales = w2s.dev;
            lw.w2.expert_scales = @ptrCast(@alignCast(w2e.dev));

            self.host_w13_c[l] = w13c.host;
            self.host_w13_s[l] = w13s.host;
            self.host_es13[l] = @ptrCast(@alignCast(w13e.host));
            self.host_w2_c[l] = w2c.host;
            self.host_w2_s[l] = w2s.host;
            self.host_es2[l] = @ptrCast(@alignCast(w2e.host));

            cuda.q4_cpu_moe_set_layer(
                @intCast(l),
                self.host_w13_c[l].?, self.host_w13_s[l].?, self.host_es13[l].?,
                self.host_w2_c[l].?, self.host_w2_s[l].?, self.host_es2[l].?,
            );
        } else {
            const w13c = self.arena.alloc_many(u8, sz_w13_c);
            const w13s = self.arena.alloc_many(u8, sz_w13_s);
            const w13e = self.arena.alloc_many(f32, constants.expert_count * 2);
            const w2c = self.arena.alloc_many(u8, sz_w2_c);
            const w2s = self.arena.alloc_many(u8, sz_w2_s);
            const w2e = self.arena.alloc_many(f32, constants.expert_count);

            if (!skip_vram_copy) {
                sf.copy_to_device(i_w13_c, @ptrCast(w13c), sz_w13_c);
                sf.copy_to_device(i_w13_s, @ptrCast(w13s), sz_w13_s);
                sf.copy_to_device(i_w13_e, @ptrCast(w13e), sz_w13_e);
                sf.copy_to_device(i_w2_c, @ptrCast(w2c), sz_w2_c);
                sf.copy_to_device(i_w2_s, @ptrCast(w2s), sz_w2_s);
                sf.copy_to_device(i_w2_e, @ptrCast(w2e), sz_w2_e);
            }

            lw.w13.data = w13c;
            lw.w13.scales = w13s;
            lw.w13.expert_scales = w13e;
            lw.w2.data = w2c;
            lw.w2.scales = w2s;
            lw.w2.expert_scales = w2e;
        }
    }

    fn load_mtp_weights(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        model_dir: []const u8,
        use_cache: bool,
        dense_kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) void {
        const skip_copy = scales.replay;
        self.mtp.loaded = 1;
        self.mtp.pre_fc_norm_embed = self.upload_bf16(sf, "mtp.pre_fc_norm_embedding.weight", constants.hidden_dim, skip_copy);
        self.mtp.pre_fc_norm_hidden = self.upload_bf16(sf, "mtp.pre_fc_norm_hidden.weight", constants.hc_dim, skip_copy);
        self.mtp.fc_embed = self.load_linear(sf, "mtp.fc_embedding.weight", constants.hidden_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        self.mtp.fc_hidden = self.load_linear(sf, "mtp.fc_hidden.weight", constants.hidden_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        self.mtp.final_hc = self.load_hc(sf, "mtp.hyper_connection_mixer", false, dense_kind, d_stage, d_amax, scales);

        const lw = &self.mtp.layer;
        lw.is_full_attn = 1;
        lw.on_host = @intFromBool(self.mtp_on_host);
        lw.attn_hc = self.load_hc(sf, "mtp.layers.0.attn_hyper_connection", true, dense_kind, d_stage, d_amax, scales);
        lw.mlp_hc = self.load_hc(sf, "mtp.layers.0.mlp_hyper_connection", true, dense_kind, d_stage, d_amax, scales);
        lw.qsa.q_proj = self.load_linear(sf, "mtp.layers.0.self_attn.q_proj.weight", constants.qsa_qgate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.qsa.k_proj = self.load_linear(sf, "mtp.layers.0.self_attn.k_proj.weight", constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.qsa.v_proj = self.load_linear(sf, "mtp.layers.0.self_attn.v_proj.weight", constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.qsa.o_proj = self.load_linear(sf, "mtp.layers.0.self_attn.o_proj.weight", constants.hidden_dim, constants.qsa_q_dim, dense_kind, d_stage, d_amax, scales);
        lw.qsa.q_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.q_norm.weight", constants.qsa_head_dim, skip_copy);
        lw.qsa.k_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.k_norm.weight", constants.qsa_head_dim, skip_copy);
        lw.qsa.idx_qk_proj = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", @as(u64, constants.idx_qk_dim) * constants.hidden_dim, skip_copy);
        lw.qsa.idx_q_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", constants.idx_head_dim, skip_copy);
        lw.qsa.idx_k_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", constants.idx_head_dim, skip_copy);
        lw.router_w = self.upload_bf16(sf, "mtp.layers.0.mlp.gate.weight", @as(u64, constants.expert_count) * constants.hidden_dim, skip_copy);
        lw.shared_gate = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_up = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.up_proj.weight", constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_down = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.down_proj.weight", constants.hidden_dim, constants.shared_intermediate_dim, dense_kind, d_stage, d_amax, scales);
        lw.shared_s_gate = self.upload_bf16(sf, "mtp.layers.0.mlp.shared_expert_gate.weight", constants.hidden_dim, skip_copy);

        const sz_w13_c = constants.expert_count * constants.expert_w13_code_stride;
        const sz_w13_s = constants.expert_count * constants.expert_w13_scale_stride;
        const sz_w2_c = constants.expert_count * constants.expert_w2_code_stride;
        const sz_w2_s = constants.expert_count * constants.expert_w2_scale_stride;

        if (self.mtp_on_host) {
            // Place MTP's 256 NVFP4 experts in contiguous pinned host RAM (+432 MiB VRAM reclaimed for +256 Target Bank-B slots!)
            const base_off = self.host_expert_offset;
            const w13c = self.alloc_host_expert(sz_w13_c);
            const w13s = self.alloc_host_expert(sz_w13_s);
            const w13e = self.alloc_host_expert(constants.expert_count * 2 * 4);
            const w2c = self.alloc_host_expert(sz_w2_c);
            const w2s = self.alloc_host_expert(sz_w2_s);
            const w2e = self.alloc_host_expert(constants.expert_count * 4);
            const region_bytes: usize = @intCast(self.host_expert_offset - base_off);
            const region_ptr: [*]u8 = @as([*]u8, @ptrCast(self.pinned_host_experts.?)) + @as(usize, @intCast(base_off));

            const MtpHostCacheHdr = extern struct {
                magic: u64 = 0x51344D5450485354, // "Q4MTPHST"
                sf_file_bytes: u64,
                sf_header_hash: u64,
                region_bytes: u64,
            };
            const exp_h: MtpHostCacheHdr = .{
                .sf_file_bytes = sf.file_bytes,
                .sf_header_hash = sf.header_hash(),
                .region_bytes = region_bytes,
            };
            var pbuf: [1024]u8 = undefined;
            var tbuf: [1064]u8 = undefined;
            const p_slice = std.fmt.bufPrint(&pbuf, "{s}/qwen4-mtp-experts-nvfp4.cache\x00", .{model_dir}) catch unreachable;
            const p_z: [*:0]const u8 = @ptrCast(p_slice.ptr);
            const t_slice = std.fmt.bufPrint(&tbuf, "{s}/qwen4-mtp-experts-nvfp4.cache.tmp.{d}\x00", .{ model_dir, tiger.getpid() }) catch unreachable;
            const t_z: [*:0]const u8 = @ptrCast(t_slice.ptr);

            var host_hit = false;
            if (use_cache) {
                const fd = tiger.open(p_z, tiger.O_RDONLY, @as(u32, 0));
                if (fd >= 0) {
                    defer _ = tiger.close(fd);
                    var got_h: MtpHostCacheHdr = undefined;
                    if (tiger.read_fd_exact(fd, std.mem.asBytes(&got_h)) and
                        got_h.magic == exp_h.magic and
                        got_h.sf_file_bytes == exp_h.sf_file_bytes and
                        got_h.sf_header_hash == exp_h.sf_header_hash and
                        got_h.region_bytes == exp_h.region_bytes and
                        tiger.read_fd_exact(fd, region_ptr[0..region_bytes]))
                    {
                        host_hit = true;
                    }
                }
            }

            if (!host_hit) {
                const gu_e_bytes: u64 = @as(u64, 2 * constants.intermediate_dim) * constants.hidden_dim * 2;
                const dn_e_bytes: u64 = @as(u64, constants.hidden_dim) * constants.intermediate_dim * 2;
                var tmp_bf16: ?*anyopaque = null;
                var tmp_c: ?*anyopaque = null;
                var tmp_s: ?*anyopaque = null;
                var tmp_amax: ?*anyopaque = null;
                tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_bf16, @intCast(@max(gu_e_bytes, dn_e_bytes))));
                defer _ = cuda.q4_cuda_free(tmp_bf16.?);
                tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_c, @intCast(@max(constants.expert_w13_code_stride, constants.expert_w2_code_stride))));
                defer _ = cuda.q4_cuda_free(tmp_c.?);
                tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_s, @intCast(@max(constants.expert_w13_scale_stride, constants.expert_w2_scale_stride))));
                defer _ = cuda.q4_cuda_free(tmp_s.?);
                tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_amax, 256));
                defer _ = cuda.q4_cuda_free(tmp_amax.?);
                const amax_p: *f32 = @ptrCast(@alignCast(tmp_amax.?));

                const info_gu = sf.lookup("mtp.layers.0.mlp.experts.gate_up_proj");
                const info_dn = sf.lookup("mtp.layers.0.mlp.experts.down_proj");
                tiger.assert(info_gu.byte_length == @as(u64, constants.expert_count) * gu_e_bytes);
                tiger.assert(info_dn.byte_length == @as(u64, constants.expert_count) * dn_e_bytes);
                const gu_slice = sf.data_slice(info_gu);
                const dn_slice = sf.data_slice(info_dn);
                const h_es13: [*]f32 = @ptrCast(@alignCast(w13e.host));
                const h_es2: [*]f32 = @ptrCast(@alignCast(w2e.host));

                var e: u32 = 0;
                while (e < constants.expert_count) : (e += 1) {
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(tmp_bf16.?, @ptrCast(gu_slice.ptr + @as(usize, e) * @as(usize, @intCast(gu_e_bytes))), @intCast(gu_e_bytes)));
                    const gs = cuda.q4_pack_bf16_to_nvfp4(tmp_bf16.?, tmp_c.?, @ptrCast(tmp_s.?), amax_p, 2 * constants.intermediate_dim, constants.hidden_dim);
                    h_es13[2 * e + 0] = gs;
                    h_es13[2 * e + 1] = gs;
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(w13c.host + @as(usize, e) * @as(usize, @intCast(constants.expert_w13_code_stride))), tmp_c.?, @intCast(constants.expert_w13_code_stride)));
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(w13s.host + @as(usize, e) * @as(usize, @intCast(constants.expert_w13_scale_stride))), tmp_s.?, @intCast(constants.expert_w13_scale_stride)));

                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(tmp_bf16.?, @ptrCast(dn_slice.ptr + @as(usize, e) * @as(usize, @intCast(dn_e_bytes))), @intCast(dn_e_bytes)));
                    h_es2[e] = cuda.q4_pack_bf16_to_nvfp4(tmp_bf16.?, tmp_c.?, @ptrCast(tmp_s.?), amax_p, constants.hidden_dim, constants.intermediate_dim);
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(w2c.host + @as(usize, e) * @as(usize, @intCast(constants.expert_w2_code_stride))), tmp_c.?, @intCast(constants.expert_w2_code_stride)));
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(w2s.host + @as(usize, e) * @as(usize, @intCast(constants.expert_w2_scale_stride))), tmp_s.?, @intCast(constants.expert_w2_scale_stride)));
                }

                if (use_cache) {
                    const wfd = tiger.open(t_z, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
                    if (wfd >= 0) {
                        const ok = tiger.write_fd_exact(wfd, std.mem.asBytes(&exp_h)) and tiger.write_fd_exact(wfd, region_ptr[0..region_bytes]);
                        _ = tiger.close(wfd);
                        if (ok) {
                            if (tiger.rename(t_z, p_z) != 0) _ = tiger.unlink(t_z);
                        } else {
                            _ = tiger.unlink(t_z);
                        }
                    }
                }
            }

            const h_es13_c: [*]const f32 = @ptrCast(@alignCast(w13e.host));
            const h_es2_c: [*]const f32 = @ptrCast(@alignCast(w2e.host));
            self.mtp_host_es13 = h_es13_c;
            self.mtp_host_es2 = h_es2_c;
            cuda.q4_cpu_moe_set_layer(constants.layer_count, w13c.host, w13s.host, h_es13_c, w2c.host, w2s.host, h_es2_c);

            lw.w13 = .{ .rows = 2 * constants.intermediate_dim, .cols = constants.hidden_dim, .data = w13c.dev, .scales = w13s.dev, .expert_scales = @ptrCast(@alignCast(w13e.dev)) };
            lw.w2 = .{ .rows = constants.hidden_dim, .cols = constants.intermediate_dim, .data = w2c.dev, .scales = w2s.dev, .expert_scales = @ptrCast(@alignCast(w2e.dev)) };
            return;
        }

        // Quantize MTP BF16 3D experts [256, 1024, 2048] and [256, 2048, 512] -> NVFP4 in VRAM (~432 MiB)!
        const w13c = self.arena.alloc_many(u8, sz_w13_c);
        const w13s = self.arena.alloc_many(u8, sz_w13_s);
        const w13e = self.arena.alloc_many(f32, constants.expert_count * 2);
        const w2c = self.arena.alloc_many(u8, sz_w2_c);
        const w2s = self.arena.alloc_many(u8, sz_w2_s);
        const w2e = self.arena.alloc_many(f32, constants.expert_count);

        if (!skip_copy) {
            const info_gu = sf.lookup("mtp.layers.0.mlp.experts.gate_up_proj");
            const info_dn = sf.lookup("mtp.layers.0.mlp.experts.down_proj");
            var h_es13: [constants.expert_count * 2]f32 = undefined;
            var h_es2: [constants.expert_count]f32 = undefined;
            const gu_e_bytes: u64 = @as(u64, 2 * constants.intermediate_dim) * constants.hidden_dim * 2;
            const dn_e_bytes: u64 = @as(u64, constants.hidden_dim) * constants.intermediate_dim * 2;
            tiger.assert(info_gu.byte_length == @as(u64, constants.expert_count) * gu_e_bytes);
            tiger.assert(info_dn.byte_length == @as(u64, constants.expert_count) * dn_e_bytes);
            const gu_slice = sf.data_slice(info_gu);
            const dn_slice = sf.data_slice(info_dn);

            var e: u32 = 0;
            while (e < constants.expert_count) : (e += 1) {
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(gu_slice.ptr + @as(usize, e) * @as(usize, @intCast(gu_e_bytes))), @intCast(gu_e_bytes)));
                const gs = cuda.q4_pack_bf16_to_nvfp4(
                    d_stage,
                    @ptrCast(w13c + @as(usize, e) * @as(usize, @intCast(constants.expert_w13_code_stride))),
                    w13s + @as(usize, e) * @as(usize, @intCast(constants.expert_w13_scale_stride)),
                    d_amax,
                    2 * constants.intermediate_dim,
                    constants.hidden_dim,
                );
                h_es13[2 * e + 0] = gs;
                h_es13[2 * e + 1] = gs;

                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(dn_slice.ptr + @as(usize, e) * @as(usize, @intCast(dn_e_bytes))), @intCast(dn_e_bytes)));
                h_es2[e] = cuda.q4_pack_bf16_to_nvfp4(
                    d_stage,
                    @ptrCast(w2c + @as(usize, e) * @as(usize, @intCast(constants.expert_w2_code_stride))),
                    w2s + @as(usize, e) * @as(usize, @intCast(constants.expert_w2_scale_stride)),
                    d_amax,
                    constants.hidden_dim,
                    constants.intermediate_dim,
                );
            }
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(w13e), @ptrCast(&h_es13), @sizeOf(@TypeOf(h_es13))));
            tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(@ptrCast(w2e), @ptrCast(&h_es2), @sizeOf(@TypeOf(h_es2))));
        }

        lw.w13 = .{ .rows = 2 * constants.intermediate_dim, .cols = constants.hidden_dim, .data = w13c, .scales = w13s, .expert_scales = w13e };
        lw.w2 = .{ .rows = constants.hidden_dim, .cols = constants.intermediate_dim, .data = w2c, .scales = w2s, .expert_scales = w2e };
    }

    const HostPair = struct { host: [*]u8, dev: [*]u8 };

    fn alloc_host_expert(self: *ModelWeights, bytes: u64) HostPair {
        const aligned = tiger.align_up_u64(bytes, constants.vram_alignment_bytes);
        tiger.assert(aligned <= self.host_expert_capacity - self.host_expert_offset);
        const off: usize = @intCast(self.host_expert_offset);
        self.host_expert_offset += aligned;
        const hbase: [*]u8 = @ptrCast(self.pinned_host_experts.?);
        return .{ .host = hbase + off, .dev = self.host_expert_dev.? + off };
    }

    fn load_hc(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        prefix: []const u8,
        has_inject: bool,
        dense_kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CHyperConnWeights {
        var hc: cuda.CHyperConnWeights = .{};
        hc.hc_norm = self.upload_bf16_fmt(sf, "{s}.hc_norm.weight", .{prefix}, constants.hc_dim, scales.replay);
        hc.down = self.load_linear_fmt(sf, "{s}.input_mix_weight_down.weight", .{prefix}, constants.hc_lowrank, constants.hc_dim, dense_kind, d_stage, d_amax, scales);
        hc.up = self.load_linear_fmt(sf, "{s}.input_mix_weight_up.weight", .{prefix}, constants.hc_dim, constants.hc_lowrank, dense_kind, d_stage, d_amax, scales);
        if (has_inject) {
            hc.inject = self.upload_bf16_fmt(sf, "{s}.block_inject_weight.weight", .{prefix}, @as(u64, constants.hc_count) * constants.hc_dim, scales.replay);
        }
        return hc;
    }

    fn upload_bf16(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, name: []const u8, elems: u64, skip_copy: bool) *anyopaque {
        const bytes = elems * 2;
        const dst = self.arena.alloc_raw(bytes);
        if (!skip_copy) {
            const info = sf.lookup(name);
            tiger.assert(info.byte_length == bytes);
            sf.copy_to_device(info, dst, bytes);
        }
        return dst;
    }

    fn upload_bf16_fmt(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, comptime fmt: []const u8, args: anytype, elems: u64, skip_copy: bool) *anyopaque {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.upload_bf16(sf, name, elems, skip_copy);
    }

    fn upload_as_f32_fmt(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, comptime fmt: []const u8, args: anytype, elems: u64, d_stage: *anyopaque, skip_copy: bool) [*]f32 {
        const dst = self.arena.alloc_many(f32, elems);
        if (!skip_copy) {
            var buf: [160]u8 = undefined;
            const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
            const info = sf.lookup(name);
            if (info.dtype == .f32) {
                sf.copy_to_device(info, @ptrCast(dst), elems * 4);
            } else {
                tiger.assert(info.dtype == .bf16);
                sf.copy_to_device(info, d_stage, elems * 2);
                cuda.q4_convert_bf16_to_f32(d_stage, dst, @intCast(elems), null);
            }
        }
        return dst;
    }

    fn load_linear(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        name: []const u8,
        rows: u32,
        cols: u32,
        kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CLinearWeight {
        const raw_bytes = @as(u64, rows) * cols * 2;
        var lw: cuda.CLinearWeight = .{
            .kind = @intFromEnum(kind),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .global_scale = 1.0,
        };
        switch (kind) {
            .bf16 => {
                const dst = self.arena.alloc_raw(raw_bytes);
                if (!scales.replay) {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, dst, raw_bytes);
                }
                lw.data = dst;
            },
            .fp8 => {
                const dst = self.arena.alloc_raw(@as(u64, rows) * cols);
                const rs = self.arena.alloc_many(f32, rows);
                if (!scales.replay) {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, d_stage, raw_bytes);
                    cuda.q4_pack_bf16_to_fp8(d_stage, dst, rs, @intCast(rows), @intCast(cols));
                }
                lw.data = dst;
                lw.row_scales = rs;
            },
            .nvfp4 => {
                const dst = self.arena.alloc_raw(@as(u64, rows) * (cols / 2));
                const sc = self.arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
                if (scales.replay) {
                    lw.global_scale = scales.next();
                } else {
                    const info = sf.lookup(name);
                    tiger.assert(info.byte_length == raw_bytes);
                    sf.copy_to_device(info, d_stage, raw_bytes);
                    lw.global_scale = cuda.q4_pack_bf16_to_nvfp4(d_stage, dst, sc, d_amax, @intCast(rows), @intCast(cols));
                    scales.record(lw.global_scale);
                }
                lw.data = dst;
                lw.scales = sc;
            },
        }
        return lw;
    }

    fn load_linear_fmt(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        comptime fmt: []const u8,
        args: anytype,
        rows: u32,
        cols: u32,
        kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CLinearWeight {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.load_linear(sf, name, rows, cols, kind, d_stage, d_amax, scales);
    }

    // Chunked packer for huge matrices (lm_head [248320, 2048] = 970 MiB BF16) using 128 MiB stage!
    fn load_large_linear(
        self: *ModelWeights,
        sf: *const safetensors.SafetensorsFile,
        name: []const u8,
        rows: u32,
        cols: u32,
        kind: constants.WeightKind,
        d_stage: *anyopaque,
        stage_bytes: u64,
        d_amax: *f32,
        scales: *ScaleTracker,
    ) cuda.CLinearWeight {
        const raw_bytes = @as(u64, rows) * cols * 2;
        var lw: cuda.CLinearWeight = .{
            .kind = @intFromEnum(kind),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .global_scale = 1.0,
        };
        if (kind == .bf16) {
            const dst = self.arena.alloc_raw(raw_bytes);
            if (!scales.replay) {
                const info = sf.lookup(name);
                tiger.assert(info.byte_length == raw_bytes);
                sf.copy_to_device(info, dst, raw_bytes);
            }
            lw.data = dst;
            return lw;
        }
        if (kind == .fp8) {
            const dst: [*]u8 = @ptrCast(self.arena.alloc_raw(@as(u64, rows) * cols));
            const rs = self.arena.alloc_many(f32, rows);
            if (!scales.replay) {
                const info = sf.lookup(name);
                tiger.assert(info.byte_length == raw_bytes);
                const chunk_rows: u32 = @intCast(@min(@as(u64, rows), stage_bytes / (@as(u64, cols) * 2)));
                const raw_slice = sf.data_slice(info);
                var r0: u32 = 0;
                while (r0 < rows) : (r0 += chunk_rows) {
                    const nr = @min(chunk_rows, rows - r0);
                    const nb = @as(usize, nr) * cols * 2;
                    tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(raw_slice.ptr + @as(usize, r0) * cols * 2), nb));
                    cuda.q4_pack_bf16_to_fp8(d_stage, @ptrCast(dst + @as(usize, r0) * cols), rs + r0, @intCast(nr), @intCast(cols));
                }
            }
            lw.data = dst;
            lw.row_scales = rs;
            return lw;
        }
        const dst: [*]u8 = @ptrCast(self.arena.alloc_raw(@as(u64, rows) * (cols / 2)));
        const sc = self.arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
        if (scales.replay) {
            lw.global_scale = scales.next();
            lw.data = dst;
            lw.scales = sc;
            return lw;
        }
        const info = sf.lookup(name);
        tiger.assert(info.byte_length == raw_bytes);
        var free_b: u64 = 0;
        var tot_b: u64 = 0;
        _ = cuda.q4_cuda_get_mem_info(&free_b, &tot_b);
        if (free_b > raw_bytes + 64 * 1024 * 1024) {
            var tmp_dev: ?*anyopaque = null;
            tiger.assert_cuda(cuda.q4_cuda_malloc(&tmp_dev, @intCast(raw_bytes)));
            defer _ = cuda.q4_cuda_free(tmp_dev.?);
            sf.copy_to_device(info, tmp_dev.?, raw_bytes);
            lw.global_scale = cuda.q4_pack_bf16_to_nvfp4(tmp_dev.?, @ptrCast(dst), sc, d_amax, @intCast(rows), @intCast(cols));
        } else {
            const chunk_rows: u32 = @intCast(@min(@as(u64, rows), stage_bytes / (@as(u64, cols) * 2)));
            tiger.assert(chunk_rows > 0);
            const raw_slice = sf.data_slice(info);
            tiger.assert(raw_slice.len == @as(usize, rows) * cols * 2);
            var amax: f32 = 0.0;
            var bi: usize = 0;
            while (bi + 1 < raw_slice.len) : (bi += 2) {
                const bits: u16 = std.mem.readInt(u16, raw_slice[bi..][0..2], .little);
                const f: f32 = @bitCast(@as(u32, bits) << 16);
                if (!std.math.isNan(f)) {
                    const af = @abs(f);
                    if (af > amax) amax = af;
                }
            }
            const global_scale: f32 = if (amax > 1e-12) (amax / (6.0 * 448.0)) else 1.0;
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += chunk_rows) {
                const nr = @min(chunk_rows, rows - r0);
                const nb = @as(usize, nr) * cols * 2;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(raw_slice.ptr + @as(usize, r0) * cols * 2), nb));
                cuda.q4_pack_bf16_to_nvfp4_with_scale(
                    d_stage,
                    @ptrCast(dst + @as(usize, r0) * (cols / 2)),
                    sc + @as(usize, r0) * (cols / 16),
                    @intCast(nr),
                    @intCast(cols),
                    global_scale,
                );
            }
            lw.global_scale = global_scale;
        }
        scales.record(lw.global_scale);
        lw.data = dst;
        lw.scales = sc;
        return lw;
    }
};

fn format_dense_cache_path(buf: []u8, model_dir: []const u8, mode: constants.QuantMode, has_mtp: bool, mtp_on_host: bool, embed_on_host: bool) [*:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/qwen4-dense-{s}{s}{s}.cache", .{
        model_dir,
        mode.name(),
        if (!has_mtp) "" else if (mtp_on_host) "-mtphost" else "-mtp",
        if (!embed_on_host) "-evram" else "",
    }) catch unreachable;
    buf[s.len] = 0;
    return @ptrCast(buf[0 .. s.len + 1].ptr);
}

fn format_dense_cache_tmp_path(buf: []u8, path: []const u8) [*:0]const u8 {
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}.tmp.{d}", .{ path, tiger.getpid() }) catch unreachable;
    buf[s.len] = 0;
    return @ptrCast(buf[0 .. s.len + 1].ptr);
}

fn try_open_dense_cache_header(path_z: [*:0]const u8, exp: *const DenseCacheHeader, scales: *ScaleTracker) bool {
    const fd = tiger.open(path_z, tiger.O_RDONLY);
    if (fd < 0) return false;
    defer _ = tiger.close(fd);

    const fsz = tiger.lseek(fd, 0, tiger.SEEK_END);
    if (fsz < @as(i64, @intCast(dense_cache_header_page + exp.arena_bytes))) return false;
    if (tiger.lseek(fd, 0, tiger.SEEK_SET) != 0) return false;

    var page: [dense_cache_header_page]u8 align(8) = undefined;
    if (!tiger.read_fd_exact(fd, &page)) return false;

    const hdr: *const DenseCacheHeader = @ptrCast(@alignCast(&page[0]));
    if (!std.mem.eql(u8, &hdr.magic, &dense_cache_magic)) return false;
    if (hdr.version != dense_cache_version) return false;
    if (hdr.quant_mode != exp.quant_mode) return false;
    if (hdr.embed_on_host != exp.embed_on_host) return false;
    if (hdr.has_mtp != exp.has_mtp) return false;
    if (hdr.host_layer_mask != exp.host_layer_mask) return false;
    if (hdr.sf_file_bytes != exp.sf_file_bytes) return false;
    if (hdr.sf_header_hash != exp.sf_header_hash) return false;
    if (hdr.arena_bytes != exp.arena_bytes) return false;
    if (hdr.scale_count > dense_cache_max_scales) return false;

    const sc_bytes = @as(usize, hdr.scale_count) * @sizeOf(f32);
    if (sc_bytes > 0) {
        @memcpy(std.mem.asBytes(&scales.values)[0..sc_bytes], page[@sizeOf(DenseCacheHeader)..][0..sc_bytes]);
    }
    scales.replay = true;
    scales.count = 0;
    scales.expected = hdr.scale_count;
    return true;
}

fn load_dense_arena_from_cache(path_z: [*:0]const u8, arena_dev: [*]u8, arena_bytes: u64, pinned_bounce: ?[*]u8) void {
    var fd = tiger.open(path_z, tiger.O_RDONLY | tiger.O_DIRECT);
    var use_dio = true;
    if (fd < 0) {
        fd = tiger.open(path_z, tiger.O_RDONLY);
        use_dio = false;
    }
    tiger.assert(fd >= 0);
    defer _ = tiger.close(fd);

    // Double-buffered 2 x 16 MiB ping-pong inside SafetensorsFile's 64 MiB pinned bounce buffer:
    // overlaps pread(chunk i+1) with cudaMemcpyAsync H2D(chunk i) on independent CUDA streams.
    const chunk_cap: usize = 16 * 1024 * 1024;
    var owned_buf: ?*anyopaque = null;
    const base_buf: [*]u8 = if (pinned_bounce) |b| b else blk: {
        tiger.assert(tiger.posix_memalign(&owned_buf, 4096, 2 * chunk_cap) == 0 and owned_buf != null);
        break :blk @ptrCast(owned_buf.?);
    };
    defer if (owned_buf) |p| tiger.free(p);
    const bufs = [2][*]u8{ base_buf, base_buf + chunk_cap };

    var streams = [2]?*anyopaque{ null, null };
    tiger.assert_cuda(cuda.q4_cuda_stream_create(&streams[0]));
    tiger.assert_cuda(cuda.q4_cuda_stream_create(&streams[1]));
    defer {
        _ = cuda.q4_cuda_stream_destroy(streams[0].?);
        _ = cuda.q4_cuda_stream_destroy(streams[1].?);
    }

    var done: u64 = 0;
    var chunk_idx: usize = 0;
    while (done < arena_bytes) : (chunk_idx += 1) {
        const slot = chunk_idx & 1;
        if (chunk_idx >= 2) {
            tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[slot].?));
        }
        const rem = arena_bytes - done;
        const n: u64 = @min(rem, @as(u64, chunk_cap));
        const read_n: usize = if (use_dio) @intCast(tiger.align_up_u64(n, 4096)) else @intCast(n);
        const foff: i64 = @intCast(@as(u64, dense_cache_header_page) + done);
        const buf = bufs[slot];
        var got: usize = 0;
        while (got < @as(usize, @intCast(n))) {
            const r = tiger.pread(fd, buf + got, read_n - got, foff + @as(i64, @intCast(got)));
            if (r < 0) {
                if (tiger.get_errno() == tiger.EINTR) continue;
                @panic("Failed reading dense weight cache");
            }
            if (r == 0) break;
            got += @intCast(r);
        }
        tiger.assert(got >= @as(usize, @intCast(n)));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d_async(@ptrCast(arena_dev + @as(usize, @intCast(done))), @ptrCast(buf), @intCast(n), streams[slot]));
        done += n;
    }
    tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[0].?));
    tiger.assert_cuda(cuda.q4_cuda_stream_sync(streams[1].?));
}

fn save_dense_arena_to_cache(
    tmp_path_z: [*:0]const u8,
    final_path_z: [*:0]const u8,
    hdr: *const DenseCacheHeader,
    scales: []const f32,
    arena_dev: [*]const u8,
    arena_bytes: u64,
    pinned_bounce: ?[*]u8,
) void {
    const fd = tiger.open(tmp_path_z, tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC, @as(u32, 0o644));
    if (fd < 0) return;

    var ok = true;
    var page: [dense_cache_header_page]u8 align(8) = @splat(0);
    @memcpy(page[0..@sizeOf(DenseCacheHeader)], std.mem.asBytes(hdr));
    const sc_bytes = scales.len * @sizeOf(f32);
    if (sc_bytes > 0) {
        @memcpy(page[@sizeOf(DenseCacheHeader)..][0..sc_bytes], std.mem.sliceAsBytes(scales));
    }
    if (!tiger.write_fd_exact(fd, &page)) ok = false;

    const chunk_cap: usize = 32 * 1024 * 1024;
    var owned_buf: ?*anyopaque = null;
    const buf: [*]u8 = if (pinned_bounce) |b| b else blk: {
        tiger.assert(tiger.posix_memalign(&owned_buf, 4096, chunk_cap) == 0 and owned_buf != null);
        break :blk @ptrCast(owned_buf.?);
    };
    defer if (owned_buf) |p| tiger.free(p);

    var done: u64 = 0;
    while (ok and done < arena_bytes) {
        const n: usize = @intCast(@min(arena_bytes - done, @as(u64, chunk_cap)));
        tiger.assert_cuda(cuda.q4_cuda_memcpy_d2h(@ptrCast(buf), @ptrCast(arena_dev + @as(usize, @intCast(done))), n));
        if (!tiger.write_fd_exact(fd, buf[0..n])) {
            ok = false;
            break;
        }
        done += n;
    }
    if (ok) {
        // Pad file to 4K boundary for O_DIRECT reads!
        const rem_pad: usize = @intCast((4096 - (arena_bytes & 4095)) & 4095);
        if (rem_pad > 0) {
            var zpad: [4096]u8 = @splat(0);
            if (!tiger.write_fd_exact(fd, zpad[0..rem_pad])) ok = false;
        }
    }
    _ = tiger.close(fd);
    if (ok) {
        if (tiger.rename(tmp_path_z, final_path_z) != 0) {
            _ = tiger.unlink(tmp_path_z);
        }
    } else {
        _ = tiger.unlink(tmp_path_z);
    }
}

pub inline fn is_layer_on_host(mask: u64, layer: u32) bool {
    return (mask & (@as(u64, 1) << @intCast(layer))) != 0;
}

fn hc_vram_bytes(has_inject: bool, dense_kind: constants.WeightKind) u64 {
    var b: u64 = tiger.align_up_u64(constants.hc_dim * 2, constants.vram_alignment_bytes);
    b += constants.linear_weight_vram_bytes(constants.hc_lowrank, constants.hc_dim, dense_kind);
    b += constants.linear_weight_vram_bytes(constants.hc_dim, constants.hc_lowrank, dense_kind);
    if (has_inject) {
        b += tiger.align_up_u64(@as(u64, constants.hc_count) * constants.hc_dim * 2, constants.vram_alignment_bytes);
    }
    return b;
}

pub fn compute_vram_bytes(
    dense_kind: constants.WeightKind,
    embed_on_host: bool,
    has_mtp: bool,
    mtp_on_host: bool,
    host_layer_mask: u64,
) u64 {
    var total: u64 = 0;

    if (!embed_on_host) {
        total += tiger.align_up_u64(@as(u64, constants.vocab_size) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
    }
    total += constants.linear_weight_vram_bytes(constants.vocab_size, constants.hidden_dim, dense_kind);
    total += hc_vram_bytes(false, dense_kind);

    // Layer-1 PLE projections
    total += tiger.align_up_u64(@as(u64, constants.hc_dim) * constants.ple_embed_dim * 2, constants.vram_alignment_bytes);
    total += tiger.align_up_u64(@as(u64, constants.hidden_dim) * constants.ple_embed_dim * 2, constants.vram_alignment_bytes);
    total += 3 * tiger.align_up_u64(constants.hc_dim * 2, constants.vram_alignment_bytes);
    total += tiger.align_up_u64(@as(u64, constants.hc_dim) * constants.ple_conv_kernel * 2, constants.vram_alignment_bytes);

    var l: u32 = 0;
    while (l < constants.layer_count) : (l += 1) {
        total += 2 * hc_vram_bytes(true, dense_kind);
        if (constants.is_full_attn_layer(l)) {
            total += constants.linear_weight_vram_bytes(constants.qsa_qgate_dim, constants.hidden_dim, dense_kind);
            total += constants.linear_weight_vram_bytes(constants.qsa_kv_dim, constants.hidden_dim, dense_kind);
            total += constants.linear_weight_vram_bytes(constants.qsa_kv_dim, constants.hidden_dim, dense_kind);
            total += constants.linear_weight_vram_bytes(constants.hidden_dim, constants.qsa_q_dim, dense_kind);
            total += 2 * tiger.align_up_u64(constants.qsa_head_dim * 2, constants.vram_alignment_bytes);
            total += tiger.align_up_u64(@as(u64, constants.idx_qk_dim) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
            total += 2 * tiger.align_up_u64(constants.idx_head_dim * 2, constants.vram_alignment_bytes);
        } else {
            total += constants.linear_weight_vram_bytes(constants.gdn_conv_dim, constants.hidden_dim, dense_kind);
            total += constants.linear_weight_vram_bytes(constants.gdn_value_dim, constants.hidden_dim, dense_kind);
            total += 2 * tiger.align_up_u64(@as(u64, constants.gdn_num_v_heads) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
            total += tiger.align_up_u64(@as(u64, constants.gdn_conv_dim) * constants.gdn_conv_kernel * 2, constants.vram_alignment_bytes);
            total += 2 * tiger.align_up_u64(constants.gdn_num_v_heads * 4, constants.vram_alignment_bytes);
            total += tiger.align_up_u64(constants.gdn_head_dim * 2, constants.vram_alignment_bytes);
            total += constants.linear_weight_vram_bytes(constants.hidden_dim, constants.gdn_value_dim, dense_kind);
        }
        // Router + Shared Expert
        total += tiger.align_up_u64(@as(u64, constants.expert_count) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
        total += constants.linear_weight_vram_bytes(constants.shared_intermediate_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.shared_intermediate_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.hidden_dim, constants.shared_intermediate_dim, dense_kind);
        total += tiger.align_up_u64(constants.hidden_dim * 2, constants.vram_alignment_bytes);

        if (!is_layer_on_host(host_layer_mask, l)) {
            total += constants.expert_layer_vram_bytes();
        }
    }

    if (has_mtp) {
        total += tiger.align_up_u64(constants.hidden_dim * 2, constants.vram_alignment_bytes);
        total += tiger.align_up_u64(constants.hc_dim * 2, constants.vram_alignment_bytes);
        total += 2 * constants.linear_weight_vram_bytes(constants.hidden_dim, constants.hidden_dim, dense_kind);
        total += hc_vram_bytes(false, dense_kind);
        total += 2 * hc_vram_bytes(true, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.qsa_qgate_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.qsa_kv_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.qsa_kv_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.hidden_dim, constants.qsa_q_dim, dense_kind);
        total += 2 * tiger.align_up_u64(constants.qsa_head_dim * 2, constants.vram_alignment_bytes);
        total += tiger.align_up_u64(@as(u64, constants.idx_qk_dim) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
        total += 2 * tiger.align_up_u64(constants.idx_head_dim * 2, constants.vram_alignment_bytes);
        total += tiger.align_up_u64(@as(u64, constants.expert_count) * constants.hidden_dim * 2, constants.vram_alignment_bytes);
        total += constants.linear_weight_vram_bytes(constants.shared_intermediate_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.shared_intermediate_dim, constants.hidden_dim, dense_kind);
        total += constants.linear_weight_vram_bytes(constants.hidden_dim, constants.shared_intermediate_dim, dense_kind);
        total += tiger.align_up_u64(constants.hidden_dim * 2, constants.vram_alignment_bytes);
        if (!mtp_on_host) {
            total += constants.expert_layer_vram_bytes();
        }
    }

    return total;
}

fn plan_host_layers(base_vram_bytes: u64, reserve_bytes: u64) u64 {
    var free_bytes: u64 = 0;
    var total_bytes: u64 = 0;
    tiger.assert_cuda(cuda.q4_cuda_get_mem_info(&free_bytes, &total_bytes));

    // Keep safety headroom (~320 MiB) for CUDA driver/graphs/cuBLAS/Bank-B decode cache
    var headroom: u64 = 320 * 1024 * 1024;
    if (tiger.getenv("SQUID_QWEN4_HEADROOM_MB")) |v| {
        if (std.fmt.parseInt(u64, std.mem.span(v), 10)) |mb| headroom = mb * 1024 * 1024 else |_| {}
    }

    const needed_fixed = base_vram_bytes + reserve_bytes + headroom;
    var vram_for_experts: u64 = if (free_bytes > needed_fixed) (free_bytes - needed_fixed) else 0;

    // Optional explicit cap on VRAM MoE layers (e.g. SQUID_QWEN4_VRAM_LAYERS=10)
    var max_vram_layers: u32 = constants.layer_count;
    if (tiger.getenv("SQUID_QWEN4_VRAM_LAYERS")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |n| max_vram_layers = @min(n, constants.layer_count) else |_| {}
    }

    const per_layer = constants.expert_layer_vram_bytes();
    var mask: u64 = (@as(u64, 1) << constants.layer_count) - 1;
    var placed: u32 = 0;

    // Place layers in VRAM starting from Layer 0.. (Layer 0 in VRAM also gives maximum time for
    // Layer 1's async NVMe PLE prefetch? Actually Layer 0 on host gives MORE overlap time for PLE!
    // Wait: Layers 3, 7, 11, ... or Layers 2..13 in VRAM is ideal so Layer 0 overlaps PLE cleanly!)
    var l: u32 = 2;
    while (l < constants.layer_count and placed < max_vram_layers) : (l += 1) {
        if (vram_for_experts >= per_layer) {
            mask &= ~(@as(u64, 1) << @intCast(l));
            vram_for_experts -= per_layer;
            placed += 1;
        } else break;
    }
    // If space still remains (big GPU), place layers 0 and 1 too
    if (placed < max_vram_layers and vram_for_experts >= per_layer) {
        mask &= ~(@as(u64, 1) << 0);
        vram_for_experts -= per_layer;
        placed += 1;
    }
    if (placed < max_vram_layers and vram_for_experts >= per_layer) {
        mask &= ~(@as(u64, 1) << 1);
        vram_for_experts -= per_layer;
        placed += 1;
    }
    return mask;
}

fn parse_json_i64(text: []const u8, key: []const u8) ?i64 {
    const idx = std.mem.indexOf(u8, text, key) orelse return null;
    var p = idx + key.len;
    while (p < text.len and (text[p] == ' ' or text[p] == ':' or text[p] == '\t')) p += 1;
    const start = p;
    if (p < text.len and text[p] == '-') p += 1;
    while (p < text.len and text[p] >= '0' and text[p] <= '9') p += 1;
    if (p == start) return null;
    return std.fmt.parseInt(i64, text[start..p], 10) catch null;
}

fn parse_json_f32(text: []const u8, key: []const u8) ?f32 {
    const idx = std.mem.indexOf(u8, text, key) orelse return null;
    var p = idx + key.len;
    while (p < text.len and (text[p] == ' ' or text[p] == ':' or text[p] == '\t')) p += 1;
    const start = p;
    while (p < text.len) {
        const c = text[p];
        if ((c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E') p += 1 else break;
    }
    if (p == start) return null;
    return std.fmt.parseFloat(f32, text[start..p]) catch null;
}
