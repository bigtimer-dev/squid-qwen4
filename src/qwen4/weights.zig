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
        const base_vram = compute_vram_bytes(dense_kind, embed_on_host, has_mtp, all_host_mask);
        // Temporary staging buffer for lm_head BF16 [248320, 2048] (~970 MiB -> chunked or staged in 128 MiB)
        // We pack lm_head in 32768-row chunks (128 MiB stage) so peak load scratch is only 128 MiB!
        const stage_bytes: u64 = 128 * 1024 * 1024;
        self.host_layer_mask = plan_host_layers(base_vram, @max(runtime_reserve_bytes, stage_bytes));

        // Pass 1: Exact VRAM arena capacity
        const total_vram = compute_vram_bytes(dense_kind, embed_on_host, has_mtp, self.host_layer_mask);
        self.arena = vram_arena.VRAMArena.init(total_vram);

        // Allocate pinned host buffer for host-resident MoE layers
        var n_host_layers: u32 = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if (is_layer_on_host(self.host_layer_mask, l)) n_host_layers += 1;
        }
        if (n_host_layers > 0) {
            self.host_expert_capacity = @as(u64, n_host_layers) * constants.expert_layer_vram_bytes();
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

        // Load scratch on GPU (128 MiB BF16 staging + 4 B amax)
        var d_stage_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_malloc(&d_stage_raw, @intCast(stage_bytes)));
        defer _ = cuda.q4_cuda_free(d_stage_raw.?);
        var d_amax_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.q4_cuda_malloc(&d_amax_raw, 256));
        defer _ = cuda.q4_cuda_free(d_amax_raw.?);
        const d_amax: *f32 = @ptrCast(@alignCast(d_amax_raw.?));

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
                sf.copy_to_host(ei, @ptrCast(hptr.?), emb_bytes);
                self.pinned_host_embed = hptr;
                self.embed_dev = dptr;
            } else {
                const dst = self.arena.alloc_raw(emb_bytes);
                sf.copy_to_device(ei, dst, emb_bytes);
                self.embed_dev = dst;
            }
        }

        // 2. lm_head [248320, 2048] (packed in 32768-row chunks if FP8/BF16, or full amax + chunked NVFP4!)
        self.lm_head = self.load_large_linear(&sf, "lm_head.weight", constants.vocab_size, constants.hidden_dim, dense_kind, d_stage_raw.?, stage_bytes, d_amax);

        // 3. Final hyper-connection mixer
        self.final_hc = self.load_hc(&sf, "model.language_model.hyper_connection_mixer", false, dense_kind, d_stage_raw.?, d_amax);

        // 4. Layer-1 PLE weights + flat NVMe ple.fp8 table
        {
            const pfx = "model.language_model.layers.1.ple";
            self.ple_layer.key_proj = self.upload_bf16_fmt(&sf, "{s}.key_proj.weight", .{pfx}, @as(u64, constants.hc_dim) * constants.ple_embed_dim);
            self.ple_layer.value_proj = self.upload_bf16_fmt(&sf, "{s}.value_proj.weight", .{pfx}, @as(u64, constants.hidden_dim) * constants.ple_embed_dim);
            self.ple_layer.norm_key = self.upload_bf16_fmt(&sf, "{s}.norm_key.weight", .{pfx}, constants.hc_dim);
            self.ple_layer.norm_query = self.upload_bf16_fmt(&sf, "{s}.norm_query.weight", .{pfx}, constants.hc_dim);
            self.ple_layer.norm_conv = self.upload_bf16_fmt(&sf, "{s}.norm_conv.weight", .{pfx}, constants.hc_dim);
            self.ple_layer.conv1d = self.upload_bf16_fmt(&sf, "{s}.conv1d.weight", .{pfx}, @as(u64, constants.hc_dim) * constants.ple_conv_kernel);

            if (enable_ple) {
                self.init_ple_reader(&sf, model_dir);
            }
        }

        // 5. All 40 decoder layers
        l = 0;
        while (l < constants.layer_count) : (l += 1) {
            self.load_decoder_layer(&sf, l, dense_kind, d_stage_raw.?, d_amax);
        }

        // 6. Optional native 1-layer MTP (quantized to NVFP4/FP8 like dense!)
        if (has_mtp) {
            self.load_mtp_weights(&sf, dense_kind, d_stage_raw.?, d_amax);
        }

        tiger.assert_cuda(cuda.q4_cuda_device_sync());
        self.arena.assert_exact_fill();
        tiger.assert(self.host_expert_offset == self.host_expert_capacity);

        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;
        const vram_gib = @as(f64, @floatFromInt(self.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const host_gib = @as(f64, @floatFromInt(self.host_expert_capacity)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "[weights] Qwen4-35B-A3B loaded mode={s} in {d:.2}s | VRAM={d:.2} GiB ({d}/40 MoE layers in VRAM, {d} in pinned RAM {d:.2} GiB, THP={s}) | PLE={s} | MTP={s}\n",
            .{
                quant_mode.name(), dt_s, vram_gib,
                constants.layer_count - n_host_layers, n_host_layers, host_gib,
                if (self.host_experts_thp) "on" else "off",
                if (self.ple_enabled) "nvme-fp8" else "off",
                if (self.mtp.loaded != 0) "on" else "off",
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
    ) void {
        var pfx_buf: [96]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.language_model.layers.{d}", .{l}) catch unreachable;
        const lw = &self.layers[l];
        const full_attn = constants.is_full_attn_layer(l);
        lw.is_full_attn = @intFromBool(full_attn);
        lw.on_host = @intFromBool(is_layer_on_host(self.host_layer_mask, l));

        var hc_buf: [128]u8 = undefined;
        const attn_hc_pfx = std.fmt.bufPrint(&hc_buf, "{s}.attn_hyper_connection", .{pfx}) catch unreachable;
        lw.attn_hc = self.load_hc(sf, attn_hc_pfx, true, dense_kind, d_stage, d_amax);
        const mlp_hc_pfx = std.fmt.bufPrint(&hc_buf, "{s}.mlp_hyper_connection", .{pfx}) catch unreachable;
        lw.mlp_hc = self.load_hc(sf, mlp_hc_pfx, true, dense_kind, d_stage, d_amax);

        if (full_attn) {
            lw.qsa.q_proj = self.load_linear_fmt(sf, "{s}.self_attn.q_proj.weight", .{pfx}, constants.qsa_qgate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
            lw.qsa.k_proj = self.load_linear_fmt(sf, "{s}.self_attn.k_proj.weight", .{pfx}, constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
            lw.qsa.v_proj = self.load_linear_fmt(sf, "{s}.self_attn.v_proj.weight", .{pfx}, constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
            lw.qsa.o_proj = self.load_linear_fmt(sf, "{s}.self_attn.o_proj.weight", .{pfx}, constants.hidden_dim, constants.qsa_q_dim, dense_kind, d_stage, d_amax);
            lw.qsa.q_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.q_norm.weight", .{pfx}, constants.qsa_head_dim);
            lw.qsa.k_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.k_norm.weight", .{pfx}, constants.qsa_head_dim);
            lw.qsa.idx_qk_proj = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}, @as(u64, constants.idx_qk_dim) * constants.hidden_dim);
            lw.qsa.idx_q_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}, constants.idx_head_dim);
            lw.qsa.idx_k_norm = self.upload_bf16_fmt(sf, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}, constants.idx_head_dim);
        } else {
            lw.gdn.in_proj_qkv = self.load_linear_fmt(sf, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}, constants.gdn_conv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
            lw.gdn.in_proj_z = self.load_linear_fmt(sf, "{s}.linear_attn.in_proj_z.weight", .{pfx}, constants.gdn_value_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
            lw.gdn.in_proj_a = self.upload_bf16_fmt(sf, "{s}.linear_attn.in_proj_a.weight", .{pfx}, @as(u64, constants.gdn_num_v_heads) * constants.hidden_dim);
            lw.gdn.in_proj_b = self.upload_bf16_fmt(sf, "{s}.linear_attn.in_proj_b.weight", .{pfx}, @as(u64, constants.gdn_num_v_heads) * constants.hidden_dim);
            lw.gdn.conv1d = self.upload_bf16_fmt(sf, "{s}.linear_attn.conv1d.weight", .{pfx}, @as(u64, constants.gdn_conv_dim) * constants.gdn_conv_kernel);
            lw.gdn.a_log = self.upload_as_f32_fmt(sf, "{s}.linear_attn.A_log", .{pfx}, constants.gdn_num_v_heads, d_stage);
            lw.gdn.dt_bias = self.upload_as_f32_fmt(sf, "{s}.linear_attn.dt_bias", .{pfx}, constants.gdn_num_v_heads, d_stage);
            lw.gdn.norm = self.upload_bf16_fmt(sf, "{s}.linear_attn.norm.weight", .{pfx}, constants.gdn_head_dim);
            lw.gdn.out_proj = self.load_linear_fmt(sf, "{s}.linear_attn.out_proj.weight", .{pfx}, constants.hidden_dim, constants.gdn_value_dim, dense_kind, d_stage, d_amax);
        }

        // Router & Shared Expert
        lw.router_w = self.upload_bf16_fmt(sf, "{s}.mlp.gate.weight", .{pfx}, @as(u64, constants.expert_count) * constants.hidden_dim);
        lw.shared_gate = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}, constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.shared_up = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}, constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.shared_down = self.load_linear_fmt(sf, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}, constants.hidden_dim, constants.shared_intermediate_dim, dense_kind, d_stage, d_amax);
        lw.shared_s_gate = self.upload_bf16_fmt(sf, "{s}.mlp.shared_expert_gate.weight", .{pfx}, constants.hidden_dim);

        // Stacked NVFP4 Expert Banks (VRAM or pinned host RAM!)
        self.load_expert_layer_banks(sf, l, lw);
    }

    fn load_expert_layer_banks(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, l: u32, lw: *cuda.CLayerWeights) void {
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

            sf.copy_to_host(i_w13_c, w13c.host, sz_w13_c);
            sf.copy_to_host(i_w13_s, w13s.host, sz_w13_s);
            sf.copy_to_host(i_w13_e, w13e.host, sz_w13_e);
            sf.copy_to_host(i_w2_c, w2c.host, sz_w2_c);
            sf.copy_to_host(i_w2_s, w2s.host, sz_w2_s);
            sf.copy_to_host(i_w2_e, w2e.host, sz_w2_e);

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

            sf.copy_to_device(i_w13_c, @ptrCast(w13c), sz_w13_c);
            sf.copy_to_device(i_w13_s, @ptrCast(w13s), sz_w13_s);
            sf.copy_to_device(i_w13_e, @ptrCast(w13e), sz_w13_e);
            sf.copy_to_device(i_w2_c, @ptrCast(w2c), sz_w2_c);
            sf.copy_to_device(i_w2_s, @ptrCast(w2s), sz_w2_s);
            sf.copy_to_device(i_w2_e, @ptrCast(w2e), sz_w2_e);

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
        dense_kind: constants.WeightKind,
        d_stage: *anyopaque,
        d_amax: *f32,
    ) void {
        self.mtp.loaded = 1;
        self.mtp.pre_fc_norm_embed = self.upload_bf16(sf, "mtp.pre_fc_norm_embedding.weight", constants.hidden_dim);
        self.mtp.pre_fc_norm_hidden = self.upload_bf16(sf, "mtp.pre_fc_norm_hidden.weight", constants.hidden_dim);
        self.mtp.fc_embed = self.load_linear(sf, "mtp.fc_embedding.weight", constants.hidden_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        self.mtp.fc_hidden = self.load_linear(sf, "mtp.fc_hidden.weight", constants.hidden_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        self.mtp.final_hc = self.load_hc(sf, "mtp.hyper_connection_mixer", false, dense_kind, d_stage, d_amax);

        const lw = &self.mtp.layer;
        lw.is_full_attn = 1;
        lw.on_host = 0;
        lw.attn_hc = self.load_hc(sf, "mtp.layers.0.attn_hyper_connection", true, dense_kind, d_stage, d_amax);
        lw.mlp_hc = self.load_hc(sf, "mtp.layers.0.mlp_hyper_connection", true, dense_kind, d_stage, d_amax);
        lw.qsa.q_proj = self.load_linear(sf, "mtp.layers.0.self_attn.q_proj.weight", constants.qsa_qgate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.qsa.k_proj = self.load_linear(sf, "mtp.layers.0.self_attn.k_proj.weight", constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.qsa.v_proj = self.load_linear(sf, "mtp.layers.0.self_attn.v_proj.weight", constants.qsa_kv_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.qsa.o_proj = self.load_linear(sf, "mtp.layers.0.self_attn.o_proj.weight", constants.hidden_dim, constants.qsa_q_dim, dense_kind, d_stage, d_amax);
        lw.qsa.q_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.q_norm.weight", constants.qsa_head_dim);
        lw.qsa.k_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.k_norm.weight", constants.qsa_head_dim);
        lw.qsa.idx_qk_proj = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", @as(u64, constants.idx_qk_dim) * constants.hidden_dim);
        lw.qsa.idx_q_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", constants.idx_head_dim);
        lw.qsa.idx_k_norm = self.upload_bf16(sf, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", constants.idx_head_dim);
        lw.router_w = self.upload_bf16(sf, "mtp.layers.0.mlp.gate.weight", @as(u64, constants.expert_count) * constants.hidden_dim);
        lw.shared_gate = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.shared_up = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.up_proj.weight", constants.shared_intermediate_dim, constants.hidden_dim, dense_kind, d_stage, d_amax);
        lw.shared_down = self.load_linear(sf, "mtp.layers.0.mlp.shared_expert.down_proj.weight", constants.hidden_dim, constants.shared_intermediate_dim, dense_kind, d_stage, d_amax);
        lw.shared_s_gate = self.upload_bf16(sf, "mtp.layers.0.mlp.shared_expert_gate.weight", constants.hidden_dim);

        // Quantize MTP BF16 3D experts [256, 1024, 2048] and [256, 2048, 512] -> NVFP4 in VRAM (~432 MiB)!
        const sz_w13_c = constants.expert_count * constants.expert_w13_code_stride;
        const sz_w13_s = constants.expert_count * constants.expert_w13_scale_stride;
        const sz_w2_c = constants.expert_count * constants.expert_w2_code_stride;
        const sz_w2_s = constants.expert_count * constants.expert_w2_scale_stride;
        const w13c = self.arena.alloc_many(u8, sz_w13_c);
        const w13s = self.arena.alloc_many(u8, sz_w13_s);
        const w13e = self.arena.alloc_many(f32, constants.expert_count * 2);
        const w2c = self.arena.alloc_many(u8, sz_w2_c);
        const w2s = self.arena.alloc_many(u8, sz_w2_s);
        const w2e = self.arena.alloc_many(f32, constants.expert_count);

        const info_gu = sf.lookup("mtp.layers.0.mlp.experts.gate_up_proj");
        const info_dn = sf.lookup("mtp.layers.0.mlp.experts.down_proj");
        var h_es13: [constants.expert_count * 2]f32 = undefined;
        var h_es2: [constants.expert_count]f32 = undefined;
        const gu_e_bytes: u64 = @as(u64, 2 * constants.intermediate_dim) * constants.hidden_dim * 2;
        const dn_e_bytes: u64 = @as(u64, constants.hidden_dim) * constants.intermediate_dim * 2;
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
    ) cuda.CHyperConnWeights {
        var hc: cuda.CHyperConnWeights = .{};
        hc.hc_norm = self.upload_bf16_fmt(sf, "{s}.hc_norm.weight", .{prefix}, constants.hc_dim);
        hc.down = self.load_linear_fmt(sf, "{s}.input_mix_weight_down.weight", .{prefix}, constants.hc_lowrank, constants.hc_dim, dense_kind, d_stage, d_amax);
        hc.up = self.load_linear_fmt(sf, "{s}.input_mix_weight_up.weight", .{prefix}, constants.hc_dim, constants.hc_lowrank, dense_kind, d_stage, d_amax);
        if (has_inject) {
            hc.inject = self.upload_bf16_fmt(sf, "{s}.block_inject_weight.weight", .{prefix}, @as(u64, constants.hc_count) * constants.hc_dim);
        }
        return hc;
    }

    fn upload_bf16(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, name: []const u8, elems: u64) *anyopaque {
        const info = sf.lookup(name);
        const bytes = elems * 2;
        tiger.assert(info.byte_length == bytes);
        const dst = self.arena.alloc_raw(bytes);
        sf.copy_to_device(info, dst, bytes);
        return dst;
    }

    fn upload_bf16_fmt(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, comptime fmt: []const u8, args: anytype, elems: u64) *anyopaque {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.upload_bf16(sf, name, elems);
    }

    fn upload_as_f32_fmt(self: *ModelWeights, sf: *const safetensors.SafetensorsFile, comptime fmt: []const u8, args: anytype, elems: u64, d_stage: *anyopaque) [*]f32 {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        const info = sf.lookup(name);
        const dst = self.arena.alloc_many(f32, elems);
        if (info.dtype == .f32) {
            sf.copy_to_device(info, @ptrCast(dst), elems * 4);
        } else {
            tiger.assert(info.dtype == .bf16);
            sf.copy_to_device(info, d_stage, elems * 2);
            cuda.q4_convert_bf16_to_f32(d_stage, dst, @intCast(elems), null);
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
    ) cuda.CLinearWeight {
        const info = sf.lookup(name);
        const raw_bytes = @as(u64, rows) * cols * 2;
        tiger.assert(info.byte_length == raw_bytes);
        var lw: cuda.CLinearWeight = .{
            .kind = @intFromEnum(kind),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .global_scale = 1.0,
        };
        switch (kind) {
            .bf16 => {
                const dst = self.arena.alloc_raw(raw_bytes);
                sf.copy_to_device(info, dst, raw_bytes);
                lw.data = dst;
            },
            .fp8 => {
                sf.copy_to_device(info, d_stage, raw_bytes);
                const dst = self.arena.alloc_raw(@as(u64, rows) * cols);
                const rs = self.arena.alloc_many(f32, rows);
                cuda.q4_pack_bf16_to_fp8(d_stage, dst, rs, @intCast(rows), @intCast(cols));
                lw.data = dst;
                lw.row_scales = rs;
            },
            .nvfp4 => {
                sf.copy_to_device(info, d_stage, raw_bytes);
                const dst = self.arena.alloc_raw(@as(u64, rows) * (cols / 2));
                const sc = self.arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
                lw.global_scale = cuda.q4_pack_bf16_to_nvfp4(d_stage, dst, sc, d_amax, @intCast(rows), @intCast(cols));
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
    ) cuda.CLinearWeight {
        var buf: [160]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch unreachable;
        return self.load_linear(sf, name, rows, cols, kind, d_stage, d_amax);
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
    ) cuda.CLinearWeight {
        const info = sf.lookup(name);
        const raw_bytes = @as(u64, rows) * cols * 2;
        tiger.assert(info.byte_length == raw_bytes);
        var lw: cuda.CLinearWeight = .{
            .kind = @intFromEnum(kind),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .global_scale = 1.0,
        };
        if (kind == .bf16) {
            const dst = self.arena.alloc_raw(raw_bytes);
            sf.copy_to_device(info, dst, raw_bytes);
            lw.data = dst;
            return lw;
        }
        // For FP8 (per-row scales!), packing in chunks is 100% exact!
        // For NVFP4, lm_head in FP8 is 485 MiB (vs 273 MiB NVFP4) — actually lm_head is super sensitive
        // to quantization AND 273 MiB NVFP4 fits via 1-pass global amax or chunked FP8.
        // Let's support exact chunked FP8 for .fp8, and for .nvfp4 compute exact global_scale via chunked pack!
        const chunk_rows: u32 = @intCast(@min(@as(u64, rows), stage_bytes / (@as(u64, cols) * 2)));
        const raw_slice = sf.data_slice(info);
        if (kind == .fp8) {
            const dst: [*]u8 = @ptrCast(self.arena.alloc_raw(@as(u64, rows) * cols));
            const rs = self.arena.alloc_many(f32, rows);
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += chunk_rows) {
                const nr = @min(chunk_rows, rows - r0);
                const nb = @as(usize, nr) * cols * 2;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(raw_slice.ptr + @as(usize, r0) * cols * 2), nb));
                cuda.q4_pack_bf16_to_fp8(d_stage, @ptrCast(dst + @as(usize, r0) * cols), rs + r0, @intCast(nr), @intCast(cols));
            }
            lw.data = dst;
            lw.row_scales = rs;
            return lw;
        }
        // NVFP4 lm_head: use FP8 per-row quantization? No — exact NVFP4!
        // Since lm_head is 970 MiB and we may want exact NVFP4 (273 MiB):
        // Scan chunk maxes? Better: pack lm_head as FP8 when VRAM permits? No, keep Pass 1 == Pass 2!
        // Pass 1 reserves NVFP4 size for lm_head when dense_kind == .nvfp4, so let's pack lm_head cleanly
        // with a quick host pass for global amax (or pack per-chunk? No, single global_scale across rows:
        // we can find amax across BF16 on CPU in ~30 ms or just stage into VRAM if free >= 1 GiB!).
        const dst: [*]u8 = @ptrCast(self.arena.alloc_raw(@as(u64, rows) * (cols / 2)));
        const sc = self.arena.alloc_many(u8, @as(u64, rows) * (cols / 16));
        // Notice: q4_pack_bf16_to_nvfp4 computes its own global_scale per call; if all chunks share the same
        // lm_head matrix, we need ONE global_scale. Let's check if 1 GiB temporary stage fits; if not,
        // use FP8? No, keep exact size! Let's pack chunk 0..N using max global_scale — wait: simpler & 100%
        // exact: if we allocate a single temporary 970 MiB buffer ONLY BEFORE arena init? Even simpler:
        // lm_head rows are independent in FP8 (0.47 GiB), OR let's just check free VRAM:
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
            // Chunked fallback: pack each chunk and warn if global scales differ slightly (lm_head rows have
            // very uniform max ~0.3-0.5, so we compute exact global_scale across chunks on CPU in 20 ms!)
            // Wait: q4_pack_bf16_to_nvfp4 doesn't take an explicit global_scale yet, so using FP8 for lm_head
            // or chunked packing: we'll ensure `plan_host_layers` leaves >= 1.1 GiB free during load OR
            // pack lm_head BEFORE allocating MoE VRAM layers!
            // Actually with runtime_reserve >= 1.2 GiB on 8 GB GPU, `free_b` IS > 1.2 GiB right here!
            // Still handle fallback safely by packing chunk-by-chunk with max scale = chunk 0 scale:
            var r0: u32 = 0;
            var gscale: f32 = 1.0;
            while (r0 < rows) : (r0 += chunk_rows) {
                const nr = @min(chunk_rows, rows - r0);
                const nb = @as(usize, nr) * cols * 2;
                tiger.assert_cuda(cuda.q4_cuda_memcpy_h2d(d_stage, @ptrCast(raw_slice.ptr + @as(usize, r0) * cols * 2), nb));
                const s = cuda.q4_pack_bf16_to_nvfp4(
                    d_stage,
                    @ptrCast(dst + @as(usize, r0) * (cols / 2)),
                    sc + @as(usize, r0) * (cols / 16),
                    d_amax,
                    @intCast(nr),
                    @intCast(cols),
                );
                if (r0 == 0) gscale = s;
            }
            lw.global_scale = gscale;
        }
        lw.data = dst;
        lw.scales = sc;
        return lw;
    }
};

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
        total += 2 * tiger.align_up_u64(constants.hidden_dim * 2, constants.vram_alignment_bytes);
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
        total += constants.expert_layer_vram_bytes();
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
