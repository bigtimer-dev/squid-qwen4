// squid-qwen4 — TigerStyle Zig + CUDA + AVX-512 VNNI Inference Engine for Qwen/Qwen4-35B-A3B.
const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const dflash2_mod = @import("dflash2.zig");
const engine_mod = @import("engine.zig");
const loop4hc_mod = @import("loop4hc.zig");
const lora_mod = @import("lora.zig");
const server_mod = @import("server.zig");
const tiger = @import("../tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");
const weights_mod = @import("weights.zig");

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 3) {
        print_usage();
        return 1;
    }

    const cmd = std.mem.span(argv[1]);
    const model_dir = std.mem.span(argv[2]);

    var mode_str: []const u8 = "nvfp4";
    var kv_str: []const u8 = "q4";
    var host: []const u8 = "127.0.0.1";
    var model_name: []const u8 = "qwen4-35b-a3b";
    var prompt_text: []const u8 = "Write a concise Python function to compute the nth Fibonacci number.";
    var prompt_file: []const u8 = "";
    var effort: []const u8 = "high";
    var prior_path: []const u8 = "";
    var cache_dir: []const u8 = "";
    var no_prefix_disk: bool = false;
    var port: u16 = 8080;
    var ctx: u32 = 65536;
    var max_tokens: u32 = if (std.mem.eql(u8, cmd, "serve")) 16384 else 128;
    var runs: u32 = 3;
    var temp: f32 = if (std.mem.eql(u8, cmd, "serve")) 1.0 else 0.0;
    var top_p: f32 = 0.95;
    var top_k: i32 = 20;
    var min_p: f32 = 0.0;
    var presence_penalty: f32 = 0.0;
    var max_think_tokens: i32 = 0; // 0 = auto by effort in serve, <0 = unlimited
    var detect_think_loop: bool = true;
    var keep_history_thinking: bool = false;
    var embed_host: bool = true;
    var kv_basin: bool = false;
    var mtp_k: u32 = 0;
    var mtp_vocab: u32 = 98304;
    var use_lookup: bool = false;
    var enable_ple: bool = true;
    var raw_prompt: bool = false;
    var loop_cfg: loop4hc_mod.Loop4HCConfig = .{};
    var dflash2_cfg: dflash2_mod.DFlash2Config = .{};
    var dflash2_mode_str: []const u8 = "nvfp4";
    var lora_cfg: lora_mod.LoraConfig = .{};
    var image_paths: [vision_mod.images_per_request_max][]const u8 = @splat("");
    var image_count: usize = 0;

    var i: usize = 3;
    while (i < argv.len) : (i += 1) {
        const a = std.mem.span(argv[i]);
        if (std.mem.eql(u8, a, "--mode") and i + 1 < argv.len) { i += 1; mode_str = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--kv") and i + 1 < argv.len) { i += 1; kv_str = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--ctx") and i + 1 < argv.len) { i += 1; ctx = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 65536; }
        else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < argv.len) { i += 1; max_tokens = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 128; }
        else if (std.mem.eql(u8, a, "--runs") and i + 1 < argv.len) { i += 1; runs = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 3; }
        else if (std.mem.eql(u8, a, "--prompt") and i + 1 < argv.len) { i += 1; prompt_text = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--prompt-file") and i + 1 < argv.len) { i += 1; prompt_file = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--image") and i + 1 < argv.len) {
            i += 1;
            if (image_count < image_paths.len) {
                image_paths[image_count] = std.mem.span(argv[i]);
                image_count += 1;
            }
        }
        else if (std.mem.eql(u8, a, "--effort") and i + 1 < argv.len) { i += 1; effort = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--prior") and i + 1 < argv.len) { i += 1; prior_path = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--cache-dir") and i + 1 < argv.len) { i += 1; cache_dir = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--no-prefix-disk")) { no_prefix_disk = true; }
        else if (std.mem.eql(u8, a, "--host") and i + 1 < argv.len) { i += 1; host = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--port") and i + 1 < argv.len) { i += 1; port = std.fmt.parseInt(u16, std.mem.span(argv[i]), 10) catch 8080; }
        else if (std.mem.eql(u8, a, "--model-name") and i + 1 < argv.len) { i += 1; model_name = std.mem.span(argv[i]); }
        else if (std.mem.eql(u8, a, "--temp") and i + 1 < argv.len) { i += 1; temp = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 0.0; }
        else if (std.mem.eql(u8, a, "--top-p") and i + 1 < argv.len) { i += 1; top_p = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 0.95; }
        else if (std.mem.eql(u8, a, "--top-k") and i + 1 < argv.len) { i += 1; top_k = std.fmt.parseInt(i32, std.mem.span(argv[i]), 10) catch 20; }
        else if (std.mem.eql(u8, a, "--min-p") and i + 1 < argv.len) { i += 1; min_p = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 0.0; }
        else if (std.mem.eql(u8, a, "--presence-penalty") and i + 1 < argv.len) { i += 1; presence_penalty = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 0.0; }
        else if (std.mem.eql(u8, a, "--max-think-tokens") and i + 1 < argv.len) { i += 1; max_think_tokens = std.fmt.parseInt(i32, std.mem.span(argv[i]), 10) catch 0; }
        else if (std.mem.eql(u8, a, "--no-think-loop-guard")) { detect_think_loop = false; }
        else if (std.mem.eql(u8, a, "--keep-history-thinking")) { keep_history_thinking = true; }
        else if (std.mem.eql(u8, a, "--kv-basin")) { kv_basin = true; }
        else if (std.mem.eql(u8, a, "--embed-vram")) { embed_host = false; }
        else if (std.mem.eql(u8, a, "--mtp")) {
            if (i + 1 < argv.len) {
                const nxt = std.mem.span(argv[i + 1]);
                if (nxt.len > 0 and nxt[0] >= '0' and nxt[0] <= '9') {
                    mtp_k = std.fmt.parseInt(u32, nxt, 10) catch 1;
                    i += 1;
                } else {
                    mtp_k = 1;
                }
            } else {
                mtp_k = 1;
            }
        }
        else if (std.mem.eql(u8, a, "--mtp-vocab") and i + 1 < argv.len) { i += 1; mtp_vocab = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 98304; }
        else if (std.mem.eql(u8, a, "--lookup")) { use_lookup = true; }
        else if (std.mem.eql(u8, a, "--no-lookup")) { use_lookup = false; }
        else if (std.mem.eql(u8, a, "--no-ple")) { enable_ple = false; }
        else if (std.mem.eql(u8, a, "--raw")) { raw_prompt = true; }
        else if (std.mem.eql(u8, a, "--loop4hc") and i + 1 < argv.len) {
            i += 1;
            loop_cfg.ckpt_path = std.mem.span(argv[i]);
            if (loop_cfg.num_passes <= 1) loop_cfg.num_passes = 3;
        }
        else if (std.mem.eql(u8, a, "--loop-passes") and i + 1 < argv.len) {
            i += 1;
            const p = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 3;
            loop_cfg.num_passes = @min(@max(p, 1), loop4hc_mod.max_passes);
        }
        else if (std.mem.eql(u8, a, "--loop-prompt-split")) { loop_cfg.prompt_split = true; }
        else if (std.mem.eql(u8, a, "--loop-uniform")) { loop_cfg.prompt_split = false; }
        else if (std.mem.eql(u8, a, "--loop-cd") and i + 1 < argv.len) {
            i += 1;
            loop_cfg.cd_omega = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 0.0;
        }
        else if (std.mem.eql(u8, a, "--loop-mtp-adapter") and i + 1 < argv.len) {
            i += 1;
            loop_cfg.mtp_adapter_path = std.mem.span(argv[i]);
        }
        else if (std.mem.eql(u8, a, "--dflash2") and i + 1 < argv.len) {
            i += 1;
            dflash2_cfg.dir = std.mem.span(argv[i]);
        }
        else if (std.mem.eql(u8, a, "--dflash2-mode") and i + 1 < argv.len) {
            i += 1;
            dflash2_mode_str = std.mem.span(argv[i]);
        }
        else if (std.mem.eql(u8, a, "--dflash2-vocab") and i + 1 < argv.len) {
            i += 1;
            dflash2_cfg.lm_vocab = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch 98304;
        }
        else if (std.mem.eql(u8, a, "--dflash2-k") and i + 1 < argv.len) {
            i += 1;
            const dk = std.fmt.parseInt(u32, std.mem.span(argv[i]), 10) catch dflash2_mod.gamma;
            dflash2_cfg.max_draft_k = @min(@max(dk, 1), dflash2_mod.gamma);
            dflash2_cfg.adaptive_k = false;
        }
        else if (std.mem.eql(u8, a, "--dflash2-no-adaptive")) {
            dflash2_cfg.adaptive_k = false;
        }
        else if (std.mem.eql(u8, a, "--lora") and i + 1 < argv.len) {
            i += 1;
            lora_cfg.path = std.mem.span(argv[i]);
        }
        else if (std.mem.eql(u8, a, "--lora-scale") and i + 1 < argv.len) {
            i += 1;
            lora_cfg.scale = std.fmt.parseFloat(f32, std.mem.span(argv[i])) catch 1.0;
        }
        else {
            tiger.print_stderr("[main] warning: unrecognized argument '{s}' ignored\n", .{a});
        }
    }

    const qmode: constants.QuantMode = if (std.mem.eql(u8, mode_str, "exact")) .exact
        else if (std.mem.eql(u8, mode_str, "fp8")) .fp8
        else .nvfp4;
    const kv_fmt: constants.KVFormat = if (std.mem.eql(u8, kv_str, "bf16")) .bf16
        else if (std.mem.eql(u8, kv_str, "fp8")) .fp8
        else .q4;

    tiger.assert_cuda(cuda.q4_cuda_set_device(0));

    // Fast standalone vision encoder test (skips loading 35B text weights!)
    if (std.mem.eql(u8, cmd, "vision-test")) {
        if (image_count == 0) {
            tiger.print_stderr("[vision-test] --image <PATH> is required\n", .{});
            return 1;
        }
        return run_vision_test(model_dir, image_paths[0..image_count]);
    }

    dflash2_cfg.mode = if (std.mem.eql(u8, dflash2_mode_str, "exact")) .exact
        else if (std.mem.eql(u8, dflash2_mode_str, "fp8")) .fp8
        else .nvfp4;
    // DFlash 2 supersedes native 1-layer MTP unless the user explicitly passed both (avoid wasting 520 MiB VRAM/RAM!)
    const load_mtp: bool = (mtp_k > 0) and !dflash2_cfg.is_active();
    const use_spec: bool = load_mtp or use_lookup or dflash2_cfg.is_active();
    const runtime_reserve = engine_mod.Engine.predict_total_reserve_vram_bytes(ctx, kv_fmt, kv_basin, load_mtp, use_spec, loop_cfg, dflash2_cfg, lora_cfg);
    var weights: weights_mod.ModelWeights = .{};
    if (!weights.load(model_dir, qmode, embed_host, load_mtp, enable_ple, runtime_reserve)) {
        return 1;
    }
    defer weights.deinit();

    var tok: tokenizer_mod.Tokenizer = .{};
    if (!tok.load(model_dir)) {
        return 1;
    }
    defer tok.deinit();

    const prefix_override: ?[]const u8 = if (no_prefix_disk) "" else if (cache_dir.len > 0) cache_dir else null;
    var eng: engine_mod.Engine = .{};
    eng.init(&weights, model_dir, ctx, kv_fmt, kv_basin, true, prior_path, if (load_mtp) mtp_k else 0, mtp_vocab, use_lookup, loop_cfg, dflash2_cfg, lora_cfg, prefix_override);
    defer eng.deinit();

    if (std.mem.eql(u8, cmd, "serve")) {
        server_mod.run_server(&eng, &tok, .{
            .host = host,
            .port = port,
            .model_name = model_name,
            .default_effort = effort,
            .default_temperature = temp,
            .default_top_p = top_p,
            .default_top_k = top_k,
            .default_min_p = min_p,
            .default_presence_penalty = presence_penalty,
            .default_max_tokens = max_tokens,
            .default_max_think_tokens = max_think_tokens,
            .detect_think_loop = detect_think_loop,
            .keep_history_thinking = keep_history_thinking,
        });
        return 0;
    }

    // Encode prompt (optionally loaded from --prompt-file for long-context / needle tests)
    var prompt_file_buf: []u8 = &.{};
    defer if (prompt_file_buf.len > 0) tiger.free_host_slice(u8, prompt_file_buf);
    if (prompt_file.len > 0) {
        var pbuf: [1024]u8 = undefined;
        tiger.assert(prompt_file.len < pbuf.len);
        @memcpy(pbuf[0..prompt_file.len], prompt_file);
        pbuf[prompt_file.len] = 0;
        const fd = tiger.open(@ptrCast(pbuf[0..prompt_file.len :0]), tiger.O_RDONLY, @as(u32, 0));
        if (fd < 0) {
            tiger.print_stderr("[main] failed to open --prompt-file {s}\n", .{prompt_file});
            return 1;
        }
        defer _ = tiger.close(fd);
        const fsize = tiger.lseek(fd, 0, tiger.SEEK_END);
        tiger.assert(fsize > 0);
        _ = tiger.lseek(fd, 0, tiger.SEEK_SET);
        prompt_file_buf = tiger.alloc_host_zeroed(u8, @intCast(fsize));
        tiger.assert(tiger.read_fd_exact(fd, prompt_file_buf));
        prompt_text = prompt_file_buf;
    }

    // Load optional CLI --image files
    var cli_img_bufs: [vision_mod.images_per_request_max][]u8 = @splat(&.{});
    defer for (cli_img_bufs[0..image_count]) |b| {
        if (b.len > 0) tiger.free_host_slice(u8, b);
    };
    var cli_imgs: [vision_mod.images_per_request_max]vision_mod.ImageRef = @splat(.{});
    var cli_parts: [vision_mod.images_per_request_max + 1]tokenizer_mod.Tokenizer.ContentPart = @splat(.{});
    var cli_parts_len: usize = 0;
    if (image_count > 0) {
        if (eng.vision.max_tokens == 0) {
            tiger.print_stderr("[main] vision is disabled or insufficient scratch\n", .{});
            return 1;
        }
        for (image_paths[0..image_count], 0..) |ipath, idx| {
            const bytes = load_file_bytes(ipath) orelse {
                tiger.print_stderr("[main] failed to read --image {s}\n", .{ipath});
                return 1;
            };
            cli_img_bufs[idx] = bytes;
            const dims = switch (vision_mod.probe(bytes)) {
                .ok => |d| d,
                .unsupported => {
                    tiger.print_stderr("[main] unsupported image format: {s}\n", .{ipath});
                    return 1;
                },
                .broken => {
                    tiger.print_stderr("[main] broken or oversized image: {s}\n", .{ipath});
                    return 1;
                },
            };
            const pl = vision_mod.plan(dims.w, dims.h, eng.vision.max_tokens);
            cli_imgs[idx] = .{
                .hash = tiger.hash_bytes_u64(bytes),
                .bytes = bytes,
                .w = dims.w,
                .h = dims.h,
                .tw = pl.tw,
                .th = pl.th,
                .gw = pl.gw,
                .gh = pl.gh,
                .mw = pl.mw,
                .mh = pl.mh,
                .tokens = pl.tokens,
            };
            cli_parts[cli_parts_len] = .{ .is_image = true, .image_idx = @intCast(idx) };
            cli_parts_len += 1;
        }
        cli_parts[cli_parts_len] = .{ .is_image = false, .text = prompt_text };
        cli_parts_len += 1;
    }

    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();
    const prompt_ids = tiger.alloc_host_zeroed(i32, @max(@as(usize, 131_072), @as(usize, ctx)));
    defer tiger.free_host_slice(i32, prompt_ids);
    var n_prompt: usize = 0;
    if (raw_prompt) {
        tok.encode_segment(prompt_text, true, &scratch, prompt_ids, &n_prompt);
    } else if (image_count > 0) {
        const msgs = [_]tokenizer_mod.Tokenizer.ChatMessage{
            .{ .role = "user", .content = prompt_text, .parts = cli_parts[0..cli_parts_len] },
        };
        n_prompt = tok.render_chat_tokens_with_tools_and_images(&msgs, &.{}, cli_imgs[0..image_count], effort, true, &scratch, prompt_ids);
    } else {
        const msgs = [_]tokenizer_mod.Tokenizer.ChatMessage{
            .{ .role = "user", .content = prompt_text },
        };
        n_prompt = tok.render_chat_tokens(&msgs, effort, true, &scratch, prompt_ids);
    }

    const PrintCtx = struct {
        tok: *const tokenizer_mod.Tokenizer,
        print: bool,
        fn cb(raw: *anyopaque, id: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.print) {
                const s = self.tok.token_bytes(id);
                if (s.len > 0) _ = tiger.write(1, s.ptr, s.len);
            }
            return true;
        }
    };

    if (std.mem.eql(u8, cmd, "generate")) {
        var pctx: PrintCtx = .{ .tok = &tok, .print = true };
        const st = eng.generate_with_images(
            prompt_ids[0..n_prompt],
            cli_imgs[0..image_count],
            max_tokens,
            .{
                .temperature = temp,
                .top_p = top_p,
                .top_k = top_k,
                .min_p = min_p,
                .presence_penalty = presence_penalty,
                .max_think_tokens = if (max_think_tokens > 0) @intCast(max_think_tokens) else 0,
                .detect_think_loop = detect_think_loop,
            },
            tok.id_im_end,
            @ptrCast(&pctx),
            PrintCtx.cb,
        );
        if (st.vision_error) {
            tiger.print_stderr("[main] vision encoding failed\n", .{});
            return 1;
        }
        const dtps = if (st.decode_ms > 0.0) (@as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms) else 0.0;
        const ptps = if (st.prefill_ms > 0.0) (@as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / st.prefill_ms) else 0.0;
        if (st.spec_steps > 0) {
            const acc = if (st.total_drafts > 0) (@as(f64, @floatFromInt(st.total_accepted)) * 100.0 / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            const dl = @as(f64, @floatFromInt(st.total_accepted + st.spec_steps)) / @as(f64, @floatFromInt(st.spec_steps));
            tiger.print_stdout("\n\n[stats] prompt={d} tok ({d:.1} ms, {d:.1} tok/s) | gen={d} tok ({d:.1} ms, {d:.2} tok/s) | spec={d}/{d} ({d:.1}% acc, dl={d:.2}, lookup={d}/{d})\n", .{
                st.prompt_tokens, st.prefill_ms, ptps, st.generated_tokens, st.decode_ms, dtps,
                st.total_accepted, st.total_drafts, acc, dl, st.lookup_steps, st.spec_steps,
            });
        } else {
            tiger.print_stdout("\n\n[stats] prompt={d} tok ({d:.1} ms, {d:.1} tok/s) | gen={d} tok ({d:.1} ms, {d:.2} tok/s)\n", .{
                st.prompt_tokens, st.prefill_ms, ptps, st.generated_tokens, st.decode_ms, dtps,
            });
        }
        return 0;
    }

    if (std.mem.eql(u8, cmd, "longctx")) {
        // Measure true cold prefill at each sweep length without cross-length PrefixStore hits
        eng.prefix_store.enabled = false;
        const sweep = [_]u32{ 1024, 8192, 32768, 65536 };
        var pctx: PrintCtx = .{ .tok = &tok, .print = false };
        const synth = tiger.alloc_host_zeroed(i32, ctx);
        defer tiger.free_host_slice(i32, synth);
        for (synth, 0..) |*t, idx| t.* = @intCast(1000 + (idx % 4096));
        for (sweep) |plen| {
            if (plen + 64 > ctx) break;
            eng.reset_state();
            const st = eng.generate(synth[0..plen], 64, .{ .temperature = 0.0 }, tok.id_im_end, @ptrCast(&pctx), PrintCtx.cb);
            const ptps = if (st.prefill_ms > 0.0) (@as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / st.prefill_ms) else 0.0;
            const dtps = if (st.decode_ms > 0.0) (@as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms) else 0.0;
            tiger.print_stdout("[longctx ctx={d:6}] prefill={d:7.1} ms ({d:6.1} tok/s) | decode={d:6.1} ms ({d:5.2} tok/s)\n", .{
                plen, st.prefill_ms, ptps, st.decode_ms, dtps,
            });
        }
        return 0;
    }

    if (std.mem.eql(u8, cmd, "bench")) {
        var pctx: PrintCtx = .{ .tok = &tok, .print = false };
        var r: u32 = 0;
        while (r < runs) : (r += 1) {
            eng.reset_state();
            const st = eng.generate(
                prompt_ids[0..n_prompt],
                max_tokens,
                .{ .temperature = 0.0 },
                tok.id_im_end,
                @ptrCast(&pctx),
                PrintCtx.cb,
            );
            const dtps = if (st.decode_ms > 0.0) (@as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms) else 0.0;
            const ptps = if (st.prefill_ms > 0.0) (@as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / st.prefill_ms) else 0.0;
            var ple_toks: u64 = 0;
            var ple_wait_ns: u64 = 0;
            cuda.qwen4_ple_stats(&ple_toks, &ple_wait_ns);
            var cpu_reqs: u64 = 0;
            var cpu_busy_ns: u64 = 0;
            var cpu_max_ns: u64 = 0;
            cuda.q4_cpu_moe_stats(&cpu_reqs, &cpu_busy_ns, &cpu_max_ns);
            tiger.print_stdout(
                "[bench run {d}/{d}] prompt={d} ({d:.1}ms, {d:.1} tok/s) | gen={d} ({d:.1}ms, {d:.2} tok/s) | ple_wait={d:.2}ms | cpu_moe_avg={d:.1}us\n",
                .{
                    r + 1, runs, st.prompt_tokens, st.prefill_ms, ptps,
                    st.generated_tokens, st.decode_ms, dtps,
                    @as(f64, @floatFromInt(ple_wait_ns)) / 1e6,
                    if (cpu_reqs > 0) (@as(f64, @floatFromInt(cpu_busy_ns)) / @as(f64, @floatFromInt(cpu_reqs)) / 1e3) else 0.0,
                },
            );
        }
        return 0;
    }

    print_usage();
    return 1;
}

fn load_file_bytes(path: []const u8) ?[]u8 {
    var pbuf: [1024]u8 = undefined;
    if (path.len == 0 or path.len >= pbuf.len) return null;
    @memcpy(pbuf[0..path.len], path);
    pbuf[path.len] = 0;
    const fd = tiger.open(@ptrCast(pbuf[0..path.len :0]), tiger.O_RDONLY, @as(u32, 0));
    if (fd < 0) return null;
    defer _ = tiger.close(fd);
    const fsize = tiger.lseek(fd, 0, tiger.SEEK_END);
    if (fsize <= 0) return null;
    _ = tiger.lseek(fd, 0, tiger.SEEK_SET);
    const buf = tiger.alloc_host_zeroed(u8, @intCast(fsize));
    if (!tiger.read_fd_exact(fd, buf)) {
        tiger.free_host_slice(u8, buf);
        return null;
    }
    return buf;
}

fn run_vision_test(model_dir: []const u8, image_paths: []const []const u8) u8 {
    const scratch_bytes: u64 = 512 * 1024 * 1024;
    var scratch: ?*anyopaque = null;
    if (cuda.q4_cuda_malloc(&scratch, scratch_bytes) != 0 or scratch == null) {
        tiger.print_stderr("[vision-test] failed to allocate 512 MiB scratch VRAM\n", .{});
        return 1;
    }
    defer _ = cuda.q4_cuda_free(scratch.?);

    var stream: ?*anyopaque = null;
    tiger.assert_cuda(cuda.q4_cuda_stream_create(&stream));
    defer _ = cuda.q4_cuda_stream_destroy(stream.?);

    var vis: vision_mod.Vision = .{};
    vis.init(model_dir, scratch_bytes);
    defer vis.deinit();
    if (!vis.ready()) return 1;
    vis.begin_request();

    for (image_paths) |ipath| {
        const bytes = load_file_bytes(ipath) orelse {
            tiger.print_stderr("[vision-test] cannot read {s}\n", .{ipath});
            return 1;
        };
        defer tiger.free_host_slice(u8, bytes);
        const dims = switch (vision_mod.probe(bytes)) {
            .ok => |d| d,
            else => {
                tiger.print_stderr("[vision-test] invalid image {s}\n", .{ipath});
                return 1;
            },
        };
        const pl = vision_mod.plan(dims.w, dims.h, vis.max_tokens);
        const img: vision_mod.ImageRef = .{
            .hash = tiger.hash_bytes_u64(bytes),
            .bytes = bytes,
            .w = dims.w,
            .h = dims.h,
            .tw = pl.tw,
            .th = pl.th,
            .gw = pl.gw,
            .gh = pl.gh,
            .mw = pl.mw,
            .mh = pl.mh,
            .tokens = pl.tokens,
        };
        const emb = vis.embeddings(&img, scratch.?, scratch_bytes, stream) orelse return 1;
        const n_tot = @as(usize, img.tokens) * vision_mod.embed_dim;
        var sum_sq: f64 = 0.0;
        for (0..n_tot) |k| sum_sq += @as(f64, emb[k]) * @as(f64, emb[k]);
        tiger.print_stdout(
            "[vision-test] {s}: {d}x{d} -> {d}x{d} ({d}x{d} = {d} tok) | l2={d:.4} | head=[{d:.4}, {d:.4}, {d:.4}, {d:.4}]\n",
            .{ ipath, img.w, img.h, img.tw, img.th, img.mw, img.mh, img.tokens, @sqrt(sum_sq), emb[0], emb[1], emb[2], emb[3] },
        );
    }
    return 0;
}

fn print_usage() void {
    tiger.print_stderr(
        \\Usage: squid-qwen4 <generate|bench|longctx|serve|vision-test> <packed_model_dir> [options]
        \\  --mode <nvfp4|fp8|exact>   Dense quantization mode (default: nvfp4)
        \\  --kv <q4|fp8|bf16>         QSA KV cache precision (default: q4)
        \\  --kv-basin                 BasinQSA: keep cold QSA KV in mapped pinned RAM (256K-1M on 8 GB!)
        \\  --ctx <N>                  Max context tokens (default: 65536)
        \\  --max-tokens <N>           Max generated tokens (default: 128, serve: 16384)
        \\  --runs <N>                 Number of bench iterations (default: 3)
        \\  --effort <xhigh|high|low|off> Qwen4 reasoning effort (default: high)
        \\  --temp <F> --top-p <F> --top-k <N> --min-p <F> --presence-penalty <F>  Sampling defaults
        \\  --max-think-tokens <N>     Thinking token budget before forcing </think> (0=auto by effort, -1=unlimited)
        \\  --no-think-loop-guard      Disable n-gram repetition loop breaker inside <think>
        \\  --keep-history-thinking    Preserve <think> blocks from earlier user turns (default: false)
        \\  --embed-vram               Keep embed_tokens in VRAM instead of pinned host RAM
        \\  --prompt <TEXT>            Prompt for generate/bench
        \\  --prompt-file <PATH>       Load prompt text from file (for long-context / needle tests)
        \\  --image <PATH>             Image file (PNG/JPEG/WebP, repeatable) for generate/vision-test
        \\  --raw                      Skip chat template wrapper
        \\  --no-ple                   Disable NVMe PLE table (ablation/testing)
        \\  --mtp [K]                  Enable native 1-layer MTP speculative decoding (K=1..7, default 1)
        \\  --mtp-vocab <N>            Pruned MTP draft LM-head vocab rows (default: 98304; 0 = full 248320)
        \\  --dflash2 <DIR>            Enable DFlash 2 parallel block-8 speculative drafter directory
        \\  --dflash2-mode <nvfp4|fp8|exact>  DFlash 2 draft backbone quantization (default: nvfp4)
        \\  --dflash2-vocab <N>        DFlash 2 candidate LM-head vocab rows (default: 98304; 0 = full 248320)
        \\  --dflash2-k <1..7>         Pin fixed DFlash 2 verify draft width K (disables adaptive width)
        \\  --dflash2-no-adaptive      Always verify full block-8 (K=7) without confidence gating
        \\  --lookup                   Enable zero-VRAM Prompt Lookup n-gram speculative decoding
        \\  --no-lookup                Disable Prompt Lookup speculative decoding
        \\  --loop4hc <PATH>           Enable Loop4-HC v3.0 recurrent-depth sidecar (.safetensors)
        \\  --loop-passes <1|2|3>      Recurrent passes through L12..27 (default: 3 when --loop4hc is set)
        \\  --loop-prompt-split        Prompt-Split mode: T_prompt=1 -> T_gen=T (default, fast prefill)
        \\  --loop-uniform             Uniform mode: full T passes across both prompt and generation
        \\  --loop-cd <OMEGA>          Optional LoopCD-Hidden extrapolation weight (default: 0.0, e.g. 0.15)
        \\  --loop-mtp-adapter <PATH>  Optional trained Loop4-HC MTP residual adapter (.safetensors)
        \\  --lora <PATH>              Optional PEFT LoRA adapter dir or .safetensors (e.g. Pi-LoRA)
        \\  --lora-scale <F>           Multiplier on top of adapter lora_alpha/r (default: 1.0)
        \\  --prior <PATH>             Routing prior binary for decode cache
        \\  --cache-dir <DIR>          Disk directory for persistent multi-turn Prefix KV+GDN store
        \\  --no-prefix-disk           Disable disk persistence for PrefixStore (RAM-only)
        \\  --host <ADDR> --port <P>   HTTP server bind address (default: 127.0.0.1:8080)
        \\  --model-name <NAME>        Reported OpenAI model id (default: qwen4-35b-a3b)
        \\
    , .{});
}
