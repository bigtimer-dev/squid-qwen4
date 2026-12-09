const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    // Default to .fast (ReleaseFast) so plain `zig build` produces a full-speed
    // inference binary. `zig build test` defaults to .debug unless -Doptimize=... is passed.
    const user_optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: fast (default for exe), safe, small, debug",
    );
    const optimize: std.builtin.Optimize = user_optimize orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };
    const test_optimize: std.builtin.Optimize = user_optimize orelse switch (b.graph.release_mode) {
        .off => .debug,
        .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };

    const cuda_arch = b.option(
        []const u8,
        "cuda-arch",
        "CUDA SM architecture (default: 89 for Ada/RTX 4060; use 120a for Blackwell)",
    ) orelse "89";

    const cuda_path = b.option(
        []const u8,
        "cuda-path",
        "CUDA toolkit root directory (default: /opt/cuda)",
    ) orelse "/opt/cuda";

    const nvcc_bin = b.fmt("{s}/bin/nvcc", .{cuda_path});
    const cuda_lib = b.fmt("{s}/lib64", .{cuda_path});
    const gencode = b.fmt("arch=compute_{s},code=sm_{s}", .{ cuda_arch, cuda_arch });
    var sm_digits_end: usize = 0;
    while (sm_digits_end < cuda_arch.len and cuda_arch[sm_digits_end] >= '0' and cuda_arch[sm_digits_end] <= '9') {
        sm_digits_end += 1;
    }
    const cuda_sm_def = b.fmt("-DSQUID_CUDA_SM={s}", .{if (sm_digits_end > 0) cuda_arch[0..sm_digits_end] else "0"});

    const qwen4_module = b.createModule(.{
        .root_source_file = b.path("src/qwen4_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const q4_cuda_headers = [_][]const u8{
        "cuda/qwen4/config.hpp",
        "cuda/qwen4/weights.hpp",
        "cuda/qwen4/kernels.hpp",
        "cuda/qwen4/kernels_common.cuh",
        "cpu/cpu_moe_qwen4.h",
    };
    const q4_cuda_sources = [_]struct { src: []const u8, obj: []const u8 }{
        .{ .src = "cuda/qwen4/kernels_linear.cu", .obj = "q4_kernels_linear.o" },
        .{ .src = "cuda/qwen4/kernels_hc_ple.cu", .obj = "q4_kernels_hc_ple.o" },
        .{ .src = "cuda/qwen4/kernels_gdn.cu", .obj = "q4_kernels_gdn.o" },
        .{ .src = "cuda/qwen4/kernels_qsa.cu", .obj = "q4_kernels_qsa.o" },
        .{ .src = "cuda/qwen4/kernels_moe.cu", .obj = "q4_kernels_moe.o" },
        .{ .src = "cuda/qwen4/kernels_vision.cu", .obj = "q4_kernels_vision.o" },
        .{ .src = "cuda/qwen4/kernels_loop4hc.cu", .obj = "q4_kernels_loop4hc.o" },
        .{ .src = "cuda/qwen4/kernels_dflash2.cu", .obj = "q4_kernels_dflash2.o" },
        .{ .src = "cuda/qwen4/cuda_abi.cu", .obj = "q4_cuda_abi.o" },
    };
    for (q4_cuda_sources) |cu| {
        const nvcc = b.addSystemCommand(&.{
            nvcc_bin,
            "-O3",
            "--use_fast_math",
            "-std=c++20",
            cuda_sm_def,
            "-gencode",
            gencode,
            "--expt-relaxed-constexpr",
            "-I",
        });
        nvcc.addDirectoryArg(b.path("cuda/qwen4"));
        nvcc.addArg("-c");
        nvcc.addFileArg(b.path(cu.src));
        nvcc.addArg("-o");
        const obj_file = nvcc.addOutputFileArg(cu.obj);
        for (q4_cuda_headers) |hdr| nvcc.addFileInput(b.path(hdr));
        qwen4_module.addObjectFile(obj_file);
    }
    qwen4_module.addCSourceFile(.{ .file = b.path("cpu/cpu_moe_qwen4.c"), .flags = &.{ "-O3", "-std=gnu11", "-fno-strict-aliasing", "-mtune=znver4" } });
    qwen4_module.addCSourceFile(.{ .file = b.path("cpu/ple_reader.c"), .flags = &.{ "-O3", "-std=gnu11" } });
    qwen4_module.addCSourceFile(.{ .file = b.path("cpu/image_decode.c"), .flags = &.{ "-O3", "-std=gnu11" } });
    qwen4_module.addIncludePath(b.path("cpu"));
    qwen4_module.addLibraryPath(.{ .cwd_relative = cuda_lib });
    qwen4_module.linkSystemLibrary("cudart", .{});
    qwen4_module.linkSystemLibrary("cublas", .{});
    qwen4_module.linkSystemLibrary("cublasLt", .{});
    qwen4_module.linkSystemLibrary("png16", .{});
    qwen4_module.linkSystemLibrary("turbojpeg", .{});
    qwen4_module.linkSystemLibrary("webp", .{});
    qwen4_module.linkSystemLibrary("stdc++", .{});
    qwen4_module.linkSystemLibrary("m", .{});
    qwen4_module.linkSystemLibrary("pthread", .{});

    const exe = b.addExecutable(.{
        .name = "squid-qwen4",
        .root_module = qwen4_module,
    });
    b.installArtifact(exe);

    // Convenience subcommand steps
    const serve_cmd = b.addRunArtifact(exe);
    serve_cmd.step.dependOn(b.getInstallStep());
    serve_cmd.addArg("serve");
    serve_cmd.addPassthruArgs();
    const serve_step = b.step("serve", "Run OpenAI-compatible HTTP/SSE server");
    serve_step.dependOn(&serve_cmd.step);

    const bench_cmd = b.addRunArtifact(exe);
    bench_cmd.step.dependOn(b.getInstallStep());
    bench_cmd.addArg("bench");
    bench_cmd.addPassthruArgs();
    const bench_step = b.step("bench", "Run multi-iteration decode benchmark");
    bench_step.dependOn(&bench_cmd.step);

    const longctx_cmd = b.addRunArtifact(exe);
    longctx_cmd.step.dependOn(b.getInstallStep());
    longctx_cmd.addArg("longctx");
    longctx_cmd.addPassthruArgs();
    const longctx_step = b.step("longctx", "Run 1K-64K long-context scaling sweep");
    longctx_step.dependOn(&longctx_cmd.step);

    // GPU-free unit tests (`zig build test`)
    const q4_test_mod = b.createModule(.{
        .root_source_file = b.path("src/qwen4_tests.zig"),
        .target = target,
        .optimize = test_optimize,
        .link_libc = true,
    });
    q4_test_mod.addCSourceFile(.{ .file = b.path("cpu/ple_reader.c"), .flags = &.{ "-O2", "-std=gnu11" } });
    q4_test_mod.addCSourceFile(.{ .file = b.path("cpu/cpu_moe_qwen4.c"), .flags = &.{ "-O3", "-std=gnu11", "-fno-strict-aliasing", "-mtune=znver4" } });
    q4_test_mod.addCSourceFile(.{ .file = b.path("cpu/image_decode.c"), .flags = &.{ "-O2", "-std=gnu11" } });
    q4_test_mod.addIncludePath(b.path("cpu"));
    q4_test_mod.linkSystemLibrary("png16", .{});
    q4_test_mod.linkSystemLibrary("turbojpeg", .{});
    q4_test_mod.linkSystemLibrary("webp", .{});
    q4_test_mod.linkSystemLibrary("pthread", .{});
    q4_test_mod.linkSystemLibrary("m", .{});
    const q4_unit_tests = b.addTest(.{ .root_module = q4_test_mod });
    const run_q4_tests = b.addRunArtifact(q4_unit_tests);
    const test_step = b.step("test", "Run fast GPU-free Qwen4 unit tests");
    test_step.dependOn(&run_q4_tests.step);
}
