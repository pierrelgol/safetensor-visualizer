const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const dusty_dep = b.dependency("dusty", .{
        .target = target,
        .optimize = optimize,
        .tls = .ztls,
    });
    const dusty_mod = dusty_dep.module("dusty");

    // CLI test harness
    const cli_core_mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
    });
    cli_core_mod.addImport("dusty", dusty_mod);

    const exe = b.addExecutable(.{
        .name = "stv",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    exe.root_module.addImport("core", cli_core_mod);
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    const run_step = b.step("run", "Run the CLI harness");
    run_step.dependOn(&run.step);

    // Dynamic library for the Swift UI
    const dylib_core_mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    dylib_core_mod.addImport("dusty", dusty_mod);

    const dylib = b.addLibrary(.{
        .name = "safetensor_core",
        .root_module = dylib_core_mod,
        .linkage = .dynamic,
    });
    b.installArtifact(dylib);

    // Unit tests (src/tests.zig sits in src/ so it can @import siblings)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_mod.addImport("dusty", dusty_mod);

    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
