const std = @import("std");
const core = @import("core");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena_alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena_alloc);

    var url: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "-o")) {
            if (i + 1 >= args.len) {
                std.debug.print("usage: stv <huggingface-url> [-o out.json]\n", .{});
                std.process.exit(1);
            }
            i += 1;
            out_path = args[i];
        } else if (url == null) {
            url = args[i];
        }
    }

    const input = url orelse {
        std.debug.print("usage: stv <huggingface-url> [-o out.json]\n", .{});
        std.process.exit(1);
    };

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: []const u8 = "unknown error";
    const json = core.visualize(arena, init.io, input, &err_msg) catch |err| {
        std.debug.print("error: {s} ({t})\n", .{ err_msg, err });
        std.process.exit(2);
    };

    if (out_path) |path| {
        try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = path, .data = json });
        std.debug.print("wrote {d} bytes to {s}\n", .{ json.len, path });
    } else {
        var stdout_buf: [4096]u8 = undefined;
        var w = std.Io.File.stdout().writer(init.io, &stdout_buf);
        try w.interface.writeAll(json);
        try w.interface.writeAll("\n");
        try w.interface.flush();
    }
}
