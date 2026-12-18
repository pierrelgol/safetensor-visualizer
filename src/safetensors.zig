const std = @import("std");
const http = @import("dusty");

pub const Tensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u8,
    numel: u64,
    nbytes: u64,
};

pub fn dtypeSize(dtype: []const u8) u64 {
    const table = .{
        .{ "F64", 8 },  .{ "F32", 4 },     .{ "F16", 2 },     .{ "BF16", 2 },
        .{ "I64", 8 },  .{ "I32", 4 },     .{ "I16", 2 },     .{ "I8", 1 },
        .{ "U64", 8 },  .{ "U32", 4 },     .{ "U16", 2 },     .{ "U8", 1 },
        .{ "BOOL", 1 }, .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "F8_E8M0", 1 },
    };
    inline for (table) |entry| {
        if (std.mem.eql(u8, dtype, entry[0])) return entry[1];
    }
    return 1;
}

// dusty only drains (and so reuses) a connection whose body is at most 256 KiB,
// and most shard headers fit, so the first probe asks for exactly that much.
const first_range_bytes: u64 = 256 * 1024;
const max_header_bytes: u64 = 64 * 1024 * 1024;

const HeaderProbe = union(enum) {
    json: []u8,
    needs_range_bytes: u64,
};

fn fetchHeaderJson(arena: std.mem.Allocator, client: *http.Client, url: []const u8, range_bytes: u64) !HeaderProbe {
    var headers = try http.Headers.init(arena, 2);
    try headers.put("Range", try std.fmt.allocPrint(arena, "bytes=0-{d}", .{range_bytes -| 1}));

    var response = try client.fetch(url, .{
        .headers = &headers,
        .stream = true,
        .decompress = false,
    });
    defer response.deinit();

    const is_partial = response.status() == .partial_content;
    if (!is_partial and response.status() != .ok) {
        return error.BadStatus;
    }

    var read_buffer: [32768]u8 = undefined;
    var body_reader = try response.reader(&read_buffer);
    const reader = &body_reader.interface;

    var length_prefix: [8]u8 = undefined;
    reader.readSliceAll(&length_prefix) catch return error.BadHeader;
    const header_len = std.mem.readInt(u64, &length_prefix, .little);
    if (header_len == 0 or header_len > max_header_bytes) {
        return error.BadHeader;
    }

    const needed_bytes = 8 + header_len;
    if (is_partial and needed_bytes > range_bytes) {
        return .{ .needs_range_bytes = needed_bytes };
    }

    const json_bytes = try arena.alloc(u8, @intCast(header_len));
    reader.readSliceAll(json_bytes) catch return error.BadHeader;
    return .{ .json = json_bytes };
}

/// Fetches and parses the header of a single .safetensors shard.
/// Only the first 8 + header_len bytes are read off the wire (via Range
/// requests when the server honors them), so multi-GB shards cost kilobytes.
pub fn fetchShardTensors(arena: std.mem.Allocator, client: *http.Client, url: []const u8) ![]Tensor {
    const first_probe = try fetchHeaderJson(arena, client, url, first_range_bytes);
    const json_bytes = switch (first_probe) {
        .json => |json_bytes| json_bytes,
        .needs_range_bytes => |range_bytes| switch (try fetchHeaderJson(arena, client, url, range_bytes)) {
            .json => |json_bytes| json_bytes,
            .needs_range_bytes => return error.BadHeader,
        },
    };
    return parseHeader(arena, json_bytes);
}

fn parseHeader(arena: std.mem.Allocator, json_bytes: []const u8) ![]Tensor {
    const parsed = std.json.parseFromSlice(std.json.Value, arena, json_bytes, .{}) catch
        return error.BadHeader;
    if (parsed.value != .object) return error.BadHeader;

    var tensors: std.ArrayList(Tensor) = .empty;
    var it = parsed.value.object.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (entry.value_ptr.* != .object) continue;
        const obj = entry.value_ptr.object;

        const dtype_v = obj.get("dtype") orelse continue;
        if (dtype_v != .string) continue;
        const shape_v = obj.get("shape") orelse continue;

        // Names and dtypes must be valid UTF-8: std.json serializes invalid
        // UTF-8 strings as byte arrays, which the Swift decoder rejects.
        if (!std.unicode.utf8ValidateSlice(name) or !std.unicode.utf8ValidateSlice(dtype_v.string)) continue;

        var numel: u64 = 1;
        var shape_str: std.ArrayList(u8) = .empty;
        if (shape_v == .array) {
            for (shape_v.array.items, 0..) |dim, i| {
                const d: u64 = switch (dim) {
                    // Negative dims are malformed; zero dims are valid (empty tensor).
                    .integer => |v| if (v >= 0) @intCast(v) else return error.BadHeader,
                    else => return error.BadHeader,
                };
                numel = std.math.mul(u64, numel, d) catch return error.BadHeader;
                if (i > 0) try shape_str.append(arena, 'x');
                const dim_str = try std.fmt.allocPrint(arena, "{d}", .{d});
                try shape_str.appendSlice(arena, dim_str);
            }
        }
        const dtype = dtype_v.string;
        const nbytes = std.math.mul(u64, numel, dtypeSize(dtype)) catch return error.BadHeader;
        try tensors.append(arena, .{
            .name = try arena.dupe(u8, name),
            .dtype = try arena.dupe(u8, dtype),
            .shape = try shape_str.toOwnedSlice(arena),
            .numel = numel,
            .nbytes = nbytes,
        });
    }
    return tensors.toOwnedSlice(arena);
}
