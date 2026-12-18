const std = @import("std");
const http = @import("dusty");

pub const ModelRef = struct {
    org: []const u8,
    name: []const u8,
    revision: []const u8,
};

pub const ModelInfo = struct {
    files: []const []const u8,
};

/// True for the Hugging Face hosts, ignoring case and any userinfo/port.
fn isHfHost(host: []const u8) bool {
    var h = host;
    if (std.mem.lastIndexOfScalar(u8, h, '@')) |at| h = h[at + 1 ..];
    if (std.mem.indexOfScalar(u8, h, ':')) |colon| h = h[0..colon];
    return std.ascii.eqlIgnoreCase(h, "huggingface.co") or std.ascii.eqlIgnoreCase(h, "hf.co");
}

/// Parses a Hugging Face model reference out of user input.
/// Accepts: "org/name", "https://huggingface.co/org/name",
/// "huggingface.co/org/name", ".../org/name/tree/rev",
/// ".../org/name/resolve/rev/file", "hf.co/org/name".
pub fn parseModelRef(input: []const u8) !ModelRef {
    var rest = std.mem.trim(u8, input, " \t\r\n");
    if (rest.len == 0) return error.InvalidUrl;

    if (std.mem.indexOf(u8, rest, "://")) |scheme_end| {
        const scheme = rest[0..scheme_end];
        if (!std.ascii.eqlIgnoreCase(scheme, "https") and !std.ascii.eqlIgnoreCase(scheme, "http"))
            return error.InvalidUrl;
        rest = rest[scheme_end + 3 ..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return error.InvalidUrl;
        if (!isHfHost(rest[0..slash])) return error.InvalidHost;
        rest = rest[slash + 1 ..];
    } else if (std.mem.indexOfScalar(u8, rest, '/')) |slash| {
        // Scheme-less input: strip a leading host segment when present.
        if (isHfHost(rest[0..slash])) rest = rest[slash + 1 ..];
    }

    if (std.mem.indexOfAny(u8, rest, "?#")) |i| rest = rest[0..i];
    rest = std.mem.trim(u8, rest, "/");

    var segs: [8][]const u8 = undefined;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, rest, '/');
    while (it.next()) |s| {
        if (s.len == 0) continue;
        if (n >= segs.len) break;
        segs[n] = s;
        n += 1;
    }
    if (n < 2) return error.InvalidUrl;

    var revision: []const u8 = "main";
    if (n >= 3 and
        (std.mem.eql(u8, segs[2], "tree") or std.mem.eql(u8, segs[2], "resolve") or
            std.mem.eql(u8, segs[2], "blob") or std.mem.eql(u8, segs[2], "commits")))
    {
        if (n < 4) return error.InvalidUrl; // dangling /tree & co. with no revision
        revision = segs[3];
    }

    return .{ .org = segs[0], .name = segs[1], .revision = revision };
}

pub fn apiUrl(arena: std.mem.Allocator, ref: ModelRef) ![]const u8 {
    if (std.mem.eql(u8, ref.revision, "main")) {
        return std.fmt.allocPrint(arena, "https://huggingface.co/api/models/{f}/{f}", .{
            std.fmt.alt(std.Uri.Component{ .raw = ref.org }, .formatEscaped),
            std.fmt.alt(std.Uri.Component{ .raw = ref.name }, .formatEscaped),
        });
    }
    return std.fmt.allocPrint(arena, "https://huggingface.co/api/models/{f}/{f}/revision/{f}", .{
        std.fmt.alt(std.Uri.Component{ .raw = ref.org }, .formatEscaped),
        std.fmt.alt(std.Uri.Component{ .raw = ref.name }, .formatEscaped),
        std.fmt.alt(std.Uri.Component{ .raw = ref.revision }, .formatEscaped),
    });
}

pub fn resolveUrl(arena: std.mem.Allocator, ref: ModelRef, file: []const u8) ![]const u8 {
    const prefix = try std.fmt.allocPrint(arena, "https://huggingface.co/{f}/{f}/resolve/{f}/", .{
        std.fmt.alt(std.Uri.Component{ .raw = ref.org }, .formatEscaped),
        std.fmt.alt(std.Uri.Component{ .raw = ref.name }, .formatEscaped),
        std.fmt.alt(std.Uri.Component{ .raw = ref.revision }, .formatEscaped),
    });
    // Escape each segment separately so subdirectory shards keep their '/'
    // separators (escaping the whole file would encode them as %2F).
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(arena, prefix);
    var it = std.mem.splitScalar(u8, file, '/');
    var first = true;
    while (it.next()) |seg| {
        if (!first) try out.append(arena, '/');
        first = false;
        const escaped = try std.fmt.allocPrint(arena, "{f}", .{
            std.fmt.alt(std.Uri.Component{ .raw = seg }, .formatEscaped),
        });
        try out.appendSlice(arena, escaped);
    }
    return out.toOwnedSlice(arena);
}

/// Fetches the model metadata from the HF API: the repo file list.
pub fn fetchModelInfo(arena: std.mem.Allocator, client: *http.Client, ref: ModelRef) !ModelInfo {
    const url = try apiUrl(arena, ref);
    var response = try client.fetch(url, .{});
    defer response.deinit();

    switch (response.status()) {
        .ok => {},
        .not_found => return error.ModelNotFound,
        .unauthorized, .forbidden => return error.ModelGated,
        else => return error.HttpError,
    }

    const body = try response.body() orelse return error.InvalidResponse;
    const parsed = std.json.parseFromSlice(std.json.Value, arena, body, .{}) catch
        return error.InvalidResponse;
    if (parsed.value != .object) return error.InvalidResponse;
    const root = parsed.value.object;

    var files: std.ArrayList([]const u8) = .empty;
    if (root.get("siblings")) |sib| {
        if (sib == .array) {
            for (sib.array.items) |entry| {
                if (entry != .object) continue;
                const rf = entry.object.get("rfilename") orelse continue;
                if (rf != .string) continue;
                try files.append(arena, try arena.dupe(u8, rf.string));
            }
        }
    }

    return .{
        .files = try files.toOwnedSlice(arena),
    };
}

/// Picks the safetensors shard files out of a repo file listing.
/// Prefers files starting with "model" (model.safetensors, model-00001-of-00004.safetensors);
/// falls back to any .safetensors file.
pub fn pickShards(arena: std.mem.Allocator, files: []const []const u8) ![]const []const u8 {
    var model_prefixed: std.ArrayList([]const u8) = .empty;
    var any: std.ArrayList([]const u8) = .empty;
    for (files) |f| {
        if (!std.mem.endsWith(u8, f, ".safetensors")) continue;
        try any.append(arena, f);
        const base = std.fs.path.basename(f);
        if (std.mem.startsWith(u8, base, "model")) try model_prefixed.append(arena, f);
    }
    const chosen = if (model_prefixed.items.len > 0) model_prefixed.items else any.items;
    std.mem.sort([]const u8, chosen, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return arena.dupe([]const u8, chosen);
}
