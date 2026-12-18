//! Unit tests for the Zig core: hf.zig, safetensors.zig, graph.zig.
//!
//! Everything here is deterministic and network-free. Tests go through public
//! declarations only, using an ArenaAllocator over std.testing.allocator.
//! hf.fetchModelInfo, safetensors.fetchShardTensors and core.visualize need
//! the network and are intentionally not covered.

const std = @import("std");
const hf = @import("hf.zig");
const st = @import("safetensors.zig");
const graph = @import("graph.zig");

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Builds a synthetic F32 tensor with a one-dimensional shape.
fn tensor(name: []const u8, numel: u64) st.Tensor {
    return tensorShape(name, numel, "4");
}

fn tensorShape(name: []const u8, numel: u64, shape: []const u8) st.Tensor {
    return .{
        .name = name,
        .dtype = "F32",
        .shape = shape,
        .numel = numel,
        .nbytes = numel * 4,
    };
}

fn findNode(nodes: []const graph.OutNode, name: []const u8) ?graph.OutNode {
    for (nodes) |n| {
        if (std.mem.eql(u8, n.name, name)) return n;
    }
    return null;
}

/// Validates the flattened-output invariants the UI relies on: ids are
/// sequential from 0 in preorder, the root has parent -1 at depth 0, every
/// other node's parent is an earlier node exactly one depth up, and each
/// subtree occupies a contiguous id range.
fn expectFlattenConsistent(nodes: []const graph.OutNode) !void {
    try std.testing.expect(nodes.len > 0);
    for (nodes, 0..) |n, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), n.id);
        if (i == 0) {
            try std.testing.expectEqual(@as(i64, -1), n.parent);
            try std.testing.expectEqual(@as(u32, 0), n.depth);
            continue;
        }
        try std.testing.expect(n.parent >= 0);
        const p: usize = @intCast(n.parent);
        try std.testing.expect(p < i);
        try std.testing.expectEqual(nodes[p].depth + 1, n.depth);
        // Walking parents from any node must reach the root.
        var cur = i;
        while (nodes[cur].parent >= 0) {
            cur = @intCast(nodes[cur].parent);
        }
        try std.testing.expectEqual(@as(usize, 0), cur);
    }
    // Preorder: the run of nodes after i with greater depth is exactly
    // i's subtree, so every one of them must descend from i.
    for (nodes, 0..) |n, i| {
        var j = i + 1;
        while (j < nodes.len and nodes[j].depth > n.depth) : (j += 1) {}
        for (i + 1..j) |k| {
            var cur = k;
            while (cur != i and nodes[cur].parent >= 0) {
                cur = @intCast(nodes[cur].parent);
            }
            try std.testing.expectEqual(i, cur);
        }
    }
}

// ---------------------------------------------------------------------------
// hf.parseModelRef
// ---------------------------------------------------------------------------

test "hf.parseModelRef: plain org/name" {
    const ref = try hf.parseModelRef("org/name");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("main", ref.revision);
}

test "hf.parseModelRef: https URL" {
    const ref = try hf.parseModelRef("https://huggingface.co/org/name");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("main", ref.revision);
}

test "hf.parseModelRef: http scheme is accepted" {
    const ref = try hf.parseModelRef("http://huggingface.co/org/name");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("main", ref.revision);
}

test "hf.parseModelRef: hf.co host" {
    const ref = try hf.parseModelRef("https://hf.co/org/name");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("main", ref.revision);
}

test "hf.parseModelRef: scheme-less host, case-insensitive host, and port" {
    const a = try hf.parseModelRef("huggingface.co/org/name");
    try std.testing.expectEqualStrings("org", a.org);
    try std.testing.expectEqualStrings("name", a.name);
    try std.testing.expectEqualStrings("main", a.revision);

    const b = try hf.parseModelRef("hf.co/org/name");
    try std.testing.expectEqualStrings("org", b.org);
    try std.testing.expectEqualStrings("name", b.name);

    const c = try hf.parseModelRef("HTTPS://HuggingFace.co:443/org/name");
    try std.testing.expectEqualStrings("org", c.org);
    try std.testing.expectEqualStrings("name", c.name);

    // Unsupported schemes are rejected rather than misparsed.
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("ftp://huggingface.co/org/name"));
}

test "hf.parseModelRef: /tree/main and /tree/<rev>" {
    const a = try hf.parseModelRef("https://huggingface.co/org/name/tree/main");
    try std.testing.expectEqualStrings("main", a.revision);

    const b = try hf.parseModelRef("https://huggingface.co/org/name/tree/v2.1");
    try std.testing.expectEqualStrings("org", b.org);
    try std.testing.expectEqualStrings("name", b.name);
    try std.testing.expectEqualStrings("v2.1", b.revision);

    // Extra path segments after the revision are ignored.
    const c = try hf.parseModelRef("https://huggingface.co/org/name/tree/v2.1/sub/dir");
    try std.testing.expectEqualStrings("v2.1", c.revision);

    // A dangling "/tree" with no revision is rejected.
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("https://huggingface.co/org/name/tree"));

    // A non-tree third segment never becomes the revision.
    const e = try hf.parseModelRef("https://huggingface.co/org/name/foo/bar");
    try std.testing.expectEqualStrings("main", e.revision);
}

test "hf.parseModelRef: /resolve/<rev>/file" {
    const ref = try hf.parseModelRef("https://huggingface.co/org/name/resolve/abc123/model-00001-of-00002.safetensors");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("abc123", ref.revision);
}

test "hf.parseModelRef: /blob/ and /commits/" {
    const blob = try hf.parseModelRef("https://huggingface.co/org/name/blob/main/README.md");
    try std.testing.expectEqualStrings("main", blob.revision);
    try std.testing.expectEqualStrings("org", blob.org);
    try std.testing.expectEqualStrings("name", blob.name);

    const commits = try hf.parseModelRef("https://huggingface.co/org/name/commits/dev");
    try std.testing.expectEqualStrings("dev", commits.revision);
}

test "hf.parseModelRef: query strings and fragments are stripped" {
    const q = try hf.parseModelRef("https://huggingface.co/org/name?foo=bar&x=y");
    try std.testing.expectEqualStrings("org", q.org);
    try std.testing.expectEqualStrings("name", q.name);
    try std.testing.expectEqualStrings("main", q.revision);

    const f = try hf.parseModelRef("https://huggingface.co/org/name#readme");
    try std.testing.expectEqualStrings("name", f.name);

    const both = try hf.parseModelRef("org/name?foo=bar#frag");
    try std.testing.expectEqualStrings("org", both.org);
    try std.testing.expectEqualStrings("name", both.name);

    const frag_first = try hf.parseModelRef("org/name#frag?x=y");
    try std.testing.expectEqualStrings("name", frag_first.name);

    // A query on a /tree/ URL must not leak into the revision.
    const t = try hf.parseModelRef("https://huggingface.co/org/name/tree/dev?x=1");
    try std.testing.expectEqualStrings("dev", t.revision);
}

test "hf.parseModelRef: leading/trailing whitespace is trimmed" {
    const ref = try hf.parseModelRef("  \thttps://huggingface.co/org/name\r\n ");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("main", ref.revision);
}

test "hf.parseModelRef: leading/trailing slashes are trimmed" {
    const a = try hf.parseModelRef("org/name/");
    try std.testing.expectEqualStrings("org", a.org);
    try std.testing.expectEqualStrings("name", a.name);

    const b = try hf.parseModelRef("https://huggingface.co/org/name///");
    try std.testing.expectEqualStrings("org", b.org);
    try std.testing.expectEqualStrings("name", b.name);

    const c = try hf.parseModelRef("/org/name");
    try std.testing.expectEqualStrings("org", c.org);
    try std.testing.expectEqualStrings("name", c.name);
}

test "hf.parseModelRef: invalid hosts are rejected" {
    try std.testing.expectError(error.InvalidHost, hf.parseModelRef("https://evil.com/org/name"));
    try std.testing.expectError(error.InvalidHost, hf.parseModelRef("http://evil.com/org/name"));
    // Suffix tricks must not bypass the host check.
    try std.testing.expectError(error.InvalidHost, hf.parseModelRef("https://huggingface.co.evil.com/org/name"));
    try std.testing.expectError(error.InvalidHost, hf.parseModelRef("https://evilhuggingface.co/org/name"));
}

test "hf.parseModelRef: single-segment and empty input are rejected" {
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("org"));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef(""));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("   \n\t "));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("///"));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("https://huggingface.co"));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("https://huggingface.co/org"));
    try std.testing.expectError(error.InvalidUrl, hf.parseModelRef("https://hf.co/"));
}

test "hf.parseModelRef: more than 8 path segments" {
    // Segments past the 8th are ignored on purpose: only org/name and an
    // optional /tree|resolve/<rev> prefix are meaningful, and deep
    // /resolve/ file paths must keep parsing.
    const ref = try hf.parseModelRef("https://huggingface.co/org/name/tree/rev/a/b/c/d/e/f");
    try std.testing.expectEqualStrings("org", ref.org);
    try std.testing.expectEqualStrings("name", ref.name);
    try std.testing.expectEqualStrings("rev", ref.revision);

    // Without a scheme the same truncation applies to bare segment lists.
    const bare = try hf.parseModelRef("a/b/c/d/e/f/g/h/i");
    try std.testing.expectEqualStrings("a", bare.org);
    try std.testing.expectEqualStrings("b", bare.name);
    try std.testing.expectEqualStrings("main", bare.revision);
}

// ---------------------------------------------------------------------------
// hf.pickShards
// ---------------------------------------------------------------------------

test "hf.pickShards: prefers model-prefixed files and drops other safetensors" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{ "weights.safetensors", "model.safetensors", "config.json" };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 1), shards.len);
    try std.testing.expectEqualStrings("model.safetensors", shards[0]);
}

test "hf.pickShards: keeps every shard of a sharded model, sorted" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{
        "model-00003-of-00003.safetensors",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "pytorch_model.bin",
    };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 3), shards.len);
    try std.testing.expectEqualStrings("model-00001-of-00003.safetensors", shards[0]);
    try std.testing.expectEqualStrings("model-00002-of-00003.safetensors", shards[1]);
    try std.testing.expectEqualStrings("model-00003-of-00003.safetensors", shards[2]);
}

test "hf.pickShards: falls back to any .safetensors file" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{ "pytorch_model.bin", "weights.safetensors", "config.json" };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 1), shards.len);
    try std.testing.expectEqualStrings("weights.safetensors", shards[0]);
}

test "hf.pickShards: ignores .bin and index files" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{ "model.bin", "model.safetensors.index.json", "model.safetensors" };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 1), shards.len);
    try std.testing.expectEqualStrings("model.safetensors", shards[0]);
}

test "hf.pickShards: matches the model prefix on the basename" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{ "other.safetensors", "ckpt/model.safetensors" };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 1), shards.len);
    try std.testing.expectEqualStrings("ckpt/model.safetensors", shards[0]);
}

test "hf.pickShards: result is sorted ascending" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const files = [_][]const u8{ "zeta.safetensors", "alpha.safetensors", "mid.safetensors" };
    const shards = try hf.pickShards(arena, &files);
    try std.testing.expectEqual(@as(usize, 3), shards.len);
    try std.testing.expectEqualStrings("alpha.safetensors", shards[0]);
    try std.testing.expectEqualStrings("mid.safetensors", shards[1]);
    try std.testing.expectEqualStrings("zeta.safetensors", shards[2]);
}

test "hf.pickShards: empty input yields empty output" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const shards = try hf.pickShards(arena, &[_][]const u8{});
    try std.testing.expectEqual(@as(usize, 0), shards.len);
}

// ---------------------------------------------------------------------------
// hf.apiUrl / hf.resolveUrl
// ---------------------------------------------------------------------------

test "hf.apiUrl: main revision shape" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const ref = hf.ModelRef{ .org = "bigscience", .name = "bloom", .revision = "main" };
    try std.testing.expectEqualStrings(
        "https://huggingface.co/api/models/bigscience/bloom",
        try hf.apiUrl(arena, ref),
    );
}

test "hf.apiUrl: pinned revision shape" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const ref = hf.ModelRef{ .org = "bigscience", .name = "bloom", .revision = "v1.0" };
    try std.testing.expectEqualStrings(
        "https://huggingface.co/api/models/bigscience/bloom/revision/v1.0",
        try hf.apiUrl(arena, ref),
    );
}

test "hf.apiUrl: path components are percent-escaped" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const ref = hf.ModelRef{ .org = "my org", .name = "my model", .revision = "main" };
    try std.testing.expectEqualStrings(
        "https://huggingface.co/api/models/my%20org/my%20model",
        try hf.apiUrl(arena, ref),
    );
}

test "hf.resolveUrl: main vs pinned revision shape" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const main_ref = hf.ModelRef{ .org = "bigscience", .name = "bloom", .revision = "main" };
    try std.testing.expectEqualStrings(
        "https://huggingface.co/bigscience/bloom/resolve/main/model.safetensors",
        try hf.resolveUrl(arena, main_ref, "model.safetensors"),
    );

    const pinned_ref = hf.ModelRef{ .org = "bigscience", .name = "bloom", .revision = "v1.0" };
    try std.testing.expectEqualStrings(
        "https://huggingface.co/bigscience/bloom/resolve/v1.0/model-00001-of-00002.safetensors",
        try hf.resolveUrl(arena, pinned_ref, "model-00001-of-00002.safetensors"),
    );

    // Subdirectory shards keep their '/' separators (not %2F).
    try std.testing.expectEqualStrings(
        "https://huggingface.co/bigscience/bloom/resolve/main/ckpt/model.safetensors",
        try hf.resolveUrl(arena, main_ref, "ckpt/model.safetensors"),
    );
}

// ---------------------------------------------------------------------------
// safetensors.dtypeSize
// ---------------------------------------------------------------------------

test "safetensors.dtypeSize: every known dtype" {
    const cases = .{
        .{ "F64", 8 },  .{ "F32", 4 },     .{ "F16", 2 },     .{ "BF16", 2 },
        .{ "I64", 8 },  .{ "I32", 4 },     .{ "I16", 2 },     .{ "I8", 1 },
        .{ "U64", 8 },  .{ "U32", 4 },     .{ "U16", 2 },     .{ "U8", 1 },
        .{ "BOOL", 1 }, .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "F8_E8M0", 1 },
    };
    inline for (cases) |case| {
        try std.testing.expectEqual(@as(u64, case[1]), st.dtypeSize(case[0]));
    }
}

test "safetensors.dtypeSize: unknown dtype falls back to 1" {
    try std.testing.expectEqual(@as(u64, 1), st.dtypeSize("NOPE"));
    try std.testing.expectEqual(@as(u64, 1), st.dtypeSize(""));
    // The lookup is case-sensitive.
    try std.testing.expectEqual(@as(u64, 1), st.dtypeSize("f32"));
    try std.testing.expectEqual(@as(u64, 1), st.dtypeSize("F32 "));
}

// ---------------------------------------------------------------------------
// graph.classify
// ---------------------------------------------------------------------------

test "graph.classify: embed/attn/mlp/norm/head/other paths" {
    try std.testing.expectEqual(graph.Kind.embed, graph.classify("Repo.model.embed_tokens.weight"));
    try std.testing.expectEqual(graph.Kind.embed, graph.classify("Repo.model.wte.weight"));
    try std.testing.expectEqual(graph.Kind.embed, graph.classify("Repo.model.wpe.weight"));

    try std.testing.expectEqual(graph.Kind.attn, graph.classify("Repo.model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expectEqual(graph.Kind.attn, graph.classify("Repo.model.layers.0.q_proj.weight"));
    try std.testing.expectEqual(graph.Kind.attn, graph.classify("Repo.model.h.0.c_attn.weight"));
    try std.testing.expectEqual(graph.Kind.attn, graph.classify("Repo.model.h.0.attention.out_proj.weight"));

    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.model.layers.0.mlp.down_proj.weight"));
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.model.layers.0.fc1.weight"));
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.model.experts.0.w1.weight"));
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.model.feed_forward.w2.weight"));

    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.model.layers.0.input_layernorm.weight"));
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.model.ln_f.weight"));
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.model.final_norm.weight"));

    try std.testing.expectEqual(graph.Kind.head, graph.classify("Repo.model.lm_head.weight"));
    try std.testing.expectEqual(graph.Kind.head, graph.classify("Repo.model.classifier.weight"));
    try std.testing.expectEqual(graph.Kind.head, graph.classify("Repo.model.score.weight"));

    try std.testing.expectEqual(graph.Kind.other, graph.classify("Repo.model.foo.bar"));
    try std.testing.expectEqual(graph.Kind.other, graph.classify("Repo"));
    try std.testing.expectEqual(graph.Kind.other, graph.classify(""));

    // "ln" only counts as a norm when not followed by a letter.
    try std.testing.expectEqual(graph.Kind.other, graph.classify("Repo.model.lnp.weight"));
}

test "graph.classify: case-insensitive" {
    try std.testing.expectEqual(graph.Kind.attn, graph.classify("REPO.MODEL.LAYERS.0.SELF_ATTN.Q_PROJ.WEIGHT"));
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.MODEL.MLP.FC1.weight"));
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.LN_F.weight"));
    try std.testing.expectEqual(graph.Kind.embed, graph.classify("Repo.EMBED_TOKENS.weight"));
    try std.testing.expectEqual(graph.Kind.head, graph.classify("Repo.LM_HEAD.weight"));
}

test "graph.classify: the root segment is always skipped" {
    // The first dotted segment is treated as the model root and is never
    // classified, even when it is the informative one.
    try std.testing.expectEqual(graph.Kind.other, graph.classify("mlp"));
    try std.testing.expectEqual(graph.Kind.other, graph.classify("norm"));
    try std.testing.expectEqual(graph.Kind.other, graph.classify("embed_tokens.weight"));
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("root.mlp"));
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("root.input_layernorm.weight"));
}

test "graph.classify: norm wins within a segment, outer segment wins across segments" {
    // Within one segment norm is checked before attn/mlp/embed/head.
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.attn_norm.weight"));
    try std.testing.expectEqual(graph.Kind.norm, graph.classify("Repo.mlp_norm.weight"));
    // Across segments the outermost matching segment wins.
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify("Repo.mlp.attn"));
    try std.testing.expectEqual(graph.Kind.attn, graph.classify("Repo.attn.mlp"));
}

test "graph.classify: segments longer than 128 bytes are skipped" {
    const seg: [200]u8 = @splat('a');
    var buf_a: [512]u8 = undefined;
    var buf_b: [512]u8 = undefined;

    // The oversized segment cannot match and is skipped; "mlp" still classifies.
    const path = try std.fmt.bufPrint(&buf_a, "Repo.{s}.mlp", .{seg[0..]});
    try std.testing.expectEqual(graph.Kind.mlp, graph.classify(path));

    const only_long = try std.fmt.bufPrint(&buf_b, "Repo.{s}", .{seg[0..]});
    try std.testing.expectEqual(graph.Kind.other, graph.classify(only_long));
}

test "graph.Kind.label matches the tag name" {
    try std.testing.expectEqualStrings("embed", graph.Kind.embed.label());
    try std.testing.expectEqualStrings("attn", graph.Kind.attn.label());
    try std.testing.expectEqualStrings("mlp", graph.Kind.mlp.label());
    try std.testing.expectEqualStrings("norm", graph.Kind.norm.label());
    try std.testing.expectEqualStrings("head", graph.Kind.head.label());
    try std.testing.expectEqualStrings("other", graph.Kind.other.label());
}

// ---------------------------------------------------------------------------
// graph.buildTree
// ---------------------------------------------------------------------------

test "graph.buildTree: hierarchy, paths, and param accumulation" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensor("model.a.weight", 4),
        tensor("model.a.weight", 6), // duplicate name accumulates
        tensor("model.b", 3),
    };
    const root = try graph.buildTree(arena, &tensors, "Repo");

    try std.testing.expectEqualStrings("Repo", root.name);
    try std.testing.expectEqualStrings("Repo", root.path);
    try std.testing.expect(!root.is_tensor);
    try std.testing.expectEqual(@as(usize, 1), root.children.items.len);

    const model = root.children.items[0];
    try std.testing.expectEqualStrings("model", model.name);
    try std.testing.expectEqualStrings("Repo.model", model.path);
    try std.testing.expectEqual(@as(usize, 2), model.children.items.len);

    const a = model.children.items[0];
    try std.testing.expectEqualStrings("a", a.name);
    try std.testing.expectEqual(@as(usize, 1), a.children.items.len);

    const w = a.children.items[0];
    try std.testing.expectEqualStrings("weight", w.name);
    try std.testing.expectEqualStrings("Repo.model.a.weight", w.path);
    try std.testing.expect(w.is_tensor);
    try std.testing.expectEqual(@as(u64, 10), w.own_params);
    try std.testing.expectEqualStrings("F32", w.dtype);
    try std.testing.expectEqualStrings("4", w.shape);

    const b = model.children.items[1];
    try std.testing.expectEqualStrings("b", b.name);
    try std.testing.expectEqualStrings("Repo.model.b", b.path);
    try std.testing.expect(b.is_tensor);
    try std.testing.expectEqual(@as(u64, 3), b.own_params);
}

test "graph.buildTree: empty tensor list yields a bare root" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const root = try graph.buildTree(arena, &[_]st.Tensor{}, "Repo");
    try std.testing.expectEqualStrings("Repo", root.name);
    try std.testing.expectEqual(@as(usize, 0), root.children.items.len);
    try std.testing.expect(!root.is_tensor);
}

// ---------------------------------------------------------------------------
// graph.buildGraph (end-to-end)
// ---------------------------------------------------------------------------

test "graph.buildGraph: simple hierarchy end-to-end" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensor("model.embed_tokens.weight", 100),
        tensor("model.layers.0.mlp.weight", 50),
        tensor("model.lm_head.weight", 100),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 7), nodes.len);

    // Preorder: Repo, model, embed_tokens, layers, 0, mlp, lm_head.
    const names = [_][]const u8{ "Repo", "model", "embed_tokens", "layers", "0", "mlp", "lm_head" };
    for (names, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, nodes[i].name);
    }
    const params = [_]u64{ 250, 250, 100, 50, 50, 50, 100 };
    for (params, 0..) |p, i| {
        try std.testing.expectEqual(p, nodes[i].params);
    }

    // Kind classification propagates up single-kind chains; mixed parents
    // stay "other".
    try std.testing.expectEqualStrings("other", nodes[0].kind);
    try std.testing.expectEqualStrings("other", nodes[1].kind);
    try std.testing.expectEqualStrings("embed", nodes[2].kind);
    try std.testing.expectEqualStrings("mlp", nodes[3].kind);
    try std.testing.expectEqualStrings("mlp", nodes[4].kind);
    try std.testing.expectEqualStrings("mlp", nodes[5].kind);
    try std.testing.expectEqualStrings("head", nodes[6].kind);

    // weight chains merged into their parents; group nodes are not tensors.
    try std.testing.expect(nodes[2].tensor);
    try std.testing.expect(nodes[5].tensor);
    try std.testing.expect(nodes[6].tensor);
    try std.testing.expect(!nodes[0].tensor);
    try std.testing.expect(!nodes[1].tensor);
    try std.testing.expect(!nodes[3].tensor);
    try std.testing.expect(!nodes[4].tensor);

    // dtype/shape flow down from the merged weight leaves.
    try std.testing.expectEqualStrings("F32", nodes[2].dtype);
    try std.testing.expectEqualStrings("4", nodes[2].shape);
    try std.testing.expectEqualStrings("F32", nodes[5].dtype);

    // Explicit parent links and depths.
    try std.testing.expectEqual(@as(i64, -1), nodes[0].parent);
    try std.testing.expectEqual(@as(i64, 1), nodes[2].parent);
    try std.testing.expectEqual(@as(i64, 1), nodes[3].parent);
    try std.testing.expectEqual(@as(i64, 3), nodes[4].parent);
    try std.testing.expectEqual(@as(i64, 4), nodes[5].parent);
    try std.testing.expectEqual(@as(i64, 1), nodes[6].parent);
    try std.testing.expectEqual(@as(u32, 0), nodes[0].depth);
    try std.testing.expectEqual(@as(u32, 3), nodes[4].depth);
    try std.testing.expectEqual(@as(u32, 4), nodes[5].depth);

    // No replicas in this tree.
    for (nodes) |n| {
        try std.testing.expectEqual(@as(u32, 1), n.replicas);
        try std.testing.expect(!n.aggregated);
    }
}

test "graph.buildGraph: identical numeric replicas collapse into one node" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tensors: std.ArrayList(st.Tensor) = .empty;
    for (0..4) |i| {
        const name = try std.fmt.allocPrint(arena, "model.layers.{d}.mlp.weight", .{i});
        try tensors.append(arena, tensor(name, 10));
    }
    const nodes = try graph.buildGraph(arena, tensors.items, "Repo");

    try expectFlattenConsistent(nodes);
    // layers.0..3 merge into the "layers" node itself (absorbed group).
    try std.testing.expectEqual(@as(usize, 4), nodes.len);
    try std.testing.expectEqualStrings("Repo", nodes[0].name);
    try std.testing.expectEqualStrings("model", nodes[1].name);
    try std.testing.expectEqualStrings("layers", nodes[2].name);
    try std.testing.expectEqualStrings("mlp", nodes[3].name);

    try std.testing.expectEqual(@as(u32, 4), nodes[2].replicas);
    try std.testing.expectEqual(@as(u64, 40), nodes[2].params);
    try std.testing.expectEqual(@as(u64, 40), nodes[3].params);
    try std.testing.expect(nodes[3].tensor);
    try std.testing.expectEqualStrings("mlp", nodes[3].kind);
    try std.testing.expectEqualStrings("F32", nodes[3].dtype);

    // The root total is preserved through the collapse.
    try std.testing.expectEqual(@as(u64, 40), nodes[0].params);
    try std.testing.expectEqual(@as(u64, 40), nodes[1].params);
}

test "graph.buildGraph: numeric siblings with different structure do not merge" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensor("model.layers.0.mlp.weight", 10),
        tensor("model.layers.1.attn.weight", 20),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 7), nodes.len);
    const names = [_][]const u8{ "Repo", "model", "layers", "0", "mlp", "1", "attn" };
    for (names, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, nodes[i].name);
    }

    try std.testing.expectEqual(@as(u64, 10), nodes[3].params);
    try std.testing.expectEqual(@as(u64, 10), nodes[4].params);
    try std.testing.expectEqual(@as(u64, 20), nodes[5].params);
    try std.testing.expectEqual(@as(u64, 20), nodes[6].params);
    try std.testing.expectEqual(@as(u64, 30), nodes[2].params); // layers total
    try std.testing.expectEqual(@as(u64, 30), nodes[0].params); // root total

    // No collapse happened.
    try std.testing.expectEqual(@as(u32, 1), nodes[2].replicas);

    try std.testing.expectEqualStrings("mlp", nodes[4].kind);
    try std.testing.expectEqualStrings("attn", nodes[6].kind);
    // Mixed children keep the parent "other".
    try std.testing.expectEqualStrings("other", nodes[2].kind);
}

test "graph.buildGraph: weight/bias single-child chains merge into their parent" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // A lone "weight" child folds into its parent.
    {
        const tensors = [_]st.Tensor{tensor("model.down_proj.weight", 7)};
        const nodes = try graph.buildGraph(arena, &tensors, "Repo");
        try expectFlattenConsistent(nodes);
        try std.testing.expectEqual(@as(usize, 3), nodes.len);
        try std.testing.expectEqualStrings("down_proj", nodes[2].name);
        try std.testing.expect(nodes[2].tensor);
        try std.testing.expectEqual(@as(u64, 7), nodes[2].params);
        try std.testing.expectEqualStrings("mlp", nodes[2].kind); // down_proj classifies as mlp
        try std.testing.expectEqualStrings("F32", nodes[2].dtype);
    }

    // A lone "bias" child folds too.
    {
        const tensors = [_]st.Tensor{tensor("model.proj.bias", 3)};
        const nodes = try graph.buildGraph(arena, &tensors, "Repo");
        try expectFlattenConsistent(nodes);
        try std.testing.expectEqual(@as(usize, 3), nodes.len);
        try std.testing.expectEqualStrings("proj", nodes[2].name);
        try std.testing.expect(nodes[2].tensor);
        try std.testing.expectEqual(@as(u64, 3), nodes[2].params);
    }

    // weight + bias siblings are NOT merged (the parent has two children).
    {
        const tensors = [_]st.Tensor{
            tensor("model.proj.weight", 5),
            tensor("model.proj.bias", 2),
        };
        const nodes = try graph.buildGraph(arena, &tensors, "Repo");
        try expectFlattenConsistent(nodes);
        try std.testing.expectEqual(@as(usize, 5), nodes.len);
        const names = [_][]const u8{ "Repo", "model", "proj", "bias", "weight" };
        for (names, 0..) |name, i| {
            try std.testing.expectEqualStrings(name, nodes[i].name);
        }
        try std.testing.expect(!nodes[2].tensor);
        try std.testing.expectEqual(@as(u64, 7), nodes[2].params);
        try std.testing.expect(nodes[3].tensor);
        try std.testing.expect(nodes[4].tensor);
        try std.testing.expectEqual(@as(u64, 2), nodes[3].params);
        try std.testing.expectEqual(@as(u64, 5), nodes[4].params);
    }
}

test "graph.buildGraph: param sums aggregate up the tree" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensor("model.a.x", 3),
        tensor("model.a.y", 4),
        tensor("model.b", 5),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 6), nodes.len);
    const names = [_][]const u8{ "Repo", "model", "a", "x", "y", "b" };
    for (names, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, nodes[i].name);
    }

    try std.testing.expectEqual(@as(u64, 3), nodes[3].params);
    try std.testing.expectEqual(@as(u64, 4), nodes[4].params);
    try std.testing.expectEqual(@as(u64, 7), nodes[2].params); // a = x + y
    try std.testing.expectEqual(@as(u64, 5), nodes[5].params);
    try std.testing.expectEqual(@as(u64, 12), nodes[1].params); // model = a + b
    try std.testing.expectEqual(@as(u64, 12), nodes[0].params); // root total

    // Leaves are tensors, internal nodes are not.
    try std.testing.expect(nodes[3].tensor and nodes[4].tensor and nodes[5].tensor);
    try std.testing.expect(!nodes[0].tensor and !nodes[1].tensor and !nodes[2].tensor);

    // The sum of tensor-node params equals the root total.
    var leaf_sum: u64 = 0;
    for (nodes) |n| {
        if (n.tensor) leaf_sum += n.params;
    }
    try std.testing.expectEqual(@as(u64, 12), leaf_sum);
}

test "graph.buildGraph: numeric leaf replicas with equal shape merge" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Leaf numeric siblings are signatured by shape, so equal shapes merge.
    const tensors = [_]st.Tensor{
        tensor("model.experts.0", 5),
        tensor("model.experts.1", 5),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 3), nodes.len);
    try std.testing.expectEqualStrings("Repo", nodes[0].name);
    try std.testing.expectEqualStrings("model", nodes[1].name);
    try std.testing.expectEqualStrings("experts", nodes[2].name);

    try std.testing.expectEqual(@as(u32, 2), nodes[2].replicas);
    try std.testing.expect(nodes[2].tensor);
    try std.testing.expectEqual(@as(u64, 10), nodes[2].params);
    try std.testing.expectEqual(@as(u64, 10), nodes[0].params);
}

test "graph.buildGraph: numeric leaf replicas with different shapes do not merge" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensorShape("model.experts.0", 5, "4"),
        tensorShape("model.experts.1", 5, "8"),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 5), nodes.len);
    const names = [_][]const u8{ "Repo", "model", "experts", "0", "1" };
    for (names, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, nodes[i].name);
    }
    try std.testing.expectEqual(@as(u32, 1), nodes[2].replicas);
    try std.testing.expect(nodes[3].tensor);
    try std.testing.expect(nodes[4].tensor);
    try std.testing.expectEqual(@as(u64, 5), nodes[3].params);
    try std.testing.expectEqual(@as(u64, 5), nodes[4].params);
    try std.testing.expectEqual(@as(u64, 10), nodes[0].params);
}

test "graph.buildGraph: depth cap aggregates deep subtrees" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 15 segments below the root: everything past depth 12 is aggregated.
    const tensors = [_]st.Tensor{
        tensor("s1.s2.s3.s4.s5.s6.s7.s8.s9.s10.s11.s12.s13.s14.s15", 42),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expectEqual(@as(usize, 13), nodes.len); // Repo + s1..s12
    try std.testing.expectEqualStrings("s12", nodes[12].name);
    try std.testing.expectEqual(@as(u32, 12), nodes[12].depth);
    try std.testing.expect(nodes[12].aggregated);
    for (nodes[0..12]) |n| {
        try std.testing.expect(!n.aggregated);
    }

    // The aggregated node and the root keep the subtree's total params: the
    // second finalize pass must be idempotent.
    try std.testing.expectEqual(@as(u64, 42), nodes[12].params);
    try std.testing.expectEqual(@as(u64, 42), nodes[0].params);
}

test "graph.buildGraph: node cap prunes smallest leaves but preserves totals" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1600 leaves under one parent -> 1602 nodes, over the 1500 cap.
    // Names end in 's' so no numeric-suffix collapsing interferes.
    var tensors: std.ArrayList(st.Tensor) = .empty;
    for (0..1600) |i| {
        const name = try std.fmt.allocPrint(arena, "model.n{d:0>4}s", .{i});
        try tensors.append(arena, tensor(name, 1));
    }
    const nodes = try graph.buildGraph(arena, tensors.items, "Repo");

    try expectFlattenConsistent(nodes);
    try std.testing.expect(nodes.len <= 1500);
    try std.testing.expect(nodes.len >= 1400); // pruning happened, but not everything

    // Pruned leaves fold their params into the parent: totals are preserved.
    try std.testing.expectEqual(@as(u64, 1600), nodes[0].params);
    const model = findNode(nodes, "model").?;
    try std.testing.expectEqual(@as(u64, 1600), model.params);
    try std.testing.expect(model.aggregated);
}

test "graph.buildGraph: empty tensor list yields a single root node" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const nodes = try graph.buildGraph(arena, &[_]st.Tensor{}, "Repo");
    try std.testing.expectEqual(@as(usize, 1), nodes.len);
    try std.testing.expectEqualStrings("Repo", nodes[0].name);
    try std.testing.expectEqual(@as(i64, -1), nodes[0].parent);
    try std.testing.expectEqual(@as(u32, 0), nodes[0].depth);
    try std.testing.expectEqual(@as(u64, 0), nodes[0].params);
    try std.testing.expectEqualStrings("other", nodes[0].kind);
    try std.testing.expect(!nodes[0].tensor);
    try std.testing.expect(!nodes[0].aggregated);
}

// ---------------------------------------------------------------------------
// JSON serialization of the flattened output
// ---------------------------------------------------------------------------

test "graph.OutNode: JSON serialization round-trips through std.json" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tensors = [_]st.Tensor{
        tensor("model.embed_tokens.weight", 100),
        tensor("model.lm_head.weight", 100),
    };
    const nodes = try graph.buildGraph(arena, &tensors, "Repo");

    // Same serialization call core.visualize uses for its Output struct.
    var aw: std.Io.Writer.Allocating = .init(arena);
    try aw.writer.print("{f}", .{std.json.fmt(nodes, .{})});
    const bytes = try aw.toOwnedSlice();

    // Mirror of the Swift GraphNode Decodable in macos/ModelStore.swift.
    const JNode = struct {
        id: u32,
        parent: i64,
        name: []const u8,
        path: []const u8,
        kind: []const u8,
        dtype: []const u8,
        shape: []const u8,
        params: u64,
        replicas: u32,
        depth: u32,
        tensor: bool,
        aggregated: bool,
    };
    const parsed = try std.json.parseFromSlice([]JNode, arena, bytes, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(nodes.len, parsed.value.len);
    for (nodes, parsed.value) |n, p| {
        try std.testing.expectEqual(n.id, p.id);
        try std.testing.expectEqual(n.parent, p.parent);
        try std.testing.expectEqualStrings(n.name, p.name);
        try std.testing.expectEqualStrings(n.path, p.path);
        try std.testing.expectEqualStrings(n.kind, p.kind);
        try std.testing.expectEqualStrings(n.dtype, p.dtype);
        try std.testing.expectEqualStrings(n.shape, p.shape);
        try std.testing.expectEqual(n.params, p.params);
        try std.testing.expectEqual(n.replicas, p.replicas);
        try std.testing.expectEqual(n.depth, p.depth);
        try std.testing.expectEqual(n.tensor, p.tensor);
        try std.testing.expectEqual(n.aggregated, p.aggregated);
    }
    // The root's parent serializes as -1, matching GraphNode.parent: Int64.
    try std.testing.expectEqual(@as(i64, -1), parsed.value[0].parent);
}
