const std = @import("std");
const st = @import("safetensors.zig");

pub const Kind = enum {
    embed,
    attn,
    mlp,
    norm,
    head,
    other,

    pub fn label(self: Kind) []const u8 {
        return @tagName(self);
    }
};

pub const Node = struct {
    name: []const u8,
    path: []const u8,
    kind: Kind = .other,
    dtype: []const u8 = "",
    shape: []const u8 = "",
    own_params: u64 = 0,
    params: u64 = 0,
    replicas: u32 = 1,
    is_tensor: bool = false,
    aggregated: bool = false,
    children: std.ArrayList(*Node) = .empty,
};

fn createNode(arena: std.mem.Allocator, name: []const u8, path: []const u8) !*Node {
    const node = try arena.create(Node);
    node.* = .{
        .name = try arena.dupe(u8, name),
        .path = try arena.dupe(u8, path),
    };
    return node;
}

fn findChild(node: *Node, name: []const u8) ?*Node {
    for (node.children.items) |c| {
        if (std.mem.eql(u8, c.name, name)) return c;
    }
    return null;
}

const NumericSuffix = struct { prefix: []const u8, num: u64 };

/// Splits a trailing number off a name: "shard_12" -> ("shard_", 12),
/// "38" -> ("", 38). Returns null when the name ends in a non-digit.
fn splitNumericSuffix(name: []const u8) ?NumericSuffix {
    var i = name.len;
    while (i > 0 and std.ascii.isDigit(name[i - 1])) : (i -= 1) {}
    if (i == name.len) return null;
    const num = std.fmt.parseInt(u64, name[i..], 10) catch return null;
    return .{ .prefix = name[0..i], .num = num };
}

/// Classifies a node from its dotted path. Segments are scanned from the
/// root downwards (outermost module first, so "mlp.c_proj" is mlp and
/// "attn.c_proj" is attn); the first segment (the model name) is skipped.
/// Within one segment, norm wins over embed/head/attn/mlp.
pub fn classify(path: []const u8) Kind {
    var it = std.mem.splitScalar(u8, path, '.');
    _ = it.next(); // skip the root segment (model name)
    while (it.next()) |seg| {
        var lower_buf: [128]u8 = undefined;
        if (seg.len > lower_buf.len) continue;
        const s = std.ascii.lowerString(&lower_buf, seg);
        if (std.mem.indexOf(u8, s, "norm") != null or
            (std.mem.startsWith(u8, s, "ln") and (s.len == 2 or !std.ascii.isAlphabetic(s[2])))) return .norm;
        if (std.mem.indexOf(u8, s, "embed") != null or
            std.mem.eql(u8, s, "wte") or std.mem.eql(u8, s, "wpe")) return .embed;
        if (std.mem.indexOf(u8, s, "lm_head") != null or
            std.mem.indexOf(u8, s, "classifier") != null or
            std.mem.eql(u8, s, "head") or std.mem.eql(u8, s, "score")) return .head;
        if (std.mem.indexOf(u8, s, "attn") != null or
            std.mem.indexOf(u8, s, "attention") != null or
            std.mem.eql(u8, s, "q_proj") or std.mem.eql(u8, s, "k_proj") or
            std.mem.eql(u8, s, "v_proj") or std.mem.eql(u8, s, "o_proj") or
            std.mem.eql(u8, s, "qkv") or std.mem.eql(u8, s, "query") or
            std.mem.eql(u8, s, "key") or std.mem.eql(u8, s, "value") or
            std.mem.eql(u8, s, "out_proj") or std.mem.eql(u8, s, "c_attn") or
            std.mem.eql(u8, s, "c_proj")) return .attn;
        if (std.mem.indexOf(u8, s, "mlp") != null or
            std.mem.indexOf(u8, s, "ffn") != null or
            std.mem.indexOf(u8, s, "feed_forward") != null or
            std.mem.indexOf(u8, s, "expert") != null or
            std.mem.eql(u8, s, "gate_proj") or std.mem.eql(u8, s, "up_proj") or
            std.mem.eql(u8, s, "down_proj") or std.mem.eql(u8, s, "fc1") or
            std.mem.eql(u8, s, "fc2") or std.mem.eql(u8, s, "dense") or
            std.mem.eql(u8, s, "w1") or std.mem.eql(u8, s, "w2") or
            std.mem.eql(u8, s, "w3")) return .mlp;
    }
    return .other;
}

/// Caps the nesting depth of tensor names: every graph pass recurses over
/// dot segments, and names come from untrusted shard headers.
const max_tree_depth: usize = 64;

/// Builds the hierarchy tree from flat tensor names.
pub fn buildTree(arena: std.mem.Allocator, tensors: []const st.Tensor, root_name: []const u8) !*Node {
    const root = try createNode(arena, root_name, root_name);
    for (tensors) |t| {
        var node = root;
        var depth: usize = 0;
        var it = std.mem.splitScalar(u8, t.name, '.');
        while (it.next()) |seg| {
            if (seg.len == 0) continue;
            depth += 1;
            if (depth > max_tree_depth) return error.NameTooDeep;
            node = findChild(node, seg) orelse blk: {
                const child_path = try std.fmt.allocPrint(arena, "{s}.{s}", .{ node.path, seg });
                const c = try createNode(arena, seg, child_path);
                try node.children.append(arena, c);
                break :blk c;
            };
        }
        node.is_tensor = true;
        node.own_params +|= t.numel;
        if (t.numel > 0) {
            node.dtype = t.dtype;
            node.shape = t.shape;
        }
    }
    return root;
}

fn childLessThan(_: void, a: *Node, b: *Node) bool {
    const sa = splitNumericSuffix(a.name);
    const sb = splitNumericSuffix(b.name);
    // Total order: numeric-suffixed names first (by prefix, then number, then
    // name), then plain names lexicographically. Comparing mixed pairs
    // lexicographically would be intransitive (a2 < a10 < a1x < a2), which
    // violates std.mem.sort's contract.
    if (sa != null and sb != null) {
        if (!std.mem.eql(u8, sa.?.prefix, sb.?.prefix))
            return std.mem.lessThan(u8, sa.?.prefix, sb.?.prefix);
        if (sa.?.num != sb.?.num) return sa.?.num < sb.?.num;
        return std.mem.lessThan(u8, a.name, b.name);
    }
    if (sa != null) return true;
    if (sb != null) return false;
    return std.mem.lessThan(u8, a.name, b.name);
}

/// Deterministic, natural ordering of children (safetensors header key
/// order is arbitrary, so the raw tree order is random).
fn sortRecursive(node: *Node) void {
    std.mem.sort(*Node, node.children.items, {}, childLessThan);
    for (node.children.items) |c| sortRecursive(c);
}

fn collectRelativeNames(arena: std.mem.Allocator, node: *Node, prefix: []const u8, out: *std.ArrayList([]const u8)) !void {
    if (node.children.items.len == 0) {
        if (node.is_tensor) {
            if (prefix.len == 0) {
                // Leaf numeric node (e.g. ngram_embedding.5): its own name must
                // not pollute the signature or no two siblings would ever
                // match. Use the shape so same-shaped siblings merge.
                try out.append(arena, try arena.dupe(u8, node.shape));
            } else {
                try out.append(arena, try arena.dupe(u8, prefix));
            }
        }
        return;
    }
    for (node.children.items) |c| {
        const rel = if (prefix.len == 0)
            try arena.dupe(u8, c.name)
        else
            try std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, c.name });
        try collectRelativeNames(arena, c, rel, out);
    }
}

/// Structural signature of a subtree: hash of its sorted relative leaf paths.
fn signature(arena: std.mem.Allocator, node: *Node) !u64 {
    var names: std.ArrayList([]const u8) = .empty;
    try collectRelativeNames(arena, node, "", &names);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    var h = std.hash.Wyhash.init(0);
    for (names.items) |n| {
        h.update(n);
        h.update(&.{0});
    }
    return h.final();
}

fn mergeInto(arena: std.mem.Allocator, dest: *Node, src: *Node) !void {
    dest.own_params +|= src.own_params;
    dest.is_tensor = dest.is_tensor or src.is_tensor;
    if (dest.dtype.len == 0) {
        dest.dtype = src.dtype;
        dest.shape = src.shape;
    }
    for (src.children.items) |sc| {
        if (findChild(dest, sc.name)) |dc| {
            try mergeInto(arena, dc, sc);
        } else {
            try dest.children.append(arena, sc);
        }
    }
}

/// Rebuilds all paths under `node` from segment names only, dropping any
/// numeric (replica index) segments: "root.layers.3.mlp" -> "root.layers.mlp".
fn rewritePaths(arena: std.mem.Allocator, node: *Node, prefix: []const u8) !void {
    node.path = try arena.dupe(u8, prefix);
    for (node.children.items) |c| {
        const child_prefix = try std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, c.name });
        try rewritePaths(arena, c, child_prefix);
    }
}

const NumericGroup = struct {
    prefix: []const u8,
    sig: u64,
    first_num: u64,
    last_num: u64,
    count: u32 = 0,
    members: std.ArrayList(*Node) = .empty,
};

/// Collapses runs of numerically-suffixed children with identical structure
/// (e.g. layers.0 .. layers.39, or ngram_embedding.shard_0 .. shard_127)
/// into a single node with a replicas badge. Grouping is by name prefix plus
/// structural signature. When ALL children share one prefix and collapse into
/// one group, the group is absorbed into the node itself
/// ("layers x40" directly holds self_attn...).
fn collapseNumeric(arena: std.mem.Allocator, node: *Node) !void {
    for (node.children.items) |c| try collapseNumeric(arena, c);
    if (node.children.items.len == 0) return;

    var groups: std.ArrayList(NumericGroup) = .empty;
    var kept: std.ArrayList(*Node) = .empty;
    var common_prefix: ?[]const u8 = null;
    var prefix_consistent = true;
    for (node.children.items) |c| {
        const suffix = splitNumericSuffix(c.name) orelse {
            prefix_consistent = false;
            try kept.append(arena, c);
            continue;
        };
        if (common_prefix == null) {
            common_prefix = suffix.prefix;
        } else if (!std.mem.eql(u8, common_prefix.?, suffix.prefix)) {
            prefix_consistent = false;
        }
        const sig = try signature(arena, c);
        var found: ?*NumericGroup = null;
        for (groups.items) |*g| {
            if (g.sig == sig and std.mem.eql(u8, g.prefix, suffix.prefix)) {
                found = g;
                break;
            }
        }
        if (found) |g| {
            g.count += 1;
            g.first_num = @min(g.first_num, suffix.num);
            g.last_num = @max(g.last_num, suffix.num);
            try g.members.append(arena, c);
        } else {
            var g: NumericGroup = .{
                .prefix = suffix.prefix,
                .sig = sig,
                .first_num = suffix.num,
                .last_num = suffix.num,
            };
            g.count = 1;
            try g.members.append(arena, c);
            try groups.append(arena, g);
        }
    }

    var merged_count: usize = 0;
    for (groups.items) |*g| {
        if (g.count < 2) {
            try kept.append(arena, g.members.items[0]);
            continue;
        }
        merged_count += 1;
        const label = if (g.prefix.len == 0)
            try std.fmt.allocPrint(arena, "{d}\u{2026}{d}", .{ g.first_num, g.last_num })
        else
            try std.fmt.allocPrint(arena, "{s}{d}\u{2026}{d}", .{ g.prefix, g.first_num, g.last_num });
        const merged = try createNode(arena, label, node.path);
        merged.replicas = g.count;
        for (g.members.items) |m| try mergeInto(arena, merged, m);
        try rewritePaths(arena, merged, node.path);
        try kept.append(arena, merged);
    }

    if (prefix_consistent and merged_count == 1 and kept.items.len == 1 and groups.items.len == 1) {
        // Absorb the single merged group into this node.
        const merged = kept.items[0];
        node.replicas = merged.replicas;
        node.own_params +|= merged.own_params;
        node.is_tensor = node.is_tensor or merged.is_tensor;
        if (node.dtype.len == 0) {
            node.dtype = merged.dtype;
            node.shape = merged.shape;
        }
        node.children = merged.children;
        return;
    }

    node.children = kept;
}

/// Merges single-leaf "weight"/"bias" chains into their parent
/// ("down_proj -> weight" becomes one tensor node "down_proj").
fn mergeWeightChains(arena: std.mem.Allocator, node: *Node, is_root: bool) !void {
    for (node.children.items) |c| try mergeWeightChains(arena, c, false);
    if (is_root) return;
    if (node.children.items.len != 1) return;
    const child = node.children.items[0];
    if (child.children.items.len != 0 or !child.is_tensor) return;
    if (!std.mem.eql(u8, child.name, "weight") and !std.mem.eql(u8, child.name, "bias")) return;
    node.own_params +|= child.own_params;
    node.is_tensor = true;
    if (node.dtype.len == 0) node.dtype = child.dtype;
    if (node.shape.len == 0) node.shape = child.shape;
    node.children = .empty;
}

fn sumParams(node: *Node) u64 {
    var t = node.own_params;
    for (node.children.items) |c| t +|= sumParams(c);
    return t;
}

/// Post-order pass: sums params, picks dtype/kind, applies depth cap.
/// A group node takes the color of its children only when they all agree.
fn finalizeNode(arena: std.mem.Allocator, node: *Node, depth: u32, max_depth: u32) !void {
    if (depth >= max_depth and node.children.items.len > 0) {
        // Fold the subtree into own_params (not just params) so the second
        // finalize pass in buildGraph recomputes the same totals.
        node.own_params = sumParams(node);
        node.params = node.own_params;
        node.aggregated = true;
        node.children = .empty;
        node.kind = classify(node.path);
        return;
    }

    var total: u64 = node.own_params;
    for (node.children.items) |c| {
        try finalizeNode(arena, c, depth + 1, max_depth);
        total +|= c.params;
    }
    node.params = total;

    const own_kind = classify(node.path);
    if (own_kind != .other) {
        node.kind = own_kind;
    } else if (node.children.items.len > 0) {
        const first_kind = node.children.items[0].kind;
        var uniform = first_kind != .other;
        for (node.children.items) |c| {
            if (c.kind != first_kind) {
                uniform = false;
                break;
            }
        }
        node.kind = if (uniform) first_kind else .other;
    } else {
        node.kind = .other;
    }

    if (node.dtype.len == 0 and node.children.items.len > 0) {
        var best: ?*Node = null;
        for (node.children.items) |c| {
            if (best == null or c.params > best.?.params) best = c;
        }
        if (best) |b| {
            node.dtype = b.dtype;
            node.shape = b.shape;
        }
    }

    if (node.replicas == 1 and node.children.items.len == 1 and node.children.items[0].replicas > 1)
        node.replicas = node.children.items[0].replicas;
}

pub const OutNode = struct {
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

/// Emits nodes in preorder, so the UI can render them top to bottom as a tree.
fn flatten(arena: std.mem.Allocator, node: *Node, parent_id: i64, depth: u32, next_id: *u32, out: *std.ArrayList(OutNode)) !void {
    const id = next_id.*;
    next_id.* += 1;

    try out.append(arena, .{
        .id = id,
        .parent = parent_id,
        .name = node.name,
        .path = node.path,
        .kind = node.kind.label(),
        .dtype = node.dtype,
        .shape = node.shape,
        .params = node.params,
        .replicas = node.replicas,
        .depth = depth,
        .tensor = node.is_tensor,
        .aggregated = node.aggregated,
    });

    for (node.children.items) |child| {
        try flatten(arena, child, @intCast(id), depth + 1, next_id, out);
    }
}

fn countNodes(node: *Node) usize {
    var n: usize = 1;
    for (node.children.items) |c| n += countNodes(c);
    return n;
}

fn collectLeaves(arena: std.mem.Allocator, node: *Node, out: *std.ArrayList(*Node)) !void {
    if (node.children.items.len == 0) {
        try out.append(arena, node);
        return;
    }
    for (node.children.items) |c| try collectLeaves(arena, c, out);
}

fn findParent(root: *Node, target: *Node) ?*Node {
    for (root.children.items) |c| {
        if (c == target) return root;
        if (findParent(c, target)) |p| return p;
    }
    return null;
}

fn removeChild(parent: *Node, child: *Node) void {
    var i: usize = 0;
    while (i < parent.children.items.len) : (i += 1) {
        if (parent.children.items[i] == child) {
            _ = parent.children.orderedRemove(i);
            return;
        }
    }
}

/// Removes the smallest leaf nodes (merging their params into the parent)
/// until the tree fits within max_nodes.
fn pruneToCap(arena: std.mem.Allocator, root: *Node, max_nodes: usize) !void {
    var guard: usize = 0;
    while (countNodes(root) > max_nodes and guard < 64) : (guard += 1) {
        var leaves: std.ArrayList(*Node) = .empty;
        try collectLeaves(arena, root, &leaves);
        if (leaves.items.len == 0) break;
        std.mem.sort(*Node, leaves.items, {}, struct {
            fn lessThan(_: void, a: *Node, b: *Node) bool {
                return a.params < b.params;
            }
        }.lessThan);
        var removed: usize = 0;
        for (leaves.items) |leaf| {
            if (countNodes(root) <= max_nodes) break;
            const parent = findParent(root, leaf) orelse continue;
            if (parent.children.items.len <= 1) continue;
            parent.own_params +|= leaf.params;
            parent.aggregated = true;
            removeChild(parent, leaf);
            removed += 1;
        }
        if (removed == 0) break;
    }
}

/// Builds the visualization tree: hierarchy, replica collapse, params, kinds.
pub fn buildGraph(arena: std.mem.Allocator, tensors: []const st.Tensor, root_name: []const u8) ![]OutNode {
    const root = try buildTree(arena, tensors, root_name);
    sortRecursive(root);
    try collapseNumeric(arena, root);
    sortRecursive(root);
    try mergeWeightChains(arena, root, true);
    try finalizeNode(arena, root, 0, 12);
    try pruneToCap(arena, root, 1500);
    try finalizeNode(arena, root, 0, 12);

    var out: std.ArrayList(OutNode) = .empty;
    var next_id: u32 = 0;
    try flatten(arena, root, -1, 0, &next_id, &out);
    return out.toOwnedSlice(arena);
}
