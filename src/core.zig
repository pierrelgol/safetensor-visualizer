const std = @import("std");
const http = @import("dusty");
const hf = @import("hf.zig");
const st = @import("safetensors.zig");
const graph = @import("graph.zig");

pub const Output = struct {
    model: []const u8,
    revision: []const u8,
    totalParams: u64,
    totalTensors: u64,
    totalBytes: u64,
    shards: u32,
    dtypes: []const []const u8,
    nodes: []const graph.OutNode,
};

// Header fetches are pure network latency (redirect + TLS per shard), so they
// run in parallel; the bound keeps us polite to the Hugging Face CDN.
const fetch_worker_count: usize = 16;

const ShardFetch = struct {
    url: []const u8,
    result: anyerror![]st.Tensor,
};

fn fetchShardsWorker(arena: std.mem.Allocator, client: *http.Client, jobs: []ShardFetch, next_job: *std.atomic.Value(usize)) void {
    while (true) {
        const index = next_job.fetchAdd(1, .monotonic);
        if (index >= jobs.len) {
            return;
        }
        jobs[index].result = st.fetchShardTensors(arena, client, jobs[index].url);
    }
}

/// Runs the full pipeline: parse input, list repo files, fetch every shard
/// header, build the graph, serialize to JSON. On failure, `err_msg` points
/// to a static, human-readable message.
pub fn visualize(
    arena: std.mem.Allocator,
    io: std.Io,
    input: []const u8,
    err_msg: *[]const u8,
) ![]u8 {
    const ref = hf.parseModelRef(input) catch {
        err_msg.* = "Could not parse that as a Hugging Face model link. Expected something like huggingface.co/org/model.";
        return error.InvalidUrl;
    };

    // dusty requires a thread-safe allocator once requests run in parallel
    // (its Client docs: "allocator must be thread-safe whenever io runs tasks
    // in parallel"); the shared arena is single-threaded, so the client is
    // backed by the thread-safe smp_allocator instead.
    var client = http.Client.init(std.heap.smp_allocator, io, .{
        .max_response_size = 64 * 1024 * 1024,
        .timeout = .fromSeconds(60),
        .max_idle_connections = fetch_worker_count,
    });
    defer client.deinit();

    const info = hf.fetchModelInfo(arena, &client, ref) catch |err| {
        err_msg.* = switch (err) {
            error.ModelNotFound, error.ModelGated => "Model not found, or it is private/gated. This app does not use a Hugging Face token.",
            else => "The Hugging Face API request failed. Check your network connection.",
        };
        return err;
    };

    const shards = hf.pickShards(arena, info.files) catch |err| {
        err_msg.* = "Could not read the repository file list.";
        return err;
    };
    if (shards.len == 0) {
        err_msg.* = "No .safetensors weights found in this repo. It may only ship PyTorch .bin files.";
        return error.NoSafetensors;
    }

    const jobs = try arena.alloc(ShardFetch, shards.len);
    for (jobs, shards) |*job, shard| {
        job.* = .{
            .url = hf.resolveUrl(arena, ref, shard) catch |err| {
                err_msg.* = "Could not build a shard URL.";
                return err;
            },
            .result = error.NotFetched,
        };
    }

    // ArenaAllocator state is single-threaded, so each concurrent worker gets
    // its own arena, backed by the same thread-safe allocator as the client.
    // Results stay valid until these arenas are deinited at function exit,
    // after the JSON has been serialized.
    const worker_count = @min(fetch_worker_count, jobs.len);
    const worker_arenas = try arena.alloc(std.heap.ArenaAllocator, worker_count);
    for (worker_arenas) |*a| a.* = std.heap.ArenaAllocator.init(std.heap.smp_allocator);
    defer {
        for (worker_arenas) |*a| a.deinit();
    }

    var next_job = std.atomic.Value(usize).init(0);
    var group: std.Io.Group = .init;
    defer group.cancel(io);
    for (1..worker_count) |i| {
        // Without spare threads the calling thread below does all the work.
        group.concurrent(io, fetchShardsWorker, .{ worker_arenas[i].allocator(), &client, jobs, &next_job }) catch break;
    }
    fetchShardsWorker(worker_arenas[0].allocator(), &client, jobs, &next_job);
    try group.await(io);

    var all_tensors: std.ArrayList(st.Tensor) = .empty;
    var dtypes: std.ArrayList([]const u8) = .empty;
    for (jobs) |job| {
        const tensors = job.result catch |err| {
            err_msg.* = "Failed to read a safetensors shard header from Hugging Face.";
            return err;
        };
        for (tensors) |t| {
            try all_tensors.append(arena, t);
            var seen = false;
            for (dtypes.items) |d| {
                if (std.mem.eql(u8, d, t.dtype)) {
                    seen = true;
                    break;
                }
            }
            if (!seen) try dtypes.append(arena, t.dtype);
        }
    }
    if (all_tensors.items.len == 0) {
        err_msg.* = "The safetensors shards contained no readable tensors.";
        return error.NoTensors;
    }

    const model_id = try std.fmt.allocPrint(arena, "{s}/{s}", .{ ref.org, ref.name });
    const nodes = graph.buildGraph(arena, all_tensors.items, ref.name) catch |err| {
        err_msg.* = switch (err) {
            error.NameTooDeep => "This model's tensor names are nested too deeply to visualize.",
            else => "Could not build the tensor tree.",
        };
        return err;
    };

    var total_params: u64 = 0;
    var total_bytes: u64 = 0;
    for (all_tensors.items) |t| {
        total_params +|= t.numel;
        total_bytes +|= t.nbytes;
    }

    const out = Output{
        .model = model_id,
        .revision = ref.revision,
        .totalParams = total_params,
        .totalTensors = all_tensors.items.len,
        .totalBytes = total_bytes,
        .shards = @intCast(shards.len),
        .dtypes = dtypes.items,
        .nodes = nodes,
    };

    var aw: std.Io.Writer.Allocating = .init(arena);
    aw.writer.print("{f}", .{std.json.fmt(out, .{})}) catch |err| {
        err_msg.* = "Could not serialize the result.";
        return err;
    };
    return aw.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// C ABI for the Swift UI
// ---------------------------------------------------------------------------

const c_allocator = std.heap.c_allocator;

// One-time initialization of the shared Io runtime. Each visualize() call
// uses its own arena and dusty client, so concurrent calls only share this
// thread-safe Io instance.
var init_state = std.atomic.Value(u8).init(0); // 0=uninit, 1=initializing, 2=ready
var global_threaded: ?*std.Io.Threaded = null;
var global_io: ?std.Io = null;

fn getIo() !std.Io {
    if (init_state.load(.acquire) == 2) return global_io.?;
    if (init_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        const t = c_allocator.create(std.Io.Threaded) catch {
            init_state.store(0, .release);
            return error.OutOfMemory;
        };
        t.* = std.Io.Threaded.init(c_allocator, .{});
        global_threaded = t;
        global_io = t.io();
        init_state.store(2, .release);
        return global_io.?;
    }
    while (true) {
        switch (init_state.load(.acquire)) {
            2 => return global_io.?,
            0 => return error.InitFailed, // previous attempt failed; caller may retry
            else => std.atomic.spinLoopHint(),
        }
    }
}

threadlocal var last_error_buf: [512]u8 = @splat(0);

fn setError(msg: []const u8) void {
    const n = @min(msg.len, last_error_buf.len - 1);
    @memcpy(last_error_buf[0..n], msg[0..n]);
    last_error_buf[n] = 0;
}

/// Returns the last error message for the calling thread (never null).
export fn stv_last_error() [*:0]const u8 {
    return @ptrCast(&last_error_buf);
}

/// Frees a string previously returned by stv_visualize.
export fn stv_free_string(s: ?[*:0]u8) void {
    if (s) |p| c_allocator.free(std.mem.span(p));
}

/// Visualizes a Hugging Face model link. Returns a malloc'd, null-terminated
/// JSON string owned by the caller (free with stv_free_string), or null on
/// failure (see stv_last_error). Safe for concurrent calls; blocks until done.
export fn stv_visualize(url: ?[*:0]const u8) ?[*:0]u8 {
    const input = if (url) |u| std.mem.span(u) else "";
    setError("");

    const io = getIo() catch {
        setError("Failed to initialize the networking runtime.");
        return null;
    };

    var arena_state = std.heap.ArenaAllocator.init(c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var err_msg: []const u8 = "Unknown error.";
    const json = visualize(arena, io, input, &err_msg) catch {
        setError(err_msg);
        return null;
    };

    // Copy out of the arena into c_allocator memory with a sentinel.
    const out = c_allocator.allocSentinel(u8, json.len, 0) catch {
        setError("Out of memory.");
        return null;
    };
    @memcpy(out, json);
    return out.ptr;
}
