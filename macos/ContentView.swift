import SwiftUI
#if canImport(AppKit)
import AppKit
#endif

struct ContentView: View {
    @StateObjectW private var store = ModelStore()
    @StateW private var screenshotPath: String?

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            content
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 480, minHeight: 360)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear(perform: handleTestArgs)
        .onReceive(store.$state) { newState in
            guard let path = screenshotPath else { return }
            switch newState {
            case .loaded, .failed:
                screenshotPath = nil
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                    Self.captureWindow(to: path)
                }
            default:
                break
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: "circle.hexagongrid.fill")
                    .foregroundStyle(.tint)
                Text("Safetensor Visualizer")
                    .font(.headline)
                Spacer()
                if case .loaded(let graph) = store.state {
                    Text(graph.model)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
            }
            HStack(spacing: 8) {
                TextField("huggingface.co/org/model", text: $store.url)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 13, design: .monospaced))
                    .onSubmit { store.load() }
                Button(action: { store.togglePin() }) {
                    Image(systemName: store.isPinned ? "pin.fill" : "pin")
                }
                .help(store.isPinned ? "Unpin this model" : "Pin this model so it loads automatically")
                .disabled(store.url.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                Button("Visualize") { store.load() }
                    .keyboardShortcut(.return)
                    .disabled(store.url.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || store.isLoading)
            }
        }
        .padding(12)
    }

    @ViewBuilder
    private var content: some View {
        switch store.state {
        case .idle:
            ContentUnavailableView {
                Label("Paste a model link", systemImage: "link")
            } description: {
                Text("Tensor shapes are read straight from the safetensors headers over HTTP range requests — no multi-GB downloads.")
            }
        case .loading:
            VStack(spacing: 10) {
                ProgressView()
                Text("Fetching tensor headers from Hugging Face…")
                    .foregroundStyle(.secondary)
            }
        case .failed(let message):
            ContentUnavailableView {
                Label("Couldn't load model", systemImage: "exclamationmark.triangle")
            } description: {
                Text(message)
            }
        case .loaded(let graph):
            VStack(spacing: 0) {
                summaryBar(graph)
                Divider()
                TreeView(graph: graph)
            }
        }
    }

    private func summaryBar(_ graph: Graph) -> some View {
        HStack(spacing: 16) {
            Label("\(formatCount(graph.totalParams)) params", systemImage: "cube")
            Label("\(graph.totalTensors) tensors", systemImage: "square.stack.3d.up")
            Label("\(graph.shards) shard\(graph.shards == 1 ? "" : "s")", systemImage: "square.on.square")
            Label(formatBytes(graph.totalBytes), systemImage: "internaldrive")
            if !graph.dtypes.isEmpty {
                Text(graph.dtypes.joined(separator: ", "))
                    .layoutPriority(-1)
                    .help(graph.dtypes.joined(separator: ", "))
            }
            Spacer()
        }
        .font(.system(size: 11, design: .monospaced))
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
    }

    /// Test hooks, configured through environment variables (command-line
    /// arguments would make macOS treat the launch as "open file" and
    /// suppress the window): STV_TEST_URL loads a model on appear,
    /// STV_TEST_SCREENSHOT captures the window once loading finishes.
    private func handleTestArgs() {
        let env = ProcessInfo.processInfo.environment
        if let path = env["STV_TEST_SCREENSHOT"] {
            screenshotPath = path
        }
        if let url = env["STV_TEST_URL"] {
            store.url = url
            store.load()
        } else if store.pinnedURL != nil {
            store.load()
        }
    }

    /// Renders the app's own window to a PNG (no screen-recording permission
    /// needed) and exits. Used by the test hooks for verification.
    #if canImport(AppKit)
    static func captureWindow(to path: String) {
        let url = URL(fileURLWithPath: path)
        // Pick the largest visible window (the popover or test window), not
        // the tiny status-item button window.
        let candidates = NSApp.windows.filter { $0.isVisible && $0.contentView != nil }
        guard let window = candidates.max(by: {
            $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height
        }),
              let view = window.contentView else {
            try? Data("no-window".utf8).write(to: url)
            exit(2)
        }
        window.displayIfNeeded()
        let bounds = view.bounds
        guard let rep = view.bitmapImageRepForCachingDisplay(in: bounds) else { exit(3) }
        view.cacheDisplay(in: bounds, to: rep)
        guard let data = rep.representation(using: .png, properties: [:]) else { exit(4) }
        try? data.write(to: url)
        exit(0)
    }
    #endif
}
