import Foundation
import Combine

struct GraphNode: Decodable {
    let id: UInt32
    let parent: Int64
    let name: String
    let path: String
    let kind: String
    let dtype: String
    let shape: String
    let params: UInt64
    let replicas: UInt32
    let depth: UInt32
    let tensor: Bool
    let aggregated: Bool
}

struct Graph: Decodable {
    let model: String
    let revision: String
    let totalParams: UInt64
    let totalTensors: UInt64
    let totalBytes: UInt64
    let shards: UInt32
    let dtypes: [String]
    let nodes: [GraphNode]
}

enum LoadState {
    case idle
    case loading
    case loaded(Graph)
    case failed(String)
}



enum FetchError: Error {
    case message(String)

    var message: String {
        switch self {
        case .message(let m): return m
        }
    }
}

final class ModelStore: ObservableObject {
    @Published var url: String
    @Published var state: LoadState = .idle
    /// Pinned link, kept across launches so the model loads without pasting.
    @Published private(set) var pinnedURL: String?

    private static let pinnedKey = "pinnedURL"

    init() {
        let pinned = UserDefaults.standard.string(forKey: Self.pinnedKey)
        pinnedURL = pinned
        url = pinned ?? ""
    }

    var isPinned: Bool {
        pinnedURL != nil && pinnedURL == url.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func togglePin() {
        if isPinned {
            pinnedURL = nil
            UserDefaults.standard.removeObject(forKey: Self.pinnedKey)
            return
        }
        let input = url.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return }
        pinnedURL = input
        UserDefaults.standard.set(input, forKey: Self.pinnedKey)
    }

    var isLoading: Bool {
        if case .loading = state { return true }
        return false
    }

    /// Runs the Zig core on the calling thread. Returns the decoded graph or
    /// the core's error message.
    static func fetch(_ input: String) -> Result<Graph, FetchError> {
        input.withCString { ptr in
            guard let jsonPtr = stv_visualize(ptr) else {
                // The core contract says stv_last_error is never NULL, but the
                // unannotated C pointer imports as an implicitly unwrapped
                // optional; bind it safely instead of trapping on nil.
                let errorPointer: UnsafePointer<CChar>? = stv_last_error()
                let message = errorPointer.map { String(cString: $0) } ?? "Unknown error."
                return .failure(.message(message))
            }
            defer { stv_free_string(jsonPtr) }
            let data = Data(bytes: jsonPtr, count: strlen(jsonPtr))
            do {
                return .success(try JSONDecoder().decode(Graph.self, from: data))
            } catch {
                return .failure(.message("Could not read the core response: \(error.localizedDescription)"))
            }
        }
    }

    func load() {
        let input = url.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty, !isLoading else { return }
        state = .loading
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let result = ModelStore.fetch(input)
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                switch result {
                case .success(let graph):
                    self.state = .loaded(graph)
                case .failure(let error):
                    self.state = .failed(error.message)
                }
            }
        }
    }
}

func formatCount(_ value: UInt64) -> String {
    let n = Double(value)
    switch n {
    case 1e12...: return String(format: "%.2fT", n / 1e12)
    case 1e9...: return String(format: "%.2fB", n / 1e9)
    case 1e6...: return String(format: "%.1fM", n / 1e6)
    case 1e3...: return String(format: "%.1fK", n / 1e3)
    default: return "\(value)"
    }
}

func formatBytes(_ value: UInt64) -> String {
    let n = Double(value)
    switch n {
    case 1e12...: return String(format: "%.2f TB", n / 1e12)
    case 1e9...: return String(format: "%.1f GB", n / 1e9)
    case 1e6...: return String(format: "%.0f MB", n / 1e6)
    case 1e3...: return String(format: "%.0f KB", n / 1e3)
    default: return "\(value) B"
    }
}

