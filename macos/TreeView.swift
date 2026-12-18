import SwiftUI
import AppKit

/// `tree`-style view: one row per node, indented with box-drawing glyphs,
/// so the model reads top to bottom and never needs horizontal scrolling.
struct TreeView: View {
    let graph: Graph

    @StateW private var collapsed: Set<UInt32> = []
    @StateW private var query = ""
    @StateW private var currentMatch: UInt32?
    @StateW private var keyMonitor: Any?
    @FocusState private var searchFocused: Bool

    private struct Row: Identifiable {
        let node: GraphNode
        let prefix: String
        let hasChildren: Bool
        var id: UInt32 { node.id }
    }

    /// Walks the preorder node list, skipping descendants of collapsed nodes.
    private var rows: [Row] {
        var childrenByParent: [Int64: [GraphNode]] = [:]
        for node in graph.nodes {
            childrenByParent[node.parent, default: []].append(node)
        }

        var rows: [Row] = []
        func visit(_ node: GraphNode, indent: String, branch: String, childIndent: String) {
            let children = childrenByParent[Int64(node.id)] ?? []
            rows.append(Row(node: node, prefix: indent + branch, hasChildren: !children.isEmpty))
            guard !collapsed.contains(node.id) else { return }
            for (index, child) in children.enumerated() {
                let isLast = index == children.count - 1
                visit(child,
                      indent: indent + childIndent,
                      branch: isLast ? "└─ " : "├─ ",
                      childIndent: isLast ? "   " : "│  ")
            }
        }
        for root in childrenByParent[-1] ?? [] {
            visit(root, indent: "", branch: "", childIndent: "")
        }
        return rows
    }

    /// Matched against the path without the model name, which every path shares.
    private func isMatch(_ node: GraphNode) -> Bool {
        guard !query.isEmpty else { return false }
        let path = node.path.split(separator: ".", maxSplits: 1).last.map(String.init) ?? node.path
        return path.localizedCaseInsensitiveContains(query)
    }

    private var matches: [UInt32] {
        graph.nodes.filter(isMatch).map(\.id)
    }

    private func jumpToMatch(step: Int) {
        let all = matches
        guard !all.isEmpty else { return }

        let currentIndex = currentMatch.flatMap { all.firstIndex(of: $0) } ?? (step > 0 ? -1 : 0)
        // Reduce step mod count first so the summed index is always >= 0 (and
        // cannot overflow) for any step value, not just the ±1 used today.
        let next = all[(currentIndex + (step % all.count) + all.count) % all.count]

        // uniquingKeysWith: instead of uniqueKeysWithValues: so malformed core
        // output with duplicate node ids cannot trap here.
        let parentById: [UInt32: Int64] = Dictionary(
            graph.nodes.map { ($0.id, $0.parent) }, uniquingKeysWith: { first, _ in first })
        var ancestor = parentById[next] ?? -1
        while ancestor >= 0, let ancestorID = UInt32(exactly: ancestor) {
            collapsed.remove(ancestorID)
            ancestor = parentById[ancestorID] ?? -1
        }
        currentMatch = next
    }

    /// Nodes at or below `depth` that have children get collapsed; nil expands everything.
    private func collapse(toDepth maybe_depth: UInt32?) {
        guard let depth = maybe_depth else {
            collapsed = []
            return
        }
        let parents = Set(graph.nodes.map(\.parent))
        collapsed = Set(graph.nodes.filter { $0.depth >= depth && parents.contains(Int64($0.id)) }.map(\.id))
    }

    var body: some View {
        VStack(spacing: 0) {
            searchBar
            Divider()
            ScrollViewReader { proxy in
                ScrollView(.vertical) {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(rows) { row in
                            rowView(row)
                        }
                    }
                    .padding(.vertical, 6)
                    .padding(.horizontal, 10)
                }
                .onChange(of: currentMatch) { _, maybe_id in
                    guard let id = maybe_id else { return }
                    withAnimation { proxy.scrollTo(id, anchor: .center) }
                }
            }
            Divider()
            legend
        }
        .onAppear(perform: installTabMonitor)
        .onDisappear {
            if let monitor = keyMonitor {
                NSEvent.removeMonitor(monitor)
            }
            keyMonitor = nil
        }
    }

    /// Tab / Shift-Tab in the search field step through matches. A local
    /// monitor is used because the text field's editor consumes Tab for focus
    /// navigation before SwiftUI key handlers see it.
    private func installTabMonitor() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            let tabKeyCode: UInt16 = 48
            guard event.keyCode == tabKeyCode, searchFocused, !query.isEmpty else { return event }
            jumpToMatch(step: event.modifierFlags.contains(.shift) ? -1 : 1)
            return nil
        }
    }

    private var searchBar: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(.secondary)
            TextField("Search tensors (Tab: next, Shift-Tab: previous)", text: $query)
                .textFieldStyle(.plain)
                .focused($searchFocused)
                .onSubmit { jumpToMatch(step: 1) }
                .onChange(of: query) { _, _ in currentMatch = nil }
            if !query.isEmpty {
                let all = matches
                let position = currentMatch.flatMap { all.firstIndex(of: $0) }.map { "\($0 + 1)/" } ?? ""
                Text("\(position)\(all.count)")
                    .foregroundStyle(.secondary)
            }
            Menu {
                Button("Expand All") { collapse(toDepth: nil) }
                Button("Collapse to Depth 1") { collapse(toDepth: 1) }
                Button("Collapse to Depth 2") { collapse(toDepth: 2) }
                Button("Collapse to Depth 3") { collapse(toDepth: 3) }
            } label: {
                Image(systemName: "list.bullet.indent")
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help("Expand or collapse the tree")
        }
        .font(.system(size: 12, design: .monospaced))
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private func highlight(_ node: GraphNode) -> Color {
        if node.id == currentMatch {
            return Color.yellow.opacity(0.35)
        }
        if isMatch(node) {
            return Color.yellow.opacity(0.12)
        }
        return .clear
    }

    private func rowView(_ row: Row) -> some View {
        let node = row.node
        let color = kindColor(node.kind)
        return HStack(spacing: 0) {
            Text(row.prefix)
                .foregroundStyle(.tertiary)
                .fixedSize()
            Image(systemName: collapsed.contains(node.id) ? "chevron.right" : "chevron.down")
                .font(.system(size: 8, weight: .bold))
                .frame(width: 12)
                .foregroundStyle(.secondary)
                .opacity(row.hasChildren ? 1 : 0)
            Circle()
                .fill(color)
                .frame(width: 7, height: 7)
                .padding(.trailing, 5)
            Text(node.name)
                .fontWeight(node.tensor ? .regular : .semibold)
                .layoutPriority(2)
            if node.replicas > 1 {
                Text(" ×\(node.replicas)")
                    .foregroundStyle(color)
                    .layoutPriority(2)
            }
            if node.tensor && !node.shape.isEmpty {
                Text("  \(node.shape) \(node.dtype)")
                    .foregroundStyle(.secondary)
                    .truncationMode(.middle)
            }
            Spacer(minLength: 8)
            Text(sizeLabel(node))
                .foregroundStyle(.secondary)
                .layoutPriority(1)
        }
        .font(.system(size: 12, design: .monospaced))
        .lineLimit(1)
        .frame(height: 20)
        .background(highlight(node))
        .background(alignment: .leading) {
            GeometryReader { geometry in
                color.opacity(0.10)
                    .frame(width: geometry.size.width * share(node))
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            guard row.hasChildren else { return }
            if collapsed.contains(node.id) {
                collapsed.remove(node.id)
            } else {
                collapsed.insert(node.id)
            }
        }
        .help(node.path)
        .contextMenu {
            Button("Copy Path") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(node.path, forType: .string)
            }
        }
    }

    private func share(_ node: GraphNode) -> CGFloat {
        guard graph.totalParams > 0 else { return 0 }
        return min(1, CGFloat(node.params) / CGFloat(graph.totalParams))
    }

    /// shortcut: a non-tensor node uses its largest child's dtype, so mixed-dtype
    /// subtrees (quantized checkpoints) get an approximate size; report bytes from the core if that matters.
    private func sizeLabel(_ node: GraphNode) -> String {
        guard let width = dtypeBytes(node.dtype) else { return formatCount(node.params) }
        return "\(formatCount(node.params)) · \(formatBytes(node.params * width))"
    }

    private func dtypeBytes(_ dtype: String) -> UInt64? {
        switch dtype {
        case "F64", "I64", "U64": return 8
        case "F32", "I32", "U32": return 4
        case "BF16", "F16", "I16", "U16": return 2
        case "I8", "U8", "BOOL": return 1
        default: return dtype.hasPrefix("F8") ? 1 : nil
        }
    }

    private var legend: some View {
        HStack(spacing: 12) {
            ForEach([("embed", "Embed"), ("attn", "Attention"), ("mlp", "MLP"),
                     ("norm", "Norm"), ("head", "Head"), ("other", "Other")], id: \.0) { kind, label in
                HStack(spacing: 4) {
                    Circle()
                        .fill(kindColor(kind))
                        .frame(width: 7, height: 7)
                    Text(label)
                }
            }
            Spacer()
        }
        .font(.system(size: 10))
        .foregroundStyle(.secondary)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private func kindColor(_ kind: String) -> Color {
        switch kind {
        case "embed": return Color(red: 0.66, green: 0.55, blue: 0.98)
        case "attn": return Color(red: 0.38, green: 0.65, blue: 0.98)
        case "mlp": return Color(red: 0.30, green: 0.83, blue: 0.60)
        case "norm": return Color(red: 0.98, green: 0.75, blue: 0.30)
        case "head": return Color(red: 0.96, green: 0.45, blue: 0.62)
        default: return Color(red: 0.62, green: 0.67, blue: 0.78)
        }
    }
}
