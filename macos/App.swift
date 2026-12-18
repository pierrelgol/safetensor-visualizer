import SwiftUI
import AppKit

/// App shell: menu bar status item + popover hosting the SwiftUI view.
/// Built with plain AppKit rather than a MenuBarExtra scene so the popover
/// can also be driven programmatically in tests.
@main
struct SafetensorVisualizerApp {
    /// Static so the delegate stays alive for the process lifetime
    /// (NSApplication.delegate is weak).
    static let delegate = AppDelegate()

    static func main() {
        let app = NSApplication.shared
        app.delegate = delegate
        app.mainMenu = makeMainMenu()
        app.setActivationPolicy(.accessory)
        app.run()
    }

    /// Accessory apps get no menu bar, and without an Edit menu there is
    /// nothing to route Cmd+V/C/X/A/Z to the text field.
    static func makeMainMenu() -> NSMenu {
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        let editItem = NSMenuItem()
        editItem.submenu = edit
        let menu = NSMenu()
        menu.addItem(editItem)
        return menu
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    private var hostingController: NSHostingController<ContentView>?
    private var testWindow: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let env = ProcessInfo.processInfo.environment
        let hosting = NSHostingController(rootView: ContentView())
        hostingController = hosting

        if env["STV_TEST_WINDOW"] != nil {
            // Test mode: a regular window instead of the menu bar popover.
            let window = NSWindow(
                contentRect: NSRect(x: 120, y: 120, width: 1240, height: 880),
                styleMask: [.titled, .closable, .miniaturizable, .resizable],
                backing: .buffered, defer: false)
            window.title = "Safetensor Visualizer"
            window.contentViewController = hosting
            // Assigning the content controller can resize the window to the
            // view's intrinsic size; force the intended frame afterwards.
            window.setFrame(NSRect(x: 120, y: 120, width: 1240, height: 880), display: true)
            window.center()
            window.makeKeyAndOrderFront(nil)
            testWindow = window
            NSApp.activate()
            return
        }

        let popover = NSPopover()
        popover.contentViewController = hosting
        popover.behavior = .transient
        popover.contentSize = NSSize(width: 590, height: 740)
        self.popover = popover

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = item.button {
            button.image = NSImage(
                systemSymbolName: "circle.hexagongrid.fill",
                accessibilityDescription: "Safetensor Visualizer")
            button.target = self
            button.action = #selector(togglePopover(_:))
            button.toolTip = "Safetensor Visualizer"
        }
        statusItem = item

        // Test hook: show the popover without a click. The real status item may be
        // hidden by menu-bar managers (e.g. OmniWM Hidden Bar), so anchor to a
        // clear temporary view instead.
        if env["STV_TEST_POPOVER"] != nil {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                let anchor = NSWindow(
                    contentRect: NSRect(x: 500, y: 700, width: 40, height: 30),
                    styleMask: [.borderless], backing: .buffered, defer: false)
                anchor.alphaValue = 0
                anchor.isOpaque = false
                anchor.backgroundColor = .clear
                anchor.makeKeyAndOrderFront(nil)
                NSApp.activate()
                // A programmatically created NSWindow is not guaranteed to have
                // a content view; NSPopover.show(relativeTo:of:) requires one.
                if anchor.contentView == nil {
                    anchor.contentView = NSView(frame: NSRect(x: 0, y: 0, width: 40, height: 30))
                }
                guard let anchorView = anchor.contentView else { return }
                popover.show(relativeTo: NSRect(x: 0, y: 0, width: 40, height: 30),
                             of: anchorView, preferredEdge: .minY)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                    Self.logKeyRouting(in: popover.contentViewController?.view.window)
                }
            }
        }
    }

    /// Test hook: routes an in-process Cmd+A (no clipboard access) through
    /// the main menu, the same path Cmd+V takes.
    static func logKeyRouting(in window: NSWindow?) {
        let event = NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0,
            windowNumber: window?.windowNumber ?? 0, context: nil,
            characters: "a", charactersIgnoringModifiers: "a", isARepeat: false, keyCode: 0)
        let handled = event.map { NSApp.mainMenu?.performKeyEquivalent(with: $0) ?? false } ?? false
        let responder = window?.firstResponder.map { String(describing: type(of: $0)) } ?? "nil"
        FileHandle.standardError.write(Data("stv-test: cmd-a-handled=\(handled) first-responder=\(responder)\n".utf8))
    }

    @objc func togglePopover(_ sender: Any?) {
        guard let popover = popover, let button = statusItem?.button else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            NSApp.activate()
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
        }
    }
}
