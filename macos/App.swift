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

    /// Accessory apps get no menu bar of their own. The app menu routes
    /// Cmd+Q to terminate (there is no dock icon to quit from), and the Edit
    /// menu routes Cmd+V/C/X/A/Z to the text field.
    static func makeMainMenu() -> NSMenu {
        let menu = NSMenu()

        let appMenu = NSMenu(title: "Safetensor Visualizer")
        appMenu.addItem(withTitle: "Quit SafetensorVisualizer",
                        action: #selector(NSApplication.terminate(_:)),
                        keyEquivalent: "q")
        let appItem = NSMenuItem()
        appItem.submenu = appMenu
        menu.addItem(appItem)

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
            // Left-click toggles the popover; right-click opens the Quit menu.
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
            button.target = self
            button.action = #selector(statusItemClicked(_:))
            button.toolTip = "Safetensor Visualizer"
        }
        statusItem = item

        // Test hook: log the icon's screen frame and every click routed to it,
        // so click routing can be verified with synthetic mouse events.
        if env["STV_TEST_CLICKS"] != nil {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                Self.logClick("launch", frame: self.statusItemFrame())
            }
        }

        // Test hook: route a synthetic Cmd+Q through the main menu. If the
        // Quit item is wired, the app terminates right after logging.
        if env["STV_TEST_CMDQ"] != nil {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
                Self.logClick("cmdq firing", frame: nil)
                let event = NSEvent.keyEvent(
                    with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0,
                    windowNumber: 0, context: nil,
                    characters: "q", charactersIgnoringModifiers: "q", isARepeat: false, keyCode: 6)
                let handled = event.map { NSApp.mainMenu?.performKeyEquivalent(with: $0) ?? false } ?? false
                Self.logClick("cmdq handled=\(handled)", frame: nil)
            }
        }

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

    /// Left-click toggles the popover; right-click shows the menu. The app is
    /// an accessory with no dock icon, so this menu is the visible way to quit.
    @objc func statusItemClicked(_ sender: Any?) {
        let eventType = NSApp.currentEvent?.type
        if ProcessInfo.processInfo.environment["STV_TEST_CLICKS"] != nil {
            Self.logClick("click \(String(describing: eventType))", frame: statusItemFrame())
        }
        if eventType == .rightMouseUp {
            showStatusMenu()
        } else {
            togglePopover(sender)
        }
    }

    func showStatusMenu() {
        let menu = NSMenu(title: "Safetensor Visualizer")
        menu.addItem(withTitle: "Quit SafetensorVisualizer",
                     action: #selector(NSApplication.terminate(_:)),
                     keyEquivalent: "q")
        if ProcessInfo.processInfo.environment["STV_TEST_CLICKS"] != nil {
            Self.logClick("menu", frame: statusItemFrame())
        }
        guard let button = statusItem?.button, let window = button.window else { return }
        let screenFrame = window.convertToScreen(button.convert(button.bounds, to: nil))
        menu.popUp(positioning: nil,
                   at: NSPoint(x: screenFrame.minX, y: screenFrame.minY),
                   in: nil)
    }

    /// The status item button's frame in screen coordinates (nil when the icon
    /// is not currently visible, e.g. hidden by a menu-bar manager).
    func statusItemFrame() -> NSRect? {
        guard let button = statusItem?.button, let window = button.window else { return nil }
        return window.convertToScreen(button.convert(button.bounds, to: nil))
    }

    static func logClick(_ what: String, frame: NSRect?) {
        let line = "stv-click: \(what) frame=\(frame.map { String(describing: $0) } ?? "nil")\n"
        FileHandle.standardError.write(Data(line.utf8))
        let url = URL(fileURLWithPath: "/tmp/stv-clicks.log")
        var existing = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        existing += line
        try? existing.write(to: url, atomically: true, encoding: .utf8)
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
