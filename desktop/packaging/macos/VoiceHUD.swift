import AppKit
import WebKit

/// The only always-on desktop surface. It cannot take keyboard focus,
/// even when clicked over a text field in a different application.
@MainActor
final class VoiceHUD: NSPanel {
    enum Tint { case idle, listening, attention }
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    private let shell = NSView()
    private let rail = NSView()
    private let icon = NSImageView()
    private let label = NSTextField(labelWithString: "")
    private let detail = NSTextField(labelWithString: "")
    private let main = NSButton()
    private let stop = NSButton()
    private let more = NSButton()
    private let item: NSStatusItem?
    private let mint = NSColor(srgbRed: 0.45, green: 0.95, blue: 0.76, alpha: 1)
    private let amber = NSColor(srgbRed: 1, green: 0.79, blue: 0.47, alpha: 1)
    private let ink = NSColor(srgbRed: 0.067, green: 0.11, blue: 0.116, alpha: 1)
    var primary: () -> Void = {}
    var halt: () -> Void = {}
    var options: () -> NSMenu = { NSMenu() }
    var statusVisible: Bool { item?.isVisible == true }

    init(testing: Bool) {
        item = testing ? nil : NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init(contentRect: NSRect(x: 0, y: 0, width: 236, height: 48),
                   styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        title = "Realtime Voice"
        isReleasedWhenClosed = false
        isRestorable = false
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        isFloatingPanel = true
        isMovableByWindowBackground = true
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        level = .floating
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        animationBehavior = .none
        // Don't include the control surface in the app's own screen questions.
        sharingType = .none
        appearance = NSAppearance(named: .darkAqua)
        contentView = shell
        shell.wantsLayer = true
        shell.layer?.cornerRadius = 24
        shell.layer?.masksToBounds = true
        shell.layer?.backgroundColor = ink.cgColor
        rail.frame = shell.bounds
        rail.wantsLayer = true
        rail.layer?.backgroundColor = ink.cgColor
        rail.layer?.cornerRadius = 24
        rail.layer?.borderWidth = 1
        rail.layer?.borderColor = NSColor.white.withAlphaComponent(0.14).cgColor
        shell.addSubview(rail)
        // VoiceOver must not expose controls behind the compact bar.
        shell.setAccessibilityChildren([rail])
        icon.frame = NSRect(x: 8, y: 8, width: 32, height: 32)
        icon.wantsLayer = true
        icon.layer?.cornerRadius = 16
        icon.setAccessibilityElement(false)
        rail.addSubview(icon)
        label.frame = NSRect(x: 48, y: 23, width: 120, height: 17)
        detail.frame = NSRect(x: 48, y: 9, width: 120, height: 13)
        for (field, size, weight) in [(label, 13.0, NSFont.Weight.semibold), (detail, 10.5, .medium)] {
            field.font = .systemFont(ofSize: size, weight: weight)
            field.textColor = field === label ? .white : NSColor.white.withAlphaComponent(0.71)
            field.lineBreakMode = .byTruncatingTail
            field.setAccessibilityElement(false)
            rail.addSubview(field)
        }
        func button(_ b: NSButton, _ x: CGFloat, _ width: CGFloat, _ action: Selector, _ hint: String) {
            b.frame = NSRect(x: x, y: 6, width: width, height: 36)
            b.isBordered = false
            b.title = ""
            b.target = self
            b.action = action
            b.setButtonType(.momentaryChange)
            b.setAccessibilityLabel(hint)
            b.toolTip = hint
            rail.addSubview(b)
        }
        button(main, 5, 160, #selector(activateVoice), "Start voice")
        button(stop, 166, 32, #selector(stopNow), "Stop microphone, speech and actions")
        button(more, 198, 32, #selector(menuAtBar), "Voice options")
        stop.image = symbol("stop.circle.fill", size: 21)
        stop.contentTintColor = NSColor(srgbRed: 1, green: 0.56, blue: 0.5, alpha: 1)
        more.image = symbol("ellipsis", size: 15)
        more.contentTintColor = .white
        if let b = item?.button {
            b.target = self
            b.action = #selector(menuAtStatus)
            b.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
        alignToScreen()
        update("Connecting…", "Realtime Voice", symbol: "waveform", tint: .idle,
               help: "Connecting to Realtime Desktop", enabled: false, canStop: false)
    }

    private func symbol(_ name: String, size: CGFloat) -> NSImage? {
        let image = NSImage(systemSymbolName: name, accessibilityDescription: nil)
        return image?.withSymbolConfiguration(.init(pointSize: size, weight: .semibold))
    }

    func alignToScreen() {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let area = screen.visibleFrame
        setFrameOrigin(NSPoint(x: area.maxX - frame.width - 16, y: area.maxY - frame.height - 14))
    }

    // Keep the authenticated media source in a real, visible window.
    // Its pixels and controls are covered by the opaque native rail.
    // The debug window uses this same instance, never a second session.
    func mount(_ page: WKWebView) {
        page.frame = NSRect(x: 0, y: 0, width: 840, height: 580)
        page.autoresizingMask = []
        shell.addSubview(page, positioned: .below, relativeTo: rail)
        shell.setAccessibilityChildren([rail])
    }

    func update(_ title: String, _ subtitle: String, symbol name: String, tint: Tint,
                help: String, enabled: Bool = true, canStop: Bool = true) {
        label.stringValue = title
        detail.stringValue = subtitle
        main.toolTip = help
        main.setAccessibilityLabel("\(title), \(subtitle)")
        main.setAccessibilityHelp(help)
        main.isEnabled = enabled
        stop.isEnabled = canStop
        let color: NSColor = tint == .listening ? mint : (tint == .attention ? amber : .white)
        icon.layer?.backgroundColor = color.withAlphaComponent(tint == .idle ? 0.10 : 0.17).cgColor
        icon.image = symbol(name, size: 16)
        icon.contentTintColor = color
        if let b = item?.button {
            b.image = symbol(name, size: 15)
            b.image?.isTemplate = true
            b.toolTip = "Realtime Voice · \(title) · \(subtitle)"
            b.setAccessibilityLabel(b.toolTip)
        }
    }

    func dispose() {
        orderOut(nil)
        if let item { NSStatusBar.system.removeStatusItem(item) }
    }

    @objc private func stopNow() { halt() }
    @objc private func activateVoice() { primary() }
    @objc private func menuAtBar() { popup(options()) }
    @objc private func menuAtStatus() {
        guard let button = item?.button else { return }
        options().popUp(positioning: nil, at: NSPoint(x: 0, y: button.bounds.minY), in: button)
    }
    func popup(_ menu: NSMenu) {
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: -3), in: shell)
    }
}
