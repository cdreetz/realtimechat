import AppKit

/// This window exists only after the user opens the window-control settings.
/// It doesn't prompt for TCC, start a controller, or change session mode.
@MainActor
final class AccessGuide: NSPanel {
    private let icon: BundleDragIcon
    private let detail = NSTextField(wrappingLabelWithString: "")
    private let verify = NSButton(title: "Check access", target: nil, action: nil)
    private let show = NSButton(title: "Show in Finder", target: nil, action: nil)
    private let instructions: String
    private let check: () -> Void

    init(build: String, pane: String, app: URL, valid: @escaping () -> Bool,
         check: @escaping () -> Void) {
        self.check = check
        instructions = "Drag this icon into \(pane) and enable it. If the switch is already on, click Check access first."
        icon = BundleDragIcon(app: app, valid: valid)
        super.init(contentRect: .zero, styleMask: [.titled, .closable, .utilityWindow],
                   backing: .buffered, defer: false)
        title = "Window access · Build \(build)"
        isFloatingPanel = true
        hidesOnDeactivate = false
        isRestorable = false
        isReleasedWhenClosed = false
        let heading = NSTextField(labelWithString: "Realtime Desktop.app")
        heading.font = .systemFont(ofSize: 15, weight: .semibold)
        let number = NSTextField(labelWithString: "Build \(build)")
        number.textColor = .secondaryLabelColor
        let name = NSStackView(views: [heading, number])
        name.orientation = .vertical
        name.alignment = .leading
        name.spacing = 3
        let identity = NSStackView(views: [icon, name])
        identity.alignment = .centerY
        identity.spacing = 12
        detail.preferredMaxLayoutWidth = 292
        detail.setAccessibilityLabel("Window access instructions")
        show.target = self
        show.action = #selector(reveal)
        verify.target = self
        verify.action = #selector(recheck)
        let buttons = NSStackView(views: [show, verify])
        let content = NSStackView(views: [identity, detail, buttons])
        content.orientation = .vertical
        content.alignment = .leading
        content.spacing = 12
        content.edgeInsets = NSEdgeInsets(top: 14, left: 16, bottom: 16, right: 16)
        contentView = content
        detail.widthAnchor.constraint(equalToConstant: 292).isActive = true
        icon.widthAnchor.constraint(equalToConstant: 58).isActive = true
        icon.heightAnchor.constraint(equalToConstant: 58).isActive = true
        icon.changed = { [weak self] in self?.invalidated() }
        status(instructions)
    }

    private func status(_ text: String) {
        detail.stringValue = text
        // Leading-aligned stack views can omit the trailing inset from
        // fittingSize. Keep an explicit gutter on both sides of the text.
        if let size = contentView?.fittingSize {
            setContentSize(NSSize(width: max(size.width, detail.preferredMaxLayoutWidth + 32),
                                  height: size.height))
        }
    }

    func present(beside window: NSWindow) {
        let screen = window.screen ?? NSScreen.main
        if let area = screen?.visibleFrame {
            setFrameTopLeftPoint(NSPoint(x: area.minX + 16, y: area.maxY - 32))
        } else {
            center()
        }
        orderFrontRegardless()
    }

    @objc private func reveal() {
        guard let app = icon.verifiedURL() else { return }
        NSWorkspace.shared.activateFileViewerSelecting([app])
    }

    @objc private func recheck() {
        guard verify.isEnabled, icon.verifiedURL() != nil else { return }
        check()
    }

    func checking() {
        verify.isEnabled = false
        verify.title = "Check access"
        verify.action = #selector(recheck)
        status("Checking this app and its desktop helper…")
    }

    func update(_ access: ControlAccess) {
        guard icon.verifiedURL() != nil else { return }
        verify.title = "Check access"
        verify.action = #selector(recheck)
        icon.isHidden = access.application
        show.isHidden = access.application
        verify.isEnabled = true
        if access.passed {
            status("Window control is ready. From the voice bar, choose … → Listen & control windows.")
            verify.title = "Done"
            verify.action = #selector(performClose(_:))
        } else if access.application {
            status("App access is on. The helper hasn’t passed yet. Leave the switch on, reopen this build and check again.")
        } else {
            status("macOS denied this build. " + ControlAccess.replaceStaleEntry)
        }
    }

    private func invalidated() {
        icon.isHidden = true
        show.isHidden = true
        verify.isEnabled = false
        status("This copy changed or is no longer active. Quit and reopen the intended app before granting access.")
    }
}

/// A drag writes a single file URL to the dedicated drag pasteboard.
/// Verify the file against the running app at gesture time. No move or
/// delete operation and no contents, credentials or general clipboard.
@MainActor
final class BundleDragIcon: NSView, NSDraggingSource {
    private let app: URL
    private let valid: () -> Bool
    private let image: NSImage
    var changed: (() -> Void)?

    init(app: URL, valid: @escaping () -> Bool) {
        self.app = app
        self.valid = valid
        image = NSWorkspace.shared.icon(forFile: app.path)
        super.init(frame: NSRect(x: 0, y: 0, width: 58, height: 58))
        toolTip = "Drag Realtime Desktop.app into the app list in System Settings"
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Drag this copy of Realtime Desktop to System Settings")
    }

    required init?(coder: NSCoder) { nil }
    override var intrinsicContentSize: NSSize { NSSize(width: 58, height: 58) }
    override func draw(_ dirtyRect: NSRect) { image.draw(in: bounds) }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) {}

    func verifiedURL() -> URL? {
        guard valid() else { changed?(); return nil }
        return app
    }

    override func mouseDragged(with event: NSEvent) {
        guard let app = verifiedURL() else { return }
        let item = NSDraggingItem(pasteboardWriter: app as NSURL)
        item.setDraggingFrame(bounds, contents: image)
        beginDraggingSession(with: [item], event: event, source: self)
    }

    func draggingSession(_ session: NSDraggingSession,
                         sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation {
        context == .outsideApplication ? [.link, .copy, .generic] : []
    }
}
