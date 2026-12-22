// One-display helper for the Voice Lab. A marker is always passive. Only
// a distinct, short-lived click command can post a mouse event pair.
import AppKit
import QuartzCore

private enum Command: Equatable {
    case hide
    case point(Int, Int)
    case status(Int64)
    case authorize(Int64)
    case click(Int64, Int, Int)

    init?(_ line: String) {
        if line == "hide" { self = .hide; return }
        var fields = line.split(separator: " ", omittingEmptySubsequences: false)
        var stamp: Int64?
        if fields.first == "click" || fields.first == "status" || fields.first == "authorize" {
            guard fields.count >= 2, fields[1].count == 16,
                  let value = Int64(fields[1]), value > 0 else { return nil }
            if fields.first != "click" {
                guard fields.count == 2 else { return nil }
                self = fields.first == "authorize" ? .authorize(value) : .status(value)
                return
            }
            stamp = value
            fields.removeFirst(2)
        }
        guard fields.count == 2,
              fields.allSatisfy({ $0.utf8.count <= 4 && $0.utf8.allSatisfy { (48...57).contains($0) } }),
              let x = Int(fields[0]), let y = Int(fields[1]), x <= 1000, y <= 1000
        else { return nil }
        self = stamp.map { .click($0, x, y) } ?? .point(x, y)
    }

    func position(in screens: [CGRect]) -> CGPoint? {
        guard case let .point(x, y) = self, screens.count == 1,
              let frame = screens.first, !frame.isEmpty else { return nil }
        // AppKit's origin is bottom left. Use the full frame, including
        // the menu bar and Dock, and keep the center on the display.
        let px = min(frame.width - 0.5, max(0.5, frame.width * CGFloat(x) / 1000))
        let py = min(frame.height - 0.5, max(0.5, frame.height * CGFloat(y) / 1000))
        return CGPoint(x: frame.minX + px, y: frame.maxY - py)
    }
}

private func fresh(_ stamp: Int64, now: Int64 = Int64(Date().timeIntervalSince1970 * 1_000_000)) -> Bool {
    // Bound time in the browser, loopback socket, pipe and AppKit queue together.
    (-1_000...300_000).contains(now - stamp)
}

private func clickTarget(_ x: Int, _ y: Int, bounds: CGRect) -> CGPoint {
    // CoreGraphics event coordinates have the same top-left origin as the image.
    CGPoint(x: bounds.minX + min(bounds.width - 1, floor(bounds.width * CGFloat(x) / 1000)),
            y: bounds.minY + min(bounds.height - 1, floor(bounds.height * CGFloat(y) / 1000)))
}

private func permission() -> String {
    var count: UInt32 = 0
    guard CGGetActiveDisplayList(0, nil, &count) == .success, count == 1 else { return "multiple_displays" }
    return CGPreflightPostEventAccess() ? "ready" : "accessibility_denied"
}

private let clickHelperID = "com.cdreetz.VoiceLabClicks"

private func postClick(_ stamp: Int64, _ x: Int, _ y: Int) -> String {
    guard fresh(stamp) else { return "click_expired" }
    let access = permission()
    guard access == "ready" else { return access }
    let bounds = CGDisplayBounds(CGMainDisplayID())
    guard !bounds.isEmpty, !CGEventSource.buttonState(.combinedSessionState, button: .left) else {
        return "click_failed"
    }
    let target = clickTarget(x, y, bounds: bounds)
    guard let down = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown,
                             mouseCursorPosition: target, mouseButton: .left),
          let up = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp,
                           mouseCursorPosition: target, mouseButton: .left) else { return "click_failed" }
    for event in [down, up] {
        event.flags = []
        event.setIntegerValueField(.mouseEventClickState, value: 1)
    }
    guard fresh(stamp) else { return "click_expired" }
    down.post(tap: .cghidEventTap)
    up.post(tap: .cghidEventTap)
    return "posted"
}

@MainActor
private final class Marker: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    // Near the display edges the ring may extend offscreen. Never move the dot.
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }

    private let ink = CALayer()
    private let pulse = CALayer()
    private var accessChecked = false

    init() {
        let rect = CGRect(x: 0, y: 0, width: 96, height: 96)
        super.init(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: false)
        isReleasedWhenClosed = false
        isRestorable = false
        hidesOnDeactivate = false
        isMovable = false
        ignoresMouseEvents = true
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = .statusBar
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .transient]
        guard let view = contentView else { return }
        view.wantsLayer = true
        ink.frame = rect
        ink.opacity = 0
        view.layer?.addSublayer(ink)
        pulse.frame = rect
        ink.addSublayer(pulse)

        let dark = NSColor(srgbRed: 0.02, green: 0.08, blue: 0.11, alpha: 1).cgColor
        let mint = NSColor(srgbRed: 0.22, green: 1, blue: 0.74, alpha: 1).cgColor
        func circle(_ layer: CALayer, radius: CGFloat, width: CGFloat, stroke: CGColor, fill: CGColor? = nil) {
            let shape = CAShapeLayer()
            shape.frame = rect
            shape.path = CGPath(ellipseIn: rect.insetBy(dx: 48-radius, dy: 48-radius), transform: nil)
            shape.strokeColor = stroke
            shape.fillColor = fill
            shape.lineWidth = width
            layer.addSublayer(shape)
        }
        circle(pulse, radius: 22, width: 7, stroke: dark)
        circle(pulse, radius: 22, width: 3.5, stroke: mint)
        circle(ink, radius: 4.5, width: 2, stroke: dark, fill: mint)
        NotificationCenter.default.addObserver(self, selector: #selector(hideMarker),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    @objc func hideMarker() {
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        orderOut(nil)
        ink.removeAllAnimations()
        pulse.removeAllAnimations()
    }

    func accept(_ command: Command) {
        switch command {
        case let .status(stamp):
            reply(stamp, permission())
            return
        case let .authorize(stamp):
            guard fresh(stamp) else { reply(stamp, "click_expired"); return }
            let state = permission()
            accessChecked = state == "ready"
            reply(stamp, state)
            if state == "accessibility_denied" {
                // Only a deliberate user toggle in the browser reaches this path.
                // Reveal the exact app that needs permission, even if macOS
                // has suppressed its one-time access dialog.
                NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
                if let settings = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                    NSWorkspace.shared.open(settings)
                }
            }
            return
        case let .click(stamp, x, y):
            guard accessChecked else { reply(stamp, "click_failed"); return }
            hideMarker()
            reply(stamp, postClick(stamp, x, y))
            return
        default: break
        }
        guard let center = command.position(in: NSScreen.screens.map({ $0.frame })) else {
            hideMarker()
            return
        }
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        setFrameOrigin(CGPoint(x: center.x - frame.width/2, y: center.y - frame.height/2))
        orderFrontRegardless()
        let fade = CAKeyframeAnimation(keyPath: "opacity")
        fade.values = [1, 1, 0]
        fade.keyTimes = [0, 0.75, 1]
        fade.duration = 3
        ink.add(fade, forKey: "fade")
        if !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            let beat = CABasicAnimation(keyPath: "transform.scale")
            beat.fromValue = 0.85
            beat.toValue = 1.35
            beat.autoreverses = true
            beat.duration = 0.5
            beat.repeatCount = 3
            beat.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            pulse.add(beat, forKey: "pulse")
        }
        perform(#selector(hideMarker), with: nil, afterDelay: 3)
    }

    private func reply(_ stamp: Int64, _ status: String) {
        FileHandle.standardOutput.write(Data("\(stamp) \(status)\n".utf8))
    }
}

private func selfTest() {
    let frame = CGRect(x: -200, y: 50, width: 1000, height: 800)
    precondition(Command("0 0")?.position(in: [frame]) == CGPoint(x: -199.5, y: 849.5))
    precondition(Command("1000 1000")?.position(in: [frame]) == CGPoint(x: 799.5, y: 50.5))
    precondition(Command("500 500")?.position(in: [frame]) == CGPoint(x: 300, y: 450))
    precondition(Command("750 250")?.position(in: [frame]) == CGPoint(x: 550, y: 650))
    precondition(Command("1 2")?.position(in: []) == nil)
    precondition(Command("1 2")?.position(in: [frame, frame]) == nil)
    precondition(Command("hide") == .hide)
    let stamp: Int64 = 1_700_000_000_000_000
    precondition(Command("click \(stamp) 1000 0") == .click(stamp, 1000, 0))
    precondition(Command("status \(stamp)") == .status(stamp))
    precondition(Command("authorize \(stamp)") == .authorize(stamp))
    precondition(clickTarget(0, 0, bounds: frame) == CGPoint(x: -200, y: 50))
    precondition(clickTarget(1000, 1000, bounds: frame) == CGPoint(x: 799, y: 849))
    precondition(clickTarget(750, 250, bounds: frame) == CGPoint(x: 550, y: 250))
    precondition(fresh(stamp, now: stamp + 299_999))
    precondition(!fresh(stamp, now: stamp + 300_001))
    precondition(!fresh(stamp, now: stamp - 1_001))
    for bad in ["", "1000", "-1 0", "0 1001", "1 2 3", "1.5 2", "hide 0",
                "click 1 2", "click \(stamp) 0 1001", "click \(stamp) 1 -1", "status \(stamp) 1"] {
        precondition(Command(bad) == nil)
    }
    print("Voice pointer geometry and command checks passed")
}

if CommandLine.arguments.dropFirst() == ["--self-test"] {
    selfTest()
} else if CommandLine.arguments.dropFirst() == ["--check-access"] {
    print(permission())
} else if CommandLine.arguments.dropFirst() == ["--bridge"],
          Bundle.main.bundleIdentifier == clickHelperID,
          isatty(STDIN_FILENO) == 0, isatty(STDOUT_FILENO) == 0 {
    let app = NSApplication.shared
    // LSUIElement already starts this bundle as an accessory. AppKit can
    // return false when asked to transition to the policy it already has.
    if app.activationPolicy() != .accessory {
        _ = app.setActivationPolicy(.accessory)
    }
    let marker = Marker()
    DispatchQueue.global(qos: .userInitiated).async {
        while let line = readLine() {
            let command = Command(line) ?? .hide
            DispatchQueue.main.sync { marker.accept(command) }
        }
        DispatchQueue.main.async { NSApp.terminate(nil) }
    }
    app.run()
} else if CommandLine.arguments.count == 1 && Bundle.main.bundleIdentifier == clickHelperID {
    // Double-clicking the helper never starts an input session.
    if permission() == "accessibility_denied",
       let settings = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
        NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
        NSWorkspace.shared.open(settings)
    }
} else {
    exit(2)
}
