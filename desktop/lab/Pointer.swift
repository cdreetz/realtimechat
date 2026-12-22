// Voice Lab's passive, one-display pointing helper. No input event access.
import AppKit
import QuartzCore

private enum Command: Equatable {
    case hide
    case point(Int, Int)

    init?(_ line: String) {
        if line == "hide" { self = .hide; return }
        let fields = line.split(separator: " ")
        guard fields.count == 2,
              fields.allSatisfy({ $0.utf8.count <= 4 && $0.utf8.allSatisfy { (48...57).contains($0) } }),
              let x = Int(fields[0]), let y = Int(fields[1]), x <= 1000, y <= 1000
        else { return nil }
        self = .point(x, y)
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

@MainActor
private final class Marker: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    // Near the display edges the ring may extend offscreen. Never move the dot.
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }

    private let ink = CALayer()
    private let pulse = CALayer()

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
    for bad in ["", "1000", "-1 0", "0 1001", "1 2 3", "1.5 2", "hide 0"] {
        precondition(Command(bad) == nil)
    }
    print("Voice pointer geometry and command checks passed")
}

if CommandLine.arguments.dropFirst() == ["--self-test"] {
    selfTest()
} else if CommandLine.arguments.count == 1 {
    let app = NSApplication.shared
    guard app.setActivationPolicy(.accessory) else { exit(1) }
    let marker = Marker()
    DispatchQueue.global(qos: .userInitiated).async {
        while let line = readLine() {
            let command = Command(line) ?? .hide
            DispatchQueue.main.sync { marker.accept(command) }
        }
        DispatchQueue.main.async { NSApp.terminate(nil) }
    }
    app.run()
} else {
    exit(2)
}
