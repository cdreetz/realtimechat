import AppKit

/// Visual feedback for posted input. This panel never activates, intercepts
/// events, moves the real cursor, or decides whether an input is authorized.
@MainActor
final class InputIndicator: NSPanel {
    private let ring = CAShapeLayer()
    private let outline = CAShapeLayer()
    private let dot = CAShapeLayer()
    // Feedback during a drag must not move the held ring or cancel its watchdog.
    private var transient: InputIndicator?
    private(set) var held: Substring?
    private(set) var target: CGPoint?

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }

    init() {
        let rect = CGRect(x: 0, y: 0, width: 52, height: 52)
        super.init(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: false)
        isReleasedWhenClosed = false
        isRestorable = false
        hidesOnDeactivate = false
        isMovable = false
        ignoresMouseEvents = true
        // Best effort for capture APIs that honor window sharing hints.
        sharingType = .none
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        // Standard popup menus sit above status-bar windows. A wheel
        // indicator inside a menu must stay visible without taking focus.
        level = NSWindow.Level(rawValue: NSWindow.Level.popUpMenu.rawValue + 1)
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .transient]
        contentView?.wantsLayer = true
        for layer in [outline, ring, dot] {
            layer.frame = rect
            layer.fillColor = nil
            layer.lineCap = .round
            layer.lineJoin = .round
            contentView?.layer?.addSublayer(layer)
        }
        ring.name = "symbol"
        dot.name = "center"
        outline.strokeColor = NSColor(srgbRed: 0.02, green: 0.08, blue: 0.11, alpha: 0.93).cgColor
        dot.strokeColor = outline.strokeColor
        dot.lineWidth = 1.5
        dot.path = CGPath(ellipseIn: rect.insetBy(dx: 22, dy: 22), transform: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(dismissIndicator),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    @objc func dismissIndicator() {
        transient?.dismissIndicator()
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        held = nil
        target = nil
        orderOut(nil)
    }

    // Form the shaft from tail to tip in AppKit's upward-positive space.
    // Keep the arrow legible even for a tiny delta or diagonal gesture.
    static func scrollArrow(dx: Int, dy: Int, center: CGPoint) -> CGPath? {
        guard (-10000...10000).contains(dx), (-10000...10000).contains(dy),
              dx != 0 || dy != 0 else { return nil }
        let length = hypot(CGFloat(dx), CGFloat(dy))
        let ux = CGFloat(dx) / length, uy = CGFloat(dy) / length
        func offset(_ forward: CGFloat, _ lateral: CGFloat = 0) -> CGPoint {
            CGPoint(x: center.x + forward * ux - lateral * uy,
                    y: center.y + forward * uy + lateral * ux)
        }
        let path = CGMutablePath()
        path.move(to: offset(-12))
        path.addLine(to: offset(12))
        path.move(to: offset(3, 8))
        path.addLine(to: offset(12))
        path.addLine(to: offset(3, -8))
        return path
    }

    // The helpers take 0…1000 coordinates from the top left of the image.
    // Mirror their integer rounding and flip Y for the AppKit screen.
    static func position(x: Int, y: Int, in screen: CGRect) -> CGPoint {
        let dx = min(screen.width - 1, floor(screen.width * CGFloat(x) / 1000))
        let dy = min(screen.height - 1, floor(screen.height * CGFloat(y) / 1000))
        return CGPoint(x: screen.minX + dx, y: screen.maxY - dy)
    }

    // A shared screen can be downscaled or Retina. Match its proportions,
    // never the window containing the browser. Ambiguous targets stay hidden.
    static func displayFrame(_ size: Substring?, in frames: [CGRect]) -> CGRect? {
        guard let size else { return frames.count == 1 ? frames.first : nil }
        let pair = size.split(separator: "x", omittingEmptySubsequences: false)
        guard pair.count == 2, let w = Int(pair[0]), let h = Int(pair[1]),
              (1...32768).contains(w), (1...32768).contains(h) else { return nil }
        let ratio = CGFloat(w) / CGFloat(h)
        let matches = frames.filter {
            !$0.isEmpty && abs(ratio / ($0.width / $0.height) - 1) < 0.01
        }
        return matches.count == 1 ? matches.first : nil
    }

    // A pipe write alone cannot tell the browser whether the shared
    // monitor was unique. Acknowledge only after ordering the real panel.
    func mark(_ line: Substring) -> String {
        let parts = line.split(separator: " ")
        let scoped = parts.first == "screen"
        let args = parts.dropFirst(scoped ? 2 : 0)
        if held != nil {
            if args.first == "hide" { transient?.dismissIndicator(); return "S" }
            return temporaryIndicator().mark(line)
        }
        dismissIndicator()
        if args.first == "hide" { return "S" }
        guard args.count == 3, args.first == "point" else { return "F" }
        let size = scoped ? parts[1] : nil
        guard Self.displayFrame(size, in: NSScreen.screens.map({ $0.frame })) != nil else { return "N" }
        accept(line)
        return isVisible && target != nil ? "S" : "F"
    }

    private func temporaryIndicator() -> InputIndicator {
        if let transient { return transient }
        let panel = InputIndicator()
        transient = panel
        return panel
    }

    func accept(_ line: Substring) {
        var parts = line.split(separator: " ")
        var size: Substring?
        if parts.first == "screen" {
            guard parts.count >= 3 else { dismissIndicator(); return }
            size = parts[1]
            parts.removeFirst(2)
        }
        if held != nil, let op = parts.first, ["blocked", "scroll", "click", "point"].contains(op) {
            temporaryIndicator().accept(line)
            return
        }
        guard let op = parts.first, op != "hide",
              let display = Self.displayFrame(size, in: NSScreen.screens.map({ $0.frame }))
        else { dismissIndicator(); return }
        let wasHeld = held != nil
        var arrow: CGPath?
        if op == "up" {
            guard wasHeld, parts.count == 2, parts[1] == "all" || parts[1] == held else { return }
            held = nil
        } else {
            guard ["click", "down", "move", "point", "scroll", "blocked"].contains(op) else { return }
            var args = parts.dropFirst()
            if op == "down" {
                guard parts.count >= 2, ["left", "right", "middle"].contains(parts[1]) else { return }
                args = args.dropFirst()
            } else if op == "scroll" {
                guard parts.count == 3 || parts.count == 5,
                      let dx = Int(parts[1]), let dy = Int(parts[2]) else { return }
                arrow = Self.scrollArrow(dx: dx, dy: dy, center: CGPoint(x: ring.bounds.midX, y: ring.bounds.midY))
                guard arrow != nil else { return }
                args = args.dropFirst(2)
            }
            if args.isEmpty && (op == "down" || op == "click" || op == "scroll") {
                let mouse = NSEvent.mouseLocation
                guard NSMouseInRect(mouse, display, false) else { dismissIndicator(); return }
                target = mouse
            } else {
                guard args.count == 2, let x = Int(args.first!), let y = Int(args.last!),
                      (0...1000).contains(x), (0...1000).contains(y) else { return }
                target = Self.position(x: x, y: y, in: display)
            }
            if op == "down" { held = parts[1] }
            if op == "click" || op == "point" { held = nil }
        }
        guard let target else { return }
        transient?.dismissIndicator()
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        let motion = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        if op != "up" {
            let origin = CGPoint(x: target.x - frame.width/2, y: target.y - frame.height/2)
            if motion && wasHeld && op == "move" && isVisible {
                // Even a drag, move and release in one fast batch should be legible.
                NSAnimationContext.runAnimationGroup { context in
                    context.duration = 0.13
                    // AppKit's animation proxy supports the full frame setter.
                    // setFrameOrigin alone leaves the panel at the drag start.
                    animator().setFrame(CGRect(origin: origin, size: frame.size), display: true)
                }
            } else {
                setFrameOrigin(origin)
            }
        }
        let duration: TimeInterval = switch op {
        case "point": 3
        case "scroll": 0.82
        case "blocked": 0.68
        case "click": 0.60
        default: held != nil ? 5 : (op == "move" ? 1.15 : 0.75)
        }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let path: CGPath
        if let arrow {
            path = arrow
            ring.strokeColor = NSColor(srgbRed: 0.20, green: 0.76, blue: 1, alpha: 1).cgColor
            ring.lineWidth = 3.4
        } else if op == "blocked" {
            let cross = CGMutablePath()
            let box = ring.bounds.insetBy(dx: 19, dy: 19)
            cross.move(to: CGPoint(x: box.minX, y: box.minY))
            cross.addLine(to: CGPoint(x: box.maxX, y: box.maxY))
            cross.move(to: CGPoint(x: box.minX, y: box.maxY))
            cross.addLine(to: CGPoint(x: box.maxX, y: box.minY))
            path = cross
            ring.strokeColor = NSColor(srgbRed: 1, green: 0.39, blue: 0.37, alpha: 1).cgColor
            ring.lineWidth = 2.8
        } else {
            path = CGPath(ellipseIn: ring.bounds.insetBy(dx: 11, dy: 11), transform: nil)
            ring.strokeColor = held != nil
                ? NSColor(srgbRed: 1, green: 0.72, blue: 0.25, alpha: 1).cgColor
                : NSColor(srgbRed: 0.2, green: 1, blue: 0.73, alpha: 1).cgColor
            ring.lineWidth = op == "click" ? 2.6 : 2
        }
        ring.path = path
        outline.path = path
        outline.lineWidth = ring.lineWidth + 2.5
        dot.isHidden = op != "click"
        dot.fillColor = ring.strokeColor
        for layer in [outline, ring, dot] {
            layer.removeAllAnimations()
            if layer.isHidden { continue }
            layer.opacity = held == nil && op == "move" ? 0.67 : 1
            if motion && op != "move" && layer !== dot {
                let pulse = CAKeyframeAnimation(keyPath: "transform.scale")
                pulse.values = op == "click" ? [0.40, 1.36, 1] : [0.84, 1.20, 1]
                pulse.duration = 0.32
                layer.add(pulse, forKey: "pulse")
            }
            if held == nil {
                let fade = CAKeyframeAnimation(keyPath: "opacity")
                fade.values = [layer.opacity, layer.opacity, 0]
                fade.keyTimes = [0, 0.62, 1]
                fade.duration = duration
                fade.fillMode = .forwards
                fade.isRemovedOnCompletion = false
                layer.add(fade, forKey: "fade")
            }
        }
        CATransaction.commit()
        if !isVisible { orderFrontRegardless() }
        perform(#selector(dismissIndicator), with: nil, afterDelay: duration)
    }
}
