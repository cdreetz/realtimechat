import AppKit

/// Local, click-through feedback. Only confirmed events move the agent cursor.
/// Its animation never drives or delays the mouse, tool receipts or screenshots.
@MainActor
final class InputIndicator: NSPanel {
    static let idleSeconds: TimeInterval = 30
    private let timeout: TimeInterval
    private let cursor = CAShapeLayer()
    private let ring = CAShapeLayer()
    private let outline = CAShapeLayer()
    private let dot = CAShapeLayer()
    private let mint = NSColor(srgbRed: 0.32, green: 1, blue: 0.79, alpha: 1).cgColor
    private let amber = NSColor(srgbRed: 1, green: 0.72, blue: 0.25, alpha: 1).cgColor
    private let ink = NSColor(srgbRed: 0.02, green: 0.08, blue: 0.11, alpha: 1).cgColor
    private var display: CGRect?
    private(set) var held: Substring?
    private(set) var target: CGPoint?
    // A point or rejected target can flash without moving the agent's hotspot.
    private(set) var transient: InputIndicator?

    private enum Cue {
        case move, click, scroll(Int, Int), down, up, point, blocked
    }
    private struct Step {
        var tip: CGPoint
        var cue: Cue
        var dragging: Bool
        var received = CACurrentMediaTime()
    }
    private struct Flight {
        var step: Step
        let from: CGPoint
        let start: TimeInterval
        let duration: TimeInterval
    }
    private var flight: Flight?
    private var pending = [Step]()
    private var timer: Timer?
    private var nextMove: TimeInterval = 0
    private var motion: Bool { !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    private var center: CGPoint { CGPoint(x: ring.bounds.midX, y: ring.bounds.midY) }
    var tip: CGPoint { CGPoint(x: frame.midX, y: frame.midY) }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }

    init(idleTimeout: TimeInterval = InputIndicator.idleSeconds) {
        timeout = idleTimeout
        let rect = CGRect(x: 0, y: 0, width: 68, height: 68)
        super.init(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: false)
        isReleasedWhenClosed = false
        isRestorable = false
        hidesOnDeactivate = false
        isMovable = false
        ignoresMouseEvents = true
        sharingType = .none // Best effort for capture APIs that honor this hint.
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = NSWindow.Level(rawValue: NSWindow.Level.popUpMenu.rawValue + 1)
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .transient]
        contentView?.wantsLayer = true
        for layer in [cursor, outline, ring, dot] {
            layer.frame = rect
            layer.fillColor = nil
            layer.lineCap = .round
            layer.lineJoin = .round
            layer.isHidden = true
            contentView?.layer?.addSublayer(layer)
        }
        cursor.name = "agent"
        cursor.strokeColor = ink
        cursor.lineWidth = 1.8
        cursor.shadowColor = ink
        cursor.shadowOpacity = 0.48
        cursor.shadowOffset = CGSize(width: 0, height: -1)
        cursor.shadowRadius = 1.8
        ring.name = "symbol"
        dot.name = "center"
        outline.strokeColor = ink
        dot.strokeColor = ink
        dot.lineWidth = 1.5
        dot.path = CGPath(ellipseIn: rect.insetBy(dx: 30, dy: 30), transform: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(dismissIndicator),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    // Point the opposite way to the system cursor so the two remain distinct.
    // Mirror near an edge to keep the tail inside the shared monitor.
    private func drawCursor(at point: CGPoint, dragging: Bool) {
        guard let display else { return }
        let sx: CGFloat = point.x - display.minX < 25 ? 1 : -1
        let sy: CGFloat = point.y - display.minY < 28 ? 1 : -1
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: center.x + x * sx, y: center.y + y * sy)
        }
        let arrow = CGMutablePath()
        arrow.move(to: center)
        arrow.addLine(to: p(20, 14))
        arrow.addLine(to: p(11, 15))
        arrow.addLine(to: p(15, 23))
        arrow.addLine(to: p(10.5, 25))
        arrow.addLine(to: p(6.5, 17))
        arrow.addLine(to: p(1, 23))
        arrow.closeSubpath()
        cursor.path = arrow
        cursor.fillColor = dragging ? amber : mint
        cursor.isHidden = false
    }

    @objc func dismissIndicator() {
        transient?.dismissIndicator()
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        timer?.invalidate()
        timer = nil
        flight = nil
        pending.removeAll()
        nextMove = 0
        held = nil
        display = nil
        target = nil
        for layer in [cursor, outline, ring, dot] {
            layer.removeAllAnimations()
            layer.isHidden = true
        }
        orderOut(nil)
    }

    // Idle expiry hides the window but preserves the previous hotspot.
    @objc private func idle() {
        orderOut(nil)
    }

    @objc private func releaseDrag() {
        held = nil
        cursor.fillColor = mint
        clearCue()
    }

    private func clearCue() {
        for layer in [outline, ring, dot] {
            layer.removeAllAnimations()
            layer.isHidden = true
        }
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

    // A show_click is a separate temporary marker. Clearing it must not
    // reset the cursor that represents real posted input.
    func mark(_ line: Substring) -> String {
        let parts = line.split(separator: " ")
        let scoped = parts.first == "screen"
        let args = parts.dropFirst(scoped ? 2 : 0)
        transient?.dismissIndicator()
        if args.first == "hide" { return "S" }
        guard args.count == 3, args.first == "point" else { return "F" }
        let size = scoped ? parts[1] : nil
        guard Self.displayFrame(size, in: NSScreen.screens.map({ $0.frame })) != nil else { return "N" }
        accept(line)
        return transient?.isVisible == true ? "S" : "F"
    }

    private func showMarker(_ step: Step, duration: TimeInterval) {
        let panel = transient ?? InputIndicator()
        transient = panel
        panel.dismissIndicator()
        panel.target = step.tip
        panel.place(step.tip)
        panel.effect(step)
        panel.orderFrontRegardless()
        panel.perform(#selector(dismissIndicator), with: nil, afterDelay: duration)
    }

    func accept(_ line: Substring) {
        var parts = line.split(separator: " ")
        var size: Substring?
        if parts.first == "screen" {
            guard parts.count >= 3 else { dismissIndicator(); return }
            size = parts[1]
            parts.removeFirst(2)
        }
        guard let op = parts.first, op != "hide", op != "end",
              let screen = Self.displayFrame(size, in: NSScreen.screens.map({ $0.frame }))
        else { dismissIndicator(); return }
        if op == "begin" {
            guard parts.count == 1 else { return }
            start(on: screen)
            return
        }
        var args = parts.dropFirst()
        let cue: Cue
        switch op {
        case "point": cue = .point
        case "blocked": cue = .blocked
        case "click": cue = .click
        case "move": cue = .move
        case "down":
            guard parts.count >= 2, ["left","right","middle"].contains(parts[1]) else { return }
            args = args.dropFirst()
            cue = .down
        case "up":
            guard held != nil, parts.count == 2, parts[1] == "all" || parts[1] == held,
                  let target, display == screen else { return }
            held = nil
            enqueue(Step(tip: target, cue: .up, dragging: false))
            return
        case "scroll":
            guard parts.count == 3 || parts.count == 5,
                  let dx = Int(parts[1]), let dy = Int(parts[2]),
                  (-10000...10000).contains(dx), (-10000...10000).contains(dy),
                  dx != 0 || dy != 0 else { return }
            args = args.dropFirst(2)
            cue = .scroll(dx,dy)
        default: return
        }
        let point: CGPoint
        if args.isEmpty && ["click","down","scroll"].contains(op) {
            // Freeze the position at acknowledgement, before animation starts.
            let mouse = NSEvent.mouseLocation
            guard mouse.x >= screen.minX, mouse.x < screen.maxX,
                  mouse.y > screen.minY, mouse.y <= screen.maxY else { return }
            point = mouse
        } else {
            guard args.count == 2, let x = Int(args.first!), let y = Int(args.last!),
                  (0...1000).contains(x), (0...1000).contains(y) else { return }
            point = Self.position(x: x, y: y, in: screen)
        }
        if op == "blocked" || op == "point" || (held != nil && (op == "scroll" || op == "click")) {
            showMarker(Step(tip: point, cue: cue, dragging: false), duration: op == "point" ? 3 : 0.82)
            return
        }
        if display != screen || target == nil { start(on: screen) }
        if op == "down" { held = parts[1] }
        enqueue(Step(tip: point, cue: cue, dragging: held != nil))
    }

    private func place(_ point: CGPoint) {
        setFrameOrigin(CGPoint(x: point.x - frame.width / 2, y: point.y - frame.height / 2))
    }

    private func start(on frame: CGRect) {
        dismissIndicator()
        display = frame
        let initial = Self.position(x: 500, y: 500, in: frame)
        target = initial
        place(initial)
        drawCursor(at: initial, dragging: false)
        orderFrontRegardless()
        scheduleIdle()
    }

    private func scheduleIdle() {
        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 1
        fade.toValue = 0
        fade.beginTime = CACurrentMediaTime() + timeout
        fade.duration = 0.22
        fade.fillMode = .forwards
        fade.isRemovedOnCompletion = false
        cursor.add(fade, forKey: "idle")
        perform(#selector(idle), with: nil, afterDelay: timeout + fade.duration, inModes: [.common])
        if held != nil {
            perform(#selector(releaseDrag), with: nil, afterDelay: 5, inModes: [.common])
        }
    }

    private func enqueue(_ step: Step) {
        transient?.dismissIndicator()
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        cursor.removeAnimation(forKey: "idle")
        if !isVisible { orderFrontRegardless() }
        target = step.tip
        // A targeted scroll is a move followed immediately by a wheel.
        // Join the cue to the existing trip, without replaying the motion.
        if pending.isEmpty, let active = flight, case .move = active.step.cue,
           active.step.tip == step.tip {
            flight?.step = step
            if step.dragging != active.step.dragging {
                drawCursor(at: step.tip, dragging: step.dragging)
            }
            return
        }
        if let last = pending.last, case .move = last.cue,
           last.tip == step.tip || !last.dragging {
            pending.removeLast()
        }
        // Bound visual lag if a long sequence beats the display refresh rate.
        if pending.count >= 16 { pending.removeFirst() }
        pending.append(step)
        if timer == nil {
            let t = Timer(timeInterval: 1.0 / 90, target: self, selector: #selector(advance),
                          userInfo: nil, repeats: true)
            timer = t
            RunLoop.main.add(t, forMode: .common)
            advance()
        }
    }

    @objc private func advance() {
        let now = CACurrentMediaTime()
        if flight == nil {
            guard now >= nextMove, !pending.isEmpty else { return }
            let step = pending.removeFirst()
            let length = hypot(step.tip.x - tip.x, step.tip.y - tip.y)
            let duration = motion && length > 1 ? min(0.19, 0.07 + length / 8000) : 0
            // A long burst must not play back seconds behind the desktop.
            // Keep every click destination but shorten travel as actions age.
            let remaining = max(0, step.received + 0.27 - now)
            flight = Flight(step: step, from: tip, start: now,
                            duration: min(remaining,duration / Double(1 + pending.count)))
            clearCue()
            cursor.removeAnimation(forKey: "press")
            drawCursor(at: step.tip, dragging: step.dragging)
        }
        guard let f = flight else { return }
        let t = f.duration > 0 ? min(1, (now - f.start) / f.duration) : 1
        let eased = t * t * (3 - 2 * t)
        place(CGPoint(x: f.from.x + (f.step.tip.x - f.from.x) * eased,
                      y: f.from.y + (f.step.tip.y - f.from.y) * eased))
        guard t == 1 else { return }
        flight = nil
        effect(f.step)
        switch f.step.cue {
        case .click, .scroll, .down:
            nextMove = min(f.step.received + 0.30, now + 0.10 / Double(1 + pending.count))
        default: nextMove = 0
        }
        if pending.isEmpty {
            timer?.invalidate()
            timer = nil
            scheduleIdle()
        }
    }

    private func effect(_ step: Step) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        clearCue()
        let path: CGPath
        let duration: TimeInterval
        let color: CGColor
        var press = false
        var wheel: CGPoint?
        switch step.cue {
        case .move where !step.dragging: return
        case .scroll(let dx, let dy):
            guard let arrow = Self.scrollArrow(dx: dx, dy: dy, center: center) else { return }
            path = arrow
            color = NSColor(srgbRed: 0.20, green: 0.76, blue: 1, alpha: 1).cgColor
            duration = 0.78
            let length = hypot(CGFloat(dx), CGFloat(dy))
            wheel = CGPoint(x: CGFloat(dx)/length, y: CGFloat(dy)/length)
        case .blocked:
            let cross = CGMutablePath()
            let box = ring.bounds.insetBy(dx: 27, dy: 27)
            cross.move(to: CGPoint(x: box.minX, y: box.minY))
            cross.addLine(to: CGPoint(x: box.maxX, y: box.maxY))
            cross.move(to: CGPoint(x: box.minX, y: box.maxY))
            cross.addLine(to: CGPoint(x: box.maxX, y: box.minY))
            path = cross
            color = NSColor(srgbRed: 1, green: 0.39, blue: 0.37, alpha: 1).cgColor
            duration = 0.68
        case .point:
            path = CGPath(ellipseIn: ring.bounds.insetBy(dx: 18, dy: 18), transform: nil)
            color = mint
            duration = 3
        default:
            if case .click = step.cue { press = true }
            path = CGPath(ellipseIn: ring.bounds.insetBy(dx: 19, dy: 19), transform: nil)
            color = step.dragging ? amber : mint
            duration = 0.55
        }
        ring.strokeColor = color
        ring.lineWidth = wheel != nil ? 3.4 : 2.4
        ring.path = path
        outline.path = path
        outline.lineWidth = ring.lineWidth + 2.5
        dot.fillColor = color
        ring.isHidden = false
        outline.isHidden = false
        dot.isHidden = !press && wheel == nil
        if motion && press {
            let tap = CAKeyframeAnimation(keyPath: "transform.scale")
            tap.values = [1, 0.74, 1.08, 1]
            tap.duration = 0.21
            cursor.add(tap, forKey: "press")
        }
        for layer in [outline, ring, dot] where !layer.isHidden {
            if motion && layer !== dot {
                if let wheel {
                    // Keep the dot pinned to the event while the wheel ticks twice.
                    let tick = CAKeyframeAnimation(keyPath: "position")
                    tick.values = [-5.0, 5.0, 0.0].map {
                        NSValue(point: CGPoint(x: center.x + wheel.x * $0, y: center.y + wheel.y * $0))
                    }
                    tick.duration = 0.26
                    tick.repeatCount = 2
                    layer.add(tick, forKey: "wheel")
                } else {
                    let pulse = CAKeyframeAnimation(keyPath: "transform.scale")
                    pulse.values = press ? [0.35, 1.38, 1.1] : [0.84, 1.20, 1]
                    pulse.duration = 0.32
                    layer.add(pulse, forKey: "pulse")
                }
            }
            if !step.dragging {
                let fade = CAKeyframeAnimation(keyPath: "opacity")
                fade.values = [1, 1, 0]
                fade.keyTimes = [0, 0.62, 1]
                fade.duration = duration
                fade.fillMode = .forwards
                fade.isRemovedOnCompletion = false
                layer.add(fade, forKey: "fade")
            }
        }
    }
}
