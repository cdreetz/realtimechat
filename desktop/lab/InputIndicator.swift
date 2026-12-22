import AppKit

/// Visual feedback for posted input. This panel never activates, intercepts
/// events, moves the real cursor, or decides whether an input is authorized.
@MainActor
final class InputIndicator: NSPanel {
    private let ring = CAShapeLayer()
    private let outline = CAShapeLayer()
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
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        level = .statusBar
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .transient]
        contentView?.wantsLayer = true
        for layer in [outline, ring] {
            layer.frame = rect
            layer.path = CGPath(ellipseIn: rect.insetBy(dx: 11, dy: 11), transform: nil)
            layer.fillColor = nil
            contentView?.layer?.addSublayer(layer)
        }
        outline.strokeColor = NSColor(srgbRed: 0.02, green: 0.08, blue: 0.11, alpha: 0.8).cgColor
        outline.lineWidth = 3.5
        ring.lineWidth = 2
        NotificationCenter.default.addObserver(self, selector: #selector(dismissIndicator),
            name: NSApplication.didChangeScreenParametersNotification, object: nil)
    }

    @objc func dismissIndicator() {
        NSObject.cancelPreviousPerformRequests(withTarget: self)
        held = nil
        target = nil
        orderOut(nil)
    }

    // The helpers take 0…1000 coordinates from the top left of the image.
    // Mirror their integer rounding and flip Y for the AppKit screen.
    static func position(x: Int, y: Int, in screen: CGRect) -> CGPoint {
        let dx = min(screen.width - 1, floor(screen.width * CGFloat(x) / 1000))
        let dy = min(screen.height - 1, floor(screen.height * CGFloat(y) / 1000))
        return CGPoint(x: screen.minX + dx, y: screen.maxY - dy)
    }

    func accept(_ line: Substring) {
        let parts = line.split(separator: " ")
        guard let op = parts.first, op != "hide", NSScreen.screens.count == 1,
              let display = NSScreen.screens.first else { dismissIndicator(); return }
        let wasHeld = held != nil
        if op == "up" {
            guard wasHeld, parts.count == 2, parts[1] == "all" || parts[1] == held else { return }
            held = nil
        } else {
            guard ["click", "down", "move"].contains(op) else { return }
            let args = parts.dropFirst(op == "down" ? 2 : 1)
            if op == "down" {
                guard parts.count >= 2, ["left", "right", "middle"].contains(parts[1]) else { return }
            }
            if args.isEmpty && op != "move" {
                target = NSEvent.mouseLocation
            } else {
                guard args.count == 2, let x = Int(args.first!), let y = Int(args.last!),
                      (0...1000).contains(x), (0...1000).contains(y) else { return }
                target = Self.position(x: x, y: y, in: display.frame)
            }
            if op == "down" { held = parts[1] }
            if op == "click" { held = nil }
        }
        guard let target else { return }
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
        let duration: TimeInterval = held != nil ? 5 : (op == "move" ? 1.15 : 0.75)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        ring.strokeColor = held != nil
            ? NSColor(srgbRed: 1, green: 0.72, blue: 0.25, alpha: 1).cgColor
            : NSColor(srgbRed: 0.2, green: 1, blue: 0.73, alpha: 1).cgColor
        for layer in [outline, ring] {
            layer.removeAllAnimations()
            layer.opacity = held == nil && op == "move" ? 0.67 : 1
            if motion && op != "move" {
                let pulse = CAKeyframeAnimation(keyPath: "transform.scale")
                pulse.values = [0.84, 1.28, 1]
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
