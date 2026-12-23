// Passive geometry / lifetime check. No event posting or screen capture.
import AppKit

@main @MainActor
enum IndicatorCheck {
    // Check the rendered shaft, including its sign, rather than just a
    // bounding box that would also pass for an arrow facing backwards.
    static func arrowMatches(_ path: CGPath?, dx: CGFloat, dy: CGFloat) -> Bool {
        var points: [CGPoint] = []
        path?.applyWithBlock { element in
            switch element.pointee.type {
            case .moveToPoint, .addLineToPoint:
                points.append(element.pointee.points[0])
            default: break
            }
        }
        guard points.count == 5 && points[1] == points[3] else { return false }
        let x = points[1].x - points[0].x, y = points[1].y - points[0].y
        let length = hypot(dx, dy)
        return abs(x - dx / length * 24) < 0.01 && abs(y - dy / length * 24) < 0.01
    }

    static func main() {
        let test = CGRect(x: -200, y: 50, width: 1000, height: 800)
        precondition(InputIndicator.position(x: 0, y: 0, in: test) == CGPoint(x: -200, y: 850))
        precondition(InputIndicator.position(x: 1000, y: 1000, in: test) == CGPoint(x: 799, y: 51))
        let laptop = CGRect(x: 0, y: 0, width: 1512, height: 982)
        let left = CGRect(x: -1080, y: -300, width: 1080, height: 1920)
        let top = CGRect(x: 0, y: 982, width: 1920, height: 1080)
        let frames = [laptop, left, top]
        precondition(InputIndicator.displayFrame(nil, in: [laptop]) == laptop)
        precondition(InputIndicator.displayFrame(nil, in: frames) == nil)
        precondition(InputIndicator.displayFrame("3024x1964", in: frames) == laptop)
        precondition(InputIndicator.displayFrame("2160x3840", in: frames) == left)
        precondition(InputIndicator.displayFrame("1280x720", in: frames) == top)
        precondition(InputIndicator.displayFrame("1280x720", in: frames + [top]) == nil)
        precondition(InputIndicator.displayFrame("1000x1000", in: frames) == nil)
        precondition(InputIndicator.displayFrame("0x0", in: frames) == nil)
        precondition(InputIndicator.position(x: 500, y: 500, in: left) == CGPoint(x: -540, y: 660))
        let center = CGPoint(x: 26, y: 26)
        for (dx, dy) in [(0, 120), (0, -120), (60, 0), (-60, 0), (-80, 100), (3, -4)] {
            let path = InputIndicator.scrollArrow(dx: dx, dy: dy, center: center)
            precondition(arrowMatches(path, dx: CGFloat(dx), dy: CGFloat(dy)))
        }
        precondition(InputIndicator.scrollArrow(dx: 0, dy: 0, center: center) == nil)
        precondition(InputIndicator.scrollArrow(dx: -10001, dy: 0, center: center) == nil)
        if CommandLine.arguments.dropFirst() == ["--geometry-only"] {
            print("Indicator geometry passed scaled, rotated, offset, ambiguous displays and six scroll directions.")
            return
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let screens = NSScreen.screens.map { $0.frame }
        guard let primary = screens.first else { print("No active displays"); exit(2) }
        let indicator = InputIndicator()
        precondition(indicator.ignoresMouseEvents && !indicator.canBecomeKey && !indicator.canBecomeMain)
        precondition(indicator.level.rawValue > NSWindow.Level.popUpMenu.rawValue)
        func visible(at point: CGPoint) -> Bool {
            guard let windows = CGWindowListCopyWindowInfo([.optionIncludingWindow],
                                                           CGWindowID(indicator.windowNumber))
                    as? [[String:Any]] else { return false }
            return windows.contains { info in
                guard (info[kCGWindowNumber as String] as? Int) == indicator.windowNumber,
                      (info[kCGWindowIsOnscreen as String] as? Bool) == true,
                      let bounds = info[kCGWindowBounds as String] as? [String:Any],
                      let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { return false }
                // Quartz has its origin at the top left of the primary screen.
                return abs(point.x - rect.midX) <= 1 && abs(primary.maxY - point.y - rect.midY) <= 1
            }
        }
        if CommandLine.arguments.dropFirst() == ["--active-screen-check"] {
            func layer(_ name: String) -> CAShapeLayer {
                indicator.contentView!.layer!.sublayers!.first { $0.name == name } as! CAShapeLayer
            }
            var checked = 0
            for frame in screens {
                let size = "\(Int(frame.width))x\(Int(frame.height))"
                guard InputIndicator.displayFrame(size[...], in: screens) == frame else {
                    print("Skipped ambiguous display \(size)")
                    continue
                }
                let expected = InputIndicator.position(x: 273, y: 690, in: frame)
                precondition(indicator.mark("screen \(size) point 273 690"[...]) == "S")
                RunLoop.main.run(until: Date().addingTimeInterval(0.10))
                func confirmed() -> Bool {
                    indicator.isVisible && indicator.target == expected && visible(at: expected)
                }
                precondition(confirmed(), "point location")
                indicator.accept("screen \(size) click 273 690"[...])
                RunLoop.main.run(until: Date().addingTimeInterval(0.08))
                precondition(confirmed() && !layer("center").isHidden, "click dot")
                for (dx, dy) in [(0, 120), (-60, 0), (3, -4)] {
                    indicator.accept("screen \(size) scroll \(dx) \(dy) 273 690"[...])
                    RunLoop.main.run(until: Date().addingTimeInterval(0.08))
                    precondition(confirmed() && layer("center").isHidden, "scroll visibility")
                    precondition(arrowMatches(layer("symbol").path, dx: CGFloat(dx), dy: CGFloat(dy)))
                }
                indicator.accept("screen \(size) blocked 273 690"[...])
                RunLoop.main.run(until: Date().addingTimeInterval(0.08))
                precondition(confirmed() && layer("center").isHidden, "blocked visibility")
                precondition(layer("symbol").path?.boundingBox.width == 14)
                if checked == 0 {
                    RunLoop.main.run(until: Date().addingTimeInterval(0.75))
                    precondition(!indicator.isVisible && indicator.target == nil, "blocked auto-dismiss")
                }
                indicator.accept("screen \(size) down left 273 690"[...])
                indicator.accept("screen \(size) blocked 300 700"[...])
                indicator.accept("screen \(size) scroll 50 30 400 540"[...])
                precondition(indicator.held == "left" && indicator.target == expected)
                indicator.accept("screen \(size) up left"[...])
                precondition(indicator.held == nil)
                precondition(indicator.mark("screen \(size) hide"[...]) == "S")
                guard !indicator.isVisible, indicator.target == nil else {
                    indicator.dismissIndicator()
                    print("Failed to verify indicator geometry or dismissal on \(size)")
                    exit(1)
                }
                checked += 1
                print("\(size) point, click, scroll arrows, blocked, drag retention and dismissal verified.")
            }
            print("Verified \(checked) of \(screens.count) active displays")
            if checked == 0 { exit(2) }
            // The actual Mac bridge sends deltas only. Check where the
            // overlay landed without moving the cursor or sending input.
            let mouse = NSEvent.mouseLocation
            if let frame = screens.first(where: { NSMouseInRect(mouse, $0, false) }) {
                let size = "\(Int(frame.width))x\(Int(frame.height))"
                if InputIndicator.displayFrame(size[...], in: screens) == frame {
                    let menu = NSPanel(contentRect: NSRect(x:mouse.x-40, y:mouse.y-40, width:80, height:80),
                                       styleMask:[.borderless,.nonactivatingPanel], backing:.buffered, defer:false)
                    menu.level = .popUpMenu
                    menu.ignoresMouseEvents = true
                    menu.alphaValue = 0.15
                    menu.orderFrontRegardless()
                    defer { menu.orderOut(nil) }
                    indicator.accept("screen \(size) scroll 0 -300"[...])
                    guard let target = indicator.target else { print("Cursor left display"); exit(2) }
                    RunLoop.main.run(until: Date().addingTimeInterval(0.08))
                    precondition(visible(at:target) && arrowMatches(layer("symbol").path,dx:0,dy:-300))
                    guard let ordered = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String:Any]],
                          let arrow = ordered.firstIndex(where: { $0[kCGWindowNumber as String] as? Int == indicator.windowNumber }),
                          let popup = ordered.firstIndex(where: { $0[kCGWindowNumber as String] as? Int == menu.windowNumber }),
                          arrow < popup else { print("Scroll marker below popup"); exit(1) }
                    print("Cursor-position scroll visible above menu-level panel.")
                }
            }
            precondition(indicator.mark("screen 32768x1 point 0 0") == "N")
            precondition(!indicator.isVisible && indicator.target == nil)
            return
        }
        guard screens.count == 1, let display = NSScreen.screens.first else {
            print("Window check requires one active display")
            exit(2)
        }
        indicator.accept("click 273 690")
        RunLoop.main.run(until: Date().addingTimeInterval(0.08))
        precondition(visible(at: InputIndicator.position(x: 273, y: 690, in: display.frame)), "click location")
        indicator.accept("down middle 273 690")
        indicator.accept("move 390 650")
        indicator.accept("up left")
        precondition(indicator.held == "middle")
        RunLoop.main.run(until: Date().addingTimeInterval(0.22))
        precondition(visible(at: InputIndicator.position(x: 390, y: 650, in: display.frame)), "drag location")
        indicator.accept("up middle")
        precondition(indicator.held == nil)
        RunLoop.main.run(until: Date().addingTimeInterval(0.85))
        precondition(!indicator.isVisible && indicator.target == nil, "release expiry")
        indicator.accept("down left")
        precondition(indicator.target != nil && indicator.held == "left")
        indicator.accept("hide")
        precondition(!indicator.isVisible && indicator.held == nil)
        print("Passive Mac ring passed click position, drag, matched release, fade, current cursor and reset.")
    }
}
