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
        guard CommandLine.arguments.dropFirst() == ["--active-screen-check"] || screens.count == 1 else {
            print("Use --active-screen-check for multiple displays")
            exit(2)
        }
        // Shorten the idle delay for this test only.
        precondition(InputIndicator.idleSeconds == 30)
        let indicator = InputIndicator(idleTimeout: 0.90)
        let motion = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        func check(_ ok: Bool, _ label: String) {
            if !ok {
                indicator.dismissIndicator()
                print("Failed \(label)")
                exit(1)
            }
        }
        func run(_ duration: TimeInterval) {
            RunLoop.main.run(until: Date().addingTimeInterval(duration))
        }
        func visible(_ panel: InputIndicator, at point: CGPoint) -> Bool {
            guard let windows = CGWindowListCopyWindowInfo([.optionIncludingWindow],
                                                           CGWindowID(panel.windowNumber))
                    as? [[String:Any]] else { return false }
            return windows.contains { info in
                guard (info[kCGWindowNumber as String] as? Int) == panel.windowNumber,
                      (info[kCGWindowIsOnscreen as String] as? Bool) == true,
                      let bounds = info[kCGWindowBounds as String] as? [String:Any],
                      let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { return false }
                return abs(point.x - rect.midX) <= 1 && abs(primary.maxY - point.y - rect.midY) <= 1
            }
        }
        func layer(_ name: String, on panel: InputIndicator) -> CAShapeLayer {
            panel.contentView!.layer!.sublayers!.first { $0.name == name } as! CAShapeLayer
        }
        check(indicator.ignoresMouseEvents && !indicator.canBecomeKey && !indicator.canBecomeMain, "click through")
        check(indicator.level.rawValue > NSWindow.Level.popUpMenu.rawValue, "level")
        let cursor = layer("agent", on:indicator)
        let symbol = layer("symbol", on:indicator)
        let dot = layer("center", on:indicator)
        var checked = 0
        for frame in screens {
            let size = "\(Int(frame.width))x\(Int(frame.height))"
            guard InputIndicator.displayFrame(size[...], in: screens) == frame else { continue }
            func send(_ event: String) { indicator.accept("screen \(size) \(event)"[...]) }
            func point(_ x: Int, _ y: Int) -> CGPoint { InputIndicator.position(x:x,y:y,in:frame) }
            let start = point(500,500), click = point(273,690), scroll = point(769,315)
            send("begin")
            run(0.05)
            check(visible(indicator,at:start) && !cursor.isHidden && cursor.path != nil, "center")
            check(symbol.isHidden && dot.isHidden, "no false click on start")
            send("click 273 690")
            run(0.045)
            if motion {
                check(visible(indicator,at:indicator.tip) && indicator.tip != start && indicator.tip != click,
                      "moving from center")
                check(dot.isHidden, "no pulse in flight")
            }
            run(0.18)
            check(visible(indicator,at:click) && !dot.isHidden, "click location")
            check(!motion || cursor.animation(forKey:"press") != nil, "click animation")
            send("move 769 315")
            run(0.02)
            send("scroll 0 -300 769 315")
            run(0.22)
            check(visible(indicator,at:scroll) && !dot.isHidden, "scroll hotspot")
            check(arrowMatches(symbol.path,dx:0,dy:-300), "scroll direction")
            if motion {
                let tick = symbol.animation(forKey:"wheel") as? CAKeyframeAnimation
                let positions = tick?.values as? [NSValue]
                check(tick?.repeatCount == 2 && positions?.count == 3 &&
                      positions![0].pointValue.y > positions![1].pointValue.y, "scroll animation")
            }
            send("blocked 245 710")
            check(indicator.target == scroll && indicator.transient?.target == point(245,710), "blocked preserves cursor")
            check(layer("symbol",on:indicator.transient!).path?.boundingBox.width == 14, "blocked X")
            check(indicator.mark("screen \(size) point 273 690"[...]) == "S", "point acknowledgement")
            run(0.04)
            check(visible(indicator.transient!,at:click) && visible(indicator,at:scroll), "independent point")
            check(indicator.mark("screen \(size) hide"[...]) == "S", "dismiss point")
            check(indicator.transient?.isVisible == false && indicator.target == scroll, "point preserves cursor")
            if checked == 0 {
                run(0.76)
                check(indicator.isVisible && visible(indicator,at:scroll), "cursor persists after effect")
                run(0.38)
                check(!indicator.isVisible && indicator.target == scroll, "idle retains position")
                send("click 273 690")
                check(indicator.isVisible && (!motion || indicator.tip == scroll), "resumes from previous position")
                run(0.22)
                check(visible(indicator,at:click) && !dot.isHidden, "click after expiry")
                send("click 769 315")
                send("scroll -60 0 273 690")
                run(0.45)
                check(visible(indicator,at:click) && arrowMatches(symbol.path,dx:-60,dy:0), "queued wheel")
                for i in 0..<16 {
                    send("click \(i % 2 == 0 ? 190 : 810) \(200 + i * 40)")
                }
                run(0.58)
                check(visible(indicator,at:point(810,800)) && !dot.isHidden, "16-click burst final tip")
            }
            send("down middle 273 690")
            send("move 390 650")
            send("up left")
            check(indicator.held == "middle","matched release")
            run(0.46)
            check(visible(indicator,at:point(390,650)), "drag location")
            send("up middle")
            check(indicator.held == nil, "release")
            send("click 950 950")
            send("end")
            run(0.07)
            check(!indicator.isVisible && indicator.target == nil, "ending share cancels motion")
            checked += 1
            print("\(size) center, glide, click, scroll, point, drag and stop passed.")
        }
        check(checked > 0, "no unique displays")
        print("Verified \(checked) of \(screens.count) displays. Idle, resume and queued input passed.")
        let mouse = NSEvent.mouseLocation
        if let frame = screens.first(where: { NSMouseInRect(mouse, $0, false) }) {
            let size = "\(Int(frame.width))x\(Int(frame.height))"
            if InputIndicator.displayFrame(size[...], in:screens) == frame {
                let menu = NSPanel(contentRect:NSRect(x:mouse.x-40,y:mouse.y-40,width:80,height:80),
                                   styleMask:[.borderless,.nonactivatingPanel], backing:.buffered, defer:false)
                menu.level = .popUpMenu
                menu.ignoresMouseEvents = true
                menu.alphaValue = 0.15
                menu.orderFrontRegardless()
                defer { menu.orderOut(nil) }
                indicator.accept("screen \(size) scroll 0 -300"[...])
                guard let target = indicator.target else { print("Cursor left display"); exit(2) }
                run(0.26)
                check(visible(indicator,at:target) && arrowMatches(symbol.path,dx:0,dy:-300),"cursor scroll")
                guard let ordered = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String:Any]],
                      let arrow = ordered.firstIndex(where: { $0[kCGWindowNumber as String] as? Int == indicator.windowNumber }),
                      let popup = ordered.firstIndex(where: { $0[kCGWindowNumber as String] as? Int == menu.windowNumber }),
                      arrow < popup else { print("Scroll marker below popup"); exit(1) }
                print("Cursor-position scroll visible above menu-level panel.")
            }
        }
        indicator.accept("hide")
        check(indicator.mark("screen 32768x1 point 0 0") == "N", "unknown display")
        check(!indicator.isVisible && indicator.target == nil, "reset")
    }
}
