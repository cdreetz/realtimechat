// Passive geometry / lifetime check. No event posting or screen capture.
import AppKit

@main @MainActor
enum IndicatorCheck {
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
        if CommandLine.arguments.dropFirst() == ["--geometry-only"] {
            print("Indicator geometry passed scaled, rotated, offset and ambiguous display checks.")
            return
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let screens = NSScreen.screens.map { $0.frame }
        guard let primary = screens.first else { print("No active displays"); exit(2) }
        let indicator = InputIndicator()
        precondition(indicator.ignoresMouseEvents && !indicator.canBecomeKey && !indicator.canBecomeMain)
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
                let confirmed = indicator.isVisible && indicator.target == expected && visible(at: expected)
                precondition(indicator.mark("screen \(size) hide"[...]) == "S")
                guard confirmed, !indicator.isVisible, indicator.target == nil else {
                    indicator.dismissIndicator()
                    print("Failed to verify indicator geometry or dismissal on \(size)")
                    exit(1)
                }
                checked += 1
                print("\(size) verified at \(expected) and cleared")
            }
            print("Verified \(checked) of \(screens.count) active displays")
            if checked == 0 { exit(2) }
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
