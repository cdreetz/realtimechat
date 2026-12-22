// Passive geometry / lifetime check. No event posting or screen capture.
import AppKit

@main @MainActor
enum IndicatorCheck {
    static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let test = CGRect(x: -200, y: 50, width: 1000, height: 800)
        precondition(InputIndicator.position(x: 0, y: 0, in: test) == CGPoint(x: -200, y: 850))
        precondition(InputIndicator.position(x: 1000, y: 1000, in: test) == CGPoint(x: 799, y: 51))
        guard NSScreen.screens.count == 1, let display = NSScreen.screens.first else {
            print("Window check requires one active display")
            exit(2)
        }
        let indicator = InputIndicator()
        precondition(indicator.ignoresMouseEvents && !indicator.canBecomeKey && !indicator.canBecomeMain)
        func visible(at point: CGPoint) -> Bool {
            guard let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID)
                    as? [[String:Any]] else { return false }
            return windows.contains { info in
                guard (info[kCGWindowNumber as String] as? Int) == indicator.windowNumber,
                      let bounds = info[kCGWindowBounds as String] as? [String:Any],
                      let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { return false }
                return abs(point.x - rect.midX) <= 1 && abs(display.frame.maxY - point.y - rect.midY) <= 1
            }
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
