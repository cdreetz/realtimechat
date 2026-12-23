// Passive Voice Lab annotations. All paths, text sizes and offsets are in the
// source picture's pixels. Only the annotation bitmap enters the clipboard.
import AppKit
import CoreText
import QuartzCore

private struct Ink {
    var color: CGColor? // nil means erase
    var width: CGFloat
    var speed: CGFloat = 0

    static func paint() -> Ink { Ink(color: CGColor(red: 1, green: 0.22, blue: 0.12, alpha: 1), width: 5) }
}

private enum DrawingStep {
    case segment(CGPoint, CGPoint, Ink)
    case cursor(CGPoint, CGPoint, CGFloat)
    case text(String, CGPoint, CGColor, CGFloat, CGFloat)
    case backdrop(CGColor?)
    case selection(CGPath)
    case copy(CGPath, Bool)
    case paste(CGPoint, CGFloat)
    case clear

    var duration: Double {
        switch self {
        case let .segment(a, b, ink) where ink.speed > 0: return hypot(b.x - a.x, b.y - a.y) / ink.speed
        case let .cursor(a, b, speed) where speed > 0: return hypot(b.x - a.x, b.y - a.y) / speed
        default: return 0
        }
    }
}

private enum InvalidDrawing: Error { case command }

private func color(_ token: String) -> CGColor? {
    let names = [
        "red": "ff342c", "orange": "ff8c00", "yellow": "ffda19", "green": "00b74e",
        "mint": "45e7ab", "teal": "008880", "blue": "186dff", "purple": "8e45ea",
        "black": "000000", "white": "ffffff", "gray": "808080", "grey": "808080",
        "pink": "ff67aa", "magenta": "ff00ff", "cyan": "00ffff", "lime": "76ff00",
        "brown": "96502a", "navy": "142a5a", "gold": "ffbd00", "violet": "a069ef"
    ]
    guard var hex = token.hasPrefix("#") ? String(token.dropFirst()) : names[token.lowercased()] else { return nil }
    if hex.count == 3 { hex = hex.map { "\($0)\($0)" }.joined() }
    if hex.count == 6 { hex += "ff" }
    guard hex.count == 8, hex.allSatisfy(\.isHexDigit), let n = UInt32(hex, radix: 16) else { return nil }
    func channel(_ shift: Int) -> CGFloat { CGFloat((n >> shift) & 255) / 255 }
    return CGColor(red: channel(24), green: channel(16), blue: channel(8), alpha: channel(0))
}

// Validate a whole batch against a copy of the current tool state before
// making pixels visible. A malformed suffix cannot leave half a drawing.
private struct DrawingState {
    var positions = [String: CGPoint]()
    var angle: CGFloat = 0
    var down: Ink?
    var selected: CGPath?
    var clipboardOrigin: CGPoint?

    private func number(_ token: String, _ bounds: ClosedRange<Double>) throws -> CGFloat {
        guard let n = Double(token), n.isFinite, bounds.contains(n) else { throw InvalidDrawing.command }
        return n
    }

    private func style(_ fields: inout ArraySlice<String>, _ tool: String) throws -> Ink {
        var ink = Ink.paint()
        if tool == "eraser" { ink.color = nil; ink.width = 24 }
        if tool == "text1" { ink.width = 32 }
        if tool == "move" { ink = down ?? ink }
        if tool != "move" {
            if tool != "eraser", let first = fields.first, let c = color(first) {
                ink.color = c
                fields.removeFirst()
            }
            if let first = fields.first, !first.contains(","), !first.hasPrefix("@") {
                ink.width = try number(fields.removeFirst(), 1...(tool == "text1" ? 512 : 256))
            }
        }
        if tool != "text1", let first = fields.first, first.hasPrefix("@") {
            ink.speed = try number(String(fields.removeFirst().dropFirst()), 1...100_000)
        }
        return ink
    }

    private mutating func points(_ fields: ArraySlice<String>, _ tool: String, _ size: CGSize) throws -> [CGPoint] {
        var p = positions[tool] ?? .zero
        var result: [CGPoint] = []
        for field in fields {
            let pair = field.split(separator: ",", omittingEmptySubsequences: false)
            guard pair.count == 2 else { throw InvalidDrawing.command }
            func axis(_ s: Substring, _ previous: CGFloat) throws -> CGFloat {
                let n = try number(String(s), -8192...8192)
                return s.first == "+" || s.first == "-" ? previous + n : n
            }
            p = try CGPoint(x: axis(pair[0], p.x), y: axis(pair[1], p.y))
            guard p.x >= 0, p.y >= 0, p.x < size.width, p.y < size.height else { throw InvalidDrawing.command }
            result.append(p)
        }
        positions[tool] = p
        return result
    }

    mutating func plan(_ script: String, size: CGSize) throws -> [DrawingStep] {
        guard script.utf8.count <= 4096 else { throw InvalidDrawing.command }
        let commands = script.split { $0 == ";" || $0.isNewline }.filter { !$0.allSatisfy(\.isWhitespace) }
        guard (1...64).contains(commands.count) else { throw InvalidDrawing.command }
        var steps: [DrawingStep] = []
        var pointsLeft = 256
        var transfers = 0
        for command in commands {
            let parts = command.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            let head = String(parts[0]).replacingOccurrences(of: #"\s*,\s*"#, with: ",", options: .regularExpression)
            var fields = head.split(whereSeparator: \.isWhitespace).map(String.init)[...]
            guard !fields.isEmpty else { throw InvalidDrawing.command }
            let tool = fields.removeFirst().lowercased()
            guard (parts.count == 2) == (tool == "text1") else { throw InvalidDrawing.command }
            pointsLeft -= fields.filter { $0.contains(",") }.count
            guard pointsLeft >= 0 else { throw InvalidDrawing.command }
            switch tool {
            case "clear":
                guard fields.isEmpty else { throw InvalidDrawing.command }
                self = DrawingState()
                steps.append(.clear)
            case "angle":
                guard fields.count == 1 else { throw InvalidDrawing.command }
                angle = try number(fields.removeFirst(), -3600...3600) * .pi / 180
            case "text1":
                let ink = try style(&fields, tool)
                let text = parts[1].trimmingCharacters(in: .whitespacesAndNewlines)
                guard fields.count == 1, !text.isEmpty, text.count <= 512, let c = ink.color else { throw InvalidDrawing.command }
                let p = try points(fields, tool, size)[0]
                steps.append(.text(text, p, c, ink.width, angle))
            case "pen", "eraser":
                let ink = try style(&fields, tool)
                let path = try points(fields, tool, size)
                guard var start = path.first else { throw InvalidDrawing.command }
                if path.count == 1 { steps.append(.segment(start, start, ink)) }
                for p in path.dropFirst() {
                    steps.append(.segment(start, p, ink))
                    start = p
                }
            case "bg":
                guard !fields.isEmpty else { throw InvalidDrawing.command }
                switch fields.removeFirst().lowercased() {
                case "on":
                    guard fields.count <= 1, let c = color(fields.first ?? "white") else { throw InvalidDrawing.command }
                    steps.append(.backdrop(c))
                case "off":
                    guard fields.isEmpty else { throw InvalidDrawing.command }
                    steps.append(.backdrop(nil))
                case "down":
                    let ink = try style(&fields, "down")
                    guard fields.isEmpty else { throw InvalidDrawing.command }
                    down = ink
                    let p = positions["bg"] ?? .zero
                    steps.append(.segment(p, p, ink))
                case "up":
                    guard fields.isEmpty else { throw InvalidDrawing.command }
                    down = nil
                case "move":
                    let ink = try style(&fields, "move")
                    var start = positions["bg"] ?? .zero
                    guard !fields.isEmpty else { throw InvalidDrawing.command }
                    let path = try points(fields, "bg", size)
                    for p in path {
                        steps.append(down == nil ? .cursor(start, p, ink.speed) : .segment(start, p, ink))
                        start = p
                    }
                default: throw InvalidDrawing.command
                }
            case "selection":
                switch fields.first?.lowercased() {
                case "copy", "cut":
                    guard fields.count == 1, let path = selected else { throw InvalidDrawing.command }
                    transfers += 1
                    clipboardOrigin = path.boundingBoxOfPath.integral.origin
                    steps.append(.copy(path, fields.first?.lowercased() == "cut"))
                case "paste":
                    fields.removeFirst()
                    guard fields.count <= 1, let origin = clipboardOrigin else { throw InvalidDrawing.command }
                    transfers += 1
                    let p = try points(fields, tool, size).first ?? origin
                    steps.append(.paste(p, angle))
                default:
                    let ps = try points(fields, tool, size)
                    guard ps.count >= 2 else { throw InvalidDrawing.command }
                    let path = CGMutablePath()
                    if ps.count == 2 {
                        path.addRect(CGRect(x: ps[0].x, y: ps[0].y, width: ps[1].x - ps[0].x,
                                            height: ps[1].y - ps[0].y).standardized)
                    } else {
                        path.addLines(between: ps)
                        path.closeSubpath()
                    }
                    guard !path.boundingBoxOfPath.isEmpty else { throw InvalidDrawing.command }
                    selected = path
                    steps.append(.selection(path))
                }
            default: throw InvalidDrawing.command
            }
        }
        guard transfers <= 8 else { throw InvalidDrawing.command }
        return steps
    }
}

private func drawImage(_ image: CGImage, in ctx: CGContext, size: CGSize) {
    ctx.saveGState()
    ctx.translateBy(x: 0, y: size.height)
    ctx.scaleBy(x: 1, y: -1)
    ctx.draw(image, in: CGRect(origin: .zero, size: size))
    ctx.restoreGState()
}

private func bitmap(_ size: CGSize) -> CGContext? {
    let width = Int(size.width), height = Int(size.height)
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                              bytesPerRow: width * 4, space: space,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    ctx.translateBy(x: 0, y: size.height)
    ctx.scaleBy(x: 1, y: -1)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.clear(CGRect(origin: .zero, size: size))
    return ctx
}

private final class DrawingSurface {
    let ctx: CGContext
    let size: CGSize
    var background: CGColor?
    var selection: CGPath?
    var copied: CGImage?
    var cursor: CGPoint?

    init?(_ size: CGSize) {
        guard let canvas = bitmap(size) else { return nil }
        self.size = size
        self.ctx = canvas
    }

    func draw(_ step: DrawingStep, from: CGFloat = 0, to: CGFloat = 1) -> Bool {
        ctx.saveGState()
        defer { ctx.restoreGState() }
        cursor = nil
        switch step {
        case let .cursor(a,b,_):
            cursor = CGPoint(x: a.x + (b.x - a.x) * to, y: a.y + (b.y - a.y) * to)
        case let .segment(a,b,ink):
            func p(_ t: CGFloat) -> CGPoint {
                CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
            }
            if let c = ink.color {
                ctx.setStrokeColor(c)
                ctx.setFillColor(c)
            } else {
                ctx.setBlendMode(.clear)
            }
            if a == b {
                ctx.fillEllipse(in: CGRect(x: a.x - ink.width / 2, y: a.y - ink.width / 2,
                                          width: ink.width, height: ink.width))
            } else {
                ctx.setLineWidth(ink.width)
                ctx.move(to: p(from))
                ctx.addLine(to: p(to))
                ctx.strokePath()
            }
        case let .text(text, p, color, height, angle):
            let font = CTFontCreateWithName("HelveticaNeue-Medium" as CFString, height, nil)
            let label = NSAttributedString(string: text, attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): color
            ])
            let line = CTLineCreateWithAttributedString(label)
            ctx.translateBy(x: p.x, y: p.y)
            ctx.rotate(by: angle)
            ctx.scaleBy(x: 1, y: -1)
            ctx.textMatrix = .identity
            ctx.textPosition = CGPoint(x: 0, y: -CTFontGetAscent(font))
            CTLineDraw(line, ctx)
        case .backdrop(let color):
            background = color
        case .selection(let path):
            selection = path
        case let .copy(path, cut):
            let box = path.boundingBoxOfPath.integral
            guard let cropped = bitmap(box.size), let original = ctx.makeImage() else { return false }
            cropped.translateBy(x: -box.minX, y: -box.minY)
            cropped.addPath(path)
            cropped.clip(using: .evenOdd)
            drawImage(original, in: cropped, size: size)
            guard let image = cropped.makeImage() else { return false }
            copied = image
            if cut {
                ctx.addPath(path)
                ctx.clip(using: .evenOdd)
                ctx.clear(box)
            }
        case let .paste(p, angle):
            guard let image = copied else { return false }
            ctx.translateBy(x: p.x, y: p.y)
            ctx.rotate(by: angle)
            drawImage(image, in: ctx, size: CGSize(width: image.width, height: image.height))
        case .clear:
            ctx.clear(CGRect(origin: .zero, size: size))
            copied = nil
            background = nil
            selection = nil
        }
        return true
    }
}

@MainActor private final class DrawingView: NSView {
    var surface: DrawingSurface?
    override var isFlipped: Bool { true }
    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.saveGState()
        defer { ctx.restoreGState() }
        ctx.clear(bounds)
        guard let board = surface else { return }
        if let color = board.background {
            ctx.setFillColor(color)
            ctx.fill(bounds)
        }
        ctx.scaleBy(x: bounds.width / board.size.width, y: bounds.height / board.size.height)
        if let image = board.ctx.makeImage() { drawImage(image, in: ctx, size: board.size) }
        if let p = board.cursor {
            // A virtual pointer, excluded from selection copies and screen input.
            let ring = CGRect(x: p.x - 8, y: p.y - 8, width: 16, height: 16)
            ctx.setStrokeColor(CGColor(gray: 0, alpha: 1))
            ctx.setLineWidth(5)
            ctx.strokeEllipse(in: ring)
            ctx.setStrokeColor(CGColor(gray: 1, alpha: 1))
            ctx.setLineWidth(3)
            ctx.strokeEllipse(in: ring)
        }
        if let path = board.selection {
            ctx.setLineWidth(2)
            ctx.addPath(path)
            ctx.setStrokeColor(CGColor(gray: 0, alpha: 1))
            ctx.strokePath()
            ctx.setLineDash(phase: 0, lengths: [6,6])
            ctx.addPath(path)
            ctx.setStrokeColor(CGColor(gray: 1, alpha: 1))
            ctx.strokePath()
        }
    }
}

@MainActor private final class DrawingPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override func constrainFrameRect(_ rect: NSRect, to screen: NSScreen?) -> NSRect { rect }
    init(screen: NSScreen) {
        super.init(contentRect: screen.frame, styleMask: [.borderless,.nonactivatingPanel],
                   backing: .buffered, defer: false)
        contentView = DrawingView(frame: CGRect(origin: .zero, size: screen.frame.size))
        ignoresMouseEvents = true
        isReleasedWhenClosed = false
        isOpaque = false
        isRestorable = false
        hasShadow = false
        backgroundColor = .clear
        hidesOnDeactivate = false
        level = .statusBar
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces,.fullScreenAuxiliary,.ignoresCycle,.transient]
    }
}

@MainActor final class DrawingOverlay: NSObject {
    private var state = DrawingState()
    private var surface: DrawingSurface?
    private var panel: DrawingPanel?
    private var pending = ArraySlice<DrawingStep>()
    private var timer: Timer?
    private var started = 0.0
    private var rendered: CGFloat = 0
    private var playbackRate = 1.0

    private static func size(_ payload: [String: Any]) -> CGSize? {
        guard payload["op"] as? String == "draw", payload.count == 4,
              let w = payload["width"] as? Int, let h = payload["height"] as? Int,
              CFGetTypeID(payload["width"] as CFTypeRef) != CFBooleanGetTypeID(),
              CFGetTypeID(payload["height"] as CFTypeRef) != CFBooleanGetTypeID(),
              (1...8192).contains(w), (1...8192).contains(h), w*h <= 16_777_216 else { return nil }
        return CGSize(width: w, height: h)
    }

    func apply(_ payload: [String: Any], displayID: CGDirectDisplayID) -> Bool {
        guard let size = Self.size(payload), let commands = payload["commands"] as? String,
              let screen = NSScreen.screens.first(where: {
                  ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value == displayID
              }) else { return false }
        let resize = surface?.size != size || panel?.frame != screen.frame
        var candidate = resize ? DrawingState() : state
        guard let steps = try? candidate.plan(commands, size: size) else { return false }
        // Keep drawing commands in order. A later call can complete a pending
        // animation early; it never blocks mouse or keyboard input.
        if resize {
            guard let next = DrawingSurface(size) else { return false }
            clear()
            surface = next
        } else if !pending.isEmpty && !advance(now: .infinity) {
            clear()
            return false
        }
        state = candidate
        pending = steps[...]
        // Scale very slow paths proportionally to bound a batch to eight seconds.
        playbackRate = max(1, steps.reduce(0) { $0 + $1.duration } / 8)
        started = CACurrentMediaTime()
        rendered = 0
        if panel == nil { panel = DrawingPanel(screen: screen) }
        guard let panel, let view = panel.contentView as? DrawingView else { clear(); return false }
        view.surface = surface
        guard advance(now: started) else { clear(); return false }
        panel.orderFrontRegardless()
        if !pending.isEmpty {
            timer = Timer.scheduledTimer(timeInterval: 1.0/30, target: self,
                                         selector: #selector(tick), userInfo: nil, repeats: true)
        }
        return true
    }

    @objc private func tick() {
        if !advance(now: CACurrentMediaTime()) { clear() }
    }

    private func advance(now: CFTimeInterval) -> Bool {
        guard let surface else { return false }
        while let step = pending.first {
            let duration = step.duration / playbackRate
            let end = duration == 0 ? 1 : min(1, max(0, (now - started) / duration))
            if end > rendered && !surface.draw(step, from: rendered, to: end) { return false }
            if end < 1 { rendered = end; break }
            pending.removeFirst()
            rendered = 0
            started += duration
        }
        if pending.isEmpty { timer?.invalidate(); timer = nil }
        panel?.contentView?.needsDisplay = true
        return true
    }

    func clear() {
        timer?.invalidate()
        timer = nil
        panel?.orderOut(nil)
        panel = nil
        pending = []
        surface = nil
        state = DrawingState()
    }

    static func selfTest() {
        let size = CGSize(width: 160, height: 120)
        var state = DrawingState()
        let surface = DrawingSurface(size)!
        @MainActor func run(_ script: String) {
            let steps = try! state.plan(script, size: size)
            for step in steps {
                let ok = surface.draw(step)
                precondition(ok)
            }
        }
        @MainActor func visible(_ x: Int, _ y: Int) -> Bool {
            surface.ctx.data!.load(fromByteOffset: y * surface.ctx.bytesPerRow + x * 4 + 3, as: UInt8.self) > 0
        }
        let cursor = try! state.plan("bg move @20 40,0", size: size)[0]
        precondition(cursor.duration == 2 && surface.draw(cursor, to: 0.5))
        precondition(surface.cursor == CGPoint(x: 20, y: 0) && !visible(20,0))
        let stroke = try! state.plan("pen blue 4 @40 10,10 +80,+0", size: size)[0]
        precondition(stroke.duration == 2 && surface.draw(stroke, to: 0.5))
        precondition(visible(45,10) && !visible(75,10) && surface.cursor == nil)
        precondition(surface.draw(stroke, from: 0.5) && visible(75,10))
        run("bg move +5,+5; pen +10,+10")
        precondition(state.positions["bg"] == CGPoint(x: 45, y: 5) && visible(100,20))
        run("clear")
        run("pen red 6 12, 22 +20,+0; selection 8,15 36,30; selection cut")
        precondition(!visible(12,22))
        run("selection paste 70,60")
        precondition(visible(74,67) && !visible(12,22))
        run("eraser 12 74,67; bg on #fff; bg move 10,10; bg down blue 4 @250; bg move +15,+15; bg up")
        precondition(!visible(74,67) && visible(18,18) && surface.background != nil)
        run("bg off; selection 4,4 36,4 30,38 4,38; selection copy; angle 90; selection paste 100,40")
        precondition(visible(86,54) && surface.background == nil)
        run("clear; text1 #22cd7f 18 5,4: Test: Hello")
        precondition((4...30).contains { y in (5...80).contains { x in visible(x,y) } })
        run("clear")
        precondition(surface.selection == nil && surface.copied == nil && !visible(18,18))
        for bad in ["pen red 12,12; shell", "selection copy", "pen -2,4", "selection 1,1",
                    "bg on nope", "pen @0 1,1", "text1 1,2:", "eraser nan 1,2", "angle inf",
                    "pen 2,3 800,900", String(repeating: "clear;", count: 65), "; ;", ":"] {
            var copy = state
            precondition((try? copy.plan(bad, size: size)) == nil)
        }
        let good: [String: Any] = ["op":"draw", "width":160, "height":120, "commands":"clear"]
        precondition(Self.size(good) == size)
        for invalid in [true as Any, 8193, 0, -1, 4.2] {
            var broken = good
            broken["width"] = invalid
            precondition(Self.size(broken) == nil)
        }
    }
}
