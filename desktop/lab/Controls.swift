// The local Voice Lab Controls helper receives one bounded, time-stamped
// command per line. Window tools inspect metadata on the granted display.
// It never reads screen pixels, the keyboard stream or the system clipboard.
import AppKit

private let helperID = "com.cdreetz.VoiceLabControls"
private func clockMicros() -> Int64 { Int64(Date().timeIntervalSince1970 * 1_000_000) }

private func permission() -> String {
    CGPreflightPostEventAccess() ? "ready" : "accessibility_denied"
}

// CoreGraphics positions are already in global screen coordinates. In a
// scaled or rotated layout, the browser frame and Quartz bounds can have
// different pixel sizes but must have the same aspect ratio.
private struct Display: Equatable {
    let id: CGDirectDisplayID
    let bounds: CGRect

    static func active() -> [Display] {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else { return [] }
        var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
        var actual: UInt32 = 0
        guard CGGetActiveDisplayList(count, &ids, &actual) == .success, actual == count else { return [] }
        let screens = ids.map { Display(id: $0, bounds: CGDisplayBounds($0)) }
        return screens.contains { $0.bounds.isEmpty } ? [] : screens
    }
}

private enum Capture: Equatable {
    case single
    case scoped(Int, Int)

    init?(_ dimensions: Substring) {
        let parts = dimensions.split(separator: "x", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ part in
            (1...5).contains(part.utf8.count) && part.utf8.allSatisfy { (48...57).contains($0) }
        }), let w = Int(parts[0]), let h = Int(parts[1]), Self.valid(w, h) else { return nil }
        self = .scoped(w, h)
    }

    init?(json: Any?) {
        guard let json else { self = .single; return }
        guard let values = json as? [NSNumber], values.count == 2,
              values.allSatisfy({ CFGetTypeID($0) != CFBooleanGetTypeID() }),
              let w = Int(exactly: values[0].doubleValue),
              let h = Int(exactly: values[1].doubleValue), Self.valid(w, h) else { return nil }
        self = .scoped(w, h)
    }

    private static func valid(_ width: Int, _ height: Int) -> Bool {
        (1...32768).contains(width) && (1...32768).contains(height)
    }

    func matches(_ displays: [Display]) -> [Display] {
        guard case let .scoped(w, h) = self else { return displays }
        return displays.filter {
            abs((CGFloat(w) / CGFloat(h)) / ($0.bounds.width / $0.bounds.height) - 1) < 0.01
        }
    }
}

private enum Button: String, CaseIterable {
    case left, right, middle

    var events: (button: CGMouseButton, down: CGEventType, drag: CGEventType, up: CGEventType) {
        switch self {
        case .left: (.left, .leftMouseDown, .leftMouseDragged, .leftMouseUp)
        case .right: (.right, .rightMouseDown, .rightMouseDragged, .rightMouseUp)
        case .middle: (.center, .otherMouseDown, .otherMouseDragged, .otherMouseUp)
        }
    }
}

private struct Key {
    let code: CGKeyCode
    let flag: CGEventFlags

    // Virtual keys are physical ANSI positions. Use Unicode events for
    // literal text, independent of the user's active keyboard layout.
    init?(_ name: String) {
        let named: [String: (CGKeyCode, CGEventFlags)] = [
            "backspace": (51, []), "cmd": (55, .maskCommand), "command": (55, .maskCommand),
            "ctrl": (59, .maskControl), "control": (59, .maskControl), "delete": (117, []),
            "down": (125, []), "up": (126, []), "end": (119, []), "enter": (36, []),
            "return": (36, []), "escape": (53, []), "esc": (53, []),
            "fn": (63, .maskSecondaryFn), "home": (115, []), "left": (123, []),
            "right": (124, []), "option": (58, .maskAlternate), "alt": (58, .maskAlternate),
            "pagedown": (121, []), "pageup": (116, []), "shift": (56, .maskShift),
            "space": (49, []), "tab": (48, []),
            "f1": (122, []), "f2": (120, []), "f3": (99, []), "f4": (118, []),
            "f5": (96, []), "f6": (97, []), "f7": (98, []), "f8": (100, []),
            "f9": (101, []), "f10": (109, []), "f11": (103, []), "f12": (111, [])
        ]
        if let (code, flag) = named[name.lowercased().filter({ !" _-".contains($0) })] {
            self.code = code
            self.flag = flag
            return
        }
        guard name.utf8.count == 1, let c = name.first else { return nil }
        let rows: [(String, String, [CGKeyCode])] = [
            ("1234567890-=", "!@#$%^&*()_+", [18,19,20,21,23,22,26,28,25,29,27,24]),
            ("qwertyuiop[]\\", "QWERTYUIOP{}|", [12,13,14,15,17,16,32,34,31,35,33,30,42]),
            ("asdfghjkl;'", "ASDFGHJKL:\"", [0,1,2,3,5,4,38,40,37,41,39]),
            ("zxcvbnm,./", "ZXCVBNM<>?", [6,7,8,9,11,45,46,43,47,44]),
            ("\u{60} ", "~ ", [50,49])
        ]
        for (plain, shifted, codes) in rows {
            for ((p, s), code) in zip(zip(plain, shifted), codes) where p == c || s == c {
                self.code = code
                self.flag = p == c ? [] : .maskShift
                return
            }
        }
        return nil
    }
}

private struct Point {
    let x, y: Int

    func inDisplay(_ bounds: CGRect) -> CGPoint {
        CGPoint(x: bounds.minX + min(bounds.width - 1, floor(bounds.width * CGFloat(x) / 1000)),
                y: bounds.minY + min(bounds.height - 1, floor(bounds.height * CGFloat(y) / 1000)))
    }
}

private enum Action {
    case move(Point), click(Button, Point?), drag(Button, Point?), scroll(Int, Int)
    case press(Key), hold(Key), text(String), release(Button?, Key?), reset
    case draw([String: Any])
    case hotkey(Key, [Key]), window(WindowCommand)

    init?(_ data: [String: Any]) {
        func only(_ names: String...) -> Bool {
            data.keys.allSatisfy { $0 == "op" || names.contains($0) }
        }
        func number(_ field: String, _ range: ClosedRange<Int>) -> Int? {
            guard let n = data[field] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
                  let value = Int(exactly: n.doubleValue), range.contains(value) else { return nil }
            return value
        }
        func point() -> Point? {
            guard let x = number("x", 0...1000), let y = number("y", 0...1000) else { return nil }
            return Point(x: x, y: y)
        }
        func button() -> Button? {
            (data["button"] as? String).flatMap(Button.init)
        }
        guard let op = data["op"] as? String else { return nil }
        switch op {
        case "move":
            guard only("x","y"), let p = point() else { return nil }
            self = .move(p)
        case "click", "drag":
            guard only("button","x","y"), let b = data["button"] == nil ? .left : button() else { return nil }
            let p = point()
            guard p != nil || (data["x"] == nil && data["y"] == nil) else { return nil }
            self = op == "click" ? .click(b, p) : .drag(b, p)
        case "scroll":
            guard only("dy","dx"), let y = number("dy", -10000...10000),
                  let x = data["dx"] == nil ? 0 : number("dx", -10000...10000),
                  y != 0 || x != 0 else { return nil }
            self = .scroll(y, x)
        case "key", "press", "hold":
            guard only("key"), let name = data["key"] as? String, name.utf8.count <= 64 else { return nil }
            if let k = Key(name) { self = op == "hold" ? .hold(k) : .press(k) }
            else if op != "hold", name.count == 1, Self.validText(name) { self = .text(name) }
            else { return nil }
        case "hotkey":
            guard only("key", "modifiers"), let name = data["key"] as? String,
                  name.utf8.count <= 64, name.utf8.allSatisfy({ $0 < 128 }),
                  let k = Key(name.lowercased()), ![55, 56, 58, 59, 63].contains(k.code),
                  let names = data["modifiers"] as? [String], (1...5).contains(names.count),
                  Set(names).count == names.count else { return nil }
            var modifiers = [Key]()
            for name in names {
                guard ["cmd","ctrl","option","shift","fn"].contains(name), let modifier = Key(name)
                else { return nil }
                modifiers.append(modifier)
            }
            self = .hotkey(k, modifiers)
        case "list_windows", "set_window_frame":
            guard let command = WindowCommand(data) else { return nil }
            self = .window(command)
        case "text":
            guard only("text"), let text = data["text"] as? String, Self.validText(text) else { return nil }
            self = .text(text)
        case "release":
            guard only("button","key") else { return nil }
            if data["button"] != nil {
                guard data["key"] == nil, let b = button() else { return nil }
                self = .release(b, nil)
            } else if data["key"] != nil {
                guard let name = data["key"] as? String, name.utf8.count <= 64,
                      let k = Key(name) else { return nil }
                self = .release(nil, k)
            } else { self = .release(nil, nil) }
        case "reset":
            guard only() else { return nil }
            self = .reset
        case "draw": self = .draw(data)
        default: return nil
        }
    }

    private static func validText(_ s: String) -> Bool {
        (1...2048).contains(s.utf8.count) && s.unicodeScalars.allSatisfy {
            $0.properties.generalCategory != .control || [9,10,13].contains($0.value)
        }
    }
}

@MainActor
private final class Controls: NSObject {
    private let send: (CGEvent) -> Void
    private let canPost: () -> String
    private let busy: () -> Bool
    private let displays: () -> [Display]
    private let cursor: () -> CGPoint?
    private let clock: () -> Int64
    private var last: Int64 = 0
    private var grant: (capture: Capture, display: Display, layout: Bool)?
    private var keys: [(key: Key, up: CGEvent)] = []
    private var drag: (button: Button, up: CGEvent)?
    private var watchdog: Task<Void, Never>?
    private var overlay: DrawingOverlay?
    private let windows: WindowControls

    init(send: @escaping (CGEvent) -> Void,
         canPost: @escaping () -> String = permission,
         busy: @escaping () -> Bool = {
             Button.allCases.contains { CGEventSource.buttonState(.combinedSessionState, button: $0.events.button) }
         },
         displays: @escaping () -> [Display] = Display.active,
         cursor: @escaping () -> CGPoint? = { CGEvent(source: nil)?.location },
         clock: @escaping () -> Int64 = clockMicros,
         windows: WindowControls = WindowControls()) {
        self.send = send
        self.canPost = canPost
        self.busy = busy
        self.displays = displays
        self.cursor = cursor
        self.clock = clock
        self.windows = windows
    }

    private var flags: CGEventFlags {
        keys.reduce(CGEventFlags()) { $0.union($1.key.flag) }
    }

    private func release(button: Button? = nil, key: Key? = nil) {
        if key == nil, let d = drag, button == nil || button == d.button {
            d.up.flags = flags
            send(d.up)
            drag = nil
        }
        if button == nil {
            for i in keys.indices.reversed() where key == nil || key?.code == keys[i].key.code {
                let up = keys.remove(at: i).up
                up.flags = flags
                send(up)
            }
        }
        if drag == nil && keys.isEmpty {
            watchdog?.cancel()
            watchdog = nil
        }
    }

    @objc func reset() {
        grant = nil
        windows.clear()
        release()
        overlay?.clear()
        overlay = nil
    }

    private func refreshWatchdog() {
        guard drag != nil || !keys.isEmpty else { return }
        watchdog?.cancel()
        watchdog = Task { @MainActor [weak self] in
            do { try await Task.sleep(for: .seconds(5)) } catch { return }
            self?.release()
        }
    }

    private func mouse(_ type: CGEventType, _ at: CGPoint, _ button: Button) -> CGEvent? {
        let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: at,
                            mouseButton: button.events.button)
        event?.flags = flags
        event?.setIntegerValueField(.mouseEventButtonNumber, value: Int64(button.events.button.rawValue))
        if type != .mouseMoved { event?.setIntegerValueField(.mouseEventClickState, value: 1) }
        return event
    }

    private func keyboard(_ code: CGKeyCode, _ down: Bool, _ modifiers: CGEventFlags) -> CGEvent? {
        let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down)
        event?.flags = modifiers
        return event
    }

    private func literal(_ text: String) -> [CGEvent]? {
        var events = [CGEvent]()
        // Keep Quartz's Unicode payloads short without splitting surrogate pairs.
        var units = [UInt16]()
        func flush() -> Bool {
            guard let down = keyboard(0, true, []), let up = keyboard(0, false, []) else { return false }
            for event in [down, up] {
                event.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                events.append(event)
            }
            units.removeAll(keepingCapacity: true)
            return true
        }
        for scalar in text.unicodeScalars {
            if units.count + scalar.utf16.count > 20 && !flush() { return nil }
            units.append(contentsOf: scalar.utf16)
        }
        return flush() ? events : nil
    }

    private func fresh(_ stamp: Int64) -> Bool { (-1000...300_000).contains(clock() - stamp) }

    private func perform(_ action: Action, _ stamp: Int64, in bounds: CGRect) -> String {
        guard !bounds.isEmpty else { return "input_failed" }
        switch action {
        case .move(let p):
            guard drag != nil || !busy() else { return "input_busy" }
            let target = p.inDisplay(bounds)
            guard let event = mouse(drag?.button.events.drag ?? .mouseMoved, target, drag?.button ?? .left)
            else { return "input_failed" }
            guard fresh(stamp) else { return "click_expired" }
            drag?.up.location = target
            send(event)
        case let .drag(b, p), let .click(b, p):
            guard drag == nil, !busy() else { return "input_busy" }
            guard let target = p?.inDisplay(bounds) ?? cursor(), bounds.contains(target) else { return "input_busy" }
            guard let down = mouse(b.events.down, target, b), let up = mouse(b.events.up, target, b)
            else { return "input_failed" }
            guard fresh(stamp) else { return "click_expired" }
            send(down)
            if case .drag = action { drag = (b, up) } else { send(up) }
        case let .scroll(y, x):
            guard let location = cursor(), bounds.contains(location) else { return "input_busy" }
            // CoreGraphics uses left-positive wheel2. The tool uses right-positive dx.
            guard let event = CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 2,
                                      wheel1: Int32(y), wheel2: -Int32(x), wheel3: 0)
            else { return "input_failed" }
            event.flags = flags
            event.location = location
            guard fresh(stamp) else { return "click_expired" }
            send(event)
        case .hotkey(let k, let modifiers):
            // The app switcher completes Cmd-Tab on Command up. Prepare
            // every release before emitting the first down, then dispatch
            // the entire chord in one synchronous operation.
            guard keys.isEmpty, drag == nil, !busy() else { return "input_busy" }
            var events = [CGEvent](), flags = CGEventFlags()
            for modifier in modifiers {
                flags.formUnion(modifier.flag)
                guard let down = keyboard(modifier.code, true, flags) else { return "input_failed" }
                events.append(down)
            }
            guard let down = keyboard(k.code, true, flags.union(k.flag)),
                  let up = keyboard(k.code, false, flags) else { return "input_failed" }
            events += [down, up]
            for modifier in modifiers.reversed() {
                flags.subtract(modifier.flag)
                guard let up = keyboard(modifier.code, false, flags) else { return "input_failed" }
                events.append(up)
            }
            guard fresh(stamp) else { return "click_expired" }
            for event in events { send(event) }
        case .press(let k), .hold(let k):
            guard !keys.contains(where: { $0.key.code == k.code }), keys.count < 12 else { return "input_busy" }
            guard let down = keyboard(k.code, true, flags.union(k.flag)),
                  let up = keyboard(k.code, false, flags) else { return "input_failed" }
            guard fresh(stamp) else { return "click_expired" }
            send(down)
            if case .hold = action { keys.append((k, up)) } else { send(up) }
        case .text(let text):
            guard keys.isEmpty else { return "input_busy" }
            guard let events = literal(text) else { return "input_failed" }
            guard fresh(stamp) else { return "click_expired" }
            for event in events { send(event) }
        default: return "invalid_arguments"
        }
        refreshWatchdog()
        return "posted"
    }

    func process(_ line: String) -> String {
        let fields = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
        guard fields.count >= 2, fields[1].utf8.count == 16,
              fields[1].utf8.allSatisfy({ (48...57).contains($0) }),
              let stamp = Int64(fields[1]), stamp > 0 else { return "0 invalid_arguments" }
        let result = accept(fields, stamp)
        return "\(stamp) \(result)"
    }

    private func accept(_ fields: [Substring], _ stamp: Int64) -> String {
        // Pure feature discovery. Never touch TCC, held input or a live grant.
        if fields[0] == "capabilities", fields.count == 2 { return "protocol_2" }
        if fields[0] == "status", fields.count == 2 {
            let access = canPost()
            if access != "ready" { reset() }
            return access
        }

        if fields[0] == "authorize" || fields[0] == "authorize_windows" {
            guard stamp > last, fresh(stamp) else { return "click_expired" }
            last = stamp
            grant = nil
            windows.clear()
            release()
            guard let capture = fields.count == 2 ? Capture.single : Capture(fields[2]) else {
                return "invalid_arguments"
            }
            let matches = capture.matches(displays())
            guard matches.count == 1 else { return matches.isEmpty ? "display_changed" : "multiple_displays" }
            let access = canPost()
            let layout = fields[0] == "authorize_windows"
            if layout && !windows.trusted { return "accessibility_denied" }
            if access == "ready" { grant = (capture, matches[0], layout) }
            return access
        }

        guard fields[0] == "action", fields.count == 3, fields[2].utf8.count <= 87384,
              let bytes = Data(base64Encoded: String(fields[2])), bytes.count <= 65536,
              var args = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any] else {
            return "invalid_arguments"
        }
        let screen = args.removeValue(forKey: "_screen")
        guard let action = Action(args) else { return "invalid_arguments" }
        // Cleanup is never contingent on a still-valid grant or request age.
        switch action {
        case .reset:
            last = max(stamp, last)
            reset()
            return "released"
        case let .release(b, k):
            last = max(stamp, last)
            release(button: b, key: k)
            return "released"
        default: break
        }
        guard stamp > last, fresh(stamp) else { return "click_expired" }
        last = stamp
        guard let capture = Capture(json: screen) else { return "invalid_arguments" }
        let matches = capture.matches(displays())
        guard matches.count == 1 else {
            reset()
            return matches.isEmpty ? "display_changed" : "multiple_displays"
        }
        let display = matches[0]
        // The share's dimensions, display ID and geometry must stay pinned.
        // A replacement display can have the same size but a different ID.
        if let grant, grant.capture != capture || grant.display != display {
            reset()
            return "display_changed"
        }
        if case .draw(let payload) = action {
            if overlay == nil { overlay = DrawingOverlay() }
            return overlay?.apply(payload, displayID: display.id) == true ? "drawn" : "draw_failed"
        }
        guard let grant else { return "accessibility_denied" }
        let access = canPost()
        guard access == "ready" else { reset(); return access }
        if case .window(let command) = action {
            guard grant.layout else { return windows.disabled }
            guard keys.isEmpty, drag == nil, !busy() else { release(); return "input_busy" }
            return windows.run(command, display: display.id, bounds: display.bounds) {
                self.fresh(stamp) && self.canPost() == "ready" && !self.busy() &&
                    capture.matches(self.displays()) == [display]
            }
        }
        let state = perform(action, stamp, in: display.bounds)
        if state != "posted" { release() }
        return state
    }

    func serve(_ line: String) {
        let result = process(line)
        do { try FileHandle.standardOutput.write(contentsOf: Data((result + "\n").utf8)) }
        catch { reset(); NSApp.terminate(nil); return }
        if line.hasPrefix("authorize ") || line.hasPrefix("authorize_windows "), result.hasSuffix(" accessibility_denied") {
            NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                NSWorkspace.shared.open(url)
            }
        }
    }
}

@main @MainActor
private enum VoiceLabControls {
    static func main() {
        let args = CommandLine.arguments.dropFirst()
        if args == ["--self-test"] {
            selfTest()
            WindowControls.selfTest()
            DrawingOverlay.selfTest()
            return
        }
        if args == ["--check-access"] { print(permission()); return }
        if args == ["--check-displays"] {
            let displays = Display.active()
            guard !displays.isEmpty else { print("No active displays"); exit(1) }
            for display in displays {
                let frame = display.bounds
                let capture = Capture.scoped(Int(frame.width), Int(frame.height))
                let matches = capture.matches(displays)
                print("Display \(display.id) bounds \(frame) matches \(matches.count)")
            }
            return
        }
        guard args == ["--bridge"], Bundle.main.bundleIdentifier == helperID,
              isatty(STDIN_FILENO) == 0, isatty(STDOUT_FILENO) == 0 else { exit(2) }

        let app = NSApplication.shared
        if app.activationPolicy() != .accessory { _ = app.setActivationPolicy(.accessory) }
        let controls = Controls(send: { $0.post(tap: .cghidEventTap) })
        let notifications = NotificationCenter.default
        for name in [NSApplication.didChangeScreenParametersNotification, NSApplication.willTerminateNotification] {
            notifications.addObserver(controls, selector: #selector(Controls.reset), name: name, object: nil)
        }
        for name in [NSWorkspace.willSleepNotification, NSWorkspace.sessionDidResignActiveNotification] {
            NSWorkspace.shared.notificationCenter.addObserver(controls, selector: #selector(Controls.reset),
                                                               name: name, object: nil)
        }

        signal(SIGPIPE, SIG_IGN)
        let stops = [SIGINT, SIGTERM, SIGHUP].map { number in
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { controls.reset(); NSApp.terminate(nil) }
            source.resume()
            return source
        }
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                DispatchQueue.main.sync { controls.serve(line) }
            }
            DispatchQueue.main.async { controls.reset(); NSApp.terminate(nil) }
        }
        withExtendedLifetime(stops) { app.run() }
    }

    // Exercise the actual Quartz event constructors and the bridge protocol.
    // Every event goes into a private array. No system event tap is used.
    private static func selfTest() {
        var events = [CGEvent]()
        var grant = "ready"
        var busy = false
        let now: Int64 = 1_700_000_000_000_000
        var screens = [Display(id: 1, bounds: CGRect(x: -200, y: 50, width: 1000, height: 800))]
        let controls = Controls(send: { events.append($0) }, canPost: { grant }, busy: { busy },
                                displays: { screens },
                                cursor: { CGPoint(x: 32, y: 64) }, clock: { now }, windows: .emptyFixture())
        var stamp = now
        func line(_ args: [String: Any]) -> String {
            let bytes = try! JSONSerialization.data(withJSONObject: args)
            return "action \(stamp) \(bytes.base64EncodedString())"
        }
        func check(_ args: [String: Any], _ status: String = "posted") {
            stamp += 1
            let received = controls.process(line(args))
            precondition(received == "\(stamp) \(status)", "\(args) received \(received)")
        }
        precondition(controls.process("capabilities \(stamp)") == "\(stamp) protocol_2")
        precondition(controls.process("status \(stamp)") == "\(stamp) ready")
        check(["op":"list_windows","_screen":[1000,800]], "accessibility_denied")
        check(["op":"move","x":1,"y":2], "accessibility_denied")
        stamp += 1
        precondition(controls.process("authorize \(stamp)") == "\(stamp) ready")
        precondition(controls.process("authorize \(stamp)") == "\(stamp) click_expired")
        precondition(controls.process("action \(stamp) bad") == "\(stamp) invalid_arguments")
        func checkWindowList(_ params: [String: Any], disabled: Bool = false) {
            stamp += 1
            let reply = controls.process(line(params))
            let prefix = "\(stamp) window "
            precondition(reply.hasPrefix(prefix))
            let data = Data(base64Encoded: String(reply.dropFirst(prefix.count)))!
            let result = try! JSONSerialization.jsonObject(with: data) as! [String: Any]
            if disabled {
                precondition(result["error"] as? String == "window_access_disabled")
                return
            }
            precondition(result["ok"] as? Bool == true && (result["windows"] as? [Any])?.isEmpty == true)
        }
        checkWindowList(["op":"list_windows"], disabled: true)
        stamp += 1
        precondition(controls.process("authorize_windows \(stamp)") == "\(stamp) ready")
        checkWindowList(["op":"list_windows"])
        stamp += 1
        precondition(controls.process("authorize \(stamp)") == "\(stamp) ready")
        checkWindowList(["op":"list_windows"], disabled: true)
        for bad: [String: Any] in [
            ["op":"move","x":true,"y":3], ["op":"move","x":30.5,"y":3],
            ["op":"move","x":0,"y":1001], ["op":"click","x":0], ["op":"click","button":"extra"],
            ["op":"scroll","dy":-10001], ["op":"scroll","dy":0], ["op":"scroll","dy":5,"dx":"1"],
            ["op":"press","key":"made up"], ["op":"hold","key":"🐈"], ["op":"text","text":""],
            ["op":"press","key":"f13"], ["op":"hotkey","key":"t","modifiers":[]],
            ["op":"hotkey","key":"cmd","modifiers":["shift"]],
            ["op":"hotkey","key":"t","modifiers":["cmd","cmd"]],
            ["op":"hotkey","key":"tab","modifiers":["cmd","tab"]],
            ["op":"hotkey","key":"λ","modifiers":["option"]],
            ["op":"hotkey","key":"tab","modifiers":["cmd"],"ignored":2],
            ["op":"list_windows","pid":43],
            ["op":"set_window_frame","window_id":true,"x":0,"y":0,"width":500,"height":1000],
            ["op":"set_window_frame","window_id":5,"x":0,"y":0,"width":0,"height":1000],
            ["op":"set_window_frame","window_id":5,"x":0,"y":1,"width":500,"height":1000],
            ["op":"set_window_frame","window_id":5,"x":0,"y":0,"width":500.1,"height":1000],
            ["op":"text","text":"a\u{0}"], ["op":"text","text":String(repeating:"猫",count:683)],
            ["op":"release","button":"left","key":"cmd"], ["op":"text","text":"foo","extra":"ignored"]
        ] { check(bad, "invalid_arguments") }
        stamp = now - 300_001
        precondition(controls.process(line(["op":"press","key":"a"])) == "\(stamp) click_expired")
        stamp = now + 100
        precondition(events.isEmpty)
        for button in Button.allCases {
            check(["op":"click","button":button.rawValue])
            precondition(events.map(\.type) == [button.events.down,button.events.up])
            precondition(events[0].location == CGPoint(x:32, y:64))
            precondition(events[0].getIntegerValueField(.mouseEventButtonNumber) == Int64(button.events.button.rawValue))
            events.removeAll()
            check(["op":"drag","button":button.rawValue,"x":0,"y":0])
            check(["op":"move","x":1000,"y":1000])
            check(["op":"release","button":button.rawValue],"released")
            precondition(events.map(\.type) == [button.events.down,button.events.drag,button.events.up])
            precondition(events[0].location == CGPoint(x:-200,y:50))
            precondition(events[2].location == CGPoint(x:799,y:849))
            events.removeAll()
        }
        busy = true
        check(["op":"drag"],"input_busy")
        busy = false
        check(["op":"move","x":500,"y":500])
        precondition(events.count == 1 && events[0].type == .mouseMoved)
        check(["op":"scroll","dy":90,"dx":-20])
        precondition(events[1].type == .scrollWheel)
        precondition(events[1].getIntegerValueField(.scrollWheelEventPointDeltaAxis1) == 90)
        precondition(events[1].getIntegerValueField(.scrollWheelEventPointDeltaAxis2) == 20)
        events.removeAll()
        for key in ["backspace","cmd","ctrl","delete","down","up","end","enter","escape","fn",
                    "home","left","right","option","page down","pageup","shift","space","tab"] {
            precondition(Key(key) != nil)
        }
        for byte in UInt8(32)...UInt8(126) { precondition(Key(String(UnicodeScalar(byte))) != nil) }
        for i in 1...12 { precondition(Key("F\(i)") != nil) }
        check(["op":"press","key":"f3"])
        precondition(events[0].getIntegerValueField(.keyboardEventKeycode) == 99)
        events.removeAll()
        let shortcut: [String: Any] = ["op":"hotkey","key":"tab","modifiers":["cmd"]]
        check(shortcut)
        check(["op":"hotkey","key":"T","modifiers":["cmd"]])
        check(["op":"hotkey","key":"T","modifiers":["cmd","shift"]])
        check(["op":"press","key":"tab"])
        precondition(events.count == 16)
        precondition(events.prefix(4).map(\.type) == [.flagsChanged,.keyDown,.keyUp,.flagsChanged])
        precondition(events.prefix(4).map { $0.getIntegerValueField(.keyboardEventKeycode) } == [55,48,48,55])
        precondition(events[1].flags == .maskCommand && events[3].flags.isEmpty &&
                     events[5].flags == .maskCommand && events[10].flags == [.maskCommand,.maskShift] &&
                     events[12].flags == .maskCommand && events[13].flags.isEmpty &&
                     events[14].flags.isEmpty && events[15].flags.isEmpty)
        events.removeAll()
        check(["op":"hold","key":"ctrl"])
        check(shortcut,"input_busy")
        precondition(events.map(\.type) == [.flagsChanged,.flagsChanged])
        events.removeAll()
        check(["op":"drag"])
        check(shortcut,"input_busy")
        precondition(events.map(\.type) == [.leftMouseDown,.leftMouseUp])
        events.removeAll()
        check(["op":"hold","key":"cmd"])
        check(["op":"hold","key":"shift"])
        check(["op":"key","key":"a"])
        check(["op":"release","key":"shift"],"released")
        check(["op":"release"],"released")
        precondition(events.count == 6 && events[2].flags == [.maskShift,.maskCommand])
        precondition(events[4].flags == .maskCommand && events[5].flags.isEmpty)
        precondition(events[2].getIntegerValueField(.keyboardEventKeycode) == 0)
        events.removeAll()
        let text = String(repeating:"a",count:19) + "🧑🏽‍🚀\n𝄞 你好"
        check(["op":"text","text":text])
        var received = [UInt16]()
        for e in events where e.type == .keyDown {
            var buffer = [UInt16](repeating:0,count:20), n = 0
            e.keyboardGetUnicodeString(maxStringLength:20, actualStringLength:&n, unicodeString:&buffer)
            received += buffer.prefix(n)
        }
        precondition(Array(text.utf16) == received)
        events.removeAll()
        check(["op":"hold","key":"cmd"])
        check(["op":"drag"])
        grant = "accessibility_denied"
        check(["op":"move","x":77,"y":88],"accessibility_denied")
        // CoreGraphics emits flagsChanged for modifier down and up.
        precondition(events.map(\.type) == [.flagsChanged,.leftMouseDown,.leftMouseUp,.flagsChanged])
        precondition(events[0].flags == .maskCommand && events[3].flags.isEmpty)
        check(["op":"release"],"released")
        check(["op":"reset"],"released")
        grant = "ready"
        check(["op":"click"],"accessibility_denied")
        events.removeAll()
        func authorize(_ dimensions: String, _ expected: String, layout: Bool = false) {
            stamp += 1
            let suffix = dimensions.isEmpty ? "" : " " + dimensions
            let command = layout ? "authorize_windows" : "authorize"
            let result = controls.process("\(command) \(stamp)\(suffix)")
            precondition(result == "\(stamp) \(expected)", "\(dimensions) received \(result)")
        }
        let portrait = Display(id: 2, bounds: CGRect(x: -1080, y: -150, width: 1080, height: 1920))
        let landscape = Display(id: 3, bounds: CGRect(x: 1512, y: 0, width: 1920, height: 1080))
        let builtIn = Display(id: 4, bounds: CGRect(x: 0, y: 0, width: 1512, height: 982))
        screens = [builtIn, portrait, landscape]
        precondition(controls.process("status \(stamp)") == "\(stamp) ready")
        authorize("", "multiple_displays")
        for bad in ["x", "+42x55", "42x-55", "1280x720x", "1000x0", "32769x1920"] {
            authorize(bad, "invalid_arguments")
        }
        authorize("800x600", "display_changed")
        authorize("2160x3840", "ready", layout: true)
        let tall = [2160,3840]
        checkWindowList(["op":"list_windows","_screen":tall])
        check(["op":"reset"], "released")
        check(["op":"list_windows","_screen":tall], "accessibility_denied")
        authorize("2160x3840", "ready")
        check(["op":"move","x":500,"y":500,"_screen":tall])
        precondition(events.count == 1 && events[0].location == CGPoint(x:-540, y:810))
        events.removeAll()
        check(["op":"click","_screen":tall], "input_busy")
        check(["op":"drag","_screen":tall], "input_busy")
        check(["op":"scroll","dy":90,"_screen":tall], "input_busy")
        check(["op":"click","x":0,"y":0,"_screen":[true,1]], "invalid_arguments")
        check(["op":"click","x":0,"y":0,"_screen":[2160.1,3840]], "invalid_arguments")
        check(["op":"click","x":0,"y":0,"_screen":[1080,1920]], "display_changed")
        precondition(events.isEmpty)
        check(["op":"move","x":0,"y":0,"_screen":tall], "accessibility_denied")
        authorize("2160x3840", "ready")
        check(["op":"drag","x":0,"y":0,"_screen":tall])
        check(["op":"move","x":1000,"y":1000,"_screen":tall])
        check(["op":"release"], "released")
        precondition(events.map(\.type) == [.leftMouseDown,.leftMouseDragged,.leftMouseUp])
        precondition(events[0].location == CGPoint(x:-1080, y:-150))
        precondition(events[2].location == CGPoint(x:-1, y:1769))
        events.removeAll()
        screens[1] = Display(id: 5, bounds: portrait.bounds)
        check(["op":"press","key":"a","_screen":tall], "display_changed")
        authorize("3840x2160", "ready")
        check(["op":"click","x":500,"y":500,"_screen":[3840,2160]])
        precondition(events.count == 2 && events[0].location == CGPoint(x:2472, y:540))
        events.removeAll()
        screens[2] = Display(id: 3, bounds: landscape.bounds.offsetBy(dx: 20, dy: 10))
        check(["op":"move","x":0,"y":0,"_screen":[3840,2160]], "display_changed")
        screens.append(Display(id: 6, bounds: CGRect(x: 3500, y: 0, width: 1280, height: 720)))
        authorize("1920x1080", "multiple_displays")
        authorize("1512x982", "ready", layout: true)
        check(["op":"list_windows"], "multiple_displays")
        check(["op":"click","x":50,"y":50], "multiple_displays")
        precondition(events.isEmpty)
        print("Three-display mapping passed rotation, Retina scaling, origin offsets, missing scope, ambiguous display, replacement and cursor bounds checks.")
        print("Controls passed wire, permission, replay, button, drag, scroll, chord, Unicode and cleanup checks.")
    }
}
