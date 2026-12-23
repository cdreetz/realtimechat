import AppKit

// Coordinates describe edges of the usable work area (excluding the menu
// bar and Dock). Round shared edges once so odd-sized halves tile exactly.
enum WindowCommand {
    case list
    case place(CGWindowID, CGRect)

    init?(_ data: [String: Any]) {
        func integer(_ name: String, _ range: ClosedRange<Int>) -> Int? {
            guard let n = data[name] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
                  let i = Int(exactly: n.doubleValue), range.contains(i) else { return nil }
            return i
        }
        switch data["op"] as? String {
        case "list_windows" where data.count == 1: self = .list
        case "set_window_frame" where data.count == 6:
            guard let id = integer("window_id", 1...Int(UInt32.max)),
                  let x = integer("x", 0...999), let y = integer("y", 0...999),
                  let w = integer("width", 1...1000), let h = integer("height", 1...1000),
                  x + w <= 1000, y + h <= 1000 else { return nil }
            self = .place(CGWindowID(id), CGRect(x: x, y: y, width: w, height: h))
        default: return nil
        }
    }
}

private extension CGRect {
    func agrees(_ other: CGRect) -> Bool {
        abs(minX - other.minX) <= 1 && abs(minY - other.minY) <= 1 &&
        abs(width - other.width) <= 1 && abs(height - other.height) <= 1
    }

    func scaled(from area: CGRect, to target: CGRect) -> CGRect {
        func x(_ n: CGFloat) -> CGFloat { target.minX + ((n - area.minX) * target.width / area.width).rounded() }
        func y(_ n: CGFloat) -> CGFloat { target.minY + ((n - area.minY) * target.height / area.height).rounded() }
        return CGRect(x: x(minX), y: y(minY), width: x(maxX) - x(minX), height: y(maxY) - y(minY))
    }
}

private let scale = CGRect(x: 0, y: 0, width: 1000, height: 1000)

struct WindowRow {
    let id: CGWindowID
    let pid: pid_t
    let app, title: String
    let frame: CGRect

    func inScope(_ bounds: CGRect, _ area: CGRect) -> Bool {
        guard bounds.contains(frame), frame.intersects(area) else { return false }
        return !frame.intersection(area).scaled(from: area, to: scale).isEmpty
    }

    func geometry(in area: CGRect) -> [String: Any] {
        let r = frame.intersection(area).scaled(from: area, to: scale)
        return ["window_id": id, "x": Int(r.minX), "y": Int(r.minY),
                "width": Int(r.width), "height": Int(r.height)]
    }
}

struct WindowHandle {
    let title: String
    let frame: CGRect
    let read: () -> CGRect?
    let writable: (String) -> Bool
    let write: (String, CGRect) -> Bool
}

struct Desktop {
    let workArea: (CGDirectDisplayID, CGRect) -> CGRect?
    let rows: (CGRect) -> [WindowRow]?
    let handles: (pid_t, TimeInterval) -> [WindowHandle]?
    let trusted: () -> Bool
    let now: () -> TimeInterval

    static var mac: Desktop {
        Desktop(workArea: usable, rows: visible, handles: accessible, trusted: AXIsProcessTrusted,
                now: { ProcessInfo.processInfo.systemUptime })
    }

    private static func usable(_ id: CGDirectDisplayID, _ bounds: CGRect) -> CGRect? {
        guard let screen = NSScreen.screens.first(where: {
            ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value == id
        }), screen.frame.size == bounds.size else { return nil }
        let visible = screen.visibleFrame
        let rect = CGRect(x: bounds.minX + visible.minX - screen.frame.minX,
                          y: bounds.minY + screen.frame.maxY - visible.maxY,
                          width: visible.width, height: visible.height)
        return !rect.isEmpty && bounds.contains(rect) ? rect : nil
    }

    // WindowServer order is front to back, including covered windows on
    // this Space. Never return a title from another display or Space.
    private static func visible(_ bounds: CGRect) -> [WindowRow]? {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                                    kCGNullWindowID) as? [[String: Any]],
              list.count <= 2048 else { return nil }
        return list.compactMap { item in
            guard item[kCGWindowLayer as String] as? Int == 0,
                  item[kCGWindowSharingState as String] as? Int != 0,
                  let alpha = item[kCGWindowAlpha as String] as? CGFloat, alpha > 0,
                  let id = item[kCGWindowNumber as String] as? CGWindowID, id > 0,
                  let pid = item[kCGWindowOwnerPID as String] as? pid_t, pid > 1, pid != getpid(),
                  let raw = item[kCGWindowBounds as String] as? NSDictionary,
                  let frame = CGRect(dictionaryRepresentation: raw),
                  !frame.isEmpty, bounds.contains(frame),
                  let owner = NSRunningApplication(processIdentifier: pid),
                  owner.activationPolicy == .regular,
                  let app = item[kCGWindowOwnerName as String] as? String ?? owner.localizedName
            else { return nil }
            return WindowRow(id: id, pid: pid, app: app,
                             title: item[kCGWindowName as String] as? String ?? "", frame: frame)
        }
    }

    private static func attributes(_ element: AXUIElement, _ names: [String]) -> [AnyObject]? {
        var raw: CFArray?
        guard AXUIElementCopyMultipleAttributeValues(element, names as CFArray, [], &raw) == .success,
              let values = raw as? [AnyObject], values.count == names.count else { return nil }
        return values
    }

    private static func frame(_ values: [AnyObject]) -> CGRect? {
        var point = CGPoint.zero, size = CGSize.zero
        guard CFGetTypeID(values[0]) == AXValueGetTypeID(), CFGetTypeID(values[1]) == AXValueGetTypeID(),
              AXValueGetValue(values[0] as! AXValue, .cgPoint, &point),
              AXValueGetValue(values[1] as! AXValue, .cgSize, &size),
              point.x.isFinite, point.y.isFinite, size.width.isFinite, size.height.isFinite,
              size.width > 0, size.height > 0 else { return nil }
        return CGRect(origin: point, size: size)
    }

    // Non-minimizable windows need not implement AXMinimized. A missing
    // optional attribute is safe only in conjunction with the independent
    // on-screen WindowServer match. Never treat a timeout as "false".
    fileprivate static func falseOrAbsent(_ value: AnyObject) -> Bool {
        switch CFGetTypeID(value) {
        case CFBooleanGetTypeID(): return value as? Bool == false
        case CFNullGetTypeID(): return true
        case AXValueGetTypeID():
            var error = AXError.success
            return AXValueGetValue(value as! AXValue, .axError, &error) &&
                (error == .attributeUnsupported || error == .noValue)
        default: return false
        }
    }

    // Public AX has no guaranteed WindowServer number. Match both ways by
    // owner and geometry. Never substitute the focused or frontmost window.
    private static func accessible(_ pid: pid_t, _ deadline: TimeInterval) -> [WindowHandle]? {
        let app = AXUIElementCreateApplication(pid)
        var raw: CFTypeRef?
        guard AXUIElementSetMessagingTimeout(app, 0.035) == .success,
              AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &raw) == .success,
              let windows = raw as? [AXUIElement], windows.count <= 128 else { return nil }
        let geometry = [kAXPositionAttribute, kAXSizeAttribute]
        let names = geometry + [kAXRoleAttribute, kAXSubroleAttribute, kAXMinimizedAttribute,
                                kAXTitleAttribute, "AXFullScreen"]
        var result = [WindowHandle]()
        for element in windows {
            var owner: pid_t = 0
            guard ProcessInfo.processInfo.systemUptime < deadline,
                  AXUIElementSetMessagingTimeout(element, 0.035) == .success,
                  AXUIElementGetPid(element, &owner) == .success, owner == pid,
                  let data = attributes(element, names) else { return nil }
            guard data[2] as? String == kAXWindowRole, data[3] as? String == kAXStandardWindowSubrole,
                  falseOrAbsent(data[4]), falseOrAbsent(data[6]),
                  let frame = frame(data) else { continue }
            result.append(WindowHandle(title: data[5] as? String ?? "", frame: frame, read: {
                attributes(element, geometry).flatMap(Self.frame)
            }, writable: { attribute in
                var value = DarwinBoolean(false)
                return AXUIElementIsAttributeSettable(element, attribute as CFString, &value) == .success &&
                    value.boolValue
            }, write: { attribute, target in
                var size = target.size, point = target.origin
                let value = attribute == kAXSizeAttribute
                    ? AXValueCreate(.cgSize, &size) : AXValueCreate(.cgPoint, &point)
                guard let value else { return false }
                return AXUIElementSetAttributeValue(element, attribute as CFString, value) == .success
            }))
        }
        return result
    }
}

@MainActor
final class WindowControls {
    private let desktop: Desktop
    private var pinned = [CGWindowID: (pid: pid_t, frame: CGRect)]()
    private var expires: TimeInterval = 0
    private var workArea = CGRect.zero
    private var settlePause: (TimeInterval) -> Void = Thread.sleep(forTimeInterval:)

    init() { desktop = .mac }
    init(_ desktop: Desktop) { self.desktop = desktop }
    var trusted: Bool { desktop.trusted() }
    var disabled: String { error("window_access_disabled") }

    func clear() {
        pinned.removeAll()
        expires = 0
    }

    private func encode(_ payload: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: payload), data.count <= 12_000 else {
            return "input_failed"
        }
        return "window " + data.base64EncodedString()
    }

    private func error(_ reason: String) -> String { encode(["ok": false, "error": reason]) }

    private func handle(_ row: WindowRow, _ rows: [WindowRow], _ candidates: [WindowHandle]) -> WindowHandle? {
        let matches = candidates.filter { row.frame.agrees($0.frame) }
        guard matches.count == 1, let match = matches.first,
              !rows.contains(where: { $0.pid == row.pid && $0.id != row.id && $0.frame.agrees(match.frame) })
        else { return nil }
        return match
    }

    private func list(_ rows: [WindowRow], _ area: CGRect, _ deadline: TimeInterval) -> String {
        func label(_ text: String, _ limit: Int) -> String {
            let invalid = CharacterSet.controlCharacters.union(.newlines)
            var label = ""
            for scalar in text.unicodeScalars.prefix(limit) {
                label.unicodeScalars.append(invalid.contains(scalar) ? " " : scalar)
            }
            return label
        }
        var byOwner = [pid_t: [WindowHandle]]()
        var results = [[String: Any]]()
        var bytes = 0
        for row in rows.prefix(24) {
            var title = row.title
            if title.isEmpty && desktop.now() < deadline {
                if byOwner[row.pid] == nil { byOwner[row.pid] = desktop.handles(row.pid, deadline) ?? [] }
                title = handle(row, rows, byOwner[row.pid] ?? [])?.title ?? ""
            }
            var entry = row.geometry(in: area)
            entry["app"] = label(row.app, 80)
            entry["title"] = label(title, 160)
            guard let data = try? JSONSerialization.data(withJSONObject: entry) else { break }
            bytes += data.count + 1
            guard bytes <= 11_900 else { break }
            pinned[row.id] = (row.pid, row.frame)
            results.append(entry)
        }
        expires = desktop.now() + 12
        workArea = area
        return encode(["ok": true, "windows": results, "truncated": results.count < rows.count])
    }

    // The wire grid is coarser than a Mac display. Replaying a listed
    // dimension must not resize a fixed-size window by a point. Preserve
    // matching raw values only if the resulting frame still fits.
    private func destination(_ requested: CGRect, _ original: CGRect, _ area: CGRect) -> CGRect {
        var goal = requested.scaled(from: scale, to: area)
        let listed = original.scaled(from: area, to: scale)
        if requested.minX == listed.minX && original.minX >= area.minX &&
            original.minX + goal.width <= area.maxX { goal.origin.x = original.minX }
        if requested.minY == listed.minY && original.minY >= area.minY &&
            original.minY + goal.height <= area.maxY { goal.origin.y = original.minY }
        // Moving can shift a rounded wire edge by one point. A repeat of
        // the same request must still be a no-op at the new origin.
        if (requested.width == listed.width || abs(goal.width - original.width) <= 1) &&
            goal.minX + original.width <= area.maxX {
            goal.size.width = original.width
        }
        if (requested.height == listed.height || abs(goal.height - original.height) <= 1) &&
            goal.minY + original.height <= area.maxY {
            goal.size.height = original.height
        }
        return goal
    }

    // An AX write can precede a fresh AX read or the next WindowServer
    // frame. Re-read the pinned pair, never repeat a write. A stable
    // mismatch is useful evidence. Missing or conflicting evidence is not.
    private func measured(_ target: WindowHandle, _ row: WindowRow, expected: CGRect,
                          bounds: CGRect, area: CGRect, deadline: TimeInterval,
                          live: () -> Bool) -> (frame: CGRect, observed: WindowRow)? {
        var last: (frame: CGRect, observed: WindowRow)?
        var stable = false
        for delay in [0.0, 0.008, 0.012, 0.016, 0.024] {
            guard desktop.now() + delay < deadline else { break }
            if delay > 0 { settlePause(delay) }
            guard live(), desktop.trusted() else { return nil }
            guard let frame = target.read(), bounds.contains(frame),
                  let rows = desktop.rows(bounds),
                  let observed = rows.first(where: { $0.id == row.id && $0.pid == row.pid }),
                  observed.inScope(bounds, area), frame.agrees(observed.frame) else {
                last = nil
                stable = false
                continue
            }
            guard desktop.now() < deadline, live() else { return nil }
            if frame.agrees(expected) && observed.frame.agrees(expected) { return (frame, observed) }
            stable = last?.frame == frame && last?.observed.frame == observed.frame
            last = (frame, observed)
        }
        return stable ? last : nil
    }

    func run(_ command: WindowCommand, display: CGDirectDisplayID, bounds: CGRect, live: () -> Bool) -> String {
        if case .list = command { clear() }
        guard desktop.trusted() else { clear(); return error("accessibility_denied") }
        let deadline = desktop.now() + 0.21
        guard let area = desktop.workArea(display, bounds), let visible = desktop.rows(bounds) else {
            return error("window_unavailable")
        }
        let rows = visible.filter { $0.inScope(bounds, area) }
        switch command {
        case .list:
            let reply = list(rows, area, deadline)
            guard live() else { clear(); return "click_expired" }
            return reply
        case let .place(id, requested):
            guard area == workArea, desktop.now() <= expires,
                  let old = pinned.removeValue(forKey: id),
                  let row = rows.first(where: { $0.id == id && $0.pid == old.pid }),
                  old.frame.agrees(row.frame) else { return error("window_changed") }
            guard let handles = desktop.handles(row.pid, deadline), let target = handle(row, rows, handles)
            else { return error("window_unavailable") }
            let original = target.frame
            let goal = destination(requested, original, area)
            guard !goal.isEmpty, area.contains(goal) else { return "invalid_arguments" }
            let shrink = CGSize(width: min(original.width, goal.width), height: min(original.height, goal.height))
            let resizing = original.size != goal.size
            let moving = original.origin != goal.origin
            guard !resizing || target.writable(kAXSizeAttribute),
                  !moving || target.writable(kAXPositionAttribute) else { return error("window_unavailable") }
            // Shrink, move, then grow. Enlarging first could transiently spill
            // onto an adjacent unshared display. Never activate the target.
            var steps = [(String, CGRect)]()
            if shrink != original.size { steps.append((kAXSizeAttribute, CGRect(origin: original.origin, size: shrink))) }
            if moving { steps.append((kAXPositionAttribute, CGRect(origin: goal.origin, size: shrink))) }
            if shrink != goal.size { steps.append((kAXSizeAttribute, goal)) }
            var actual = original, observed = row
            let unknown = "action_unconfirmed_do_not_retry"
            if steps.isEmpty {
                guard let state = measured(target, row, expected: goal, bounds: bounds, area: area,
                                           deadline: deadline, live: live)
                else { return error("window_changed") }
                (actual, observed) = state
            }
            for (index, step) in steps.enumerated() {
                let (attribute, plan) = step
                let next = attribute == kAXSizeAttribute
                    ? CGRect(origin: actual.origin, size: plan.size)
                    : CGRect(origin: plan.origin, size: actual.size)
                guard desktop.now() < deadline, let current = target.read(), current.agrees(actual),
                      bounds.contains(next), live(), desktop.trusted() else {
                    return error(index == 0 ? "window_changed" : unknown)
                }
                guard target.write(attribute, next),
                      let state = measured(target, row, expected: next, bounds: bounds, area: area,
                                           deadline: deadline, live: live)
                else { return error(unknown) }
                (actual, observed) = state
                if !actual.agrees(next) || !observed.frame.agrees(next) {
                    if index > 0 || (steps.count > 1 && !actual.agrees(original)) { return error(unknown) }
                    break
                }
            }
            var reply = observed.geometry(in: area)
            let reached = actual.agrees(goal) && observed.frame.agrees(goal)
            reply["ok"] = reached
            if !reached { reply["error"] = "window_mismatch" }
            return encode(reply)
        }
    }
}

// Exercise the production wire, identity checks and writes with isolated
// windows. No real AX requests, window enumeration or input posting.
extension WindowControls {
    static func emptyFixture() -> WindowControls {
        WindowControls(Desktop(workArea: { _, bounds in bounds }, rows: { _ in [] },
                               handles: { _, _ in nil }, trusted: { true }, now: { 1 }))
    }

    static func selfTest() {
        let bounds = CGRect(x: -1513, y: -60, width: 1513, height: 990)
        let area = CGRect(x: -1513, y: -36, width: 1513, height: 912)
        var time = 1.0, trusted = true, live = true, ignored = false, ambiguous = false
        var writes = [String]()
        var rect = CGRect(x: -1010, y: 10, width: 980, height: 580)
        var pid: pid_t = 70
        var others = [WindowRow(id: 11, pid: 68, app: "Private", title: "Other screen",
                                frame: CGRect(x: 0, y: 20, width: 800, height: 710))]
        let model = WindowControls(Desktop(workArea: { _, _ in area }, rows: { _ in
            [WindowRow(id: 10, pid: pid, app: "Browser", title: "", frame: rect)] + others
        }, handles: { _, _ in
            let handle = WindowHandle(title: "New\nTab" + String(repeating: "😀", count: 200),
                                      frame: rect, read: { rect }, writable: { _ in true },
                                      write: { attr, change in
                writes.append(attr)
                if !ignored {
                    if attr == kAXSizeAttribute { rect.size = change.size }
                    else { rect.origin = change.origin }
                }
                precondition(bounds.contains(rect))
                return true
            })
            return ambiguous ? [handle, handle] : [handle]
        }, trusted: { trusted }, now: { time }))
        model.settlePause = { _ in }
        func call(_ cmd: WindowCommand) -> [String: Any] {
            let result = model.run(cmd, display: 13, bounds: bounds) { live }
            guard result.hasPrefix("window "), result.utf8.count <= 16_360,
                  let bytes = Data(base64Encoded: String(result.dropFirst(7))),
                  let data = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any]
            else { preconditionFailure("Invalid window receipt") }
            return data
        }
        let left = WindowCommand(["op":"set_window_frame","window_id":10,"x":0,"y":0,
                                  "width":500,"height":1000])!
        let right = WindowCommand.place(10, CGRect(x: 500, y: 0, width: 500, height: 1000))
        precondition(call(left)["error"] as? String == "window_changed")
        let rows = call(.list)["windows"] as! [[String: Any]]
        precondition(rows.count == 1 && rows[0]["window_id"] as? Int == 10)
        let title = rows[0]["title"] as! String
        precondition(title.unicodeScalars.count == 160 && !title.contains("\n"))
        let moved = call(left)
        precondition(moved["ok"] as? Bool == true && moved["width"] as? Int == 500)
        precondition(writes == [kAXSizeAttribute, kAXPositionAttribute, kAXSizeAttribute])
        precondition(rect == CGRect(x: -1513, y: -36, width: 757, height: 912))
        let mid = rect.maxX
        precondition(call(right)["error"] as? String == "window_changed")
        _ = call(.list)
        precondition(call(right)["ok"] as? Bool == true && rect.minX == mid && rect.maxX == 0)
        writes.removeAll()
        _ = call(.list)
        time += 13
        precondition(call(left)["error"] as? String == "window_changed")
        _ = call(.list)
        pid = 71
        precondition(call(left)["error"] as? String == "window_changed")
        _ = call(.list)
        rect.origin.y += 3
        precondition(call(left)["error"] as? String == "window_changed")
        _ = call(.list)
        model.clear()
        precondition(call(left)["error"] as? String == "window_changed")
        _ = call(.list)
        ambiguous = true
        precondition(call(left)["error"] as? String == "window_unavailable")
        ambiguous = false
        others.append(WindowRow(id: 12, pid: pid, app: "Browser", title: "Duplicate", frame: rect))
        _ = call(.list)
        precondition(call(left)["error"] as? String == "window_unavailable")
        others.removeLast()
        _ = call(.list)
        live = false
        precondition(call(left)["error"] as? String == "window_changed")
        live = true
        trusted = false
        precondition(call(.list)["error"] as? String == "accessibility_denied")
        precondition(writes.isEmpty)
        trusted = true
        ignored = true
        _ = call(.list)
        let rejected = call(left)
        precondition(rejected["ok"] as? Bool == false && rejected["error"] as? String == "window_mismatch" &&
                     rejected["x"] as? Int == 500 && writes.count == 1)
        others = (30...60).map { WindowRow(id: CGWindowID($0), pid: 72, app: "Test",
                                            title: String(repeating: "😀", count: 200), frame: rect) }
        let full = call(.list)
        precondition(full["truncated"] as? Bool == true && (full["windows"] as! [Any]).count < 24)
        readbackTests()
        print("Window fixtures passed scope, IDs, expiry, ambiguity, tiling, delayed and partial writes, verification and receipt bounds checks.")
    }

    private static func readbackTests() {
        precondition(Desktop.falseOrAbsent(NSNull()))
        precondition(Desktop.falseOrAbsent(NSNumber(value: false)))
        precondition(!Desktop.falseOrAbsent(NSNumber(value: true)))
        precondition(!Desktop.falseOrAbsent(NSNumber(value: 0)))
        for var error in [AXError.attributeUnsupported, .noValue, .cannotComplete, .invalidUIElement] {
            let value = AXValueCreate(.axError, &error)!
            precondition(Desktop.falseOrAbsent(value) == (error == .attributeUnsupported || error == .noValue))
        }

        let area = CGRect(x: 0, y: 0, width: 1513, height: 912)
        var rect = CGRect(x: 0, y: 0, width: 500, height: 300)
        var previous: CGRect?
        var axLag = 1, cgLag = 2, pauses = 0
        var resizable = false, denyPosition = false, loseReadback = false
        var writes = [String]()
        let model = WindowControls(Desktop(workArea: { _, _ in area }, rows: { _ in
            var frame = rect
            if let previous, cgLag > 0 { cgLag -= 1; frame = previous }
            return [WindowRow(id: 1, pid: 2, app: "Agent", title: "Scratch", frame: frame)]
        }, handles: { _, _ in
            [WindowHandle(title: "Scratch", frame: rect, read: {
                if let previous {
                    if loseReadback { return nil }
                    if axLag > 0 { axLag -= 1; return previous }
                }
                return rect
            }, writable: { resizable || $0 == kAXPositionAttribute }, write: { attr, target in
                writes.append(attr)
                previous = rect
                if attr == kAXPositionAttribute {
                    if denyPosition { return false }
                    rect.origin = target.origin
                } else { rect.size = target.size }
                return true
            })]
        }, trusted: { true }, now: { 1 }))
        model.settlePause = { _ in pauses += 1 }
        func place(_ rect: CGRect) -> [String: Any] {
            previous = nil
            writes.removeAll()
            pauses = 0
            _ = model.run(.list, display: 1, bounds: area) { true }
            let wire = model.run(.place(1, rect), display: 1, bounds: area) { true }
            let bytes = Data(base64Encoded: String(wire.dropFirst(7)))!
            return try! JSONSerialization.jsonObject(with: bytes) as! [String: Any]
        }
        // The 500pt window lists width 330. At x=200 that converts back
        // to 499pt. Moving a fixed-size window must preserve the real width.
        let move = CGRect(x: 200, y: 0, width: 330, height: 329)
        precondition(place(move)["ok"] as? Bool == true)
        precondition(pauses == 2 && writes == [kAXPositionAttribute] && rect.width == 500)
        precondition(place(move)["ok"] as? Bool == true && writes.isEmpty && pauses == 0)
        resizable = true
        denyPosition = true
        let unconfirmed = "action_unconfirmed_do_not_retry"
        let partial = place(CGRect(x: 0, y: 0, width: 200, height: 250))
        precondition(partial["error"] as? String == unconfirmed &&
                     writes == [kAXSizeAttribute, kAXPositionAttribute])
        denyPosition = false
        loseReadback = true
        let lost = place(CGRect(x: 0, y: 0, width: 200, height: 250))
        precondition(lost["error"] as? String == unconfirmed && pauses == 4 && writes == [kAXPositionAttribute])
    }
}
