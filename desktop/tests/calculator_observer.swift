// Standalone opt-in macOS test observer. Keep one process alive for the
// entire transaction. Each stdin line is {"op":"snapshot"}, then one or
// more {"op":"check","snapshot":...} and optionally a terminal "restore".
// The echoed snapshot is only a guard. Never take a write target from stdin.
import AppKit
import ApplicationServices
import Security

private enum Failure: String, Error {
    case request, session, access, appMissing, multipleApps, invalidPID, foreground, windows, attributes
    case appVisibility, appPath, codeLookup, codeRequirement, codeIdentity
    case display, identity, geometry, positionWrite, focusWrite
    case noAXWindow, multipleAXWindows, minimized, nonstandard, offSpace, ambiguousSurface
    case surfaceGeometry, surfaceIdentity
}

private struct Frame: Codable, Equatable {
    let x, y, width, height: CGFloat
    init(_ r: CGRect) { x = r.minX; y = r.minY; width = r.width; height = r.height }
    func agrees(_ other: Frame) -> Bool {
        abs(x - other.x) <= 1 && abs(y - other.y) <= 1 &&
            abs(width - other.width) <= 1 && abs(height - other.height) <= 1
    }
}

private struct Snapshot: Codable, Equatable {
    let pid: pid_t
    let window_id: CGWindowID
    let frame, work_area: Frame
    let frontmost_pid: pid_t
}
private struct Request: Decodable { let op: String; let snapshot: Snapshot? }
private struct Reply: Encodable {
    let ok: Bool
    var error: String?
    var snapshot: Snapshot?
    var focused, placed, top_right, original, focus_safe: Bool?
    var position_restored, focus_restored: Bool?
    var registration_read_retries: Int?
}

private func attribute(_ element: AXUIElement, _ key: String) throws -> CFTypeRef {
    var raw: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, key as CFString, &raw) == .success,
          let raw else { throw Failure.attributes }
    return raw
}

private func readFrame(_ window: AXUIElement) throws -> CGRect {
    let p = try attribute(window, kAXPositionAttribute)
    let s = try attribute(window, kAXSizeAttribute)
    var point = CGPoint.zero, size = CGSize.zero
    guard CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID(),
          AXValueGetValue(p as! AXValue, .cgPoint, &point),
          AXValueGetValue(s as! AXValue, .cgSize, &size),
          size.width > 0, size.height > 0 else { throw Failure.geometry }
    return CGRect(origin: point, size: size)
}

private func calculator() throws -> NSRunningApplication {
    let apps = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.calculator")
    let base = "/System/Applications/Calculator.app/Contents/MacOS/Calculator"
    let paths = [base, "/System/Cryptexes/App" + base, "/System/Volumes/Preboot/Cryptexes/App" + base]
    guard let app = apps.first else { throw Failure.appMissing }
    guard apps.count == 1 else { throw Failure.multipleApps }
    guard app.processIdentifier > 1 else { throw Failure.invalidPID }
    guard app.isFinishedLaunching, !app.isTerminated, !app.isHidden else { throw Failure.appVisibility }
    guard let path = app.executableURL?.path, paths.contains(path) else { throw Failure.appPath }
    let flags = SecCSFlags(rawValue: 0)
    let attrs = [kSecGuestAttributePid as String: NSNumber(value: app.processIdentifier)]
    var code: SecCode?, requirement: SecRequirement?
    guard SecCodeCopyGuestWithAttributes(nil, attrs as CFDictionary, flags, &code) == errSecSuccess,
          let code else { throw Failure.codeLookup }
    guard SecRequirementCreateWithString(#"anchor apple and identifier "com.apple.calculator""#
              as CFString, flags, &requirement) == errSecSuccess, let requirement else { throw Failure.codeRequirement }
    guard SecCodeCheckValidity(code, flags, requirement) == errSecSuccess else { throw Failure.codeIdentity }
    return app
}

private struct Observation {
    let snapshot: Snapshot
    let window: AXUIElement
    let front: NSRunningApplication
}

private func read(_ app: NSRunningApplication, _ prior: NSRunningApplication) throws -> Observation {
    // AppKit caches running-application state between turns of the main loop.
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.01))
    guard AXIsProcessTrusted() else { throw Failure.access }
    guard let session = CGSessionCopyCurrentDictionary() as? [String: Any],
          session["kCGSSessionOnConsoleKey"] as? Bool == true,
          session["CGSSessionScreenIsLocked"] == nil ||
          session["CGSSessionScreenIsLocked"] as? Bool == false else { throw Failure.session }
    guard try calculator() == app, !prior.isTerminated, !prior.isHidden,
          NSRunningApplication(processIdentifier: prior.processIdentifier) == prior else {
        throw Failure.identity
    }
    let pid = app.processIdentifier
    let owner = AXUIElementCreateApplication(pid)
    guard AXUIElementSetMessagingTimeout(owner, 0.4) == .success,
          let windows = try attribute(owner, kAXWindowsAttribute) as? [AnyObject] else { throw Failure.windows }
    if windows.isEmpty { throw Failure.noAXWindow }
    if windows.count != 1 { throw Failure.multipleAXWindows }
    guard let only = windows.first,
          CFGetTypeID(only) == AXUIElementGetTypeID() else { throw Failure.windows }
    let window = only as! AXUIElement
    var ownerPID: pid_t = 0
    guard AXUIElementGetPid(window, &ownerPID) == .success, ownerPID == pid,
          AXUIElementSetMessagingTimeout(window, 0.4) == .success,
          try attribute(window, kAXRoleAttribute) as? String == kAXWindowRole,
          try attribute(window, kAXSubroleAttribute) as? String == kAXStandardWindowSubrole else { throw Failure.nonstandard }
    guard try attribute(window, kAXMinimizedAttribute) as? Bool == false else { throw Failure.minimized }
    let frame = try readFrame(window)
    guard let screen = NSScreen.screens.first else { throw Failure.display }
    let visible = screen.visibleFrame
    let area = CGRect(x: visible.minX, y: screen.frame.height - visible.maxY,
                      width: visible.width, height: visible.height)
    guard area.insetBy(dx: -1, dy: -1).contains(frame) else { throw Failure.geometry }
    let options: CGWindowListOption = [.optionOnScreenOnly, .excludeDesktopElements]
    guard let rows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]]
        else { throw Failure.windows }
    let owned = rows.filter {
        ($0[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid &&
            ($0[kCGWindowLayer as String] as? NSNumber)?.intValue == 0
    }
    if owned.isEmpty { throw Failure.offSpace }
    if owned.count != 1 { throw Failure.ambiguousSurface }
    guard let row = owned.first,
          row[kCGWindowIsOnscreen as String] as? Bool == true,
          (row[kCGWindowAlpha as String] as? NSNumber)?.doubleValue == 1,
          let id = (row[kCGWindowNumber as String] as? NSNumber)?.uint32Value, id != 0 else { throw Failure.surfaceIdentity }
    guard let bounds = row[kCGWindowBounds as String] as? NSDictionary,
          let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary),
          Frame(rect).agrees(Frame(frame)) else { throw Failure.surfaceGeometry }
    let system = AXUIElementCreateSystemWide()
    let focused = try attribute(system, kAXFocusedApplicationAttribute)
    var active: pid_t = 0
    guard CFGetTypeID(focused) == AXUIElementGetTypeID(),
          AXUIElementGetPid(focused as! AXUIElement, &active) == .success,
          let front = NSWorkspace.shared.frontmostApplication, front.processIdentifier == active,
          !front.isTerminated else { throw Failure.foreground }
    if front == app {
        guard try attribute(owner, kAXFrontmostAttribute) as? Bool == true,
              CFEqual(try attribute(owner, kAXFocusedWindowAttribute), window) else {
            throw Failure.foreground
        }
    }
    return Observation(snapshot: Snapshot(pid: pid, window_id: id, frame: Frame(frame),
                       work_area: Frame(area), frontmost_pid: active), window: window, front: front)
}

private final class Observer {
    let app, prior: NSRunningApplication
    let priorAX: AXUIElement
    let initial: Observation
    let display = CGMainDisplayID()
    var confirmed: Frame?
    var registrationReadRetries = 0

    init() throws {
        guard let front = NSWorkspace.shared.frontmostApplication, front.processIdentifier > 1,
              front.activationPolicy == .regular else { throw Failure.foreground }
        app = try calculator()
        prior = front
        priorAX = AXUIElementCreateApplication(front.processIdentifier)
        guard AXUIElementSetMessagingTimeout(priorAX, 0.4) == .success else { throw Failure.foreground }
        initial = try read(app, front)
        guard initial.front == front else { throw Failure.foreground }
    }

    func current() throws -> Observation {
        let now: Observation
        do {
            now = try read(app, prior)
        } catch Failure.appMissing {
            // A bundle lookup can briefly be empty while the separate
            // WebKit panel exits. Only reread if the original process
            // remains independently identifiable, never select a new one.
            guard !app.isTerminated, NSRunningApplication(processIdentifier: app.processIdentifier) == app,
                  !prior.isTerminated, NSRunningApplication(processIdentifier: prior.processIdentifier) == prior
            else { throw Failure.identity }
            registrationReadRetries += 1
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.04))
            now = try read(app, prior)
        } catch Failure.surfaceGeometry, Failure.foreground {
            // AX and WindowServer can expose the same transition a frame
            // apart. Retry only the observation, never an AX write.
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.04))
            now = try read(app, prior)
        }
        guard CGMainDisplayID() == display, now.snapshot.work_area == initial.snapshot.work_area,
              now.snapshot.window_id == initial.snapshot.window_id,
              CFEqual(now.window, initial.window) else { throw Failure.identity }
        return now
    }

    func status(snapshot: Bool) throws -> Reply {
        let now = try current()
        let first = initial.snapshot, frame = now.snapshot.frame
        guard !snapshot || now.snapshot == first else { throw Failure.identity }
        // Fixed-size Calculator uses the top-left work-area anchor for Left.
        let placed = frame.width == first.frame.width && frame.height == first.frame.height &&
            abs(frame.x - first.work_area.x) <= 1 && abs(frame.y - first.work_area.y) <= 1
        let right = frame.width == first.frame.width && frame.height == first.frame.height &&
            abs(frame.x + frame.width - first.work_area.x - first.work_area.width) <= 1 &&
            abs(frame.y - first.work_area.y) <= 1
        confirmed = !snapshot && (placed || right) && now.front == app ? frame : nil
        return Reply(ok: true, snapshot: snapshot ? first : nil, focused: now.front == app,
                     placed: placed, top_right: right, original: frame.agrees(first.frame),
                     focus_safe: now.front == app || now.front == prior,
                     registration_read_retries: registrationReadRetries)
    }

    func restore() throws -> Reply {
        let first = initial.snapshot.frame
        var now = try current()
        if now.front == app, now.snapshot.frame == confirmed, !now.snapshot.frame.agrees(first) {
            var point = CGPoint(x: first.x, y: first.y)
            guard let value = AXValueCreate(.cgPoint, &point) else { throw Failure.positionWrite }
            let result = AXUIElementSetAttributeValue(initial.window, kAXPositionAttribute as CFString, value)
            guard result == .success || result == .cannotComplete else { throw Failure.positionWrite }
            // Give WindowServer a turn before the single readback. A timeout
            // is indeterminate and never authorizes replaying either write.
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.12))
            now = try current()
        }
        if now.front == app && prior != app {
            // Retain the exact original process instance and AX target.
            // Never construct a new target from the PID in the request.
            guard NSRunningApplication(processIdentifier: prior.processIdentifier) == prior,
                  NSWorkspace.shared.frontmostApplication == app else { throw Failure.foreground }
            let result = AXUIElementSetAttributeValue(priorAX, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            guard result == .success || result == .cannotComplete else { throw Failure.focusWrite }
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.12))
            now = try current()
        }
        return Reply(ok: true, position_restored: now.snapshot.frame.agrees(first),
                     focus_restored: now.front == prior, registration_read_retries: registrationReadRetries)
    }
}

private func emit(_ reply: Reply) throws {
    var line = try JSONEncoder().encode(reply)
    line.append(10)
    try FileHandle.standardOutput.write(contentsOf: line)
}

private func run() throws {
    guard CommandLine.arguments.count == 1 else { throw Failure.request }
    var observer: Observer?
    while let line = readLine() {
        guard line.utf8.count <= 2048 else { throw Failure.request }
        let request = try JSONDecoder().decode(Request.self, from: Data(line.utf8))
        if let observer {
            guard request.snapshot == observer.initial.snapshot else { throw Failure.identity }
            if request.op == "restore" { try emit(observer.restore()); return }
            guard request.op == "check" else { throw Failure.request }
            do {
                try emit(observer.status(snapshot: false))
            } catch let reason as Failure {
                // Fail the trial but retain the original objects for the
                // guarded cleanup check. No stale confirmation may be used.
                observer.confirmed = nil
                try emit(Reply(ok: false, error: reason.rawValue))
            }
        } else {
            guard request.op == "snapshot", request.snapshot == nil else { throw Failure.request }
            let created = try Observer()
            try emit(created.status(snapshot: true))
            observer = created
        }
    }
}

do { try run() } catch {
    try? emit(Reply(ok: false, error: ((error as? Failure) ?? .request).rawValue))
    exit(1)
}
