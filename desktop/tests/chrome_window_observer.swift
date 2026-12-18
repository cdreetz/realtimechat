// Independent Mac test observer. No PID, title, path, frame or window ID
// is accepted over stdin. Retain all of them locally. Only the fixed live
// test can ask to close a fresh, untouched New Tab window it created.
import AppKit
import ApplicationServices
import Security

private enum Failure: String, Error {
    case session, chrome, focus, identity, bounds, changed, unexpected, input, cleanup, command
}

private func ax(_ element: AXUIElement, _ name: String) throws -> CFTypeRef {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success,
          let value else { throw Failure.identity }
    return value
}

private func rect(_ window: AXUIElement) throws -> CGRect {
    let p = try ax(window, kAXPositionAttribute)
    let s = try ax(window, kAXSizeAttribute)
    var origin = CGPoint.zero, size = CGSize.zero
    guard CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID(),
          AXValueGetValue(p as! AXValue, .cgPoint, &origin),
          AXValueGetValue(s as! AXValue, .cgSize, &size),
          size.width > 0, size.height > 0 else { throw Failure.bounds }
    return CGRect(origin: origin, size: size)
}

private func agrees(_ a: CGRect, _ b: CGRect) -> Bool {
    abs(a.minX - b.minX) <= 1 && abs(a.minY - b.minY) <= 1 &&
        abs(a.width - b.width) <= 1 && abs(a.height - b.height) <= 1
}

private func session() throws -> CGRect {
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.01))
    guard AXIsProcessTrusted(), let screen = NSScreen.screens.first,
          let info = CGSessionCopyCurrentDictionary() as? [String: Any],
          info["kCGSSessionOnConsoleKey"] as? Bool == true,
          info["CGSSessionScreenIsLocked"] == nil ||
          info["CGSSessionScreenIsLocked"] as? Bool == false else { throw Failure.session }
    let visible = screen.visibleFrame
    return CGRect(x: visible.minX, y: screen.frame.height - visible.maxY,
                  width: visible.width, height: visible.height)
}

private func browser() throws -> NSRunningApplication {
    let apps = NSRunningApplication.runningApplications(withBundleIdentifier: "com.google.Chrome")
    guard apps.count == 1, let app = apps.first, !app.isTerminated, !app.isHidden,
          app.isFinishedLaunching, app.processIdentifier > 1 else { throw Failure.chrome }
    let flags = SecCSFlags(rawValue: 0)
    let attrs = [kSecGuestAttributePid as String: NSNumber(value: app.processIdentifier)]
    let condition = #"anchor apple generic and identifier "com.google.Chrome" and certificate leaf[subject.OU] = EQHXZ8M8AV"#
    var code: SecCode?, requirement: SecRequirement?
    guard SecCodeCopyGuestWithAttributes(nil, attrs as CFDictionary, flags, &code) == errSecSuccess,
          let code, SecRequirementCreateWithString(condition as CFString, flags, &requirement) == errSecSuccess,
          let requirement, SecCodeCheckValidity(code, flags, requirement) == errSecSuccess else { throw Failure.chrome }
    return app
}

private func windows(_ owner: AXUIElement) throws -> [AXUIElement] {
    guard let list = try ax(owner, kAXWindowsAttribute) as? [AXUIElement],
          !list.isEmpty, list.count < 64 else { throw Failure.identity }
    for (index, item) in list.enumerated() {
        guard !list.prefix(index).contains(where: { CFEqual($0, item) }) else { throw Failure.identity }
    }
    return list
}

private func requireOwner(_ element: AXUIElement, _ expected: pid_t) throws {
    var pid: pid_t = 0
    guard AXUIElementGetPid(element, &pid) == .success, pid == expected else { throw Failure.identity }
}

// NSWorkspace notifications can lag a change in keyboard focus while
// the observer is reading the private pipe. Require both views to agree.
private func requireFront(_ expected: NSRunningApplication) throws {
    let system = AXUIElementCreateSystemWide()
    guard AXUIElementSetMessagingTimeout(system, 0.5) == .success else { throw Failure.focus }
    let focused = try ax(system, kAXFocusedApplicationAttribute)
    guard CFGetTypeID(focused) == AXUIElementGetTypeID(),
          NSWorkspace.shared.frontmostApplication == expected,
          !expected.isTerminated else { throw Failure.focus }
    try requireOwner(focused as! AXUIElement, expected.processIdentifier)
}

private struct Surfaces {
    var ids = Set<UInt32>()
    var chrome = Set<UInt32>()
    var visible = [UInt32: CGRect]()
    init(_ pid: pid_t) throws {
        guard let rows = CGWindowListCopyWindowInfo(.excludeDesktopElements, kCGNullWindowID)
            as? [[String: Any]], rows.count < 8192 else { throw Failure.identity }
        for row in rows {
            guard let id = (row[kCGWindowNumber as String] as? NSNumber)?.uint32Value, id != 0,
                  ids.insert(id).inserted else { throw Failure.identity }
            guard (row[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid,
                  (row[kCGWindowLayer as String] as? NSNumber)?.intValue == 0 else { continue }
            guard let bounds = row[kCGWindowBounds as String] as? NSDictionary,
                  let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary),
                  frame.width > 0, frame.height > 0 else { throw Failure.bounds }
            let shown = row[kCGWindowIsOnscreen as String] as? Bool == true
            // A single new Chrome window also creates two hidden 1x1
            // surfaces. Keep their IDs in the freshness check above. They
            // cannot count as additional browser windows, or become a target.
            if !shown && frame.size == CGSize(width: 1, height: 1) { continue }
            chrome.insert(id)
            if shown { visible[id] = frame }
        }
        guard !visible.isEmpty else { throw Failure.chrome }
    }
}

private final class Trial {
    let start = ProcessInfo.processInfo.systemUptime
    let display = CGMainDisplayID()
    let area: CGRect
    let chrome, prior: NSRunningApplication
    let owner: AXUIElement
    let before: Surfaces
    let originals: [AXUIElement]
    let originalFocus: CFTypeRef?
    var pinned: (UInt32, AXUIElement)?

    init() throws {
        area = try session()
        chrome = try browser()
        guard let front = NSWorkspace.shared.frontmostApplication, !front.isHidden, !front.isTerminated,
              front.processIdentifier > 1 else { throw Failure.focus }
        prior = front
        owner = AXUIElementCreateApplication(chrome.processIdentifier)
        guard AXUIElementSetMessagingTimeout(owner, 0.5) == .success else { throw Failure.identity }
        originals = try windows(owner)
        originalFocus = front == chrome ? try ax(owner, kAXFocusedWindowAttribute) : nil
        before = try Surfaces(chrome.processIdentifier)
        try preflight()
    }

    func noInput() throws {
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let inputs: [CGEventType] = [.leftMouseDown, .rightMouseDown, .otherMouseDown,
                                    .leftMouseUp, .rightMouseUp, .otherMouseUp,
                                    .keyDown, .keyUp, .flagsChanged, .scrollWheel, .mouseMoved,
                                    .leftMouseDragged, .rightMouseDragged, .otherMouseDragged]
        guard elapsed < 12, inputs.allSatisfy({
            CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) > elapsed
        }) else { throw Failure.input }
    }

    func unchanged() throws -> (windows: [AXUIElement], surfaces: Surfaces) {
        guard try session() == area, CGMainDisplayID() == display,
              try browser() == chrome, !prior.isTerminated, !prior.isHidden,
              NSRunningApplication(processIdentifier: prior.processIdentifier) == prior else { throw Failure.session }
        try noInput()
        let current = try windows(owner)
        for window in originals where !current.contains(where: { CFEqual(window, $0) }) {
            throw Failure.changed
        }
        let surfaces = try Surfaces(chrome.processIdentifier)
        for (id, old) in before.visible {
            guard let frame = surfaces.visible[id], agrees(frame, old) else { throw Failure.changed }
        }
        return (current, surfaces)
    }

    // No rebasing. Every preflight compares against the original sample
    // and consumes the same fixed no-input interval as the whole trial.
    func preflight() throws {
        guard pinned == nil else { throw Failure.command }
        let now = try unchanged()
        guard now.windows.count == originals.count, now.surfaces.chrome == before.chrome,
              now.surfaces.visible.count == before.visible.count else { throw Failure.changed }
        try requireFront(prior)
        if let originalFocus {
            guard originals.contains(where: { CFEqual($0, originalFocus) }),
                  CFEqual(try ax(owner, kAXFocusedWindowAttribute), originalFocus) else { throw Failure.focus }
        }
        try noInput()
    }

    // Plain activation only. Restore the prior front app immediately after
    // the Chrome receipt while the speaker continues the forecast request.
    // No close, navigation, click or window movement is valid on this path.
    func activated() throws {
        guard pinned == nil else { throw Failure.command }
        let now = try unchanged()
        guard now.windows.count == originals.count, now.surfaces.chrome == before.chrome,
              !now.surfaces.visible.isEmpty,
              now.surfaces.visible.count == before.visible.count else { throw Failure.changed }
        try requireFront(chrome)
        try noInput()
        if prior != chrome {
            guard prior.activate(options: []) else { throw Failure.focus }
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1))
        }
        try preflight()
    }

    func check(right: Bool) throws {
        let now = try unchanged()
        let fresh = now.windows.filter { candidate in
            !originals.contains(where: { CFEqual(candidate, $0) })
        }
        let surfaces = now.surfaces
        let extra = surfaces.visible.filter { !before.ids.contains($0.key) }
        guard fresh.count == 1, let window = fresh.first, extra.count == 1,
              let (id, frame) = extra.first,
              surfaces.visible.count == before.visible.count + 1,
              surfaces.chrome == before.chrome.union([id]) else { throw Failure.unexpected }
        try requireOwner(window, chrome.processIdentifier)
        try requireFront(chrome)
        guard CFEqual(try ax(owner, kAXFocusedWindowAttribute), window),
              try ax(window, kAXRoleAttribute) as? String == kAXWindowRole,
              try ax(window, kAXSubroleAttribute) as? String == kAXStandardWindowSubrole,
              try ax(window, kAXMinimizedAttribute) as? Bool == false else { throw Failure.focus }
        if let (previous, target) = pinned {
            guard id == previous, CFEqual(window, target) else { throw Failure.identity }
        } else if right { throw Failure.command }
        let half = floor(area.width / 2)
        let goal = CGRect(x: area.minX + (right ? half : 0), y: area.minY,
                          width: right ? area.width - half : half, height: area.height)
        guard agrees(try rect(window), frame), agrees(frame, goal) else { throw Failure.bounds }
        try noInput()
        pinned = (id, window)
    }

    // Optional cleanup only after both independent observations. Any input,
    // navigation, changed selection or extra window leaves Chrome alone.
    func finish() throws {
        try check(right: true)
        guard let (_, target) = pinned else { throw Failure.cleanup }
        // Chrome can append the profile name. Never print titles or URLs.
        func blank() throws -> Bool {
            guard let title = try ax(target, kAXTitleAttribute) as? String,
                  try ax(target, kAXDocumentAttribute) as? String == "chrome://newtab/" else {
                return false
            }
            return title == "New Tab" || ["New Tab - Google Chrome", "New Tab – Google Chrome"]
                .contains { title == $0 || title.hasPrefix($0 + " - ") || title.hasPrefix($0 + " – ") }
        }
        let button = try ax(target, kAXCloseButtonAttribute)
        guard CFGetTypeID(button) == AXUIElementGetTypeID() else { throw Failure.cleanup }
        let close = button as! AXUIElement
        try requireOwner(close, chrome.processIdentifier)
        guard CFEqual(try ax(close, kAXWindowAttribute), target),
              try ax(close, kAXRoleAttribute) as? String == kAXButtonRole,
              try ax(close, kAXSubroleAttribute) as? String == kAXCloseButtonSubrole,
              try ax(close, kAXEnabledAttribute) as? Bool == true,
              try blank() else { throw Failure.cleanup }
        try check(right: true)
        guard CFEqual(try ax(target, kAXCloseButtonAttribute), button),
              CFEqual(try ax(close, kAXWindowAttribute), target),
              CFEqual(try ax(owner, kAXFocusedWindowAttribute), target),
              try blank() else { throw Failure.cleanup }
        try requireFront(chrome)
        try noInput()
        guard AXUIElementPerformAction(close, kAXPressAction as CFString) == .success else { throw Failure.cleanup }
        let deadline = ProcessInfo.processInfo.systemUptime + 1
        repeat {
            let now = try unchanged()
            if now.windows.count == originals.count, now.surfaces.chrome == before.chrome,
               now.surfaces.visible.count == before.visible.count {
                if NSWorkspace.shared.frontmostApplication == chrome && chrome != prior {
                    try requireFront(chrome)
                    try noInput()
                    guard prior.activate(options: []) else { throw Failure.focus }
                    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1))
                }
                try requireFront(prior)
                if let originalFocus {
                    guard CFEqual(try ax(owner, kAXFocusedWindowAttribute), originalFocus)
                    else { throw Failure.focus }
                }
                try noInput()
                return
            }
        } while ProcessInfo.processInfo.systemUptime < deadline
        throw Failure.cleanup
    }
}

private func run() throws {
    let trial = try Trial()
    print("ready")
    fflush(stdout)
    var next = "left"
    while let line = readLine() {
        switch (next, line) {
        case ("left", "preflight"): try trial.preflight()
        case ("left", "activated"):
            try trial.activated()
            next = "done"
        case ("left", "left"):
            try trial.check(right: false)
            next = "right"
        case ("right", "recheck-left"):
            guard trial.pinned != nil else { throw Failure.identity }
            try trial.check(right: false)
        case ("right", "right"):
            try trial.check(right: true)
            next = "cleanup"
        case ("cleanup", "cleanup"):
            try trial.finish()
            next = "done"
        default: throw Failure.command
        }
        print("verified")
        fflush(stdout)
        if next == "done" { return }
    }
}
do { try run() }
catch let failure as Failure { print("failed " + failure.rawValue); exit(1) }
catch { print("failed unknown"); exit(1) }
