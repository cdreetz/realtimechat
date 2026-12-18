// Independent Mac test observer. No PID, title, path, frame or window ID
// is accepted over stdin. Retain all of them locally. Only the fixed live
// test can ask to close fresh, untouched New Tab windows it created.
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

private typealias Pin = (id: UInt32, window: AXUIElement)

// Chrome can append the profile name. Never print titles or URLs.
private func blank(_ target: AXUIElement) throws -> Bool {
    guard let title = try ax(target, kAXTitleAttribute) as? String,
          try ax(target, kAXDocumentAttribute) as? String == "chrome://newtab/" else {
        return false
    }
    return title == "New Tab" || ["New Tab - Google Chrome", "New Tab – Google Chrome"]
        .contains { title == $0 || title.hasPrefix($0 + " - ") || title.hasPrefix($0 + " – ") }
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
    var pinned: Pin?
    var pair: (left: Pin, right: Pin)?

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

    func halfFrame(right: Bool) -> CGRect {
        let half = floor(area.width / 2)
        return CGRect(x: area.minX + (right ? half : 0), y: area.minY,
                      width: right ? area.width - half : half, height: area.height)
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
        let goal = halfFrame(right: right)
        guard agrees(try rect(window), frame), agrees(frame, goal) else { throw Failure.bounds }
        try noInput()
        pinned = (id, window)
    }

    func checkPair() throws {
        guard pinned == nil else { throw Failure.command }
        let now = try unchanged()
        let fresh = now.windows.filter { candidate in
            !originals.contains(where: { CFEqual(candidate, $0) })
        }
        let extra = now.surfaces.visible.filter { !before.ids.contains($0.key) }
        guard fresh.count == 2, extra.count == 2,
              now.surfaces.visible.count == before.visible.count + 2,
              now.surfaces.chrome == before.chrome.union(extra.keys) else { throw Failure.unexpected }

        // AX enumeration and Quartz order can differ. Match the two additions
        // independently by geometry and then require the same pinned objects.
        func side(right: Bool, previous: Pin?) throws -> Pin {
            let goal = halfFrame(right: right)
            let rows = extra.filter { agrees($0.value, goal) }
            guard rows.count == 1, let (id, frame) = rows.first else { throw Failure.bounds }
            let matches = try fresh.filter { agrees(try rect($0), frame) }
            guard matches.count == 1, let target = matches.first else { throw Failure.identity }
            if let previous {
                guard previous.id == id, CFEqual(previous.window, target) else { throw Failure.changed }
            }
            try requireOwner(target, chrome.processIdentifier)
            guard try ax(target, kAXRoleAttribute) as? String == kAXWindowRole,
                  try ax(target, kAXSubroleAttribute) as? String == kAXStandardWindowSubrole,
                  try ax(target, kAXMinimizedAttribute) as? Bool == false,
                  try blank(target) else { throw Failure.changed }
            return (id, target)
        }
        let left = try side(right: false, previous: pair?.left)
        let right = try side(right: true, previous: pair?.right)
        guard left.id != right.id, !CFEqual(left.window, right.window),
              CFEqual(try ax(owner, kAXFocusedWindowAttribute), right.window) else { throw Failure.focus }
        try requireFront(chrome)
        try noInput()
        pair = (left, right)
    }

    // Optional cleanup only after both independent observations. Any input,
    // navigation, changed selection or extra window leaves Chrome alone.
    func finish() throws {
        try check(right: true)
        guard let (_, target) = pinned else { throw Failure.cleanup }
        try closeBlank(target) { try check(right: true) }
        try restore()
    }

    // AXDocument covers only the selected tab. For pair cleanup require one
    // native tab group with exactly one tab. Chrome exposes the tabs as
    // direct radio children. Never descend into web areas or tab contents.
    private func onlyTab(_ window: AXUIElement) throws -> AXUIElement {
        var groups = [(window, 0)], remaining = 192
        var tab: AXUIElement?
        while let (group, depth) = groups.popLast() {
            try noInput()
            guard let children = try ax(group, kAXChildrenAttribute) as? [AXUIElement],
                  children.count <= remaining, depth < 12 || children.isEmpty else { throw Failure.cleanup }
            remaining -= children.count
            for child in children {
                try requireOwner(child, chrome.processIdentifier)
                guard let role = try ax(child, kAXRoleAttribute) as? String else { throw Failure.cleanup }
                switch role {
                case kAXGroupRole, kAXToolbarRole:
                    groups.append((child, depth + 1))
                case kAXTabGroupRole:
                    guard tab == nil, depth + 2 <= 12, remaining > 0,
                          let tabs = try ax(child, kAXChildrenAttribute) as? [AXUIElement],
                          tabs.count == 1, let first = tabs.first else { throw Failure.cleanup }
                    remaining -= 1
                    try requireOwner(first, chrome.processIdentifier)
                    guard try ax(first, kAXRoleAttribute) as? String == kAXRadioButtonRole,
                          CFEqual(try ax(first, kAXWindowAttribute), window) else { throw Failure.cleanup }
                    tab = first
                case kAXSheetRole, kAXDrawerRole:
                    throw Failure.cleanup
                default: break
                }
            }
        }
        guard let tab else { throw Failure.cleanup }
        return tab
    }

    func finishPair() throws {
        guard let pair else { throw Failure.command }
        try checkPair()
        let leftTab = try onlyTab(pair.left.window)
        let rightTab = try onlyTab(pair.right.window)
        guard !CFEqual(leftTab, rightTab) else { throw Failure.cleanup }
        try closeBlank(pair.right.window) {
            guard CFEqual(try onlyTab(pair.left.window), leftTab),
                  CFEqual(try onlyTab(pair.right.window), rightTab) else { throw Failure.cleanup }
            try checkPair()
        }

        // WindowServer and AX can discard the closed window at different
        // times. Only that disappearance is allowed. Never activate the left
        // window ourselves, adopt a replacement, or repeat a close request.
        let deadline = ProcessInfo.processInfo.systemUptime + 1
        repeat {
            let now = try unchanged()
            try requireFront(chrome)
            let fresh = now.windows.filter { candidate in
                !originals.contains(where: { CFEqual(candidate, $0) })
            }
            let focused = try ax(owner, kAXFocusedWindowAttribute)
            let remaining = before.chrome.union([pair.left.id])
            guard fresh.contains(where: { CFEqual($0, pair.left.window) }),
                  fresh.allSatisfy({ CFEqual($0, pair.left.window) || CFEqual($0, pair.right.window) }),
                  CFEqual(focused, pair.left.window) || CFEqual(focused, pair.right.window),
                  now.surfaces.chrome == remaining || now.surfaces.chrome == remaining.union([pair.right.id]),
                  let frame = now.surfaces.visible[pair.left.id],
                  agrees(frame, halfFrame(right: false)), try blank(pair.left.window) else {
                throw Failure.changed
            }
            if fresh.count == 1, now.surfaces.chrome == remaining {
                guard CFEqual(focused, pair.left.window) else { throw Failure.focus }
                pinned = pair.left
                try check(right: false)
                try closeBlank(pair.left.window) {
                    guard CFEqual(try onlyTab(pair.left.window), leftTab) else { throw Failure.cleanup }
                    try check(right: false)
                }
                try restore()
                return
            }
        } while ProcessInfo.processInfo.systemUptime < deadline
        throw Failure.cleanup
    }

    private func closeBlank(_ target: AXUIElement, verify: () throws -> Void) throws {
        let button = try ax(target, kAXCloseButtonAttribute)
        guard CFGetTypeID(button) == AXUIElementGetTypeID() else { throw Failure.cleanup }
        let close = button as! AXUIElement
        try requireOwner(close, chrome.processIdentifier)
        guard CFEqual(try ax(close, kAXWindowAttribute), target),
              try ax(close, kAXRoleAttribute) as? String == kAXButtonRole,
              try ax(close, kAXSubroleAttribute) as? String == kAXCloseButtonSubrole,
              try ax(close, kAXEnabledAttribute) as? Bool == true,
              try blank(target) else { throw Failure.cleanup }
        try verify()
        guard CFEqual(try ax(target, kAXCloseButtonAttribute), button),
              CFEqual(try ax(close, kAXWindowAttribute), target),
              CFEqual(try ax(owner, kAXFocusedWindowAttribute), target),
              try blank(target) else { throw Failure.cleanup }
        try requireFront(chrome)
        try noInput()
        guard AXUIElementPerformAction(close, kAXPressAction as CFString) == .success else { throw Failure.cleanup }
    }

    private func restore() throws {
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
                let final = try unchanged()
                guard final.windows.count == originals.count, final.surfaces.chrome == before.chrome,
                      final.surfaces.visible.count == before.visible.count else { throw Failure.changed }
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
    var preflight = false
    while let line = readLine() {
        switch (next, line) {
        case ("left", "preflight"):
            try trial.preflight()
            preflight = true
        case ("left", "pair") where preflight:
            try trial.checkPair()
            next = "recheck-pair"
        case ("recheck-pair", "recheck-pair"), ("cleanup-pair", "recheck-pair"):
            try trial.checkPair()
            next = "cleanup-pair"
        case ("cleanup-pair", "cleanup-pair"):
            try trial.finishPair()
            next = "done"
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
