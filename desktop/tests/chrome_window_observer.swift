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
          (info["CGSSessionScreenIsLocked"] as? Bool ?? false) == false else { throw Failure.session }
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
    return list
}

private struct Surfaces {
    var ids = Set<UInt32>()
    var visible = [UInt32: CGRect]()
    init(_ pid: pid_t) throws {
        guard let rows = CGWindowListCopyWindowInfo(.excludeDesktopElements, kCGNullWindowID)
            as? [[String: Any]], rows.count < 8192 else { throw Failure.identity }
        for row in rows {
            guard let id = (row[kCGWindowNumber as String] as? NSNumber)?.uint32Value,
                  ids.insert(id).inserted else { throw Failure.identity }
            if (row[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid,
               (row[kCGWindowLayer as String] as? NSNumber)?.intValue == 0,
               row[kCGWindowIsOnscreen as String] as? Bool == true {
                guard let bounds = row[kCGWindowBounds as String] as? NSDictionary,
                      let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { throw Failure.bounds }
                visible[id] = frame
            }
        }
        guard !visible.isEmpty else { throw Failure.chrome }
    }
}

private final class Trial {
    let start = ProcessInfo.processInfo.systemUptime
    let area: CGRect
    let chrome, prior: NSRunningApplication
    let owner: AXUIElement
    let before: Surfaces
    let originals: [AXUIElement]
    var pinned: (UInt32, AXUIElement)?

    init() throws {
        area = try session()
        chrome = try browser()
        guard let front = NSWorkspace.shared.frontmostApplication, !front.isHidden, !front.isTerminated,
              front.processIdentifier > 1 else { throw Failure.focus }
        prior = front
        owner = AXUIElementCreateApplication(chrome.processIdentifier)
        AXUIElementSetMessagingTimeout(owner, 0.5)
        originals = try windows(owner)
        before = try Surfaces(chrome.processIdentifier)
        try unchanged()
    }

    func unchanged() throws {
        guard try session() == area, try browser() == chrome, !prior.isTerminated, !prior.isHidden,
              NSRunningApplication(processIdentifier: prior.processIdentifier) == prior else { throw Failure.session }
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let inputs: [CGEventType] = [.leftMouseDown, .rightMouseDown, .otherMouseDown,
                                    .keyDown, .scrollWheel, .leftMouseDragged]
        guard elapsed < 12, inputs.allSatisfy({
            CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: $0) > elapsed
        }) else { throw Failure.input }
        let current = try windows(owner)
        for window in originals where !current.contains(where: { CFEqual(window, $0) }) {
            throw Failure.changed
        }
        let visible = try Surfaces(chrome.processIdentifier).visible
        for (id, old) in before.visible {
            guard let frame = visible[id], agrees(frame, old) else { throw Failure.changed }
        }
    }

    func check(right: Bool) throws {
        try unchanged()
        let fresh = try windows(owner).filter { candidate in
            !originals.contains(where: { CFEqual(candidate, $0) })
        }
        let surfaces = try Surfaces(chrome.processIdentifier)
        let extra = surfaces.visible.filter { !before.ids.contains($0.key) }
        guard fresh.count == 1, let window = fresh.first, extra.count == 1,
              let (id, frame) = extra.first,
              surfaces.visible.count == before.visible.count + 1 else { throw Failure.unexpected }
        guard NSWorkspace.shared.frontmostApplication == chrome,
              CFEqual(try ax(owner, kAXFocusedWindowAttribute), window),
              try ax(window, kAXSubroleAttribute) as? String == kAXStandardWindowSubrole,
              try ax(window, kAXMinimizedAttribute) as? Bool == false else { throw Failure.focus }
        if let (previous, target) = pinned {
            guard id == previous, CFEqual(window, target) else { throw Failure.identity }
        } else if right { throw Failure.command }
        let half = floor(area.width / 2)
        let goal = CGRect(x: area.minX + (right ? half : 0), y: area.minY,
                          width: right ? area.width - half : half, height: area.height)
        guard agrees(try rect(window), frame), agrees(frame, goal) else { throw Failure.bounds }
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
        guard CFGetTypeID(button) == AXUIElementGetTypeID(),
              CFEqual(try ax(button as! AXUIElement, kAXWindowAttribute), target),
              try ax(button as! AXUIElement, kAXRoleAttribute) as? String == kAXButtonRole,
              try ax(button as! AXUIElement, kAXSubroleAttribute) as? String == kAXCloseButtonSubrole,
              try ax(button as! AXUIElement, kAXEnabledAttribute) as? Bool == true,
              try blank() else { throw Failure.cleanup }
        try check(right: true)
        guard CFEqual(try ax(target, kAXCloseButtonAttribute), button),
              try blank(),
              AXUIElementPerformAction(button as! AXUIElement, kAXPressAction as CFString) == .success
        else { throw Failure.cleanup }
        let deadline = ProcessInfo.processInfo.systemUptime + 1
        repeat {
            try unchanged()
            if try windows(owner).count == originals.count,
               try Surfaces(chrome.processIdentifier).visible.count == before.visible.count {
                if NSWorkspace.shared.frontmostApplication == chrome && chrome != prior {
                    _ = prior.activate(options: [])
                    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1))
                }
                guard NSWorkspace.shared.frontmostApplication == prior else { throw Failure.focus }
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
    for command in ["left", "right", "cleanup"] {
        guard let line = readLine() else { return }
        guard line == command else { throw Failure.command }
        if line == "cleanup" { try trial.finish() }
        else { try trial.check(right: line == "right") }
        print("verified")
        fflush(stdout)
    }
}
do { try run() }
catch let failure as Failure { print("failed " + failure.rawValue); exit(1) }
catch { print("failed unknown"); exit(1) }
