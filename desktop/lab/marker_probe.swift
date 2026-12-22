// Geometry-only assertion for test_pointer.py. No pixel capture or input events.
import AppKit
import CoreGraphics

let controls = CommandLine.arguments.dropFirst() == ["--controls"]
let identifier = controls ? "com.cdreetz.VoiceLabControls" : "com.cdreetz.VoiceLabClicks"
let helpers = NSRunningApplication.runningApplications(withBundleIdentifier: identifier)
let pids = Set(helpers.map { $0.processIdentifier })
let display = CGDisplayBounds(CGMainDisplayID())
guard !pids.isEmpty, !display.isEmpty,
      let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                              kCGNullWindowID) as? [[String: Any]] else { exit(2) }
let visible = windows.contains { window in
    guard let owner = window[kCGWindowOwnerPID as String] as? pid_t, pids.contains(owner),
          let info = window[kCGWindowBounds as String] as? [String: Any],
          let rect = CGRect(dictionaryRepresentation: info as CFDictionary) else { return false }
    if controls { return rect == display }
    guard rect.width == 96, rect.height == 96 else { return false }
    return abs(rect.midX - (display.minX + display.width * 0.080)) <= 1 &&
           abs(rect.midY - (display.minY + display.height * 0.368)) <= 1
}
print(visible ? "visible" : "absent")
