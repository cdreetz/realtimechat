import AppKit

/// Off-screen AppKit checks only. Never launch Settings, request access or
/// send a real drag. The app URL is a fixture and cannot grant access.
@main
struct AccessGuideTests {
    @MainActor static func main() throws {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.prohibited)
        let url = URL(fileURLWithPath: "/tmp/Inactive Fixture/Mac Build 51/Realtime Desktop.app",
                      isDirectory: true)
        var allowed = true
        var checks = 0
        let guide = AccessGuide(build: "51", pane: "Device Control and Data Access",
                                app: url, valid: { allowed }, check: { checks += 1 })
        guard let content = guide.contentView as? NSStackView,
              let identity = content.arrangedSubviews.first as? NSStackView,
              let icon = identity.arrangedSubviews.first as? BundleDragIcon,
              let instructions = content.arrangedSubviews[1] as? NSTextField,
              let buttons = content.arrangedSubviews.last as? NSStackView,
              let button = buttons.arrangedSubviews.last as? NSButton else {
            preconditionFailure("Missing guide content")
        }
        func layout() {
            content.layoutSubtreeIfNeeded()
            precondition(!guide.isVisible && guide.frame.height < 400 && guide.frame.width <= 380)
            for v in content.arrangedSubviews where !v.isHidden {
                precondition(v.frame.width > 0 && v.frame.height > 0 && content.bounds.contains(v.frame))
            }
            precondition(instructions.frame.height + 1 >= instructions.fittingSize.height)
        }
        layout()
        precondition(guide.title.contains("Build 51") && !guide.hidesOnDeactivate)
        precondition(!icon.isHidden && icon.verifiedURL() == url)
        precondition(instructions.stringValue.contains("Device Control and Data Access"))
        if CommandLine.arguments.count == 2 {
            guard let rep = content.bitmapImageRepForCachingDisplay(in: content.bounds) else {
                preconditionFailure("No bitmap")
            }
            content.cacheDisplay(in: content.bounds, to: rep)
            try rep.representation(using: .png, properties: [:])!.write(
                to: URL(fileURLWithPath: CommandLine.arguments[1]), options: .withoutOverwriting)
        }
        button.performClick(nil)
        precondition(checks == 1)
        guide.checking()
        precondition(!button.isEnabled)
        guide.update(ControlAccess(application: false, helper: true))
        layout()
        precondition(!icon.isHidden && button.isEnabled && instructions.stringValue.contains("another build"))
        precondition(instructions.stringValue.contains("select Realtime Desktop and click −"))
        precondition(instructions.stringValue.contains("replace its access"))
        guide.update(ControlAccess(application: true, helper: false))
        layout()
        precondition(icon.isHidden && instructions.stringValue.contains("Leave the switch on"))
        precondition(!instructions.stringValue.contains("click −"))
        guide.update(ControlAccess(application: true, helper: true))
        layout()
        precondition(icon.isHidden && button.title == "Done")
        precondition(instructions.stringValue.contains("Listen & control windows"))
        precondition(!instructions.stringValue.contains("click −"))
        guide.checking()
        guide.update(ControlAccess(application: false, helper: nil))
        layout()
        precondition(button.title == "Check access" && button.isEnabled && !icon.isHidden)
        allowed = false
        precondition(icon.verifiedURL() == nil)
        layout()
        precondition(!button.isEnabled && instructions.stringValue.contains("changed"))
        precondition(checks == 1)
        guide.close()
        print("Window access guide checks passed")
    }
}
