// Tiny Finder entry point for the signed development build beside this app.
// The owner keeps the tunnel open until the real app quits. No Terminal window.
import AppKit
import Security

private let bundleID = "com.cdreetz.RealtimeVoiceStarter"

private func sealed(_ url: URL, _ identifier: String) -> Bool {
    var code: SecStaticCode?
    var requirement: SecRequirement?
    let empty = SecCSFlags(rawValue: 0)
    // Strict validation, including nested code, with networking disabled.
    let strict = SecCSFlags(rawValue: (1 << 29) | (1 << 3) | (1 << 4))
    guard url.resolvingSymlinksInPath().path == url.path,
          SecStaticCodeCreateWithPath(url as CFURL, empty, &code) == errSecSuccess,
          let code,
          SecRequirementCreateWithString("identifier \"\(identifier)\"" as CFString,
                                         empty, &requirement) == errSecSuccess,
          let requirement else { return false }
    return SecStaticCodeCheckValidity(code, strict, requirement) == errSecSuccess
}

private func launcher(offline: Bool) -> Process? {
    let app = Bundle.main.bundleURL
    let script = app.appendingPathComponent("Contents/Resources/voice_starter.py")
    let helper = app.appendingPathComponent("Contents/Helpers/RecoverVoice")
    let home = FileManager.default.homeDirectoryForCurrentUser
    let tools = home.appendingPathComponent(".local/bin")
    let python = home.appendingPathComponent(".local/share/uv/tools/prime/bin/python")
    guard getuid() == geteuid(), geteuid() != 0,
          Bundle.main.bundleIdentifier == bundleID,
          sealed(app, bundleID), sealed(helper, bundleID + ".recovery"),
          script.resolvingSymlinksInPath().path == script.path,
          FileManager.default.fileExists(atPath: script.path),
          FileManager.default.isExecutableFile(atPath: python.path) else { return nil }
    let child = Process()
    child.executableURL = python
    child.currentDirectoryURL = app.deletingLastPathComponent()
    child.arguments = ["-I", "-B", "-u", script.path] + (offline ? ["--preflight"] : [])
    var env = ProcessInfo.processInfo.environment.filter {
        ["LANG", "LC_ALL", "USER", "LOGNAME", "TMPDIR", "XDG_CONFIG_HOME", "RT_FORECASTS"].contains($0.key)
    }
    env["HOME"] = home.path
    env["PATH"] = tools.path + ":/usr/bin:/bin:/usr/sbin:/sbin"
    child.environment = env
    child.standardError = FileHandle.nullDevice
    child.standardOutput = FileHandle.nullDevice
    child.standardInput = FileHandle.nullDevice
    return child
}

private func reason(_ code: Int32) -> String {
    switch code {
    case 10: return "Choose the matching build in Use Tested Build.command."
    case 11: return "Check the signed desktop app, matching ZIP and Prime CLI in dist."
    case 12: return "The private GPU archive in dist is missing or has changed."
    case 13: return "Open Try Realtime Voice.command to review the expired server."
    case 14: return "Quit the current voice session before starting another."
    case 15: return "Quit other copies of Realtime Desktop and try again."
    case 16: return "Check your Prime CLI installation and sign-in."
    case 17: return "Check Prime or use Try Realtime Voice.command for details."
    case 18: return "Check rt-voice on Prime. The 45-minute limit still applies."
    default: return "Check the signed starter and the Prime CLI installed via uv."
    }
}

@MainActor private final class Starter: NSObject, NSApplicationDelegate {
    private let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 400, height: 70),
                                styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    private let title = NSTextField(labelWithString: "Starting Realtime")
    private let detail = NSTextField(wrappingLabelWithString: "Checking the Mac app and private server…")
    private let spinner = NSProgressIndicator()
    private let button = NSButton(title: "Cancel", target: nil, action: nil)
    private let owner = Pipe()
    private let phases = Pipe()
    private var child: Process?
    private var connected = false
    private var stopping = false
    private var quitting = false
    private var stage: UInt8 = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        let body = NSVisualEffectView(frame: panel.contentView!.bounds)
        body.material = .popover
        body.state = .active
        body.wantsLayer = true
        body.layer?.cornerRadius = 15
        body.layer?.masksToBounds = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.level = .floating
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        panel.hasShadow = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        panel.contentView = body
        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.frame = NSRect(x: 16, y: 27, width: 16, height: 16)
        title.font = .systemFont(ofSize: 13, weight: .semibold)
        title.frame = NSRect(x: 42, y: 40, width: 260, height: 17)
        detail.font = .systemFont(ofSize: 12)
        detail.textColor = .secondaryLabelColor
        detail.maximumNumberOfLines = 2
        detail.frame = NSRect(x: 42, y: 7, width: 257, height: 31)
        button.target = self
        button.action = #selector(tapped)
        button.frame = NSRect(x: 305, y: 19, width: 85, height: 30)
        for view: NSView in [spinner, title, detail, button] { body.addSubview(view) }
        spinner.startAnimation(nil)
        if let frame = NSScreen.main?.visibleFrame {
            panel.setFrameTopLeftPoint(NSPoint(x: frame.midX - panel.frame.width / 2, y: frame.maxY - 12))
        }
        panel.orderFrontRegardless()
        guard let process = launcher(offline: false) else { return finish(1) }
        process.standardInput = owner
        process.standardOutput = phases
        phases.fileHandleForReading.readabilityHandler = { [weak self] stream in
            let data = stream.availableData
            if data.isEmpty { stream.readabilityHandler = nil; return }
            DispatchQueue.main.async { for byte in data { self?.update(byte) } }
        }
        process.terminationHandler = { [weak self] process in
            DispatchQueue.main.async { self?.finish(process.terminationStatus) }
        }
        child = process
        do { try process.run() } catch { finish(1) }
    }

    private func update(_ byte: UInt8) {
        guard !stopping, child != nil else { return }
        stage = byte
        switch UnicodeScalar(byte) {
        case "C", "A":
            title.stringValue = "Starting a private GPU"
            detail.stringValue = "One Prime H200 for up to 45 minutes. Quit Realtime to release it."
        case "P", "L":
            title.stringValue = "Preparing voice and vision"
            detail.stringValue = "A fresh server usually takes 1–2 minutes. Your microphone is off."
        case "T":
            title.stringValue = "Connecting securely"
            detail.stringValue = "Checking the private voice server."
        case "O":
            title.stringValue = "Opening Realtime"
            detail.stringValue = "Choose Start voice in the small bar at the top right."
        case "R":
            connected = true
            spinner.stopAnimation(nil)
            panel.orderOut(nil)
        default: break
        }
    }

    private func finish(_ status: Int32) {
        phases.fileHandleForReading.readabilityHandler = nil
        child = nil
        spinner.stopAnimation(nil)
        if quitting { return NSApp.reply(toApplicationShouldTerminate: true) }
        if status == 0 || status == 19 || (stopping && status != 18) {
            NSApp.terminate(nil)
            return
        }
        if status == 18 {
            title.stringValue = "GPU shutdown unconfirmed"
        } else if connected {
            title.stringValue = "Voice disconnected"
        } else if status == 17 && stage == Character("O").asciiValue {
            title.stringValue = "Mac launch not confirmed"
        } else {
            title.stringValue = "Couldn’t start Realtime"
        }
        detail.stringValue = reason(status)
        button.title = "Close"
        button.isEnabled = true
        panel.orderFrontRegardless()
    }

    private func cancel() {
        guard !stopping else { return }
        stopping = true
        button.isEnabled = false
        title.stringValue = "Disconnecting"
        detail.stringValue = "Finishing any pending server request."
        try? owner.fileHandleForWriting.close()
    }

    @objc private func tapped() {
        if child == nil { NSApp.terminate(nil) }
        else if connected { panel.orderOut(nil) }
        else { cancel() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if connected && !stopping && child != nil {
            title.stringValue = "Realtime is running"
            detail.stringValue = "Use the voice bar or the microphone in the menu bar to listen, stop or quit."
            button.title = "Dismiss"
        }
        panel.orderFrontRegardless()
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard child != nil else { return .terminateNow }
        quitting = true
        cancel()
        return .terminateLater
    }
}

@main private struct Entry {
    @MainActor static func main() {
        if CommandLine.arguments.dropFirst().elementsEqual(["--preflight"]) {
            guard let child = launcher(offline: true) else { print(reason(1)); exit(1) }
            do { try child.run() } catch { print(reason(1)); exit(1) }
            child.waitUntilExit()
            let code = child.terminationStatus
            print(code == 0 ? "Verified local starter, signed app, archives and SDK. No GPU requested." : reason(code))
            exit(code)
        }
        guard CommandLine.arguments.count == 1 else { exit(2) }
        let app = NSApplication.shared
        let delegate = Starter()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }
}
