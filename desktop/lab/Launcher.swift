import AppKit

/// Own one connection for as long as the Voice Lab menu is present.
/// Launch credentials pass directly from the connector to the browser.
@main @MainActor
final class VoiceLabLauncher: NSObject, NSApplicationDelegate {
    static func main() {
        let app = NSApplication.shared
        let launcher = VoiceLabLauncher()
        app.delegate = launcher
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(launcher) { app.run() }
    }

    private let indicator = InputIndicator()
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let status = NSMenuItem()
    private let openItem = NSMenuItem(title: "Open Voice Lab", action: #selector(openLab), keyEquivalent: "o")
    private var child: Process?
    private var commands: FileHandle?
    private var quitting = false
    private var pending = ""

    func applicationDidFinishLaunching(_ notification: Notification) {
        signal(SIGPIPE, SIG_IGN)
        let menu = NSMenu()
        menu.autoenablesItems = false
        status.isEnabled = false
        openItem.target = self
        menu.addItem(status)
        menu.addItem(openItem)
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Voice Lab", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.menu = menu
        connect()
    }

    private func show(_ message: String, symbol: String) {
        status.title = message
        item.button?.toolTip = message
        item.button?.image = NSImage(systemSymbolName: symbol, accessibilityDescription: "Voice Lab")
    }

    private func disconnected() {
        indicator.dismissIndicator()
        commands = nil
        child = nil
        openItem.isEnabled = true
        openItem.title = "Reconnect Voice Lab"
        show("Voice Lab disconnected", symbol: "exclamationmark.triangle")
        if quitting { NSApp.reply(toApplicationShouldTerminate: true) }
    }

    private func connect() {
        openItem.isEnabled = false
        show("Connecting to Voice Lab…", symbol: "ellipsis.circle")
        pending = ""
        let process = Process()
        let input = Pipe()
        let output = Pipe()
        let support = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Realtime Voice/Lab")
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [support.appendingPathComponent("Open Voice Lab.command").path]
        var env = ProcessInfo.processInfo.environment.filter {
            ["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "SSH_AUTH_SOCK"].contains($0.key)
        }
        env["RT_LAB_LAUNCHER"] = "menu"
        env["RT_LAB_INDICATOR"] = "2"
        process.environment = env
        process.currentDirectoryURL = support
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            Task { @MainActor in
                guard let self, self.child === process, !self.quitting else { return }
                self.pending += String(decoding: data, as: UTF8.self)
                while let end = self.pending.firstIndex(of: "\n") {
                    let line = self.pending[..<end]
                    self.pending.removeSubrange(...end)
                    if line.hasPrefix("READY "), let port = UInt16(line.dropFirst(6)) {
                        self.show("Voice Lab connected · \(port)", symbol: "waveform")
                        self.openItem.title = "Reopen Voice Lab"
                        self.openItem.isEnabled = true
                    } else if line.hasPrefix("MARK ") {
                        let fields = line.split(separator: " ", maxSplits: 2)
                        guard fields.count == 3, fields[1].utf8.count == 16,
                              fields[1].utf8.allSatisfy({ (48...57).contains($0) }) else { continue }
                        let result = self.indicator.mark(fields[2])
                        try? self.commands?.write(contentsOf: Data("M\(fields[1])\(result)".utf8))
                    } else if line.hasPrefix("POINTER ") {
                        self.indicator.accept(line.dropFirst(8))
                    }
                }
            }
        }
        process.terminationHandler = { [weak self] finished in
            output.fileHandleForReading.readabilityHandler = nil
            Task { @MainActor in
                if self?.child === finished { self?.disconnected() }
            }
        }
        do {
            try process.run()
            child = process
            commands = input.fileHandleForWriting
        } catch {
            output.fileHandleForReading.readabilityHandler = nil
            disconnected()
        }
    }

    @objc private func openLab() {
        guard !quitting, openItem.isEnabled else { return }
        guard let commands else { connect(); return }
        openItem.isEnabled = false
        do { try commands.write(contentsOf: Data("R".utf8)) }
        catch { try? commands.close() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        openLab()
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let child, child.isRunning else { return .terminateNow }
        quitting = true
        indicator.dismissIndicator()
        openItem.isEnabled = false
        show("Disconnecting Voice Lab…", symbol: "ellipsis.circle")
        try? commands?.close()
        return .terminateLater
    }
}
