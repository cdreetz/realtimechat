import AppKit

/// Own one connection for as long as the Voice Lab menu is present.
/// Launch credentials pass directly from the connector to the browser.
@main @MainActor
final class VoiceLabLauncher: NSObject, NSApplicationDelegate {
    static func main() {
#if VOICE_MLX
        if CommandLine.arguments.dropFirst().first == "--open-mlx" {
            // Supply the current shell's API configuration to this launch only.
            // Never put it in a command line, preference, URL or bundle.
            guard let key = ProcessInfo.processInfo.environment["OPENAI_API_KEY_RT"],
                  !key.isEmpty else { exit(1) }
            let config = NSWorkspace.OpenConfiguration()
            config.environment = ["OPENAI_API_KEY_RT": key]
            NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: config) {
                _, error in exit(error == nil ? 0 : 1)
            }
            RunLoop.main.run()
            return
        }
#endif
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
#if VOICE_MLX
    private var apiKey = ProcessInfo.processInfo.environment["OPENAI_API_KEY_RT"] ?? ""
#endif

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
#if VOICE_MLX
        if apiKey.isEmpty {
            let ask = NSAlert()
            ask.messageText = "Voice Lab MLX"
            ask.informativeText = "Enter an OpenAI API key for chat. It stays in memory until you quit. Speech runs on this Mac."
            let field = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
            ask.accessoryView = field
            ask.window.initialFirstResponder = field
            ask.addButton(withTitle: "Open")
            ask.addButton(withTitle: "Cancel")
            guard ask.runModal() == .alertFirstButtonReturn, !field.stringValue.isEmpty else {
                NSApp.terminate(nil)
                return
            }
            apiKey = field.stringValue
        }
        show("Warming up MLX on this Mac…", symbol: "cpu")
        let support = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Realtime Voice/MLX")
        process.executableURL = support.appendingPathComponent("python/bin/python")
        process.arguments = ["-I", "-B", "-u", "lab/mlx/client.py"]
#else
        let support = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Realtime Voice/Lab")
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [support.appendingPathComponent("Open Voice Lab.command").path]
#endif
        var env = ProcessInfo.processInfo.environment.filter {
            ["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "SSH_AUTH_SOCK"].contains($0.key)
        }
        env["RT_LAB_LAUNCHER"] = "menu"
        env["RT_LAB_INDICATOR"] = "2"
#if VOICE_MLX
        env["OPENAI_API_KEY_RT"] = apiKey
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
#endif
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
#if VOICE_MLX
                        self.show("Voice Lab MLX · \(port)", symbol: "cpu")
                        self.openItem.title = "Reopen Voice Lab MLX"
#else
                        self.show("Voice Lab connected · \(port)", symbol: "waveform")
                        self.openItem.title = "Reopen Voice Lab"
#endif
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
