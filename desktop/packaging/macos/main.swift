import AppKit
import ApplicationServices
import WebKit

final class Desktop: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, NSWindowDelegate {
    private let test = CommandLine.arguments.contains("--smoke-test")
    private let state = NSTextField(labelWithString: "Starting preview…")
    private let area = NSView()
    private var window: NSWindow!
    private var web: WKWebView?
    private var service: Process?
    private var input: Pipe?
    private var session: Session?
    private var shortcut = false
    private var apiKey: String?
    private var localModel: String?
    private weak var modelField: NSTextField?
    private var live = false
    private var generation = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        installMenus()
        if !test {
            shortcut = registerPanic({
                DispatchQueue.main.async { (NSApp.delegate as? Desktop)?.stop() }
            }) != 0
        }
        let root = NSView()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1080, height: 830),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.minSize = NSSize(width: 620, height: 750)
        window.title = "Realtime Desktop"
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.delegate = self
        window.contentView = root
        let setup = NSButton(title: "Session settings…", target: self, action: #selector(settings))
        let stop = NSButton(title: shortcut ? "Stop  ⌃⌘." : "Stop", target: self, action: #selector(self.stop))
        stop.contentTintColor = .systemRed
        let restart = NSButton(title: "Restart preview", target: self, action: #selector(preview))
        state.lineBreakMode = .byTruncatingTail
        state.font = NSFont.systemFont(ofSize: 12)
        state.textColor = .secondaryLabelColor
        state.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let bar = NSStackView(views: [setup, restart, state, stop])
        bar.orientation = .horizontal
        bar.spacing = 10
        for view in [area, bar] {
            view.translatesAutoresizingMaskIntoConstraints = false
            root.addSubview(view)
        }
        NSLayoutConstraint.activate([
            bar.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            bar.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            bar.topAnchor.constraint(equalTo: root.topAnchor, constant: 8),
            area.topAnchor.constraint(equalTo: bar.bottomAnchor, constant: 8),
            area.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            area.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            area.bottomAnchor.constraint(equalTo: root.bottomAnchor)
        ])
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        if !test && Bundle.main.object(forInfoDictionaryKey: "RTLocalASR") as? Bool == true {
            localModel = ProcessInfo.processInfo.environment["RT_WHISPER_MODEL"]
        }
        preview()
        if test {
            DispatchQueue.main.asyncAfter(deadline: .now() + 35) { self.exitTest(false) }
        }
    }

    private func installMenus() {
        let main = NSMenu()
        let appMenu = NSMenu()
        let appItem = NSMenuItem()
        main.addItem(appItem)
        main.setSubmenu(appMenu, for: appItem)
        appMenu.addItem(withTitle: "Session settings…", action: #selector(settings), keyEquivalent: ",").target = self
        appMenu.addItem(withTitle: "Accessibility settings…", action: #selector(accessibilitySettings), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "Microphone settings…", action: #selector(microphoneSettings), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "Remove saved API key", action: #selector(forgetKey), keyEquivalent: "").target = self
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Realtime Desktop", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = NSMenu(title: "Edit")
        let editItem = NSMenuItem()
        main.addItem(editItem)
        main.setSubmenu(edit, for: editItem)
        for (name, selector, key) in [("Undo","undo:","z"), ("Cut","cut:","x"), ("Copy","copy:","c"),
                                      ("Paste","paste:","v"), ("Select All","selectAll:","a")] {
            edit.addItem(withTitle: name, action: NSSelectorFromString(selector), keyEquivalent: key)
        }
        NSApp.mainMenu = main
    }

    @objc private func accessibilitySettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!)
    }

    @objc private func microphoneSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }

    @objc private func chooseModel() {
        let panel = NSOpenPanel()
        panel.prompt = "Use model"
        panel.message = "Select a trusted GGML Whisper model for local speech recognition."
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            modelField?.stringValue = url.path
        }
    }

    private func alert(_ title: String, _ body: String) {
        let dialog = NSAlert()
        dialog.messageText = title
        dialog.informativeText = body
        dialog.runModal()
    }

    @objc private func forgetKey() {
        do {
            try Credentials.write(nil)
            apiKey = nil
            preview()
        } catch { alert("Couldn’t remove the key", error.localizedDescription) }
    }

    @objc private func settings() {
        stop()
        let dialog = NSAlert()
        dialog.messageText = "Session settings"
        dialog.informativeText = "Applying changes restarts the session. Live control lets the agent open and move windows during speech. Some actions require additional review."
        let api = NSButton(checkboxWithTitle: "Use OpenAI for planning and AI voice", target: nil, action: nil)
        api.state = apiKey == nil ? .off : .on
        let key = NSSecureTextField()
        key.placeholderString = "OpenAI API key, or leave blank to use saved key"
        let save = NSButton(checkboxWithTitle: "Store the new key in this Mac’s Keychain", target: nil, action: nil)
        let host = NSButton(checkboxWithTitle: "Enable live desktop control for this session", target: nil, action: nil)
        host.state = live ? .on : .off
        let model = NSTextField(string: localModel ?? "")
        model.placeholderString = "Optional absolute path to a local Whisper GGML model"
        modelField = model
        let local = Bundle.main.object(forInfoDictionaryKey: "RTLocalASR") as? Bool == true
        var disclosure = "OpenAI can receive text, app context and worker requests. Without a local recognizer, enabling OpenAI also sends microphone audio. API usage can cost money."
        if ProcessInfo.processInfo.environment["RT_CHAT_BASE_URL"] != nil {
            disclosure += " A custom planner is enabled in this app’s launch environment even with OpenAI off."
        }
        let explanation = NSTextField(wrappingLabelWithString: disclosure)
        explanation.preferredMaxLayoutWidth = 385
        explanation.font = .systemFont(ofSize: 12)
        let form = NSStackView()
        form.orientation = .vertical
        form.alignment = .leading
        form.spacing = 10
        var fields: [NSView] = [host, api, key, save]
        if local {
            fields.append(NSButton(title: "Choose local speech model…", target: self, action: #selector(chooseModel)))
            fields.append(model)
        }
        fields.append(explanation)
        for view in fields {
            form.addArrangedSubview(view)
            view.widthAnchor.constraint(equalToConstant: 385).isActive = true
        }
        form.frame = NSRect(origin: .zero, size: form.fittingSize)
        dialog.accessoryView = form
        dialog.addButton(withTitle: "Apply and restart")
        dialog.addButton(withTitle: "Cancel")
        guard dialog.runModal() == .alertFirstButtonReturn else { return }
        if host.state == .on && !AXIsProcessTrusted() {
            alert("Allow Accessibility access", "Enable Realtime Desktop in Privacy & Security → Accessibility. Reopen session settings to start live control.")
            accessibilitySettings()
            return
        }
        let path = model.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if !path.isEmpty && (!path.hasPrefix("/") || !FileManager.default.isReadableFile(atPath: path)) {
            alert("Model file unavailable", "Use an absolute path to a readable Whisper model.")
            return
        }
        do {
            let entered = key.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            var newKey: String?
            if api.state == .on {
                if !entered.isEmpty { newKey = entered }
                else if let current = apiKey { newKey = current }
                else { newKey = try Credentials.read() ?? ProcessInfo.processInfo.environment["OPENAI_API_KEY"] }
                guard let value = newKey, !value.isEmpty else {
                    alert("API key required", "Enter a key or disable OpenAI.")
                    return
                }
                if save.state == .on { try Credentials.write(value) }
            }
            apiKey = newKey
        } catch {
            alert("Keychain unavailable", error.localizedDescription)
            return
        }
        live = host.state == .on
        localModel = path.isEmpty ? nil : path
        start()
    }

    @objc private func preview() {
        live = false
        start()
    }

    private func start() {
        let previous = service
        shutDown()
        let id = generation
        state.stringValue = "Starting " + (live ? "live control…" : "preview…")
        state.toolTip = nil
        // Let the old process release its task-store lock before relaunching.
        if let previous, previous.isRunning {
            DispatchQueue.global(qos: .userInitiated).async {
                previous.waitUntilExit()
                DispatchQueue.main.async {
                    if id == self.generation { self.launch(id) }
                }
            }
        } else { launch(id) }
    }

    private func launch(_ id: Int) {
        let executable = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/realtime-desktop")
        let child = Process()
        let out = Pipe()
        let control = Pipe()
        child.executableURL = executable
        child.arguments = ["--launcher"] + (live ? ["--live"] : []) + (apiKey == nil ? [] : ["--api"])
        let source = ProcessInfo.processInfo.environment
        var allowed = Set(["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH", "SHELL", "LC_ALL"])
        if !test {
            allowed.formUnion(["RT_CHAT_BASE_URL", "RT_CHAT_MODEL", "RT_CHAT_API_KEY", "RT_ASR_MODEL",
                               "RT_VOICE_MODEL", "RT_PIPER_PYTHON", "RT_PIPER_MODEL", "RT_WORKER_BASE_URL",
                               "RT_WORKER_API_KEY", "RT_WORKER_MODEL", "RT_WARM_PLANNER"])
        }
        var environment = source.filter { allowed.contains($0.key) }
        environment["OPENAI_API_KEY"] = apiKey
        environment["RT_WHISPER_MODEL"] = localModel
        child.environment = environment
        child.standardOutput = out
        child.standardInput = control
        child.standardError = FileHandle.nullDevice
        child.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self, id == self.generation else { return }
                self.failed("Server stopped. Check model paths and credentials, then restart preview.")
            }
        }
        do {
            try child.run()
        } catch {
            failed("Couldn’t launch the bundled desktop server. Reinstall the app.")
            return
        }
        service = child
        input = control
        DispatchQueue.global(qos: .userInitiated).async {
            let handle = out.fileHandleForReading
            var data = Data()
            while data.count <= 200 {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                data.append(chunk)
                if data.contains(10) { break }
            }
            let line = String(decoding: data.prefix(while: { $0 != 10 }), as: UTF8.self)
            DispatchQueue.main.async {
                guard id == self.generation else { return }
                guard let link = Session(line) else {
                    self.failed("No valid session link. Check your session settings and restart preview.")
                    return
                }
                self.present(link)
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) {
            if id == self.generation && self.session == nil {
                self.failed("Server startup timed out. Check the model file and restart preview.")
            }
        }
    }

    private func present(_ link: Session) {
        session = link
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.mediaTypesRequiringUserActionForPlayback = []
        let view = WKWebView(frame: area.bounds, configuration: config)
        view.autoresizingMask = [.width, .height]
        view.navigationDelegate = self
        view.uiDelegate = self
        view.allowsBackForwardNavigationGestures = false
        area.addSubview(view)
        web = view
        view.load(URLRequest(url: link.url, cachePolicy: .reloadIgnoringLocalCacheData))
        state.stringValue = shortcut ? "Global stop enabled" : "Global shortcut unavailable. Use Stop here."
    }

    @objc private func stop() {
        guard let link = session else { return }
        let id = generation
        web?.evaluateJavaScript("document.getElementById('stop')?.click()")
        var req = URLRequest(url: URL(string: link.root + "stop")!)
        req.httpMethod = "POST"
        req.timeoutInterval = 1.5
        req.setValue("Bearer " + link.token, forHTTPHeaderField: "Authorization")
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        let transport = URLSession(configuration: config)
        transport.dataTask(with: req) { _, response, _ in
            let ok = (response as? HTTPURLResponse).map { (200...299).contains($0.statusCode) } ?? false
            DispatchQueue.main.async {
                guard id == self.generation else { return }
                if self.test { self.exitTest(ok) }
                if !ok { self.failed("Stop was not acknowledged. The server was closed.") }
            }
        }.resume()
        transport.finishTasksAndInvalidate()
    }

    private func shutDown() {
        generation += 1
        session = nil
        web?.navigationDelegate = nil
        web?.uiDelegate = nil
        web?.stopLoading()
        web?.removeFromSuperview()
        web = nil
        try? input?.fileHandleForWriting.close()
        input = nil
        if let child = service, child.isRunning {
            child.terminate()
        }
        service = nil
    }

    private func failed(_ message: String) {
        if test { exitTest(false) }
        shutDown()
        state.stringValue = message
        state.toolTip = message
    }

    private func exitTest(_ passed: Bool) -> Never {
        shutDown()
        print(passed ? "Native preview and authenticated stop passed" : "Native preview smoke test failed")
        exit(passed ? 0 : 1)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let safe = action.targetFrame?.isMainFrame == true && session?.allows(action.request.url) == true
        decisionHandler(safe ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        let valid = type == .microphone && frame.isMainFrame && origin.protocol == "http" &&
            origin.host == "127.0.0.1" && origin.port == session?.port
        decisionHandler(valid ? .prompt : .deny)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        failed("The control panel stopped. Restart preview to reconnect.")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        failed("Unable to reach the private controller. Restart preview.")
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard test else { return }
        let check = """
        for (let i=0; i<100; i++) {
          if (document.querySelector('#connection.online')) {
            return document.querySelector('#mode').textContent === "Preview only" &&
              document.querySelector('#status').textContent === "Keyboard mode" && !location.hash;
          }
          await new Promise(resolve => setTimeout(resolve, 100));
        }
        return false;
        """
        webView.callAsyncJavaScript(check, arguments: [:], in: nil, in: .page) { result in
            guard case .success(let ready) = result, ready as? Bool == true else { self.exitTest(false) }
            self.stop()
        }
    }

    func windowWillClose(_ notification: Notification) { shutDown() }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { shutDown() }
}

let application = NSApplication.shared
let desktop = Desktop()
application.setActivationPolicy(.regular)
application.delegate = desktop
application.run()
