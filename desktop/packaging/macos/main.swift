import AppKit
import ApplicationServices
import AVFoundation
import WebKit

@MainActor
final class Desktop: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, NSWindowDelegate {
    private let helperConfig = HelperConfiguration(
        environment: ProcessInfo.processInfo.environment,
        smokeTest: CommandLine.arguments.contains("--smoke-test"),
        supportsWhisper: Bundle.main.object(forInfoDictionaryKey: "RTLocalASR") as? Bool == true
    )
    private var test: Bool { helperConfig.smokeTest }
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
    private let lifetime = ChildLifetime()
    private let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/realtime-desktop")
    private var exiting = false
    private var helperTrusted: Bool?
    private var startupIssue: StartupIssue = .unknown
    private var lastFailure: String?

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
        let check = NSButton(title: "Check setup…", target: self, action: #selector(diagnostics))
        state.lineBreakMode = .byTruncatingTail
        state.font = NSFont.systemFont(ofSize: 12)
        state.textColor = .secondaryLabelColor
        state.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        state.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let bar = NSStackView(views: [setup, restart, state, check, stop])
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
        localModel = helperConfig.supportsWhisper ? helperConfig.initialWhisper : nil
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
        appMenu.addItem(withTitle: "Check setup…", action: #selector(diagnostics), keyEquivalent: "").target = self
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

    @objc private func diagnostics() {
        let permission: String
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: permission = "Allowed by macOS"
        case .denied: permission = "Denied. Open Microphone settings."
        case .restricted: permission = "Restricted by system policy"
        case .notDetermined: permission = "Choose Start mic to request access."
        @unknown default: permission = "Unknown"
        }
        let env = ProcessInfo.processInfo.environment
        let appAccess = AXIsProcessTrusted() ? "Allowed" : "Required for live control"
        let childAccess = helperTrusted.map { $0 ? "Passed" : "Failed. Reopen the installed app after granting access." }
            ?? "Checked when enabling live control"
        let speech = localModel != nil ? "Local Whisper" : (apiKey != nil ? "OpenAI" : "Off")
        let planner: String
        let workers: String
        if helperConfig.managedModels {
            planner = helperConfig.issue == nil ? "Local GGUF" : "Check local model settings"
            workers = helperConfig.issue == nil ? "Separate local GGUF server" : "Unavailable"
        } else {
            planner = env["RT_CHAT_BASE_URL"] != nil ? "Custom endpoint" : (apiKey != nil ? "OpenAI" : "Local commands")
            workers = apiKey == nil && env["RT_CHAT_BASE_URL"] == nil ? "Off" :
                (env["RT_WORKER_BASE_URL"] != nil ? "Separate endpoint" : "Same endpoint as planner")
        }
        let voice = env["RT_PIPER_MODEL"] != nil ? "Local Piper" : (apiKey != nil ? "OpenAI" : "Off")
        let server = session == nil ? "Not connected" : (live ? "Live control" : "Preview only")
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "Unknown"
        var rows = [
            "App version     " + version,
            "Desktop server     " + server,
            "Global stop     " + (shortcut ? "Control + Command + period" : "Unavailable. Use the toolbar."),
            "Accessibility     " + appAccess,
            "Helper access     " + childAccess,
            "Microphone     " + permission,
            "Speech recognition     " + speech,
            "Planner     " + planner,
            "Background tasks     " + workers,
            "Voice replies     " + voice
        ]
        if let issue = lastFailure { rows.append("\n" + issue) }
        let report = NSTextField(wrappingLabelWithString: rows.joined(separator: "\n"))
        report.preferredMaxLayoutWidth = 390
        report.isSelectable = true
        report.frame = NSRect(origin: .zero, size: report.fittingSize)
        let dialog = NSAlert()
        dialog.messageText = "Check setup"
        dialog.informativeText = "Use Session settings to choose speech or live control. This local summary excludes keys, session links, paths and conversation content. Select text to copy it."
        dialog.accessoryView = report
        dialog.addButton(withTitle: "Done")
        dialog.addButton(withTitle: "Accessibility…")
        dialog.addButton(withTitle: "Microphone…")
        switch dialog.runModal() {
        case .alertSecondButtonReturn: accessibilitySettings()
        case .alertThirdButtonReturn: microphoneSettings()
        default: break
        }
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
        guard !test else { return }
        stop()
        let dialog = NSAlert()
        dialog.messageText = "Session settings"
        dialog.informativeText = "Applying changes restarts the session. Live control lets the agent open and move windows during speech. Some actions require additional review."
        let apiTitle = helperConfig.managedModels ? "Use OpenAI for speech" : "Use OpenAI for planning and AI voice"
        let api = NSButton(checkboxWithTitle: apiTitle, target: nil, action: nil)
        api.state = apiKey == nil ? .off : .on
        let key = NSSecureTextField()
        key.placeholderString = "OpenAI API key, or leave blank to use saved key"
        let save = NSButton(checkboxWithTitle: "Store the new key in this Mac’s Keychain", target: nil, action: nil)
        let host = NSButton(checkboxWithTitle: "Enable live desktop control for this session", target: nil, action: nil)
        host.state = live ? .on : .off
        let model = NSTextField(string: localModel ?? "")
        model.placeholderString = "Optional absolute path to a local Whisper GGML model"
        modelField = model
        let local = helperConfig.supportsWhisper
        var disclosure: String
        if helperConfig.managedModels {
            disclosure = "Planning and background tasks use separate local GGUF servers. Use only trusted server and model files. With OpenAI on, microphone audio goes to OpenAI unless you use local Whisper. Voice replies send text to OpenAI unless you use local Piper. API charges may apply."
        } else {
            disclosure = "OpenAI can receive text, app context and worker requests. Without a local recognizer, enabling OpenAI also sends microphone audio. API usage can cost money."
            if ProcessInfo.processInfo.environment["RT_CHAT_BASE_URL"] != nil {
                disclosure += " A custom planner is enabled in this app’s launch environment even with OpenAI off."
            }
            if ProcessInfo.processInfo.environment["RT_WORKER_BASE_URL"] != nil {
                disclosure += " Background task text goes to a separate worker endpoint."
            }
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
                if save.state == .on && !entered.isEmpty { try Credentials.write(entered) }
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
        guard !exiting else { return }
        shutDown()
        let id = generation
        state.stringValue = "Starting " + (live ? "live control…" : "preview…")
        state.toolTip = nil
        lastFailure = nil
        startupIssue = .unknown
        // Never fall back to a remote planner on a partial local configuration.
        if let issue = helperConfig.issue {
            failed(issue)
            return
        }
        // Even rapid restarts wait for the old task-store owner to exit.
        lifetime.retiring.notify(queue: .main) {
            guard id == self.generation else { return }
            if self.live { self.checkHost(id) }
            else { self.launch(id) }
        }
    }

    // The process sending Accessibility messages can have a different
    // permission decision than the AppKit launcher. Probe the signed helper
    // without keys or model configuration and without manipulating windows.
    private func checkHost(_ id: Int) {
        helperTrusted = nil
        let check = Process()
        check.executableURL = helper
        check.arguments = ["--check-host"]
        check.environment = [:]
        check.standardInput = FileHandle.nullDevice
        check.standardOutput = FileHandle.nullDevice
        check.standardError = FileHandle.nullDevice
        state.stringValue = "Checking desktop access…"
        check.terminationHandler = { [weak self] child in
            let allowed = child.terminationReason == .exit && child.terminationStatus == 0
            DispatchQueue.main.async {
                guard let self, id == self.generation else { return }
                self.service = nil
                self.helperTrusted = allowed
                if !allowed {
                    self.live = false
                    self.lastFailure = "The helper couldn’t access this desktop. Check Accessibility and reopen the installed app."
                }
                self.launch(id)
            }
        }
        do { try check.run() }
        catch {
            failed("Couldn’t run the bundled permission check. Reinstall the app.")
            return
        }
        service = check
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) {
            if self.service === check && self.generation == id {
                self.failed("Desktop access check timed out. Restart preview and check setup.")
            }
        }
    }

    private func launch(_ id: Int) {
        guard let launch = helperConfig.launch(live: live, apiKey: apiKey, whisper: localModel) else {
            failed(helperConfig.issue ?? StartupIssue.managed.rawValue)
            return
        }
        let child = Process()
        let out = Pipe()
        let control = Pipe()
        let errors = Pipe()
        let diagnostics = DispatchGroup()
        child.executableURL = helper
        child.arguments = launch.arguments
        child.environment = launch.environment
        child.standardOutput = out
        child.standardInput = control
        child.standardError = errors
        diagnostics.enter()
        child.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self, id == self.generation else { return }
                diagnostics.notify(queue: .main) {
                    if id == self.generation { self.failed(self.startupIssue.rawValue) }
                }
            }
        }
        do {
            try child.run()
        } catch {
            diagnostics.leave()
            failed("Couldn’t launch the bundled desktop server. Reinstall the app.")
            return
        }
        service = child
        input = control
        DispatchQueue.global(qos: .utility).async {
            let issue = StartupIssue.drain(errors.fileHandleForReading)
            DispatchQueue.main.async {
                if id == self.generation { self.startupIssue = issue }
                diagnostics.leave()
            }
        }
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
            // With no stdout, let the termination handler report the cause.
            if line.isEmpty { return }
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
        if lastFailure != nil {
            state.stringValue = "Live access failed. Preview only. Check setup."
        } else if !shortcut {
            state.stringValue = "Global shortcut unavailable. Use Stop here."
        } else if !live && apiKey == nil && localModel == nil {
            state.stringValue = "Choose Session settings to enable voice."
        } else {
            state.stringValue = "Global stop enabled"
        }
        state.toolTip = lastFailure ?? state.stringValue
    }

    @objc private func stop() {
        guard let link = session else { return }
        guard service?.isRunning == true else {
            failed("The desktop server is no longer running. Restart preview.")
            return
        }
        let id = generation
        // The helper issues one ordered Stop to the panel and returns 204
        // after acknowledgement. A second JS click could cancel a fresh turn.
        var req = URLRequest(url: link.stopURL)
        req.httpMethod = "POST"
        req.timeoutInterval = 1.5
        req.setValue("Bearer " + link.token, forHTTPHeaderField: "Authorization")
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        let transport = URLSession(configuration: config)
        transport.dataTask(with: req) { _, response, error in
            let ok = error == nil && (response as? HTTPURLResponse).map {
                link.acknowledgesStop(status: $0.statusCode, at: $0.url)
            } == true
            DispatchQueue.main.async {
                guard id == self.generation else { return }
                if self.test { return self.exitTest(ok) }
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
        if let child = service { lifetime.finish(child, input: input) }
        input = nil
        service = nil
    }

    private func failed(_ message: String) {
        if test { return exitTest(false) }
        shutDown()
        lastFailure = message
        state.stringValue = message
        state.toolTip = message
    }

    private func exitTest(_ passed: Bool) {
        guard !exiting else { return }
        exiting = true
        let child = service
        shutDown()
        lifetime.retiring.notify(queue: .main) {
            let ok = passed && child?.terminationReason == .exit && child?.terminationStatus == 0
            print(ok ? "Native preview, silent AudioWorklet, authenticated stop and graceful shutdown passed" : "Native preview smoke test failed")
            exit(ok ? 0 : 1)
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
        let safe = webView === web && action.targetFrame?.isMainFrame == true && session?.allows(action.request.url) == true
        decisionHandler(safe ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping @MainActor (WKPermissionDecision) -> Void) {
        let valid = !test && webView === web && type == .microphone && frame.isMainFrame && origin.protocol == "http" &&
            origin.host == "127.0.0.1" && origin.port == session?.port
        decisionHandler(valid ? .prompt : .deny)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        guard webView === web else { return }
        failed("The control panel stopped. Restart preview to reconnect.")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        guard webView === web else { return }
        failed("Unable to reach the private controller. Restart preview.")
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        guard webView === web else { return }
        failed("The control panel failed to load. Restart preview.")
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard test, webView === web else { return }
        // Both gates are optional Objective-C delegate methods. A signature
        // mismatch can silently select WebKit's permissive defaults.
        guard responds(to: NSSelectorFromString("webView:decidePolicyForNavigationAction:decisionHandler:")),
              responds(to: NSSelectorFromString("webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:"))
        else { return exitTest(false) }
        let check = """
        for (let i=0; i<100; i++) {
          if (document.querySelector('#connection.online')) break;
          await new Promise(resolve => setTimeout(resolve, 100));
        }
        if (!document.querySelector('#connection.online') || location.hash ||
            document.querySelector('#mode').textContent !== "Preview only" ||
            document.querySelector('#model').textContent !== "Local commands" ||
            document.querySelector('#inference').textContent.trim() ||
            !document.querySelector('#task-toggle').hidden ||
            !document.querySelector('#speaker').disabled ||
            document.querySelector('#status').textContent !== "Keyboard mode") return false;

        // Exercise the shipped capture processor on this page's origin and CSP.
        // The graph has no microphone, output channels or playback destination.
        const ctx = new AudioContext({ latencyHint: "interactive" });
        let source, node, timer, ended = false;
        async function probe() {
          if (!ctx.audioWorklet || typeof AudioWorkletNode !== "function") return false;
          await ctx.resume();
          if (ended || ctx.state !== "running") return false;
          await ctx.audioWorklet.addModule("/mic.js");
          if (ended || ctx.state !== "running") return false;
          source = ctx.createConstantSource();
          source.offset.value = 0;
          node = new AudioWorkletNode(ctx, "pcm-input", {
            channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0
          });
          return new Promise(resolve => {
            let packets = 0;
            node.onprocessorerror = node.port.onmessageerror = () => resolve(false);
            node.port.onmessage = ({ data }) => {
              // The processor permits twelve unacknowledged packets. Acknowledge
              // the first two, then require exactly twelve more before overrun.
              if (data?.overrun) return resolve(packets === 14);
              if (packets >= 14 || data?.seq !== packets + 1 || data.rms !== 0 ||
                  !Number.isFinite(data.time) || !(data.pcm instanceof ArrayBuffer) ||
                  data.pcm.byteLength !== 960 || new Uint8Array(data.pcm).some(n => n !== 0)) {
                return resolve(false);
              }
              if (++packets <= 2) node.port.postMessage(data.seq);
            };
            source.connect(node);
            source.start();
          });
        }
        try {
          const timeout = new Promise(resolve => { timer = setTimeout(() => resolve(false), 5000); });
          return await Promise.race([probe(), timeout]);
        } finally {
          ended = true;
          clearTimeout(timer);
          if (source) {
            try { source.stop(); } catch {}
            source.disconnect();
          }
          if (node) {
            node.port.onmessage = node.port.onmessageerror = node.onprocessorerror = null;
            node.port.close();
            node.disconnect();
          }
          await ctx.close();
        }
        """
        webView.callAsyncJavaScript(check, arguments: [:], in: nil, in: .page) { result in
            guard case .success(let ready) = result, ready as? Bool == true else { return self.exitTest(false) }
            self.stop()
        }
    }

    func windowWillClose(_ notification: Notification) { shutDown() }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if !exiting {
            exiting = true
            shutDown()
            lifetime.retiring.notify(queue: .main) { sender.reply(toApplicationShouldTerminate: true) }
        }
        return .terminateLater
    }
    func applicationWillTerminate(_ notification: Notification) { shutDown() }
}

@main
struct DesktopApplication {
    @MainActor static func main() {
        let application = NSApplication.shared
        let desktop = Desktop()
        _ = application.setActivationPolicy(.regular)
        application.delegate = desktop
        withExtendedLifetime(desktop) { application.run() }
    }
}
