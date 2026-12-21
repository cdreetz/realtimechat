import AppKit
import ApplicationServices
import AVFoundation
import CryptoKit
import Security
import WebKit

/// Verify the copy shown in the dialog or checked by the setup shortcut.
/// Multiple development builds can have the same name and bundle ID.
private func verifiedAccessApp(_ app: URL) -> Bool {
    let flags = SecCSFlags(rawValue: 0)
    let offline = SecCSFlags(rawValue: 1 << 29) // kSecCSNoNetworkAccess
    let expected = app.appendingPathComponent("Contents/MacOS/RealtimeDesktop")
    var actual = [CChar](repeating: 0, count: 4096)
    var code: SecCode?
    var requirement: SecRequirement?
    var disk: SecStaticCode?
    var image: SecStaticCode?
    func digest(_ code: SecStaticCode) -> Data? {
        var info: CFDictionary?
        guard SecCodeCopySigningInformation(code, flags, &info) == errSecSuccess,
              let fields = info as? [String: Any] else { return nil }
        return fields[kSecCodeInfoUnique as String] as? Data
    }
    guard let path = realpath(expected.path, nil) else { return false }
    defer { free(path) }
    guard proc_pidpath(getpid(), &actual, UInt32(actual.count)) > 0,
          let executable = String(validatingUTF8: actual), executable == String(validatingUTF8: path),
          SecCodeCopySelf(flags, &code) == errSecSuccess, let code,
          SecRequirementCreateWithString(#"identifier "com.cdreetz.RealtimeDesktop""# as CFString,
                                         flags, &requirement) == errSecSuccess, let requirement,
          SecCodeCheckValidity(code, offline, requirement) == errSecSuccess,
          SecCodeCopyStaticCode(code, flags, &image) == errSecSuccess, let image,
          SecStaticCodeCreateWithPath(app as CFURL, flags, &disk) == errSecSuccess, let disk,
          SecStaticCodeCheckValidity(disk, offline, requirement) == errSecSuccess,
          let hash = digest(image), !hash.isEmpty else { return false }
    return digest(disk) == hash
}

/// Use the same executable and environment as the live preflight. This
/// command never launches a controller, reads credentials or changes focus.
private func desktopProbe(_ helper: URL) -> Process {
    let check = Process()
    check.executableURL = helper
    check.arguments = ["--check-host"]
    check.environment = [:]
    check.standardInput = FileHandle.nullDevice
    check.standardOutput = FileHandle.nullDevice
    check.standardError = FileHandle.nullDevice
    return check
}

private func accessReport() -> Never {
    guard verifiedAccessApp(Bundle.main.bundleURL) else { exit(2) }
    let app = AXIsProcessTrusted()
    let executable = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/realtime-desktop")
    let check = desktopProbe(executable)
    let finished = DispatchSemaphore(value: 0)
    check.terminationHandler = { _ in finished.signal() }
    do { try check.run() } catch { exit(2) }
    guard finished.wait(timeout: .now() + 5) == .success else {
        if check.isRunning { check.terminate() }
        exit(2)
    }
    let passed = check.terminationReason == .exit && check.terminationStatus == 0
    let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "Unknown"
    print("Build \(build) | Accessibility \(app ? "allowed" : "needed") | Helper \(passed ? "passed" : "unavailable")")
    exit(app && passed ? 0 : 1)
}

/// Only the Test button may start a model-list request. This object has no
/// session mutators, Keychain writer, private gateway token or custom URL.
@MainActor
private final class OpenAIFields: NSObject, NSTextFieldDelegate {
    let key = NSSecureTextField()
    let button = NSButton(title: "Test OpenAI key", target: nil, action: nil)
    let status = NSTextField(labelWithString: "")
    private let active: String?
    private let current: @MainActor () -> Bool
    private var lifetime = KeyCheckLifetime()
    private var task: URLSessionTask?

    init(active: String?, current: @escaping @MainActor () -> Bool) {
        self.active = active
        self.current = current
        super.init()
        key.placeholderString = "OpenAI API key, or leave blank to reuse a key"
        key.delegate = self
        button.target = self
        button.action = #selector(test)
        button.toolTip = "Check model listing only. A blank field tries the active key, Keychain, then OPENAI_API_KEY. No key is saved."
        status.font = .systemFont(ofSize: 12)
        status.setContentHuggingPriority(.defaultLow, for: .horizontal)
        reset()
    }

    func value() throws -> String? {
        try OpenAIKey.resolve(entered: key.stringValue, active: active, saved: Credentials.read,
                              environment: { ProcessInfo.processInfo.environment["OPENAI_API_KEY"] })
    }

    func controlTextDidChange(_ notification: Notification) { reset() }

    func reset() {
        lifetime.cancel()
        task?.cancel()
        task = nil
        button.isEnabled = !lifetime.invalidated
        status.stringValue = "GET api.openai.com/v1/models"
    }

    func invalidate() {
        lifetime.invalidate()
        reset()
        key.stringValue = ""
    }

    private func finish(_ result: OpenAIKeyStatus, id: UUID) {
        guard current(), lifetime.accepts(id) else { return }
        lifetime.cancel()
        task = nil
        button.isEnabled = true
        status.stringValue = result.rawValue
    }

    @objc private func test() {
        guard current(), let id = lifetime.begin() else { return }
        button.isEnabled = false
        status.stringValue = "Checking model listing…"
        do {
            guard let selected = try value(), !selected.isEmpty else { return finish(.missing, id: id) }
            // Keychain access can prompt. Check again before sending anything.
            guard current(), lifetime.accepts(id) else { return }
            task = OpenAIKey.check(selected) { [weak self] result in
                // The authenticated Stop completion may still occupy the
                // main dispatch queue while NSAlert runs its modal loop.
                RunLoop.main.perform(inModes: [.modalPanel, .default]) { [weak self] in
                    MainActor.assumeIsolated { self?.finish(result, id: id) }
                }
            }
            if task == nil { finish(.format, id: id) }
        } catch {
            finish(.keychain, id: id)
        }
    }
}

/// Own the draft only for the lifetime of the settings dialog. Checking a
/// server neither applies this draft nor sends any audio, conversation or tools.
@MainActor
private final class RemoteFields: NSObject, NSTextFieldDelegate {
    let base: NSTextField
    let token = NSSecureTextField()
    let alias: NSTextField
    let serverTasks = NSButton(checkboxWithTitle: "Save and run background tasks on this server", target: nil, action: nil)
    let status = NSTextField(labelWithString: "")
    let button = NSButton(title: "Check server", target: nil, action: nil)
    private let current: RemoteInference?
    private var draft = RemoteTokenDraft()
    private var check: URLSessionTask?
    private var revision = 0
    private var invalidated = false

    init(current: RemoteInference?) {
        self.current = current
        base = NSTextField(string: current?.base ?? "")
        alias = NSTextField(string: current?.model ?? "")
        super.init()
        base.placeholderString = "https://gpu.example.com/v1"
        token.placeholderString = current == nil ? "Server token for this session" : "Blank reuses the token only for the original server"
        alias.placeholderString = "Chat model name"
        for field in [base, token, alias] { field.delegate = self }
        serverTasks.state = current?.serverTasks == true ? .on : .off
        serverTasks.target = self
        serverTasks.action = #selector(reset)
        button.target = self
        button.action = #selector(test)
        button.toolTip = "Send only an authenticated health check. No conversation data is sent."
        status.font = .systemFont(ofSize: 12)
        status.setContentHuggingPriority(.defaultLow, for: .horizontal)
    }

    func value() throws -> RemoteInference {
        try draft.value(base: base.stringValue, token: token.stringValue,
                        model: alias.stringValue, current: current, serverTasks: serverTasks.state == .on)
    }

    func controlTextDidChange(_ notification: Notification) {
        reset()
        guard let field = notification.object as? NSTextField else { return }
        if field === base {
            draft.addressEdited()
            serverTasks.state = .off
            token.stringValue = ""
        } else if field === token {
            draft.tokenEdited(base: base.stringValue)
        }
    }

    @objc func reset() {
        revision += 1
        draft.resetProfile()
        check?.cancel()
        check = nil
        status.stringValue = ""
        status.toolTip = nil
        button.isEnabled = !invalidated
    }

    func invalidate() {
        invalidated = true
        reset()
        token.stringValue = ""
    }

    @objc private func test() {
        guard !invalidated else { return }
        reset()
        let server: RemoteInference
        do {
            server = try value()
        } catch {
            let issue = error as? RemoteInference.Issue
            status.stringValue = issue == .token ? "Check the server token" :
                (issue == .model ? "Check the model name" : "Check the server URL")
            status.toolTip = issue?.rawValue
            return
        }
        status.stringValue = "Checking…"
        button.isEnabled = false
        let version = revision
        check = server.checkServer { [weak self] result, profile in
            DispatchQueue.main.async { [weak self] in
                guard let self, version == self.revision else { return }
                self.check = nil
                self.draft.received(profile, from: server)
                self.button.isEnabled = true
                if let vision = profile?.reviewedScreenModel {
                    self.status.stringValue = "Ready · Private vision"
                    self.status.toolTip = "\(vision) on the private GPU handles only screenshots you review and approve."
                } else {
                    self.status.stringValue = result.rawValue
                }
            }
        }
    }
}

/// Keep pointer and keyboard input out of the panel between the Stop receipt
/// and AppKit's modal loop. Leave the toolbar and global Stop available.
@MainActor
private final class SetupShield: NSView {
    override var acceptsFirstResponder: Bool { true }
    override func keyDown(with event: NSEvent) {}
    override func mouseDown(with event: NSEvent) {}
}

/// A draft only. Even a move from Preview to Launch only must go through
/// the existing Stop handshake, settings review and explicit Apply.
@MainActor
private final class ModePicker: NSObject {
    let choices = NSSegmentedControl(labels: DesktopMode.allCases.map { $0.title },
                                     trackingMode: .selectOne, target: nil, action: nil)
    let detail = NSTextField(wrappingLabelWithString: "")
    private let access: ControlAccess
    var selection: DesktopMode? { DesktopMode(rawValue: choices.selectedSegment) }

    init(mode: DesktopMode, access: ControlAccess) {
        self.access = access
        super.init()
        choices.selectedSegment = mode.rawValue
        choices.setAccessibilityLabel("Desktop mode")
        choices.target = self
        choices.action = #selector(changed)
        detail.font = .systemFont(ofSize: 12)
        detail.preferredMaxLayoutWidth = 425
        detail.widthAnchor.constraint(equalToConstant: 425).isActive = true
        // Size the alert for every choice before entering the modal loop.
        let height = DesktopMode.allCases.map { value -> CGFloat in
            detail.stringValue = value.explanation(access: access)
            return detail.fittingSize.height
        }.max() ?? 0
        detail.heightAnchor.constraint(greaterThanOrEqualToConstant: height).isActive = true
        choices.widthAnchor.constraint(equalToConstant: 425).isActive = true
        changed()
    }

    @objc private func changed() {
        detail.stringValue = selection?.explanation(access: access) ?? ""
        choices.setAccessibilityHelp(detail.stringValue)
    }
}

@MainActor
final class Desktop: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler, NSWindowDelegate {
    private var helperConfig = HelperConfiguration(
        environment: ProcessInfo.processInfo.environment,
        smokeTest: CommandLine.arguments.contains("--smoke-test"),
        supportsWhisper: Bundle.main.object(forInfoDictionaryKey: "RTLocalASR") as? Bool == true
    )
    // The synthetic speech test uses the ordinary private preview configuration.
    // Keep all UI that can request a grant or enable host control unavailable.
    private var voiceTest: Bool { CommandLine.arguments.contains("--voice-preview") }
    private var test: Bool { helperConfig.smokeTest || voiceTest }
    private var trialPCM: Data?
    private var trialReport: Data?
    private var trialFailure = "setup"
    private var bridge: FileHandle?
    private var bridgeReady = false

    private func configureTrial(_ request: BridgeRequest?) -> Bool {
        let env = request?.configuration ?? ProcessInfo.processInfo.environment
        guard Array(CommandLine.arguments.dropFirst()) == ["--voice-preview"],
              !live, !launchOnly, !helperConfig.smokeTest, helperConfig.issue == nil,
              let server = helperConfig.initialRemote,
              server.model == "qwen", !server.serverTasks,
              server.base.hasPrefix("http://127.0.0.1:"),
              server.environment["RT_REMOTE_PROFILE"] == GatewayProfile.visionSmall.rawValue,
              let key = server.environment["RT_REMOTE_API_KEY"],
              key.utf8.count == 64, key.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
              env["RT_FORECASTS"] == "0", let home = env["HOME"], home.hasPrefix("/"),
              let tasks = env["RT_STATE_DIR"], tasks == home + "/tasks",
              !FileManager.default.fileExists(atPath: tasks),
              (try? FileManager.default.destinationOfSymbolicLink(atPath: tasks)) == nil
        else { return false }
        // Accept exactly one published synthetic recording. Neither arbitrary
        // audio nor script, file or URL inputs can be supplied by a caller.
        let pcm = request?.fixture ?? FileHandle.standardInput.readData(ofLength: 208023)
        guard pcm.count == 208022, SHA256.hash(data: pcm).map({ String(format: "%02x", $0) }).joined()
            == "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12"
        else { return false }
        trialPCM = pcm
        return true
    }
    private enum SmokePhase { case first, stoppingFirst, retiring, restarting(String), stoppingSecond }
    private var smokePhase = SmokePhase.first
    private let state = NSTextField(labelWithString: "Starting preview…")
    private let stopConflict = NSTextField(labelWithString: "")
    private lazy var setup = NSButton(title: "Session settings…", target: self, action: #selector(settings))
    private var offeredSetup: PreviewSetup?
    private lazy var accessButton = NSButton(title: "Set up window access…", target: self,
                                             action: #selector(accessibilitySettings))
    private var accessGuide: AccessGuide?
    private lazy var launchButton = NSButton(title: "", target: self, action: #selector(setupFromPreview))
    private let launchNote = NSTextField(labelWithString: "")
    private lazy var launchHint: NSStackView = {
        launchButton.controlSize = .small
        accessButton.controlSize = .small
        let help = "Stop the current turn and show exactly which app to allow in System Settings."
        accessButton.toolTip = help
        accessButton.setAccessibilityHelp(help)
        launchNote.font = .systemFont(ofSize: 12)
        launchNote.lineBreakMode = .byTruncatingTail
        launchNote.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        let hint = NSStackView(views: [launchButton, accessButton, launchNote])
        hint.orientation = .horizontal
        hint.detachesHiddenViews = true
        hint.spacing = 8
        hint.isHidden = true
        return hint
    }()
    private lazy var restart = NSButton(title: "Restart preview", target: self, action: #selector(preview))
    private lazy var stopButton = NSButton(title: "Stop", target: self, action: #selector(stop))
    private lazy var workspace = test ? NotificationCenter() : NSWorkspace.shared.notificationCenter
    private var observers = [NSObjectProtocol]()
    private var cancelSettings: (() -> Void)?
    private enum SetupAction: Equatable {
        case diagnostics, settings, access, forgetKey
        case preview(PreviewSetup)
    }
    private var pendingSetup: SetupAction?
    private var shield: SetupShield?
    private var stopRequests: [UUID: URLSessionTask] = [:]
    private let area = NSView()
    private var window: NSWindow!
    private var hud: VoiceHUD!
    private var activity = VoiceActivity.idle
    private var pendingStart: VoiceStart?
    private var startID: UUID?
    private var debugOpen = false
    private var receivedActivity = false
    private var sawSpeech = false
    private var fixtureStart = false
    private var web: WKWebView?
    private var service: Process?
    private var input: Pipe?
    private var session: Session?
    private var connection: Panel.Connection = .starting
    private var shortcut = GlobalStop()
    private var remote: RemoteInference?
    private var apiKey: String?
    private var localModel: String?
    private weak var modelField: NSTextField?
    private var live = false {
        didSet { if !live { launchOnly = false } }
    }
    private var launchOnly = false
    private var lifecycle = SessionLifecycle()
    private var generation: Int { lifecycle.generation }
    private let lifetime = ChildLifetime()
    private let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/realtime-desktop")
    private var exiting = false
    private var helperTrusted: Bool?
    private var requestedScreenRecording = false
    private var accessReview = ControlReview()
    private var accessProbe: Process?
    private let controlPane = ControlAccess.settingsPane(
        macOSMajor: ProcessInfo.processInfo.operatingSystemVersion.majorVersion)
    private let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "Unknown"
    private var title: String { "Realtime Desktop · Build \(build)" }
    private var controls: ControlAccess { ControlAccess(application: AXIsProcessTrusted(), helper: helperTrusted) }
    private var startupIssue: StartupIssue = .unknown
    private var lastFailure: String?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["RT_BRIDGE_SOCKET"], let owner = env["RT_BRIDGE_PID"].flatMap(pid_t.init) else {
            return show(nil)
        }
        // Return from the AppKit launch callback before waiting for the
        // bridge. It verifies the finished instance before sending a key.
        DispatchQueue.global(qos: .userInitiated).async {
            guard let channel = BridgePeer.connect(path: path, pid: owner),
                  let data = BridgeWire.receive(channel, limit: BridgeWire.maxRequest, timeout: 12000),
                  let request = try? JSONDecoder().decode(BridgeRequest.self, from: data) else { exit(2) }
            DispatchQueue.main.async { self.acceptBridge(channel, request) }
        }
    }

    private func acceptBridge(_ channel: FileHandle, _ request: BridgeRequest) {
        guard !exiting, window == nil, bridge == nil,
              voiceTest == (request.fixture != nil) else { exit(2) }
        let basic = ProcessInfo.processInfo.environment.filter {
            ["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH", "SHELL", "LC_ALL"].contains($0.key)
        }
        let config = HelperConfiguration(
            environment: basic.merging(request.configuration) { _, provided in provided },
            smokeTest: false,
            supportsWhisper: Bundle.main.object(forInfoDictionaryKey: "RTLocalASR") as? Bool == true)
        guard config.issue == nil, let remote = config.initialRemote,
              remote.base.hasPrefix("http://127.0.0.1:"),
              remote.environment == request.configuration.filter({ $0.key.hasPrefix("RT_REMOTE_") }),
              let launch = config.launch(live: false, launchOnly: false, apiKey: nil, whisper: nil, remote: remote),
              launch.panel.remote, launch.panel.voice, !launch.panel.live, !launch.panel.launchOnly,
              launch.arguments == ["--launcher"] else { exit(2) }
        bridge = channel
        helperConfig = config
        if CommandLine.arguments.contains("--bridge-probe") {
            // Silent configuration validation. No WebKit or helper process.
            guard BridgeWire.send(channel, BridgeWire.ready) else { exit(2) }
            return
        }
        show(request)
    }

    private func show(_ request: BridgeRequest?) {
        if voiceTest {
            guard configureTrial(request) else { return exitTest(false) }
        } else {
            installMenus()
        }
        let root = NSView()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 860, height: 644),
                          styleMask: [.titled, .closable, .resizable],
                          backing: .buffered, defer: false)
        window.minSize = NSSize(width: 620, height: 490)
        window.title = title
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.delegate = self
        window.contentView = root
        stopButton.contentTintColor = .systemRed
        let check = NSButton(title: "Check setup…", target: self, action: #selector(diagnostics))
        state.lineBreakMode = .byTruncatingTail
        state.font = NSFont.systemFont(ofSize: 12)
        state.textColor = .secondaryLabelColor
        state.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        state.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let bar = NSStackView(views: [setup, restart, state, check, stopButton])
        bar.orientation = .horizontal
        bar.spacing = 10
        // Keep a shortcut conflict readable even at the 620 pt minimum width.
        // The status between the toolbar buttons can shrink to a few words.
        stopConflict.font = .systemFont(ofSize: 12, weight: .medium)
        stopConflict.isHidden = true
        let header = NSStackView(views: [bar, stopConflict, launchHint])
        header.orientation = .vertical
        header.alignment = .leading
        header.spacing = 4
        header.detachesHiddenViews = true
        for view in [area, header] {
            view.translatesAutoresizingMaskIntoConstraints = false
            root.addSubview(view)
        }
        NSLayoutConstraint.activate([
            header.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 14),
            header.trailingAnchor.constraint(equalTo: root.trailingAnchor, constant: -14),
            header.topAnchor.constraint(equalTo: root.topAnchor, constant: 8),
            bar.widthAnchor.constraint(equalTo: header.widthAnchor),
            area.topAnchor.constraint(equalTo: header.bottomAnchor, constant: 8),
            area.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            area.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            area.bottomAnchor.constraint(equalTo: root.bottomAnchor)
        ])
        observeWorkspace()
        window.center()
        hud = VoiceHUD(testing: test)
        if test {
            hud.ignoresMouseEvents = true
        } else {
            hud.primary = { [weak self] in self?.primaryAction() }
            hud.halt = { [weak self] in self?.stop() }
            hud.options = { [weak self] in self?.voiceMenu() ?? NSMenu() }
        }
        hud.orderFrontRegardless()
        if voiceTest {
            for button in [setup, restart, check, stopButton] { button.isEnabled = false }
        }
        localModel = helperConfig.supportsWhisper ? helperConfig.initialWhisper : nil
        remote = helperConfig.initialRemote
        start()
        if test {
            DispatchQueue.main.asyncAfter(deadline: .now() + 35) {
                self.trialFailure = "timeout"
                self.exitTest(false)
            }
        }
    }

    // The audio page stays attached to a visible window. Expanding Debug
    // never starts a second client or replays a request.
    private func mountController(_ page: WKWebView) {
        if debugOpen {
            page.frame = area.bounds
            page.autoresizingMask = [.width, .height]
            area.addSubview(page, positioned: .below, relativeTo: shield)
        } else {
            hud.mount(page)
        }
    }

    @objc private func showDebug() {
        guard !exiting, !test else { return }
        NSApp.activate(ignoringOtherApps: true)
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        if !debugOpen {
            debugOpen = true
            if let web { mountController(web) }
        }
    }

    @objc private func hideDebug() {
        guard debugOpen else { return }
        debugOpen = false
        window.makeFirstResponder(nil)
        if let web { mountController(web) }
        window.orderOut(nil)
    }

    private func voiceMenu(starting: Bool = false) -> NSMenu {
        let menu = NSMenu()
        menu.autoenablesItems = false
        @discardableResult
        func item(_ label: String, _ action: Selector?, _ active: Bool = true) -> NSMenuItem {
            let entry = menu.addItem(withTitle: label, action: action, keyEquivalent: "")
            entry.isEnabled = action != nil && active
            entry.target = self
            return entry
        }
        let ready = connection == .ready && session != nil && !lifecycle.requiresPreview
        let mayListen = ready && receivedActivity && session?.panel.voice == true && startID == nil &&
            pendingStart == nil && activity.input == .off && pendingSetup == nil && !activity.review
        let micOn = activity.input != .off
        let allowSetup = !lifecycle.requiresPreview && pendingSetup == nil && cancelSettings == nil
        if starting || mayListen {
            item(session?.panel.remote == true ? "Audio goes to the private server" : "Voice session", nil)
            let windowAccess = controls.application && helperTrusted != false
            if windowAccess {
                item("Listen & control windows", #selector(startControl), mayListen)
            }
            item("Listen & open apps", #selector(startLaunchOnly), mayListen)
            item("Listen in preview only", #selector(startPreviewVoice), mayListen)
            if starting && !windowAccess {
                menu.addItem(.separator())
                item("Set up window control…", #selector(accessibilitySettings), allowSetup)
            }
            if starting { return menu }
        } else {
            let mode = lifecycle.requiresPreview ? "Paused" : (session?.panel.mode ?? "Connecting")
            item("Realtime Voice · " + mode, nil)
            if micOn { item("Turn off microphone", #selector(muteInput), ready) }
        }
        menu.addItem(.separator())
        let stopping = item("Stop everything", #selector(stop), ready || pendingStart != nil)
        if shortcut.registered {
            stopping.keyEquivalent = "."
            stopping.keyEquivalentModifierMask = [.control, .command]
        }
        if activity.review { item("Review pending action…", #selector(showDebug)) }
        if debugOpen && !window.isMiniaturized {
            item("Hide debug view", #selector(hideDebug))
        } else {
            item("Show debug view", #selector(showDebug))
        }
        item("Move bar to top right", #selector(resetBar))
        menu.addItem(.separator())
        item("Session settings…", #selector(settings), allowSetup)
        item("Check setup…", #selector(diagnostics), allowSetup)
        item("Window access…", #selector(accessibilitySettings), allowSetup)
        item("Microphone access…", #selector(microphoneSettings), allowSetup)
        item("Restart preview", #selector(preview), lifecycle.canRestart)
        menu.addItem(.separator())
        item("Quit Realtime Voice", #selector(quitVoice))
        return menu
    }

    @objc private func quitVoice() { NSApp.terminate(nil) }
    @objc private func resetBar() { hud.alignToScreen(); hud.orderFrontRegardless() }
    @objc private func startControl() { beginListening(.control) }
    @objc private func startLaunchOnly() { beginListening(.launchOnly) }
    @objc private func startPreviewVoice() { beginListening(.preview) }
    @objc private func muteInput() {
        guard activity.input != .off else { return }
        cancelVoiceStart()
        requestMic(false)
    }

    private func primaryAction() {
        guard !test, !exiting, pendingSetup == nil, cancelSettings == nil else { return }
        if lifecycle.requiresPreview || connection == .disconnected || session == nil {
            if lifecycle.canRestart { preview() }
            return
        }
        guard connection == .ready, let panel = session?.panel else { return }
        if activity.review { showDebug(); return }
        if activity.input != .off { return muteInput() }
        if !panel.voice { settings(); return }
        if lastFailure != nil { diagnostics(); return }
        if activity.warning {
            let auth = AVCaptureDevice.authorizationStatus(for: .audio)
            if auth == .denied || auth == .restricted { return microphoneSettings() }
            return showDebug()
        }
        if panel.live {
            beginListening(panel.launchOnly ? .launchOnly : .control)
        } else {
            // A grant is not a live-mode selection. Ask once at the start
            // of a new helper session, not for each desktop command.
            hud.popup(voiceMenu(starting: true))
        }
    }

    private func beginListening(_ mode: DesktopMode) {
        guard !test, !exiting, !lifecycle.requiresPreview, connection == .ready,
              let panel = session?.panel, panel.voice, receivedActivity, activity.input == .off,
              pendingSetup == nil, cancelSettings == nil, stopRequests.isEmpty,
              pendingStart == nil, startID == nil, !activity.review else { return }
        if mode.needsWindowAccess && !controls.application { return accessibilitySettings() }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .denied, .restricted: return microphoneSettings()
        default: break
        }
        if mode != DesktopMode(live: panel.live, launchOnly: panel.launchOnly) {
            live = mode.live
            launchOnly = mode == .launchOnly
            start(listen: mode)
        } else {
            requestMic(true)
        }
    }

    private func cancelVoiceStart() {
        pendingStart = nil
        startID = nil
    }

    private func resumeVoiceStart() {
        guard connection == .ready, receivedActivity, let panel = session?.panel,
              let start = pendingStart else { return }
        pendingStart = nil
        guard start.matches(generation, panel), activity == .idle, !test,
              !exiting, !lifecycle.requiresPreview, lastFailure == nil else { return updateHUD() }
        requestMic(true)
    }

    private func requestMic(_ enable: Bool) {
        guard (!test || (voiceTest && fixtureStart && enable && !live)),
              connection == .ready, let page = web, let link = session,
              link.panel.voice, page.url?.absoluteString == link.root,
              !lifecycle.requiresPreview, !exiting else { return }
        let ticket = UUID()
        let id = generation
        startID = enable ? ticket : nil
        updateHUD()
        func apply(_ allowed: Bool) {
            guard self.web === page, self.lifecycle.accepts(id), self.connection == .ready,
                  !self.exiting, self.pendingSetup == nil, !enable || self.startID == ticket else { return }
            if !allowed {
                self.cancelVoiceStart()
                self.updateHUD()
                return
            }
            let script = """
            const button = document.querySelector('#mic');
            if (!button || button.disabled || location.hash ||
                !document.querySelector('#connection')?.classList.contains('online') ||
                button.getAttribute('aria-pressed') !== (enable ? 'false' : 'true')) return false;
            button.click();
            return true;
            """
            page.callAsyncJavaScript(script, arguments: ["enable": enable], in: nil, in: .defaultClient) {
                [weak self, weak page] result in
                guard let self, let page, page === self.web, self.lifecycle.accepts(id),
                      !enable || self.startID == ticket else { return }
                guard case .success(let clicked) = result, clicked as? Bool == true else {
                    self.cancelVoiceStart()
                    if !enable && self.activity.input != .off { self.stop() }
                    self.updateHUD()
                    return
                }
                if enable {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 12) { [weak self] in
                        guard let self, self.startID == ticket, self.lifecycle.accepts(id) else { return }
                        self.stop()
                    }
                }
            }
        }
        if voiceTest {
            // The test's mediaDevices is synthetic. The native media
            // permission delegate unconditionally denies every test.
            apply(fixtureStart && enable)
        } else if enable && AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { allowed in
                DispatchQueue.main.async { apply(allowed) }
            }
        } else {
            apply(!enable || AVCaptureDevice.authorizationStatus(for: .audio) == .authorized)
        }
    }

    private func updateHUD() {
        guard let hud, !exiting else { return }
        if lifecycle.requiresPreview {
            let ready = lifecycle.canRestart
            return hud.update(ready ? "Reconnect" : "Paused", "Microphone off", symbol: "pause.fill",
                tint: .idle, help: "Restart in preview", enabled: ready, canStop: false)
        }
        if session == nil && lastFailure != nil || connection == .disconnected {
            return hud.update("Reconnect", "Session ended", symbol: "arrow.clockwise", tint: .attention,
                              help: lastFailure ?? "Restart in preview", canStop: false)
        }
        guard connection == .ready, let panel = session?.panel, receivedActivity else {
            return hud.update("Connecting…", pendingStart == nil ? "Realtime Voice" : "Starting voice",
                              symbol: "waveform", tint: .idle, help: "Waiting for the local controller",
                              enabled: false, canStop: pendingStart != nil)
        }
        let input = activity.input
        let liveMic = input == .listening
        let starting = startID != nil || pendingStart != nil
        let issue = activity.review || activity.warning || input == .paused || lastFailure != nil
        let micPermission = AVCaptureDevice.authorizationStatus(for: .audio)
        let denied = panel.voice && (micPermission == .denied || micPermission == .restricted)
        let fallback = !panel.voice ? "Set up voice" : denied ? "Mic access" : "Start voice"
        let title = activity.title ?? (starting ? "Starting mic…" : (lastFailure == nil ? fallback : "Check access"))
        let icon = activity.review ? "hand.raised.fill" : issue ? "exclamationmark.circle" :
            liveMic ? "waveform" : denied ? "mic.slash" : "mic.fill"
        let tint: VoiceHUD.Tint = issue || denied ? .attention : liveMic ? .listening : .idle
        let mic = liveMic ? "Mic on" : input == .off ? "Mic off" : nil
        let provider = panel.remote ? "Private voice" : "Realtime"
        let subtitle = activity.review ? "Open to review" :
            (mic.map { $0 + " · " + panel.mode } ?? panel.mode)
        let help = activity.review || (activity.warning && input == .off) ? "Show details" :
            (input == .off ? "Choose microphone and control mode · " + provider : "Turn off the microphone")
        hud.update(title, subtitle, symbol: icon, tint: tint, help: help,
                   enabled: !starting || input != .off)
    }

    private func observeWorkspace() {
        let events: [(Notification.Name, SessionLifecycle.Event)] = [
            (NSWorkspace.willSleepNotification, .willSleep),
            (NSWorkspace.didWakeNotification, .didWake),
            (NSWorkspace.screensDidSleepNotification, .screensDidSleep),
            (NSWorkspace.screensDidWakeNotification, .screensDidWake),
            (NSWorkspace.sessionDidResignActiveNotification, .sessionDidResignActive),
            (NSWorkspace.sessionDidBecomeActiveNotification, .sessionDidBecomeActive)
        ]
        for (name, event) in events {
            // Deliver synchronously on the main queue, including while a modal
            // dialog is open. Never leave a launch queued ahead of suspension.
            let observer = workspace.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.workspaceChanged(event) }
            }
            observers.append(observer)
        }
    }

    private func workspaceChanged(_ event: SessionLifecycle.Event) {
        guard !exiting else { return }
        defer { updateHUD() }
        if lifecycle.receive(event) {
            live = false
            helperTrusted = nil
            retireController()
            cancelSettings?()
        }
        guard lifecycle.requiresPreview else { return }
        setup.isEnabled = false
        restart.isEnabled = lifecycle.canRestart
        state.stringValue = lifecycle.canRestart
            ? "Session paused. Choose Restart preview to reconnect."
            : "Session paused while this Mac is inactive."
        state.toolTip = state.stringValue
    }

    private func installMenus() {
        let main = NSMenu()
        let appMenu = NSMenu()
        let appItem = NSMenuItem()
        main.addItem(appItem)
        main.setSubmenu(appMenu, for: appItem)
        appMenu.addItem(withTitle: "Session settings…", action: #selector(settings), keyEquivalent: ",").target = self
        appMenu.addItem(withTitle: "Check setup…", action: #selector(diagnostics), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "\(controlPane)…", action: #selector(accessibilitySettings), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "Microphone settings…", action: #selector(microphoneSettings), keyEquivalent: "").target = self
        appMenu.addItem(withTitle: "Remove saved OpenAI key", action: #selector(forgetKey), keyEquivalent: "").target = self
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
        if !test { requestSetup(.access) }
    }

    @discardableResult
    private func showAccessRecovery() -> Bool {
        let id = generation
        guard !test, !exiting, lifecycle.accepts(id) else { return false }
        let access = controls
        let app = Bundle.main.bundleURL
        let dialog = NSAlert()
        dialog.messageText = "Window control · Build \(build)"
        dialog.informativeText = access.recovery(pane: controlPane)
        // The exact location is visible only in this local dialog. It never
        // enters the copyable diagnostics report or the helper environment.
        let location = NSTextField(wrappingLabelWithString: app.path)
        location.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        location.lineBreakMode = .byCharWrapping
        location.preferredMaxLayoutWidth = 410
        location.isSelectable = true
        location.setAccessibilityLabel("Running app path")
        location.frame = NSRect(origin: .zero, size: location.fittingSize)
        dialog.accessoryView = location
        if let action = access.recoveryAction {
            dialog.addButton(withTitle: action)
            dialog.addButton(withTitle: "Cancel")
        } else {
            dialog.addButton(withTitle: "Done")
        }
        let previous = cancelSettings
        cancelSettings = { [weak dialog] in
            previous?()
            if let dialog, NSApp.modalWindow === dialog.window { NSApp.stopModal(withCode: .cancel) }
        }
        defer { cancelSettings = previous }
        guard dialog.runModal() == .alertFirstButtonReturn, access.recoveryAction != nil,
              !exiting, lifecycle.accepts(id), !AXIsProcessTrusted() else { return false }
        guard verifiedAccessApp(app) else {
            alert("Couldn’t verify this copy", "The app may have moved or changed. Quit and reopen the intended copy, then choose Check setup.")
            return false
        }
        accessReview.openedSettings(in: lifecycle)
        let guide = AccessGuide(build: build, pane: controlPane, app: app, valid: { [weak self] in
            guard let self, !self.exiting, self.lifecycle.accepts(id) else { return false }
            return verifiedAccessApp(app)
        }, check: { [weak self] in
            guard let self, !self.exiting, self.lifecycle.accepts(id), self.accessProbe == nil else { return }
            self.accessReview.openedSettings(in: self.lifecycle)
            self.checkAccess(diagnostics: false)
        })
        accessGuide = guide
        NSWorkspace.shared.activateFileViewerSelecting([app])
        guard !exiting, lifecycle.accepts(id) else { return false }
        guide.present(beside: window)
        let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        if !NSWorkspace.shared.open(url) {
            alert("Open System Settings", "Choose Privacy & Security → \(controlPane). Then return here and choose Check setup.")
        }
        return true
    }

    @objc private func microphoneSettings() {
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
    }

    // Check setup has already stopped foreground work. Only the explicit
    // Request Access button may ask macOS for permission, once per launch.
    private func showScreenAccess() {
        let id = generation
        func current() -> Bool {
            !test && !exiting && lifecycle.accepts(id) && VisionFrame.unlocked()
        }
        guard #available(macOS 14.0, *), current(), !CGPreflightScreenCaptureAccess() else { return }
        let dialog = NSAlert()
        dialog.messageText = "Screen Recording for Realtime Desktop"
        let step = requestedScreenRecording
            ? "Choose Open Settings and enable this copy of Realtime Desktop."
            : "Choose Request Access to ask macOS for permission for this app. If access stays off, return here and choose Open Settings."
        dialog.informativeText = """
        Screen questions use one image of the main display. Setup takes no screenshot. You approve each capture and separately decide whether to share the image and question with the displayed service.

        \(step)

        After granting access, quit and reopen this app. If you started it with the private connector, run that command again. Select Launch only or Live control in Session settings.
        """
        dialog.addButton(withTitle: "Cancel")
        dialog.addButton(withTitle: "Open Settings")
        if !requestedScreenRecording { dialog.addButton(withTitle: "Request Access") }
        let previous = cancelSettings
        cancelSettings = { [weak dialog] in
            previous?()
            if let dialog, NSApp.modalWindow === dialog.window { NSApp.stopModal(withCode: .cancel) }
        }
        defer { cancelSettings = previous }
        let response = dialog.runModal()
        guard current(), !CGPreflightScreenCaptureAccess() else { return }
        if response == .alertThirdButtonReturn && !requestedScreenRecording {
            requestedScreenRecording = true
            let allowed = CGRequestScreenCaptureAccess()
            guard current() else { return }
            state.stringValue = allowed
                ? "Screen access allowed. Quit and reopen this app."
                : "For screen access, use Check setup → Screen Recording → Open Settings."
            state.toolTip = state.stringValue
        } else if response == .alertSecondButtonReturn {
            let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!
            if !NSWorkspace.shared.open(url), current() {
                alert("Open System Settings", "Choose Privacy & Security → Screen & System Audio Recording. Enable Realtime Desktop, then quit and reopen this copy.")
            }
        }
    }

    @objc private func diagnostics() {
        if !test { requestSetup(.diagnostics) }
    }

    @objc private func settings() {
        if !test { requestSetup(.settings) }
    }

    @objc private func setupFromPreview() {
        guard !test, let offer = offeredSetup, connection == .ready, !live else { return }
        requestSetup(.preview(offer))
    }

    @objc private func forgetKey() {
        if !test { requestSetup(.forgetKey) }
    }

    // These operations can open a modal dialog that blocks toolbar Stop.
    // Wait for the authenticated controller to release capture and cancel
    // foreground work before presenting it. Never resume an old request.
    private func requestSetup(_ action: SetupAction) {
        guard !exiting, !lifecycle.requiresPreview, cancelSettings == nil, pendingSetup == nil else { return }
        cancelVoiceStart()
        cancelAccessReview()
        guard session != nil else { return presentSetup(action) }
        holdSetup(action)
        sendStop(forSetup: true)
    }

    private func holdSetup(_ action: SetupAction) {
        pendingSetup = action
        let cover = SetupShield(frame: area.bounds)
        cover.autoresizingMask = [.width, .height]
        area.addSubview(cover)
        shield = cover
        window.makeFirstResponder(cover)
    }

    private func clearSetupRequest() {
        pendingSetup = nil
        shield?.removeFromSuperview()
        shield = nil
    }

    private func presentSetup(_ action: SetupAction) {
        guard !exiting, !lifecycle.requiresPreview else { return }
        if test {
            guard case .stoppingFirst = smokePhase, action == .diagnostics,
                  pendingSetup == nil, shield == nil, stopRequests.isEmpty else { return exitTest(false) }
            return smokeStopped(true)
        }
        NSApp.activate(ignoringOtherApps: true)
        switch action {
        case .diagnostics:
            holdSetup(action)
            checkAccess(diagnostics: true)
        case .access: showAccessRecovery()
        case .settings: showSettings()
        case .preview(let offer): showSettings(offer: offer)
        case .forgetKey: removeKey()
        }
    }

    private func cancelAccessReview() {
        accessGuide?.close()
        accessGuide = nil
        accessReview = ControlReview()
        if let check = accessProbe {
            accessProbe = nil
            lifetime.finish(check, input: nil)
        }
    }

    // Probe independently of the running controller. This path never calls
    // start(), reads a provider configuration or resumes a pending Apply.
    private func checkAccess(diagnostics: Bool) {
        guard !test, !exiting, let ticket = accessReview.begin(in: lifecycle, diagnostics: diagnostics) else { return }
        let check = desktopProbe(helper)
        accessProbe = check
        helperTrusted = nil
        accessGuide?.checking()
        if diagnostics {
            state.stringValue = "Checking this app and its helper…"
            state.toolTip = state.stringValue
        }
        check.terminationHandler = { [weak self] child in
            let passed = child.terminationReason == .exit && child.terminationStatus == 0
            DispatchQueue.main.async {
                self?.checkedAccess(ticket, result: passed)
            }
        }
        do { try check.run() }
        catch { return checkedAccess(ticket, result: nil) }
        guard accessProbe === check else {
            lifetime.finish(check, input: nil)
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
            guard let self, self.accessProbe === check else { return }
            self.lifetime.finish(check, input: nil)
            self.checkedAccess(ticket, result: nil)
        }
    }

    private func checkedAccess(_ ticket: ControlReview.Ticket, result: Bool?) {
        guard !exiting, accessReview.finish(ticket, in: lifecycle) else { return }
        defer { updateHUD() }
        accessProbe = nil
        helperTrusted = result
        if ticket.diagnostics { retryGlobalStop() }
        let access = controls
        accessGuide?.update(access)
        let current = session?.panel
        updateLaunchHint(access)
        if current?.live == true, current?.launchOnly == false, !access.application {
            failed("Window access lost. Open Check setup for this build.")
            return
        }
        let step = result == nil && access.application ? "Helper check unavailable. Try Check setup again." : access.nextStep
        if current?.live == true && current?.launchOnly == false && access.passed {
            refreshStatus()
        } else if current?.launchOnly == true {
            state.stringValue = "Launch only active · Window control off"
        } else if !access.application {
            state.stringValue = "Window access needed · Build \(build)"
        } else if !access.passed {
            state.stringValue = "Helper not verified · Check setup"
        } else {
            state.stringValue = "Access ready · Apply in Session settings"
        }
        state.toolTip = access.summary + ". " + step
        if ticket.diagnostics {
            clearSetupRequest()
            showDiagnostics(access, step: step)
        }
    }

    private func showDiagnostics(_ access: ControlAccess, step: String) {
        let id = generation
        let permission: String
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: permission = "Allowed by macOS"
        case .denied: permission = "Denied. Open Microphone settings."
        case .restricted: permission = "Restricted by system policy"
        case .notDetermined: permission = "Choose Start mic to request access."
        @unknown default: permission = "Unknown"
        }
        let env = ProcessInfo.processInfo.environment
        let appAccess = access.application ? "Allowed" : "Denied for this build"
        let childAccess = access.helper.map { $0 ? "Passed" : "Failed" }
            ?? "Check unavailable"
        let speech: String
        let voice: String
        let planner: String
        let workers: String
        if remote != nil {
            speech = "Private server configured"
            voice = speech
            planner = speech
            workers = remote?.serverTasks == true ? "Saved on private server" : "Saved on this Mac"
        } else {
            speech = localModel != nil ? "Local Whisper" : (apiKey != nil ? "OpenAI" : "Off")
            voice = env["RT_PIPER_MODEL"] != nil ? "Local Piper" : (apiKey != nil ? "OpenAI" : "Off")
            if helperConfig.managedModels {
                planner = helperConfig.issue == nil ? "Local GGUF" : "Check local model settings"
                workers = helperConfig.issue == nil ? "Separate local GGUF server" : "Unavailable"
            } else {
                planner = env["RT_CHAT_BASE_URL"] != nil ? "Custom endpoint" : (apiKey != nil ? "OpenAI" : "Local commands")
                workers = apiKey == nil && env["RT_CHAT_BASE_URL"] == nil ? "Off" :
                    (env["RT_WORKER_BASE_URL"] != nil ? "Separate endpoint" : "Same endpoint as planner")
            }
        }
        let server: String
        switch connection {
        case .starting: server = session == nil ? "Not connected" : "Connecting"
        case .ready: server = session?.panel.mode ?? "Disconnected"
        case .disconnected, .invalid: server = "Disconnected"
        }
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "Unknown"
        let screen: String
        let needsScreenAccess: Bool
        if #available(macOS 14.0, *) {
            let allowed = remote?.reviewedScreenModel == nil
                ? "Allowed. Requires a vision planner." : "Allowed. Review each screenshot before sharing."
            needsScreenAccess = !CGPreflightScreenCaptureAccess()
            screen = needsScreenAccess ? "Needs Screen Recording permission" : allowed
        } else {
            needsScreenAccess = false
            screen = "Requires macOS 14 or later"
        }
        let launch = helperConfig.launch(live: live, launchOnly: launchOnly, apiKey: apiKey,
                                         whisper: localModel, remote: remote)
        let forecasts = launch.map { options in
            options.environment["RT_FORECASTS"].map { $0 == "1" } ??
                (options.panel.remote || options.arguments.contains("--api"))
        }
        var rows = [
            "App version     " + version + " (Build " + build + ")",
            "Local controller     " + server,
            "Global Stop     " + shortcut.detail,
            "App Accessibility     " + appAccess,
            "Bundled helper     " + childAccess,
            "Screen review     " + screen,
            "City forecasts     " + (forecasts.map { $0 ? "National Weather Service" : "Off" } ?? "Unknown"),
            "Microphone     " + permission,
            "Speech recognition     " + speech,
            "Planner     " + planner,
            "Background tasks     " + workers,
            "Voice replies     " + voice
        ]
        if let vision = remote?.reviewedScreenModel { rows.append("Private screenshots     " + vision) }
        if remote != nil { rows.append("To check availability, use Session settings → Check server.") }
        if let issue = lastFailure { rows.append("\nPrevious issue: " + issue) }
        let report = NSTextField(wrappingLabelWithString: rows.joined(separator: "\n"))
        report.preferredMaxLayoutWidth = 390
        report.isSelectable = true
        report.frame = NSRect(origin: .zero, size: report.fittingSize)
        let dialog = NSAlert()
        dialog.messageText = "Check setup · Build \(build)"
        dialog.informativeText = step + " Choose Session settings to change modes."
        dialog.accessoryView = report
        dialog.addButton(withTitle: "Done")
        dialog.addButton(withTitle: "Window access…")
        dialog.addButton(withTitle: "Microphone…")
        if needsScreenAccess { dialog.addButton(withTitle: "Screen Recording…") }
        cancelSettings = { [weak dialog] in
            if let dialog, NSApp.modalWindow === dialog.window { NSApp.stopModal(withCode: .cancel) }
        }
        defer { cancelSettings = nil }
        let response = dialog.runModal()
        guard !exiting, lifecycle.accepts(id) else { return }
        switch response {
        case .alertSecondButtonReturn: showAccessRecovery()
        case .alertThirdButtonReturn: microphoneSettings()
        case _ where needsScreenAccess && response.rawValue == NSApplication.ModalResponse.alertThirdButtonReturn.rawValue + 1:
            showScreenAccess()
        default: break
        }
    }

    @objc private func chooseModel() {
        let id = generation
        guard lifecycle.accepts(id), !exiting else { return }
        let panel = NSOpenPanel()
        panel.prompt = "Use model"
        panel.message = "Select a trusted GGML Whisper model for local speech recognition."
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, lifecycle.accepts(id), let url = panel.url {
            modelField?.stringValue = url.path
        }
        if lifecycle.requiresPreview { cancelSettings?() }
    }

    private func alert(_ title: String, _ body: String) {
        let dialog = NSAlert()
        dialog.messageText = title
        dialog.informativeText = body
        dialog.runModal()
        if lifecycle.requiresPreview { cancelSettings?() }
    }

    private func removeKey() {
        let id = generation
        guard !test, !exiting, lifecycle.accepts(id) else { return }
        do {
            try Credentials.write(nil)
            apiKey = nil
            if remote == nil && lifecycle.accepts(id) {
                live = false
                start()
            }
        } catch { alert("Couldn’t remove the key", error.localizedDescription) }
    }

    private func showSettings(offer: PreviewSetup? = nil) {
        let id = generation
        func current() -> Bool {
            guard !self.exiting, self.lifecycle.accepts(id) else { return false }
            return offer == nil || (self.connection == .ready && !self.live && self.offeredSetup != nil)
        }
        guard !test, current(), cancelSettings == nil else { return }
        let dialog = NSAlert()
        dialog.messageText = "Session settings · Build \(build)"
        let initial = DesktopMode(live: live, launchOnly: launchOnly)
        let modes = ModePicker(mode: offer?.draft ?? initial, access: controls)
        let providerHint = remote != nil ? " · Private server" : (apiKey != nil ? " · OpenAI" : "")
        let currentSession = connection == .ready ? "Current session · \(initial.title)\(providerHint)\n" : ""
        dialog.informativeText = currentSession + "Apply restarts with the mic off. If voice is available, choose Start mic to speak."
        func restartSession(_ mode: DesktopMode) {
            live = mode.live
            launchOnly = mode == .launchOnly
            start()
        }
        let apiTitle = helperConfig.managedModels ? "Use OpenAI for speech" : "Use OpenAI for planning and AI voice"
        let api = NSButton(checkboxWithTitle: apiTitle, target: nil, action: nil)
        api.state = apiKey == nil ? .off : .on
        let openAI = OpenAIFields(active: apiKey, current: current)
        let key = openAI.key
        let save = NSButton(checkboxWithTitle: "Store the new key in this Mac’s Keychain", target: nil, action: nil)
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
        func note(_ message: String) -> NSTextField {
            let label = NSTextField(wrappingLabelWithString: message)
            label.preferredMaxLayoutWidth = 385
            label.font = .systemFont(ofSize: 12)
            return label
        }
        var fields: [NSView] = [api, key, NSStackView(views: [openAI.button, openAI.status]), save]
        if local {
            fields.append(NSButton(title: "Choose local speech model…", target: self, action: #selector(chooseModel)))
            fields.append(model)
        }
        fields.append(note(disclosure))
        let server = RemoteFields(current: remote)
        cancelSettings = { [weak dialog, weak server, weak modes, weak openAI] in
            server?.invalidate()
            openAI?.invalidate()
            modes?.choices.isEnabled = false
            dialog?.buttons.first?.isEnabled = false
            if let dialog, NSApp.modalWindow === dialog.window {
                NSApp.stopModal(withCode: .cancel)
            }
        }
        defer {
            openAI.invalidate()
            server.reset()
            cancelSettings = nil
            modelField = nil
        }
        let tabs = NSTabView()
        var contentHeight: CGFloat = 0
        func provider(_ title: String, _ views: [NSView]) -> NSTabViewItem {
            let item = NSTabViewItem(identifier: title)
            item.label = title
            let page = NSView()
            let column = NSStackView(views: views)
            column.orientation = .vertical
            column.alignment = .leading
            column.spacing = 8
            column.translatesAutoresizingMaskIntoConstraints = false
            for view in views { view.widthAnchor.constraint(equalToConstant: 385).isActive = true }
            page.addSubview(column)
            column.topAnchor.constraint(equalTo: page.topAnchor, constant: 12).isActive = true
            column.centerXAnchor.constraint(equalTo: page.centerXAnchor).isActive = true
            contentHeight = max(contentHeight, column.fittingSize.height)
            item.view = page
            tabs.addTabViewItem(item)
            return item
        }
        let privateServer = provider("Remote inference", [
            note("Private server URL · HTTPS or an SSH tunnel on 127.0.0.1"), server.base,
            note("Access token · held in memory only"), server.token,
            note("Chat model"), server.alias, server.serverTasks,
            NSStackView(views: [server.button, server.status]),
            note("Your server receives audio, text, tool results and screenshots you approve. If selected, it stores tasks and answers in plain text and can work while your Mac sleeps. Only your Mac controls apps.")
        ])
        let standard = provider("Keyboard and other providers", fields)
        tabs.selectTabViewItem(remote == nil ? standard : privateServer)
        tabs.widthAnchor.constraint(equalToConstant: 430).isActive = true
        tabs.heightAnchor.constraint(equalToConstant: contentHeight + 76).isActive = true
        let setting = helperConfig.forecastSetting
        let forecast = note(setting != nil && setting != "1" ? "Online forecasts are off." :
            (setting == "1" ? "Forecast requests" : "With OpenAI or remote speech, forecast requests") +
            " send city coordinates to the National Weather Service, even in preview.")
        forecast.widthAnchor.constraint(equalToConstant: 425).isActive = true
        let form = NSStackView(views: [modes.choices, modes.detail, tabs, forecast])
        form.orientation = .vertical
        form.alignment = .leading
        form.spacing = 8
        form.frame = NSRect(origin: .zero, size: form.fittingSize)
        dialog.accessoryView = form
        dialog.addButton(withTitle: "Apply and restart")
        dialog.addButton(withTitle: "Cancel")
        while true {
            guard current() else { return }
            let response = dialog.runModal()
            openAI.reset()
            guard response == .alertFirstButtonReturn, current(),
                  let mode = modes.selection, modes.choices.isEnabled else { return }
            if mode.needsWindowAccess && !AXIsProcessTrusted() {
                if showAccessRecovery() { return }
                // Cancel lets the user correct the mode without losing
                // provider edits. Suspension invalidates the draft instead.
                guard current() else { return }
                continue
            }
            guard tabs.selectedTabViewItem === privateServer else { break }
            do {
                let selected = try server.value()
                guard current() else { return }
                remote = selected
                apiKey = nil
                localModel = nil
                restartSession(mode)
                return
            } catch {
                alert("Check remote inference", (error as? RemoteInference.Issue)?.rawValue ?? StartupIssue.remote.rawValue)
            }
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
                newKey = try openAI.value()
                guard current() else { return }
                guard let value = newKey, !value.isEmpty else {
                    alert("API key required", "Enter a key or disable OpenAI.")
                    return
                }
                if save.state == .on && !entered.isEmpty { try Credentials.write(entered) }
            }
            guard current() else { return }
            apiKey = newKey
        } catch {
            if current() { alert("Keychain unavailable", error.localizedDescription) }
            return
        }
        guard current(), let mode = modes.selection, modes.choices.isEnabled else { return }
        localModel = path.isEmpty ? nil : path
        remote = nil
        restartSession(mode)
    }

    @objc private func preview() {
        guard !voiceTest, !exiting, lifecycle.restartPreview() else { return }
        setup.isEnabled = true
        live = false
        start()
    }

    private func start(listen: DesktopMode? = nil) {
        guard !exiting, !lifecycle.requiresPreview else { return }
        shutDown()
        retryGlobalStop()
        let id = generation
        pendingStart = listen.map { VoiceStart(generation: id, mode: $0) }
        helperTrusted = nil
        state.stringValue = "Starting " + DesktopMode(live: live, launchOnly: launchOnly).title + "…"
        state.toolTip = nil
        lastFailure = nil
        updateHUD()
        startupIssue = .unknown
        // Never fall back to a remote planner on a partial local configuration.
        if let issue = helperConfig.issue {
            failed(issue)
            return
        }
        // Even rapid restarts wait for the old task-store owner to exit.
        lifetime.retiring.notify(queue: .main) {
            guard !self.exiting, self.lifecycle.accepts(id) else { return }
            if self.live && !self.launchOnly { self.checkHost(id) }
            else { self.launch(id) }
        }
    }

    // The process sending Accessibility messages can have a different
    // permission decision than the AppKit launcher. Probe the signed helper
    // without keys or model configuration and without manipulating windows.
    private func checkHost(_ id: Int) {
        helperTrusted = nil
        let check = desktopProbe(helper)
        state.stringValue = "Checking desktop access…"
        check.terminationHandler = { [weak self] child in
            let allowed = child.terminationReason == .exit && child.terminationStatus == 0
            DispatchQueue.main.async {
                guard let self, !self.exiting, self.lifecycle.accepts(id), self.service === child else { return }
                self.service = nil
                self.helperTrusted = allowed
                // A grant may have changed while retiring the old session
                // or probing the helper. Neither check authorizes the other.
                let access = self.controls
                if !access.passed {
                    self.live = false
                    self.lastFailure = access.nextStep
                }
                self.launch(id)
            }
        }
        do { try check.run() }
        catch {
            if lifecycle.accepts(id) { failed("Couldn’t run the bundled permission check. Reinstall the app.") }
            return
        }
        guard lifecycle.accepts(id) else {
            lifetime.finish(check, input: nil)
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
        guard !exiting, lifecycle.accepts(id) else { return }
        guard let launch = helperConfig.launch(live: live, launchOnly: launchOnly, apiKey: apiKey,
                                               whisper: localModel, remote: remote) else {
            failed(helperConfig.issue ?? StartupIssue.managed.rawValue)
            return
        }
        let child = Process()
        let panel = launch.panel
        if voiceTest {
            guard !panel.live, !panel.launchOnly, panel.remote, panel.voice, launch.arguments == ["--launcher"],
                  trialPCM != nil else { return exitTest(false) }
            trialFailure = "child"
        }
        let out = Pipe()
        let control = Pipe()
        let errors = Pipe()
        let diagnostics = DispatchGroup()
        child.executableURL = helper
        child.arguments = launch.arguments
        var environment = launch.environment
        if #available(macOS 14.0, *), live, CGPreflightScreenCaptureAccess() {
            environment["RT_MAC_SCREEN_REVIEW"] = "1"
        }
        child.environment = environment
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
            if lifecycle.accepts(id) { failed("Couldn’t launch the bundled desktop server. Reinstall the app.") }
            return
        }
        guard lifecycle.accepts(id) else {
            lifetime.finish(child, input: control)
            diagnostics.leave()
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
                guard let link = Session(line, panel: panel) else {
                    self.failed("No valid session link. Check your session settings and restart preview.")
                    return
                }
                self.present(link, id: id)
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) {
            if id == self.generation && self.session == nil {
                self.failed("Server startup timed out. Check the model file and restart preview.")
            }
        }
    }

    private func present(_ link: Session, id: Int) {
        let config = WKWebViewConfiguration()
        if #available(macOS 14.0, *) {
            config.preferences.inactiveSchedulingPolicy = .none
        }
        if voiceTest {
            trialFailure = "navigation"
            VoicePreview.install(in: config)
            config.userContentController.add(self, contentWorld: .page, name: "startFixture")
        }
        config.websiteDataStore = .nonPersistent()
        config.userContentController.add(self, contentWorld: .defaultClient, name: "connection")
        config.userContentController.add(self, contentWorld: .defaultClient, name: "activity")
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.mediaTypesRequiringUserActionForPlayback = []
        let view = WKWebView(frame: area.bounds, configuration: config)
        guard lifecycle.accepts(id) else { return }
        session = link
        view.autoresizingMask = [.width, .height]
        view.navigationDelegate = self
        view.uiDelegate = self
        view.allowsBackForwardNavigationGestures = false
        web = view
        mountController(view)
        guard lifecycle.accepts(id) else { return }
        state.stringValue = "Connecting to the control panel…"
        guard view.load(URLRequest(url: link.url, cachePolicy: .reloadIgnoringLocalCacheData)) != nil else {
            failed("Unable to start the control panel. Restart preview.")
            return
        }
        // Getting a link only confirms that the server opened a socket. A
        // stalled navigation or unresponsive web process cannot stay live.
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self, weak view] in
            guard let self, let view, view === self.web, self.connection == .starting else { return }
            self.failed("Control panel connection timed out. Restart preview.")
        }
    }

    private func retryGlobalStop() {
        let eligible = !test && !exiting && !lifecycle.requiresPreview && window != nil
        guard shortcut.retry(enabled: eligible, install: {
            registerPanic({
                DispatchQueue.main.async { (NSApp.delegate as? Desktop)?.stop() }
            }) != 0
        }, duplicate: {
            // Carbon doesn't identify the owner. Only check our own bundle
            // and only after failure. Never quit or reconfigure another app.
            guard let bundle = Bundle.main.bundleIdentifier else { return false }
            let pid = ProcessInfo.processInfo.processIdentifier
            return NSRunningApplication.runningApplications(withBundleIdentifier: bundle).contains {
                $0.processIdentifier != pid && !$0.isTerminated && $0.activationPolicy != .prohibited
            }
        }) else { return }
        stopButton.title = shortcut.title
        stopButton.toolTip = shortcut.detail
        stopButton.setAccessibilityLabel("Stop")
        stopButton.setAccessibilityHelp(shortcut.detail)
        stopConflict.isHidden = shortcut.registered
        stopConflict.stringValue = shortcut.status
        stopConflict.toolTip = shortcut.detail
        stopConflict.setAccessibilityHelp(shortcut.detail)
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        guard window != nil else { return }
        // An ordinary app switch must not prompt, run a helper or interrupt
        // capture. Only a return from our explicit settings link gets a probe.
        retryGlobalStop()
        refreshStatus()
        checkAccess(diagnostics: false)
    }

    private func updateLaunchHint(_ access: ControlAccess) {
        guard let panel = session?.panel, !exiting, !lifecycle.requiresPreview else { return hideLaunchHint() }
        let offer = panel.previewSetup(connection: connection, access: access, testing: test)
        let guide = panel.offerWindowAccess(connection: connection, access: access, testing: test)
        guard offer != nil || guide else { return hideLaunchHint() }
        offeredSetup = offer
        launchButton.isHidden = offer == nil
        accessButton.isHidden = !guide
        if let offer {
            launchButton.title = offer.title
            let help = offer.note + " Review Session settings before choosing Apply and restart."
            launchButton.toolTip = help
            launchButton.setAccessibilityHelp(help)
        }
        launchNote.stringValue = offer?.note ?? "Launch only is on. To move windows, allow this copy of the app."
        launchHint.isHidden = false
    }

    private func hideLaunchHint() {
        offeredSetup = nil
        launchHint.isHidden = true
    }

    private func refreshStatus() {
        guard connection == .ready, let panel = session?.panel else { return }
        defer { updateHUD() }
        window.title = "Debug · " + title + " · " + panel.mode
        if !test {
            let access = controls
            updateLaunchHint(access)
            if panel.live && !panel.launchOnly && !access.application {
                failed("Window access lost. Open Check setup → Window access.")
                return
            }
        }
        if lastFailure != nil {
            state.stringValue = "Live access failed. Preview only. Check setup."
        } else if !panel.voice {
            state.stringValue = "Choose Session settings to enable voice."
        } else {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .denied: state.stringValue = "Mic denied. Open Check setup → Microphone."
            case .restricted: state.stringValue = "Mic blocked by system policy. You can still type."
            case .notDetermined: state.stringValue = "Choose Start mic to request access."
            case .authorized:
                let status = shortcut.registered ? shortcut.status : "Mic allowed"
                state.stringValue = (panel.remote ? "Private server configured · " : "") + status
            @unknown default: state.stringValue = "Check setup for microphone access."
            }
        }
        state.toolTip = lastFailure ?? state.stringValue
    }

    @objc private func stop() {
        cancelVoiceStart()
        updateHUD()
        sendStop(forSetup: false)
    }

    private func sendStop(forSetup: Bool) {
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
        // The request timeout alone measures inactivity between bytes.
        config.timeoutIntervalForResource = 2
        let transport = URLSession(configuration: config, delegate: DirectRequest(), delegateQueue: nil)
        let requestID = UUID()
        let task = transport.dataTask(with: req) { _, response, error in
            let ok = error == nil && (response as? HTTPURLResponse).map {
                link.acknowledgesStop(status: $0.statusCode, at: $0.url)
            } == true
            DispatchQueue.main.async {
                self.stopRequests.removeValue(forKey: requestID)
                guard self.lifecycle.accepts(id), !self.exiting else { return }
                guard ok else { return self.failed("Stop was not acknowledged. The server was closed.") }
                if forSetup {
                    guard let action = self.pendingSetup else { return }
                    self.clearSetupRequest()
                    self.presentSetup(action)
                } else if self.test { self.smokeStopped(true) }
            }
        }
        stopRequests[requestID] = task
        task.resume()
        transport.finishTasksAndInvalidate()
    }

    private func shutDown() {
        lifecycle.invalidate()
        retireController()
    }

    private func retireController() {
        cancelVoiceStart()
        activity = .idle
        receivedActivity = false
        window?.title = title
        hideLaunchHint()
        cancelAccessReview()
        helperTrusted = nil
        clearSetupRequest()
        let child = service
        let control = input
        let view = web
        web = nil
        input = nil
        service = nil
        session = nil
        connection = .starting
        if let child { lifetime.finish(child, input: control) }
        for task in stopRequests.values { task.cancel() }
        stopRequests.removeAll()
        view?.configuration.userContentController.removeScriptMessageHandler(forName: "connection", contentWorld: .defaultClient)
        view?.configuration.userContentController.removeScriptMessageHandler(forName: "activity", contentWorld: .defaultClient)
        if voiceTest {
            view?.configuration.userContentController.removeScriptMessageHandler(forName: "startFixture", contentWorld: .page)
        }
        // A pending WebKit callback can retain a detached page. Stop its
        // devices even on controller timeout, before replacing the web view.
        view?.setMicrophoneCaptureState(.none, completionHandler: nil)
        view?.setAllMediaPlaybackSuspended(true, completionHandler: nil)
        view?.navigationDelegate = nil
        view?.uiDelegate = nil
        view?.stopLoading()
        view?.removeFromSuperview()
    }

    private func failed(_ message: String) {
        if test { return exitTest(false) }
        if bridge != nil && !bridgeReady {
            try? bridge?.close()
            NSApp.terminate(nil)
            return
        }
        shutDown()
        live = false
        lastFailure = message
        state.stringValue = message
        state.toolTip = message
        updateHUD()
    }

    private func smokeStopped(_ acknowledged: Bool) {
        guard test, acknowledged, connection == .ready, !live else { return exitTest(false) }
        switch smokePhase {
        case .stoppingFirst: checkWorkspaceSuspension()
        case .stoppingSecond: exitTest(true)
        default: exitTest(false)
        }
    }

    // Only --smoke-test uses this private notification center. No system
    // power setting, user session, provider or capture device is changed.
    private func checkWorkspaceSuspension() {
        guard test, let child = service, child.isRunning, input != nil,
              let token = session?.token, let view = web else { return exitTest(false) }
        smokePhase = .retiring
        let old = generation
        workspace.post(name: NSWorkspace.willSleepNotification, object: nil)
        let paused = generation
        guard old != paused, lifecycle.requiresPreview, !live, !setup.isEnabled,
              !restart.isEnabled, service == nil, input == nil, session == nil,
              web == nil, view.superview == nil, view.navigationDelegate == nil,
              view.uiDelegate == nil, connection == .starting else { return exitTest(false) }
        workspace.post(name: NSWorkspace.screensDidSleepNotification, object: nil)
        workspace.post(name: NSWorkspace.sessionDidResignActiveNotification, object: nil)
        workspace.post(name: NSWorkspace.didWakeNotification, object: nil)
        workspace.post(name: NSWorkspace.screensDidWakeNotification, object: nil)
        guard !restart.isEnabled else { return exitTest(false) }
        workspace.post(name: NSWorkspace.sessionDidBecomeActiveNotification, object: nil)
        lifetime.retiring.notify(queue: .main) {
            guard !self.exiting else { return }
            guard !child.isRunning, child.terminationReason == .exit, child.terminationStatus == 0,
                  self.generation == paused, self.lifecycle.requiresPreview, !self.live,
                  self.service == nil, self.session == nil, self.web == nil,
                  self.restart.isEnabled, !self.setup.isEnabled else { return self.exitTest(false) }
            self.smokePhase = .restarting(token)
            self.restart.performClick(nil)
        }
    }

    private func exitTest(_ passed: Bool) {
        guard !exiting else { return }
        exiting = true
        let child = service
        shutDown()
        lifetime.retiring.notify(queue: .main) {
            let ok = passed && child?.terminationReason == .exit && child?.terminationStatus == 0
            if self.voiceTest {
                if ok, let data = self.trialReport {
                    if let channel = self.bridge {
                        guard self.bridgeReady, BridgeWire.send(channel, data),
                              BridgeWire.receive(channel, limit: 2, timeout: 3000) == BridgeWire.acknowledged
                        else { exit(1) }
                        exit(0)
                    }
                    print("VOICE_PREVIEW " + String(decoding: data, as: UTF8.self))
                    exit(0)
                }
                print("VOICE_PREVIEW_ERROR " + self.trialFailure)
                exit(1)
            }
            print(ok ? "Native preview, silent AudioWorklet, authenticated stop and graceful shutdown passed" : "Native preview smoke test failed")
            if ok {
                print("Workspace suspension and explicit preview restart passed")
                print("Streamed preview, ordered receipts, interruption and clean restart passed")
            }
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
        guard !test, webView === web, session?.permitsMicrophone(
            ready: connection == .ready, page: webView.url, scheme: origin.protocol, host: origin.host,
            port: origin.port, mainFrame: frame.isMainFrame, microphoneOnly: type == .microphone
        ) == true else { return decisionHandler(.deny) }
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            // Only the user's explicit native Start has a ticket. A debug
            // control or unrelated page request keeps WebKit's prompt.
            decisionHandler(startID != nil ? .grant : .prompt)
        case .notDetermined: decisionHandler(.prompt)
        case .denied, .restricted:
            refreshStatus()
            decisionHandler(.deny)
        @unknown default: decisionHandler(.deny)
        }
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
        guard webView === web else { return }
        // Both gates are optional Objective-C delegate methods. A signature
        // mismatch can silently select WebKit's permissive defaults.
        guard responds(to: NSSelectorFromString("webView:decidePolicyForNavigationAction:decisionHandler:")),
              responds(to: NSSelectorFromString("webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:"))
        else { return failed("This version of WebKit cannot verify the controller permissions.") }
        // Observe only authenticated connection transitions. Retain the
        // observer in a separate world with no message handler in page JS.
        let probe = """
        const connection = document.querySelector('#connection');
        if (!connection) return false;
        function report() {
          const sink = window.webkit.messageHandlers.connection;
          if (!connection.classList.contains('online')) return sink.postMessage([]);
          const mic = document.querySelector('#mic');
          if (location.hash || !mic || mic.disabled) return sink.postMessage(['invalid']);
          sink.postMessage([document.querySelector('#mode')?.textContent || '',
                            mic.querySelector('use')?.getAttribute('href') || '',
                            connection.dataset.remote || '']);
        }
        new MutationObserver(report).observe(connection, { attributes: true, attributeFilter: ['class'] });
        function activity() {
          if (location.hash || !connection.classList.contains('online')) return;
          const raw = connection.dataset.activity;
          if (!raw || raw.length > 100) return;
          let fields;
          try { fields = JSON.parse(raw); } catch { return; }
          if (Array.isArray(fields) && fields.length === 7 && fields.every(f => typeof f === 'string'))
            window.webkit.messageHandlers.activity.postMessage(fields);
        }
        new MutationObserver(activity).observe(connection, { attributes: true, attributeFilter: ['class', 'data-activity'] });
        report();
        activity();
        return true;
        """
        webView.callAsyncJavaScript(probe, arguments: [:], in: nil, in: .defaultClient) { [weak self, weak webView] result in
            guard let self, let webView, webView === self.web else { return }
            guard case .success(let ok) = result, ok as? Bool == true else {
                return self.failed("Couldn’t check the control panel. Restart preview.")
            }
        }
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let web, message.webView === web, message.frameInfo.isMainFrame,
              let panel = session?.panel else { return }
        if voiceTest && message.name == "startFixture" {
            guard !live, !panel.live, panel.remote, panel.voice, !fixtureStart,
                  connection == .ready, receivedActivity, activity == .idle,
                  message.body as? String == "start", !window.isVisible,
                  web.window === hud, !hud.canBecomeKey, hud.isVisible else { return exitTest(false) }
            fixtureStart = true
            requestMic(true)
            return
        }
        if message.name == "activity" {
            guard connection == .ready, let data = message.body as? [String],
                  let next = VoiceActivity(data), !exiting else { return }
            if next.input == .listening || (next.input == .off && activity.input != .off) { startID = nil }
            receivedActivity = true
            if next.transcribing { sawSpeech = true }
            activity = next
            resumeVoiceStart()
            updateHUD()
            return
        }
        guard message.name == "connection" else { return }
        let next = panel.connection(after: connection, controls: message.body as? [String])
        guard next != connection else { return }
        connection = next
        switch next {
        case .ready:
            refreshStatus()
            if let channel = bridge, !bridgeReady {
                guard !live, !panel.live, !panel.launchOnly, panel.remote, panel.voice,
                      !exiting, service?.isRunning == true,
                      remote?.environment == helperConfig.initialRemote?.environment,
                      BridgeWire.send(channel, BridgeWire.ready) else {
                    return failed("Private voice startup failed.")
                }
                bridgeReady = true
                if !voiceTest { bridge = nil }
            }
            if voiceTest {
                guard let pcm = trialPCM, !live, !panel.live, panel.voice, panel.remote,
                      !exiting, service?.isRunning == true else { return exitTest(false) }
                trialPCM = nil
                trialFailure = "web"
                VoicePreview.run(in: web, pcm: pcm) { [weak self, weak web] result in
                    guard let self, !self.exiting else { return }
                    guard let web, self.web === web, self.connection == .ready, !self.live,
                          self.sawSpeech, self.fixtureStart, self.activity.input == .off,
                          !self.window.isVisible, web.window === self.hud,
                          self.service?.isRunning == true, let result, result["clean"] as? Bool == true,
                          JSONSerialization.isValidJSONObject(result),
                          let data = try? JSONSerialization.data(withJSONObject: result, options: .sortedKeys),
                          data.count <= 1024 else { return self.exitTest(false) }
                    self.trialReport = data
                    self.trialFailure = "child"
                    self.exitTest(true)
                }
            } else if test {
                switch smokePhase {
                case .first:
                    checkPreview(web, restarted: false)
                case .restarting(let previous):
                    guard let active = session, active.token != previous, !active.panel.live,
                          !active.panel.voice, !lifecycle.requiresPreview, setup.isEnabled,
                          service?.isRunning == true else { return exitTest(false) }
                    checkPreview(web, restarted: true)
                default: exitTest(false)
                }
            }
        case .disconnected:
            if test { return exitTest(false) }
            cancelVoiceStart()
            receivedActivity = false
            activity = .idle
            updateHUD()
            hideLaunchHint()
            state.stringValue = "Disconnected. Choose Reconnect or restart preview."
            state.toolTip = state.stringValue
        case .invalid: failed("Couldn’t verify the control panel. The session was closed. Restart preview.")
        case .starting: break
        }
    }

    // Only --smoke-test enters here. Exercise the normal page controls in
    // WebKit's isolated world. No page hooks, socket access or device input.
    private func checkPreview(_ webView: WKWebView, restarted: Bool) {
        guard test, !live, session?.panel.voice == false, session?.panel.remote == false,
              connection == .ready, webView === web else { return exitTest(false) }
        let exercise = """
        const el = id => document.getElementById(id);
        const visible = node => node && node.getClientRects().length > 0 &&
          getComputedStyle(node).visibility === "visible";
        const safe = () => !location.hash && el("connection").classList.contains("online") &&
          el("connection").dataset.remote === "false" && el("mode").textContent === "Preview only" &&
          el("model").textContent === "Local commands" && el("task-toggle").hidden &&
          el("speaker").disabled && el("approval").hidden && el("notice").hidden;
        const idle = () => el("status").textContent === "Keyboard mode";
        const draft = el("text"), stream = el("stream"), steps = el("steps"), log = el("messages");
        const fresh = () => safe() && idle() && !draft.value && !stream.checked &&
          !steps.childElementCount && !log.childElementCount && el("tentative").hidden &&
          !el("waiting").hidden && !el("examples").hidden && el("metrics").hidden;
        if (!fresh()) return false;
        if (restarted) {
          // Allow queued UI updates to land before accepting the new session.
          await new Promise(resolve => setTimeout(resolve, 150));
          return fresh();
        }
        const deadline = performance.now() + 6500;
        async function waitFor(condition) {
          while (safe() && performance.now() < deadline) {
            if (condition()) return true;
            await new Promise(resolve => setTimeout(resolve, 25));
          }
          return false;
        }
        function type(text) {
          draft.value = text;
          draft.dispatchEvent(new Event("input", { bubbles: true }));
        }
        const partial = text => draft.value === text && log.lastElementChild?.matches(".user.partial") &&
          log.lastElementChild.querySelector("p").textContent === text;
        const receipt = (row, label, early) => visible(row) && row.matches("li.done") &&
          row.querySelector("strong").textContent === label &&
          row.querySelector("p").textContent === "Preview only. No desktop changes." &&
          row.querySelector("small").textContent.startsWith("Previewed") &&
          row.querySelector("small").textContent.includes("Early") === early;
        const launch = "Open Calculator", lead = "Open Calculator and";
        const request = "Open Calculator and move it left and explain gravity";
        const answer = "Check Desktop actions for the window request. Connect a conversation model to answer the question.";
        stream.click();
        if (draft.disabled || !stream.checked) return false;
        type(launch);
        if (!await waitFor(() => partial(launch) && !el("tentative").hidden)) return false;
        if (steps.childElementCount || log.childElementCount !== 1) return false;
        type(lead);
        if (!await waitFor(() => partial(lead) && receipt(steps.firstElementChild, launch, true))) return false;
        const first = steps.firstElementChild;
        if (steps.childElementCount !== 1 || log.childElementCount !== 1) return false;
        type(request);
        el("send").click();
        const complete = () => steps.childElementCount === 2 && steps.firstElementChild === first &&
          receipt(first, launch, true) && receipt(steps.lastElementChild, "Move Calculator to the left", false) &&
          log.firstElementChild?.matches(".user:not(.partial):not(.cut)") &&
          log.firstElementChild.querySelector("p").textContent === request &&
          log.children[1]?.matches(".assistant:not(.partial):not(.cut)") && visible(log.children[1]) &&
          log.children[1].querySelector("p").textContent === answer;
        if (!await waitFor(() => idle() && complete() && log.childElementCount === 2 && !draft.value)) return false;

        // Interrupt a new proposal with the actual panel Stop control.
        // A stale reply, third launch or hidden pending proposal fails.
        type(launch);
        if (!await waitFor(() => partial(launch) && !el("tentative").hidden)) return false;
        if (!visible(el("stop")) || el("stop").disabled) return false;
        el("stop").click();
        const cut = log.lastElementChild;
        return safe() && idle() && complete() && log.childElementCount === 3 &&
          cut.matches(".user.cut:not(.partial)") && el("tentative").hidden &&
          getComputedStyle(cut.querySelector(".author"), "::after").content.includes("Interrupted");
        """
        webView.callAsyncJavaScript(exercise, arguments: ["restarted": restarted], in: nil, in: .defaultClient) {
            [weak self, weak webView] result in
            guard let self, let webView, webView === self.web, !self.exiting else { return }
            guard case .success(let ok) = result, ok as? Bool == true, self.connection == .ready,
                  self.receivedActivity, !self.debugOpen, !self.window.isVisible,
                  webView.window === self.hud, self.hud.isVisible, !self.hud.canBecomeKey else {
                return self.exitTest(false)
            }
            if restarted {
                self.smokePhase = .stoppingSecond
                self.stop()
            } else {
                // Round-trip the same live client through the diagnostic
                // host without ordering a debug window over the desktop.
                self.debugOpen = true
                self.mountController(webView)
                guard webView.window === self.window else { return self.exitTest(false) }
                self.hideDebug()
                guard self.web === webView, webView.window === self.hud else { return self.exitTest(false) }
                self.checkAudio(webView)
            }
        }
    }

    private func checkAudio(_ webView: WKWebView) {
        let check = """
        if (!document.querySelector('#connection.online') || location.hash ||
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
        webView.callAsyncJavaScript(check, arguments: [:], in: nil, in: .page) { [weak self, weak webView] result in
            guard let self, let webView, webView === self.web else { return }
            guard case .success(let ready) = result, ready as? Bool == true else { return self.exitTest(false) }
            self.smokePhase = .stoppingFirst
            self.requestSetup(.diagnostics)
            // A second command during the receipt must not replace the
            // original dialog, enqueue a second stop or enter a modal loop.
            self.requestSetup(.settings)
            guard self.pendingSetup == .diagnostics, self.shield?.superview === self.area,
                  self.stopRequests.count == 1 else { return self.exitTest(false) }
        }
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard sender === window, !exiting else { return true }
        hideDebug()
        return false
    }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        hud?.orderFrontRegardless()
        return false
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if !exiting {
            exiting = true
            shutDown()
            lifetime.retiring.notify(queue: .main) { sender.reply(toApplicationShouldTerminate: true) }
        }
        return .terminateLater
    }
    func applicationWillTerminate(_ notification: Notification) {
        hud?.dispose()
        for observer in observers { workspace.removeObserver(observer) }
        observers.removeAll()
        shutDown()
    }
}

@main
struct DesktopApplication {
    // A Launch Services child does not share the bridge's process group.
    // Observe the exact bridge process even if its own launch times out
    // or the connecting terminal goes away before READY.
    @MainActor private static func monitorBridge() -> DispatchSourceProcess? {
        let args = Array(CommandLine.arguments.dropFirst())
        let raw = ProcessInfo.processInfo.environment["RT_BRIDGE_PID"]
        let path = ProcessInfo.processInfo.environment["RT_BRIDGE_SOCKET"]
        guard path != nil || raw != nil || args.contains("--bridge-probe") || args.contains("--bridge-session")
        else { return nil }
        guard args == ["--bridge-probe"] || args == ["--bridge-session"] || args == ["--voice-preview"],
              path != nil,
              let raw, let pid = pid_t(raw), pid > 1, pid != getpid() else { exit(2) }
        let expected = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/LaunchBridge")
        let watcher = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .global())
        watcher.setEventHandler {
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) { exit(5) }
            RunLoop.main.perform(inModes: [.default, .modalPanel]) {
                MainActor.assumeIsolated {
                    if NSApp.modalWindow != nil { NSApp.abortModal() }
                    NSApp.terminate(nil)
                }
            }
        }
        watcher.activate()
        var actual = [CChar](repeating: 0, count: 4096)
        guard let path = realpath(expected.path, nil) else { exit(2) }
        defer { free(path) }
        guard proc_pidpath(pid, &actual, UInt32(actual.count)) > 0,
              let ownerPath = String(validatingUTF8: actual),
              String(validatingUTF8: path) == ownerPath else { exit(2) }
        return watcher
    }

    @MainActor static func main() {
        let owner = monitorBridge()
        defer { owner?.cancel() }
        if CommandLine.arguments.contains("--voice-preview") &&
           Array(CommandLine.arguments.dropFirst()) != ["--voice-preview"] { exit(2) }
        if Array(CommandLine.arguments.dropFirst()) == ["--check-access"] { accessReport() }
        if Array(CommandLine.arguments.dropFirst()) == ["--check-screen-access"] {
            // Launch Services can attribute access differently from a shell.
            // Never request a grant, start a helper or capture a frame here.
            guard #available(macOS 14, *) else { exit(3) }
            let allowed = CGPreflightScreenCaptureAccess()
            let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "Unknown"
            print("Build \(build) | Screen Recording \(allowed ? "allowed" : "needed")")
            exit(allowed ? 0 : 1)
        }
        if CommandLine.arguments.dropFirst().contains("--reviewed-mail") {
            guard Array(CommandLine.arguments.dropFirst()) == ["--reviewed-mail"] else { exit(1) }
            ReviewedMail.run()
        }
        if Array(CommandLine.arguments.dropFirst()) == ["--reviewed-frame"] { VisionFrame.run() }
        if Array(CommandLine.arguments.dropFirst()) == ["--reviewed-button-frame"] { VisionFrame.run(button: true) }
        let application = NSApplication.shared
        let desktop = Desktop()
        if CommandLine.arguments.contains("--bridge-probe") {
            _ = application.setActivationPolicy(.prohibited)
            DispatchQueue.global().asyncAfter(deadline: .now() + 10) { exit(5) }
        } else {
            _ = application.setActivationPolicy(.accessory)
        }
        application.delegate = desktop
        withExtendedLifetime(desktop) { application.run() }
    }
}
