// LaunchBridge [--probe|--voice-preview] /absolute/Realtime Desktop.app
// Voice: no app arguments. Keep a private, empty stdin pipe open for the
// session. READY requires the authenticated, remote WebKit preview panel.
// Probe: no secrets, no activation. Verify the signed launcher started,
// finished launching and closed on request, without starting a helper.
// NSWorkspace does not relay the launched program's output or exit status.
import AppKit
import CryptoKit
import Darwin
import Security

private let bundleID = "com.cdreetz.RealtimeDesktop"
private let emptyFlags = SecCSFlags(rawValue: 0)
private let offline = SecCSFlags(rawValue: 1 << 29) // kSecCSNoNetworkAccess

// Foundation may strip /private from a temporary directory. Compare the
// same physical names as proc_pidpath and Python's Path.resolve instead.
private func physical(_ url: URL?) -> String? {
    guard let url, url.isFileURL, let path = realpath(url.path, nil) else { return nil }
    defer { free(path) }
    return String(validatingUTF8: path)
}

private func hashOfCode(_ code: SecStaticCode) -> Data? {
    var info: CFDictionary?
    guard SecCodeCopySigningInformation(code, emptyFlags, &info) == errSecSuccess,
          let fields = info as? [String: Any] else { return nil }
    return fields[kSecCodeInfoUnique as String] as? Data
}

private func verifiedHash(_ url: URL, id: String) -> Data? {
    var code: SecStaticCode?
    var requirement: SecRequirement?
    // kSecCSCheckNestedCode | kSecCSStrictValidate, with networking disabled.
    let strict = SecCSFlags(rawValue: offline.rawValue | (1 << 3) | (1 << 4))
    guard physical(url) == url.path,
          SecStaticCodeCreateWithPath(url as CFURL, emptyFlags, &code) == errSecSuccess,
          let code,
          SecRequirementCreateWithString("identifier \"\(id)\"" as CFString,
                                         emptyFlags, &requirement) == errSecSuccess,
          let requirement,
          SecStaticCodeCheckValidity(code, strict, requirement) == errSecSuccess else { return nil }
    return hashOfCode(code)
}

private func liveHash(_ pid: pid_t) -> Data? {
    let guest = [kSecGuestAttributePid as String: NSNumber(value: pid)] as CFDictionary
    var code: SecCode?
    var image: SecStaticCode?
    guard pid > 1, SecCodeCopyGuestWithAttributes(nil, guest, emptyFlags, &code) == errSecSuccess,
          let code, SecCodeCheckValidity(code, offline, nil) == errSecSuccess,
          SecCodeCopyStaticCode(code, emptyFlags, &image) == errSecSuccess,
          let image else { return nil }
    return hashOfCode(image)
}

private struct Target {
    let bundle, executable: URL
    let hash: Data

    init?(_ path: String, probe: Bool) {
        let app = URL(fileURLWithPath: path, isDirectory: true)
        let helpers = app.appendingPathComponent("Contents/Helpers")
        let bridge = helpers.appendingPathComponent("LaunchBridge")
        let launcher = app.appendingPathComponent("Contents/MacOS/RealtimeDesktop")
        var actual = [CChar](repeating: 0, count: 4096)
        guard path.hasPrefix("/"), physical(app) == path,
              app.lastPathComponent == "Realtime Desktop.app",
              proc_pidpath(getpid(), &actual, UInt32(actual.count)) > 0,
              String(validatingUTF8: actual) == bridge.path,
              let info = Bundle(url: app)?.infoDictionary,
              info["CFBundleIdentifier"] as? String == bundleID,
              info["CFBundleExecutable"] as? String == launcher.lastPathComponent,
              info["RTLaunchBridge"] as? Bool == true,
              info["RTBridgePanelReady"] as? Bool == true,
              physical(launcher) == launcher.path,
              let own = verifiedHash(bridge, id: bundleID + ".bridge"), liveHash(getpid()) == own,
              verifiedHash(helpers.appendingPathComponent("realtime-desktop"),
                           id: bundleID + ".helper") != nil,
              let signed = verifiedHash(app, id: bundleID) else { return nil }
        // Launch Services ignores arguments from sandboxed callers. Never
        // risk turning a noninteractive check into an ordinary app launch.
        if probe {
            guard let task = SecTaskCreateFromSelf(nil),
                  SecTaskCopyValueForEntitlement(task, "com.apple.security.app-sandbox" as CFString,
                                                 nil) as? Bool != true,
                  ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] == nil,
                  getxattr(path, "com.apple.quarantine", nil, 0, 0, 0) < 0,
                  errno == ENOATTR else { return nil }
        }
        bundle = app
        executable = launcher
        hash = signed
    }

    func matches(_ app: NSRunningApplication) -> Bool {
        app.processIdentifier > 1 && app.processIdentifier != getpid() &&
            app.bundleIdentifier == bundleID && physical(app.bundleURL) == bundle.path &&
            physical(app.executableURL) == executable.path
    }

    func conflicts(_ app: NSRunningApplication, probe: Bool) -> Bool {
        guard app.processIdentifier != getpid(), !app.isTerminated,
              app.bundleIdentifier == bundleID || app.executableURL?.lastPathComponent == "RealtimeDesktop"
        else { return false }
        guard probe, let url = app.bundleURL, let binary = app.executableURL else { return true }
        return physical(url) == bundle.path || physical(binary) == executable.path
    }
}

private func voiceEnvironment() -> [String: String]? {
    let env = ProcessInfo.processInfo.environment
    func matches(_ value: String, _ pattern: String) -> Bool {
        value.range(of: pattern, options: .regularExpression) != nil
    }
    guard let base = env["RT_REMOTE_BASE_URL"],
          matches(base, #"\Ahttp://127\.0\.0\.1:[1-9][0-9]{0,4}/v1\z"#),
          let port = URL(string: base)?.port, port <= 65535,
          let key = env["RT_REMOTE_API_KEY"], matches(key, #"\A[0-9a-fA-F]{64}\z"#),
          let model = env["RT_REMOTE_MODEL"], matches(model, #"\A[A-Za-z0-9_./:-]{1,128}\z"#)
    else { return nil }
    var result = ["RT_REMOTE_BASE_URL": base, "RT_REMOTE_API_KEY": key, "RT_REMOTE_MODEL": model]
    if let tasks = env["RT_REMOTE_TASKS"] {
        guard tasks == "server" else { return nil }
        result["RT_REMOTE_TASKS"] = tasks
    }
    if let profile = env["RT_REMOTE_PROFILE"] {
        guard matches(profile, #"\Aprime-(?:hosted-|vision-)?(?:small|base)-en-v1\z"#),
              !profile.hasPrefix("prime-vision-") || model == "qwen" else { return nil }
        result["RT_REMOTE_PROFILE"] = profile
    }
    if let forecasts = env["RT_FORECASTS"] {
        guard forecasts == "0" || forecasts == "1" else { return nil }
        result["RT_FORECASTS"] = forecasts
    }
    return result
}

@main @MainActor
private final class LaunchBridge {
    private let target: Target
    private let probe: Bool
    private let trial: Bool
    private var isolated: Bool { probe || trial }
    private var listener: DispatchSourceRead?
    private var peer: (FileHandle, pid_t)?
    private var request: Data?
    private var delivering = false
    private let parent = getppid()
    private var signals: [DispatchSourceSignal] = []
    private var pipe: DispatchSourceRead?
    private var running: NSRunningApplication?
    private var termination: NSKeyValueObservation?
    private var startup: NSKeyValueObservation?
    private let launchTimeout = DispatchWorkItem { exit(5) }
    private var ready = false
    private var closing = false
    private var failed = false

    private init(_ target: Target, probe: Bool, trial: Bool) {
        self.target = target
        self.probe = probe
        self.trial = trial
    }

    private var connected: Bool {
        var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        return parent > 1 && getppid() == parent && poll(&fd, 1, 0) == 0
    }

    private func stop() {
        guard !closing else { return }
        closing = true
        pipe?.cancel()
        listener?.cancel()
        // EOF can precede the completion handler. Wait for that exact
        // instance, never look up a process by name or signal a PID.
        DispatchQueue.global().asyncAfter(deadline: .now() + 5) { exit(5) }
        if let app = running { quit(app) }
    }

    private func quit(_ app: NSRunningApplication) {
        if app.isTerminated { exit(failed ? 1 : 0) }
        guard running == app, target.matches(app),
              NSRunningApplication(processIdentifier: app.processIdentifier) == app,
              liveHash(app.processIdentifier) == target.hash else { exit(4) }
        if !app.terminate() { exit(app.isTerminated && !failed ? 0 : 5) }
    }

    private func opened(_ app: NSRunningApplication?, since: Date, previous: Set<pid_t>) {
        guard let app, !previous.contains(app.processIdentifier), target.matches(app),
              let date = app.launchDate, date >= since, !app.isTerminated,
              liveHash(app.processIdentifier) == target.hash else { exit(4) }
        running = app
        termination = app.observe(\.isTerminated, options: [.initial, .new]) { [weak self] child, _ in
            guard child.isTerminated else { return }
            DispatchQueue.main.async {
                guard let self, self.running == child else { return }
                exit(self.failed || !self.ready ? 1 : 0)
            }
        }
        if closing { quit(app); return }
        startup = app.observe(\.isFinishedLaunching, options: [.initial, .new]) { [weak self] child, _ in
            guard child.isFinishedLaunching else { return }
            DispatchQueue.main.async { self?.started(child) }
        }
    }

    private func started(_ app: NSRunningApplication) {
        guard !delivering, !closing, running == app, app.isFinishedLaunching,
              let (channel, pid) = peer, let packet = request else { return }
        guard app.processIdentifier == pid, !app.isTerminated, target.matches(app),
              liveHash(pid) == target.hash else { exit(4) }
        guard isolated || connected else { stop(); return }
        delivering = true
        request = nil
        peer = nil
        // Launch Services receives only the socket name and bridge PID.
        // Release the session configuration only to this new signed peer.
        DispatchQueue.global(qos: .userInitiated).async {
            guard BridgeWire.send(channel, packet),
                  BridgeWire.receive(channel, limit: 6, timeout: 12000) == BridgeWire.ready
            else { exit(6) }
            DispatchQueue.main.async { self.confirmed(app, channel) }
        }
    }

    private func confirmed(_ app: NSRunningApplication, _ channel: FileHandle) {
        guard !ready, !closing, running == app else { return }
        guard !app.isTerminated, target.matches(app),
              liveHash(app.processIdentifier) == target.hash else { exit(4) }
        launchTimeout.cancel()
        if trial {
            // The signed app discloses only scalar metrics after retiring
            // its helper. Acknowledge before allowing it to exit.
            DispatchQueue.global().asyncAfter(deadline: .now() + 42) { exit(5) }
            DispatchQueue.global().async {
                guard let data = BridgeWire.receive(channel, limit: 1024, timeout: 39000),
                      let object = try? JSONSerialization.jsonObject(with: data) as? [String: NSNumber],
                      Set(object.keys) == Set(["transcript_ms", "open_ms", "place_ms", "final_ms",
                                               "answer_ms", "pcm_ms", "followup_ms", "stop_ms",
                                               "recognized", "on_topic", "interrupted", "clean"])
                else { exit(6) }
                DispatchQueue.main.async {
                    do {
                        let output = try JSONSerialization.data(withJSONObject: object, options: .sortedKeys)
                        try FileHandle.standardOutput.write(contentsOf: Data("VOICE_PREVIEW ".utf8) + output + Data([10]))
                    } catch { exit(6) }
                    self.ready = true
                    if !BridgeWire.send(channel, BridgeWire.acknowledged) { exit(6) }
                }
            }
            return
        }
        ready = true
        if probe { stop(); return }
        if NSWorkspace.shared.runningApplications.contains(where: {
            $0 != app && target.conflicts($0, probe: false)
        }) {
            failed = true
            stop()
            return
        }
        guard connected else { stop(); return }
        do { try FileHandle.standardOutput.write(contentsOf: Data("READY\n".utf8)) }
        catch {
            failed = true
            stop()
        }
    }

    private func start() {
        DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(probe ? 9 : 12),
                                          execute: launchTimeout)
        let config = NSWorkspace.OpenConfiguration()
        config.createsNewApplicationInstance = true
        config.allowsRunningApplicationSubstitution = false
        config.promptsUserIfNeeded = false
        config.addsToRecentItems = false
        // The voice indicator is nonactivating. Preserve the user's target.
        config.activates = false
        var configuration: [String: String]
        var fixture: Data?
        if probe {
            // A permission check starts the Rust helper before registering
            // with AppKit. Launch Services can then return the helper itself.
            config.arguments = ["--bridge-probe"]
            // Construct the private preview config in memory. No helper
            // starts and no connection is attempted during this probe.
            configuration = ["RT_REMOTE_MODEL": "qwen", "RT_REMOTE_BASE_URL": "http://127.0.0.1:1/v1",
                             "RT_REMOTE_API_KEY": String(repeating: "0", count: 64),
                             "RT_REMOTE_PROFILE": "prime-vision-small-en-v1", "RT_FORECASTS": "0"]
        } else if trial {
            var meta = stat()
            let env = ProcessInfo.processInfo.environment
            guard fstat(STDIN_FILENO, &meta) == 0,
                  meta.st_mode & mode_t(S_IFMT) == mode_t(S_IFREG), meta.st_size == 208022,
                  var safe = voiceEnvironment(), safe["RT_FORECASTS"] == "0",
                  safe["RT_REMOTE_PROFILE"] == "prime-vision-small-en-v1",
                  safe["RT_REMOTE_TASKS"] == nil, let home = env["HOME"], home.hasPrefix("/"),
                  env["RT_STATE_DIR"] == home + "/tasks" else { exit(2) }
            let bytes = FileHandle.standardInput.readData(ofLength: 208023)
            guard bytes.count == 208022, SHA256.hash(data: bytes).map({ String(format: "%02x", $0) }).joined()
                == "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12" else { exit(2) }
            safe["HOME"] = home
            safe["RT_STATE_DIR"] = home + "/tasks"
            configuration = safe
            fixture = bytes
            config.arguments = ["--voice-preview"]
        } else {
            var meta = stat()
            guard fstat(STDIN_FILENO, &meta) == 0,
                  meta.st_mode & mode_t(S_IFMT) == mode_t(S_IFIFO),
                  connected, let env = voiceEnvironment() else { exit(2) }
            config.arguments = ["--bridge-session"]
            configuration = env
            let source = DispatchSource.makeReadSource(fileDescriptor: STDIN_FILENO, queue: .main)
            source.setEventHandler { [weak self] in self?.stop() }
            source.resume()
            pipe = source
            signal(SIGPIPE, SIG_IGN)
            for sig in [SIGHUP, SIGTERM, SIGINT] {
                signal(sig, SIG_IGN)
                let watcher = DispatchSource.makeSignalSource(signal: sig, queue: .main)
                watcher.setEventHandler { [weak self] in self?.stop() }
                watcher.resume()
                signals.append(watcher)
            }
        }
        guard let receiver = BridgePeer.listen(),
              let packet = try? JSONEncoder().encode(BridgeRequest(configuration: configuration, fixture: fixture)),
              packet.count <= BridgeWire.maxRequest else { exit(2) }
        request = packet
        config.environment = ["RT_BRIDGE_PID": String(getpid()), "RT_BRIDGE_SOCKET": receiver.path]
        let source = DispatchSource.makeReadSource(fileDescriptor: receiver.fd, queue: .main)
        source.setCancelHandler { receiver.closeListener() }
        source.setEventHandler { [weak self] in
            guard let self, self.peer == nil, !self.delivering, !self.closing,
                  let client = receiver.take() else { return }
            self.peer = client
            self.listener?.cancel()
            if let app = self.running { self.started(app) }
        }
        listener = source
        source.resume()
        let since = Date()
        let existing = NSWorkspace.shared.runningApplications
        let previous = Set(existing.map(\.processIdentifier))
        guard !existing.contains(where: {
            target.conflicts($0, probe: isolated)
        }) else { exit(3) }
        guard isolated || connected else { exit(2) }
        NSWorkspace.shared.openApplication(at: target.bundle, configuration: config) { app, _ in
            DispatchQueue.main.async { self.opened(app, since: since, previous: previous) }
        }
    }

    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        let probe = args.first == "--probe"
        let trial = args.first == "--voice-preview"
        guard args.count == (probe || trial ? 2 : 1), let path = args.last,
              let target = Target(path, probe: probe || trial) else { exit(2) }
        let bridge = LaunchBridge(target, probe: probe, trial: trial)
        bridge.start()
        withExtendedLifetime(bridge) { RunLoop.main.run() }
        exit(1)
    }
}
