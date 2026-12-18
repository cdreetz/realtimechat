// Standalone executable in Contents/Helpers. LaunchBridge [--probe] /absolute/Realtime Desktop.app
// Voice: no app arguments. Keep a private, empty stdin pipe open for the
// session. READY means Launch Services returned the verified new process.
// Probe: no secrets, no activation. Verify the signed launcher started,
// finished launching and closed on request, without starting a helper.
// NSWorkspace does not relay the launched program's output or exit status.
import AppKit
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

    private init(_ target: Target, probe: Bool) {
        self.target = target
        self.probe = probe
    }

    private var connected: Bool {
        var fd = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        return parent > 1 && getppid() == parent && poll(&fd, 1, 0) == 0
    }

    private func stop() {
        guard !closing else { return }
        closing = true
        pipe?.cancel()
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
        guard !ready, !closing, running == app else { return }
        guard !app.isTerminated, target.matches(app),
              liveHash(app.processIdentifier) == target.hash else { exit(4) }
        ready = true
        launchTimeout.cancel()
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
        config.activates = !probe
        if probe {
            // A permission check starts the Rust helper before registering
            // with AppKit. Launch Services can then return the helper itself.
            config.arguments = ["--bridge-probe"]
            config.environment = ["RT_BRIDGE_PID": String(getpid())]
        } else {
            var meta = stat()
            guard fstat(STDIN_FILENO, &meta) == 0,
                  meta.st_mode & mode_t(S_IFMT) == mode_t(S_IFIFO),
                  connected, let env = voiceEnvironment() else { exit(2) }
            config.arguments = ["--bridge-session"]
            config.environment = env.merging(["RT_BRIDGE_PID": String(getpid())]) { _, value in value }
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
        let since = Date()
        let existing = NSWorkspace.shared.runningApplications
        let previous = Set(existing.map(\.processIdentifier))
        guard !existing.contains(where: {
            target.conflicts($0, probe: probe)
        }) else { exit(3) }
        guard probe || connected else { exit(2) }
        NSWorkspace.shared.openApplication(at: target.bundle, configuration: config) { app, _ in
            DispatchQueue.main.async { self.opened(app, since: since, previous: previous) }
        }
    }

    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        let probe = args.first == "--probe"
        guard args.count == (probe ? 2 : 1), let path = args.last,
              let target = Target(path, probe: probe) else { exit(2) }
        let bridge = LaunchBridge(target, probe: probe)
        bridge.start()
        withExtendedLifetime(bridge) { RunLoop.main.run() }
        exit(1)
    }
}
