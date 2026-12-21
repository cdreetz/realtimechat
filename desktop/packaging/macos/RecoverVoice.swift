// xcrun swift -swift-version 5 RecoverVoice.swift [--check] /private/request.json
// Only the interactive shortcut can ask to quit its verified competitors.
import AppKit
import Darwin
import Security

private let bundleID = "com.cdreetz.RealtimeDesktop"
private let flags = SecCSFlags(rawValue: 0)
private let offline = SecCSFlags(rawValue: 1 << 29) // kSecCSNoNetworkAccess

private func validBuild(_ value: String) -> Bool {
    (1...12).contains(value.utf8.count) && value.first != "0" &&
        value.utf8.allSatisfy { (48...57).contains($0) }
}

private struct Request: Decodable {
    let selected: String
    let copies: [Copy]

    struct Snapshot: Equatable {
        let device: dev_t
        let inode: ino_t
        let created: TimeInterval
        let bytes: Data
    }

    static func read(_ path: String) -> (Request, Snapshot)? {
        guard path.hasPrefix("/"), getuid() == geteuid(), geteuid() != 0 else { return nil }
        let url = URL(fileURLWithPath: path)
        let dir = open(url.deletingLastPathComponent().path, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)
        guard dir >= 0 else { return nil }
        defer { close(dir) }
        var info = stat()
        guard fstat(dir, &info) == 0, info.st_uid == geteuid(), info.st_mode & 0o7777 == 0o700 else { return nil }
        let fd = openat(dir, url.lastPathComponent, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        guard fstat(fd, &info) == 0, info.st_uid == geteuid(), info.st_nlink == 1,
              info.st_mode == mode_t(S_IFREG) | 0o600, (1...65536).contains(info.st_size),
              let data = try? FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: 65537),
              data.count == info.st_size,
              let request = try? JSONDecoder().decode(Self.self, from: data),
              validBuild(request.selected), (1...8).contains(request.copies.count),
              Set(request.copies.map(\.pid)).count == request.copies.count else { return nil }
        let birth = info.st_birthtimespec
        let created = Double(birth.tv_sec) + Double(birth.tv_nsec) / 1_000_000_000
        return (request, Snapshot(device: info.st_dev, inode: info.st_ino, created: created, bytes: data))
    }
}

private struct Copy: Decodable {
    let pid: pid_t
    let executable: String
    let build: String
    let started_ns: UInt64

    var bundle: URL {
        URL(fileURLWithPath: executable).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
    }

    func eligible() -> Bool {
        let dist = URL(fileURLWithPath: #filePath).resolvingSymlinksInPath()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("dist")
        let home = FileManager.default.homeDirectoryForCurrentUser
        var roots = [dist, dist.appendingPathComponent("Mac Build \(build)"),
                     home.appendingPathComponent("Applications")]
        #if RT_FINDER_STARTER
        roots.append(home.appendingPathComponent("Library/Application Support/Realtime Voice/Build \(build)/Mac Build \(build)"))
        #endif
        guard validBuild(build), executable.rangeOfCharacter(from: .controlCharacters) == nil,
              roots.contains(where: { $0.path + "/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop" == executable }),
              let path = realpath(executable, nil) else { return false }
        defer { free(path) }
        return String(validatingUTF8: path) == executable
    }

    // The same kernel birth timestamp as try_voice.process_record, never argv.
    func sameProcess() -> Bool {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        var path = [CChar](repeating: 0, count: 4096)
        guard pid > 1, pid != getpid(), started_ns > 0,
              proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
              info.pbi_pid == UInt32(pid), info.pbi_uid == geteuid(),
              info.pbi_start_tvsec == started_ns / 1_000_000_000,
              info.pbi_start_tvusec * 1000 == started_ns % 1_000_000_000,
              proc_pidpath(pid, &path, UInt32(path.count)) > 0 else { return false }
        return String(validatingUTF8: path) == executable
    }

    func signedIdentity() -> Data? {
        let guest = [kSecGuestAttributePid as String: NSNumber(value: pid)] as CFDictionary
        var code: SecCode?
        var image: SecStaticCode?
        var info: CFDictionary?
        guard SecCodeCopyGuestWithAttributes(nil, guest, flags, &code) == errSecSuccess,
              let code, SecCodeCheckValidity(code, offline, nil) == errSecSuccess,
              SecCodeCopyStaticCode(code, flags, &image) == errSecSuccess, let image,
              SecCodeCopySigningInformation(image, flags, &info) == errSecSuccess,
              let fields = info as? [String: Any],
              fields[kSecCodeInfoIdentifier as String] as? String == bundleID,
              let plist = fields[kSecCodeInfoPList as String] as? [String: Any],
              plist["CFBundleIdentifier"] as? String == bundleID,
              plist["CFBundleVersion"] as? String == build,
              plist["CFBundleExecutable"] as? String == "RealtimeDesktop" else { return nil }
        return fields[kSecCodeInfoUnique as String] as? Data
    }
}

@MainActor private struct Target {
    let copy: Copy
    let app: NSRunningApplication
    let hash: Data

    init?(_ copy: Copy) {
        guard copy.eligible(), copy.sameProcess(),
              let app = NSRunningApplication(processIdentifier: copy.pid),
              let hash = copy.signedIdentity() else { return nil }
        self.copy = copy
        self.app = app
        self.hash = hash
        guard current() else { return nil }
    }

    func current() -> Bool {
        copy.sameProcess() && app.isFinishedLaunching && !app.isTerminated &&
            app.bundleIdentifier == bundleID && app.bundleURL?.path == copy.bundle.path &&
            app.executableURL?.path == copy.executable &&
            NSRunningApplication(processIdentifier: copy.pid) == app
    }

    func unchanged() -> Bool {
        copy.sameProcess() && copy.eligible() && copy.signedIdentity() == hash && current()
    }
}

@MainActor private func consent(_ request: Request) -> Bool {
    let app = NSApplication.shared
    guard app.setActivationPolicy(.accessory) else { return false }
    let dialog = NSAlert()
    dialog.messageText = "Quit these Realtime Desktop copies and continue with Build \(request.selected)?"
    dialog.informativeText = """
    Quitting ends the sessions below. Unsaved drafts may be lost. Choose Cancel to save your work first.

    Continuing can automatically request one billed Prime GPU for up to 45 minutes.
    """
    let list = NSTextView.scrollableTextView()
    list.frame = NSRect(x: 0, y: 0, width: 410, height: min(260, CGFloat(request.copies.count) * 88))
    guard let text = list.documentView as? NSTextView else { return false }
    text.isEditable = false
    text.font = .systemFont(ofSize: 12)
    text.string = request.copies.map { "Build \($0.build) · PID \($0.pid)\n\($0.bundle.path)" }
        .joined(separator: "\n\n")
    dialog.accessoryView = list
    dialog.addButton(withTitle: "Cancel").keyEquivalent = "\r"
    let quit = dialog.addButton(withTitle: "Quit and Continue")
    quit.keyEquivalent = ""
    quit.hasDestructiveAction = true
    app.activate(ignoringOtherApps: true)
    return dialog.runModal() == .alertSecondButtonReturn
}

@MainActor private func run() -> Int32 {
    let caller = getppid()
    let clock = ContinuousClock()
    let start = clock.now
    let args = CommandLine.arguments.dropFirst()
    let check = args.first == "--check"
    guard args.count == (check ? 2 : 1), let path = args.last,
          let (request, original) = Request.read(path) else { return 2 }
    let targets = request.copies.compactMap { Target($0) }
    guard targets.count == request.copies.count else { return 2 }
    if check {
        print("VERIFIED")
        return 0
    }
    // Include interpreter startup in the budget. The continuous clock also
    // expires across sleep. Python removes the private file on timeout, even
    // if xcrun left an intermediate driver between us and the shortcut.
    let age = Date().timeIntervalSince1970 - original.created
    guard (0..<150).contains(age) else { return 2 }
    let deadline = start.advanced(by: .seconds(150 - age))
    func active() -> Bool {
        Request.read(path)?.1 == original && caller > 1 && getppid() == caller &&
            clock.now < deadline
    }
    guard active() else { return 2 }
    guard consent(request) else { return 3 }
    // Check the whole set before any quit, then each original instance again.
    guard active(), targets.allSatisfy({ $0.unchanged() }) else { return 2 }
    for target in targets {
        guard target.unchanged(), active(), target.app.terminate() else { return 2 }
    }
    print("QUIT")
    return 0
}

exit(MainActor.assumeIsolated { run() })
