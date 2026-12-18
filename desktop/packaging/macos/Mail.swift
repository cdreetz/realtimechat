import AppKit
import Darwin
import Security

/// One request from the bundled helper, only after the user approves a
/// sender. No arguments, browser automation, message access or response.
enum ReviewedMail {
    static let bundleID = "com.google.Chrome"
    static let chrome = URL(fileURLWithPath: "/Applications/Google Chrome.app", isDirectory: true)

    static let requirement: SecRequirement? = {
        let expression = #"identifier "com.google.Chrome" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = EQHXZ8M8AV"#
        var requirement: SecRequirement?
        guard SecRequirementCreateWithString(expression as CFString, SecCSFlags(rawValue: 0),
                                             &requirement) == errSecSuccess else { return nil }
        return requirement
    }()

    private static func verified(_ app: MailPlatform.Browser) -> Bool {
        let pid = app.processIdentifier
        guard pid > 1, !app.isTerminated, app.bundleIdentifier == bundleID,
              let path = MailPlatform.executable(pid) else { return false }
        // Match the Rust host's two possible paths. The clone directory
        // can be user-writable, so both paths require a live signature.
        let clone = #"\A/private/var/folders/[a-zA-Z0-9_]+/[a-zA-Z0-9_]+/X/com\.google\.Chrome\.code_sign_clone/code_sign_clone\.[a-zA-Z0-9_]+/Google Chrome\.app\.bundle/Contents/MacOS/Google Chrome\z"#
        guard path == chrome.appendingPathComponent("Contents/MacOS/Google Chrome").path ||
                path.range(of: clone, options: .regularExpression) != nil else { return false }
        return MailPlatform.signedChrome(pid)
    }

    private static func destination(_ input: FileHandle) throws -> URL? {
        var info = stat()
        guard fstat(input.fileDescriptor, &info) == 0,
              (info.st_mode & mode_t(S_IFMT)) == mode_t(S_IFIFO) else { return nil }
        var data = Data()
        let limit = MailDestination.maxBytes
        while data.count <= limit {
            guard let part = try input.read(upToCount: limit + 1 - data.count),
                  !part.isEmpty else {
                guard let sender = String(data: data, encoding: .utf8) else { return nil }
                return MailDestination.url(for: sender)
            }
            data.append(part)
        }
        return nil
    }

    @MainActor static func submit(_ input: FileHandle, parent: pid_t, finish: @escaping (Int32) -> Void) {
        guard MailPlatform.launched(by: parent) else { return finish(1) }
        guard MailPlatform.unlocked() else { return finish(3) }
        guard let url = try? destination(input) else { return finish(1) }
        guard MailPlatform.verifiedChrome() else { return finish(2) }
        let running = MailPlatform.running()
        guard running.count <= 1, running.allSatisfy(verified) else { return finish(1) }
        guard MailPlatform.launched(by: parent) else { return finish(1) }
        guard MailPlatform.unlocked() else { return finish(3) }
        MailPlatform.open(url) { app in
            // NSRunningApplication equality compares process instances, even
            // when the original process exited and its PID has been reused.
            guard let app, running.isEmpty || running.first == app, verified(app) else {
                return finish(1)
            }
            finish(0)
        }
    }

#if !RT_MAIL_TESTS
    @MainActor static func run() -> Never {
        DispatchQueue.global().asyncAfter(deadline: .now() + 8) { exit(1) }
        submit(.standardInput, parent: getppid()) { exit($0) }
        dispatchMain()
    }
#endif
}

// The isolated test executable links a synthetic platform in place of
// Launch Services. The shipped app has no selectable host or URL handler.
#if !RT_MAIL_TESTS
private enum MailPlatform {
    typealias Browser = NSRunningApplication
    static func launched(by parent: pid_t) -> Bool {
        getppid() == parent && VisionFrame.launchedByHelper()
    }

    static func unlocked() -> Bool { VisionFrame.unlocked() }
    static func running() -> [Browser] {
        Browser.runningApplications(withBundleIdentifier: ReviewedMail.bundleID)
    }

    static func executable(_ pid: pid_t) -> String? {
        var path = [CChar](repeating: 0, count: 4096)
        guard proc_pidpath(pid, &path, UInt32(path.count)) > 0 else { return nil }
        return String(validatingUTF8: path)
    }

    static func signedChrome(_ pid: pid_t) -> Bool {
        let attributes = [kSecGuestAttributePid as String: NSNumber(value: pid)] as CFDictionary
        let flags = SecCSFlags(rawValue: 0)
        var guest: SecCode?
        guard let requirement = ReviewedMail.requirement,
              SecCodeCopyGuestWithAttributes(nil, attributes, flags, &guest) == errSecSuccess,
              let guest else { return false }
        return SecCodeCheckValidity(guest, flags, requirement) == errSecSuccess
    }

    static func verifiedChrome() -> Bool {
        let chrome = ReviewedMail.chrome
        var code: SecStaticCode?
        guard chrome.resolvingSymlinksInPath().path == chrome.path,
              let installed = Bundle(url: chrome), installed.bundleIdentifier == ReviewedMail.bundleID,
              installed.executableURL?.resolvingSymlinksInPath().path ==
                chrome.appendingPathComponent("Contents/MacOS/Google Chrome").path,
              let requirement = ReviewedMail.requirement,
              SecStaticCodeCreateWithPath(chrome as CFURL, SecCSFlags(rawValue: 0), &code) == errSecSuccess,
              let code else { return false }
        let skipResources = SecCSFlags(rawValue: 1 << 2) // kSecCSDoNotValidateResources
        return SecStaticCodeCheckValidity(code, skipResources, requirement) == errSecSuccess
    }

    @MainActor static func open(_ url: URL, completion: @escaping (Browser?) -> Void) {
        let options = NSWorkspace.OpenConfiguration()
        options.allowsRunningApplicationSubstitution = false
        options.addsToRecentItems = false
        options.promptsUserIfNeeded = false
        NSWorkspace.shared.open([url], withApplicationAt: ReviewedMail.chrome, configuration: options) { app, error in
            completion(error == nil ? app : nil)
        }
    }
}
#endif
