#if RT_MAIL_TESTS
import Foundation
import Darwin

// This target excludes the implementation that can open a browser.
enum MailPlatform {
    struct Browser: Equatable {
        var processIdentifier: pid_t = 42
        var bundleIdentifier = "com.google.Chrome"
        var isTerminated = false
        var instance = 1
    }
    struct State {
        var parents: [pid_t] = [11, 11]
        var unlocked = [true, true]
        var installed = true
        var running = [Browser()]
        var path: String? = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        var signatures = [true, true]
        var returned: Browser? = Browser()
        var deliveries: [URL] = []
    }
    static var state = State()
    static func launched(by parent: pid_t) -> Bool { state.parents.removeFirst() == parent }
    static func unlocked() -> Bool { state.unlocked.removeFirst() }
    static func verifiedChrome() -> Bool { state.installed }
    static func running() -> [Browser] { state.running }
    static func executable(_ pid: pid_t) -> String? { state.path }
    static func signedChrome(_ pid: pid_t) -> Bool { state.signatures.removeFirst() }
    static func open(_ url: URL, completion: @escaping (Browser?) -> Void) {
        state.deliveries.append(url)
        completion(state.returned)
    }
}

@main struct MailTests {
    @MainActor static func check(_ status: Int32, delivered: Bool = false, input: Data? = Data("Jane Doe".utf8),
                                 change: (inout MailPlatform.State) -> Void = { _ in }) throws {
        MailPlatform.state = .init()
        change(&MailPlatform.state)
        let pipe = Pipe()
        let source: FileHandle
        if let input {
            try pipe.fileHandleForWriting.write(contentsOf: input)
            source = pipe.fileHandleForReading
        } else {
            source = try FileHandle(forReadingFrom: URL(fileURLWithPath: "/dev/null"))
        }
        try pipe.fileHandleForWriting.close()
        var results: [Int32] = []
        ReviewedMail.submit(source, parent: 11) {
            results.append($0)
        }
        precondition(results == [status])
        let expected = "https://mail.google.com/mail/u/0/#search/from%3A%22Jane%20Doe%22"
        precondition(MailPlatform.state.deliveries.map(\.absoluteString) == (delivered ? [expected] : []))
    }

    @MainActor static func main() throws {
        precondition(ReviewedMail.requirement != nil)
        let clone = "/private/var/folders/ab/a12_c3/X/com.google.Chrome.code_sign_clone/code_sign_clone.123abc/Google Chrome.app.bundle/Contents/MacOS/Google Chrome"
        try check(0, delivered: true)
        try check(0, delivered: true) { $0.running = [] }
        try check(0, delivered: true) { $0.path = clone }
        try check(1) { $0.parents[0] = 1 }
        try check(1) { $0.parents[1] = 1 }
        try check(3) { $0.unlocked[0] = false }
        try check(3) { $0.unlocked[1] = false }
        try check(2) { $0.installed = false }
        try check(1) { $0.running.append(.init(processIdentifier: 43)) }
        try check(1) { $0.running[0].isTerminated = true }
        try check(1) { $0.running[0].processIdentifier = -1 }
        try check(1) { $0.running[0].bundleIdentifier = "invalid.example" }
        try check(1) { $0.path = nil }
        try check(1) { $0.path = "/tmp/Google Chrome.app/Contents/MacOS/Google Chrome" }
        try check(1) { $0.path = clone.replacingOccurrences(of: "123abc", with: "abc/def") }
        try check(1) { $0.signatures[0] = false }
        try check(1) {
            $0.path = clone
            $0.signatures[0] = false
        }
        try check(1, delivered: true) { $0.returned = nil }
        try check(1, delivered: true) { $0.returned?.instance = 2 }
        try check(1, delivered: true) { $0.signatures[1] = false }
        try check(1, delivered: true) {
            $0.running = []
            $0.signatures[0] = false
        }
        try check(1, input: nil)
        try check(1, input: Data())
        try check(1, input: Data([0xff]))
        try check(1, input: Data("Jane Doe\n".utf8))
        try check(1, input: Data("Jane OR".utf8))
        try check(1, input: Data(repeating: 65, count: MailDestination.maxBytes + 1))
    }
}
#endif
