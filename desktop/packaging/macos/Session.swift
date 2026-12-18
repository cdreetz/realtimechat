import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// The child sends a single private loopback link on a pipe. Reject any other
/// origin, credentials, encoding, path or token before loading the controller.
struct Session {
    let url: URL
    let port: Int
    let token: String

    init?(_ line: String) {
        guard line.utf8.count <= 200,
              let address = URLComponents(string: line),
              address.scheme == "http", address.host == "127.0.0.1",
              let port = address.port, (1024...65535).contains(port),
              let fragment = address.fragment, fragment.hasPrefix("token="),
              let url = address.url else { return nil }
        let token = String(fragment.dropFirst(6))
        guard (32...128).contains(token.utf8.count),
              token.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) }),
              line == "http://127.0.0.1:\(port)/#token=\(token)" else { return nil }
        self.url = url
        self.port = port
        self.token = token
    }

    var root: String { "http://127.0.0.1:\(port)/" }
    var stopURL: URL { URL(string: root + "stop")! }

    func acknowledgesStop(status: Int, at endpoint: URL?) -> Bool {
        status == 204 && endpoint == stopURL
    }

    func allows(_ request: URL?) -> Bool {
        request == url || request?.absoluteString == root
    }
}

/// Only fixed descriptions may reach the panel. A provider or model loader
/// can write a private path, URL, credential or transcript to stderr.
enum StartupIssue: String {
    case conflict = "Another session owns the task store. Close the other session and restart preview."
    case storage = "Task storage is unavailable. Check the app’s data folder permissions and free space."
    case model = "The speech model could not load. Choose a readable, compatible Whisper model or clear the path."
    case voice = "Local voice is unavailable. Check the Piper interpreter, model and JSON configuration."
    case planner = "A custom endpoint is invalid. Use HTTPS or loopback without credentials in the URL."
    case access = "The helper cannot access this desktop. Check Accessibility and reopen the installed app."
    case api = "OpenAI requires an API key. Enter a key in Session settings or disable OpenAI."
    case unknown = "The server stopped. Check setup and restart preview."

    static func classify(_ diagnostic: String) -> Self {
        let text = diagnostic.lowercased()
        if text.contains("another process owns") { return .conflict }
        if text.contains("task") || text.contains("rt_state_dir") { return .storage }
        if text.contains("speech model") || text.contains("speech decoder") || text.contains("rt_whisper") { return .model }
        if text.contains("piper") { return .voice }
        if text.contains("model endpoint") || text.contains("model url") { return .planner }
        if text.contains("accessibility") || text.contains("windowserver") { return .access }
        if text.contains("openai_api_key") { return .api }
        return .unknown
    }

    static func drain(_ handle: FileHandle) -> Self {
        var tail = Data()
        while true {
            let next = handle.availableData
            if next.isEmpty { break }
            tail.append(next)
            if tail.count > 8192 { tail.removeFirst(tail.count - 8192) }
        }
        return classify(String(decoding: tail, as: UTF8.self))
    }
}

/// Release the launcher's input pipe before sending any signal. This gives
/// Rust time to drop active tasks, shut down local speech and release locks.
final class ChildLifetime {
    let retiring = DispatchGroup()

    func finish(_ child: Process, input: Pipe?) {
        try? input?.fileHandleForWriting.close()
        guard child.isRunning else { return }
        let queue = DispatchQueue.global(qos: .userInitiated)
        let terminate = DispatchWorkItem {
            if child.isRunning { child.terminate() }
        }
        let force = DispatchWorkItem {
            if child.isRunning && child.processIdentifier > 0 {
                _ = kill(child.processIdentifier, SIGKILL)
            }
        }
        queue.asyncAfter(deadline: .now() + 1.5, execute: terminate)
        queue.asyncAfter(deadline: .now() + 3, execute: force)
        queue.async(group: retiring) {
            child.waitUntilExit()
            terminate.cancel()
            force.cancel()
        }
    }
}
