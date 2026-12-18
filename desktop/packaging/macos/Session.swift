import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Build the exact helper command from a fixed allowlist. OpenAI and Whisper
/// settings come from the active session, never directly from the environment.
struct HelperConfiguration {
    private static let managed = ["RT_LLAMA_SERVER", "RT_GGUF_MODEL"]
    private static let endpoint = [
        "RT_CHAT_BASE_URL", "RT_CHAT_MODEL", "RT_CHAT_API_KEY",
        "RT_WORKER_BASE_URL", "RT_WORKER_MODEL", "RT_WORKER_API_KEY", "RT_WARM_PLANNER"
    ]
    private let inherited: [String: String]
    let smokeTest: Bool
    let supportsWhisper: Bool
    let initialWhisper: String?

    init(environment: [String: String], smokeTest: Bool, supportsWhisper: Bool) {
        self.smokeTest = smokeTest
        self.supportsWhisper = supportsWhisper
        initialWhisper = smokeTest ? nil : environment["RT_WHISPER_MODEL"]
        var allowed = Set(["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH", "SHELL", "LC_ALL"])
        if !smokeTest {
            allowed.formUnion(Self.managed)
            allowed.formUnion(Self.endpoint)
            allowed.formUnion(["RT_ASR_MODEL", "RT_VOICE_MODEL", "RT_PIPER_PYTHON",
                               "RT_PIPER_MODEL", "RT_STATE_DIR"])
        }
        inherited = environment.filter { allowed.contains($0.key) }
    }

    var managedModels: Bool { Self.managed.contains { inherited[$0] != nil } }

    var issue: String? {
        if initialWhisper != nil && !supportsWhisper {
            return "RT_WHISPER_MODEL requires a build with local recognition. Install that build or unset this variable and relaunch the app."
        }
        guard managedModels else { return nil }
        // Check presence, even for empty strings, exactly as the Rust helper does.
        let conflicts = Self.endpoint.filter { inherited[$0] != nil }
        if !conflicts.isEmpty {
            return "To use local GGUF models, unset " + conflicts.joined(separator: ", ") + " and relaunch the app."
        }
        guard Self.managed.allSatisfy({ inherited[$0]?.hasPrefix("/") == true }) else {
            return "Set RT_LLAMA_SERVER and RT_GGUF_MODEL to trusted absolute paths and relaunch the app."
        }
        return nil
    }

    struct Launch {
        let arguments: [String]
        let environment: [String: String]
    }

    func launch(live: Bool, apiKey: String?, whisper: String?) -> Launch? {
        guard issue == nil, smokeTest || supportsWhisper || whisper == nil else { return nil }
        var arguments = ["--launcher"]
        var environment = inherited
        if !smokeTest {
            if live { arguments.append("--live") }
            environment["RT_WHISPER_MODEL"] = whisper
            // The managed planner and workers cannot use an OpenAI key.
            let localSpeech = whisper != nil && inherited["RT_PIPER_MODEL"] != nil
            if let key = apiKey, !managedModels || !localSpeech {
                arguments.append("--api")
                environment["OPENAI_API_KEY"] = key
            }
        }
        return Launch(arguments: arguments, environment: environment)
    }
}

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
    case managed = "Local planning could not start. Check the trusted llama-server executable and GGUF model paths, then relaunch the app."
    case planner = "A custom endpoint is invalid. Use HTTPS or loopback without credentials in the URL."
    case access = "The helper cannot access this desktop. Check Accessibility and reopen the installed app."
    case api = "OpenAI requires an API key. Enter a key in Session settings or disable OpenAI."
    case unknown = "The server stopped. Check setup and restart preview."

    static func classify(_ diagnostic: String) -> Self {
        let text = diagnostic.lowercased()
        if text.contains("rt_llama_server") || text.contains("rt_gguf_model") ||
            text.contains("managed local models") || text.contains("local model settings") ||
            text.contains("model settings must name regular files") || text.contains("local model transport") {
            return .managed
        }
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
