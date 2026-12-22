import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Validate the reviewed sender again at the application boundary. Keep
/// the destination, account slot and only Gmail operator fixed in code.
enum MailDestination {
    static let maxBytes = 194

    static func url(for sender: String) -> URL? {
        guard (1...maxBytes).contains(sender.utf8.count),
              sender.utf8.allSatisfy({ (32...126).contains($0) }) else { return nil }
        let address = sender.split(separator: "@", omittingEmptySubsequences: false)
        switch address.count {
        case 1:
            let words = sender.lowercased().split(separator: " ", omittingEmptySubsequences: false)
            let reserved: Set<Substring> = [
                "and", "or", "not", "me", "from", "to", "cc", "bcc", "in", "is", "has",
                "subject", "label", "filename", "replyto", "deliveredto", "before", "after",
                "older", "newer", "category", "send", "reply", "forward", "delete", "archive"
            ]
            guard (1...2).contains(words.count), words.allSatisfy({ word in
                (2...32).contains(word.count) && word.allSatisfy(\.isLetter) && !reserved.contains(word)
            }) else { return nil }
        case 2:
            func validPart(_ part: Substring) -> Bool {
                !part.isEmpty && part.first != "-" && part.last != "-" &&
                    part.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" }
            }
            let local = address[0].split(omittingEmptySubsequences: false) { $0 == "." || $0 == "_" }
            let domain = address[1].split(separator: ".", omittingEmptySubsequences: false)
            guard (1...64).contains(address[0].count), local.allSatisfy(validPart),
                  (1...128).contains(address[1].count), domain.count >= 2,
                  domain.allSatisfy({ $0.count <= 63 && validPart($0) }),
                  let suffix = domain.last, suffix.count >= 2, suffix.allSatisfy(\.isLetter) else { return nil }
        default:
            return nil
        }
        let safe = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._")
        guard let escaped = sender.addingPercentEncoding(withAllowedCharacters: safe) else { return nil }
        return URL(string: "https://mail.google.com/mail/u/0/#search/from%3A%22\(escaped)%22")
    }
}

/// System power, displays and fast user switching have independent, often
/// overlapping notifications. A return only enables the Restart preview
/// button. Never resume the previous helper or accept its pending callbacks.
struct SessionLifecycle {
    enum Event: Sendable {
        case willSleep, didWake, screensDidSleep, screensDidWake
        case sessionDidResignActive, sessionDidBecomeActive
    }
    private var asleep = false
    private var displaysOff = false
    private var away = false
    private(set) var requiresPreview = false
    private(set) var generation = 0

    var canRestart: Bool { !asleep && !displaysOff && !away }
    func accepts(_ id: Int) -> Bool { !requiresPreview && generation == id }
    mutating func invalidate() { generation += 1 }

    /// True once per suspension, when the caller must retire the controller.
    mutating func receive(_ event: Event) -> Bool {
        switch event {
        case .willSleep: asleep = true
        case .didWake:
            // Even if the system slept before we saw willSleep, the old
            // session and every outstanding permission are now stale.
            asleep = false
        case .screensDidSleep: displaysOff = true
        case .screensDidWake:
            guard displaysOff else { return false }
            displaysOff = false
        case .sessionDidResignActive: away = true
        case .sessionDidBecomeActive:
            guard away else { return false }
            away = false
        }
        guard !requiresPreview else { return false }
        requiresPreview = true
        invalidate()
        return true
    }

    /// Called only by an explicit user action, never by a wake notification.
    mutating func restartPreview() -> Bool {
        guard canRestart else { return false }
        requiresPreview = false
        return true
    }
}

/// Optional display metadata only. Never let an untrusted health reply
/// supply arbitrary environment values or choose a provider.
enum GatewayProfile: String, Decodable, Sendable {
    case small = "prime-small-en-v1"
    case base = "prime-base-en-v1"
    case hostedSmall = "prime-hosted-small-en-v1"
    case hostedBase = "prime-hosted-base-en-v1"
    case visionSmall = "prime-vision-small-en-v1"
    case visionBase = "prime-vision-base-en-v1"

    var reviewedScreenModel: String? {
        switch self {
        case .visionSmall, .visionBase: return "Qwen3-VL-4B-Instruct Q4_K_M"
        default: return nil
        }
    }

    func matching(_ model: String) -> Self? {
        reviewedScreenModel == nil || model == "qwen" ? self : nil
    }
}

/// Bind a newly typed token to its destination. Check and Apply both
/// validate this binding, even after a programmatic URL change.
struct RemoteTokenDraft {
    private var enteredAt: String?
    private var checked: RemoteInference?
    private var inheritProfile = true

    mutating func tokenEdited(base: String) {
        resetProfile()
        if enteredAt == nil { enteredAt = base }
    }

    mutating func addressEdited() {
        resetProfile()
        enteredAt = nil
    }

    mutating func resetProfile() {
        inheritProfile = false
        checked = nil
    }

    /// Held only until the next edit or dismissal. Never use a checked
    /// draft as the source of a blank credential on Apply.
    mutating func received(_ profile: GatewayProfile?, from server: RemoteInference) {
        resetProfile()
        guard let profile = profile?.matching(server.model) else { return }
        checked = server
        checked?.profile = profile
    }

    func value(base: String, token: String, model: String, current: RemoteInference?, serverTasks: Bool = false) throws -> RemoteInference {
        guard token.isEmpty || enteredAt == base else { throw RemoteInference.Issue.token }
        var selected = try RemoteInference(base: base.trimmingCharacters(in: .whitespacesAndNewlines),
                                           token: token,
                                           model: model.trimmingCharacters(in: .whitespacesAndNewlines),
                                           current: current, serverTasks: serverTasks)
        if !inheritProfile { selected.adoptProfile(from: checked) }
        return selected
    }
}

/// A private inference server supplies all model services. A token entered
/// here must not be read from Keychain or reused at a different destination.
struct RemoteInference: Sendable {
    let base: String
    let model: String
    let serverTasks: Bool
    private let token: String
    private let healthURL: URL
    fileprivate var profile: GatewayProfile?
    var reviewedScreenModel: String? { profile?.matching(model)?.reviewedScreenModel }

    enum Issue: String, Error {
        case address = "Use https://host/v1, or http://127.0.0.1:PORT/v1 for a local SSH tunnel. Omit credentials, parameters and fragments."
        case token = "Enter a server token of 16–4096 visible ASCII characters without spaces. Changing the server requires a new token."
        case model = "Enter a model name of 1–128 ASCII letters, digits or . _ / : - characters."
        case tasks = "Use RT_REMOTE_TASKS=server only with a complete private server configuration."
        case partial = "Set RT_REMOTE_BASE_URL, RT_REMOTE_API_KEY and RT_REMOTE_MODEL together, or unset all three and use Session settings."
        case mixed = "Remove local, OpenAI-compatible endpoint and speech provider settings before launching with RT_REMOTE_*."
    }

    init(base: String, token: String, model: String, current: RemoteInference? = nil, serverTasks: Bool = false) throws {
        let url = base.hasSuffix("/") ? String(base.dropLast()) : base
        guard base.utf8.count <= 2048,
              url.utf8.allSatisfy({ (33...126).contains($0) && !"@\\%".utf8.contains($0) }),
              let components = URLComponents(string: url), components.url != nil,
              let scheme = components.scheme, let host = components.host, !host.isEmpty,
              host != ".", host != "..",
              components.port.map({ (1...65535).contains($0) }) ?? true,
              scheme == "https" || (scheme == "http" && host == "127.0.0.1" &&
                  components.port != nil && components.port != 80)
        else { throw Issue.address }
        let suffix = components.port.map { ":\($0)" } ?? ""
        guard url == "\(scheme)://\(host)\(suffix)/v1",
              let healthURL = URL(string: url + "/health") else { throw Issue.address }
        self.healthURL = healthURL
        let key = token.isEmpty && current?.base == url ? (current?.token ?? "") : token
        guard (16...4096).contains(key.utf8.count),
              key.utf8.allSatisfy({ (33...126).contains($0) }) else { throw Issue.token }
        guard (1...128).contains(model.utf8.count), model.utf8.allSatisfy({
            (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) ||
                "._/:-".utf8.contains($0)
        }) else { throw Issue.model }
        self.serverTasks = serverTasks
        self.base = url
        self.token = key
        self.model = model
        adoptProfile(from: current)
    }

    fileprivate mutating func adoptProfile(from other: RemoteInference?) {
        profile = other?.base == base && other?.model == model && other?.token == token ? other?.profile : nil
    }

    var environment: [String: String] {
        var result = ["RT_REMOTE_BASE_URL": base, "RT_REMOTE_API_KEY": token, "RT_REMOTE_MODEL": model]
        if serverTasks { result["RT_REMOTE_TASKS"] = "server" }
        result["RT_REMOTE_PROFILE"] = profile?.matching(model)?.rawValue
        return result
    }

    var healthRequest: URLRequest {
        var request = URLRequest(url: healthURL,
                                 cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 5)
        request.httpMethod = "GET"
        request.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    static var healthConfiguration: URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        config.urlCache = nil
        config.urlCredentialStorage = nil
        config.httpCookieStorage = nil
        config.httpShouldSetCookies = false
        config.timeoutIntervalForRequest = 5
        config.timeoutIntervalForResource = 5
        return config
    }

    func checkServer(_ completion: @escaping @Sendable (ServerHealth, GatewayProfile?) -> Void) -> URLSessionTask {
        let request = healthRequest
        let delegate = HealthProbe(url: healthURL, model: model, serverTasks: serverTasks, completion: completion)
        let session = URLSession(configuration: Self.healthConfiguration, delegate: delegate, delegateQueue: nil)
        let task = session.dataTask(with: request)
        task.resume()
        session.finishTasksAndInvalidate()
        return task
    }
}

/// Never forward credentials or accept a success after a redirect.
class DirectRequest: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

/// Shared by Apply and the explicit key test. A Keychain read failure is
/// terminal rather than permission to silently select a different key.
enum OpenAIKey {
    static func resolve(entered: String, active: String?, saved: () throws -> String?,
                        environment: () -> String?) rethrows -> String? {
        let typed = entered.trimmingCharacters(in: .whitespacesAndNewlines)
        if !typed.isEmpty { return typed }
        if let active { return active }
        return try saved() ?? environment()
    }

    static let endpoint = URL(string: "https://api.openai.com/v1/models")!
    static func request(_ key: String) -> URLRequest? {
        guard (1...4096).contains(key.utf8.count),
              key.utf8.allSatisfy({ (33...126).contains($0) }) else { return nil }
        var request = URLRequest(url: endpoint, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 5)
        request.httpMethod = "GET"
        request.httpShouldHandleCookies = false
        request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    static func check(_ key: String, completion: @escaping @Sendable (OpenAIKeyStatus) -> Void) -> URLSessionTask? {
        guard let request = request(key) else { return nil }
        let session = URLSession(configuration: RemoteInference.healthConfiguration,
                                 delegate: ModelListProbe(completion), delegateQueue: nil)
        let task = session.dataTask(with: request)
        task.resume()
        session.finishTasksAndInvalidate()
        return task
    }
}

/// Only fixed outcomes cross to AppKit. In particular a provider error can
/// quote part of the credential, and URL errors can contain request details.
enum OpenAIKeyStatus: String, Sendable {
    case listed = "Models listed. Voice untested."
    case rejected = "401 · OpenAI rejected the key."
    case forbidden = "403 · Model listing forbidden."
    case limited = "429 · Rate or quota limit."
    case timeout = "Timed out after 5 seconds."
    case unavailable = "Couldn’t reach OpenAI."
    case invalid = "Unexpected OpenAI response."
    case missing = "Enter an OpenAI key."
    case format = "Check the key’s format."
    case keychain = "Couldn’t read Keychain."

    static let limit = 512 * 1024
    static func result(response: URLResponse?, data: Data, error: Error?) -> Self {
        if let error { return (error as? URLError)?.code == .timedOut ? .timeout : .unavailable }
        guard let http = response as? HTTPURLResponse, http.url == OpenAIKey.endpoint else { return .invalid }
        switch http.statusCode {
        case 401: return .rejected
        case 403: return .forbidden
        case 429: return .limited
        case 200:
            struct Listing: Decodable {
                struct Model: Decodable { let id: String }
                let object: String
                let data: [Model]
            }
            guard data.count <= limit, let list = try? JSONDecoder().decode(Listing.self, from: data),
                  list.object == "list", list.data.allSatisfy({ !$0.id.isEmpty }) else { return .invalid }
            return .listed
        default: return .invalid
        }
    }
}

private final class ModelListProbe: DirectRequest, URLSessionDataDelegate, @unchecked Sendable {
    private let completion: @Sendable (OpenAIKeyStatus) -> Void
    private var data = Data()
    private var overflow = false

    init(_ completion: @escaping @Sendable (OpenAIKeyStatus) -> Void) {
        self.completion = completion
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
        guard (dataTask.response as? HTTPURLResponse)?.statusCode == 200 else { return }
        guard chunk.count <= OpenAIKeyStatus.limit - data.count else {
            overflow = true
            dataTask.cancel()
            return
        }
        data.append(chunk)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        completion(overflow ? .invalid : .result(response: task.response, data: data, error: error))
    }
}

/// A secure field edit, dismissal or suspension revokes the pending request.
/// Cancellation can still yield a delayed URLSession completion.
struct KeyCheckLifetime {
    private var pending: UUID?
    private(set) var invalidated = false

    mutating func begin() -> UUID? {
        guard !invalidated, pending == nil else { return nil }
        let id = UUID()
        pending = id
        return id
    }

    func accepts(_ id: UUID) -> Bool { pending == id && !invalidated }
    mutating func cancel() { pending = nil }
    mutating func invalidate() { invalidated = true; cancel() }
}

/// Only these fixed messages are safe to show. Neither a hostile response
/// body nor the failing URL from a networking error reaches the dialog.
enum ServerHealth: String, Sendable {
    case ready = "Ready · model matched"
    case noQueue = "Server tasks unavailable"
    case mismatch = "Check the model name"
    case unavailable = "Backend unavailable"
    case denied = "Access denied. Check the token."
    case invalid = "Invalid server response"
    case timeout = "No reply within 5 seconds"
    case failed = "Check the server or tunnel"

    static let limit = 4096
    static func result(status: Int, data: Data, model: String, serverTasks: Bool = false) -> Self {
        if status == 401 || status == 403 { return .denied }
        if status == 503 { return .unavailable }
        struct Reply: Decodable {
            let status: String
            let model: String
            let server_tasks: Bool?
        }
        guard status == 200, data.count <= limit,
              let reply = try? JSONDecoder().decode(Reply.self, from: data),
              reply.status == "ready", !reply.model.isEmpty else { return .invalid }
        guard reply.model == model else { return .mismatch }
        return serverTasks && reply.server_tasks != true ? .noQueue : .ready
    }

    static func checked(status: Int, data: Data, model: String, serverTasks: Bool = false) -> (ServerHealth, GatewayProfile?) {
        let health = result(status: status, data: data, model: model, serverTasks: serverTasks)
        guard health == .ready else { return (health, nil) }
        // Parse the optional field separately. Wrong types and unknown
        // profiles must not make an otherwise valid gateway unavailable.
        struct Metadata: Decodable { let profile: GatewayProfile }
        let profile = try? JSONDecoder().decode(Metadata.self, from: data).profile
        return (health, profile?.matching(model))
    }
}

// URLSession invokes these delegates on its private serial queue. Bound
// accumulated data even for a chunked response without a Content-Length.
private final class HealthProbe: DirectRequest, URLSessionDataDelegate, @unchecked Sendable {
    private let url: URL
    private let model: String
    private let serverTasks: Bool
    private let completion: @Sendable (ServerHealth, GatewayProfile?) -> Void
    private var data = Data()
    private var overflow = false

    init(url: URL, model: String, serverTasks: Bool, completion: @escaping @Sendable (ServerHealth, GatewayProfile?) -> Void) {
        self.url = url
        self.serverTasks = serverTasks
        self.model = model
        self.completion = completion
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
        guard chunk.count <= ServerHealth.limit - data.count else {
            overflow = true
            dataTask.cancel()
            return
        }
        data.append(chunk)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if overflow { return completion(.invalid, nil) }
        if let error { return completion((error as? URLError)?.code == .timedOut ? .timeout : .failed, nil) }
        guard let response = task.response as? HTTPURLResponse, response.url == url else { return completion(.invalid, nil) }
        let (health, profile) = ServerHealth.checked(status: response.statusCode, data: data, model: model, serverTasks: serverTasks)
        completion(health, profile)
    }
}

/// Build the exact helper command from a fixed allowlist. OpenAI and Whisper
/// settings come from the active session, never directly from the environment.
struct HelperConfiguration {
    private static let basic = Set(["HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH", "SHELL", "LC_ALL"])
    private static let speech = ["RT_ASR_MODEL", "RT_VOICE_MODEL", "RT_PIPER_PYTHON", "RT_PIPER_MODEL"]
    private static let managed = ["RT_LLAMA_SERVER", "RT_GGUF_MODEL"]
    private static let endpoint = [
        "RT_CHAT_BASE_URL", "RT_CHAT_MODEL", "RT_CHAT_API_KEY", "RT_PRIME_TEAM_ID",
        "RT_WORKER_BASE_URL", "RT_WORKER_MODEL", "RT_WORKER_API_KEY", "RT_WARM_PLANNER"
    ]
    private let inherited: [String: String]
    let smokeTest: Bool
    let supportsWhisper: Bool
    let initialWhisper: String?
    let initialRemote: RemoteInference?
    private let remoteIssue: RemoteInference.Issue?

    init(environment: [String: String], smokeTest: Bool, supportsWhisper: Bool) {
        self.smokeTest = smokeTest
        self.supportsWhisper = supportsWhisper
        initialWhisper = smokeTest ? nil : environment["RT_WHISPER_MODEL"]
        var allowed = Self.basic
        var remote: RemoteInference?
        var problem: RemoteInference.Issue?
        if !smokeTest {
            let providers = Self.managed + Self.endpoint + Self.speech
            allowed.formUnion(providers)
            allowed.insert("RT_STATE_DIR")
            allowed.insert("RT_FORECASTS")
            let base = environment["RT_REMOTE_BASE_URL"]
            let token = environment["RT_REMOTE_API_KEY"]
            let model = environment["RT_REMOTE_MODEL"]
            let tasks = environment["RT_REMOTE_TASKS"]
            if let tasks, tasks != "server" || base == nil || model == nil || token == nil {
                problem = .tasks
            } else if base != nil || token != nil || model != nil {
                if initialWhisper != nil || providers.contains(where: { environment[$0] != nil }) {
                    problem = .mixed
                } else if let base, let token, let model {
                    do {
                        remote = try RemoteInference(base: base, token: token, model: model, serverTasks: tasks == "server")
                        remote?.profile = environment["RT_REMOTE_PROFILE"]
                            .flatMap(GatewayProfile.init(rawValue:))?.matching(model)
                    } catch { problem = error as? RemoteInference.Issue ?? .partial }
                } else {
                    problem = .partial
                }
            }
        }
        initialRemote = remote
        remoteIssue = problem
        inherited = environment.filter { allowed.contains($0.key) }
    }

    var managedModels: Bool { Self.managed.contains { inherited[$0] != nil } }
    var forecastSetting: String? { inherited["RT_FORECASTS"] }

    var issue: String? {
        if let problem = remoteIssue { return problem.rawValue }
        if initialWhisper != nil && !supportsWhisper {
            return "RT_WHISPER_MODEL requires a build with local recognition. Install that build or unset this variable and relaunch the app."
        }
        guard managedModels else {
            if let team = inherited["RT_PRIME_TEAM_ID"] {
                let prime = "https://api.pinference.ai/api/v1"
                guard let url = inherited["RT_CHAT_BASE_URL"], url == prime || url == prime + "/",
                      let key = inherited["RT_CHAT_API_KEY"], !key.isEmpty,
                      key.utf8.allSatisfy({ (33...126).contains($0) }),
                      (1...128).contains(team.utf8.count), team.utf8.allSatisfy({
                          (48...57).contains($0) || (65...90).contains($0) ||
                              (97...122).contains($0) || $0 == 45 || $0 == 95
                      }) else {
                    return "RT_PRIME_TEAM_ID requires 1–128 letters, digits, hyphens or underscores, RT_CHAT_API_KEY and RT_CHAT_BASE_URL set to " + prime
                }
            }
            return nil
        }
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

        // Match the helper's ready message, including smoke-test overrides.
        var panel: Panel {
            let remote = environment["RT_REMOTE_BASE_URL"] != nil
            let launchOnly = arguments.contains("--launch-only")
            return Panel(live: launchOnly || arguments.contains("--live"),
                         voice: remote || arguments.contains("--api") || environment["RT_WHISPER_MODEL"] != nil,
                         remote: remote, launchOnly: launchOnly)
        }
    }

    func launch(live: Bool, launchOnly: Bool = false, apiKey: String?, whisper: String?,
                remote: RemoteInference? = nil) -> Launch? {
        guard issue == nil, smokeTest || supportsWhisper || whisper == nil else { return nil }
        var arguments = ["--launcher"]
        var environment = inherited
        if !smokeTest {
            if live { arguments.append(launchOnly ? "--launch-only" : "--live") }
            if let remote {
                guard apiKey == nil, whisper == nil else { return nil }
                environment = inherited.filter { Self.basic.contains($0.key) || $0.key == "RT_STATE_DIR" || $0.key == "RT_FORECASTS" }
                environment.merge(remote.environment) { _, value in value }
                return Launch(arguments: arguments, environment: environment)
            }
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

/// A successful Carbon registration belongs to the application, not to
/// any one controller. Retry a conflict only at an explicit lifecycle event.
struct GlobalStop {
    private(set) var registered = false
    private(set) var anotherCopy = false

    mutating func retry(enabled: Bool, install: () -> Bool, duplicate: () -> Bool) -> Bool {
        guard enabled, !registered else { return false }
        registered = install()
        anotherCopy = !registered && duplicate()
        return true
    }

    var title: String { registered ? "Stop  ⌃⌘." : "Stop" }
    var status: String {
        if registered { return "Global Stop enabled" }
        return anotherCopy ? "Global Stop unavailable. Quit the other copy and return."
            : "Global Stop unavailable. Use Stop here."
    }
    var detail: String {
        let keys = "Control + Command + period"
        if registered { return keys }
        let recovery = anotherCopy
            ? "Another copy of Realtime Desktop is running. Quit the other copy and return here to retry."
            : "Check other apps for a shortcut conflict, then return here or choose Check setup to retry."
        return "\(keys) unavailable. Use Stop in this toolbar. \(recovery)"
    }
}

/// Keep the app's permission separate from the signed helper's check. An
/// old successful preflight is not evidence for a new process or session.
struct ControlAccess {
    let application: Bool
    let helper: Bool?

    static func settingsPane(macOSMajor: Int) -> String {
        macOSMajor >= 27 ? "Device Control and Data Access" : "Accessibility"
    }

    var passed: Bool { application && helper == true }

    var summary: String {
        let app = application ? "Allowed" : "Denied"
        let child = helper.map { $0 ? "Passed" : "Failed" } ?? "Not verified"
        return "App: \(app) · Bundled helper: \(child)"
    }

    var nextStep: String {
        if !application {
            return "For window control, allow this copy of Realtime Desktop. Another build or launcher may have different access. Launch only can still open apps."
        }
        if helper == false {
            return "The app has permission, but its helper failed the desktop check. Unlock the Mac, reopen this copy and run Check setup again."
        }
        if helper == nil {
            return "Accessibility is allowed. Apply live control to check the helper."
        }
        return "The app and helper passed the desktop access checks."
    }

    var recoveryAction: String? { application ? nil : "Show App in Finder & Open Settings" }

    // Only offer replacement if the controller itself is denied. A helper
    // error with a trusted app is not evidence of a stale Settings entry.
    static let replaceStaleEntry = """
    Switch already on? It may belong to another build. To replace its access, select Realtime Desktop and click −. Drag this app into the list, turn it on, then click Check access.
    """

    func recovery(pane: String) -> String {
        if application {
            let step: String
            switch helper {
            case true?: step = "Window access is ready. You can change control modes in Session settings."
            case false?: step = nextStep + " Leave this app’s permission on."
            case nil: step = "This app has permission. Choose Check setup to verify the bundled helper."
            }
            return summary + "\n\n" + step
        }
        return """
        \(summary)
        macOS denied window control for this copy.

        To open apps without this permission, choose Session settings → Launch only → Apply and restart.

        To move windows, drag the app icon from the Window access guide or the Finder selection into System Settings → Privacy & Security → \(pane). Turn on its switch.

        \(Self.replaceStaleEntry)

        Return here to recheck. If macOS asks, quit and reopen this copy. Once verified, choose Session settings → Live control → Apply and restart.
        """
    }
}

/// Advisory checks never carry an Apply request or modify a session. A
/// return from Settings is single use, tied to the controller that opened
/// it. Reject late results even after another check in the same session.
struct ControlReview {
    struct Ticket: Equatable, Sendable {
        fileprivate let id = UUID()
        fileprivate let generation: Int
        let diagnostics: Bool
    }
    private var returning: Int?
    private var pending: Ticket?

    mutating func openedSettings(in session: SessionLifecycle) {
        pending = nil
        returning = session.requiresPreview ? nil : session.generation
    }

    mutating func begin(in session: SessionLifecycle, diagnostics: Bool) -> Ticket? {
        guard !session.requiresPreview, diagnostics || returning == session.generation else { return nil }
        returning = nil
        let ticket = Ticket(generation: session.generation, diagnostics: diagnostics)
        pending = ticket
        return ticket
    }

    mutating func finish(_ ticket: Ticket, in session: SessionLifecycle) -> Bool {
        guard pending == ticket else { return false }
        pending = nil
        return session.accepts(ticket.generation)
    }
}

/// A settings draft selects exactly one scope. Receiving a provider
/// configuration or a new Accessibility grant never changes that selection.
enum DesktopMode: Int, CaseIterable {
    case preview, launchOnly, control

    init(live: Bool, launchOnly: Bool) {
        self = live ? (launchOnly ? .launchOnly : .control) : .preview
    }

    var live: Bool { self != .preview }
    var needsWindowAccess: Bool { self == .control }

    var title: String {
        switch self {
        case .preview: return "Preview only"
        case .launchOnly: return "Launch only"
        case .control: return "Live control"
        }
    }

    func explanation(access: ControlAccess) -> String {
        switch self {
        case .preview:
            if access.application && access.helper != false {
                return "Preview shows what would happen without opening apps. Launch only can open apps. Live control can also move windows after the desktop check."
            }
            return "Preview shows what would happen without opening apps. Choose Launch only to open Chrome or Calculator without Accessibility."
        case .launchOnly:
            return "Commands can open apps immediately and list windows without Accessibility. Gmail searches in Chrome and screenshots need approval. This mode can’t move windows, type into apps or send replies."
        case .control:
            let accessHint = access.application
                ? "The helper checks window access on restart."
                : "Allow Accessibility for this build to move windows."
            return "Apps can open and move while you speak. Typing, Gmail searches and screenshots need approval. " + accessHint
        }
    }
}

/// A preview shortcut can draft limited access, never full control. A Mac
/// with window permission offers the normal choice without changing modes.
enum PreviewSetup: Equatable {
    case launchOnly, choose

    var draft: DesktopMode { self == .launchOnly ? .launchOnly : .preview }
    var title: String { self == .launchOnly ? "Set up Launch only…" : "Choose app control…" }
    var note: String {
        self == .launchOnly
            ? "Open Chrome or Calculator without Accessibility."
            : "Launch only opens apps. Live control can also move windows."
    }
}

/// The compact surface never receives transcript text, tool arguments, or
/// server-provided labels. Activity updates cannot authorize a command.
struct VoiceActivity: Equatable {
    enum Input: String { case off, starting, listening, paused }
    let input: Input
    let transcribing, thinking, acting, speaking, review, warning: Bool
    static let idle = VoiceActivity(["off", "0", "0", "0", "0", "0", "0"])!

    init?(_ data: [String]) {
        guard data.count == 7, let mic = Input(rawValue: data[0]),
              data.dropFirst().allSatisfy({ $0 == "0" || $0 == "1" }),
              data[1] != "1" || mic == .listening else { return nil }
        input = mic
        transcribing = data[1] == "1"
        thinking = data[2] == "1"
        acting = data[3] == "1"
        speaking = data[4] == "1"
        review = data[5] == "1"
        warning = data[6] == "1"
    }

    var title: String? {
        if review { return "Review request" }
        if input == .paused { return "Speech paused" }
        if input == .starting { return "Starting mic…" }
        if transcribing { return "Transcribing" }
        if speaking { return "Speaking" }
        if acting { return "Working" }
        if thinking { return "Thinking" }
        if warning { return "Check status" }
        return input == .listening ? "Listening" : nil
    }
}

/// One manual start can cross one helper restart. If a preflight falls
/// back to preview, or another session replaces it, do not start capture.
struct VoiceStart {
    let generation: Int
    let mode: DesktopMode
    func matches(_ id: Int, _ panel: Panel) -> Bool {
        generation == id && panel.voice &&
            mode == DesktopMode(live: panel.live, launchOnly: panel.launchOnly)
    }
}

/// Bind the initial panel check to what was actually launched. Never send
/// the child environment, token or any user input through the WebKit probe.
struct Panel {
    let live: Bool
    let voice: Bool
    let remote: Bool
    let launchOnly: Bool
    var mode: String { DesktopMode(live: live, launchOnly: launchOnly).title }
    enum Connection { case starting, ready, disconnected, invalid }

    init(live: Bool, voice: Bool, remote: Bool = false, launchOnly: Bool = false) {
        self.live = live
        self.voice = voice
        self.remote = remote
        self.launchOnly = live && launchOnly
    }

    func matches(_ controls: [String]?) -> Bool {
        controls == [mode, voice ? "#mic-icon" : "#keyboard", remote ? "true" : "false"]
    }

    func previewSetup(connection: Connection, access: ControlAccess, testing: Bool) -> PreviewSetup? {
        guard connection == .ready, !live, !testing else { return nil }
        return access.application && access.helper != false ? .choose : .launchOnly
    }

    func offerWindowAccess(connection: Connection, access: ControlAccess, testing: Bool) -> Bool {
        connection == .ready && !testing && (!live || launchOnly) && !access.application
    }

    func connection(after prior: Connection, controls: [String]?) -> Connection {
        guard prior != .invalid else { return .invalid }
        if controls == [] { return prior == .starting ? .starting : .disconnected }
        return matches(controls) ? .ready : .invalid
    }
}

/// The child sends a single private loopback link on a pipe. Reject any other
/// origin, credentials, encoding, path or token before loading the controller.
struct Session {
    let url: URL
    let port: Int
    let token: String
    let panel: Panel

    init?(_ line: String, panel: Panel = Panel(live: false, voice: false)) {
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
        self.panel = panel
    }

    var root: String { "http://127.0.0.1:\(port)/" }
    var stopURL: URL { URL(string: root + "stop")! }

    func acknowledgesStop(status: Int, at endpoint: URL?) -> Bool {
        status == 204 && endpoint == stopURL
    }

    func allows(_ request: URL?) -> Bool {
        request == url || request?.absoluteString == root
    }

    func permitsMicrophone(ready: Bool, page: URL?, scheme: String, host: String,
                           port: Int, mainFrame: Bool, microphoneOnly: Bool) -> Bool {
        ready && panel.voice && page?.absoluteString == root && mainFrame && microphoneOnly &&
            scheme == "http" && host == "127.0.0.1" && port == self.port
    }
}

/// Only fixed descriptions may reach the panel. A provider or model loader
/// can write a private path, URL, credential or transcript to stderr.
enum StartupIssue: String {
    case locked = "Mac locked or inactive. Unlock it, restart preview and choose a new session."
    case remote = "Remote inference could not start. Check the private server address, token and chat model in Session settings."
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
        if text.contains("mac is locked or inactive") { return .locked }
        if text.contains("rt_remote") || text.contains("remote inference") || text.contains("inference url") {
            return .remote
        }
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
