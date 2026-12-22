import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

@main struct SessionTests {
    static func checkVoiceActivity() {
        precondition(VoiceActivity.idle.title == nil)
        for bad in [[], ["off"], ["listening","0","0","0","0","0","0","0"],
                    ["off","1","0","0","0","0","0"], ["paused","0","0","0","0","0","2"],
                    ["secret","0","0","0","0","0","1"]] {
            precondition(VoiceActivity(bad) == nil)
        }
        for (data, title) in [
            (["starting","0","0","0","0","0","0"], "Starting mic…"),
            (["listening","0","0","0","0","0","0"], "Listening"),
            (["paused","0","0","0","0","0","0"], "Speech paused"),
            (["listening","1","0","1","0","0","0"], "Transcribing"),
            (["listening","0","1","1","1","0","0"], "Speaking"),
            (["listening","0","1","1","1","1","1"], "Review request"),
            (["off","0","0","0","0","0","1"], "Check status")
        ] { precondition(VoiceActivity(data)?.title == title) }
        for scope in DesktopMode.allCases {
            let start = VoiceStart(generation: 9, mode: scope)
            for mode in DesktopMode.allCases {
                let panel = Panel(live: mode.live, voice: true, launchOnly: mode == .launchOnly)
                precondition(start.matches(9, panel) == (mode == scope))
                precondition(!start.matches(10, panel))
                precondition(!start.matches(9, Panel(live: mode.live, voice: false)))
            }
        }
    }
    static func checkMailDestination() {
        let prefix = "https://mail.google.com/mail/u/0/#search/from%3A%22"
        for (name, encoded) in [
            ("Jeff", "Jeff"),
            ("Jane Doe", "Jane%20Doe"),
            ("jane@example.com", "jane%40example.com"),
            ("jane.doe_2@my-domain.example", "jane.doe_2%40my-domain.example")
        ] {
            let url = MailDestination.url(for: name)
            precondition(url?.absoluteString == prefix + encoded + "%22")
            precondition(url?.host == "mail.google.com" && url?.query == nil)
        }
        for input in [
            "", " Jane", "Jane ", "Jane  Doe", "Jane Doe Smith", "Jane OR", "me",
            "to:Jeff", "from:Jeff", "-Jeff", "\"Jeff\"", "Jane\u{202e}Doe", "Jeff\n",
            "Jeff\r\nJane", "Jane\tDoe", "Jane\0Doe", "Jeff%22", "Jeff%20Doe",
            "https://example.invalid", "example.com", "a@b", "jane@@example.com",
            "jane..doe@example.com", "jane@-example.com", "jane@example..com",
            "jane@example.com/#other", "jane@example.com?x=1", "jane@example.com#inbox",
            String(repeating: "a", count: 65) + "@example.com",
            "jane@" + String(repeating: "a", count: 64) + ".example",
            String(repeating: "x", count: MailDestination.maxBytes + 1)
        ] {
            precondition(MailDestination.url(for: input) == nil)
        }
    }

    static func checkWorkspaceLifecycle() {
        var state = SessionLifecycle()
        let pendingLaunch = state.generation
        precondition(state.accepts(pendingLaunch))
        precondition(!state.receive(.sessionDidBecomeActive))
        precondition(!state.receive(.screensDidWake))
        precondition(state.receive(.screensDidSleep))
        let suspended = state.generation
        precondition(!state.accepts(pendingLaunch) && !state.accepts(suspended))
        precondition(!state.receive(.screensDidSleep))
        precondition(!state.receive(.willSleep))
        precondition(!state.receive(.sessionDidResignActive))
        precondition(!state.restartPreview())
        precondition(!state.receive(.didWake))
        precondition(!state.receive(.screensDidWake))
        precondition(!state.canRestart && !state.restartPreview())
        precondition(!state.receive(.sessionDidBecomeActive))
        precondition(!state.receive(.didWake))
        precondition(state.generation == suspended && state.requiresPreview && state.canRestart)
        precondition(!state.accepts(pendingLaunch) && !state.accepts(suspended))

        precondition(state.restartPreview())
        state.invalidate() // normal preview launch retires the previous generation
        let fresh = state.generation
        precondition(state.accepts(fresh) && !state.accepts(pendingLaunch))
        precondition(!state.accepts(suspended))
        // A missed sleep still invalidates the dialog, launch and controller.
        precondition(state.receive(.didWake))
        precondition(!state.accepts(fresh) && state.requiresPreview && state.canRestart)
        precondition(state.restartPreview() && !state.accepts(fresh))

        for (loss, restore) in [
            (SessionLifecycle.Event.willSleep, SessionLifecycle.Event.didWake),
            (.sessionDidResignActive, .sessionDidBecomeActive),
            (.screensDidSleep, .screensDidWake)
        ] {
            let old = state.generation
            precondition(state.receive(loss) && !state.receive(loss))
            precondition(!state.restartPreview() && !state.accepts(old))
            precondition(!state.receive(restore) && state.requiresPreview)
            precondition(state.restartPreview() && !state.accepts(old))
        }
    }

    static func checkGlobalStop() {
        var key = GlobalStop()
        var attempts = 0
        var lookups = 0
        var otherCopy = true
        func register() -> Bool {
            attempts += 1
            return attempts == 3
        }
        func duplicate() -> Bool {
            lookups += 1
            return otherCopy
        }
        // In smoke tests or a paused session neither Carbon nor Launch
        // Services is touched. Never advertise keys before registration.
        precondition(!key.retry(enabled: false, install: register, duplicate: duplicate))
        precondition(attempts == 0 && lookups == 0 && key.title == "Stop")
        precondition(key.retry(enabled: true, install: register, duplicate: duplicate))
        precondition(!key.registered && key.anotherCopy && key.title == "Stop")
        precondition(key.status.contains("Quit the other copy"))
        precondition(key.detail.contains("Use Stop in this toolbar") && key.detail.contains("return here"))
        precondition(!key.retry(enabled: false, install: register, duplicate: duplicate))
        otherCopy = false
        // Registration can still fail after the duplicate exits. Do not
        // attribute the conflict to a copy that is no longer present.
        precondition(key.retry(enabled: true, install: register, duplicate: duplicate))
        precondition(!key.registered && !key.anotherCopy && key.title == "Stop")
        precondition(!key.detail.lowercased().contains("another copy") && key.detail.contains("Check setup"))
        precondition(key.retry(enabled: true, install: register, duplicate: duplicate))
        precondition(key.registered && !key.anotherCopy && key.title == "Stop  ⌃⌘.")
        precondition(key.detail == "Control + Command + period")
        for _ in 0..<3 {
            precondition(!key.retry(enabled: true, install: register, duplicate: duplicate))
        }
        precondition(attempts == 3 && lookups == 2 && key.registered)
    }

    static func checkDesktopModes() {
        let denied = ControlAccess(application: false, helper: nil)
        let allowed = ControlAccess(application: true, helper: true)
        let preview = Panel(live: false, voice: true, remote: true)
        precondition(DesktopMode.allCases.map { $0.title } == ["Preview only", "Launch only", "Live control"])
        precondition(DesktopMode(rawValue: -1) == nil && DesktopMode(rawValue: 3) == nil)
        precondition(DesktopMode(live: false, launchOnly: true) == .preview)
        let standard = HelperConfiguration(environment: [:], smokeTest: false, supportsWhisper: false)
        let keyboard = standard.launch(live: false, apiKey: nil, whisper: nil)!
        let api = standard.launch(live: false, apiKey: "active", whisper: nil)!
        for panel in [keyboard.panel, api.panel, preview] {
            for state: Panel.Connection in [.starting, .invalid, .disconnected] {
                precondition(panel.previewSetup(connection: state, access: denied, testing: false) == nil)
            }
            for access in [denied, ControlAccess(application: true, helper: false), allowed,
                           ControlAccess(application: true, helper: nil)] {
                precondition(panel.previewSetup(connection: .ready, access: access, testing: true) == nil)
                let offer = panel.previewSetup(connection: .ready, access: access, testing: false)!
                if access.application && access.helper != false {
                    precondition(offer == .choose && offer.draft == .preview)
                    precondition(offer.note.contains("Launch only") && offer.note.contains("Live control"))
                } else {
                    precondition(offer.title == "Set up Launch only…" && offer.draft == .launchOnly)
                }
                // Cancelling the draft leaves the verified preview in place.
                precondition(!panel.live && !panel.launchOnly && panel.mode == "Preview only")
            }
        }
        for start in [keyboard, api] {
            let draft = start.panel.previewSetup(connection: .ready, access: denied, testing: false)!.draft
            let applied = standard.launch(live: draft.live, launchOnly: draft == .launchOnly,
                                          apiKey: start.environment["OPENAI_API_KEY"], whisper: nil)!
            let extra = start.panel.voice ? ["--api"] : []
            precondition(start.arguments == ["--launcher"] + extra)
            precondition(applied.arguments == ["--launcher", "--launch-only"] + extra)
            precondition(applied.environment == start.environment && applied.panel.launchOnly)
        }
        for limited in [false, true] {
            let panel = Panel(live: true, voice: true, remote: true, launchOnly: limited)
            precondition(panel.previewSetup(connection: .ready, access: denied, testing: false) == nil)
            precondition(panel.previewSetup(connection: .ready, access: allowed, testing: false) == nil)
        }
        let env = ["RT_REMOTE_BASE_URL": "http://127.0.0.1:19041/v1",
                   "RT_REMOTE_MODEL": "qwen", "RT_REMOTE_API_KEY": String(repeating: "x", count: 32)]
        let config = HelperConfiguration(environment: env, smokeTest: false, supportsWhisper: false)
        for (selected, flags) in [
            (DesktopMode.preview, ["--launcher"]),
            (DesktopMode.launchOnly, ["--launcher", "--launch-only"]),
            (DesktopMode.control, ["--launcher", "--live"])
        ] {
            precondition(selected.needsWindowAccess == (selected == .control))
            let result = config.launch(live: selected.live, launchOnly: selected == .launchOnly,
                                       apiKey: nil, whisper: nil, remote: config.initialRemote)!
            precondition(result.arguments == flags && result.environment == env)
            precondition(result.panel.matches([selected.title, "#mic-icon", "true"]))
            precondition(DesktopMode(live: result.panel.live, launchOnly: result.panel.launchOnly) == selected)
            let text = selected.explanation(access: denied)
            precondition(!text.contains(env["RT_REMOTE_API_KEY"]!))
            if selected == .preview {
                precondition(text.contains("Launch only") && text.contains("without Accessibility"))
            } else {
                precondition(text.contains("Gmail") && text.contains("approval"))
            }
        }
        // Merely showing the suggestion never changes the actual verified panel.
        precondition(preview.matches(["Preview only", "#mic-icon", "true"]))
        precondition(!preview.matches(["Launch only", "#mic-icon", "true"]))
    }

    static func checkControlReview() {
        let current = ControlAccess.settingsPane(macOSMajor: 27)
        precondition(current == "Device Control and Data Access")
        precondition(ControlAccess.settingsPane(macOSMajor: 26) == "Accessibility")
        for app in [false, true] {
            for helper: Bool? in [nil, false, true] {
                let access = ControlAccess(application: app, helper: helper)
                precondition(access.passed == (app && helper == true))
                precondition(access.summary.contains(app ? "App: Allowed" : "App: Denied"))
                precondition(access.summary.contains(helper.map { $0 ? "helper: Passed" : "helper: Failed" }
                    ?? "helper: Not verified"))
                let guidance = access.recovery(pane: current)
                precondition(guidance.contains(access.summary))
                if app {
                    precondition(access.recoveryAction == nil)
                    precondition(!guidance.contains("click −"))
                    precondition(!guidance.contains("System Settings") && !guidance.contains("remove"))
                    if helper == false {
                        precondition(guidance.contains("helper failed") && guidance.contains("Check setup"))
                        precondition(guidance.contains("Leave this app’s permission on"))
                    } else if helper == nil {
                        precondition(guidance.contains("Check setup") && !guidance.contains("helper failed"))
                    }
                } else {
                    precondition(access.recoveryAction?.contains("Finder") == true)
                    precondition(access.recoveryAction?.contains("Open Settings") == true)
                    precondition(guidance.contains(current))
                }
            }
        }
        let denied = ControlAccess(application: false, helper: true)
        let guide = denied.recovery(pane: current)
        for instruction in [current, "Finder", "another build", "drag the app icon", "select Realtime Desktop and click −",
                            "quit and reopen this copy", "Session settings → Launch only → Apply and restart",
                            "Session settings → Live control → Apply and restart"] {
            precondition(guide.contains(instruction))
        }
        precondition(!guide.contains("turn off Launch only"))
        for mode in DesktopMode.allCases {
            let panel = Panel(live: mode.live, voice: true, remote: true, launchOnly: mode == .launchOnly)
            for connection: Panel.Connection in [.starting, .ready, .disconnected, .invalid] {
                for test in [true, false] {
                    for app in [true, false] {
                        for helper: Bool? in [true, false, nil] {
                            let access = ControlAccess(application: app, helper: helper)
                            let offer = panel.offerWindowAccess(connection: connection, access: access, testing: test)
                            precondition(offer == (connection == .ready && !test && mode != .control && !app))
                        }
                    }
                }
            }
        }

        var lifecycle = SessionLifecycle()
        var review = ControlReview()
        // App activation alone never launches a probe. Returning from
        // Settings requests a one-time status refresh, never an Apply.
        precondition(review.begin(in: lifecycle, diagnostics: false) == nil)
        review.openedSettings(in: lifecycle)
        let first = review.begin(in: lifecycle, diagnostics: false)!
        precondition(!first.diagnostics)
        precondition(review.begin(in: lifecycle, diagnostics: false) == nil)
        let explicit = review.begin(in: lifecycle, diagnostics: true)!
        precondition(explicit.diagnostics)
        precondition(!review.finish(first, in: lifecycle))
        precondition(review.finish(explicit, in: lifecycle))
        precondition(!review.finish(explicit, in: lifecycle)) // timeout raced exit
        review.openedSettings(in: lifecycle)
        lifecycle.invalidate() // switched providers before coming back
        precondition(review.begin(in: lifecycle, diagnostics: false) == nil)
        review.openedSettings(in: lifecycle)
        let delayed = review.begin(in: lifecycle, diagnostics: false)!
        precondition(lifecycle.receive(.sessionDidResignActive))
        precondition(!review.finish(delayed, in: lifecycle))
        precondition(review.begin(in: lifecycle, diagnostics: true) == nil)
        review.openedSettings(in: lifecycle)
        precondition(!lifecycle.receive(.sessionDidBecomeActive))
        precondition(lifecycle.restartPreview())
        precondition(review.begin(in: lifecycle, diagnostics: false) == nil)
        review.openedSettings(in: lifecycle)
        let fresh = review.begin(in: lifecycle, diagnostics: false)!
        precondition(review.finish(fresh, in: lifecycle))
    }

    static func checkHealth() throws {
        let key = "fixture-key-only"
        let server = try RemoteInference(base: "https://gpu.example.test:9443/v1/", token: key, model: "chat")
        let request = server.healthRequest
        let url = URL(string: "https://gpu.example.test:9443/v1/health")!
        precondition(request.httpMethod == "GET" && request.httpBody == nil && request.url == url)
        precondition(request.value(forHTTPHeaderField: "Authorization") == "Bearer " + key)
        precondition(request.timeoutInterval == 5)
        let config = RemoteInference.healthConfiguration
        precondition(config.urlCache == nil && config.urlCredentialStorage == nil && config.httpCookieStorage == nil)
        precondition(config.timeoutIntervalForResource == 5 && config.timeoutIntervalForRequest == 5)
        let tunnel = try RemoteInference(base: "http://127.0.0.1:9400/v1", token: key, model: "chat")
        precondition(tunnel.healthRequest.url?.absoluteString == "http://127.0.0.1:9400/v1/health")

        let valid = Data(#"{"status":"ready","model":"chat"}"#.utf8)
        precondition(ServerHealth.result(status: 200, data: valid, model: "chat") == .ready)
        precondition(ServerHealth.result(status: 200, data: valid, model: "Chat") == .mismatch)
        precondition(ServerHealth.result(status: 503, data: valid, model: "chat") == .unavailable)
        for status in [401, 403] {
            precondition(ServerHealth.result(status: status, data: valid, model: "chat") == .denied)
        }
        for status in [201, 204, 301, 302, 307, 308, 404, 500] {
            precondition(ServerHealth.result(status: status, data: valid, model: "chat") == .invalid)
        }
        for reply in ["", "private diagnostic " + key, #"{"status":"ready"}"#,
                      #"{"status":"loading","model":"chat"}"#, #"{"status":"ready","model":2}"#,
                      #"{"status":"ready","model":"chat"}"# + String(repeating: " ", count: 4096)] {
            let result = ServerHealth.result(status: 200, data: Data(reply.utf8), model: "chat")
            precondition(result == .invalid && !result.rawValue.contains(key))
        }

        // Invoke the actual redirect policy without ever starting a request.
        let session = URLSession(configuration: config)
        let task = session.dataTask(with: request)
        let redirect = HTTPURLResponse(url: url, statusCode: 307, httpVersion: nil, headerFields: nil)!
        let finished = DispatchSemaphore(value: 0)
        DirectRequest().urlSession(session, task: task, willPerformHTTPRedirection: redirect,
                                   newRequest: tunnel.healthRequest) { next in
            precondition(next == nil)
            finished.signal()
        }
        precondition(finished.wait(timeout: .now()) == .success)
        session.invalidateAndCancel()
    }

    static func checkOpenAIKey() {
        let key = "fixture-openai-key-only"
        func unused() -> String? { fatalError("Lower-priority key source was accessed") }
        precondition(OpenAIKey.resolve(entered: " \n" + key + " ", active: "active",
                                      saved: unused, environment: unused) == key)
        precondition(OpenAIKey.resolve(entered: " \t", active: "active",
                                      saved: unused, environment: unused) == "active")
        precondition(OpenAIKey.resolve(entered: "", active: nil,
                                      saved: { "saved" }, environment: unused) == "saved")
        precondition(OpenAIKey.resolve(entered: "", active: nil,
                                      saved: { nil }, environment: { "ambient" }) == "ambient")
        precondition(OpenAIKey.resolve(entered: "", active: nil,
                                      saved: { nil }, environment: { nil }) == nil)
        do {
            _ = try OpenAIKey.resolve(entered: "", active: nil,
                                      saved: { throw URLError(.userAuthenticationRequired) },
                                      environment: unused)
            fatalError("A failed Keychain read must stop selection")
        } catch {}

        // Construct, but never resume, a request. No credentials or network needed.
        let request = OpenAIKey.request(key)!
        precondition(request.url?.absoluteString == "https://api.openai.com/v1/models")
        precondition(request.httpMethod == "GET" && request.httpBody == nil && request.httpBodyStream == nil)
        precondition(request.value(forHTTPHeaderField: "Authorization") == "Bearer " + key)
        precondition(request.value(forHTTPHeaderField: "Accept") == "application/json")
        precondition(request.cachePolicy == .reloadIgnoringLocalCacheData && request.timeoutInterval == 5)
        precondition(!request.httpShouldHandleCookies && !RemoteInference.healthConfiguration.httpShouldSetCookies)
        for invalid in ["", "bad key", key + "\r\nX-Test: header", "Ω", String(repeating: "x", count: 4097)] {
            precondition(OpenAIKey.request(invalid) == nil)
        }
        let models = Data(#"{"object":"list","data":[{"id":"fixture-model"}]}"#.utf8)
        func reply(_ status: Int, _ data: Data, url: URL = OpenAIKey.endpoint) -> OpenAIKeyStatus {
            let http = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: nil)
            return .result(response: http, data: data, error: nil)
        }
        precondition(reply(200, models) == .listed)
        precondition(reply(200, models, url: URL(string: "https://example.test/v1/models")!) == .invalid)
        for malformed in ["", "private " + key, #"{"object":"list"}"#, #"{"object":"list","data":[{}]}"#,
                          #"{"object":"error","data":[]}"#] {
            precondition(reply(200, Data(malformed.utf8)) == .invalid)
        }
        precondition(reply(200, models + Data(repeating: 32, count: OpenAIKeyStatus.limit)) == .invalid)
        let expected: [(Int, OpenAIKeyStatus)] = [
            (401, .rejected), (403, .forbidden), (429, .limited),
            (204, .invalid), (302, .invalid), (307, .invalid), (500, .invalid)
        ]
        for (code, outcome) in expected {
            let result = reply(code, Data(("private " + key).utf8))
            precondition(result == outcome && !result.rawValue.contains(key))
        }
        precondition(OpenAIKeyStatus.result(response: nil, data: models, error: URLError(.timedOut)) == .timeout)
        precondition(OpenAIKeyStatus.result(response: nil, data: models, error: URLError(.cancelled)) == .unavailable)
        var lifetime = KeyCheckLifetime()
        let first = lifetime.begin()!
        precondition(lifetime.accepts(first) && lifetime.begin() == nil)
        lifetime.cancel()
        let second = lifetime.begin()!
        precondition(!lifetime.accepts(first) && lifetime.accepts(second))
        lifetime.invalidate()
        precondition(!lifetime.accepts(second) && lifetime.begin() == nil)
    }

    static func checkHelperConfiguration() {
        let managed = ["RT_LLAMA_SERVER": "/opt/Local Tools/llama-server",
                       "RT_GGUF_MODEL": "/Users/private/Model Ω.gguf"]
        let endpointKeys = ["RT_CHAT_BASE_URL", "RT_CHAT_MODEL", "RT_CHAT_API_KEY",
                            "RT_WORKER_BASE_URL", "RT_WORKER_MODEL", "RT_WORKER_API_KEY", "RT_WARM_PLANNER"]
        func rejected(_ source: [String: String], conflict: String) {
            let config = HelperConfiguration(environment: source, smokeTest: false, supportsWhisper: true)
            guard let issue = config.issue else { fatalError("Accepted ambiguous model configuration") }
            precondition(config.managedModels && issue.contains(conflict))
            precondition(!issue.contains("private") && !issue.contains("/opt"))
            precondition(config.launch(live: true, apiKey: "active", whisper: nil) == nil)
        }
        for name in endpointKeys + ["RT_PRIME_TEAM_ID"] {
            for value in ["", "private-value"] {
                var source = managed
                source[name] = value
                rejected(source, conflict: name)
            }
        }
        for name in managed.keys {
            let invalid: [String?] = [nil, "", "private/path", "~/private/path", "file:///private/path"]
            for value in invalid {
                var source = managed
                source[name] = value
                rejected(source, conflict: name)
            }
        }

        // Exercise all speech routes with managed models. Ambient credentials
        // and a Whisper setting cleared in the UI never reappear on restart.
        let ambient = ["OPENAI_API_KEY": "ambient", "RT_WHISPER_MODEL": "/stale",
                       "HTTPS_PROXY": "private", "DYLD_INSERT_LIBRARIES": "/private"]
        for whisper in [false, true] {
            for piper in [false, true] {
                for api in [false, true] {
                    var expected = managed
                    expected["RT_STATE_DIR"] = "/state"
                    if piper {
                        expected["RT_PIPER_MODEL"] = "/voice.onnx"
                        expected["RT_PIPER_PYTHON"] = "/bin/python"
                    }
                    let source = expected.merging(ambient) { _, new in new }
                    let config = HelperConfiguration(environment: source, smokeTest: false, supportsWhisper: true)
                    precondition(config.managedModels && config.issue == nil)
                    precondition(config.initialWhisper == "/stale")
                    let launch = config.launch(live: true, apiKey: api ? "active" : nil,
                                               whisper: whisper ? "/current" : nil)!
                    if whisper { expected["RT_WHISPER_MODEL"] = "/current" }
                    let needsKey = api && !(whisper && piper)
                    if needsKey { expected["OPENAI_API_KEY"] = "active" }
                    precondition(launch.environment == expected)
                    precondition(launch.arguments == ["--launcher", "--live"] + (needsKey ? ["--api"] : []))
                    precondition(launch.panel.live && launch.panel.voice == (whisper || api))
                }
            }
        }

        let custom = Dictionary(uniqueKeysWithValues: endpointKeys.map { ($0, "private-value") })
        let remote = HelperConfiguration(environment: custom, smokeTest: false, supportsWhisper: false)
        precondition(!remote.managedModels && remote.issue == nil)
        precondition(remote.launch(live: false, apiKey: nil, whisper: nil)!.environment == custom)
        let standard = HelperConfiguration(environment: ambient, smokeTest: false, supportsWhisper: true)
        let api = standard.launch(live: false, apiKey: "active", whisper: nil)!
        precondition(api.arguments == ["--launcher", "--api"] && api.environment == ["OPENAI_API_KEY": "active"])
        precondition(api.panel.matches(["Preview only", "#mic-icon", "false"]))
        let limited = standard.launch(live: true, launchOnly: true, apiKey: "active", whisper: nil)!
        precondition(limited.arguments == ["--launcher", "--launch-only", "--api"])
        precondition(limited.panel.live && limited.panel.launchOnly)
        precondition(limited.panel.matches(["Launch only", "#mic-icon", "false"]))
        precondition(!limited.panel.matches(["Live control", "#mic-icon", "false"]))
        precondition(!limited.panel.matches(["Preview only", "#mic-icon", "false"]))
        let reset = standard.launch(live: false, launchOnly: true, apiKey: nil, whisper: nil)!
        precondition(reset.arguments == ["--launcher"] && !reset.panel.live && !reset.panel.launchOnly)
        precondition(reset.panel.matches(["Preview only", "#keyboard", "false"]))

        var all = managed.merging(custom) { _, new in new }.merging(ambient) { _, new in new }
        all["RT_PRIME_TEAM_ID"] = "private-team"
        all["HOME"] = "/test"
        for name in ["RT_PIPER_MODEL", "RT_PIPER_PYTHON", "RT_ASR_MODEL", "RT_VOICE_MODEL", "RT_STATE_DIR"] {
            all[name] = "private-value"
        }
        // An explicit recognizer must never silently turn into API capture
        // in the smaller build. Only the isolated preview probe ignores it.
        for source in [ambient, ambient.merging(managed) { _, new in new }] {
            let unsupported = HelperConfiguration(environment: source, smokeTest: false, supportsWhisper: false)
            precondition(unsupported.issue?.contains("RT_WHISPER_MODEL") == true)
            precondition(unsupported.issue?.contains("/stale") == false)
            precondition(unsupported.launch(live: false, apiKey: "active", whisper: nil) == nil)
        }
        let small = HelperConfiguration(environment: managed, smokeTest: false, supportsWhisper: false)
        precondition(small.launch(live: false, apiKey: "active", whisper: nil)!.arguments == ["--launcher", "--api"])
        precondition(small.launch(live: false, apiKey: "active", whisper: "/unsupported") == nil)
        let smoke = HelperConfiguration(environment: all, smokeTest: true, supportsWhisper: false)
        precondition(!smoke.managedModels && smoke.issue == nil && smoke.initialWhisper == nil)
        let preview = smoke.launch(live: true, apiKey: "active", whisper: "/current")!
        precondition(preview.arguments == ["--launcher"] && preview.environment == ["HOME": "/test"])
        precondition(preview.panel.matches(["Preview only", "#keyboard", "false"]))
        precondition(!preview.panel.matches(["Preview only", "#mic-icon", "false"]))
        precondition(!preview.panel.matches(["Live control", "#keyboard", "false"]))
        let isolated = smoke.launch(live: true, launchOnly: true, apiKey: "active", whisper: "/current")!
        precondition(isolated.arguments == preview.arguments && isolated.environment == preview.environment)
        precondition(isolated.panel.matches(["Preview only", "#keyboard", "false"]))
        precondition(!isolated.panel.matches(["Launch only", "#keyboard", "false"]))
    }

    static func checkGatewayProfile() throws {
        let name = "RT_REMOTE_PROFILE"
        let base = "https://private.example.test/v1"
        let key = "first-test-token-only"
        let second = "other-test-token-only"
        let env = ["RT_REMOTE_BASE_URL": base, "RT_REMOTE_API_KEY": key, "RT_REMOTE_MODEL": "qwen"]
        func config(_ values: [String: String], smoke: Bool = false) -> HelperConfiguration {
            HelperConfiguration(environment: values, smokeTest: smoke, supportsWhisper: true)
        }
        func body(_ value: String) -> Data {
            Data(#"{"status":"ready","model":"qwen","profile":\#(value)}"#.utf8)
        }
        for id in ["prime-small-en-v1", "prime-base-en-v1", "prime-hosted-small-en-v1", "prime-hosted-base-en-v1",
                   "prime-vision-small-en-v1", "prime-vision-base-en-v1"] {
            let reply = body("\"\(id)\"")
            let (status, profile) = ServerHealth.checked(status: 200, data: reply, model: "qwen")
            precondition(status == .ready && profile?.rawValue == id)
            precondition(ServerHealth.checked(status: 200, data: reply, model: "other").1 == nil)
            precondition(ServerHealth.checked(status: 403, data: reply, model: "qwen").1 == nil)
            precondition(ServerHealth.checked(status: 200, data: reply, model: "qwen", serverTasks: true).1 == nil)

            var expected = env
            expected[name] = id
            let setup = config(expected)
            let current = setup.initialRemote!
            let privateVision = id.hasPrefix("prime-vision-")
            precondition(current.reviewedScreenModel == (privateVision ? "Qwen3-VL-4B-Instruct Q4_K_M" : nil))
            precondition(profile?.reviewedScreenModel == current.reviewedScreenModel)
            precondition(setup.launch(live: false, apiKey: nil, whisper: nil, remote: current)?.environment == expected)
            precondition(setup.launch(live: false, apiKey: nil, whisper: nil)!.environment[name] == nil)
            precondition(setup.launch(live: false, apiKey: "api", whisper: "/local")!.environment[name] == nil)
            precondition(config(expected, smoke: true).launch(live: false, apiKey: nil, whisper: nil,
                                                              remote: current)!.environment[name] == nil)
            let same = try RemoteInference(base: base + "/", token: "", model: "qwen", current: current)
            precondition(same.environment == expected)
            for changed in [
                try RemoteInference(base: base, token: second, model: "qwen", current: current),
                try RemoteInference(base: base, token: "", model: "other", current: current),
                try RemoteInference(base: "https://other.example.test/v1", token: key, model: "qwen", current: current)
            ] { precondition(changed.environment[name] == nil && changed.reviewedScreenModel == nil) }
            if privateVision {
                for alternate in ["Qwen", "custom"] {
                    let spoof = Data(#"{"status":"ready","model":"\#(alternate)","profile":"\#(id)"}"#.utf8)
                    let checked = ServerHealth.checked(status: 200, data: spoof, model: alternate)
                    precondition(checked.0 == .ready && checked.1 == nil)
                    var alternateEnvironment = expected
                    alternateEnvironment["RT_REMOTE_MODEL"] = alternate
                    let server = config(alternateEnvironment).initialRemote!
                    precondition(server.environment[name] == nil && server.reviewedScreenModel == nil)
                    var draft = RemoteTokenDraft()
                    draft.received(profile, from: server)
                    let selected = try draft.value(base: base, token: "", model: alternate, current: server)
                    precondition(selected.environment[name] == nil && selected.reviewedScreenModel == nil)
                }
            }
        }
        for invalid in ["null", "false", "3", "[]", "{}", #""unknown""#, #""prime-base-en-v1 ""#] {
            let (status, profile) = ServerHealth.checked(status: 200, data: body(invalid), model: "qwen")
            precondition(status == .ready && profile == nil)
        }
        let earlier = ServerHealth.checked(status: 200, data: Data(#"{"status":"ready","model":"qwen"}"#.utf8), model: "qwen")
        precondition(earlier.0 == .ready && earlier.1 == nil)
        let stray = config([name: "prime-base-en-v1"])
        precondition(stray.issue == nil && stray.initialRemote == nil)
        precondition(stray.launch(live: false, apiKey: nil, whisper: nil)!.environment.isEmpty)
        let invalid = config(env.merging([name: "bogus"]) { _, value in value })
        precondition(invalid.issue == nil && invalid.initialRemote?.environment == env)

        // Apply validates the exact checked inputs, even if a programmatic
        // edit bypassed the normal cancellation and revision notification.
        let active = config(env.merging([name: "prime-small-en-v1"]) { _, value in value }).initialRemote!
        var draft = RemoteTokenDraft()
        func selected(_ token: String, model: String = "qwen") throws -> RemoteInference {
            try draft.value(base: base, token: token, model: model, current: active)
        }
        let inherited = try selected("")
        precondition(inherited.environment[name] == "prime-small-en-v1")
        draft.tokenEdited(base: base)
        let checked = try selected(second)
        precondition(checked.environment[name] == nil)
        draft.received(.hostedBase, from: checked)
        let applied = try selected(second)
        precondition(applied.environment[name] == "prime-hosted-base-en-v1")
        let changedModel = try selected(second, model: "other")
        let blank = try selected("")
        precondition(changedModel.environment[name] == nil && blank.environment == env)
        draft.resetProfile()
        let afterReset = try selected(second)
        precondition(afterReset.environment[name] == nil)
        draft.received(.base, from: checked)
        draft.received(nil, from: checked)
        let unprofiled = try selected(second)
        precondition(unprofiled.environment[name] == nil)
        draft.received(.visionSmall, from: checked)
        let privateVision = try selected(second)
        precondition(privateVision.environment[name] == "prime-vision-small-en-v1")
        precondition(privateVision.reviewedScreenModel == "Qwen3-VL-4B-Instruct Q4_K_M")
        draft.resetProfile()
        let edited = try selected(second)
        precondition(edited.environment[name] == nil && edited.reviewedScreenModel == nil)
        draft.received(.base, from: checked)
        draft.addressEdited()
        let reverted = try selected("")
        precondition(reverted.environment == env)
    }

    static func checkRemote() throws {
        let base = "https://gpu.example.test:8443/v1"
        let key = "fixture-key-only"
        let model = "namespace/model-7.2_A:fast"
        let remote = try RemoteInference(base: base + "/", token: key, model: model)
        let env = ["RT_REMOTE_BASE_URL": base, "RT_REMOTE_API_KEY": key, "RT_REMOTE_MODEL": model]
        precondition(remote.environment == env)
        var delegated = env
        delegated["RT_REMOTE_TASKS"] = "server"
        let selectedTasks = HelperConfiguration(environment: delegated, smokeTest: false, supportsWhisper: false)
        precondition(selectedTasks.issue == nil && selectedTasks.initialRemote?.serverTasks == true)
        precondition(selectedTasks.forecastSetting == nil)
        for value in ["0", "1"] {
            let configuration = HelperConfiguration(environment: delegated.merging(["RT_FORECASTS": value]) { _, x in x },
                                                    smokeTest: false, supportsWhisper: false)
            let launch = configuration.launch(live: false, apiKey: nil, whisper: nil, remote: configuration.initialRemote)
            precondition(configuration.forecastSetting == value && launch?.environment["RT_FORECASTS"] == value)
        }
        precondition(selectedTasks.launch(live: false, apiKey: nil, whisper: nil, remote: selectedTasks.initialRemote)?.environment == delegated)
        precondition(selectedTasks.launch(live: false, apiKey: nil, whisper: nil)?.environment["RT_REMOTE_TASKS"] == nil)
        for bad in [["RT_REMOTE_TASKS": "server"], env.merging(["RT_REMOTE_TASKS": "local"]) { _, x in x }] {
            precondition(HelperConfiguration(environment: bad, smokeTest: false, supportsWhisper: false).issue != nil)
        }
        let enabled = Data(#"{"status":"ready","model":"x","server_tasks":true}"#.utf8)
        let disabled = Data(#"{"status":"ready","model":"x"}"#.utf8)
        precondition(ServerHealth.result(status: 200, data: enabled, model: "x", serverTasks: true) == .ready)
        precondition(ServerHealth.result(status: 200, data: disabled, model: "x", serverTasks: true) == .noQueue)
        let tunnel = try RemoteInference(base: "http://127.0.0.1:8800/v1", token: key, model: model)
        precondition(tunnel.base == "http://127.0.0.1:8800/v1")
        let same = try RemoteInference(base: base, token: "", model: "new", current: remote)
        precondition(same.environment["RT_REMOTE_API_KEY"] == key)
        // A checked token stays in the secure field until the address changes.
        // Neither a second Check nor Apply may silently use it on a new host.
        var draft = RemoteTokenDraft()
        let fresh = "fresh-fixture-token"
        let other = "https://other.example.test/v1"
        draft.tokenEdited(base: base)
        let checked = try draft.value(base: base, token: fresh, model: model, current: remote)
        precondition(checked.healthRequest.value(forHTTPHeaderField: "Authorization") == "Bearer " + fresh)
        let revised = try draft.value(base: base, token: fresh, model: "new", current: remote)
        precondition(revised.environment["RT_REMOTE_API_KEY"] == fresh)
        // Even without an edit callback, a field value must match its original destination.
        precondition((try? draft.value(base: other, token: fresh, model: model, current: remote)) == nil)
        draft.addressEdited()
        for stale in [fresh, ""] {
            precondition((try? draft.value(base: other, token: stale, model: model, current: remote)) == nil)
        }
        let original = try draft.value(base: base, token: "", model: model, current: remote)
        precondition(original.environment == env)
        let replacement = "different-fixture-token"
        draft.tokenEdited(base: other)
        let applied = try draft.value(base: other, token: replacement, model: model, current: remote)
        precondition(applied.environment["RT_REMOTE_BASE_URL"] == other)
        precondition(applied.environment["RT_REMOTE_API_KEY"] == replacement)
        precondition(applied.healthRequest.value(forHTTPHeaderField: "Authorization") == "Bearer " + replacement)
        precondition((try? draft.value(base: tunnel.base, token: replacement, model: model, current: nil)) == nil)
        for server in ["https://other.example.test/v1", "https://gpu.example.test/v1", tunnel.base] {
            precondition((try? RemoteInference(base: server, token: "", model: model, current: remote)) == nil)
        }
        for server in ["", "http://gpu.example.test/v1", "http://127.0.0.1/v1", "http://localhost:8800/v1",
                       "http://127.0.0.1:0/v1", "http://127.0.0.1:80/v1", "https://gpu.example.test:99999/v1",
                       "https://user@example.test/v1", "https://" + String(repeating: "h", count: 2048) + "/v1",
                       "https://127.0.0.1:8080@example.test/v1", "https://host/v1/../v1", "https://host/%76%31",
                       "https://host/v2", base + "//", base + "/chat", base + "?q=1", base + "#hidden"] {
            precondition((try? RemoteInference(base: server, token: key, model: model)) == nil)
        }
        for secret in ["", String(repeating: "x", count: 15), key + " ", key + "\n", key + "漢",
                       String(repeating: "x", count: 4097)] {
            precondition((try? RemoteInference(base: base, token: secret, model: model)) == nil)
        }
        for alias in ["", "a b", "a?", "aΩ", "a\n", "a&b", String(repeating: "m", count: 129)] {
            precondition((try? RemoteInference(base: base, token: key, model: alias)) == nil)
        }
        _ = try RemoteInference(base: "https://example.test/v1", token: String(repeating: "x", count: 4096),
                                model: String(repeating: "m", count: 128))

        func config(_ input: [String: String]) -> HelperConfiguration {
            HelperConfiguration(environment: input, smokeTest: false, supportsWhisper: false)
        }
        var ambient = env
        ambient["OPENAI_API_KEY"] = "ambient"
        let explicit = config(ambient)
        precondition(explicit.initialRemote?.environment == env && explicit.issue == nil)
        let launch = explicit.launch(live: true, apiKey: nil, whisper: nil, remote: explicit.initialRemote)!
        precondition(launch.environment == env && launch.arguments == ["--launcher", "--live"])
        precondition(launch.panel.matches(["Live control", "#mic-icon", "true"]))
        precondition(!launch.panel.matches(["Launch only", "#mic-icon", "true"]))
        let limited = explicit.launch(live: true, launchOnly: true, apiKey: nil, whisper: nil,
                                      remote: explicit.initialRemote)!
        precondition(limited.environment == env && limited.arguments == ["--launcher", "--launch-only"])
        precondition(limited.panel.matches(["Launch only", "#mic-icon", "true"]))
        precondition(!limited.panel.matches(["Launch only", "#mic-icon", "false"]))
        precondition(limited.panel.connection(after: .ready, controls: ["Live control", "#mic-icon", "true"]) == .invalid)
        precondition(!launch.panel.matches(["Live control", "#mic-icon", "false"]))
        precondition(!launch.panel.matches(["Live control", "#mic-icon"]))
        precondition(explicit.launch(live: true, apiKey: "mixed", whisper: nil, remote: remote) == nil)
        precondition(explicit.launch(live: true, apiKey: nil, whisper: "/local", remote: remote) == nil)
        let smoke = HelperConfiguration(environment: ambient, smokeTest: true, supportsWhisper: true)
        precondition(smoke.issue == nil && smoke.initialRemote == nil)
        let probe = smoke.launch(live: true, apiKey: key, whisper: "/local", remote: remote)!
        precondition(probe.environment.isEmpty && !probe.panel.voice && !probe.panel.remote)

        func rejected(_ input: [String: String]) {
            let bad = config(input)
            precondition(bad.initialRemote == nil && bad.issue != nil)
            precondition(!bad.issue!.contains(key) && !bad.issue!.contains("gpu.example"))
            precondition(bad.launch(live: true, apiKey: "fallback", whisper: nil) == nil)
        }
        for name in env.keys { rejected(env.filter { $0.key != name }) }
        for name in ["RT_WHISPER_MODEL", "RT_LLAMA_SERVER", "RT_GGUF_MODEL", "RT_CHAT_API_KEY",
                     "RT_CHAT_BASE_URL", "RT_CHAT_MODEL", "RT_WORKER_MODEL", "RT_WORKER_API_KEY",
                     "RT_WORKER_BASE_URL", "RT_WARM_PLANNER", "RT_PIPER_MODEL", "RT_PIPER_PYTHON",
                     "RT_VOICE_MODEL", "RT_ASR_MODEL", "RT_PRIME_TEAM_ID"] {
            var invalid = env
            invalid[name] = ""
            rejected(invalid)
        }
        // UI selection replaces standard provider settings without copying
        // provider keys, paths or endpoint options to the server process.
        let custom = config(["HOME": "/test", "RT_STATE_DIR": "/state", "RT_CHAT_API_KEY": "private",
                             "RT_PIPER_MODEL": "/voice", "RT_CHAT_BASE_URL": "https://other.example.test"])
        let chosen = custom.launch(live: false, apiKey: nil, whisper: nil, remote: remote)!
        let expected = env.merging(["HOME": "/test", "RT_STATE_DIR": "/state"]) { _, new in new }
        precondition(chosen.arguments == ["--launcher"] && chosen.environment == expected)
        precondition(chosen.panel.matches(["Preview only", "#mic-icon", "true"]))
        let cleared = explicit.launch(live: false, apiKey: nil, whisper: nil)!
        precondition(cleared.environment.isEmpty && cleared.panel.matches(["Preview only", "#keyboard", "false"]))

        let prime = "https://api.pinference.ai/api/v1"
        let settings = ["RT_CHAT_BASE_URL": prime, "RT_CHAT_API_KEY": "fixture-prime-key",
                        "RT_PRIME_TEAM_ID": "Team_A-42"]
        for suffix in ["", "/"] {
            var input = settings
            input["RT_CHAT_BASE_URL"] = prime + suffix
            let planner = config(input)
            precondition(planner.issue == nil)
            precondition(planner.launch(live: false, apiKey: nil, whisper: nil)?.environment == input)
            precondition(planner.launch(live: false, apiKey: nil, whisper: nil, remote: remote)?.environment == env)
        }
        for (field, values) in [
            ("RT_CHAT_BASE_URL", ["", prime + "//", prime + "/../v1", "https://other.example.test/api/v1"]),
            ("RT_CHAT_API_KEY", ["", "bad key"]),
            ("RT_PRIME_TEAM_ID", ["", "bad key", "a\nb", "nonASCIIΩ", String(repeating: "A", count: 129)])
        ] {
            for value in values {
                var invalid = settings
                invalid[field] = value
                rejected(invalid)
            }
        }
        rejected(settings.filter { $0.key != "RT_CHAT_BASE_URL" })
        rejected(settings.filter { $0.key != "RT_CHAT_API_KEY" })
    }

    static func checkCapture(_ line: String) {
        let keyboard = Session(line)!
        let local = Session(line, panel: Panel(live: true, voice: true))!
        let root = URL(string: local.root)!
        precondition(local.panel.matches(["Live control", "#mic-icon", "false"]))
        let invalid: [[String]] = [[], ["Live control"], ["Offline", "#mic-icon"],
                                   ["Live control", "#keyboard"], ["Preview only", "#mic-icon"]]
        for controls in invalid {
            precondition(!local.panel.matches(controls))
        }
        precondition(!local.panel.matches(nil))
        let ready = ["Live control", "#mic-icon", "false"]
        var connection = local.panel.connection(after: .starting, controls: [])
        precondition(connection == .starting)
        connection = local.panel.connection(after: connection, controls: ready)
        precondition(connection == .ready)
        connection = local.panel.connection(after: connection, controls: [])
        precondition(connection == .disconnected)
        precondition(local.panel.connection(after: connection, controls: []) == .disconnected)
        precondition(local.panel.connection(after: connection, controls: ready) == .ready)
        connection = local.panel.connection(after: connection, controls: ["Live control", "#mic-icon", "true"])
        precondition(connection == .invalid)
        precondition(local.panel.connection(after: connection, controls: ready) == .invalid)
        precondition(local.panel.connection(after: .ready, controls: nil) == .invalid)
        func prompt(_ link: Session, page: URL, ready: Bool = true, scheme: String = "http",
                    host: String = "127.0.0.1", port: Int = 31415, main: Bool = true, mic: Bool = true) -> Bool {
            link.permitsMicrophone(ready: ready, page: page, scheme: scheme, host: host, port: port,
                                   mainFrame: main, microphoneOnly: mic)
        }
        precondition(prompt(local, page: root))
        precondition(!prompt(keyboard, page: root))
        precondition(!prompt(local, page: root, ready: false))
        precondition(!prompt(local, page: local.url)) // token still visible
        precondition(!prompt(local, page: local.stopURL))
        precondition(!prompt(local, page: root, scheme: "https"))
        precondition(!prompt(local, page: root, host: "localhost"))
        precondition(!prompt(local, page: root, port: local.port + 1))
        precondition(!prompt(local, page: root, main: false))
        precondition(!prompt(local, page: root, mic: false))
    }

    static func main() throws {
        for result: Bool? in [nil, true, false] {
            precondition(ControlAccess(application: false, helper: result).nextStep.contains("allow this copy"))
        }
        precondition(ControlAccess(application: true, helper: nil).nextStep.contains("Apply live control"))
        precondition(ControlAccess(application: true, helper: false).nextStep.contains("helper failed"))
        precondition(ControlAccess(application: true, helper: true).nextStep.contains("passed"))
        checkVoiceActivity()
        checkMailDestination()
        checkWorkspaceLifecycle()
        checkGlobalStop()
        checkDesktopModes()
        checkControlReview()
        checkHelperConfiguration()
        try checkRemote()
        try checkGatewayProfile()
        try checkHealth()
        checkOpenAIKey()
        let key = String(repeating: "Ab19", count: 10)
        let root = "http://127.0.0.1:31415/"
        let suffix = "#token=" + key
        checkCapture(root + suffix)
        guard let valid = Session(root + suffix) else { fatalError("valid link refused") }
        precondition(valid.port == 31415 && valid.token == key)
        precondition(valid.allows(valid.url) && valid.allows(URL(string: root)))
        precondition(valid.acknowledgesStop(status: 204, at: URL(string: root + "stop")))
        precondition(!valid.acknowledgesStop(status: 200, at: valid.stopURL))
        precondition(!valid.acknowledgesStop(status: 204, at: URL(string: root)))
        precondition(!valid.acknowledgesStop(status: 204, at: URL(string: "http://127.0.0.1:31234/stop")))
        for bad in [
            "https://127.0.0.1:31415/", "http://localhost:31415/",
            "http://127.0.0.1:31415@login.example/", "http://login.example@127.0.0.1:31415/",
            root + "path", root + "?t=x", "http://127.0.0.1:80/", "http://127.0.0.1:99999/"
        ] {
            precondition(Session(bad + suffix) == nil)
            precondition(!valid.allows(URL(string: bad + suffix)))
        }
        for bad in ["", "#token=small", suffix + ".", suffix + "&other=1", suffix + "\n", suffix + "%41"] {
            precondition(Session(root + bad) == nil)
        }
        let confidential = "/Users/private/customer.pdf?token=" + key
        let issues: [(String, StartupIssue)] = [
            ("Mac is locked or inactive.", .locked),
            ("Another process owns the task store.", .conflict),
            ("Cannot create task directory.", .storage),
            ("Loading speech model failed", .model),
            ("Cannot launch local Piper voice.", .voice),
            ("Invalid model endpoint.", .planner),
            ("Invalid RT_REMOTE_API_KEY.", .remote),
            ("Use an HTTPS inference URL ending in /v1 or a loopback tunnel.", .remote),
            ("Cannot resolve RT_LLAMA_SERVER.", .managed),
            ("Invalid file for RT_GGUF_MODEL.", .managed),
            ("Unset RT_CHAT_API_KEY when using managed local models.", .managed),
            ("Cannot configure local model transport.", .managed),
            ("Cannot inspect local model settings.", .managed),
            ("Model settings must name regular files.", .managed),
            ("No WindowServer session.", .access),
            ("--api requires OPENAI_API_KEY", .api),
            ("Unrecognized message", .unknown)
        ]
        for (hint, expected) in issues {
            let issue = StartupIssue.classify(hint + " " + confidential)
            precondition(issue == expected)
            precondition(!issue.rawValue.contains(key) && !issue.rawValue.contains("customer.pdf"))
        }
        let lifetime = ChildLifetime()
        for command in ["/bin/cat", "/bin/sleep"] {
            let child = Process()
            let input = Pipe()
            child.executableURL = URL(fileURLWithPath: command)
            let ignoresEOF = command.hasSuffix("sleep")
            child.arguments = ignoresEOF ? ["10"] : []
            child.standardInput = input
            child.standardOutput = FileHandle.nullDevice
            try child.run()
            lifetime.finish(child, input: input)
            precondition(lifetime.retiring.wait(timeout: .now() + 5) == .success)
            precondition(!child.isRunning)
            precondition(child.terminationReason == (ignoresEOF ? .uncaughtSignal : .exit))
            if !ignoresEOF { precondition(child.terminationStatus == 0) }
        }
        print("Origin, navigation, model routing, smoke isolation, private diagnostics and helper shutdown passed")
    }
}
