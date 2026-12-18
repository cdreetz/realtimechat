import Foundation

@main struct SessionTests {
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
        for name in endpointKeys {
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

        var all = managed.merging(custom) { _, new in new }.merging(ambient) { _, new in new }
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
    }

    static func main() throws {
        checkHelperConfiguration()
        let key = String(repeating: "Ab19", count: 10)
        let root = "http://127.0.0.1:31415/"
        let suffix = "#token=" + key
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
            ("Another process owns the task store.", .conflict),
            ("Cannot create task directory.", .storage),
            ("Loading speech model failed", .model),
            ("Cannot launch local Piper voice.", .voice),
            ("Invalid model endpoint.", .planner),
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
