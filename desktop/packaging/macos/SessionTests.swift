import Foundation

@main struct SessionTests {
    static func main() throws {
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
        print("Origin, navigation, private diagnostics and graceful/forced helper shutdown passed")
    }
}
