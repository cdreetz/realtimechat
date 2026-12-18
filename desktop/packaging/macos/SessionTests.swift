import Foundation

@main struct SessionTests {
    static func main() {
        let key = String(repeating: "Ab19", count: 10)
        let root = "http://127.0.0.1:31415/"
        let suffix = "#token=" + key
        guard let valid = Session(root + suffix) else { fatalError("valid link refused") }
        precondition(valid.port == 31415 && valid.token == key)
        precondition(valid.allows(valid.url) && valid.allows(URL(string: root)))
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
        print("Session origin, token and navigation tests passed")
    }
}
