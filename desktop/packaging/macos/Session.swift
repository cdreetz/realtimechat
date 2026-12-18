import Foundation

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

    func allows(_ request: URL?) -> Bool {
        request == url || request?.absoluteString == root
    }
}
