#if RT_KEYCHAIN_ACCEPTANCE
import Darwin
import Foundation
import Security

/// Build separately with test-keychain.sh. The app never links this entry point.
@main
enum KeychainAcceptance {
    private enum Failure: Error { case random, readback, removal }

    private static func dummy() throws -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        let result = bytes.withUnsafeMutableBytes { buffer in
            SecRandomCopyBytes(kSecRandomDefault, buffer.count, buffer.baseAddress!)
        }
        guard result == errSecSuccess else { throw Failure.random }
        return Data(bytes).base64EncodedString()
    }

    private static func check() throws {
        let first = try dummy()
        let second = try dummy()
        guard first != second else { throw Failure.random }
        try Credentials.createTestItem(first)
        var removed = false
        defer {
            if !removed { try? Credentials.write(nil) }
        }
        guard try Credentials.read() == first else { throw Failure.readback }
        try Credentials.write(second)
        guard try Credentials.read() == second else { throw Failure.readback }
        try Credentials.write(nil)
        guard try Credentials.read() == nil else { throw Failure.removal }
        removed = true
    }

    static func main() {
        guard geteuid() != 0,
              CommandLine.arguments.dropFirst().elementsEqual(["--disposable-test-account"]),
              ProcessInfo.processInfo.environment["RT_DISPOSABLE_MAC"] == "1" else { exit(2) }
        // No raw status, identifiers, values or error descriptions leave the check.
        do { try check() }
        catch { exit(1) }
    }
}
#endif
