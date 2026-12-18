import Foundation
import Security

enum Credentials {
    #if RT_KEYCHAIN_ACCEPTANCE
    // The separately compiled check cannot address the app's service or
    // account. Neither identifier may be supplied by a caller.
    private static let service = "com.cdreetz.RealtimeDesktop.test." + UUID().uuidString
    private static let account = "fixture-" + UUID().uuidString
    #else
    private static let service = "com.cdreetz.RealtimeDesktop.openai"
    private static let account = "OPENAI_API_KEY"
    #endif

    private static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: service,
        kSecAttrAccount as String: account
    ]

    static func read() throws -> String? {
        var request = query
        request[kSecReturnData as String] = true
        var result: CFTypeRef?
        let code = SecItemCopyMatching(request as CFDictionary, &result)
        if code == errSecItemNotFound { return nil }
        guard code == errSecSuccess, let data = result as? Data else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(code))
        }
        return String(data: data, encoding: .utf8)
    }

    private static func add(_ key: String) throws {
        var record = query
        record[kSecValueData as String] = Data(key.utf8)
        // Use the same default macOS keychain as read/update/delete.
        // kSecAttrAccessible requires Data Protection or sync on Mac.
        let code = SecItemAdd(record as CFDictionary, nil)
        guard code == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(code))
        }
    }

    #if RT_KEYCHAIN_ACCEPTANCE
    // Establish exclusive creation before permitting updates or cleanup.
    // A duplicate is an error. Never overwrite or delete a preexisting item.
    static func createTestItem(_ key: String) throws { try add(key) }
    #endif

    static func write(_ key: String?) throws {
        let code: OSStatus
        if let key {
            let data = [kSecValueData as String: Data(key.utf8)]
            code = SecItemUpdate(query as CFDictionary, data as CFDictionary)
            if code == errSecItemNotFound { return try add(key) }
        } else {
            code = SecItemDelete(query as CFDictionary)
            if code == errSecItemNotFound { return }
        }
        guard code == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(code))
        }
    }
}
