import Foundation
import Security

enum Credentials {
    static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "com.cdreetz.RealtimeDesktop.openai",
        kSecAttrAccount as String: "OPENAI_API_KEY"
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

    static func write(_ key: String?) throws {
        let code: OSStatus
        if let key {
            let data = [kSecValueData as String: Data(key.utf8)]
            let updated = SecItemUpdate(query as CFDictionary, data as CFDictionary)
            if updated == errSecItemNotFound {
                var record = query
                record[kSecValueData as String] = Data(key.utf8)
                // Use the same default macOS keychain as read/update/delete.
                // kSecAttrAccessible requires Data Protection or sync on Mac.
                code = SecItemAdd(record as CFDictionary, nil)
            } else {
                code = updated
            }
        } else {
            code = SecItemDelete(query as CFDictionary)
            if code == errSecItemNotFound { return }
        }
        guard code == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(code))
        }
    }
}
