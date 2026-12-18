import Darwin
import Foundation

/// One configuration packet, one connected-panel receipt and (only during
/// the synthetic trial) one report. Both peers check the other's PID first.
struct BridgeRequest: Codable, Sendable {
    let configuration: [String: String]
    let fixture: Data?
}

enum BridgeWire {
    static let ready = Data("READY\n".utf8)
    static let acknowledged = Data("OK".utf8)
    static let maxRequest = 288 * 1024

    static func send(_ handle: FileHandle, _ data: Data) -> Bool {
        guard !data.isEmpty, data.count <= maxRequest else { return false }
        var size = UInt32(data.count).bigEndian
        do {
            try handle.write(contentsOf: Data(bytes: &size, count: 4) + data)
            return true
        } catch { return false }
    }

    static func receive(_ handle: FileHandle, limit: Int, timeout: Int32) -> Data? {
        // The peer may be waiting on WebKit. Wait before entering any
        // bounded socket read, and cap the whole frame, including its header.
        let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(timeout) * 1_000_000
        func exact(_ size: Int) -> Data? {
            var result = Data()
            while result.count < size {
                let now = DispatchTime.now().uptimeNanoseconds
                guard now < deadline else { return nil }
                var event = pollfd(fd: handle.fileDescriptor, events: Int16(POLLIN), revents: 0)
                let rc = poll(&event, 1, Int32((deadline - now) / 1_000_000))
                if rc < 0 && errno == EINTR { continue }
                guard rc > 0, event.revents & Int16(POLLIN) != 0,
                      let part = try? handle.read(upToCount: size - result.count),
                      !part.isEmpty else { return nil }
                result.append(part)
            }
            return result
        }
        guard let header = exact(4) else { return nil }
        let length = header.reduce(0) { ($0 << 8) | Int($1) }
        guard length > 0, length <= limit else { return nil }
        return exact(length)
    }
}
