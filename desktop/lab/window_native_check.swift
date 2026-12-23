// Standalone test executable. Build with WindowControls.swift only.
// Never enumerates other apps' windows, requests AX, posts input or activates.
import AppKit
import QuartzCore

@main @MainActor
struct NativeWindowCheck {
    struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ message: String) { description = message }
    }

    static func main() {
        do { try check() }
        catch {
            print("Native window check failed: \(error)")
            exit(1)
        }
    }

    static func check() throws {
        let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let app = NSApplication.shared
        guard app.setActivationPolicy(.accessory) else { throw Failure("Activation policy") }
        let display = CGMainDisplayID()
        let bounds = CGDisplayBounds(display)
        let mac = Desktop.mac
        guard let area = mac.workArea(display, bounds), area.width >= 640, area.height >= 400 else {
            throw Failure("No suitable main display")
        }
        // AppKit's bottom-left and Quartz's top-left frames use the same units.
        func flip(_ r: CGRect) -> CGRect {
            CGRect(x: r.minX, y: bounds.maxY - r.maxY, width: r.width, height: r.height)
        }
        var windows = [NSWindow]()
        defer {
            for window in windows { window.orderOut(nil); window.close() }
        }
        for i in 0..<2 {
            let window = NSWindow(contentRect: CGRect(x: 0, y: 0, width: 270, height: 180),
                                  styleMask: [.titled, .resizable, .miniaturizable],
                                  backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.ignoresMouseEvents = true
            window.hasShadow = false
            window.alphaValue = 0.01
            window.collectionBehavior = [.ignoresCycle, .transient]
            window.title = "Voice Lab owned test \(i)"
            window.setFrame(flip(CGRect(x: area.minX + 40 + CGFloat(i * 100), y: area.minY + 50,
                                        width: 270, height: 180)), display: false)
            window.orderBack(nil)
            window.displayIfNeeded()
            windows.append(window)
        }
        let owned = windows
        let ids = owned.map { CGWindowID($0.windowNumber) }
        func observed(_ index: Int) -> WindowRow? {
            // Commit pending AppKit changes before asking the other process
            // for the frame. This test has no application event loop.
            CATransaction.flush()
            let id = ids[index]
            // The CoreGraphics array ABI expects raw window IDs, not CFNumbers.
            var rawID = UnsafeRawPointer(bitPattern: UInt(id))
            guard let query = CFArrayCreate(nil, &rawID, 1, nil),
                  let rows = CGWindowListCreateDescriptionFromArray(query) as? [[String: Any]],
                  let row = rows.first, row[kCGWindowNumber as String] as? CGWindowID == id,
                  row[kCGWindowOwnerPID as String] as? pid_t == getpid(),
                  row[kCGWindowIsOnscreen as String] as? Bool == true,
                  let raw = row[kCGWindowBounds as String] as? NSDictionary,
                  let frame = CGRect(dictionaryRepresentation: raw) else { return nil }
            return WindowRow(id: id, pid: getpid(), app: "Owned", title: owned[index].title, frame: frame)
        }
        // Only the permission and cross-process AX backend are substituted.
        // Both the AppKit frames and independent WindowServer reads are real.
        var writes = 0
        let desktop = Desktop(workArea: mac.workArea,
            rows: { _ in owned.indices.compactMap(observed) },
            handles: { pid, _ in
                guard pid == getpid() else { return nil }
                return owned.map { window in
                    WindowHandle(title: window.title, frame: flip(window.frame),
                        read: { flip(window.frame) }, writable: { _ in true },
                        write: { attribute, requested in
                            var r = flip(window.frame)
                            switch attribute {
                            case kAXSizeAttribute: r.size = requested.size
                            case kAXPositionAttribute: r.origin = requested.origin
                            default: return false
                            }
                            writes += 1
                            window.setFrame(flip(r), display: false)
                            return true
                        })
                }
            }, trusted: { true }, now: mac.now)
        let controls = WindowControls(desktop)
        func run(_ command: WindowCommand) throws -> [String: Any] {
            let output = controls.run(command, display: display, bounds: bounds, live: { true })
            guard output.hasPrefix("window "), let data = Data(base64Encoded: String(output.dropFirst(7))),
                  let receipt = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw Failure("Malformed window reply")
            }
            return receipt
        }
        let start = mac.now()
        let listing = try run(.list)
        guard let rows = listing["windows"] as? [[String: Any]], rows.count == 2,
              rows.compactMap({ $0["window_id"] as? CGWindowID }) == ids else { throw Failure("Owned list") }
        let halves = [CGRect(x: 0, y: 0, width: 500, height: 1000),
                      CGRect(x: 500, y: 0, width: 500, height: 1000)]
        for i in owned.indices {
            let result = try run(.place(ids[i], halves[i]))
            guard result["ok"] as? Bool == true else { throw Failure("Placement \(i) failed: \(result)") }
        }
        guard let left = observed(0)?.frame, let right = observed(1)?.frame,
              left.maxX == right.minX, left.union(right) == area, left.height == area.height,
              right.height == area.height, abs(left.width - right.width) <= 1 else {
            throw Failure("WindowServer did not see two adjoining halves")
        }
        let elapsed = (mac.now() - start) * 1000
        let posted = writes
        let reused = try run(.place(ids[0], halves[1]))
        _ = try run(.list)
        var moved = left
        moved.size.height -= 50
        owned[0].setFrame(flip(moved), display: false)
        let stale = try run(.place(ids[0], halves[1]))
        guard [reused, stale].allSatisfy({ $0["error"] as? String == "window_changed" }),
              posted == writes, observed(0)?.frame == moved else { throw Failure("Stale window accepted") }
        guard !app.isActive, front == NSWorkspace.shared.frontmostApplication?.processIdentifier else {
            throw Failure("Foreground changed during test")
        }
        print("owned=2 verified=2 gap_pt=0 stale_rejected=2 writes=\(writes) focus_unchanged=true list_and_tile_ms=\(String(format: "%.1f",elapsed))")
    }
}
