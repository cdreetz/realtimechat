import AppKit
import Darwin
import ScreenCaptureKit

// One frame, only on an explicit request from the bundled Rust helper.
// Return a bounded JPEG over its private pipe. No screen data goes to disk.
enum VisionFrame {
    static func unlocked() -> Bool {
        guard let state = CGSessionCopyCurrentDictionary() as? [String: Any],
              state["kCGSSessionOnConsoleKey"] as? Bool == true else { return false }
        return state["CGSSessionScreenIsLocked"] == nil ||
            state["CGSSessionScreenIsLocked"] as? Bool == false
    }
    static func launchedByHelper() -> Bool {
        let parent = getppid()
        var path = [CChar](repeating: 0, count: 4096)
        guard parent > 1, isatty(STDOUT_FILENO) == 0,
              proc_pidpath(parent, &path, UInt32(path.count)) > 0 else { return false }
        let executable = URL(fileURLWithPath: String(cString: path)).standardizedFileURL
        return executable == Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers/realtime-desktop").standardizedFileURL
    }

    @available(macOS 14, *)
    static func image(button: Bool) async throws -> Data {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let display = content.displays.first(where: { $0.displayID == CGMainDisplayID() }),
              display.width > 0, display.height > 0 else { throw CaptureError.unavailable }
        var excluded = content.applications.filter { $0.bundleIdentifier == "com.cdreetz.RealtimeDesktop" }
        if button {
            // The native hit test ignores exactly the verified launcher. Another copy
            // covering the target would make the reviewed image inconsistent.
            guard let value = ProcessInfo.processInfo.environment["RT_REVIEW_OWNER_PID"],
                  let owner = Int32(value), owner > 1,
                  let executable = NSRunningApplication(processIdentifier: owner)?.executableURL,
                  executable.standardizedFileURL == Bundle.main.executableURL?.standardizedFileURL
            else { throw CaptureError.unavailable }
            excluded = excluded.filter { $0.processID == owner }
            guard excluded.count == 1 else { throw CaptureError.unavailable }
        }
        let filter = SCContentFilter(display: display, excludingApplications: excluded, exceptingWindows: [])
        let scale = min(1.0, 1536 / Double(max(display.width, display.height)))
        let options = SCStreamConfiguration()
        options.width = max(1, Int(Double(display.width) * scale))
        options.height = max(1, Int(Double(display.height) * scale))
        options.showsCursor = false
        options.capturesAudio = false
        let cg = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: options)
        let bitmap = NSBitmapImageRep(cgImage: cg)
        for quality in [0.82, 0.68, 0.50, 0.35] {
            if let result = bitmap.representation(using: .jpeg, properties: [.compressionFactor: quality]),
               !result.isEmpty, result.count <= 360 * 1024 {
                return result
            }
        }
        throw CaptureError.unavailable
    }

    enum CaptureError: Error { case unavailable }

    @MainActor static func run(button: Bool = false) -> Never {
        guard launchedByHelper(), unlocked() else { exit(4) }
        guard #available(macOS 14, *) else { exit(3) }
        guard CGPreflightScreenCaptureAccess() else { exit(2) }
        Task {
            do {
                let bytes = try await image(button: button)
                guard unlocked() else { exit(4) }
                try FileHandle.standardOutput.write(contentsOf: bytes)
                exit(0)
            } catch { exit(1) }
        }
        dispatchMain()
    }
}
