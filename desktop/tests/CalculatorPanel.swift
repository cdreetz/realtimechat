// Standalone fixture, never linked into Realtime Desktop. Run only from
// mac_calculator_panel.py with its guarded ASR relay and independent AX observer.
#if RT_CALCULATOR_PANEL
import AppKit
import Darwin
import WebKit

private final class PassivePanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

@main @MainActor
private final class CalculatorPanel: NSObject, NSApplicationDelegate, WKNavigationDelegate,
                                     WKUIDelegate, WKScriptMessageHandler {
    private let session: Session
    private let clip: Data
    private var window: PassivePanel!
    private var web: WKWebView!
    private var ready = false, loaded = false, started = false, late = false
    private var receipts = ["open", "place", "followup"]

    private init(_ session: Session, _ clip: Data) {
        self.session = session
        self.clip = clip
        super.init()
    }

    private static func line(_ value: String) {
        do { try FileHandle.standardOutput.write(contentsOf: Data((value + "\n").utf8)) }
        catch { exit(1) }
    }

    private static func fail(_ code: String) -> Never {
        line("PANEL_ERROR " + code)
        exit(1)
    }

    // Read a bounded, canonical pair of lines from the harness's private
    // pipe. Close it before starting AppKit. No filesystem or URL input.
    private static func input() -> CalculatorPanel? {
        var info = stat()
        guard CommandLine.arguments.count == 1, fstat(STDIN_FILENO, &info) == 0,
              info.st_mode & mode_t(S_IFMT) == mode_t(S_IFIFO) else { return nil }
        defer { try? FileHandle.standardInput.close() }
        let length = ((208022 + 2) / 3) * 4
        var bytes = Data(), lines = 0
        var buffer = [UInt8](repeating: 0, count: 8192)
        while lines < 2 {
            let n = read(STDIN_FILENO, &buffer, 8192)
            if n < 0 && errno == EINTR { continue }
            guard n > 0, bytes.count + n <= length + 202 else { return nil }
            let block = buffer.prefix(n)
            lines += block.filter { $0 == 10 }.count
            bytes.append(contentsOf: block)
        }
        let panel = Panel(live: true, voice: true, remote: true)
        guard lines == 2, bytes.last == 10, let at = bytes.firstIndex(of: 10),
              at <= 200, bytes.count == at + length + 2,
              let url = String(data: bytes.prefix(at), encoding: .ascii),
              let session = Session(url, panel: panel), session.token.utf8.count == 40,
              let encoded = String(data: bytes.dropFirst(at + 1).dropLast(), encoding: .ascii),
              let clip = Data(base64Encoded: encoded), clip.base64EncodedString() == encoded,
              VoicePreview.pinned(clip) else { return nil }
        return CalculatorPanel(session, clip)
    }

    static func main() {
        guard let controller = input() else { fail("input") }
        let app = NSApplication.shared
        guard app.setActivationPolicy(.accessory) else { fail("panel") }
        app.delegate = controller
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { fail("timeout") }
        withExtendedLifetime(controller) { app.run() }
        fail("closed")
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.mediaTypesRequiringUserActionForPlayback = []
        VoicePreview.install(in: config)
        let content = config.userContentController
        content.add(self, contentWorld: .page, name: "calculator")
        // Observe only the first inbound frame of the actual UI connection.
        // The page handles authentication. Never return data from the frame.
        let handshake = #"""
        (() => {
          let connected = false;
          window.WebSocket = new Proxy(window.WebSocket, {
            construct(Socket, args) {
              const sink = window.webkit.messageHandlers.calculator;
              if (connected || String(args[0]) !== "ws://" + location.host + "/ws") {
                sink.postMessage("invalid");
                throw new Error("guard");
              }
              connected = true;
              const ws = new Socket(...args);
              ws.addEventListener("message", event => {
                let ok = false;
                try {
                  const m = JSON.parse(event.data);
                  ok = m.type === "ready" && m.platform === "macos" && m.live === true &&
                    m.limited === false && m.remote === true && m.model === "qwen" &&
                    m.agent === true && m.voice === true && m.tts === true &&
                    m.mic_prepare === true && m.local_asr === false && m.server_tasks === false;
                } catch {}
                setTimeout(() => sink.postMessage(ok ? "ready" : "invalid"), 0);
              }, { once: true });
              return ws;
            }
          });
        })();
        """#
        content.addUserScript(WKUserScript(source: handshake, injectionTime: .atDocumentStart,
                                           forMainFrameOnly: true, in: .page))
        let rect = NSRect(x: 0, y: 0, width: 1024, height: 800)
        window = PassivePanel(contentRect: rect, styleMask: [.borderless, .nonactivatingPanel],
                              backing: .buffered, defer: false)
        window.hidesOnDeactivate = false
        window.ignoresMouseEvents = true
        window.isRestorable = false
        web = WKWebView(frame: rect, configuration: config)
        web.uiDelegate = self
        web.navigationDelegate = self
        window.contentView = web
        window.center()
        window.orderFrontRegardless()
        guard web.load(URLRequest(url: session.url, cachePolicy: .reloadIgnoringLocalCacheData)) != nil
        else { Self.fail("navigation") }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void) {
        let ok = webView === web && !loaded && action.targetFrame?.isMainFrame == true &&
            action.request.httpMethod == "GET" && session.allows(action.request.url)
        decisionHandler(ok ? .allow : .cancel)
        if !ok { Self.fail("navigation") }
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping @MainActor (WKPermissionDecision) -> Void) {
        decisionHandler(.deny)
        Self.fail("capture")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { Self.fail("webkit") }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        Self.fail("navigation")
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        Self.fail("navigation")
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === web, !loaded, session.allows(web.url),
              responds(to: NSSelectorFromString("webView:decidePolicyForNavigationAction:decisionHandler:")),
              responds(to: NSSelectorFromString("webView:requestMediaCapturePermissionForOrigin:initiatedByFrame:type:decisionHandler:"))
        else { Self.fail("guard") }
        loaded = true
        runWhenReady()
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        let origin = message.frameInfo.securityOrigin
        guard message.name == "calculator", message.webView === web, message.frameInfo.isMainFrame,
              origin.protocol == "http", origin.host == "127.0.0.1", origin.port == session.port,
              let value = message.body as? String else { Self.fail("guard") }
        if value == "ready" && !ready {
            ready = true
            runWhenReady()
        } else if started && value == "late" && !late {
            late = true
        } else if started && value == receipts.first {
            Self.line("VERIFIED " + receipts.removeFirst())
        } else {
            Self.fail("guard")
        }
    }

    private func runWhenReady() {
        guard loaded && ready && !started else { return }
        guard web.url?.absoluteString == session.root else { Self.fail("guard") }
        started = true
        VoicePreview.run(in: web, pcm: clip) { [self] report in
            guard let report else { Self.fail("webkit") }
            if let code = report["error"] as? String { Self.fail(code) } // allowlisted by VoicePreview
            guard receipts.isEmpty, report["clean"] as? Bool == true,
                  let placed = report["place_ms"] as? Double, let final = report["final_ms"] as? Double,
                  let data = try? JSONSerialization.data(withJSONObject: report, options: .sortedKeys),
                  data.count <= 1024 else { Self.fail("report") }
            Self.line("PANEL_RESULT " + String(decoding: data, as: UTF8.self))
            if late || placed >= final { Self.fail("late") }
            exit(0)
        }
    }
}
#endif
