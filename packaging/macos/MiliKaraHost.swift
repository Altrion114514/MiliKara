// Native macOS (AppKit + WKWebView) desktop host for MiliKara.app.
// Compiles offline with Xcode Command Line Tools (`swiftc -O -target arm64-apple-macos14.0`),
// implementing the exact same desktop host protocol as `desktop/src-tauri`.

import Cocoa
import Darwin
import Foundation
import WebKit

private let APP_VERSION = "1.3.0"
private let RESTART_EXIT_CODE: Int32 = 42
private let SELF_TEST_MODE = CommandLine.arguments.contains("--self-test")

struct RuntimeLayout {
    let root: URL
    let python: URL
    let installMode: String
}

private func parseVKey(_ raw: String) -> [Int] {
    let base = raw.split(separator: "+").first.map(String.init) ?? raw
    let parts = base.components(separatedBy: CharacterSet.decimalDigits.inverted).filter { !$0.isEmpty }
    let nums = parts.prefix(4).compactMap { Int($0) }
    return nums.isEmpty ? [0] : nums
}

private func compareVKey(_ a: [Int], _ b: [Int]) -> Int {
    let n = max(a.count, b.count)
    for i in 0..<n {
        let av = i < a.count ? a[i] : 0
        let bv = i < b.count ? b[i] : 0
        if av != bv { return av > bv ? 1 : -1 }
    }
    return 0
}

private func readJSONString(_ file: URL, key: String) -> String? {
    guard let data = try? Data(contentsOf: file),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let val = obj[key] as? String else { return nil }
    let trimmed = val.trimmingCharacters(in: .whitespacesAndNewlines)
    return trimmed.isEmpty ? nil : trimmed
}

private func locateRuntime() -> Result<RuntimeLayout, NSError> {
    let fm = FileManager.default
    if let custom = ProcessInfo.processInfo.environment["MILIKARA_RUNTIME_ROOT"], !custom.isEmpty {
        let root = URL(fileURLWithPath: custom)
        let py = root.appendingPathComponent("python/bin/python3")
        if fm.isExecutableFile(atPath: py.path) {
            let mode = readJSONString(root.appendingPathComponent("install-mode.json"), key: "install_mode") ?? "portable"
            return .success(RuntimeLayout(root: root, python: py, installMode: mode))
        }
    }

    let exeURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    let macosDir = exeURL.deletingLastPathComponent()
    let contentsDir = macosDir.deletingLastPathComponent()
    let bundledRuntime = contentsDir.appendingPathComponent("Resources/runtime")
    let bundledPy = bundledRuntime.appendingPathComponent("python/bin/python3")
    if fm.isExecutableFile(atPath: bundledPy.path) {
        return .success(RuntimeLayout(root: bundledRuntime, python: bundledPy, installMode: "installed"))
    }

    let flatPy = macosDir.appendingPathComponent("python/bin/python3")
    if fm.isExecutableFile(atPath: flatPy.path) {
        let mode = readJSONString(macosDir.appendingPathComponent("install-mode.json"), key: "install_mode") ?? "portable"
        return .success(RuntimeLayout(root: macosDir, python: flatPy, installMode: mode))
    }

    return .failure(NSError(
        domain: "com.milikara.desktop",
        code: 1,
        userInfo: [NSLocalizedDescriptionKey: "未在应用包内找到 Python 运行环境（已检查 \(bundledRuntime.path)）。"]
    ))
}

private func pickFreePort(first: UInt16 = 8765, last: UInt16 = 8799) -> UInt16? {
    for port in first...last {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        if fd < 0 { continue }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        if bindRes == 0 && Darwin.listen(fd, 1) == 0 {
            return port
        }
    }
    return nil
}

private func localHTTPRequest(port: UInt16, method: String, path: String, token: String?, timeoutSec: Double) -> (Int, Data)? {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    if fd < 0 { return nil }
    defer { close(fd) }

    var tv = timeval(tv_sec: Int(timeoutSec), tv_usec: __darwin_suseconds_t((timeoutSec - floor(timeoutSec)) * 1_000_000))
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")

    let connected = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    if connected != 0 { return nil }

    var headers = "\(method) \(path) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: http://127.0.0.1:\(port)\r\nContent-Length: 0\r\nConnection: close\r\n"
    if let tok = token {
        headers += "X-MiliKara-Desktop-Token: \(tok)\r\nX-MiliKara-Desktop: 1\r\n"
    }
    headers += "\r\n"

    let reqBytes = Array(headers.utf8)
    let sent = reqBytes.withUnsafeBytes { ptr in
        Darwin.send(fd, ptr.baseAddress!, reqBytes.count, 0)
    }
    if sent <= 0 { return nil }

    var response = Data()
    var buf = [UInt8](repeating: 0, count: 8192)
    while true {
        let n = Darwin.recv(fd, &buf, buf.count, 0)
        if n <= 0 { break }
        response.append(buf, count: n)
    }
    guard let sepRange = response.range(of: Data("\r\n\r\n".utf8)),
          let headStr = String(data: response.subdata(in: 0..<sepRange.lowerBound), encoding: .utf8),
          let firstLine = headStr.components(separatedBy: "\r\n").first else {
        return nil
    }
    let parts = firstLine.split(separator: " ")
    guard parts.count >= 2, let status = Int(parts[1]) else { return nil }
    let body = response.subdata(in: sepRange.upperBound..<response.count)
    return (status, body)
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var activePort: UInt16 = 0
    private var shuttingDown = false
    private var forceTerminate = false
    private let token = UUID().uuidString.replacingOccurrences(of: "-", with: "")
    private let lock = NSLock()
    private var childPid: pid_t = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMainMenu()

        let cfg = WKWebViewConfiguration()
        cfg.preferences.setValue(true, forKey: "developerExtrasEnabled")
        webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 1360, height: 860), configuration: cfg)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.autoresizingMask = [.width, .height]

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1360, height: 860),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "MiliKara"
        window.minSize = NSSize(width: 960, height: 640)
        window.contentView = webView
        window.delegate = self
        window.center()
        if !SELF_TEST_MODE {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
        }

        loadSplash()

        if SELF_TEST_MODE {
            DispatchQueue.global().asyncAfter(deadline: .now() + 30) { [weak self] in
                fputs("[SELF-TEST TIMEOUT] Stuck on \(String(describing: self?.webView?.url))\n", stderr)
                self?.stopBackend()
                exit(2)
            }
        }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.superviseBackend()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            window?.makeKeyAndOrderFront(nil)
        }
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if forceTerminate { return true }
        if confirmIfBusy() {
            forceTerminate = true
            stopBackend()
            return true
        }
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if forceTerminate || confirmIfBusy() {
            forceTerminate = true
            stopBackend()
            return .terminateNow
        }
        return .terminateCancel
    }

    private func confirmIfBusy() -> Bool {
        guard activePort > 0,
              let (code, data) = localHTTPRequest(port: activePort, method: "GET", path: "/api/desktop/busy", token: token, timeoutSec: 1.2),
              code == 200 else {
            return true
        }
        let raw = String(data: data, encoding: .utf8) ?? ""
        let jsonStr: String
        if let s = raw.firstIndex(of: "{"), let e = raw.lastIndex(of: "}") {
            jsonStr = String(raw[s...e])
        } else {
            jsonStr = raw
        }
        guard let jsonData = jsonStr.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
              let isBusy = obj["busy"] as? Bool, isBusy else {
            return true
        }
        let tasks = (obj["tasks"] as? [String]) ?? []
        let desc = tasks.isEmpty ? "后台处理任务" : tasks.joined(separator: "、")
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "任务正在进行中"
        alert.informativeText = "当前正在执行：\(desc)。\n现在关闭将中止未完成的进度，确定要退出 MiliKara 吗？"
        alert.addButton(withTitle: "退出并中止")
        alert.addButton(withTitle: "继续运行")
        return alert.runModal() == .alertFirstButtonReturn
    }

    private func loadSplash() {
        let exeURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        let resSplash = exeURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources/splash/index.html")
        if FileManager.default.fileExists(atPath: resSplash.path) {
            webView.loadFileURL(resSplash, allowingReadAccessTo: resSplash.deletingLastPathComponent())
        } else {
            webView.loadHTMLString("<html><body style='font-family:sans-serif;display:grid;place-items:center;height:100vh;margin:0'><div>正在启动 MiliKara…</div></body></html>", baseURL: nil)
        }
    }

    private func showSplashError(title: String, detail: String) {
        let tData = (try? JSONSerialization.data(withJSONObject: [title])) ?? Data()
        let dData = (try? JSONSerialization.data(withJSONObject: [detail])) ?? Data()
        let tStr = String(data: tData, encoding: .utf8) ?? "[\"启动失败\"]"
        let dStr = String(data: dData, encoding: .utf8) ?? "[\"未知错误\"]"
        DispatchQueue.main.async { [weak self] in
            self?.webView.evaluateJavaScript("if (window.__milikaraShowError) window.__milikaraShowError((\(tStr))[0], (\(dStr))[0]);")
        }
    }

    private func superviseBackend() {
        let rt: RuntimeLayout
        switch locateRuntime() {
        case .success(let found): rt = found
        case .failure(let err):
            showSplashError(title: "未找到内置运行环境", detail: err.localizedDescription)
            return
        }

        guard let port = pickFreePort() else {
            showSplashError(title: "端口分配失败", detail: "本地端口 8765–8799 均被占用，请关闭占用端口的程序后重试。")
            return
        }
        activePort = port

        while !shuttingDown {
            var logLines: [String] = []
            let logLock = NSLock()
            let pipe = Pipe()

            let proc = Process()
            proc.executableURL = rt.python
            proc.currentDirectoryURL = rt.root
            proc.arguments = [
                "-m", "kara_align.cli", "serve",
                "--host", "127.0.0.1",
                "--port", "\(port)",
                "--desktop",
                "--parent-pid", "\(getpid())"
            ]
            proc.environment = buildEnvironment(rt: rt)
            proc.standardOutput = pipe
            proc.standardError = pipe

            pipe.fileHandleForReading.readabilityHandler = { fh in
                let data = fh.availableData
                if data.isEmpty {
                    fh.readabilityHandler = nil
                    return
                }
                if let str = String(data: data, encoding: .utf8) {
                    logLock.lock()
                    for ln in str.components(separatedBy: .newlines) where !ln.isEmpty {
                        logLines.append(ln)
                        if logLines.count > 60 { logLines.removeFirst() }
                    }
                    logLock.unlock()
                }
            }

            do {
                try proc.run()
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                showSplashError(title: "启动后台进程失败", detail: error.localizedDescription)
                return
            }

            let pid = proc.processIdentifier
            setpgid(pid, pid)
            lock.lock()
            childPid = pid
            lock.unlock()

            let deadline = Date().addingTimeInterval(120)
            var ready = false
            while Date() < deadline && proc.isRunning && !shuttingDown {
                if let (code, _) = localHTTPRequest(port: port, method: "GET", path: "/api/info", token: nil, timeoutSec: 3.0), code == 200 {
                    ready = true
                    break
                }
                Thread.sleep(forTimeInterval: 0.2)
            }

            if !ready {
                pipe.fileHandleForReading.readabilityHandler = nil
                lock.lock()
                childPid = 0
                lock.unlock()
                if shuttingDown { break }
                logLock.lock()
                let tail = logLines.joined(separator: "\n")
                logLock.unlock()
                showSplashError(title: "本地服务未能正常就绪", detail: tail.isEmpty ? "后台服务提前退出或启动超时。" : tail)
                return
            }

            if let targetURL = URL(string: "http://127.0.0.1:\(port)/") {
                DispatchQueue.main.async { [weak self] in
                    var req = URLRequest(url: targetURL)
                    req.cachePolicy = .reloadIgnoringLocalCacheData
                    self?.webView.load(req)
                }
            }

            proc.waitUntilExit()
            pipe.fileHandleForReading.readabilityHandler = nil
            lock.lock()
            childPid = 0
            lock.unlock()

            if shuttingDown { break }
            if proc.terminationStatus == RESTART_EXIT_CODE {
                Thread.sleep(forTimeInterval: 0.25)
                continue
            }
            break
        }
    }

    private func buildEnvironment(rt: RuntimeLayout) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        env.removeValue(forKey: "PYTHONHOME")
        env.removeValue(forKey: "VIRTUAL_ENV")

        let home = env["KARA_ALIGN_HOME"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".kara_align")

        let ffmpegBin = rt.root.appendingPathComponent("ffmpeg/bin")
        var pathParts = [ffmpegBin.path]
        if let cur = env["PATH"], !cur.isEmpty { pathParts.append(cur) }
        for extra in [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin").path,
            FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".npm-global/bin").path
        ] where FileManager.default.fileExists(atPath: extra) {
            pathParts.append(extra)
        }

        env["PATH"] = pathParts.joined(separator: ":")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["MILIKARA_DESKTOP"] = "1"
        env["MILIKARA_DESKTOP_TOKEN"] = token
        env["MILIKARA_RUNTIME_ROOT"] = rt.root.path
        env["MILIKARA_INSTALL_MODE"] = rt.installMode
        env["KARA_ALIGN_FONTS"] = rt.root.appendingPathComponent("fonts").path
        env["KARA_ALIGN_FFMPEG"] = ffmpegBin.appendingPathComponent("ffmpeg").path
        env["FONTCONFIG_FILE"] = rt.root.appendingPathComponent("ffmpeg/etc/fonts/fonts.conf").path

        if rt.installMode == "installed" {
            env["KARA_ALIGN_BUNDLED_MODELS"] = rt.root.appendingPathComponent("models").path
            if env["KARA_ALIGN_MODELS"] == nil {
                env["KARA_ALIGN_MODELS"] = home.appendingPathComponent("models").path
            }
            let overlayDir = home.appendingPathComponent("app-overlay")
            let overlaySite = overlayDir.appendingPathComponent("current/site-packages")
            let bundledVer = readJSONString(rt.root.appendingPathComponent("version.json"), key: "version") ?? APP_VERSION
            if let overVer = readJSONString(overlayDir.appendingPathComponent("version.json"), key: "version"),
               FileManager.default.fileExists(atPath: overlaySite.appendingPathComponent("kara_align").path),
               compareVKey(parseVKey(overVer), parseVKey(bundledVer)) > 0 {
                env["PYTHONPATH"] = overlaySite.path
            } else {
                env.removeValue(forKey: "PYTHONPATH")
            }
        } else {
            if env["KARA_ALIGN_MODELS"] == nil {
                env["KARA_ALIGN_MODELS"] = rt.root.appendingPathComponent("models").path
            }
            env.removeValue(forKey: "PYTHONPATH")
        }
        return env
    }

    private func stopBackend() {
        shuttingDown = true
        if activePort > 0 {
            _ = localHTTPRequest(port: activePort, method: "POST", path: "/api/desktop/shutdown", token: token, timeoutSec: 1.0)
        }
        lock.lock()
        let pid = childPid
        lock.unlock()
        if pid > 0 {
            usleep(350_000)
            if kill(-pid, SIGTERM) != 0 {
                kill(pid, SIGTERM)
            }
        }
    }

    // MARK: - WKNavigationDelegate & WKUIDelegate

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = navigationAction.request.url, let scheme = url.scheme?.lowercased() else {
            decisionHandler(.allow)
            return
        }
        if ["file", "about", "blob", "data"].contains(scheme) {
            decisionHandler(.allow)
            return
        }
        if scheme == "http",
           let host = url.host?.lowercased(),
           (host == "127.0.0.1" || host == "localhost"),
           url.port == Int(activePort) {
            decisionHandler(.allow)
            return
        }
        if scheme == "http" || scheme == "https" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.cancel)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard SELF_TEST_MODE,
              let u = webView.url,
              u.scheme == "http",
              u.host == "127.0.0.1" else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            webView.evaluateJavaScript("document.getElementById('root') ? document.getElementById('root').innerHTML.length : 0") { val, err in
                let len = (val as? Int) ?? 0
                if let err = err {
                    fputs("[SELF-TEST JS ERROR] \(err)\n", stderr)
                    self?.stopBackend()
                    exit(3)
                }
                print("[SELF-TEST OK] url=\(u.absoluteString) rootHTMLBytes=\(len)")
                self?.stopBackend()
                exit(len > 50 ? 0 : 4)
            }
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled { return }
        showSplashError(title: "加载界面失败", detail: error.localizedDescription)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled { return }
        showSplashError(title: "界面渲染出错", detail: error.localizedDescription)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        panel.beginSheetModal(for: window) { response in
            completionHandler(response == .OK ? panel.urls : nil)
        }
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appItem.submenu = appMenu
        appMenu.addItem(withTitle: "关于 MiliKara", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "隐藏 MiliKara", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(withTitle: "隐藏其他", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: "全部显示", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "退出 MiliKara", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "编辑")
        editItem.submenu = editMenu
        editMenu.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = editMenu.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "Z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        let winItem = NSMenuItem()
        mainMenu.addItem(winItem)
        let winMenu = NSMenu(title: "窗口")
        winItem.submenu = winMenu
        winMenu.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "缩放", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")

        NSApp.mainMenu = mainMenu
    }
}

// MARK: - Entry Point

let cliArgs = Array(CommandLine.arguments.dropFirst())
if cliArgs.contains("--version") || cliArgs.contains("-V") {
    print("MiliKara \(APP_VERSION)")
    exit(0)
}
if cliArgs.contains("--check-runtime") {
    switch locateRuntime() {
    case .success(let rt):
        let payload: [String: Any] = [
            "ok": true,
            "install_mode": rt.installMode,
            "runtime_root": rt.root.path,
            "python": rt.python.path,
        ]
        if let d = try? JSONSerialization.data(withJSONObject: payload),
           let s = String(data: d, encoding: .utf8) {
            print(s)
        }
        exit(0)
    case .failure(let err):
        fputs("\(err.localizedDescription)\n", stderr)
        exit(1)
    }
}

if let bundleId = Bundle.main.bundleIdentifier {
    let others = NSRunningApplication.runningApplications(withBundleIdentifier: bundleId)
        .filter { $0.processIdentifier != getpid() }
    if let existing = others.first {
        existing.activate(options: [.activateAllWindows])
        exit(0)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(SELF_TEST_MODE ? .prohibited : .regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
