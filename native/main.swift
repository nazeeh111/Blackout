import AppKit
import JavaScriptCore
import UniformTypeIdentifiers
import WebKit

// A local shell for the exact release HTML. No remote navigation or job submission.
func fail(_ message: String) -> Never {
  FileHandle.standardError.write(Data(("Blackout: " + message + "\n").utf8))
  exit(1)
}

guard let gameURL = Bundle.main.url(forResource: "Blackout", withExtension: "html"),
  let markup = try? String(contentsOf: gameURL, encoding: .utf8)
else {
  fail("The bundled game could not be read.")
}

// Exercise the actual distributed math and data under JavaScriptCore, without a window.
if CommandLine.arguments.contains("--check") {
  guard let context = JSContext() else { fail("JavaScriptCore unavailable.") }
  context.exceptionHandler = { _, exception in fail(exception?.toString() ?? "Script exception") }
  for name in ["records.js", "core.js", "mesh.js", "memory.js"] {
    let open = "<script data-module=\"\(name)\">"
    guard let start = markup.range(of: open)?.upperBound,
      let end = markup[start...].range(of: "</script>")?.lowerBound
    else {
      fail("Missing module " + name)
    }
    context.evaluateScript(String(markup[start..<end]))
  }
  let probe = """
    (() => {
        const x = Flight.certify(Records.hot.matrix);
        const y = Flight.certify(Records.cold.matrix);
        const r = Mesh.replay(Records.trace);
        const memory=Receiver.optimize(Receiver.parse(Records.memory.calibration));
        if(Math.abs(memory.score-Records.memory.predicted)>1e-10
           || memory.slots.join(',')!==Records.memory.chosen.join(','))
          throw Error('Timing calibration mismatch');
        const dawn=Receiver.clockChallenge([4,5,6,7,0,1,2,3]);
        const slotsAt130=Receiver.overlap(memory.slots.map(j=>[100*j-130,100*j+70]));
        if(slotsAt130.count!==3 || slotsAt130.time!==470
          || Records.memory.audits.learned.lookback.minimum_ns!==130)
          throw Error('Incorrect overlap at 130 ns');
        const program=Records.detectors.transfer.fez;
        const reference=program.program;
        const table=Flight.wire(reference.matrix,reference.table);
        const evalScore=Flight.playProgram(reference.matrix,program.evaluation,table.controllers);
        const edge=Flight.certify([[49,57],[83,-20]]);
        if(!dawn.won || dawn.best!==2 || !(evalScore>.95443) || !edge.witness
          || !JSON.parse(Flight.serialize(edge.witness)).advantage)
          throw Error('Unexpected result from clock or instrument');
        const p = Records.contrarian.ideal;
        const t = Flight.timingScore(p.matrix,...p.learned.times);
        if(!x.advantage || y.advantage || x.c.won !== 48 || !(x.lower>.94746)
           || r.classical.misses !== 100 || !(t>.9414)) throw Error('Unexpected score');
        return JSON.stringify({pair:x.lower, classical:x.c.won/x.c.total,
          timing:t, memoryScore:memory.score, processorProjection:evalScore, clock:dawn.fresh, launchMisses:r.classical.misses, runtime:'JavaScriptCore'});
    })()
    """
  guard let value = context.evaluateScript(probe)?.toString() else { fail("No results.") }
  print(value)
  exit(0)
}

final class Session: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate,
  WKScriptMessageHandler
{
  let markup: String
  init(markup: String) {
    self.markup = markup
    super.init()
  }
  var window: NSWindow!
  var view: WKWebView!
  let keys = ["motion", "palette", "run", "completed", "world", "best"].map { "blackout.1." + $0 }

  func applicationDidFinishLaunching(_ notification: Notification) {
    let app = NSApplication.shared
    let menu = NSMenu()
    let root = NSMenuItem()
    menu.addItem(root)
    let file = NSMenu()
    file.addItem(
      withTitle: "About Blackout",
      action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
    file.addItem(.separator())
    file.addItem(
      withTitle: "Hide Blackout", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    file.addItem(
      withTitle: "Quit Blackout", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"
    )
    root.submenu = file
    let editItem = NSMenuItem()
    menu.addItem(editItem)
    let edit = NSMenu(title: "Edit")
    for (name, selector, key) in [
      ("Undo", "undo:", "z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
      ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a"),
    ] {
      edit.addItem(withTitle: name, action: Selector(selector), keyEquivalent: key)
    }
    editItem.submenu = edit
    let winItem = NSMenuItem()
    menu.addItem(winItem)
    let winMenu = NSMenu(title: "Window")
    winMenu.addItem(
      withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
    winMenu.addItem(
      withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
    winItem.submenu = winMenu
    app.mainMenu = menu
    app.windowsMenu = winMenu

    let configuration = WKWebViewConfiguration()
    configuration.websiteDataStore = .nonPersistent()
    let bridge = configuration.userContentController
    bridge.add(self, name: "saveArtifact")
    bridge.add(self, name: "preference")
    var prefs = [String: String]()
    for key in keys { prefs[key] = UserDefaults.standard.string(forKey: key) }
    if let data = try? JSONSerialization.data(withJSONObject: prefs),
      let value = String(data: data, encoding: .utf8)
    {
      bridge.addUserScript(
        WKUserScript(
          source: "window.savedGame=" + value + ";", injectionTime: .atDocumentStart,
          forMainFrameOnly: true))
    }
    let frame = NSMakeRect(0, 0, 1290, 845)
    window = NSWindow(
      contentRect: frame,
      styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
      backing: .buffered, defer: false)
    window.title = "Blackout"
    window.titlebarAppearsTransparent = true
    window.titleVisibility = .hidden
    window.appearance = NSAppearance(named: .darkAqua)
    window.backgroundColor = NSColor(srgbRed: 0.02, green: 0.043, blue: 0.11, alpha: 1)
    window.minSize = NSSize(width: 760, height: 630)
    window.setFrameAutosaveName("BlackoutMain")
    if let screen = NSScreen.main?.visibleFrame {
      window.setContentSize(
        NSSize(width: min(1370, screen.width * 0.94), height: min(930, screen.height * 0.92)))
    }
    window.center()
    let holder = NSView(frame: frame)
    view = WKWebView(frame: .zero, configuration: configuration)
    view.translatesAutoresizingMaskIntoConstraints = false
    view.navigationDelegate = self
    view.uiDelegate = self
    view.allowsBackForwardNavigationGestures = false
    holder.addSubview(view)
    NSLayoutConstraint.activate([
      view.topAnchor.constraint(equalTo: holder.topAnchor, constant: 30),
      view.bottomAnchor.constraint(equalTo: holder.bottomAnchor),
      view.leadingAnchor.constraint(equalTo: holder.leadingAnchor),
      view.trailingAnchor.constraint(equalTo: holder.trailingAnchor),
    ])
    window.contentView = holder
    window.makeKeyAndOrderFront(nil)
    view.loadHTMLString(markup, baseURL: nil)
    app.activate(ignoringOtherApps: true)
  }
  func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

  func webView(
    _ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
    decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
  ) {
    let initial = action.navigationType == .other && action.targetFrame?.isMainFrame == true
    let url = action.request.url?.absoluteString ?? "about:blank"
    decisionHandler(initial && url == "about:blank" ? .allow : .cancel)
  }

  func userContentController(
    _ controller: WKUserContentController, didReceive message: WKScriptMessage
  ) {
    guard message.frameInfo.isMainFrame, message.webView === view,
      let body = message.body as? [String: String]
    else { return }
    if message.name == "preference", let key = body["key"], keys.contains(key),
      let value = body["value"], value.utf8.count < 10000
    {
      UserDefaults.standard.set(value, forKey: key)
      return
    }
    guard message.name == "saveArtifact", let name = body["name"],
      name.range(of: "^[A-Za-z0-9._-]{1,80}\\.(json|csv)$", options: .regularExpression) != nil,
      let text = body["text"], text.utf8.count <= 2_000_000
    else { return }
    let panel = NSSavePanel()
    panel.nameFieldStringValue = name
    panel.allowedContentTypes = name.hasSuffix(".csv") ? [.commaSeparatedText] : [.json]
    panel.beginSheetModal(for: window) { response in
      guard response == .OK, let url = panel.url else { return }
      do { try text.write(to: url, atomically: true, encoding: .utf8) } catch {
        NSApp.presentError(error)
      }
    }
  }

  func webView(
    _ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
    initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void
  ) {
    guard frame.isMainFrame else {
      completionHandler(nil)
      return
    }
    let panel = NSOpenPanel()
    panel.allowsMultipleSelection = false
    panel.canChooseDirectories = false
    panel.allowedContentTypes = [.json, .commaSeparatedText, .plainText]
    panel.beginSheetModal(for: window) { answer in
      completionHandler(answer == .OK ? panel.urls : nil)
    }
  }
}

let app = NSApplication.shared
let session = Session(markup: markup)
app.setActivationPolicy(.regular)
app.delegate = session
app.run()
