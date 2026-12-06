import AppKit
import SwiftUI
import UniformTypeIdentifiers
import VectorizerMacCore

@main
struct VectorizerMacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    /// One batch for the whole app: the Batch Process window shows it, and the image
    /// windows hand it files (folder drops) and settings ("Batch with These Settings").
    @State private var batch = BatchProcessor()

    var body: some Scene {
        WindowGroup("Vectorizer", id: "main") {
            ContentView()
                .environment(batch)
        }
        .defaultSize(width: 1280, height: 820)
        // The window holds no restorable document state; restoration also left the app
        // window-less after a terminate in testing.
        .restorationBehavior(.disabled)
        .commands { DocumentCommands() }

        Window("Batch Process", id: BatchView.windowID) {
            BatchView(processor: batch)
        }
        .defaultSize(width: 860, height: 560)
        .restorationBehavior(.disabled)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // No `application(_:open:)` here: intercepting open-document events stops SwiftUI
        // from creating its window. The app declares no document types, so images come in via
        // drag and drop or File > Open Image only. (Passing an image path in argv makes
        // AppKit treat it as an open-document event and the app comes up window-less.)
        // Running as a bare SwiftPM executable (swift run / xcodebuild) there is no bundle
        // Info.plist: become a regular app and take the icon from the resource bundle.
        NSApp.setActivationPolicy(.regular)
        if Bundle.main.bundleURL.pathExtension != "app",
           let url = Bundle.module.url(forResource: "AppIcon", withExtension: "icns"),
           let icon = NSImage(contentsOf: url) {
            NSApp.applicationIconImage = icon
        }
        NSApp.activate()
        // Safety net: SwiftUI occasionally skipped the initial WindowGroup window at launch
        // in testing (launches via `open -n`). If none appeared, use File > New Window.
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { Self.ensureWindow() }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if !hasVisibleWindows { Self.ensureWindow() }
        return false
    }

    @MainActor
    static func ensureWindow() {
        guard !NSApp.windows.contains(where: { $0.isVisible && $0.styleMask.contains(.titled) }) else { return }
        let items = NSApp.mainMenu?.items.compactMap(\.submenu).flatMap(\.items) ?? []
        guard let newWindow = items.first(where: { $0.keyEquivalent == "n" && $0.keyEquivalentModifierMask == .command }),
              let action = newWindow.action else { return }
        NSApp.sendAction(action, to: newWindow.target, from: newWindow)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

extension FocusedValues {
    @Entry var vectorizerDocument: VectorizerDocument?
    @Entry var showExportPanel: Binding<Bool>?
}

struct DocumentCommands: Commands {
    @FocusedValue(\.vectorizerDocument) private var document
    @FocusedValue(\.showExportPanel) private var showExport
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .newItem) {
            Button("Open Image…") {
                if let url = Panels.chooseImage() { Task { await document?.open(url) } }
            }
            .keyboardShortcut("o")
            Button("Batch Process…") { openWindow(id: BatchView.windowID) }
                .keyboardShortcut("b", modifiers: [.command, .shift])
            Button("Close Image") { document?.close() }
                .keyboardShortcut("w", modifiers: [.command, .shift])
                .disabled(document?.hasImage != true)
        }
        CommandGroup(replacing: .pasteboard) {
            // ⌘V pastes an image (like drag and drop) unless a text field is editing.
            Button("Cut") { NSApp.sendAction(#selector(NSText.cut(_:)), to: nil, from: nil) }
                .keyboardShortcut("x")
            Button("Copy") { NSApp.sendAction(#selector(NSText.copy(_:)), to: nil, from: nil) }
                .keyboardShortcut("c")
            Button("Paste") {
                if NSApp.keyWindow?.firstResponder is NSText {
                    NSApp.sendAction(#selector(NSText.paste(_:)), to: nil, from: nil)
                } else if let document, !document.activity.isBusy {
                    Task { await document.paste() }
                }
            }
            .keyboardShortcut("v")
            Button("Select All") { NSApp.sendAction(#selector(NSText.selectAll(_:)), to: nil, from: nil) }
                .keyboardShortcut("a")
        }
        CommandGroup(replacing: .saveItem) {
            Button("Export…") { if let document { Panels.save(document) } }
                .keyboardShortcut("e")
                .disabled(document?.canExport != true)
        }
        CommandGroup(replacing: .undoRedo) {
            // Background marks have their own history; elsewhere (text fields) fall back to
            // the responder chain's undo manager.
            Button(document?.canUndo == true ? "Undo Mark Background" : "Undo") {
                if let document, document.canUndo { document.undo() } else {
                    NSApp.sendAction(Selector(("undo:")), to: nil, from: nil)
                }
            }
            .keyboardShortcut("z")
            Button(document?.canRedo == true ? "Redo Mark Background" : "Redo") {
                if let document, document.canRedo { document.redo() } else {
                    NSApp.sendAction(Selector(("redo:")), to: nil, from: nil)
                }
            }
            .keyboardShortcut("z", modifiers: [.command, .shift])
        }
        CommandGroup(before: .toolbar) {
            ForEach(Array(CanvasLayer.allCases.enumerated()), id: \.element) { i, layer in
                Button("Show \(layer.label)") { document?.layer = layer }
                    .keyboardShortcut(KeyEquivalent(Character(String(i + 1))))
                    .disabled(document?.hasImage != true || (layer != .bitmap && document?.hasResult != true))
            }
            Divider()
            Button("Zoom to Fit") { document?.zoom(.fit) }.keyboardShortcut("9")
            Button("Actual Pixels") { document?.zoom(.actualSize) }.keyboardShortcut("0")
            Button("Zoom In") { document?.zoom(.zoomIn) }.keyboardShortcut("+")
            Button("Zoom Out") { document?.zoom(.zoomOut) }.keyboardShortcut("-")
            Divider()
            Button("Toggle Export Panel") { showExport?.wrappedValue.toggle() }
                .keyboardShortcut("i", modifiers: [.command, .option])
                .disabled(showExport == nil)
            Divider()
        }
    }
}

/// Open / save panels (modal, main actor).
@MainActor
enum Panels {
    static let imageTypes: [UTType] = [.png, .jpeg, .gif, .bmp, .tiff, .webP]

    static func chooseImage() -> URL? {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = imageTypes
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.message = "Choose an image to vectorize"
        return panel.runModal() == .OK ? panel.url : nil
    }

    /// Images and folders for a batch.
    static func chooseBatchInputs() -> [URL] {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = imageTypes
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.message = "Choose images, or folders of images, to vectorize"
        panel.prompt = "Add"
        return panel.runModal() == .OK ? panel.urls : []
    }

    static func chooseOutputFolder(startingAt folder: URL?) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Choose the folder the vectorized images are saved to"
        panel.prompt = "Choose"
        // The default folder does not exist until the batch runs: start at its parent.
        if let folder {
            panel.directoryURL = FileManager.default.fileExists(atPath: folder.path) ? folder : folder.deletingLastPathComponent()
        }
        return panel.runModal() == .OK ? panel.url : nil
    }

    static func save(_ document: VectorizerDocument) {
        guard document.canExport else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [document.exportKind.contentType]
        panel.nameFieldStringValue = document.exportFileName
        if let dir = document.fileURL?.deletingLastPathComponent() { panel.directoryURL = dir }
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await document.save(to: url) }
    }
}
