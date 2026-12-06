import AppKit
import SwiftUI
import VectorizerMacCore

/// "Load Image": the drag and drop target shown while no image is open.
struct DropZoneView: View {
    var document: VectorizerDocument
    @State private var targeted = false
    @State private var clipboard = ClipboardMonitor()
    @Environment(BatchProcessor.self) private var batch: BatchProcessor?
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(spacing: 18) {
            VStack(spacing: 12) {
                Image(systemName: "photo.badge.plus")
                    .font(.system(size: 54, weight: .light))
                    .foregroundStyle(.secondary)
                Text(WizardText.dropPrompt).font(.title2.weight(.semibold))
                Text(WizardText.dropDetail).foregroundStyle(.secondary)
                HStack(alignment: .center, spacing: 16) {
                    Button("Open Image…") {
                        if let url = Panels.chooseImage() { Task { await document.open(url) } }
                    }
                    .controlSize(.large)
                    .keyboardShortcut(.defaultAction)
                    PasteFromClipboardButton(image: clipboard.image) {
                        Task { await document.paste() }
                    }
                    .disabled(document.activity.isBusy)
                }
                Button("Batch Process a Folder…") { openWindow(id: BatchView.windowID) }
                    .buttonStyle(.link)
                if document.activity == .loading { ProgressView().controlSize(.small) }
            }
            .frame(maxWidth: 520, minHeight: 300)
            .frame(maxWidth: .infinity)
            .background(
                RoundedRectangle(cornerRadius: 18)
                    .strokeBorder(style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                    .foregroundStyle(targeted ? Color.accentColor : Color.secondary.opacity(0.5))
            )
            .padding(40)
            if !Engines.kitAvailable {
                EngineNotice()
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .dropDestination(for: URL.self) { urls, _ in
            return Drops.open(urls, in: document, batch: batch, openWindow: openWindow)
        } isTargeted: { targeted = $0 }
        // Poll the pasteboard's changeCount while the start page is visible, and on activation.
        .task {
            while !Task.isCancelled {
                clipboard.refresh()
                try? await Task.sleep(for: .seconds(1))
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            clipboard.refresh()
        }
    }
}

/// "Paste from Clipboard": a thumbnail of the clipboard image (placeholder icon when it is
/// very large), or "No image on clipboard" and disabled.
struct PasteFromClipboardButton: View {
    var image: ClipboardImage?
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 6).fill(Color(nsColor: .controlBackgroundColor))
                    if let thumb = image?.thumbnail {
                        Image(decorative: thumb, scale: 1).resizable().scaledToFit().padding(3)
                    } else {
                        Image(systemName: image == nil ? "clipboard" : "photo")
                            .font(.title2).foregroundStyle(.secondary)
                    }
                }
                .frame(width: 56, height: 56)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Paste from Clipboard").font(.callout.weight(.medium))
                    if let image {
                        Text("\(Int(image.pixelSize.width)) × \(Int(image.pixelSize.height)) px")
                            .font(.caption).foregroundStyle(.secondary).monospacedDigit()
                    } else {
                        Text("No image on clipboard").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .padding(6)
            .contentShape(Rectangle())
        }
        .buttonStyle(.bordered)
        .disabled(image == nil)
        .help(image == nil ? "Copy an image to the clipboard to paste it here" : "Paste the clipboard image (⌘V)")
    }
}

/// Shown when the app was built without VectorizerKit.
struct EngineNotice: View {
    var body: some View {
        Label("Preview engine: VectorizerKit is not linked, results are placeholders.", systemImage: "exclamationmark.triangle")
            .font(.caption)
            .foregroundStyle(.orange)
    }
}

#Preview {
    DropZoneView(document: VectorizerDocument(engineFactory: { _, _ in PreviewEngine() }))
        .frame(width: 800, height: 500)
}
