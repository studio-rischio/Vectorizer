import SwiftUI
import VectorizerMacCore

struct ContentView: View {
    @State private var document: VectorizerDocument
    @State private var showExport = true
    @Environment(BatchProcessor.self) private var batch: BatchProcessor?
    @Environment(\.openWindow) private var openWindow

    init(document: VectorizerDocument = VectorizerDocument()) {
        _document = State(initialValue: document)
    }

    var body: some View {
        Group {
            if document.hasImage {
                main
            } else {
                DropZoneView(document: document)
            }
        }
        .frame(minWidth: 900, minHeight: 600)
        .dropDestination(for: URL.self) { urls, _ in
            return Drops.open(urls, in: document, batch: batch, openWindow: openWindow)
        }
        .alert("Vectorizer", isPresented: errorBinding, presenting: document.errorMessage) { _ in
            Button("OK") { document.errorMessage = nil }
        } message: { message in
            Text(message)
        }
        .navigationTitle(document.fileName ?? "Vectorizer")
        .navigationSubtitle(subtitle)
        .focusedSceneValue(\.vectorizerDocument, document)
        .focusedSceneValue(\.showExportPanel, $showExport)
    }

    private var subtitle: String {
        guard document.hasImage else { return "" }
        return "\(Int(document.imageSize.width)) × \(Int(document.imageSize.height)) px"
    }

    private var errorBinding: Binding<Bool> {
        Binding(get: { document.errorMessage != nil }, set: { if !$0 { document.errorMessage = nil } })
    }

    private var main: some View {
        HStack(spacing: 0) {
            WizardColumn(document: document, showExport: $showExport)
                .frame(width: 310)
            Divider()
            CanvasArea(document: document)
        }
        .inspector(isPresented: $showExport) {
            ExportPanel(document: document)
                .inspectorColumnWidth(min: 240, ideal: 270, max: 340)
        }
        .toolbar { CanvasToolbar(document: document, showExport: $showExport) }
    }
}

struct CanvasArea: View {
    var document: VectorizerDocument

    var body: some View {
        ZStack(alignment: .bottom) {
            CanvasView(document: document)
            if case .running(let stage, let fraction) = document.activity {
                ProgressCard(stage: stage, fraction: fraction, isCancelling: document.isCancelling) { document.cancel() }
                    .padding(20)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            } else if document.activity == .loading {
                ProgressCard(stage: nil, fraction: nil, onCancel: nil).padding(20)
            }
        }
        .animation(.easeOut(duration: 0.2), value: document.activity.isBusy)
    }
}

struct ProgressCard: View {
    var stage: PipelineStage?
    var fraction: Double?
    var isCancelling = false
    var onCancel: (() -> Void)?

    var body: some View {
        HStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                Text(onCancel == nil ? "Opening image…" : (stage?.displayName ?? "Starting") + "…")
                    .font(.callout.weight(.medium))
                if let fraction {
                    ProgressView(value: fraction).frame(width: 260)
                } else {
                    ProgressView().progressViewStyle(.linear).frame(width: 260)
                }
            }
            if let onCancel {
                Button(isCancelling ? "Cancelling…" : "Cancel", action: onCancel)
                    .keyboardShortcut(.cancelAction)
                    .disabled(isCancelling)
            }
        }
        .padding(14)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
        .shadow(radius: 6, y: 2)
    }
}

struct CanvasToolbar: ToolbarContent {
    @Bindable var document: VectorizerDocument
    @Binding var showExport: Bool

    var body: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            Button { if let url = Panels.chooseImage() { Task { await document.open(url) } } } label: {
                Label("Open", systemImage: "folder")
            }
            .help("Open an image")
            .disabled(document.activity.isBusy)
        }
        ToolbarItem(placement: .principal) {
            Picker("Layer", selection: $document.layer) {
                ForEach(CanvasLayer.allCases) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            .disabled(!document.hasResult)
            .help("Bitmap: the input. Vector: the result. Segmentation: the shapes before smoothing.")
        }
        ToolbarItemGroup {
            ControlGroup {
                Button { document.zoom(.zoomOut) } label: { Label("Zoom Out", systemImage: "minus.magnifyingglass") }
                Button { document.zoom(.fit) } label: { Label("Zoom to Fit", systemImage: "arrow.up.left.and.down.right.magnifyingglass") }
                Button { document.zoom(.actualSize) } label: { Label("Actual Pixels", systemImage: "1.magnifyingglass") }
                Button { document.zoom(.zoomIn) } label: { Label("Zoom In", systemImage: "plus.magnifyingglass") }
            }
            Button { showExport.toggle() } label: { Label("Export", systemImage: "square.and.arrow.up") }
                .help("Show or hide the export panel")
        }
    }
}

#Preview("Empty") {
    ContentView(document: VectorizerDocument(engineFactory: { data, ext in try await PreviewEngine.make(imageData: data, fileExtension: ext) }))
}
