import AppKit
import SwiftUI
import VectorizerMacCore

/// The Batch Process window: a list of images, one set of settings and one export format
/// for all of them, and an output folder.
struct BatchView: View {
    @Bindable var processor: BatchProcessor
    @State private var selection = Set<BatchItem.ID>()
    @State private var targeted = false
    /// The palette that came with "Batch with These Settings", kept so the Colors picker
    /// can go back to it.
    @State private var customPalette: [SIMD4<UInt8>]?
    @State private var fixedCount = 4

    var body: some View {
        HStack(spacing: 0) {
            options
                .frame(width: 280)
                .disabled(processor.isRunning)
            Divider()
            VStack(spacing: 0) {
                list
                Divider()
                footer
            }
        }
        .frame(minWidth: 760, minHeight: 460)
        .dropDestination(for: URL.self) { urls, _ in
            guard !processor.isRunning else { return false }
            return processor.add(urls) > 0
        } isTargeted: { targeted = $0 }
        .onAppear(perform: syncColorState)
        .onChange(of: processor.settings.colorMode) { syncColorState() }
    }

    // MARK: Options

    private var options: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                PageHeader(title: "Batch Process",
                           prompt: "Every image is vectorized with the same settings and saved to one folder.")

                section("Settings") {
                    Picker("Image type", selection: $processor.settings.imageType) {
                        Text("Automatic").tag(ImageType?.none)
                        ForEach(ImageType.allCases) { Text(WizardText.imageType($0).title).tag(ImageType?.some($0)) }
                    }
                    Picker("Quality", selection: $processor.settings.quality) {
                        Text("Automatic").tag(Quality?.none)
                        ForEach(Quality.allCases) { Text($0.label).tag(Quality?.some($0)) }
                    }
                    .help("Input quality for artwork, output detail for photographs")
                    Picker("Colors", selection: colorChoice) {
                        Text("Automatic").tag(ColorChoice.auto)
                        Text(WizardText.colorMode(.twoColors).title).tag(ColorChoice.twoColors)
                        Text(WizardText.colorMode(.fixed).title).tag(ColorChoice.fixed)
                        Text(WizardText.colorMode(.flexible).title).tag(ColorChoice.flexible)
                        if let customPalette {
                            Text("Custom Palette, \(customPalette.count) colors").tag(ColorChoice.custom)
                        }
                    }
                    if case .fixed(let n) = processor.settings.colorMode {
                        Stepper("\(n) colors", value: Binding(get: { n }, set: { processor.settings.colorMode = .fixed($0) }),
                                in: ColorMode.fixedCountRange)
                    }
                    Text("Automatic settings are chosen for each image separately.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                section("Export") {
                    Picker("Format", selection: $processor.exportKind) {
                        ForEach(ExportKind.allCases) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    if processor.exportKind == .png {
                        Stepper("Scale \(processor.pngScale, format: .number.precision(.fractionLength(0...1)))×",
                                value: $processor.pngScale, in: 0.5...16, step: 0.5)
                    }
                }

                section("Output Folder") {
                    if let folder = processor.outputFolder {
                        Label(folder.lastPathComponent, systemImage: "folder")
                            .lineLimit(1).truncationMode(.middle)
                            .help(folder.path)
                        Text(folder.deletingLastPathComponent().path)
                            .font(.caption).foregroundStyle(.secondary)
                            .lineLimit(2).truncationMode(.head)
                    } else {
                        Text("Add images to choose a folder.").font(.callout).foregroundStyle(.secondary)
                    }
                    Button("Choose…") {
                        if let url = Panels.chooseOutputFolder(startingAt: processor.outputFolder) { processor.outputFolder = url }
                    }
                    Text("Files with the same name in this folder are replaced.")
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private func section(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            content()
        }
    }

    private enum ColorChoice: Hashable { case auto, twoColors, fixed, flexible, custom }

    private var colorChoice: Binding<ColorChoice> {
        Binding {
            switch processor.settings.colorMode {
            case .auto: .auto
            case .twoColors: .twoColors
            case .fixed: .fixed
            case .flexible: .flexible
            case .custom: .custom
            }
        } set: { choice in
            processor.settings.colorMode = switch choice {
            case .auto: .auto
            case .twoColors: .twoColors
            case .fixed: .fixed(fixedCount)
            case .flexible: .flexible
            case .custom: customPalette.map(ColorMode.custom) ?? .auto
            }
        }
    }

    private func syncColorState() {
        switch processor.settings.colorMode {
        case .custom(let colors): customPalette = colors
        case .fixed(let n): fixedCount = n
        default: break
        }
    }

    // MARK: List

    @ViewBuilder private var list: some View {
        if processor.items.isEmpty {
            VStack(spacing: 12) {
                Image(systemName: "photo.stack")
                    .font(.system(size: 48, weight: .light))
                    .foregroundStyle(.secondary)
                Text("Drop a folder or images here").font(.title3.weight(.semibold))
                Text("PNG, JPEG, GIF, BMP, TIFF or WebP. Folders are not searched recursively.")
                    .foregroundStyle(.secondary)
                Button("Add Images or Folders…", action: addFromPanel)
                    .controlSize(.large)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(targeted ? Color.accentColor.opacity(0.08) : .clear)
        } else {
            List(selection: $selection) {
                ForEach(processor.items) { item in
                    BatchRow(item: item)
                        .contextMenu {
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([item.url]) }
                            if case .done(let output) = item.status {
                                Button("Show Result in Finder") { NSWorkspace.shared.activateFileViewerSelecting([output]) }
                            }
                            Divider()
                            Button("Remove") { processor.remove(selection.contains(item.id) ? selection : [item.id]) }
                                .disabled(processor.isRunning)
                        }
                }
            }
            .onDeleteCommand { processor.remove(selection); selection = [] }
        }
    }

    // MARK: Footer

    private var footer: some View {
        HStack(spacing: 12) {
            Button("Add…", action: addFromPanel)
                .disabled(processor.isRunning)
            Button("Clear") { processor.clear(); selection = [] }
                .disabled(processor.isRunning || processor.items.isEmpty)
            if processor.isRunning {
                ProgressView(value: processor.progress)
            } else {
                Spacer(minLength: 0)
            }
            Text(summary).font(.callout).foregroundStyle(.secondary).monospacedDigit()
            if processor.doneCount > 0, !processor.isRunning, let folder = processor.outputFolder {
                Button("Show in Finder") { NSWorkspace.shared.open(folder) }
            }
            if processor.isRunning {
                Button(processor.isCancelling ? "Cancelling…" : "Cancel") { processor.cancel() }
                    .keyboardShortcut(.cancelAction)
                    .disabled(processor.isCancelling)
            } else {
                Button(startTitle) { processor.start() }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!processor.canStart)
            }
        }
        .padding(12)
    }

    private var startTitle: String {
        let n = processor.remainingCount
        guard n > 0, n < processor.items.count else { return "Vectorize All" }
        return "Vectorize \(n) Remaining"
    }

    private var summary: String {
        let total = processor.items.count
        guard total > 0 else { return "" }
        var text = processor.doneCount == 0 && !processor.isRunning
            ? "\(total) image\(total == 1 ? "" : "s")"
            : "\(processor.doneCount) of \(total) done"
        if processor.failedCount > 0 { text += ", \(processor.failedCount) failed" }
        return text
    }

    private func addFromPanel() {
        processor.add(Panels.chooseBatchInputs())
    }
}

private struct BatchRow: View {
    var item: BatchItem

    var body: some View {
        HStack(spacing: 10) {
            icon.frame(width: 18)
            VStack(alignment: .leading, spacing: 2) {
                Text(item.url.lastPathComponent).lineLimit(1).truncationMode(.middle)
                if case .failed(let message) = item.status {
                    Text(message).font(.caption).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                } else if case .done(let output) = item.status {
                    Text(output.lastPathComponent).font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle)
                }
            }
            Spacer(minLength: 8)
            if case .running(let fraction) = item.status {
                ProgressView(value: fraction).frame(width: 120)
            }
        }
        .padding(.vertical, 2)
        .help(item.url.path)
    }

    @ViewBuilder private var icon: some View {
        switch item.status {
        case .pending: Image(systemName: "circle").foregroundStyle(.tertiary)
        case .running: ProgressView().controlSize(.small)
        case .done: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .failed: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
        }
    }
}

/// Sends dropped files to the right place: one image opens in the window; several images,
/// or a folder, go to the Batch Process window.
@MainActor
enum Drops {
    static func open(_ urls: [URL], in document: VectorizerDocument, batch: BatchProcessor?, openWindow: OpenWindowAction) -> Bool {
        guard let first = urls.first else { return false }
        let isFolder = (try? first.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        if let batch, urls.count > 1 || isFolder {
            guard !batch.isRunning else { return false }
            batch.add(urls)
            openWindow(id: BatchView.windowID)
            return true
        }
        guard !document.activity.isBusy else { return false }
        Task { await document.open(first) }
        return true
    }
}

extension BatchView {
    static let windowID = "batch"
}

#Preview("Batch") {
    let processor = BatchProcessor(engineFactory: { _, _ in PreviewEngine() })
    return BatchView(processor: processor).frame(width: 820, height: 520)
}
