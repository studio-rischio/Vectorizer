import AppKit
import SwiftUI
import UniformTypeIdentifiers
import VectorizerMacCore

/// Right column: "Export Result" — format, PNG scale, Save As… and drag-out.
struct ExportPanel: View {
    @Bindable var document: VectorizerDocument
    /// The current export written to a temporary file ahead of a drag, so drops into the
    /// Finder and other apps get a plain file URL immediately.
    @State private var preparedFile: URL?
    @State private var scaleText = "1"

    private static let scaleRange = 0.1...16.0

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                PageHeader(title: WizardText.exportTitle,
                           prompt: "Save the vectorized result, or drag it into another application or the Finder.")

                if !document.canExport && !document.activity.isBusy {
                    Label("Vectorize the image to enable export.", systemImage: "info.circle")
                        .font(.callout).foregroundStyle(.secondary)
                }

                Picker("Format", selection: $document.exportKind) {
                    ForEach(ExportKind.allCases) { Text($0.label).tag($0) }
                }
                .pickerStyle(.segmented)
                .disabled(!document.canExport)

                Group {
                    if document.exportKind == .png { pngOptions }

                    Button {
                        Panels.save(document)
                    } label: {
                        Label("Save As…", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)

                    dragTile
                }
                .disabled(!document.canExport)

                if document.hiddenCount > 0 {
                    Label("\(document.hiddenCount) background shape\(document.hiddenCount == 1 ? " is" : "s are") omitted.",
                          systemImage: "eye.slash")
                        .font(.callout).foregroundStyle(.secondary)
                }
                if let saved = document.lastSavedURL {
                    Label("Saved \(saved.lastPathComponent)", systemImage: "checkmark.circle.fill")
                        .font(.callout)
                        .foregroundStyle(.green)
                        .help(saved.path)
                }
            }
            .padding(16)
        }
        .task(id: prepareKey) { await prepareDragFile() }
        .onAppear { scaleText = Self.format(document.pngScale) }
    }

    private var pngOptions: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Scale")
                TextField("Scale", text: $scaleText)
                    .frame(width: 60)
                    .multilineTextAlignment(.trailing)
                    .onSubmit(commitScale)
                Text("×")
                Stepper("", value: Binding(get: { document.pngScale },
                                           set: { setScale($0) }),
                        in: Self.scaleRange, step: 0.5)
                    .labelsHidden()
            }
            HStack(spacing: 4) {
                ForEach([1.0, 2.0, 4.0, 8.0], id: \.self) { s in
                    Button("\(Int(s))×") { setScale(s) }
                        .controlSize(.small)
                        .buttonStyle(.bordered)
                        .tint(document.pngScale == s ? .accentColor : nil)
                }
            }
            let px = document.pngPixelSize
            Text("Output: \(Int(px.width)) × \(Int(px.height)) px").font(.callout).monospacedDigit()
            Text("Original: \(Int(document.imageSize.width)) × \(Int(document.imageSize.height)) px")
                .font(.caption).foregroundStyle(.secondary).monospacedDigit()
        }
    }

    private var dragTile: some View {
        VStack(spacing: 6) {
            Image(nsImage: NSWorkspace.shared.icon(for: document.exportKind.contentType))
                .resizable()
                .frame(width: 64, height: 64)
            Text(document.exportFileName).font(.caption).lineLimit(1).truncationMode(.middle)
            Text("Drag to export").font(.caption2).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
            .foregroundStyle(.secondary.opacity(0.5)))
        .contentShape(Rectangle())
        .onDrag { makeItemProvider() }
        .help("Drag the result into another application or the Finder")
    }

    private func setScale(_ s: Double) {
        let v = min(max(s, Self.scaleRange.lowerBound), Self.scaleRange.upperBound)
        document.pngScale = v
        scaleText = Self.format(v)
    }

    private func commitScale() {
        if let v = Double(scaleText.replacingOccurrences(of: ",", with: ".")), v > 0 { setScale(v) }
        else { scaleText = Self.format(document.pngScale) }
    }

    private static func format(_ v: Double) -> String {
        v == v.rounded() ? String(Int(v)) : String(format: "%.2g", v)
    }

    // MARK: Drag-out

    /// Changes whenever the exported bytes would change.
    private var prepareKey: String {
        let hidden = document.regions.lazy.filter(\.isHidden).map { String($0.id) }.joined(separator: ",")
        let settings = document.appliedSettings.map { "\($0)" } ?? "-"
        return "\(document.canExport)|\(settings)|\(document.regions.count)|\(hidden)|\(document.exportFileName)|\(document.pngScale)"
    }

    private func prepareDragFile() async {
        preparedFile = nil
        guard let job = document.exportJob() else { return }
        // Debounce: background clicks and scale edits come in bursts.
        try? await Task.sleep(for: .milliseconds(400))
        guard !Task.isCancelled else { return }
        let url = try? await job.writeTemporaryFile()
        if !Task.isCancelled { preparedFile = url }
    }

    private func makeItemProvider() -> NSItemProvider {
        if let url = preparedFile, let provider = NSItemProvider(contentsOf: url) {
            provider.suggestedName = url.lastPathComponent
            return provider
        }
        // Not prepared yet: export lazily when the drop target asks for the file.
        guard let job = document.exportJob() else { return NSItemProvider() }
        let provider = NSItemProvider()
        provider.suggestedName = job.fileName
        provider.registerFileRepresentation(for: document.exportKind.contentType, visibility: .all, openInPlace: false) { completion in
            let reply = CompletionBox(completion)
            Task.detached {
                do { reply.call(try await job.writeTemporaryFile(), nil) } catch { reply.call(nil, error) }
            }
            return nil
        }
        return provider
    }
}

/// Carries NSItemProvider's completion handler into a task. It is called exactly once.
private final class CompletionBox: @unchecked Sendable {
    private let completion: (URL?, Bool, (any Error)?) -> Void
    init(_ completion: @escaping (URL?, Bool, (any Error)?) -> Void) { self.completion = completion }
    func call(_ url: URL?, _ error: (any Error)?) { completion(url, false, error) }
}
