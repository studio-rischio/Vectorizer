import SwiftUI
import VectorizerMacCore

/// Left column: the basic wizard pages, the review page and the control-flow buttons.
struct WizardColumn: View {
    @Bindable var document: VectorizerDocument
    @Binding var showExport: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    page
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .disabled(document.activity.isBusy)
            Divider()
            footer
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var rec: Recommendation? { document.recommendation }
    private var choices: WizardChoices { document.choices }

    @ViewBuilder private var page: some View {
        switch document.page {
        case .wizardMode:
            PageHeader(title: WizardText.wizardModeTitle, prompt: WizardText.wizardModePrompt)
            WizardButton(text: WizardText.automatic, systemImage: "wand.and.stars",
                         isSelected: document.appliedSettings != nil && choices.mode == .automatic) {
                document.chooseAutomatic()
            }
            WizardButton(text: WizardText.basic, systemImage: "list.number",
                         isSelected: document.appliedSettings != nil && choices.mode == .basic) {
                document.chooseBasic()
            }
        case .imageType:
            PageHeader(title: WizardText.imageTypeTitle, prompt: WizardText.imageTypePrompt)
            ForEach(ImageType.allCases) { t in
                WizardButton(text: WizardText.imageType(t), systemImage: t.symbol,
                             isSelected: choices.imageType == t, isRecommended: rec?.imageType == t) {
                    document.chooseImageType(t)
                }
            }
        case .quality:
            let t = choices.imageType ?? rec?.imageType ?? .blended
            PageHeader(title: WizardText.qualityTitle(for: t), prompt: WizardText.qualityPrompt(for: t))
            ForEach(Quality.allCases) { q in
                WizardButton(text: WizardText.quality(q, for: t), systemImage: q.symbol,
                             isSelected: choices.quality == q,
                             isRecommended: rec?.imageType == t && rec?.quality == q) {
                    document.chooseQuality(q)
                }
            }
        case .colorMode:
            PageHeader(title: WizardText.colorModeTitle, prompt: WizardText.colorModePrompt)
            ForEach(ColorModeKind.allCases) { k in
                WizardButton(text: WizardText.colorMode(k), systemImage: k.symbol,
                             isSelected: choices.colorModeKind == k, isRecommended: rec?.colorMode.kind == k) {
                    document.chooseColorMode(k)
                }
            }
        case .paletteSelection:
            PalettePage(document: document)
        case .review:
            ReviewPage(document: document, showExport: $showExport)
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let status = document.statusMessage {
                Label(status, systemImage: "info.circle").font(.caption).foregroundStyle(.secondary)
            }
            if !Engines.kitAvailable || document.engineName != "VectorizerKit" { EngineNotice() }
            HStack {
                Button("Close Image") { document.close() }
                    .help("Close the current image and show the drop target again")
                Spacer()
                Button { document.goBack() } label: { Label("Back", systemImage: "chevron.left") }
                    .disabled(!document.canGoBack)
                    .keyboardShortcut(.leftArrow, modifiers: .option)
                if document.page != .review {
                    Button { document.goNext() } label: { Label("Next", systemImage: "chevron.right") }
                        .labelStyle(.titleAndIcon)
                        .disabled(!document.canGoNext)
                        .keyboardShortcut(.rightArrow, modifiers: .option)
                }
            }
            .disabled(document.activity.isBusy)
        }
        .padding(12)
    }
}

struct PageHeader: View {
    var title: String
    var prompt: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.title3.weight(.semibold))
            Text(prompt).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.bottom, 4)
    }
}

/// "Review Result" plus "Remove Background": settings summary, Detail control, background
/// marking with undo / redo.
struct ReviewPage: View {
    var document: VectorizerDocument
    @Binding var showExport: Bool
    @Environment(BatchProcessor.self) private var batch: BatchProcessor?
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        PageHeader(title: WizardText.reviewTitle, prompt: WizardText.reviewPrompt)

        if let s = document.appliedSettings {
            GroupBox {
                VStack(alignment: .leading, spacing: 4) {
                    summaryRow("Mode", document.choices.mode == .automatic ? "Fully Automatic" : "Basic")
                    summaryRow("Image type", typeName(s.imageType ?? document.recommendation?.imageType), detected: s.imageType == nil)
                    summaryRow("Quality", (s.quality ?? document.recommendation?.quality)?.label ?? "—", detected: s.quality == nil)
                    summaryRow("Colors", colorName(s.colorMode == .auto ? document.recommendation?.colorMode : s.colorMode), detected: s.colorMode == .auto)
                    summaryRow("Shapes", "\(document.regions.count)")
                }
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }

        VStack(alignment: .leading, spacing: 4) {
            Text(WizardText.detailLabel).font(.headline)
            Picker(WizardText.detailLabel, selection: Binding(
                get: { document.detail ?? .medium },
                set: { document.setDetail($0) })) {
                ForEach(Quality.allCases.reversed()) { Text($0.label).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            Text("Re-vectorizes with this \(detailNoun) level.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(.top, 4)

        VStack(alignment: .leading, spacing: 6) {
            Text("Background").font(.headline)
            Text(document.hiddenCount == 0
                 ? "No shapes marked. Click a shape in the canvas to mark it as background."
                 : "\(document.hiddenCount) shape\(document.hiddenCount == 1 ? "" : "s") marked as background (omitted on export).")
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Button { document.undo() } label: { Label("Undo", systemImage: "arrow.uturn.backward") }
                    .disabled(!document.canUndo)
                Button { document.redo() } label: { Label("Redo", systemImage: "arrow.uturn.forward") }
                    .disabled(!document.canRedo)
            }
        }
        .padding(.top, 4)

        Button("Done Reviewing") { showExport = true }
            .buttonStyle(.borderedProminent)
            .padding(.top, 6)

        if let s = document.appliedSettings {
            VStack(alignment: .leading, spacing: 2) {
                Text("CLI equivalent").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Text((["vectorizer convert", document.fileName ?? "input"] + s.cliArguments).joined(separator: " "))
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, 8)

            if let batch {
                Button("Batch with These Settings…") {
                    batch.settings = s
                    batch.exportKind = document.exportKind
                    batch.pngScale = document.pngScale
                    openWindow(id: BatchView.windowID)
                }
                .disabled(batch.isRunning)
                .help("Vectorize a folder of images with the settings used here. Background marks are not carried over.")
            }
        }
    }

    private var detailNoun: String {
        (document.appliedSettings?.imageType ?? document.recommendation?.imageType) == .photo ? "output detail" : "input quality"
    }

    private func summaryRow(_ label: String, _ value: String, detected: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label).foregroundStyle(.secondary).frame(width: 78, alignment: .leading)
            Text(value)
            if detected { Text("(auto)").foregroundStyle(.tertiary) }
        }
    }

    private func typeName(_ t: ImageType?) -> String { t.map { WizardText.imageType($0).title } ?? "—" }

    private func colorName(_ m: ColorMode?) -> String {
        switch m {
        case nil, .auto?: "—"
        case .twoColors?: "Two Colors"
        case .fixed(let n)?: "Fixed Palette, \(n) colors"
        case .custom(let c)?: "Custom Palette, \(c.count) colors"
        case .flexible?: "Flexible Palette"
        }
    }
}

extension ImageType {
    var symbol: String {
        switch self {
        case .photo: "camera"
        case .blended: "paintbrush.pointed"
        case .crisp: "square.grid.3x3"
        }
    }
}

extension Quality {
    var symbol: String {
        switch self {
        case .veryHigh: "circle.circle.fill"
        case .high: "circle.fill"
        case .medium: "circle.lefthalf.filled"
        case .low: "circle"
        }
    }

    var label: String {
        switch self {
        case .veryHigh: "Very High"
        case .high: "High"
        case .medium: "Medium"
        case .low: "Low"
        }
    }
}

extension ColorModeKind {
    var symbol: String {
        switch self {
        case .twoColors: "circle.lefthalf.filled.righthalf.striped.horizontal"
        case .fixed: "swatchpalette"
        case .flexible: "paintpalette"
        }
    }
}

#Preview("Wizard") {
    let doc = VectorizerDocument(engineFactory: { _, _ in PreviewEngine() })
    return WizardColumn(document: doc, showExport: .constant(true))
        .frame(width: 310, height: 640)
        .task { await doc.load(data: Data(), name: "preview.png", fileExtension: "png") }
}
