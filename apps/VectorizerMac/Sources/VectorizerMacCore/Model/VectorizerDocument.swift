import CoreGraphics
import Foundation
import ImageIO
import Observation
import AppKit

/// Canvas layers (the bitmap, the vector result and the segmentation preview).
public enum CanvasLayer: String, Sendable, CaseIterable, Identifiable {
    case bitmap, vector, segmentation
    public var id: Self { self }
    public var label: String {
        switch self {
        case .bitmap: "Bitmap"
        case .vector: "Vector"
        case .segmentation: "Segmentation"
        }
    }
}

public enum ZoomCommand: Sendable, Equatable {
    case fit, actualSize, zoomIn, zoomOut
}

/// What the document is busy with.
public enum Activity: Sendable, Equatable {
    case idle
    case loading
    case running(stage: PipelineStage?, fraction: Double)

    public var isBusy: Bool { self != .idle }
}

/// One window's state: the image, the wizard, the result and background marks. All UI
/// state lives on the main actor; engine calls hop to the engine's own executor.
@MainActor
@Observable
public final class VectorizerDocument {
    // Image
    public private(set) var fileURL: URL?
    public private(set) var fileName: String?
    public private(set) var bitmap: CGImage?
    public private(set) var imageSize: CGSize = .zero
    public private(set) var engine: (any EngineClient)?
    public var hasImage: Bool { engine != nil }

    // Wizard
    public private(set) var page: WizardPage = .wizardMode
    private var pageStack: [WizardPage] = []
    public var choices = WizardChoices()
    public private(set) var recommendation: Recommendation?
    private var classifyTask: Task<Recommendation?, Never>?

    // Processing
    public private(set) var activity: Activity = .idle
    private var runTask: Task<Void, Never>?
    private var runToken = 0
    private var runStages: [PipelineStage] = []
    /// Settings that produced the current result.
    public private(set) var appliedSettings: EngineSettings?
    public private(set) var statusMessage: String?
    /// Cancel was pressed; the engine call has not returned yet (VectorizerKit's cancel
    /// latency is ~0.2 s on an 800×800 image, more on large images).
    public private(set) var isCancelling = false

    // Result
    public private(set) var regions: [Region] = []
    public private(set) var hitTester = RegionHitTester.empty
    public private(set) var vectorPreview: CGImage?
    public private(set) var segmentationPreview: CGImage?
    public var hasResult: Bool { appliedSettings != nil && !regions.isEmpty }
    public private(set) var history = BackgroundHistory()
    public var hiddenCount: Int { regions.lazy.filter(\.isHidden).count }
    private var previewRenderTask: Task<Void, Never>?
    private var editTask: Task<Void, Never>?

    // Palette Selection page
    public private(set) var palette: PaletteSelection?
    /// "Compare": show the nearest-colour preview of the Custom Palette on the canvas.
    public var paletteCompare = false {
        didSet { if paletteCompare != oldValue { refreshComparePreview() } }
    }
    public private(set) var comparePreview: CGImage?
    private var compareTask: Task<Void, Never>?
    private var sampler: PixelSampler?

    // View state
    public var layer: CanvasLayer = .bitmap
    public private(set) var zoomCommand: (command: ZoomCommand, serial: Int) = (.fit, 0)
    public var exportKind: ExportKind = .svg
    public var pngScale: Double = 1
    public private(set) var lastSavedURL: URL?

    // Errors
    public var errorMessage: String?

    private let makeEngine: EngineFactory
    private var loadSerial = 0

    public init(engineFactory: @escaping EngineFactory = Engines.defaultFactory) {
        makeEngine = engineFactory
    }

    public var engineName: String { engine?.name ?? (Engines.kitAvailable ? "VectorizerKit" : "Preview engine") }

    // MARK: Loading

    public nonisolated static let supportedExtensions = ["png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp"]

    public func open(_ url: URL) async {
        let ext = url.pathExtension.lowercased()
        guard Self.supportedExtensions.contains(ext) else {
            errorMessage = "“\(url.lastPathComponent)” is not a supported image (PNG, JPEG, GIF, BMP, TIFF or WebP)."
            return
        }
        do {
            let data = try await Task.detached(priority: .userInitiated) { try Data(contentsOf: url) }.value
            await load(data: data, name: url.lastPathComponent, fileExtension: ext, url: url)
        } catch {
            errorMessage = "Could not read “\(url.lastPathComponent)”: \(error.localizedDescription)"
        }
    }

    public func load(data: Data, name: String, fileExtension: String, url: URL? = nil) async {
        close()
        loadSerial += 1
        let serial = loadSerial
        activity = .loading
        do {
            let engine = try await makeEngine(data, fileExtension)
            let bitmap = await Task.detached(priority: .userInitiated) { Self.decodeBitmap(data) }.value
            guard serial == loadSerial else { return }
            self.engine = engine
            self.bitmap = bitmap
            imageSize = engine.imageSize
            fileURL = url
            fileName = name
            activity = .idle
            layer = .bitmap
            page = .wizardMode
            zoom(.fit)
            // Classify before the Image Type page, in the background, so
            // the Basic pages can show recommendations immediately.
            let task = Task<Recommendation?, Never> {
                do { return try await engine.classify() } catch { return nil }
            }
            classifyTask = task
            let serial = loadSerial
            Task {
                let rec = await task.value
                if serial == loadSerial, recommendation == nil { recommendation = rec }
            }
        } catch {
            guard serial == loadSerial else { return }
            activity = .idle
            errorMessage = "Could not open “\(name)”: \(error.localizedDescription)"
        }
    }

    nonisolated static func decodeBitmap(_ data: Data) -> CGImage? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCache: true] as CFDictionary)
    }

    /// "Reset": closes the image and shows the drop target again.
    public func close() {
        runTask?.cancel()
        classifyTask?.cancel()
        previewRenderTask?.cancel()
        editTask?.cancel()
        editTask = nil
        runTask = nil
        classifyTask = nil
        isCancelling = false
        engine = nil
        bitmap = nil
        fileURL = nil
        fileName = nil
        imageSize = .zero
        recommendation = nil
        choices = WizardChoices()
        page = .wizardMode
        pageStack = []
        activity = .idle
        statusMessage = nil
        lastSavedURL = nil
        palette = nil
        paletteCompare = false
        comparePreview = nil
        compareTask?.cancel()
        sampler = nil
        clearResult()
    }

    private func clearResult() {
        appliedSettings = nil
        regions = []
        hitTester = .empty
        vectorPreview = nil
        segmentationPreview = nil
        history.clear()
        if layer != .bitmap { layer = .bitmap }
    }

    // MARK: Wizard navigation

    public var canGoBack: Bool { !pageStack.isEmpty && !activity.isBusy }

    public func goBack() {
        guard canGoBack, let prev = pageStack.popLast() else { return }
        page = prev
    }

    private func advance(to next: WizardPage) {
        pageStack.append(page)
        page = next
    }

    /// "Next" without changing the selection.
    public var canGoNext: Bool {
        guard hasImage, !activity.isBusy else { return false }
        switch page {
        case .wizardMode: return true
        case .imageType: return choices.imageType != nil
        case .quality: return choices.quality != nil
        case .colorMode: return choices.colorModeKind != nil
        case .paletteSelection: return palette?.custom.isEmpty == false
        case .review: return false
        }
    }

    public func goNext() {
        guard canGoNext else { return }
        switch page {
        case .wizardMode: choices.mode == .basic ? chooseBasic() : chooseAutomatic()
        case .imageType: if let t = choices.imageType { chooseImageType(t) }
        case .quality: if let q = choices.quality { chooseQuality(q) }
        case .colorMode: if let k = choices.colorModeKind { chooseColorMode(k) }
        case .paletteSelection: confirmPalette()
        case .review: break
        }
    }

    public func chooseAutomatic() {
        choices.mode = .automatic
        choices.detailOverride = nil
        vectorize(from: .wizardMode)
    }

    public func chooseBasic() {
        choices.mode = .basic
        advance(to: .imageType)
        if let rec = recommendation {
            choices.prefill(from: rec)
        } else if let task = classifyTask {
            Task {
                if let rec = await task.value {
                    recommendation = rec
                    if choices.mode == .basic { choices.prefill(from: rec) }
                }
            }
        }
    }

    public func chooseImageType(_ t: ImageType) {
        if choices.imageType != t, let rec = recommendation, rec.imageType == t {
            choices.quality = rec.quality
        }
        choices.imageType = t
        advance(to: .quality)
    }

    public func chooseQuality(_ q: Quality) {
        choices.quality = q
        advance(to: .colorMode)
    }

    public func chooseColorMode(_ k: ColorModeKind) {
        choices.colorModeKind = k
        if k == .fixed {
            advance(to: .paletteSelection)
            layer = .bitmap
            if palette == nil { loadPaletteSuggestions() }
        } else {
            vectorize(from: .colorMode)
        }
    }

    /// Next / Vectorize on the Palette Selection page: convert with the Custom Palette.
    public func confirmPalette() {
        if let palette, !palette.custom.isEmpty {
            choices.customPalette = palette.custom
        }
        paletteCompare = false
        vectorize(from: .paletteSelection)
    }

    // MARK: Palette Selection

    /// Runs the palette finder for k = 2...12 (progress card, cancellable: cancelling
    /// returns to the Color Mode page).
    public func loadPaletteSuggestions() {
        guard let engine else { return }
        runTask?.cancel()
        runToken += 1
        let token = runToken
        isCancelling = false
        statusMessage = nil
        runStages = [.palette]
        activity = .running(stage: .palette, fraction: 0)
        let flexible = recommendation?.colorMode == .flexible
        let preferred = choices.customPalette?.count ?? choices.fixedColorCount
        runTask = Task {
            do {
                let found = try await engine.paletteCandidates(upTo: PaletteSelection.initialMaxK) { f in
                    Task { @MainActor in self.reportProgress(.palette, f, token: token) }
                }
                guard token == runToken else { return }
                palette = PaletteSelection(suggestions: found, recommendationIsFlexible: flexible, preferredK: preferred)
                activity = .idle
                runTask = nil
            } catch {
                guard token == runToken else { return }
                activity = .idle
                isCancelling = false
                runTask = nil
                if error is CancellationError || Task.isCancelled {
                    statusMessage = "Palette search cancelled."
                    if page == .paletteSelection { goBack() }
                } else {
                    errorMessage = "Could not find palettes: \(error.localizedDescription)"
                }
            }
        }
    }

    /// Single click on a suggested row.
    public func selectPaletteRow(_ k: Int) {
        palette?.select(k: k)
        paletteChanged()
    }

    /// Double click on a suggested row: choose it and continue.
    public func choosePaletteRow(_ k: Int) {
        selectPaletteRow(k)
        confirmPalette()
    }

    /// "Add Additional Palette": one more row, k + 1 (up to 24).
    public func addAdditionalPalette() {
        guard let engine, let next = palette?.nextK, !activity.isBusy else { return }
        runToken += 1
        let token = runToken
        runStages = [.palette]
        activity = .running(stage: .palette, fraction: 0)
        runTask = Task {
            do {
                let longer = try await engine.paletteCandidates(upTo: next) { f in
                    Task { @MainActor in self.reportProgress(.palette, f, token: token) }
                }
                guard token == runToken else { return }
                palette?.extend(with: longer)
            } catch {
                guard token == runToken else { return }
                if !(error is CancellationError || Task.isCancelled) {
                    errorMessage = "Could not compute the \(next)-color palette: \(error.localizedDescription)"
                }
            }
            if token == runToken {
                activity = .idle
                isCancelling = false
                runTask = nil
            }
        }
    }

    public func selectSwatch(_ i: Int?) { palette?.selectSwatch(i) }

    public func addPaletteColor() {
        palette?.addColor()
        paletteChanged()
    }

    public func addTransparentColor() {
        palette?.addTransparent()
        paletteChanged()
    }

    public func deleteSelectedColor() {
        palette?.deleteSelected()
        paletteChanged()
    }

    public func setSelectedColor(_ c: SIMD4<UInt8>) {
        palette?.setSelectedColor(c)
        paletteChanged()
    }

    public func revertPalette() {
        palette?.revert()
        paletteChanged()
    }

    /// The eyedropper is active over the bitmap while a swatch is selected.
    public var eyedropperActive: Bool {
        page == .paletteSelection && palette?.selectedSwatch != nil && !activity.isBusy
    }

    /// Eyedropper click (`blend` = ctrl-click running average).
    public func sampleColor(at imagePoint: CGPoint, blend: Bool) {
        guard eyedropperActive else { return }
        if sampler == nil, let bitmap { sampler = PixelSampler(bitmap) }
        guard let c = sampler?.color(at: imagePoint) else { return }
        palette?.sample(c, blend: blend)
        paletteChanged()
    }

    private func paletteChanged() {
        if paletteCompare { refreshComparePreview() }
    }

    private func refreshComparePreview() {
        compareTask?.cancel()
        guard paletteCompare, let engine, let colors = palette?.custom, !colors.isEmpty else {
            comparePreview = nil
            return
        }
        compareTask = Task {
            try? await Task.sleep(for: .milliseconds(120))   // eyedropper / picker drags
            guard !Task.isCancelled else { return }
            do {
                let image = try await engine.nearestColorPreview(palette: colors)
                if !Task.isCancelled { comparePreview = image }
            } catch {
                if !Task.isCancelled { errorMessage = "Could not render the palette preview: \(error.localizedDescription)" }
            }
        }
    }

    /// What the canvas shows on the bitmap layer (the Compare preview replaces the input).
    public var displayedBitmap: CGImage? {
        page == .paletteSelection && paletteCompare ? (comparePreview ?? bitmap) : bitmap
    }

    // MARK: Paste

    /// "Paste from Clipboard": loads the pasteboard's image and starts the wizard over.
    @discardableResult
    public func paste(from pasteboard: NSPasteboard = .general) async -> Bool {
        guard !activity.isBusy else { return false }
        guard let clip = ClipboardImage.read(from: pasteboard) else {
            errorMessage = "There is no image on the clipboard."
            return false
        }
        await load(data: clip.data, name: clip.name, fileExtension: clip.fileExtension, url: nil)
        return engine != nil
    }

    /// The Detail control (review page): same field as quality; re-vectorizes.
    public var detail: Quality? { choices.detail(recommended: recommendation) }

    public func setDetail(_ q: Quality) {
        guard q != detail else { return }
        choices.setDetail(q)
        vectorize(from: .review)
    }

    // MARK: Processing

    public func vectorize(from origin: WizardPage) {
        guard let engine else { return }
        runTask?.cancel()
        runToken += 1
        let token = runToken
        let settings = choices.engineSettings
        statusMessage = nil
        isCancelling = false
        activity = .running(stage: nil, fraction: 0)
        let scale = previewScale
        runTask = Task {
            do {
                let stale = try await engine.apply(settings)
                guard token == runToken else { return }
                runStages = stale.filter { $0 != .export }
                try await engine.run { stage, fraction in
                    Task { @MainActor in self.reportProgress(stage, fraction, token: token) }
                }
                try Task.checkCancellation()
                if settings.imageType == nil || settings.quality == nil || settings.colorMode == .auto,
                   recommendation == nil, let rec = try? await engine.classify() {
                    recommendation = rec
                }
                let regions = await engine.regions()
                let segmentation = await engine.segmentationPreview()
                let vector = try await engine.renderedPreview(scale: scale)
                try Task.checkCancellation()
                guard token == runToken else { return }
                finishRun(settings: settings, stale: stale, regions: regions,
                          segmentation: segmentation, vector: vector, origin: origin)
            } catch {
                guard token == runToken else { return }
                isCancelling = false
                // VectorizerKit reports cancellation as CancellationError.
                if error is CancellationError || Task.isCancelled {
                    runCancelled()
                } else {
                    activity = .idle
                    errorMessage = "Vectorization failed: \(error.localizedDescription)"
                }
            }
        }
    }

    public func cancel() {
        guard activity.isBusy, runTask != nil else { return }
        isCancelling = true
        runTask?.cancel()
    }

    private func reportProgress(_ stage: PipelineStage, _ fraction: Float, token: Int) {
        guard token == runToken, case .running(_, let old) = activity else { return }
        let stages = runStages.isEmpty ? PipelineStage.allCases.filter { $0 != .export } : runStages
        let index = stages.firstIndex(of: stage) ?? 0
        let overall = (Double(index) + Double(min(max(fraction, 0), 1))) / Double(max(stages.count, 1))
        activity = .running(stage: stage, fraction: max(old, min(overall, 1)))
    }

    private func finishRun(settings: EngineSettings, stale: [PipelineStage], regions: [Region],
                           segmentation: CGImage?, vector: CGImage, origin: WizardPage) {
        if stale.contains(where: \.invalidatesRegions) || appliedSettings == nil {
            // Region ids changed: background marks were cleared by the engine.
            history.clear()
        }
        appliedSettings = settings
        self.regions = regions
        hitTester = RegionHitTester(regions: regions)
        segmentationPreview = segmentation
        vectorPreview = vector
        isCancelling = false
        activity = .idle
        runTask = nil
        if regions.isEmpty {
            statusMessage = "The result contains no shapes."
        }
        if layer == .bitmap { layer = .vector }
        if page != .review {
            pageStack.append(origin)
            page = .review
        }
    }

    private func runCancelled() {
        activity = .idle
        runTask = nil
        statusMessage = "Vectorization cancelled."
        // The engine now holds settings whose stages did not finish: drop the old result
        // rather than show something that no longer matches the wizard.
        clearResult()
        if page == .review { goBackFromReview() }
    }

    private func goBackFromReview() {
        page = pageStack.popLast() ?? .wizardMode
    }

    /// Resolution of the vector layer bitmap: 2× for small images, ~4k px on the long side.
    private var previewScale: Double {
        let longSide = max(imageSize.width, imageSize.height)
        guard longSide > 0 else { return 1 }
        return min(2, max(0.25, 4096 / longSide))
    }

    // MARK: Background marking

    public var canMarkBackground: Bool { hasResult && !activity.isBusy && page == .review }

    /// Click on a shape: toggles "background" (hidden on export), with undo.
    public func toggleBackground(at imagePoint: CGPoint) {
        guard canMarkBackground, let id = hitTester.region(at: imagePoint) else { return }
        toggleBackground(region: id)
    }

    public func toggleBackground(region id: Int32) {
        guard canMarkBackground, let r = regions.first(where: { $0.id == id }) else { return }
        let edit = BackgroundHistory.Edit(region: id, hidden: !r.isHidden)
        enqueueEdit { doc in if await doc.apply(edit) { doc.history.record(edit) } }
    }

    /// Edits run one after another, so fast clicks and undo / redo apply in order.
    private func enqueueEdit(_ body: @escaping @MainActor (VectorizerDocument) async -> Void) {
        let previous = editTask
        editTask = Task {
            await previous?.value
            await body(self)
        }
    }

    /// Waits until the current run, pending background edits and preview renders finish.
    public func settle() async {
        while true {
            let run = runTask, edit = editTask, render = previewRenderTask, compare = compareTask
            await run?.value
            await edit?.value
            await render?.value
            await compare?.value
            if run == runTask && edit == editTask && render == previewRenderTask && compare == compareTask { return }
        }
    }

    public var canUndo: Bool { history.canUndo && canMarkBackground }
    public var canRedo: Bool { history.canRedo && canMarkBackground }

    public func undo() {
        guard canUndo, let e = history.undo() else { return }
        enqueueEdit { doc in if await !doc.apply(e.inverse) { doc.history.revertUndo(e) } }
    }

    public func redo() {
        guard canRedo, let e = history.redo() else { return }
        enqueueEdit { doc in if await !doc.apply(e) { doc.history.revertRedo(e) } }
    }

    private func apply(_ edit: BackgroundHistory.Edit) async -> Bool {
        guard let engine else { return false }
        do {
            try await engine.setRegionHidden(edit.region, edit.hidden)
        } catch {
            errorMessage = "Could not mark the shape as background: \(error.localizedDescription)"
            return false
        }
        if let i = regions.firstIndex(where: { $0.id == edit.region }) {
            regions[i].isHidden = edit.hidden
        }
        refreshVectorPreview()
        return true
    }

    private func refreshVectorPreview() {
        guard let engine else { return }
        previewRenderTask?.cancel()
        let scale = previewScale
        previewRenderTask = Task {
            do {
                let image = try await engine.renderedPreview(scale: scale)
                try Task.checkCancellation()
                vectorPreview = image
            } catch is CancellationError {
            } catch {
                errorMessage = "Could not render the result: \(error.localizedDescription)"
            }
        }
    }

    // MARK: Export

    public var exportFormat: ExportFormat { exportKind.format(pngScale: pngScale) }

    public var exportFileName: String {
        let base = (fileName as NSString?)?.deletingPathExtension ?? "Untitled"
        return "\(base).\(exportKind.rawValue)"
    }

    public var pngPixelSize: CGSize {
        CGSize(width: (imageSize.width * pngScale).rounded(), height: (imageSize.height * pngScale).rounded())
    }

    public var canExport: Bool { hasResult && !activity.isBusy }

    public func exportJob() -> ExportJob? {
        guard canExport, let engine else { return nil }
        return ExportJob(engine: engine, format: exportFormat, fileName: exportFileName)
    }

    public func save(to url: URL) async {
        guard let job = exportJob() else { return }
        do {
            let data = try await job.engine.export(job.format)
            try await Task.detached { try data.write(to: url, options: .atomic) }.value
            lastSavedURL = url
        } catch {
            errorMessage = "Could not save “\(url.lastPathComponent)”: \(error.localizedDescription)"
        }
    }

    // MARK: Zoom

    public func zoom(_ command: ZoomCommand) {
        zoomCommand = (command, zoomCommand.serial + 1)
    }
}
