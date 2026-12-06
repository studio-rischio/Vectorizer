#if canImport(VectorizerKit)
import CoreGraphics
import Foundation
import VectorizerKit

/// `EngineClient` over VectorizerKit's `Vectorizer` actor. All engine work runs on
/// that actor, i.e. off the main actor.
public final class KitEngine: EngineClient {
    public let name = "VectorizerKit"
    public let imageSize: CGSize
    private let vectorizer: Vectorizer

    private init(vectorizer: Vectorizer, imageSize: CGSize) {
        self.vectorizer = vectorizer
        self.imageSize = imageSize
    }

    /// Decodes the image off the main actor.
    public static func make(imageData: Data, fileExtension: String) async throws -> KitEngine {
        try await Task.detached(priority: .userInitiated) {
            let vz = try mapErrors { try Vectorizer(imageData: imageData, fileExtension: fileExtension) }
            return KitEngine(vectorizer: vz, imageSize: await vz.imageSize)
        }.value
    }

    public func classify() async throws -> Recommendation {
        let rec = try await mapErrors { try await vectorizer.classify() }
        return Recommendation(imageType: Self.imageType(rec.imageType),
                              quality: Self.quality(rec.quality),
                              colorMode: Self.colorMode(rec.palette))
    }

    public func apply(_ settings: EngineSettings) async throws -> [PipelineStage] {
        // Start from the actor's current settings so fields the app does not know about
        // (future advanced sliders) keep their values; VzSettings' init labels are not needed.
        #if !VECTORIZERKIT_PALETTES
        if case .custom = settings.colorMode {
            throw EngineError("This build of VectorizerKit cannot use a custom palette.")
        }
        #endif
        var vz = await vectorizer.settings
        Self.write(settings, into: &vz)
        let stale = try await mapErrors { try await vectorizer.setSettings(vz) }
        return stale.map(Self.stage)
    }

    public func run(progress: @escaping @Sendable (PipelineStage, Float) -> Void) async throws {
        try await mapErrors {
            try await vectorizer.run { stage, fraction in progress(Self.stage(stage), fraction) }
        }
    }

    public func regions() async -> [Region] {
        await vectorizer.regions().map {
            Region(id: $0.id, color: $0.color, bounds: $0.bounds, polylines: $0.polylines, isHidden: $0.isHidden)
        }
    }

    public func setRegionHidden(_ id: Int32, _ hidden: Bool) async throws {
        try await mapErrors { try await vectorizer.setRegionHidden(id, hidden) }
    }

    public func segmentationPreview() async -> CGImage? {
        await vectorizer.segmentationPreview()
    }

    public func renderedPreview(scale: Double) async throws -> CGImage {
        try await mapErrors { try await vectorizer.renderedPreview(scale: scale) }
    }

    public func export(_ format: ExportFormat) async throws -> Data {
        let vzFormat: VzExportFormat = switch format {
        case .svg: .svg
        case .pdf: .pdf
        case .png(let scale): .png(scale: scale)
        }
        return try await mapErrors { try await vectorizer.export(vzFormat) }
    }

    // MARK: Palettes

    #if VECTORIZERKIT_PALETTES
    public func paletteCandidates(upTo: Int, progress: @escaping @Sendable (Float) -> Void) async throws -> PaletteCandidates {
        let c = try await mapErrors { try await vectorizer.paletteCandidates(upTo: upTo) { _, f in progress(f) } }
        return PaletteCandidates(
            firstK: c.firstK,
            candidates: c.candidates.map { PaletteCandidate(colors: $0.colors, score: $0.score, distortion: $0.distortion) },
            recommendedK: c.recommendedK, bestScoreK: c.bestScoreK)
    }

    public func nearestColorPreview(palette: [SIMD4<UInt8>]) async throws -> CGImage {
        try await mapErrors { try await vectorizer.nearestColorPreview(palette: palette) }
    }
    #else
    // Built against a VectorizerKit without the palette API.
    public func paletteCandidates(upTo: Int, progress: @escaping @Sendable (Float) -> Void) async throws -> PaletteCandidates {
        throw EngineError("This build of VectorizerKit has no palette finder API (rebuild with VECTORIZERKIT_PALETTES).")
    }

    public func nearestColorPreview(palette: [SIMD4<UInt8>]) async throws -> CGImage {
        throw EngineError("This build of VectorizerKit has no nearest-colour preview.")
    }
    #endif

    // MARK: Wizard → VzSettings mapping

    /// The whole mapping: one field each, `nil`/`.auto` pass through as "automatic".
    static func write(_ s: EngineSettings, into vz: inout VzSettings) {
        vz.imageType = s.imageType.map(vzImageType)
        vz.quality = s.quality.map(vzQuality)
        vz.palette = vzPalette(s.colorMode)
        vz.seed = s.seed
    }

    static func vzImageType(_ t: ImageType) -> VzImageType {
        switch t {
        case .photo: .photo
        case .blended: .blended
        case .crisp: .crisp
        }
    }

    static func vzQuality(_ q: Quality) -> VzQuality {
        switch q {
        case .veryHigh: .veryHigh
        case .high: .high
        case .medium: .medium
        case .low: .low
        }
    }

    static func vzPalette(_ m: ColorMode) -> VzPaletteMode {
        switch m {
        case .auto: .auto
        case .twoColors: .twoColors
        case .fixed(let n): .fixedCount(n)
        case .custom(let colors):
            #if VECTORIZERKIT_PALETTES
            .custom(colors)
            #else
            .fixedCount(colors.count)
            #endif
        case .flexible: .flexible
        }
    }

    static func imageType(_ t: VzImageType) -> ImageType {
        switch t {
        case .photo: .photo
        case .blended: .blended
        case .crisp: .crisp
        }
    }

    static func quality(_ q: VzQuality) -> Quality {
        switch q {
        case .veryHigh: .veryHigh
        case .high: .high
        case .medium: .medium
        case .low: .low
        }
    }

    static func colorMode(_ p: VzPaletteMode) -> ColorMode {
        switch p {
        case .auto: .auto
        case .twoColors: .twoColors
        case .fixedCount(let n): .fixed(n)
        #if VECTORIZERKIT_PALETTES
        case .custom(let colors): .custom(colors)
        #endif
        case .flexible: .flexible
        }
    }

    static func stage(_ s: VzStage) -> PipelineStage {
        switch s {
        case .preprocess: .preprocess
        case .classify: .classify
        case .palette: .palette
        case .segment: .segment
        case .trace: .trace
        case .smooth: .smooth
        case .fit: .fit
        case .export: .export
        }
    }
}

/// `VzError` → `EngineError`; cancellation passes through unchanged.
private func mapErrors<T>(_ body: () throws -> T) throws -> T {
    do { return try body() } catch let e as VzError { throw EngineError(e.message) }
}

private func mapErrors<T>(_ body: () async throws -> T) async throws -> T {
    do { return try await body() } catch let e as VzError { throw EngineError(e.message) }
}
#endif
