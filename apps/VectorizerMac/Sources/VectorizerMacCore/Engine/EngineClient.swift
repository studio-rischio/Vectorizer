import CoreGraphics
import Foundation

// The app talks to the engine only through `EngineClient` and the plain value types below.
// `KitEngine` maps them onto VectorizerKit's `Vz*` types; `PreviewEngine` fakes them.

/// Pipeline stage, mirrors `VzStage`.
public enum PipelineStage: String, Sendable, CaseIterable {
    case preprocess, classify, palette, segment, trace, smooth, fit, export

    /// Status line shown under the progress bar.
    public var displayName: String {
        switch self {
        case .preprocess: "Preparing image"
        case .classify: "Classifying image"
        case .palette: "Finding palette"
        case .segment: "Segmenting"
        case .trace: "Tracing boundaries"
        case .smooth: "Smoothing paths"
        case .fit: "Fitting curves"
        case .export: "Exporting"
        }
    }

    /// Stages whose re-run invalidates region ids (and therefore background marks).
    public var invalidatesRegions: Bool {
        switch self {
        case .preprocess, .classify, .palette, .segment, .trace: true
        case .smooth, .fit, .export: false
        }
    }
}

/// What the classifier recommends, mirrors `VzRecommendation`.
public struct Recommendation: Sendable, Equatable {
    public var imageType: ImageType
    public var quality: Quality
    public var colorMode: ColorMode

    public init(imageType: ImageType, quality: Quality, colorMode: ColorMode) {
        self.imageType = imageType
        self.quality = quality
        self.colorMode = colorMode
    }
}

/// One "Suggested Palettes" row (palette finder output for one k), mirrors `VzPaletteCandidate`.
public struct PaletteCandidate: Sendable, Hashable {
    /// Straight RGBA; alpha 0 = the transparent colour.
    public var colors: [SIMD4<UInt8>]
    public var score: Double
    public var distortion: Double

    public init(colors: [SIMD4<UInt8>], score: Double, distortion: Double) {
        self.colors = colors
        self.score = score
        self.distortion = distortion
    }
}

/// Palettes for k = firstK, firstK+1, ..., mirrors `VzPaletteCandidates`.
public struct PaletteCandidates: Sendable, Equatable {
    public var firstK: Int
    public var candidates: [PaletteCandidate]
    /// The classifier's fixed-palette recommendation (double arrow); nil when it recommends
    /// a flexible palette.
    public var recommendedK: Int?
    /// Best-scoring palette (single arrow when the recommendation is flexible).
    public var bestScoreK: Int

    public init(firstK: Int, candidates: [PaletteCandidate], recommendedK: Int?, bestScoreK: Int) {
        self.firstK = firstK
        self.candidates = candidates
        self.recommendedK = recommendedK
        self.bestScoreK = bestScoreK
    }

    public var ks: ClosedRange<Int>? { candidates.isEmpty ? nil : firstK...(firstK + candidates.count - 1) }
    public func candidate(k: Int) -> PaletteCandidate? {
        let i = k - firstK
        return candidates.indices.contains(i) ? candidates[i] : nil
    }
}

/// One shape of the result, for drawing and click-to-mark-background.
public struct Region: Sendable, Identifiable, Equatable {
    public var id: Int32
    /// Straight (non-premultiplied) RGBA.
    public var color: SIMD4<UInt8>
    /// Image pixel coordinates (y down).
    public var bounds: CGRect
    /// Flattened compound path in image pixel coordinates; even-odd fill.
    public var polylines: [[CGPoint]]
    public var isHidden: Bool

    public init(id: Int32, color: SIMD4<UInt8>, bounds: CGRect, polylines: [[CGPoint]], isHidden: Bool) {
        self.id = id
        self.color = color
        self.bounds = bounds
        self.polylines = polylines
        self.isHidden = isHidden
    }
}

/// Export format, mirrors `VzExportFormat`.
public enum ExportFormat: Sendable, Equatable {
    case svg, pdf, png(scale: Double)

    public var fileExtension: String {
        switch self {
        case .svg: "svg"
        case .pdf: "pdf"
        case .png: "png"
        }
    }
}

public struct EngineError: Error, Sendable, LocalizedError, Equatable {
    public var message: String
    public init(_ message: String) { self.message = message }
    public var errorDescription: String? { message }
}

/// The engine as the app sees it. One instance per open image. Implementations must honour
/// Task cancellation in `run`.
public protocol EngineClient: Sendable {
    /// Human-readable engine name ("VectorizerKit", "Preview engine").
    var name: String { get }
    var imageSize: CGSize { get }

    /// Runs the classifier (cached by the engine) and returns its recommendation.
    func classify() async throws -> Recommendation
    /// Applies the wizard's settings. Returns the stages that became stale.
    func apply(_ settings: EngineSettings) async throws -> [PipelineStage]
    /// Runs every stale stage. Throws `CancellationError` when the task is cancelled.
    func run(progress: @escaping @Sendable (PipelineStage, Float) -> Void) async throws
    func regions() async -> [Region]
    func setRegionHidden(_ id: Int32, _ hidden: Bool) async throws
    func segmentationPreview() async -> CGImage?
    /// Rasterised vector result (hidden regions omitted), `scale` × image size.
    func renderedPreview(scale: Double) async throws -> CGImage
    func export(_ format: ExportFormat) async throws -> Data

    /// Palette finder for the Palette Selection page: candidates for k = 2...`upTo`
    /// (cached by the engine; asking for a larger `upTo` extends the list).
    func paletteCandidates(upTo: Int, progress: @escaping @Sendable (Float) -> Void) async throws -> PaletteCandidates
    /// The input with every pixel replaced by its nearest palette colour ("Compare").
    func nearestColorPreview(palette: [SIMD4<UInt8>]) async throws -> CGImage
}

/// Creates an engine for an image file's bytes.
public typealias EngineFactory = @Sendable (_ data: Data, _ fileExtension: String) async throws -> any EngineClient

public enum Engines {
    /// True when the app was built against VectorizerKit.
    public static var kitAvailable: Bool {
        #if canImport(VectorizerKit)
        true
        #else
        false
        #endif
    }

    /// The engine the app uses: VectorizerKit when linked, unless the environment variable
    /// `VECTORIZER_PREVIEW_ENGINE=1` forces the stub.
    public static var defaultFactory: EngineFactory {
        #if canImport(VectorizerKit)
        if ProcessInfo.processInfo.environment["VECTORIZER_PREVIEW_ENGINE"] != "1" {
            return { data, ext in try await KitEngine.make(imageData: data, fileExtension: ext) }
        }
        #endif
        return { data, ext in try await PreviewEngine.make(imageData: data, fileExtension: ext) }
    }
}
