import CoreGraphics
import CVectorizer
import Foundation

/// Pipeline stages, in run order.
public enum VzStage: Sendable, Hashable, CaseIterable {
    case preprocess, classify, palette, segment, trace, smooth, fit, export

    init?(_ c: VZStage) {
        switch c {
        case VZ_STAGE_PREPROCESS: self = .preprocess
        case VZ_STAGE_CLASSIFY: self = .classify
        case VZ_STAGE_PALETTE: self = .palette
        case VZ_STAGE_SEGMENT: self = .segment
        case VZ_STAGE_TRACE: self = .trace
        case VZ_STAGE_SMOOTH: self = .smooth
        case VZ_STAGE_FIT: self = .fit
        case VZ_STAGE_EXPORT: self = .export
        default: return nil
        }
    }

    var cValue: VZStage {
        switch self {
        case .preprocess: VZ_STAGE_PREPROCESS
        case .classify: VZ_STAGE_CLASSIFY
        case .palette: VZ_STAGE_PALETTE
        case .segment: VZ_STAGE_SEGMENT
        case .trace: VZ_STAGE_TRACE
        case .smooth: VZ_STAGE_SMOOTH
        case .fit: VZ_STAGE_FIT
        case .export: VZ_STAGE_EXPORT
        }
    }

    /// Decode a `1 << VZStage` bit mask, in run order.
    static func from(mask: UInt32) -> [VzStage] {
        allCases.filter { mask & (1 << $0.cValue.rawValue) != 0 }
    }
}

/// The wizard's image type.
public enum VzImageType: Sendable, Hashable, CaseIterable {
    case photo
    /// Artwork with blended (anti-aliased) edges.
    case blended
    /// Artwork without blending (crisp, aliased).
    case crisp

    var cValue: Int32 {
        switch self {
        case .photo: Int32(VZ_IMAGE_TYPE_PHOTO.rawValue)
        case .blended: Int32(VZ_IMAGE_TYPE_BLENDED.rawValue)
        case .crisp: Int32(VZ_IMAGE_TYPE_CRISP.rawValue)
        }
    }

    /// `nil` for AUTO or an unknown value.
    init?(cValue: Int32) {
        switch cValue {
        case Int32(VZ_IMAGE_TYPE_PHOTO.rawValue): self = .photo
        case Int32(VZ_IMAGE_TYPE_BLENDED.rawValue): self = .blended
        case Int32(VZ_IMAGE_TYPE_CRISP.rawValue): self = .crisp
        default: return nil
        }
    }
}

/// The wizard's input quality. `veryHigh` is the most detailed level.
public enum VzQuality: Sendable, Hashable, CaseIterable {
    case low, medium, high, veryHigh

    var cValue: Int32 {
        switch self {
        case .low: Int32(VZ_QUALITY_LOW.rawValue)
        case .medium: Int32(VZ_QUALITY_MEDIUM.rawValue)
        case .high: Int32(VZ_QUALITY_HIGH.rawValue)
        case .veryHigh: Int32(VZ_QUALITY_VERY_HIGH.rawValue)
        }
    }

    init?(cValue: Int32) {
        switch cValue {
        case Int32(VZ_QUALITY_LOW.rawValue): self = .low
        case Int32(VZ_QUALITY_MEDIUM.rawValue): self = .medium
        case Int32(VZ_QUALITY_HIGH.rawValue): self = .high
        case Int32(VZ_QUALITY_VERY_HIGH.rawValue): self = .veryHigh
        default: return nil
        }
    }
}

/// Palette choice. `fixedCount` takes 2...24 colours; `custom` takes 1...24 straight RGBA8
/// colours (alpha-0 entries allowed: the transparent area of an image with alpha).
public enum VzPaletteMode: Sendable, Hashable {
    case auto
    case twoColors
    case fixedCount(Int)
    case flexible
    case custom([SIMD4<UInt8>])

    /// `(palette_mode, color_count)` for `VZSettings`.
    var cValue: (Int32, UInt32) {
        switch self {
        case .auto: (Int32(VZ_PALETTE_MODE_AUTO.rawValue), 0)
        case .twoColors: (Int32(VZ_PALETTE_MODE_TWO_COLORS.rawValue), 2)
        case .fixedCount(let n): (Int32(VZ_PALETTE_MODE_FIXED_COUNT.rawValue), UInt32(clamping: n))
        case .flexible: (Int32(VZ_PALETTE_MODE_FLEXIBLE.rawValue), 0)
        case .custom(let cs): (Int32(VZ_PALETTE_MODE_CUSTOM.rawValue), UInt32(clamping: cs.count))
        }
    }

    /// `customColors` supplies the colours of a CUSTOM palette (`vz_pipeline_get_custom_palette`).
    init(cMode: Int32, count: UInt32, customColors: [SIMD4<UInt8>] = []) {
        switch cMode {
        case Int32(VZ_PALETTE_MODE_TWO_COLORS.rawValue): self = .twoColors
        case Int32(VZ_PALETTE_MODE_CUSTOM.rawValue): self = .custom(customColors)
        case Int32(VZ_PALETTE_MODE_FIXED_COUNT.rawValue):
            self = .fixedCount(Int(count))
        case Int32(VZ_PALETTE_MODE_FLEXIBLE.rawValue): self = .flexible
        default: self = .auto
        }
    }
}

/// The wizard settings (basic / automatic mode; no advanced settings).
/// `nil` image type or quality, and `.auto` palette, are chosen by the classifier.
public struct VzSettings: Sendable, Equatable {
    /// `nil` = automatic.
    public var imageType: VzImageType?
    /// `nil` = automatic.
    public var quality: VzQuality?
    public var palette: VzPaletteMode
    /// RNG seed (k-means initialisation, AA perturbation); results are reproducible per seed.
    public var seed: UInt64

    public init(imageType: VzImageType? = nil, quality: VzQuality? = nil, palette: VzPaletteMode = .auto, seed: UInt64 = 0) {
        self.imageType = imageType
        self.quality = quality
        self.palette = palette
        self.seed = seed
    }

    /// Fully automatic.
    public static let automatic = VzSettings()

    init(_ c: VZSettings, customColors: [SIMD4<UInt8>] = []) {
        imageType = VzImageType(cValue: c.image_type)
        quality = VzQuality(cValue: c.quality)
        palette = VzPaletteMode(cMode: c.palette_mode, count: c.color_count, customColors: customColors)
        seed = c.seed
    }

    /// `self` written over `base` (which carries the fields Swift does not expose, e.g. flatten).
    func applied(to base: VZSettings) -> VZSettings {
        var c = base
        c.image_type = imageType?.cValue ?? Int32(VZ_IMAGE_TYPE_AUTO.rawValue)
        c.quality = quality?.cValue ?? Int32(VZ_QUALITY_AUTO.rawValue)
        (c.palette_mode, c.color_count) = palette.cValue
        c.seed = seed
        return c
    }
}

/// What the classifier recommends for the image.
public struct VzRecommendation: Sendable, Equatable {
    public var imageType: VzImageType
    public var quality: VzQuality
    /// `.twoColors`, `.fixedCount(3...12)` or `.flexible`.
    public var palette: VzPaletteMode

    public init(imageType: VzImageType, quality: VzQuality, palette: VzPaletteMode) {
        self.imageType = imageType
        self.quality = quality
        self.palette = palette
    }
}

/// One palette candidate of the Palette Selection page.
public struct VzPaletteCandidate: Sendable, Hashable {
    /// Straight RGBA8; an alpha-0 entry is the transparent area (draw it as a checkerboard).
    public var colors: [SIMD4<UInt8>]
    /// `distortion + colour cost`; lower is better.
    public var score: Double
    /// `log10(sum of squared errors + 1)`.
    public var distortion: Double

    public init(colors: [SIMD4<UInt8>], score: Double, distortion: Double) {
        self.colors = colors
        self.score = score
        self.distortion = distortion
    }
}

/// The suggested palettes list: `candidates[i]` has `k = firstK + i` colours.
public struct VzPaletteCandidates: Sendable {
    public var firstK: Int
    public var candidates: [VzPaletteCandidate]
    /// The classifier's fixed-count recommendation (double arrow); nil when it recommends flexible.
    public var recommendedK: Int?
    /// k with the lowest score (single arrow when the recommendation is flexible).
    public var bestScoreK: Int

    public init(firstK: Int, candidates: [VzPaletteCandidate], recommendedK: Int?, bestScoreK: Int) {
        self.firstK = firstK
        self.candidates = candidates
        self.recommendedK = recommendedK
        self.bestScoreK = bestScoreK
    }

    /// The candidate with `k` colours, if computed.
    public func candidate(k: Int) -> VzPaletteCandidate? {
        let i = k - firstK
        return candidates.indices.contains(i) ? candidates[i] : nil
    }
}

/// One region of the segmentation, for hit testing and "mark as background".
public struct VzRegion: Sendable, Identifiable, Equatable {
    /// Stable until the segmentation re-runs.
    public var id: Int32
    /// Straight RGBA8. Regions with alpha <= 10 are the transparent background (not exported).
    public var color: SIMD4<UInt8>
    /// Bounding box of the outer outline, image pixel coordinates (origin top-left, y down).
    public var bounds: CGRect
    /// The flattened compound path, image pixel coordinates: `polylines[0]` is the outer
    /// outline, the rest are holes; each polyline is closed implicitly. Hit-test with the
    /// even-odd rule (or nonzero: holes wind opposite).
    public var polylines: [[CGPoint]]
    public var isHidden: Bool
    /// Number of image pixels in the region.
    public var pixelCount: Int

    /// Whether `point` (image pixels) lies inside the region's compound path (even-odd).
    public func contains(_ point: CGPoint) -> Bool {
        guard bounds.insetBy(dx: -0.5, dy: -0.5).contains(point) else { return false }
        var inside = false
        for poly in polylines where poly.count >= 3 {
            var j = poly.count - 1
            for i in 0..<poly.count {
                let a = poly[i], b = poly[j]
                if (a.y > point.y) != (b.y > point.y),
                   point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x {
                    inside.toggle()
                }
                j = i
            }
        }
        return inside
    }
}

/// Export formats. PNG is rendered at `scale` output pixels per image pixel.
public enum VzExportFormat: Sendable, Hashable {
    case svg, pdf
    case png(scale: Double)
}

/// A progress event from `Vectorizer.runWithProgressStream()`.
public struct VzProgress: Sendable, Equatable {
    public var stage: VzStage
    /// Completed fraction of `stage`, 0...1.
    public var fraction: Float

    public init(stage: VzStage, fraction: Float) {
        self.stage = stage
        self.fraction = fraction
    }
}

/// An engine error: the `vz_last_error()` text plus the C status code.
/// Cancellation is reported as `CancellationError`, not as `VzError`.
public struct VzError: Error, Sendable, CustomStringConvertible {
    public var message: String
    /// The `VZStatus` raw value (`VZ_STATUS_*`); 0 when not from the engine.
    public var code: Int32

    public init(message: String, code: Int32 = 0) {
        self.message = message
        self.code = code
    }

    public var description: String { message }

    /// The status was `VZ_STATUS_NOT_READY` (e.g. export before a completed run).
    public var isNotReady: Bool { code == Int32(VZ_STATUS_NOT_READY.rawValue) }
}

/// Throw for a non-OK status. Must be called on the thread that made the C call, before any
/// other call into the library (the message is thread-local).
func check(_ status: VZStatus) throws {
    if status == VZ_STATUS_OK { return }
    if status == VZ_STATUS_CANCELLED { throw CancellationError() }
    let message = String(cString: vz_last_error())
    throw VzError(message: message.isEmpty ? "vectorizer error \(status.rawValue)" : message, code: Int32(status.rawValue))
}
