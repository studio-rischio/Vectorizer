import Foundation

/// The wizard's "Image Type" page (category codes 0/1/2), mirrors `VzImageType`.
public enum ImageType: String, Sendable, CaseIterable, Identifiable {
    case photo, blended, crisp
    public var id: Self { self }
}

/// Input quality (artwork) / output detail (photo) — one field, mirrors `VzQuality`.
/// The app's "Detail" control is the same field. The raw value is the CLI's `--quality` value.
public enum Quality: String, Sendable, CaseIterable, Identifiable {
    /// The most detailed level.
    case veryHigh = "very-high"
    case high, medium, low
    public var id: Self { self }
}

/// The wizard's "Color Mode" page, mirrors `VzPaletteMode`.
public enum ColorMode: Sendable, Equatable, Hashable {
    /// Let the classifier choose (automatic mode).
    case auto
    case twoColors
    /// Fixed palette of `n` colours (2...24) chosen by the palette finder.
    case fixed(Int)
    /// The user's palette from the Palette Selection page (1...24 colours, straight RGBA).
    case custom([SIMD4<UInt8>])
    case flexible

    public static let fixedCountRange = 2...24

    /// The colour-mode page button this choice belongs to.
    public var kind: ColorModeKind? {
        switch self {
        case .auto: nil
        case .twoColors: .twoColors
        case .fixed, .custom: .fixed
        case .flexible: .flexible
        }
    }
}

public enum ColorModeKind: String, Sendable, CaseIterable, Identifiable {
    case twoColors, fixed, flexible
    public var id: Self { self }
}

/// Settings handed to the engine; the app-side twin of `VzSettings`.
/// `nil` image type / quality and `.auto` colour mode mean "use the classifier's choice".
public struct EngineSettings: Sendable, Equatable {
    public var imageType: ImageType?
    public var quality: Quality?
    public var colorMode: ColorMode
    public var seed: UInt64

    public init(imageType: ImageType? = nil, quality: Quality? = nil, colorMode: ColorMode = .auto, seed: UInt64 = 0) {
        self.imageType = imageType
        self.quality = quality
        self.colorMode = colorMode
        self.seed = seed
    }

    public static let automatic = EngineSettings()

    /// The equivalent `vectorizer convert` flags (for the "Settings" line on the review
    /// page).
    public var cliArguments: [String] {
        var args: [String] = []
        if let imageType { args += ["--type", imageType.rawValue] }
        if let quality { args += ["--quality", quality.rawValue] }
        switch colorMode {
        case .auto: break
        case .twoColors: args.append("--two-colors")
        case .fixed(let n): args += ["--colors", String(n)]
        case .custom(let colors): args += ["--palette", colors.map(\.hexString).joined(separator: ",")]
        case .flexible: args.append("--flexible")
        }
        if seed != 0 { args += ["--seed", String(seed)] }
        return args
    }
}

public enum WizardMode: String, Sendable {
    case automatic, basic
}

/// The user's answers on the wizard pages. `engineSettings` is the whole wizard → engine
/// mapping (KitEngine then converts field by field to `VzSettings`).
public struct WizardChoices: Sendable, Equatable {
    public var mode: WizardMode = .automatic
    public var imageType: ImageType?
    public var quality: Quality?
    public var colorModeKind: ColorModeKind?
    public var fixedColorCount: Int = 4
    /// The palette confirmed on the Palette Selection page; used in Fixed Palette mode.
    public var customPalette: [SIMD4<UInt8>]?
    /// Fully Automatic only: the Detail control on the review page pins the quality the
    /// classifier would otherwise choose. (In Basic mode Detail writes `quality` directly:
    /// it is the same field as the quality / output-detail page.)
    public var detailOverride: Quality?

    public init() {}

    public var engineSettings: EngineSettings {
        switch mode {
        case .automatic:
            // Fully Automatic: everything from the classifier, except an explicit Detail.
            return EngineSettings(imageType: nil, quality: detailOverride, colorMode: .auto)
        case .basic:
            let colorMode: ColorMode = switch colorModeKind {
            case nil: .auto
            case .twoColors: .twoColors
            case .fixed:
                if let customPalette, !customPalette.isEmpty { .custom(customPalette) }
                else { .fixed(fixedColorCount.clamped(to: ColorMode.fixedCountRange)) }
            case .flexible: .flexible
            }
            return EngineSettings(imageType: imageType, quality: quality, colorMode: colorMode)
        }
    }

    /// The Detail control's value: the explicit choice, else the classifier's.
    public func detail(recommended rec: Recommendation?) -> Quality? {
        switch mode {
        case .automatic: detailOverride ?? rec?.quality
        case .basic: quality ?? rec?.quality
        }
    }

    public mutating func setDetail(_ q: Quality) {
        switch mode {
        case .automatic: detailOverride = q
        case .basic: quality = q
        }
    }

    /// Basic wizard: preselects the recommendation when one is available. Only empty fields
    /// are filled.
    public mutating func prefill(from rec: Recommendation) {
        if imageType == nil { imageType = rec.imageType }
        if quality == nil { quality = rec.quality }
        if colorModeKind == nil, let kind = rec.colorMode.kind {
            colorModeKind = kind
            if case .fixed(let n) = rec.colorMode { fixedColorCount = n }
        }
    }
}

extension Comparable {
    func clamped(to range: ClosedRange<Self>) -> Self { min(max(self, range.lowerBound), range.upperBound) }
}

/// Wizard pages, in the order of the basic wizard.
public enum WizardPage: Sendable, Hashable {
    case wizardMode
    case imageType
    /// "Photograph Output Detail" / "(Anti-)Aliased Artwork Input Quality".
    case quality
    case colorMode
    /// "Palette Selection - Basic" (colour count only).
    case paletteSelection
    case review
}

extension SIMD4 where Scalar == UInt8 {
    /// `#rrggbb`, or `#rrggbbaa` when not opaque (the CLI's `--palette` syntax).
    public var hexString: String {
        w == 255 ? String(format: "#%02x%02x%02x", x, y, z) : String(format: "#%02x%02x%02x%02x", x, y, z, w)
    }
}
