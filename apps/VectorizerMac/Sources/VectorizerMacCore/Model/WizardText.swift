import Foundation

/// Wizard wording.
public struct ChoiceText: Sendable {
    public var title: String
    public var detail: String
}

public enum WizardText {
    public static let wizardModeTitle = "Wizard Mode"
    public static let wizardModePrompt = "Select which wizard mode to use."
    public static let automatic = ChoiceText(
        title: "Fully Automatic",
        detail: "Auto-detects suitable settings and performs the vectorization without any further questions. Afterwards you may review the result or export it.")
    public static let basic = ChoiceText(
        title: "Basic",
        detail: "Asks a series of multiple choice questions: the image type, the image quality, and the color mode.")

    public static let imageTypeTitle = "Image Type"
    public static let imageTypePrompt = "Select the broad category of the image you have loaded. The recommended choice comes from an automatic classification."
    public static func imageType(_ t: ImageType) -> ChoiceText {
        switch t {
        case .photo:
            ChoiceText(title: "Photograph",
                       detail: "Best suited to photographs of natural scenes where precision reconstruction is not important. The simplest and fastest mode, tuned for very large images.")
        case .blended:
            ChoiceText(title: "Artwork with Blended Edges",
                       detail: "For bitmaps produced by anti-aliased rasterization of a vector original, with color blending at the boundaries between shapes. Extracts very small features; the slowest mode.")
        case .crisp:
            ChoiceText(title: "Artwork without Blended Edges",
                       detail: "For aliased bitmaps with jagged, pixel-aligned boundaries between shapes. Using this mode on an anti-aliased image leads to very bad results.")
        }
    }

    public static func qualityTitle(for t: ImageType) -> String {
        switch t {
        case .photo: "Photograph Output Detail"
        case .blended: "Anti-Aliased Artwork Input Quality"
        case .crisp: "Aliased Artwork Input Quality"
        }
    }

    public static func qualityPrompt(for t: ImageType) -> String {
        switch t {
        case .photo: "Select the level of detail you wish to see in the vectorized result. Lower detail uses fewer shapes and nodes."
        case .blended, .crisp: "Describe the quality of the input bitmap (the input, not the output). Describing it faithfully lets the program do a better job."
        }
    }

    public static func quality(_ q: Quality, for t: ImageType) -> ChoiceText {
        switch (t, q) {
        case (.crisp, .veryHigh):
            ChoiceText(title: "Very High Input Quality", detail: "Clean, noise-free artwork where the smallest shapes matter. Keeps shapes of only a few pixels and follows boundaries more closely than High, with many more shapes and nodes. Noise is kept as shapes too.")
        case (.photo, .veryHigh):
            ChoiceText(title: "Very High Output Detail", detail: "More detail than High: no noise reduction, smaller shapes are kept and curves follow them more closely. Expect a very large number of shapes, and image noise kept as shapes.")
        case (.blended, .veryHigh):
            ChoiceText(title: "Very High Input Quality", detail: "Pristine artwork where the smallest shapes matter. Merges fewer neighbouring shapes and follows boundaries more closely than High, with more shapes and nodes.")
        case (.photo, .high):
            ChoiceText(title: "High Output Detail", detail: "The most faithful to the original image. On typical photos it uses a very large number of shapes.")
        case (.photo, .medium):
            ChoiceText(title: "Medium Output Detail", detail: "Balances a small number of shapes against similarity to the original. A suitable default.")
        case (.photo, .low):
            ChoiceText(title: "Low Output Detail", detail: "The least detail, with a vaguely cartoonish feel. Useful for extracting rough shapes for further editing.")
        case (.blended, .high):
            ChoiceText(title: "High Input Quality", detail: "Crisp and clean, little noise, uniform colors. Blending at shape boundaries is no wider than a single pixel.")
        case (.blended, .medium):
            ChoiceText(title: "Medium Input Quality", detail: "Fairly clean with some noise, often JPEG artifacts. Blending no wider than two pixels. The safest default if you are uncertain.")
        case (.blended, .low):
            ChoiceText(title: "Low Input Quality", detail: "Very noisy and degraded: substantial compression artifacts, boundaries blurred more than two pixels. Typical of low quality JPEGs and scans.")
        case (.crisp, .high):
            ChoiceText(title: "High Input Quality", detail: "Little or no color noise; boundaries between shapes are accurate and free from undesired wiggles. The most common case.")
        case (.crisp, .medium):
            ChoiceText(title: "Medium Input Quality", detail: "Some modest color noise; boundaries broadly correct. Smooths out some boundary features and avoids treating noise as shapes.")
        case (.crisp, .low):
            ChoiceText(title: "Low Input Quality", detail: "Highly degraded: large color variation within shapes and wandering boundaries. Gives fewer shapes and smoother boundaries.")
        }
    }

    public static let colorModeTitle = "Color Mode"
    public static let colorModePrompt = "Select how the program estimates what color each shape is."
    public static func colorMode(_ k: ColorModeKind) -> ChoiceText {
        switch k {
        case .twoColors:
            ChoiceText(title: "Two Colors", detail: "The result contains only two colors, including any background color, chosen automatically. Black and white images are a good example.")
        case .fixed:
            ChoiceText(title: "Fixed Palette", detail: "Specify which colors may be used: choose one of the suggested palettes (2 to 24 colors) and customize it. Reduces the effects of noise and can produce stylized results.")
        case .flexible:
            ChoiceText(title: "Flexible Palette", detail: "A good default. The program detects which colors to use; typically many more than a fixed palette, discerning small differences.")
        }
    }

    public static let paletteTitle = "Palette Selection"
    public static let palettePrompt = "Select the palette of colors used to vectorize the image. Click a suggested palette to copy it into the Custom Palette, where colors can be changed, added or removed."

    public static let reviewTitle = "Review Result"
    public static let reviewPrompt = "Check the result. Click a shape to mark it as background; it is omitted on export. Click it again to restore it."
    public static let detailLabel = "Detail"

    public static let exportTitle = "Export Result"
    public static let dropPrompt = "Drop an image here"
    public static let dropDetail = "PNG, JPEG, GIF, BMP, TIFF or WebP"
}
