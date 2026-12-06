/// State of the Palette Selection page:
/// "Suggested Palettes" rows from the engine, the chosen row, and the editable "Custom
/// Palette" that is actually used for the conversion.
public struct PaletteSelection: Sendable, Equatable {
    public enum Marker: Sendable { case recommended, bestScore }

    public static let maxColors = 24
    public static let initialMaxK = 12

    public private(set) var suggestions: PaletteCandidates
    /// Whether the classifier recommended a flexible palette (then the best-score row gets
    /// the single arrow).
    public var recommendationIsFlexible: Bool
    /// The highlighted suggested row; its colours are what Revert restores.
    public private(set) var chosenK: Int?
    /// The Custom Palette box.
    public private(set) var custom: [SIMD4<UInt8>] = []
    public private(set) var selectedSwatch: Int?
    /// Eyedropper running average (ctrl-click): sum and count of the sampled colours.
    private var sampleSum = SIMD4<Int>(repeating: 0)
    private var sampleCount = 0

    public init(suggestions: PaletteCandidates, recommendationIsFlexible: Bool, preferredK: Int?) {
        self.suggestions = suggestions
        self.recommendationIsFlexible = recommendationIsFlexible
        let ks = suggestions.ks
        let start = [suggestions.recommendedK, preferredK, suggestions.bestScoreK]
            .compactMap { $0 }.first { ks?.contains($0) == true }
        if let start { select(k: start) }
    }

    // MARK: Suggested Palettes

    /// Double arrow on the recommended palette; single arrow on the best-scoring one when
    /// the recommendation is a flexible palette (or there is no fixed recommendation).
    public func marker(for k: Int) -> Marker? {
        if let r = suggestions.recommendedK, k == r { return .recommended }
        if (recommendationIsFlexible || suggestions.recommendedK == nil) && k == suggestions.bestScoreK { return .bestScore }
        return nil
    }

    /// Single click: copy the row into the Custom Palette.
    public mutating func select(k: Int) {
        guard let c = suggestions.candidate(k: k) else { return }
        chosenK = k
        custom = c.colors
        selectedSwatch = nil
        resetSamples()
    }

    public var nextK: Int? {
        guard let last = suggestions.ks?.upperBound, last < Self.maxColors else { return nil }
        return last + 1
    }

    /// "Add Additional Palette": the engine returned a longer list (same rows plus more).
    public mutating func extend(with longer: PaletteCandidates) {
        suggestions = longer
    }

    // MARK: Custom Palette

    /// The custom palette differs from the chosen row (Revert enabled).
    public var isCustomized: Bool {
        guard let k = chosenK, let c = suggestions.candidate(k: k) else { return !custom.isEmpty }
        return c.colors != custom
    }

    public mutating func revert() {
        if let k = chosenK { select(k: k) }
    }

    public mutating func selectSwatch(_ i: Int?) {
        selectedSwatch = i.flatMap { custom.indices.contains($0) ? $0 : nil }
        resetSamples()
    }

    public var canAddColor: Bool { custom.count < Self.maxColors }
    public var canDelete: Bool { selectedSwatch != nil && custom.count > 1 }
    public var hasTransparent: Bool { custom.contains { $0.w == 0 } }

    /// "+": appends a colour (a copy of the selected one, else mid grey) and selects it.
    public mutating func addColor(_ color: SIMD4<UInt8>? = nil) {
        guard canAddColor else { return }
        custom.append(color ?? selectedSwatch.map { custom[$0] } ?? [128, 128, 128, 255])
        selectedSwatch = custom.count - 1
        resetSamples()
    }

    /// The checkerboard swatch: adds the transparent colour (alpha 0) once.
    public mutating func addTransparent() {
        guard canAddColor, !hasTransparent else { return }
        addColor([0, 0, 0, 0])
    }

    /// "×": deletes the selected colour.
    public mutating func deleteSelected() {
        guard canDelete, let i = selectedSwatch else { return }
        custom.remove(at: i)
        selectedSwatch = nil
        resetSamples()
    }

    /// Colour picker panel.
    public mutating func setSelectedColor(_ c: SIMD4<UInt8>) {
        guard let i = selectedSwatch else { return }
        custom[i] = c
    }

    /// Eyedropper. A plain click sets the selected colour to `pixel`; with `blend`
    /// (ctrl-click) it becomes the running average of all pixels clicked since the last
    /// plain click or swatch change.
    public mutating func sample(_ pixel: SIMD4<UInt8>, blend: Bool) {
        guard let i = selectedSwatch else { return }
        if !blend { resetSamples() }
        sampleSum &+= SIMD4<Int>(truncatingIfNeeded: pixel)
        sampleCount += 1
        let avg = (sampleSum &+ SIMD4(repeating: sampleCount / 2)) / SIMD4(repeating: sampleCount)
        custom[i] = SIMD4<UInt8>(truncatingIfNeeded: avg)
    }

    private mutating func resetSamples() {
        sampleSum = .zero
        sampleCount = 0
    }
}
