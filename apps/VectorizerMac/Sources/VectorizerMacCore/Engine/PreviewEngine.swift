import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Stub engine: canned regions laid over the image's size. Used by SwiftUI previews, by
/// tests, and as the app's engine when VectorizerKit is not linked (or with
/// `VECTORIZER_PREVIEW_ENGINE=1`). Simulates progress and honours cancellation.
public actor PreviewEngine: EngineClient {
    public nonisolated let name = "Preview engine"
    public nonisolated let imageSize: CGSize
    private var settings = EngineSettings.automatic
    private var stale: Set<PipelineStage> = Set(PipelineStage.allCases)
    private var hasResult = false
    private var shapes: [Region]
    private let stepDelay: Duration

    public init(imageSize: CGSize = CGSize(width: 640, height: 480), stepDelay: Duration = .milliseconds(25)) {
        self.imageSize = imageSize
        self.stepDelay = stepDelay
        shapes = Self.cannedRegions(in: imageSize)
    }

    /// Reads only the pixel size of the image (so drops of real files look plausible).
    public static func make(imageData: Data, fileExtension: String) async throws -> PreviewEngine {
        guard let src = CGImageSourceCreateWithData(imageData as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else { throw EngineError("The file could not be read as an image (.\(fileExtension)).") }
        return PreviewEngine(imageSize: CGSize(width: w, height: h))
    }

    public func classify() async throws -> Recommendation {
        try await Task.sleep(for: stepDelay)
        return Recommendation(imageType: .blended, quality: .high, colorMode: .flexible)
    }

    public func apply(_ s: EngineSettings) async throws -> [PipelineStage] {
        if case .fixed(let n) = s.colorMode, !ColorMode.fixedCountRange.contains(n) {
            throw EngineError("Palette size \(n) is outside 2...24.")
        }
        if case .custom(let colors) = s.colorMode, !(1...24).contains(colors.count) {
            throw EngineError("A custom palette needs 1...24 colours, got \(colors.count).")
        }
        var changed: [PipelineStage] = []
        if s.imageType != settings.imageType || s.quality != settings.quality || s.colorMode != settings.colorMode || s.seed != settings.seed {
            changed = [.palette, .segment, .trace, .smooth, .fit]
        }
        settings = s
        stale.formUnion(changed)
        if !changed.isEmpty {
            shapes = Self.cannedRegions(in: imageSize)
            if case .custom(let palette) = s.colorMode {
                for i in shapes.indices { shapes[i].color = Self.nearest(shapes[i].color, in: palette) }
            }
        }
        return PipelineStage.allCases.filter { stale.contains($0) }
    }

    public func run(progress: @escaping @Sendable (PipelineStage, Float) -> Void) async throws {
        for stage in PipelineStage.allCases where stale.contains(stage) && stage != .export {
            for step in 0...4 {
                try Task.checkCancellation()
                progress(stage, Float(step) / 4)
                try await Task.sleep(for: stepDelay)
            }
            stale.remove(stage)
            if stage.invalidatesRegions {
                for i in shapes.indices { shapes[i].isHidden = false }
            }
        }
        stale.remove(.export)
        hasResult = true
    }

    public func regions() -> [Region] { hasResult ? shapes : [] }

    public func setRegionHidden(_ id: Int32, _ hidden: Bool) throws {
        guard let i = shapes.firstIndex(where: { $0.id == id }) else {
            throw EngineError("region \(id) does not exist (\(shapes.count) regions)")
        }
        shapes[i].isHidden = hidden
    }

    public func segmentationPreview() -> CGImage? {
        guard hasResult else { return nil }
        return try? render(scale: 1, segmentation: true)
    }

    public func renderedPreview(scale: Double) throws -> CGImage {
        guard hasResult else { throw EngineError("nothing to export: run the pipeline first") }
        return try render(scale: scale, segmentation: false)
    }

    public func export(_ format: ExportFormat) throws -> Data {
        guard hasResult else { throw EngineError("nothing to export: run the pipeline first") }
        switch format {
        case .svg: return Data(svg().utf8)
        case .pdf: return try pdf()
        case .png(let scale):
            guard scale > 0, scale <= 16 else { throw EngineError("PNG scale must be in (0, 16].") }
            let image = try render(scale: scale, segmentation: false)
            let out = NSMutableData()
            guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
                throw EngineError("PNG encoder unavailable")
            }
            CGImageDestinationAddImage(dest, image, nil)
            guard CGImageDestinationFinalize(dest) else { throw EngineError("PNG encoding failed") }
            return out as Data
        }
    }

    // MARK: Palettes

    /// Fake palette finder: k = 2...upTo built from the canned colours plus generated ones.
    public func paletteCandidates(upTo: Int, progress: @escaping @Sendable (Float) -> Void) async throws -> PaletteCandidates {
        let top = min(max(upTo, 2), PaletteSelection.maxColors)
        let base = Self.cannedRegions(in: imageSize).map(\.color)
        var rows: [PaletteCandidate] = []
        for k in 2...top {
            try Task.checkCancellation()
            progress(Float(k - 1) / Float(top - 1))
            var colors = Array(base.prefix(k))
            while colors.count < k {
                let i = UInt32(colors.count) &* 2_654_435_761
                colors.append([UInt8(truncatingIfNeeded: i >> 24), UInt8(truncatingIfNeeded: i >> 16), UInt8(truncatingIfNeeded: i >> 8), 255])
            }
            let distortion = 1000 / Double(k * k)
            rows.append(PaletteCandidate(colors: colors, score: k == base.count ? 1 : 0.5 / Double(abs(k - base.count) + 1), distortion: distortion))
        }
        try await Task.sleep(for: stepDelay)
        return PaletteCandidates(firstK: 2, candidates: rows, recommendedK: 4, bestScoreK: base.count)
    }

    public func nearestColorPreview(palette: [SIMD4<UInt8>]) throws -> CGImage {
        guard !palette.isEmpty else { throw EngineError("empty palette") }
        let saved = shapes
        defer { shapes = saved }
        for i in shapes.indices {
            shapes[i].color = Self.nearest(shapes[i].color, in: palette)
            shapes[i].isHidden = false
        }
        return try render(scale: 1, segmentation: false)
    }

    static func nearest(_ c: SIMD4<UInt8>, in palette: [SIMD4<UInt8>]) -> SIMD4<UInt8> {
        palette.min { d($0, c) < d($1, c) }!
    }

    private static func d(_ a: SIMD4<UInt8>, _ b: SIMD4<UInt8>) -> Int {
        let x = SIMD4<Int>(truncatingIfNeeded: a) &- SIMD4<Int>(truncatingIfNeeded: b)
        return (x &* x).wrappedSum()
    }

    // MARK: Canned content

    static func cannedRegions(in size: CGSize) -> [Region] {
        let w = size.width, h = size.height
        func ellipse(_ r: CGRect, _ n: Int = 48) -> [CGPoint] {
            (0..<n).map { i in
                let a = Double(i) / Double(n) * 2 * .pi
                return CGPoint(x: r.midX + r.width / 2 * cos(a), y: r.midY + r.height / 2 * sin(a))
            }
        }
        func rect(_ r: CGRect) -> [CGPoint] {
            [CGPoint(x: r.minX, y: r.minY), CGPoint(x: r.maxX, y: r.minY), CGPoint(x: r.maxX, y: r.maxY), CGPoint(x: r.minX, y: r.maxY)]
        }
        let full = CGRect(origin: .zero, size: size)
        let disc = CGRect(x: w * 0.12, y: h * 0.18, width: w * 0.34, height: w * 0.34)
        let box = CGRect(x: w * 0.55, y: h * 0.2, width: w * 0.32, height: h * 0.3)
        let tri = [CGPoint(x: w * 0.5, y: h * 0.62), CGPoint(x: w * 0.82, y: h * 0.92), CGPoint(x: w * 0.18, y: h * 0.92)]
        let inner = disc.insetBy(dx: disc.width * 0.3, dy: disc.height * 0.3)
        func bounds(_ pts: [CGPoint]) -> CGRect {
            let xs = pts.map(\.x), ys = pts.map(\.y)
            return CGRect(x: xs.min()!, y: ys.min()!, width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        }
        let discRing = [ellipse(disc), ellipse(inner)]
        return [
            Region(id: 0, color: [250, 248, 240, 255], bounds: full,
                   polylines: [rect(full), ellipse(disc), rect(box), tri], isHidden: false),
            Region(id: 1, color: [214, 64, 52, 255], bounds: disc, polylines: discRing, isHidden: false),
            Region(id: 2, color: [245, 190, 40, 255], bounds: inner, polylines: [ellipse(inner)], isHidden: false),
            Region(id: 3, color: [40, 110, 200, 255], bounds: box, polylines: [rect(box)], isHidden: false),
            Region(id: 4, color: [30, 30, 36, 255], bounds: bounds(tri), polylines: [tri], isHidden: false),
        ]
    }

    private func path(_ r: Region, scale: Double = 1) -> CGPath {
        let p = CGMutablePath()
        for line in r.polylines where line.count > 2 {
            p.addLines(between: line.map { CGPoint(x: $0.x * scale, y: $0.y * scale) })
            p.closeSubpath()
        }
        return p
    }

    private func render(scale: Double, segmentation: Bool) throws -> CGImage {
        let pw = max(1, Int((imageSize.width * scale).rounded())), ph = max(1, Int((imageSize.height * scale).rounded()))
        guard let ctx = CGContext(data: nil, width: pw, height: ph, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw EngineError("could not allocate a \(pw)×\(ph) bitmap") }
        // Image coordinates are y-down.
        ctx.translateBy(x: 0, y: CGFloat(ph))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setShouldAntialias(!segmentation)
        for r in shapes where segmentation || !r.isHidden {
            let c = segmentation ? Self.segmentationColor(r.id) : r.color
            ctx.setFillColor(red: CGFloat(c.x) / 255, green: CGFloat(c.y) / 255, blue: CGFloat(c.z) / 255, alpha: CGFloat(c.w) / 255)
            ctx.addPath(path(r, scale: scale))
            ctx.fillPath(using: .evenOdd)
        }
        guard let image = ctx.makeImage() else { throw EngineError("rendering failed") }
        return image
    }

    private static func segmentationColor(_ id: Int32) -> SIMD4<UInt8> {
        let h = UInt32(bitPattern: id) &* 2_654_435_761
        return [UInt8(truncatingIfNeeded: h >> 16), UInt8(truncatingIfNeeded: h >> 8), UInt8(truncatingIfNeeded: h), 255]
    }

    private func svg() -> String {
        var s = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        s += "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"\(Int(imageSize.width))\" height=\"\(Int(imageSize.height))\" viewBox=\"0 0 \(Int(imageSize.width)) \(Int(imageSize.height))\">\n"
        for r in shapes where !r.isHidden {
            let d = r.polylines.map { line in
                "M" + line.map { String(format: "%.2f %.2f", $0.x, $0.y) }.joined(separator: " L") + " Z"
            }.joined(separator: " ")
            s += String(format: "<path fill=\"#%02x%02x%02x\" fill-rule=\"evenodd\" d=\"", r.color.x, r.color.y, r.color.z) + d + "\"/>\n"
        }
        return s + "</svg>\n"
    }

    private func pdf() throws -> Data {
        let out = NSMutableData()
        var box = CGRect(origin: .zero, size: imageSize)
        guard let consumer = CGDataConsumer(data: out), let ctx = CGContext(consumer: consumer, mediaBox: &box, nil) else {
            throw EngineError("PDF context unavailable")
        }
        ctx.beginPDFPage(nil)
        ctx.translateBy(x: 0, y: imageSize.height)
        ctx.scaleBy(x: 1, y: -1)
        for r in shapes where !r.isHidden {
            ctx.setFillColor(red: CGFloat(r.color.x) / 255, green: CGFloat(r.color.y) / 255, blue: CGFloat(r.color.z) / 255, alpha: 1)
            ctx.addPath(path(r))
            ctx.fillPath(using: .evenOdd)
        }
        ctx.endPDFPage()
        ctx.closePDF()
        return out as Data
    }
}
