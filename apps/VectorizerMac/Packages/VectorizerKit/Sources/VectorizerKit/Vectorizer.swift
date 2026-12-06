import CoreGraphics
import CVectorizer
import Dispatch
import Foundation

/// Owns the `VZPipeline*`. Only touched from the actor's serial queue.
private final class PipelineHandle: @unchecked Sendable {
    let ptr: OpaquePointer
    init(_ ptr: OpaquePointer) { self.ptr = ptr }
    deinit { vz_pipeline_free(ptr) }
}

/// Owns a `VZCancelToken*`; the C token is thread-safe, so this is truly Sendable.
private final class CancelHandle: @unchecked Sendable {
    let ptr: OpaquePointer
    init() { ptr = vz_cancel_token_new() }
    deinit { vz_cancel_token_free(ptr) }
    func cancel() { vz_cancel_token_cancel(ptr) }
    func reset() { vz_cancel_token_reset(ptr) }
}

/// Boxed Swift progress closure passed through the C callback's `user_data`.
private final class ProgressBox: Sendable {
    let handler: @Sendable (VzStage, Float) -> Void
    init(_ handler: @escaping @Sendable (VzStage, Float) -> Void) { self.handler = handler }
}

/// The C trampoline. May run on engine worker threads; the handler is `@Sendable`.
private let progressTrampoline: VZProgressCallback = { userData, stage, fraction in
    guard let userData, let stage = VzStage(stage) else { return true }
    Unmanaged<ProgressBox>.fromOpaque(userData).takeUnretainedValue().handler(stage, fraction)
    return true // cancellation goes through the cancel token
}

/// One image and its incremental vectorization pipeline.
///
/// The actor runs on its own serial dispatch queue, so the blocking engine calls (`classify`,
/// `run`, exports) never occupy Swift's cooperative thread pool. Stage results are cached:
/// after `setSettings(_:)` only the stale stages re-run.
///
/// Cancellation: cancelling the Task that awaits `run` or `classify` sets the engine's cancel
/// flag; the call then throws `CancellationError` at the engine's next progress check. Stages
/// completed before the cancel stay cached, so the next `run` resumes from there.
public actor Vectorizer {
    private let queue: DispatchSerialQueue
    private let pipeline: PipelineHandle
    private let cancelToken = CancelHandle()
    private let size: CGSize
    public private(set) var settings: VzSettings

    public nonisolated var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    /// Decode an image file (PNG, JPEG, GIF, BMP, TIFF, WebP). `fileExtension` (`"png"` or
    /// `".png"`) is used by the classifier, case-sensitively.
    public init(imageData: Data, fileExtension: String) throws {
        queue = DispatchSerialQueue(label: "studio.rischio.Vectorizer.pipeline", qos: .userInitiated)
        var raw: OpaquePointer?
        let status = imageData.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> VZStatus in
            // A non-NULL pointer is required even for empty data.
            let base = bytes.baseAddress?.assumingMemoryBound(to: UInt8.self) ?? UnsafePointer(bitPattern: 1)
            return fileExtension.withCString { ext in
                vz_pipeline_new_from_bytes(base, bytes.count, ext, &raw)
            }
        }
        try check(status)
        guard let raw else { throw VzError(message: "vz_pipeline_new_from_bytes returned no pipeline") }
        pipeline = PipelineHandle(raw)
        var w: UInt32 = 0, h: UInt32 = 0
        try check(vz_pipeline_image_size(raw, &w, &h))
        size = CGSize(width: Int(w), height: Int(h))
        settings = try Self.readSettings(raw)
    }

    /// The pipeline's settings, including the colours of a custom palette.
    private static func readSettings(_ p: OpaquePointer) throws -> VzSettings {
        var c = VZSettings()
        try check(vz_pipeline_get_settings(p, &c))
        var colors: [SIMD4<UInt8>] = []
        if c.palette_mode == Int32(VZ_PALETTE_MODE_CUSTOM.rawValue) {
            var count = 0
            try check(vz_pipeline_get_custom_palette(p, nil, 0, &count))
            var buf = [VZColor](repeating: VZColor(), count: count)
            try check(vz_pipeline_get_custom_palette(p, &buf, count, &count))
            colors = buf.prefix(count).map { SIMD4($0.r, $0.g, $0.b, $0.a) }
        }
        return VzSettings(c, customColors: colors)
    }

    /// Input image size in pixels.
    public var imageSize: CGSize { size }

    /// Replace the settings (nothing runs). Returns the stages the next `run` will execute.
    @discardableResult
    public func setSettings(_ s: VzSettings) throws -> [VzStage] {
        var current = VZSettings()
        try check(vz_pipeline_get_settings(pipeline.ptr, &current))
        var c = s.applied(to: current)
        var mask: UInt32 = 0
        var colors: [VZColor] = []
        if case .custom(let cs) = s.palette {
            colors = cs.map { VZColor(r: $0[0], g: $0[1], b: $0[2], a: $0[3]) }
        }
        try check(vz_pipeline_set_settings_with_colors(pipeline.ptr, &c, colors, colors.count, &mask))
        settings = s
        return VzStage.from(mask: mask)
    }

    /// Stages the next `run` would execute with the current settings.
    public func staleStages() throws -> [VzStage] {
        var mask: UInt32 = 0
        try check(vz_pipeline_stale_stages(pipeline.ptr, &mask))
        return VzStage.from(mask: mask)
    }

    /// Run (or reuse) the classifier. Honours Task cancellation.
    public func classify() async throws -> VzRecommendation {
        var rec = VZRecommendation()
        try await cancellable { token in
            vz_pipeline_classify(pipeline.ptr, nil, nil, token, &rec)
        }
        guard let type = VzImageType(cValue: rec.image_type), let quality = VzQuality(cValue: rec.quality) else {
            throw VzError(message: "the classifier returned an invalid recommendation")
        }
        return VzRecommendation(imageType: type, quality: quality,
                                palette: VzPaletteMode(cMode: rec.palette_mode, count: rec.color_count))
    }

    /// Run every stale stage through the Bézier fit. `progress` is called with each stage's
    /// completed fraction, possibly from engine worker threads. Honours Task cancellation
    /// (throws `CancellationError`).
    public func run(progress: (@Sendable (VzStage, Float) -> Void)? = nil) async throws {
        let box = progress.map(ProgressBox.init)
        try await cancellable { token in
            withExtendedLifetime(box) {
                let userData = box.map { Unmanaged.passUnretained($0).toOpaque() }
                return vz_pipeline_run(pipeline.ptr, box == nil ? nil : progressTrampoline, userData, token)
            }
        }
    }

    /// `run` as a stream of progress events. The stream finishes when the run completes and
    /// throws its error (including `CancellationError`); terminating the stream (e.g. leaving
    /// the `for try await` loop) cancels the run.
    public nonisolated func runWithProgressStream() -> AsyncThrowingStream<VzProgress, any Error> {
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(256)) { continuation in
            let task = Task {
                do {
                    try await self.run { stage, fraction in
                        continuation.yield(VzProgress(stage: stage, fraction: fraction))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Palette candidates for k = 2...`kMax` (clamped to 12...24) with the current settings'
    /// palette parameters. Runs preprocessing and the classifier if needed; the cached list is
    /// extended for a larger `kMax` ("Add Additional Palette") without changing existing
    /// candidates. Honours Task cancellation.
    public func paletteCandidates(upTo kMax: Int = 12, progress: (@Sendable (VzStage, Float) -> Void)? = nil) async throws -> VzPaletteCandidates {
        let box = progress.map(ProgressBox.init)
        // The address crosses the cancellation-handler closure as an integer (pointers are not Sendable).
        var listAddress = 0
        try await cancellable { token in
            withExtendedLifetime(box) {
                let userData = box.map { Unmanaged.passUnretained($0).toOpaque() }
                var out: UnsafeMutablePointer<VZPaletteCandidates>?
                let status = vz_pipeline_palette_candidates(pipeline.ptr, UInt32(clamping: kMax),
                                                            box == nil ? nil : progressTrampoline, userData, token, &out)
                listAddress = Int(bitPattern: out)
                return status
            }
        }
        guard let listPtr = UnsafeMutablePointer<VZPaletteCandidates>(bitPattern: listAddress) else { throw VzError(message: "vz_pipeline_palette_candidates returned no list") }
        defer { vz_palette_candidates_free(listPtr) }
        let l = listPtr.pointee
        let colors = UnsafeBufferPointer(start: l.colors, count: l.color_count)
        let candidates = UnsafeBufferPointer(start: l.candidates, count: l.candidate_count).map { c in
            VzPaletteCandidate(
                colors: colors[c.first_color ..< c.first_color + c.color_count].map { SIMD4($0.r, $0.g, $0.b, $0.a) },
                score: c.score, distortion: c.distortion)
        }
        return VzPaletteCandidates(firstK: Int(l.first_k), candidates: candidates,
                                   recommendedK: l.recommended_k == 0 ? nil : Int(l.recommended_k),
                                   bestScoreK: Int(l.best_score_k))
    }

    /// The image with every pixel replaced by its nearest colour of `palette` (the Palette
    /// Selection page's "Compare"). Runs preprocessing if needed.
    public func nearestColorPreview(palette: [SIMD4<UInt8>]) throws -> CGImage {
        let colors = palette.map { VZColor(r: $0[0], g: $0[1], b: $0[2], a: $0[3]) }
        var img: UnsafeMutablePointer<VZImage>?
        try check(vz_pipeline_nearest_color_preview(pipeline.ptr, colors, colors.count, &img))
        guard let img else { throw VzError(message: "vz_pipeline_nearest_color_preview returned no image") }
        defer { vz_image_free(img) }
        guard let cg = Self.makeCGImage(img.pointee) else {
            throw VzError(message: "could not create a CGImage from the preview pixels")
        }
        return cg
    }

    /// Regions of the current segmentation with flattened outlines (empty before a run).
    /// Outlines follow the most processed geometry that is up to date (fitted curves after a
    /// complete run).
    public func regions() -> [VzRegion] {
        var listPtr: UnsafeMutablePointer<VZRegionList>?
        guard vz_pipeline_regions(pipeline.ptr, &listPtr) == VZ_STATUS_OK, let listPtr else { return [] }
        defer { vz_region_list_free(listPtr) }
        let list = listPtr.pointee
        let regions = UnsafeBufferPointer(start: list.regions, count: list.region_count)
        let polylines = UnsafeBufferPointer(start: list.polylines, count: list.polyline_count)
        let points = UnsafeBufferPointer(start: list.points, count: list.point_count)
        return regions.map { r in
            let polys = polylines[r.first_polyline ..< r.first_polyline + r.polyline_count].map { pl in
                points[pl.first_point ..< pl.first_point + pl.point_count].map { CGPoint(x: $0.x, y: $0.y) }
            }
            return VzRegion(
                id: r.id,
                color: SIMD4(r.color.0, r.color.1, r.color.2, r.color.3),
                bounds: CGRect(x: r.bounds.x, y: r.bounds.y, width: r.bounds.width, height: r.bounds.height),
                polylines: polys,
                isHidden: r.hidden,
                pixelCount: Int(r.num_pixels)
            )
        }
    }

    /// Mark a region as background (omitted from exports and the rendered preview), or show it.
    public func setRegionHidden(_ id: Int32, _ hidden: Bool) throws {
        try check(vz_pipeline_set_region_hidden(pipeline.ptr, id, hidden))
    }

    /// The segmentation painted with each segment's colour (nil before segmentation has run).
    public func segmentationPreview() -> CGImage? {
        var img: UnsafeMutablePointer<VZImage>?
        guard vz_pipeline_segmentation_preview(pipeline.ptr, &img) == VZ_STATUS_OK, let img else { return nil }
        defer { vz_image_free(img) }
        return Self.makeCGImage(img.pointee)
    }

    /// The vector result rasterised at `scale` pixels per image pixel (the PNG export's pixels).
    public func renderedPreview(scale: Double) throws -> CGImage {
        var img: UnsafeMutablePointer<VZImage>?
        try check(vz_pipeline_render(pipeline.ptr, scale, nil, &img))
        guard let img else { throw VzError(message: "vz_pipeline_render returned no image") }
        defer { vz_image_free(img) }
        guard let cg = Self.makeCGImage(img.pointee) else {
            throw VzError(message: "could not create a CGImage from the rendered pixels")
        }
        return cg
    }

    /// Export the result as SVG / PDF / PNG file bytes. Throws `VzError` (`isNotReady`) before
    /// a run has completed.
    public func export(_ format: VzExportFormat) throws -> Data {
        let (fmt, scale): (VZExportFormat, Double) = switch format {
        case .svg: (VZ_EXPORT_FORMAT_SVG, 1)
        case .pdf: (VZ_EXPORT_FORMAT_PDF, 1)
        case .png(let s): (VZ_EXPORT_FORMAT_PNG, s)
        }
        var buf: UnsafeMutablePointer<VZBuffer>?
        try check(vz_pipeline_export(pipeline.ptr, Int32(fmt.rawValue), scale, nil, &buf))
        guard let buf else { throw VzError(message: "vz_pipeline_export returned no buffer") }
        defer { vz_buffer_free(buf) }
        return Data(bytes: buf.pointee.data, count: buf.pointee.len)
    }

    // MARK: - Private

    /// Run a blocking engine call with the cancel token wired to Task cancellation.
    private func cancellable(_ call: (OpaquePointer) -> VZStatus) async throws {
        try Task.checkCancellation()
        cancelToken.reset()
        let token = cancelToken
        // `operation` runs on this actor (isolation is inherited); `onCancel` may run on any
        // thread, concurrently, and only touches the thread-safe C token. The status is
        // checked inside the closure so `vz_last_error` is read on the calling thread.
        try await withTaskCancellationHandler {
            try check(call(token.ptr))
        } onCancel: {
            token.cancel()
        }
    }

    private static func makeCGImage(_ img: VZImage) -> CGImage? {
        guard img.width > 0, img.height > 0, let pixels = img.pixels else { return nil }
        let data = Data(bytes: pixels, count: img.len) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(
            width: Int(img.width), height: Int(img.height),
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * Int(img.width),
            space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }
}
