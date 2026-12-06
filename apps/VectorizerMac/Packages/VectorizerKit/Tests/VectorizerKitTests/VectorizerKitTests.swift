import CoreGraphics
import Foundation
import os
import Testing
@testable import VectorizerKit

/// `<repo>/` from `<repo>/apps/VectorizerMac/Packages/VectorizerKit/Tests/VectorizerKitTests/<file>`.
private let repoRoot: URL = {
    var url = URL(fileURLWithPath: #filePath)
    for _ in 0..<7 { url.deleteLastPathComponent() }
    return url
}()

private let sailboatURL = repoRoot.appendingPathComponent("tests/fixtures/sailboat.png")

private func pathCount(_ svg: String) -> Int {
    svg.components(separatedBy: "<path").count - 1
}

/// Runs `vectorizer convert` (built by Scripts/build-rust.sh) and returns the SVG.
private func cliSVG(_ args: [String]) throws -> String {
    let candidates = ["target/release/vectorizer", "target/debug/vectorizer"].map { repoRoot.appendingPathComponent($0) }
    guard let exe = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0.path) }) else {
        throw VzError(message: "vectorizer CLI not found; run Scripts/build-rust.sh")
    }
    let out = FileManager.default.temporaryDirectory.appendingPathComponent("vzkit-\(UUID().uuidString).svg")
    defer { try? FileManager.default.removeItem(at: out) }
    let p = Process()
    p.executableURL = exe
    p.arguments = ["convert", sailboatURL.path, "-o", out.path] + args
    p.standardOutput = FileHandle.nullDevice
    try p.run()
    p.waitUntilExit()
    #expect(p.terminationStatus == 0)
    return try String(contentsOf: out, encoding: .utf8)
}

@Test func sailboatToSVGMatchesCLI() async throws {
    let v = try Vectorizer(imageData: try Data(contentsOf: sailboatURL), fileExtension: "png")
    let size = await v.imageSize
    #expect(size.width > 0 && size.height > 0)
    #expect(await v.settings == .automatic)

    let settings = VzSettings(imageType: .blended, quality: .high, palette: .fixedCount(4))
    let stale = try await v.setSettings(settings)
    #expect(stale.contains(.segment) && stale.contains(.fit))
    #expect(await v.settings == settings)

    let rec = try await v.classify()
    #expect([VzImageType.photo, .blended, .crisp].contains(rec.imageType))

    // Export before the run is a "not ready" error.
    await #expect(throws: VzError.self) { try await v.export(.svg) }

    let stages = OSAllocatedUnfairLock<Set<VzStage>>(initialState: [])
    try await v.run { stage, fraction in
        precondition((0...1).contains(fraction))
        stages.withLock { _ = $0.insert(stage) }
    }
    #expect(stages.withLock { $0.isSuperset(of: [.segment, .trace, .smooth, .fit]) })
    #expect(try await v.staleStages().isEmpty)

    let svg = String(decoding: try await v.export(.svg), as: UTF8.self)
    let cli = try cliSVG(["--type", "blended", "--quality", "high", "--colors", "4"])
    #expect(pathCount(svg) > 0)
    #expect(pathCount(svg) == pathCount(cli))
    #expect(svg == cli)

    let pdf = try await v.export(.pdf)
    #expect(pdf.starts(with: Array("%PDF".utf8)))
    let png = try await v.export(.png(scale: 2))
    #expect(png.starts(with: [0x89, 0x50, 0x4E, 0x47]))

    let preview = try await v.renderedPreview(scale: 1)
    #expect(preview.width == Int(size.width))
    let seg = await v.segmentationPreview()
    #expect(seg?.width == Int(size.width) && seg?.height == Int(size.height))

    // Regions: pick a visible one by hit testing its own outline, hide it, export again.
    let regions = await v.regions()
    #expect(!regions.isEmpty)
    let visible = try #require(regions.first { $0.color[3] > 10 && !$0.polylines.isEmpty && $0.pixelCount > 50 })
    #expect(visible.bounds.width > 0 && visible.bounds.height > 0)
    #expect(!visible.contains(CGPoint(x: -10, y: -10)))
    try await v.setRegionHidden(visible.id, true)
    #expect(await v.regions().first { $0.id == visible.id }?.isHidden == true)
    let hiddenSVG = String(decoding: try await v.export(.svg), as: UTF8.self)
    #expect(pathCount(hiddenSVG) == pathCount(svg) - 1)
    try await v.setRegionHidden(visible.id, false)
    await #expect(throws: VzError.self) { try await v.setRegionHidden(Int32(regions.count), true) }
}

@Test func cancellationStopsTheRunAndResumes() async throws {
    let v = try Vectorizer(imageData: try Data(contentsOf: sailboatURL), fileExtension: "png")
    try await v.setSettings(VzSettings(imageType: .blended, quality: .high, palette: .fixedCount(4)))

    // Cancel the awaiting Task as soon as the first segmentation progress arrives.
    let (started, startedCont) = AsyncStream<Void>.makeStream()
    let task = Task {
        try await v.run { stage, _ in
            if stage == .segment { startedCont.yield() }
        }
    }
    for await _ in started { break }
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }

    // A cancelled Task never starts the engine.
    let preCancelled = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        try await v.run()
    }
    await #expect(throws: CancellationError.self) { try await preCancelled.value }

    // Completed stages stay cached; the next run resumes and finishes.
    let stale = try await v.staleStages()
    #expect(!stale.contains(.preprocess))
    var events = 0
    for try await _ in v.runWithProgressStream() { events += 1 }
    #expect(events > 0)
    #expect(try await v.staleStages().isEmpty)
    #expect(pathCount(String(decoding: try await v.export(.svg), as: UTF8.self)) > 0)
}

@Test func badImageThrowsVzError() {
    #expect(throws: VzError.self) { try Vectorizer(imageData: Data("not an image".utf8), fileExtension: "png") }
    #expect(throws: VzError.self) { try Vectorizer(imageData: Data(), fileExtension: "png") }
}

@Test func invalidSettingsAreRejected() async throws {
    let v = try Vectorizer(imageData: try Data(contentsOf: sailboatURL), fileExtension: ".png")
    await #expect(throws: VzError.self) { try await v.setSettings(VzSettings(palette: .fixedCount(99))) }
    #expect(await v.settings == .automatic)
    #expect(await v.regions().isEmpty)
    #expect(await v.segmentationPreview() == nil)
}

// MARK: - Palette Selection page

private let referenceFills: [SIMD4<UInt8>] = [
    SIMD4(0x00, 0x00, 0x00, 255), SIMD4(0x4F, 0x86, 0xB5, 255), SIMD4(0xFD, 0xF3, 0xC4, 255), SIMD4(0xCF, 0xE6, 0xF2, 255),
]

@Test func paletteCandidatesAndExtension() async throws {
    let v = try Vectorizer(imageData: try Data(contentsOf: sailboatURL), fileExtension: "png")
    try await v.setSettings(VzSettings(imageType: .blended, quality: .high, palette: .fixedCount(4)))
    let progressCalls = OSAllocatedUnfairLock(initialState: 0)
    let c12 = try await v.paletteCandidates { _, _ in progressCalls.withLock { $0 += 1 } }
    #expect(progressCalls.withLock { $0 } > 0)
    #expect(c12.firstK == 2)
    #expect(c12.candidates.count == 11)
    #expect(c12.candidates.enumerated().allSatisfy { $0.element.colors.count == $0.offset + 2 })
    #expect((2...12).contains(c12.bestScoreK))
    if let rk = c12.recommendedK { #expect((2...12).contains(rk)) }
    // sailboat's transparent background is a palette entry with alpha 0.
    #expect(c12.candidates.contains { $0.colors.contains { $0[3] == 0 } })

    let c14 = try await v.paletteCandidates(upTo: 14)
    #expect(c14.candidates.count == 13)
    #expect(Array(c14.candidates.prefix(11)) == c12.candidates)
    #expect(c14.candidate(k: 14)?.colors.count == 14)
    // The extension leaves the palette stage fresh.
    #expect(!(try await v.staleStages()).contains(.palette))

    // Compare: only palette colours in the preview.
    let pal = try #require(c12.candidate(k: 4)).colors
    let preview = try await v.nearestColorPreview(palette: pal)
    #expect(preview.width == Int(await v.imageSize.width))
    let bytes = try #require(preview.dataProvider?.data as Data?)
    let allowed = Set(pal.map { [$0[0], $0[1], $0[2], $0[3]] })
    #expect(stride(from: 0, to: bytes.count, by: 4).allSatisfy { allowed.contains(Array(bytes[$0 ..< $0 + 4])) })
    await #expect(throws: VzError.self) { try await v.nearestColorPreview(palette: []) }
}

@Test func customPaletteMatchesFourColours() async throws {
    let v = try Vectorizer(imageData: try Data(contentsOf: sailboatURL), fileExtension: "png")
    let s = VzSettings(imageType: .blended, quality: .high, palette: .custom(referenceFills))
    let stale = try await v.setSettings(s)
    #expect(!stale.contains(.palette))
    #expect(await v.settings == s)
    try await v.run()
    let svg = String(decoding: try await v.export(.svg), as: UTF8.self)
    #expect(pathCount(svg) == 14)
    #expect(pathCount(svg) == pathCount(try cliSVG(["--type", "blended", "--quality", "high", "--colors", "4"])))
    await #expect(throws: VzError.self) { try await v.setSettings(VzSettings(palette: .custom([]))) }
    #expect(await v.settings == s)
}
