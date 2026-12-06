import CoreGraphics
import Foundation
import Testing
@testable import VectorizerMacCore

/// End-to-end tests on the real engine: open sailboat.png, Fully
/// Automatic, export SVG == CLI output, mark a shape as background, export again.
/// Skipped when the app is built without VectorizerKit or the CLI is not built
/// (`cargo build --release -p vectorizer-cli`).
@MainActor
@Suite struct KitEndToEndTests {
    nonisolated static let repo = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    nonisolated static let sailboat = repo.appendingPathComponent("tests/fixtures/sailboat.png")
    nonisolated static let cli = repo.appendingPathComponent("target/release/vectorizer")

    nonisolated static var enabled: Bool {
        Engines.kitAvailable && FileManager.default.isExecutableFile(atPath: cli.path)
            && FileManager.default.fileExists(atPath: sailboat.path)
    }

    /// Very High (crisp) through the app's engine is byte-identical to the CLI's
    /// `--quality very-high`, and has more shapes than High.
    @Test(.enabled(if: enabled), .timeLimit(.minutes(5)))
    func veryHighMatchesCLIAndAddsShapes() async throws {
        let image = Self.repo.appendingPathComponent("tests/fixtures/mug_small.png")
        func export(_ quality: Quality) async throws -> Data {
            let engine = try await Engines.defaultFactory(try Data(contentsOf: image), "png")
            _ = try await engine.apply(EngineSettings(imageType: .crisp, quality: quality, colorMode: .flexible))
            try await engine.run { _, _ in }
            return try await engine.export(.svg)
        }
        let veryHigh = try await export(.veryHigh)
        let high = try await export(.high)
        #expect(pathCount(String(decoding: veryHigh, as: UTF8.self)) > pathCount(String(decoding: high, as: UTF8.self)))

        let out = FileManager.default.temporaryDirectory.appendingPathComponent("t14-vh-\(UUID().uuidString).svg")
        let p = Process()
        p.executableURL = Self.cli
        p.arguments = ["convert", image.path, "-o", out.path, "--type", "crisp", "--quality", "very-high", "--flexible"]
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try p.run()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
        #expect(veryHigh == (try Data(contentsOf: out)), "app SVG differs from `vectorizer convert --quality very-high`")
    }

    /// A batch on the real engine, two images at once, is byte-identical to `vectorizer batch`.
    @Test(.enabled(if: enabled), .timeLimit(.minutes(5)))
    func batchMatchesCLIBatch() async throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("t14-batch-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        for name in ["sailboat.png", "mug_small.png"] {
            try fm.copyItem(at: Self.repo.appendingPathComponent("tests/fixtures/\(name)"), to: dir.appendingPathComponent(name))
        }
        let settings = EngineSettings(imageType: .blended, quality: .medium, colorMode: .fixed(6))

        let batch = BatchProcessor(engineFactory: Engines.defaultFactory)
        batch.add([dir])
        batch.settings = settings
        batch.start()
        await batch.settle()
        #expect(batch.failedCount == 0)
        try #require(batch.doneCount == 2)

        let cliOut = dir.appendingPathComponent("cli", isDirectory: true)
        let p = Process()
        p.executableURL = Self.cli
        p.arguments = ["batch", dir.path, "--out", cliOut.path] + settings.cliArguments
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try p.run()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
        for name in ["sailboat.svg", "mug_small.svg"] {
            let app = try Data(contentsOf: dir.appendingPathComponent("Vectorized/\(name)"))
            let cli = try Data(contentsOf: cliOut.appendingPathComponent(name))
            #expect(app == cli, "\(name): batch output differs from `vectorizer batch`")
        }
    }

    @Test(.enabled(if: enabled), .timeLimit(.minutes(5)))
    func sailboatAutomaticMatchesCLI() async throws {
        let doc = VectorizerDocument(engineFactory: Engines.defaultFactory)
        await doc.open(Self.sailboat)
        #expect(doc.errorMessage == nil)
        #expect(doc.engineName == "VectorizerKit")
        doc.chooseAutomatic()
        await doc.settle()
        #expect(doc.errorMessage == nil)
        try #require(doc.hasResult)
        let engine = try #require(doc.engine)
        let appSVG = try await engine.export(.svg)

        let out = FileManager.default.temporaryDirectory.appendingPathComponent("t14-cli-\(UUID().uuidString).svg")
        let p = Process()
        p.executableURL = Self.cli
        p.arguments = ["convert", Self.sailboat.path, "-o", out.path] + (doc.appliedSettings?.cliArguments ?? [])
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try p.run()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
        let cliSVG = try Data(contentsOf: out)
        #expect(appSVG == cliSVG, "app SVG differs from `vectorizer convert` output")

        // Mark the largest visible exported shape as background.
        let target = try #require(doc.regions.filter { $0.color.w > 10 }
            .max { $0.bounds.width * $0.bounds.height < $1.bounds.width * $1.bounds.height })
        doc.toggleBackground(region: target.id)
        await doc.settle()
        #expect(doc.hiddenCount == 1)
        let hiddenSVG = try #require(String(data: try await engine.export(.svg), encoding: .utf8))
        let cliText = try #require(String(data: cliSVG, encoding: .utf8))
        #expect(pathCount(hiddenSVG) < pathCount(cliText))
        // Every remaining path appears verbatim in the CLI output.
        let cliPaths = Set(paths(cliText))
        #expect(paths(hiddenSVG).allSatisfy(cliPaths.contains))
    }

    @Test(.enabled(if: enabled), .timeLimit(.minutes(2)))
    func sailboatCancelReturnsToWizard() async throws {
        let doc = VectorizerDocument(engineFactory: Engines.defaultFactory)
        await doc.open(Self.sailboat)
        // Basic + blended/high: the anti-aliased path is the slowest, so the run is long enough.
        doc.chooseBasic()
        doc.chooseImageType(.blended)
        doc.chooseQuality(.high)
        doc.chooseColorMode(.flexible)
        try await Task.sleep(for: .milliseconds(150))
        try #require(doc.activity.isBusy, "run finished before it could be cancelled")
        let start = ContinuousClock.now
        doc.cancel()
        await doc.settle()
        print("cancel latency: \(ContinuousClock.now - start)")
        #expect(doc.errorMessage == nil)
        #expect(!doc.activity.isBusy)
        #expect(!doc.hasResult)
        #expect(doc.page == .colorMode)
        #expect(doc.statusMessage == "Vectorization cancelled.")
    }

    #if VECTORIZERKIT_PALETTES
    /// Palette Selection on the real engine: suggestions k = 2...12, edit one swatch, convert;
    /// the SVG must equal `vectorizer convert --palette <same colours>`.
    @Test(.enabled(if: enabled), .timeLimit(.minutes(5)))
    func sailboatCustomPaletteMatchesCLI() async throws {
        let doc = VectorizerDocument(engineFactory: Engines.defaultFactory)
        await doc.open(Self.sailboat)
        doc.chooseBasic()
        await doc.settle()
        doc.chooseImageType(.blended)
        doc.chooseQuality(.high)
        doc.chooseColorMode(.fixed)
        await doc.settle()
        #expect(doc.errorMessage == nil)
        let palette = try #require(doc.palette)
        #expect(palette.suggestions.firstK == 2)
        #expect(palette.suggestions.ks?.upperBound == 12)
        print("recommendedK \(palette.suggestions.recommendedK.map(String.init) ?? "nil"), bestScoreK \(palette.suggestions.bestScoreK), chosen \(palette.chosenK ?? -1)")
        doc.addAdditionalPalette()
        await doc.settle()
        #expect(doc.palette?.suggestions.ks?.upperBound == 13)
        let opaque = try #require(doc.palette?.custom.firstIndex { $0.w == 255 })
        doc.selectSwatch(opaque)
        doc.setSelectedColor([200, 30, 40, 255])
        doc.paletteCompare = true
        await doc.settle()
        #expect(doc.comparePreview != nil)
        let colors = try #require(doc.palette?.custom)
        doc.confirmPalette()
        await doc.settle()
        #expect(doc.errorMessage == nil)
        #expect(doc.appliedSettings?.colorMode == .custom(colors))
        let appSVG = try await #require(doc.engine).export(.svg)

        let out = FileManager.default.temporaryDirectory.appendingPathComponent("t14-cli-pal-\(UUID().uuidString).svg")
        let args = ["convert", Self.sailboat.path, "-o", out.path] + (doc.appliedSettings?.cliArguments ?? [])
        print("CLI: vectorizer \(args.dropFirst(4).joined(separator: " "))")
        let p = Process()
        p.executableURL = Self.cli
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try p.run()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
        #expect(appSVG == (try Data(contentsOf: out)), "custom-palette SVG differs from `vectorizer convert --palette`")
    }
    #endif

    private func paths(_ svg: String) -> [String] {
        svg.components(separatedBy: "\n").filter { $0.hasPrefix("<path") }
    }
}

