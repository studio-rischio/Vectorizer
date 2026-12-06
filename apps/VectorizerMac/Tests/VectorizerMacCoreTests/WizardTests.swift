import CoreGraphics
import Foundation
import Testing
@testable import VectorizerMacCore

@Suite struct WizardMappingTests {
    @Test func automaticIsAllNil() {
        let c = WizardChoices()
        #expect(c.engineSettings == EngineSettings(imageType: nil, quality: nil, colorMode: .auto))
        #expect(c.engineSettings.cliArguments.isEmpty)
    }

    @Test func automaticDetailPinsQualityOnly() {
        var c = WizardChoices()
        c.setDetail(.low)
        #expect(c.engineSettings == EngineSettings(imageType: nil, quality: .low, colorMode: .auto))
        #expect(c.engineSettings.cliArguments == ["--quality", "low"])
    }

    @Test func basicMapsEveryPage() {
        var c = WizardChoices()
        c.mode = .basic
        c.imageType = .crisp
        c.quality = .medium
        c.colorModeKind = .fixed
        c.fixedColorCount = 40
        #expect(c.engineSettings == EngineSettings(imageType: .crisp, quality: .medium, colorMode: .fixed(24)))
        #expect(c.engineSettings.cliArguments == ["--type", "crisp", "--quality", "medium", "--colors", "24"])
        c.colorModeKind = .twoColors
        #expect(c.engineSettings.colorMode == .twoColors)
        c.colorModeKind = .flexible
        c.setDetail(.high)
        #expect(c.engineSettings == EngineSettings(imageType: .crisp, quality: .high, colorMode: .flexible))
    }

    @Test func veryHighIsNamedAsTheCLINamesIt() {
        #expect(Quality.allCases == [.veryHigh, .high, .medium, .low])
        let s = EngineSettings(imageType: .crisp, quality: .veryHigh, colorMode: .flexible)
        #expect(s.cliArguments == ["--type", "crisp", "--quality", "very-high", "--flexible"])
    }

    @Test func prefillOnlyFillsEmptyFields() {
        var c = WizardChoices()
        c.mode = .basic
        c.quality = .low
        c.prefill(from: Recommendation(imageType: .blended, quality: .high, colorMode: .fixed(6)))
        #expect(c.imageType == .blended)
        #expect(c.quality == .low)
        #expect(c.colorModeKind == .fixed)
        #expect(c.fixedColorCount == 6)
    }
}

@Suite struct HistoryAndHitTests {
    @Test func undoRedo() {
        var h = BackgroundHistory()
        h.record(.init(region: 1, hidden: true))
        h.record(.init(region: 2, hidden: true))
        #expect(h.undo() == .init(region: 2, hidden: true))
        #expect(h.canRedo)
        h.record(.init(region: 3, hidden: true))
        #expect(!h.canRedo)
        #expect(h.undoStack.map(\.region) == [1, 3])
    }

    @Test func holesDoNotHit() {
        let regions = PreviewEngine.cannedRegions(in: CGSize(width: 400, height: 300))
        let t = RegionHitTester(regions: regions)
        #expect(t.region(at: CGPoint(x: 5, y: 5)) == 0)          // background
        let disc = regions[1].bounds
        #expect(t.region(at: CGPoint(x: disc.midX, y: disc.midY)) == 2)   // inner disc, not the ring's hole
        #expect(t.region(at: CGPoint(x: disc.minX + 3, y: disc.midY)) == 1) // ring
        #expect(t.region(at: CGPoint(x: -10, y: -10)) == nil)
    }
}

@MainActor
@Suite struct DocumentFlowTests {
    private func makeDocument() async -> VectorizerDocument {
        let doc = VectorizerDocument(engineFactory: { _, _ in PreviewEngine(imageSize: CGSize(width: 400, height: 300), stepDelay: .milliseconds(1)) })
        await doc.load(data: Data(), name: "test.png", fileExtension: "png")
        return doc
    }

    @Test func automaticMarkBackgroundUndoExport() async throws {
        let doc = await makeDocument()
        #expect(doc.page == .wizardMode)
        doc.chooseAutomatic()
        await doc.settle()
        #expect(doc.page == .review)
        #expect(doc.hasResult)
        #expect(doc.layer == .vector)
        let before = try #require(String(data: try await doc.engine!.export(.svg), encoding: .utf8))

        doc.toggleBackground(at: CGPoint(x: 5, y: 5))
        await doc.settle()
        #expect(doc.hiddenCount == 1)
        #expect(doc.canUndo)
        let after = try #require(String(data: try await doc.engine!.export(.svg), encoding: .utf8))
        #expect(pathCount(after) == pathCount(before) - 1)

        doc.undo()
        await doc.settle()
        #expect(doc.hiddenCount == 0)
        doc.redo()
        await doc.settle()
        #expect(doc.hiddenCount == 1)
        #expect(!doc.canRedo)

        // Changing Detail re-segments: marks are cleared, and so is the history.
        doc.setDetail(.low)
        await doc.settle()
        #expect(doc.hiddenCount == 0)
        #expect(!doc.canUndo)
        #expect(doc.appliedSettings == EngineSettings(quality: .low))
    }

    @Test func basicWizardFlow() async throws {
        let doc = await makeDocument()
        doc.chooseBasic()
        await doc.settle()
        #expect(doc.page == .imageType)
        doc.chooseImageType(.crisp)
        #expect(doc.page == .quality)
        doc.chooseQuality(.high)
        doc.chooseColorMode(.fixed)
        #expect(doc.page == .paletteSelection)
        await doc.settle()
        let row3 = try #require(doc.palette?.suggestions.candidate(k: 3)?.colors)
        doc.selectPaletteRow(3)
        doc.confirmPalette()
        await doc.settle()
        #expect(doc.page == .review)
        #expect(doc.appliedSettings == EngineSettings(imageType: .crisp, quality: .high, colorMode: .custom(row3)))
        doc.goBack()
        #expect(doc.page == .paletteSelection)
    }

    @Test func cancelClearsResult() async {
        let doc = VectorizerDocument(engineFactory: { _, _ in PreviewEngine(stepDelay: .milliseconds(50)) })
        await doc.load(data: Data(), name: "slow.png", fileExtension: "png")
        doc.chooseAutomatic()
        try? await Task.sleep(for: .milliseconds(80))
        #expect(doc.activity.isBusy)
        doc.cancel()
        #expect(doc.isCancelling)
        await doc.settle()
        #expect(!doc.isCancelling)
        #expect(!doc.activity.isBusy)
        #expect(!doc.hasResult)
        #expect(doc.page == .wizardMode)
        #expect(doc.statusMessage == "Vectorization cancelled.")
    }
}

func pathCount(_ svg: String) -> Int { svg.components(separatedBy: "<path").count - 1 }
