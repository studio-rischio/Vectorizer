import AppKit
import CoreGraphics
import Foundation
import Testing
@testable import VectorizerMacCore

private func candidates(_ ks: ClosedRange<Int>, recommended: Int? = 4, best: Int = 5) -> PaletteCandidates {
    PaletteCandidates(firstK: ks.lowerBound, candidates: ks.map { k in
        PaletteCandidate(colors: (0..<k).map { [UInt8($0 * 10), UInt8(k), 0, 255] }, score: 0, distortion: 0)
    }, recommendedK: recommended, bestScoreK: best)
}

@Suite struct PaletteSelectionTests {
    @Test func startsOnRecommendedAndMarksRows() {
        let p = PaletteSelection(suggestions: candidates(2...12), recommendationIsFlexible: false, preferredK: 7)
        #expect(p.chosenK == 4)
        #expect(p.custom.count == 4)
        #expect(p.marker(for: 4) == .recommended)
        #expect(p.marker(for: 5) == nil)
        let flex = PaletteSelection(suggestions: candidates(2...12, recommended: nil), recommendationIsFlexible: true, preferredK: 7)
        #expect(flex.chosenK == 7)
        #expect(flex.marker(for: 5) == .bestScore)
    }

    @Test func selectEditRevertAdd() {
        var p = PaletteSelection(suggestions: candidates(2...12), recommendationIsFlexible: false, preferredK: nil)
        p.select(k: 6)
        #expect(p.chosenK == 6 && p.custom.count == 6 && !p.isCustomized)
        p.selectSwatch(2)
        p.setSelectedColor([1, 2, 3, 255])
        #expect(p.custom[2] == [1, 2, 3, 255])
        #expect(p.isCustomized)
        p.deleteSelected()
        #expect(p.custom.count == 5 && p.selectedSwatch == nil)
        p.addColor([9, 9, 9, 255])
        #expect(p.custom.count == 6 && p.selectedSwatch == 5)
        p.addTransparent()
        p.addTransparent()
        #expect(p.custom.filter { $0.w == 0 }.count == 1)
        p.revert()
        #expect(!p.isCustomized && p.custom == candidates(6...6).candidates[0].colors)
        #expect(p.nextK == 13)
        p.extend(with: candidates(2...24))
        #expect(p.nextK == nil)
        #expect(p.chosenK == 6)
    }

    @Test func eyedropperRunningAverage() {
        var p = PaletteSelection(suggestions: candidates(2...4), recommendationIsFlexible: false, preferredK: nil)
        p.selectSwatch(0)
        p.sample([100, 0, 0, 255], blend: false)
        #expect(p.custom[0] == [100, 0, 0, 255])
        p.sample([200, 50, 0, 255], blend: true)
        #expect(p.custom[0] == [150, 25, 0, 255])
        p.sample([0, 0, 0, 255], blend: true)
        #expect(p.custom[0] == [100, 17, 0, 255])
        p.sample([10, 10, 10, 255], blend: false)
        #expect(p.custom[0] == [10, 10, 10, 255])
    }

    @Test func cliPaletteSyntax() {
        let s = EngineSettings(imageType: .blended, quality: .high, colorMode: .custom([[255, 0, 16, 255], [0, 0, 0, 0]]))
        #expect(s.cliArguments == ["--type", "blended", "--quality", "high", "--palette", "#ff0010,#00000000"])
    }
}

/// A 3×2 image: top row red/green/blue, bottom row white/black/half-transparent grey.
private func testImage() -> CGImage {
    let px: [UInt8] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255,
                       255, 255, 255, 255, 0, 0, 0, 255, 64, 64, 64, 128]   // premultiplied
    let ctx = CGContext(data: nil, width: 3, height: 2, bitsPerComponent: 8, bytesPerRow: 12,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    px.withUnsafeBytes { memcpy(ctx.data!, $0.baseAddress!, 24) }
    return ctx.makeImage()!
}

private func pngData(_ image: CGImage) -> Data { NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])! }

@Suite struct PixelSamplerTests {
    @Test func topLeftOriginAndUnpremultiplied() throws {
        let s = try #require(PixelSampler(testImage()))
        #expect(s.color(at: CGPoint(x: 0.5, y: 0.5)) == [255, 0, 0, 255])
        #expect(s.color(at: CGPoint(x: 2.2, y: 0.9)) == [0, 0, 255, 255])
        #expect(s.color(at: CGPoint(x: 1, y: 1)) == [0, 0, 0, 255])
        let grey = try #require(s.color(at: CGPoint(x: 2, y: 1)))
        #expect(grey.w == 128 && abs(Int(grey.x) - 128) <= 1)
        #expect(s.color(at: CGPoint(x: 3, y: 0)) == nil)
    }
}

@MainActor
@Suite struct ClipboardTests {
    private func board() -> NSPasteboard {
        let pb = NSPasteboard(name: NSPasteboard.Name("t14-test-\(UUID().uuidString)"))
        pb.clearContents()
        return pb
    }

    @Test func detectsPNG() throws {
        let pb = board()
        pb.setData(pngData(testImage()), forType: .png)
        let img = try #require(ClipboardImage.read(from: pb))
        #expect(img.fileExtension == "png" && img.name == "Clipboard.png")
        #expect(img.pixelSize == CGSize(width: 3, height: 2))
        #expect(img.thumbnail != nil)
        #expect(ClipboardImage.isAvailable(on: pb))
        pb.releaseGlobally()
    }

    @Test func tiffIsReencodedAsPNG() throws {
        let pb = board()
        pb.setData(NSBitmapImageRep(cgImage: testImage()).tiffRepresentation!, forType: .tiff)
        let img = try #require(ClipboardImage.read(from: pb))
        #expect(img.fileExtension == "png")
        #expect(img.data.starts(with: [0x89, 0x50, 0x4E, 0x47]))
        pb.releaseGlobally()
    }

    @Test func imageFileURL() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("t14-\(UUID().uuidString).png")
        try pngData(testImage()).write(to: url)
        let pb = board()
        pb.writeObjects([url as NSURL])
        let img = try #require(ClipboardImage.read(from: pb))
        #expect(img.name == url.lastPathComponent && img.fileExtension == "png")
        pb.releaseGlobally()
    }

    @Test func textIsNotAnImageAndMonitorFollowsChanges() {
        let pb = board()
        pb.setString("hello", forType: .string)
        #expect(ClipboardImage.read(from: pb) == nil)
        #expect(!ClipboardImage.isAvailable(on: pb))
        let monitor = ClipboardMonitor(pasteboard: pb)
        monitor.refresh()
        #expect(monitor.image == nil)
        pb.clearContents()
        pb.setData(pngData(testImage()), forType: .png)
        monitor.refresh()
        #expect(monitor.image?.pixelSize == CGSize(width: 3, height: 2))
        pb.releaseGlobally()
    }

    @Test func pasteStartsTheWizardOverWithPNGHint() async {
        let seen = ExtensionLog()
        let doc = VectorizerDocument(engineFactory: { data, ext in
            await seen.record(ext)
            return try await PreviewEngine.make(imageData: data, fileExtension: ext)
        })
        await doc.load(data: pngData(testImage()), name: "first.png", fileExtension: "png")
        doc.chooseBasic()
        #expect(doc.page == .imageType)
        let pb = board()
        pb.setData(NSBitmapImageRep(cgImage: testImage()).tiffRepresentation!, forType: .tiff)
        #expect(await doc.paste(from: pb))
        #expect(doc.page == .wizardMode)
        #expect(doc.fileName == "Clipboard.png")
        #expect(doc.imageSize == CGSize(width: 3, height: 2))
        #expect(await seen.exts == ["png", "png"])
        let empty = board()
        #expect(await !doc.paste(from: empty))
        #expect(doc.errorMessage == "There is no image on the clipboard.")
        pb.releaseGlobally()
        empty.releaseGlobally()
    }
}

actor ExtensionLog {
    var exts: [String] = []
    func record(_ e: String) { exts.append(e) }
}

@MainActor
@Suite struct PalettePageFlowTests {
    @Test func paletteFlow() async throws {
        let doc = VectorizerDocument(engineFactory: { _, _ in PreviewEngine(imageSize: CGSize(width: 400, height: 300), stepDelay: .milliseconds(1)) })
        await doc.load(data: Data(), name: "p.png", fileExtension: "png")
        doc.chooseBasic()
        await doc.settle()
        doc.chooseImageType(.blended)
        doc.chooseQuality(.medium)
        doc.chooseColorMode(.fixed)
        await doc.settle()
        var p = try #require(doc.palette)
        #expect(p.suggestions.ks == 2...12)
        #expect(p.chosenK == 4)                         // PreviewEngine's recommendedK
        #expect(doc.canGoNext)

        doc.selectPaletteRow(3)
        doc.addAdditionalPalette()
        await doc.settle()
        p = try #require(doc.palette)
        #expect(p.suggestions.ks == 2...13 && p.chosenK == 3)

        // Edit the custom palette: eyedropper from the bitmap needs a bitmap; preview loads have none,
        // so use the colour panel path.
        doc.selectSwatch(0)
        #expect(doc.eyedropperActive)
        doc.setSelectedColor([1, 2, 3, 255])
        doc.paletteCompare = true
        await doc.settle()
        #expect(doc.comparePreview != nil)
        #expect(doc.displayedBitmap === doc.comparePreview)
        doc.revertPalette()
        #expect(doc.palette?.isCustomized == false)

        // Double click on row 5: chosen and converted with its colours.
        let row5 = try #require(doc.palette?.suggestions.candidate(k: 5)?.colors)
        doc.choosePaletteRow(5)
        await doc.settle()
        #expect(doc.page == .review)
        #expect(doc.appliedSettings?.colorMode == .custom(row5))
        #expect(!doc.paletteCompare)

        // Back to the palette page keeps the suggestions (no second palette run).
        doc.goBack()
        #expect(doc.page == .paletteSelection)
        #expect(doc.palette?.chosenK == 5)
    }

    @Test func eyedropperSamplesBitmap() async throws {
        let doc = VectorizerDocument(engineFactory: { data, ext in try await PreviewEngine.make(imageData: data, fileExtension: ext) })
        await doc.load(data: pngData(testImage()), name: "t.png", fileExtension: "png")
        doc.chooseBasic()
        await doc.settle()
        doc.chooseImageType(.crisp)
        doc.chooseQuality(.high)
        doc.chooseColorMode(.fixed)
        await doc.settle()
        doc.selectSwatch(1)
        doc.sampleColor(at: CGPoint(x: 0.5, y: 0.5), blend: false)
        #expect(doc.palette?.custom[1] == [255, 0, 0, 255])
        doc.sampleColor(at: CGPoint(x: 1.5, y: 0.5), blend: true)
        #expect(doc.palette?.custom[1] == [128, 128, 0, 255])
    }

    @Test func cancelPaletteSearchReturnsToColorMode() async {
        let doc = VectorizerDocument(engineFactory: { _, _ in PreviewEngine(stepDelay: .milliseconds(300)) })
        await doc.load(data: Data(), name: "slow.png", fileExtension: "png")
        doc.chooseBasic()
        doc.chooseImageType(.crisp)
        doc.chooseQuality(.high)
        doc.chooseColorMode(.fixed)
        #expect(doc.activity.isBusy)
        doc.cancel()
        await doc.settle()
        #expect(doc.page == .colorMode)
        #expect(doc.palette == nil)
        #expect(doc.statusMessage == "Palette search cancelled.")
    }
}
