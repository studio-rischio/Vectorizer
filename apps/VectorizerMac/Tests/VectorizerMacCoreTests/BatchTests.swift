import Foundation
import Testing
@testable import VectorizerMacCore

/// A scratch folder holding empty files with the given names.
private func makeFolder(_ names: [String]) throws -> URL {
    let dir = FileManager.default.temporaryDirectory
        .appendingPathComponent("VectorizerMac-batch-tests", isDirectory: true)
        .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    for name in names { try Data().write(to: dir.appendingPathComponent(name)) }
    return dir
}

private let previewFactory: EngineFactory = { _, _ in PreviewEngine(stepDelay: .zero) }

@Suite struct BatchPlanTests {
    @Test func foldersExpandToTheirImagesSortedAndOnce() throws {
        let dir = try makeFolder(["b.png", "a.JPG", "notes.txt", ".hidden.png"])
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("sub.png"), withIntermediateDirectories: true)
        try Data().write(to: dir.appendingPathComponent("sub.png/inner.png"))
        let found = BatchPlan.expand([dir, dir.appendingPathComponent("b.png"), dir.appendingPathComponent("notes.txt")])
        #expect(found.map(\.lastPathComponent) == ["a.JPG", "b.png"])
    }

    @Test func clashingOutputNamesAreNumbered() {
        let inputs = ["/x/a.png", "/x/A.jpg", "/y/a.gif", "/x/b.png"].map { URL(fileURLWithPath: $0) }
        #expect(BatchPlan.outputNames(for: inputs, fileExtension: "svg") == ["a.svg", "A-2.svg", "a-3.svg", "b.svg"])
    }
}

@MainActor
@Suite struct BatchProcessorTests {
    @Test func writesOneFilePerImageIntoTheDefaultFolder() async throws {
        let dir = try makeFolder(["one.png", "two.png", "three.png"])
        let batch = BatchProcessor(engineFactory: previewFactory)
        #expect(batch.add([dir]) == 3)
        #expect(batch.add([dir]) == 0)
        let out = dir.appendingPathComponent(BatchProcessor.defaultOutputFolderName)
        #expect(batch.outputFolder.map(BatchPlan.key) == BatchPlan.key(out))
        batch.start()
        #expect(batch.isRunning)
        await batch.settle()
        #expect(!batch.isRunning)
        #expect(batch.doneCount == 3)
        #expect(batch.progress == 1)
        let written = try FileManager.default.contentsOfDirectory(atPath: out.path).sorted()
        #expect(written == ["one.svg", "three.svg", "two.svg"])
        #expect(try String(contentsOf: out.appendingPathComponent("one.svg"), encoding: .utf8).contains("<svg"))
        #expect(!batch.canStart)
    }

    @Test func oneFailureDoesNotStopTheRest() async throws {
        let dir = try makeFolder(["bad.png", "good.png"])
        let batch = BatchProcessor(engineFactory: { _, _ in PreviewEngine(stepDelay: .zero) })
        batch.add([dir])
        try FileManager.default.removeItem(at: dir.appendingPathComponent("bad.png"))
        batch.start()
        await batch.settle()
        #expect(batch.doneCount == 1)
        #expect(batch.failedCount == 1)
        #expect(batch.canStart) // the failed one can be retried
    }

    @Test func changingTheFormatMakesFinishedItemsPendingAgain() async throws {
        let dir = try makeFolder(["one.png"])
        let batch = BatchProcessor(engineFactory: previewFactory)
        batch.add([dir])
        batch.start()
        await batch.settle()
        #expect(batch.doneCount == 1)
        batch.exportKind = .pdf
        #expect(batch.items.map(\.status) == [.pending])
        batch.start()
        await batch.settle()
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("Vectorized/one.pdf").path))
    }

    @Test func pngIntoTheImagesOwnFolderIsRefused() async throws {
        let dir = try makeFolder(["one.png", "two.jpg"])
        let batch = BatchProcessor(engineFactory: previewFactory)
        batch.add([dir])
        batch.outputFolder = dir
        batch.exportKind = .png
        batch.start()
        await batch.settle()
        // one.png would replace itself; two.jpg -> two.png is fine.
        #expect(batch.failedCount == 1)
        #expect(batch.doneCount == 1)
        #expect(try Data(contentsOf: dir.appendingPathComponent("one.png")).isEmpty)
    }

    @Test func cancelLeavesUnfinishedItemsPending() async throws {
        let dir = try makeFolder(["1.png", "2.png", "3.png", "4.png"])
        let batch = BatchProcessor(engineFactory: { _, _ in PreviewEngine(stepDelay: .milliseconds(20)) })
        batch.maxConcurrent = 1
        batch.add([dir])
        batch.start()
        try await Task.sleep(for: .milliseconds(60))
        batch.cancel()
        await batch.settle()
        #expect(!batch.isRunning)
        #expect(batch.failedCount == 0)
        #expect(batch.doneCount < 4)
        #expect(batch.items.allSatisfy { if case .running = $0.status { false } else { true } })
        #expect(batch.canStart)
    }
}
