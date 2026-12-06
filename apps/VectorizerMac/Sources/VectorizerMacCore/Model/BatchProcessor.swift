import Foundation
import Observation

/// One image in a batch.
public struct BatchItem: Identifiable, Sendable, Equatable {
    public enum Status: Sendable, Equatable {
        case pending
        /// Overall fraction through the pipeline, 0...1.
        case running(Double)
        /// Written to this file.
        case done(URL)
        case failed(String)
    }

    public let id: UUID
    public let url: URL
    public var status: Status

    public init(url: URL, status: Status = .pending) {
        id = UUID()
        self.url = url
        self.status = status
    }
}

/// Which files a batch reads and what it names its outputs. Mirrors `vectorizer batch`
/// (crates/vectorizer-cli/src/run.rs), except that clashing output names are numbered
/// instead of refused.
public enum BatchPlan {
    /// Folders become their image files (in Finder's name order, not recursive, hidden files
    /// skipped); files pass through if they are a supported image. Duplicates are dropped.
    public static func expand(_ urls: [URL]) -> [URL] {
        var out: [URL] = []
        var seen = Set<String>()
        func add(_ url: URL) {
            guard VectorizerDocument.supportedExtensions.contains(url.pathExtension.lowercased()),
                  seen.insert(key(url)).inserted else { return }
            out.append(url)
        }
        for url in urls {
            if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                let files = (try? FileManager.default.contentsOfDirectory(
                    at: url, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles])) ?? []
                files.filter { (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
                    .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
                    .forEach(add)
            } else {
                add(url)
            }
        }
        return out
    }

    /// Identifies a file for "is this the same file" checks: the folder with symlinks
    /// resolved (`/var` and `/private/var` are one place), compared without case.
    static func key(_ url: URL) -> String {
        (url.deletingLastPathComponent().resolvingSymlinksInPath().path + "/" + url.lastPathComponent).lowercased()
    }

    /// `<stem>.<ext>` for every input, in order. A stem that was already used (compared
    /// without case, as the file system does) gets `-2`, `-3`, ...: `a.png` and `a.jpg`
    /// become `a.svg` and `a-2.svg`.
    public static func outputNames(for inputs: [URL], fileExtension: String) -> [String] {
        var used = Set<String>()
        return inputs.map { input in
            let stem = input.deletingPathExtension().lastPathComponent
            var name = "\(stem).\(fileExtension)"
            var n = 2
            while !used.insert(name.lowercased()).inserted {
                name = "\(stem)-\(n).\(fileExtension)"
                n += 1
            }
            return name
        }
    }
}

/// Batch processing: the same settings and export format for every image, a few images at
/// a time. Each image gets its own engine, exactly as when it is opened in a window, so a
/// batch result is the single-image result (without background marks, which are per image).
@MainActor
@Observable
public final class BatchProcessor {
    public private(set) var items: [BatchItem] = []
    /// Changing what would be written (settings, format, scale, folder) makes finished
    /// items pending again.
    public var settings = EngineSettings.automatic { didSet { if settings != oldValue { resetResults() } } }
    public var exportKind: ExportKind = .svg { didSet { if exportKind != oldValue { resetResults() } } }
    public var pngScale: Double = 1 { didSet { if pngScale != oldValue { resetResults() } } }
    public var outputFolder: URL? { didSet { if outputFolder != oldValue { resetResults() } } }
    public private(set) var isRunning = false
    public private(set) var isCancelling = false
    /// Images processed at once. The engine is itself multithreaded, so this stays small.
    public var maxConcurrent = 2

    /// The subfolder of the first image's folder that outputs go to by default.
    public static let defaultOutputFolderName = "Vectorized"

    private let makeEngine: EngineFactory
    private var runTask: Task<Void, Never>?

    public init(engineFactory: @escaping EngineFactory = Engines.defaultFactory) {
        makeEngine = engineFactory
    }

    // MARK: Items

    /// Adds images (folders are expanded, see `BatchPlan.expand`); returns how many were new.
    @discardableResult
    public func add(_ urls: [URL]) -> Int {
        guard !isRunning else { return 0 }
        let known = Set(items.map { BatchPlan.key($0.url) })
        let new = BatchPlan.expand(urls).filter { !known.contains(BatchPlan.key($0)) }
        items += new.map { BatchItem(url: $0) }
        if outputFolder == nil, let first = items.first {
            outputFolder = first.url.deletingLastPathComponent()
                .appendingPathComponent(Self.defaultOutputFolderName, isDirectory: true)
        }
        return new.count
    }

    public func remove(_ ids: Set<BatchItem.ID>) {
        guard !isRunning else { return }
        items.removeAll { ids.contains($0.id) }
    }

    public func clear() {
        guard !isRunning else { return }
        items = []
        outputFolder = nil
    }

    private func resetResults() {
        guard !isRunning else { return }
        for i in items.indices { items[i].status = .pending }
    }

    // MARK: Counts

    public var doneCount: Int { items.count { if case .done = $0.status { true } else { false } } }
    public var failedCount: Int { items.count { if case .failed = $0.status { true } else { false } } }
    /// Items `start()` would process: everything not already written.
    public var remainingCount: Int { items.count - doneCount }
    public var canStart: Bool { !isRunning && outputFolder != nil && remainingCount > 0 }

    /// Overall fraction, 0...1: finished items count fully, running ones by their progress.
    public var progress: Double {
        guard !items.isEmpty else { return 0 }
        let sum = items.reduce(0.0) { sum, item in
            switch item.status {
            case .pending: sum
            case .running(let f): sum + f
            case .done, .failed: sum + 1
            }
        }
        return sum / Double(items.count)
    }

    // MARK: Running

    private struct Job: Sendable {
        var id: BatchItem.ID
        var input: URL
        var output: URL
    }

    /// Processes every item that is not done (so a cancelled or partly failed batch can be
    /// continued). Existing files in the output folder are overwritten, as the CLI does.
    public func start() {
        guard canStart, let folder = outputFolder else { return }
        let names = BatchPlan.outputNames(for: items.map(\.url), fileExtension: exportKind.format(pngScale: pngScale).fileExtension)
        let inputs = Set(items.map { BatchPlan.key($0.url) })
        var jobs: [Job] = []
        for i in items.indices {
            if case .done = items[i].status { continue }
            let output = folder.appendingPathComponent(names[i])
            // PNG output into the images' own folder would replace an input.
            if inputs.contains(BatchPlan.key(output)) {
                items[i].status = .failed("The output would replace an input image. Choose another output folder.")
                continue
            }
            items[i].status = .pending
            jobs.append(Job(id: items[i].id, input: items[i].url, output: output))
        }
        guard !jobs.isEmpty else { return }

        isRunning = true
        isCancelling = false
        let settings = settings
        let format = exportKind.format(pngScale: pngScale)
        let makeEngine = makeEngine
        let limit = max(1, maxConcurrent)
        runTask = Task { [weak self] in
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            } catch {
                for job in jobs {
                    self?.setStatus(job.id, .failed("Could not create the output folder: \(error.localizedDescription)"))
                }
                self?.finish()
                return
            }
            await withTaskGroup(of: Void.self) { group in
                var active = 0
                for job in jobs {
                    if active >= limit {
                        await group.next()
                        active -= 1
                    }
                    if Task.isCancelled { break }
                    active += 1
                    group.addTask { [weak self] in
                        guard let self else { return }
                        await self.setStatus(job.id, .running(0))
                        let status = await Self.convert(job, settings: settings, format: format, makeEngine: makeEngine) { fraction in
                            Task { @MainActor in self.setProgress(job.id, fraction) }
                        }
                        await self.setStatus(job.id, status)
                    }
                }
            }
            self?.finish()
        }
    }

    /// Stops after the stages in flight; unfinished items go back to pending.
    public func cancel() {
        guard isRunning, !isCancelling else { return }
        isCancelling = true
        runTask?.cancel()
    }

    /// Waits for a running batch to end (tests).
    public func settle() async {
        await runTask?.value
    }

    private func finish() {
        isRunning = false
        isCancelling = false
        runTask = nil
    }

    private func setStatus(_ id: BatchItem.ID, _ status: BatchItem.Status) {
        guard let i = items.firstIndex(where: { $0.id == id }) else { return }
        items[i].status = status
    }

    /// Progress arrives asynchronously, possibly after the item's final status: only a
    /// running item takes it.
    private func setProgress(_ id: BatchItem.ID, _ fraction: Double) {
        guard let i = items.firstIndex(where: { $0.id == id }), case .running = items[i].status else { return }
        items[i].status = .running(fraction)
    }

    /// One image: read, vectorize, export, write. Returns the item's final status; a
    /// cancelled image is pending again.
    private nonisolated static func convert(_ job: Job, settings: EngineSettings, format: ExportFormat, makeEngine: EngineFactory,
                                            progress: @escaping @Sendable (Double) -> Void) async -> BatchItem.Status {
        // Export is not a `run` stage; the fraction is over the stages `run` reports.
        let stages = PipelineStage.allCases.filter { $0 != .export }
        do {
            let data = try Data(contentsOf: job.input)
            let engine = try await makeEngine(data, job.input.pathExtension.lowercased())
            _ = try await engine.apply(settings)
            try Task.checkCancellation()
            try await engine.run { stage, fraction in
                let index = stages.firstIndex(of: stage) ?? 0
                progress((Double(index) + Double(min(max(fraction, 0), 1))) / Double(stages.count))
            }
            try Task.checkCancellation()
            let output = try await engine.export(format)
            try output.write(to: job.output, options: .atomic)
            return .done(job.output)
        } catch {
            if error is CancellationError || Task.isCancelled { return .pending }
            return .failed(error.localizedDescription)
        }
    }
}
