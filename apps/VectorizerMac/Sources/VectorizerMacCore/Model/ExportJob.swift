import Foundation
import UniformTypeIdentifiers

/// Export UI state: the format picker plus PNG scale.
public enum ExportKind: String, Sendable, CaseIterable, Identifiable {
    case svg, pdf, png
    public var id: Self { self }
    public var label: String { rawValue.uppercased() }
    public var contentType: UTType {
        switch self {
        case .svg: .svg
        case .pdf: .pdf
        case .png: .png
        }
    }
    public func format(pngScale: Double) -> ExportFormat {
        switch self {
        case .svg: .svg
        case .pdf: .pdf
        case .png: .png(scale: pngScale)
        }
    }
}

/// A self-contained export request, safe to run from any thread (used by drag-out, whose
/// NSItemProvider load handler is called off the main actor).
public struct ExportJob: Sendable {
    public var engine: any EngineClient
    public var format: ExportFormat
    public var fileName: String

    public init(engine: any EngineClient, format: ExportFormat, fileName: String) {
        self.engine = engine
        self.format = format
        self.fileName = fileName
    }

    /// Writes the export to a fresh temporary directory and returns the file URL. The
    /// directory lives under the app's temporary folder, which macOS cleans up.
    public func writeTemporaryFile() async throws -> URL {
        let data = try await engine.export(format)
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("VectorizerMac-export", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(fileName)
        try data.write(to: url, options: .atomic)
        return url
    }
}
