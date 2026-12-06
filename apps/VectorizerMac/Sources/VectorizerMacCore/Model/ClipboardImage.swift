import AppKit
import ImageIO
import UniformTypeIdentifiers

/// An image found on a pasteboard ("Paste from Clipboard").
public struct ClipboardImage: Sendable {
    /// Encoded bytes handed to the engine.
    public var data: Data
    /// Extension hint for the engine / classifier ("png" for pasted pixels, the file's own
    /// extension for a copied image file).
    public var fileExtension: String
    /// Display name ("Clipboard.png", or the copied file's name).
    public var name: String
    public var pixelSize: CGSize
    /// Nil when the image is too large to thumbnail (a placeholder icon is shown).
    public var thumbnail: CGImage?

    /// Images above this many pixels get the placeholder icon instead of a thumbnail.
    public static let thumbnailPixelLimit = 40_000_000

    /// Reads the first image on `pasteboard`: an image file URL (by extension), then PNG,
    /// then TIFF (re-encoded as PNG, so the hint is always ".png" for pasted pixels).
    @MainActor
    public static func read(from pasteboard: NSPasteboard, thumbnailSize: Int = 160) -> ClipboardImage? {
        if let urls = pasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
           let url = urls.first(where: { VectorizerDocument.supportedExtensions.contains($0.pathExtension.lowercased()) }),
           let data = try? Data(contentsOf: url),
           let img = make(data: data, ext: url.pathExtension.lowercased(), name: url.lastPathComponent, thumbnailSize: thumbnailSize) {
            return img
        }
        if let png = pasteboard.data(forType: .png),
           let img = make(data: png, ext: "png", name: "Clipboard.png", thumbnailSize: thumbnailSize) {
            return img
        }
        if let tiff = pasteboard.data(forType: .tiff),
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]),
           let img = make(data: png, ext: "png", name: "Clipboard.png", thumbnailSize: thumbnailSize) {
            return img
        }
        return nil
    }

    /// Cheap check (no decoding) used to enable ⌘V.
    @MainActor
    public static func isAvailable(on pasteboard: NSPasteboard) -> Bool {
        if pasteboard.availableType(from: [.png, .tiff]) != nil { return true }
        let urls = pasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        return urls.contains { VectorizerDocument.supportedExtensions.contains($0.pathExtension.lowercased()) }
    }

    static func make(data: Data, ext: String, name: String, thumbnailSize: Int) -> ClipboardImage? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int,
              w > 0, h > 0 else { return nil }
        var thumb: CGImage?
        if w * h <= thumbnailPixelLimit {
            thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: thumbnailSize,
            ] as CFDictionary)
        }
        return ClipboardImage(data: data, fileExtension: ext, name: name, pixelSize: CGSize(width: w, height: h), thumbnail: thumb)
    }
}

/// Watches a pasteboard's `changeCount` and keeps the current clipboard image.
@MainActor
@Observable
public final class ClipboardMonitor {
    public private(set) var image: ClipboardImage?
    private var lastChangeCount = -1
    private let pasteboard: NSPasteboard

    public init(pasteboard: NSPasteboard = .general) {
        self.pasteboard = pasteboard
    }

    /// Re-reads only when the pasteboard changed.
    public func refresh() {
        let count = pasteboard.changeCount
        guard count != lastChangeCount else { return }
        lastChangeCount = count
        image = ClipboardImage.read(from: pasteboard)
    }
}
