import CoreGraphics

/// Straight-RGBA copy of the input bitmap for the eyedropper.
public struct PixelSampler: Sendable {
    public let width: Int
    public let height: Int
    private let rgba: [UInt8]

    public init?(_ image: CGImage) {
        let w = image.width, h = image.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let ok = buf.withUnsafeMutableBytes { raw -> Bool in
            guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        // Un-premultiply.
        for i in stride(from: 0, to: buf.count, by: 4) {
            let a = Int(buf[i + 3])
            guard a > 0, a < 255 else { continue }
            for c in 0..<3 { buf[i + c] = UInt8(min(255, (Int(buf[i + c]) * 255 + a / 2) / a)) }
        }
        width = w
        height = h
        rgba = buf
    }

    /// `point` in image pixel coordinates (y down).
    public func color(at point: CGPoint) -> SIMD4<UInt8>? {
        let x = Int(point.x.rounded(.down)), y = Int(point.y.rounded(.down))
        guard x >= 0, y >= 0, x < width, y < height else { return nil }
        let i = (y * width + x) * 4
        return [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    }
}
