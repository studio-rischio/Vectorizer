// Draws the fixture source images. Everything is drawn from the code below, so the
// images are original to this project and can be regenerated:
//
//   swift tests/fixtures/generate.swift tests/fixtures
//
// sailboat.png     800×800   RGBA, transparent background, flat colours, anti-aliased edges
// dial.png         1024×1024 RGB, smooth gradients
// landscape.png    800×800   RGB, photo-like: gradients plus per-pixel noise
// mug_small.png    192×192   RGB, small drawing with cross-hatching
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let outDir = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")
let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

func rgb(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: srgb, components: [
        CGFloat((hex >> 16) & 0xff) / 255, CGFloat((hex >> 8) & 0xff) / 255, CGFloat(hex & 0xff) / 255, alpha,
    ])!
}

/// A y-down RGBA canvas.
func canvas(_ w: Int, _ h: Int) -> CGContext {
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: srgb,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.translateBy(x: 0, y: CGFloat(h))
    ctx.scaleBy(x: 1, y: -1)
    return ctx
}

func save(_ ctx: CGContext, _ name: String, opaque: Bool) {
    var image = ctx.makeImage()!
    if opaque {
        // Re-encode without an alpha channel.
        let flat = CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: 8,
                             bytesPerRow: image.width * 4, space: srgb, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        flat.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        image = flat.makeImage()!
    }
    let url = outDir.appendingPathComponent(name)
    let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil)
    precondition(CGImageDestinationFinalize(dest), "could not write \(name)")
    print("wrote \(url.path)")
}

func gradient(_ stops: [(CGFloat, CGColor)]) -> CGGradient {
    CGGradient(colorsSpace: srgb, colors: stops.map(\.1) as CFArray, locations: stops.map(\.0))!
}

/// Fills `path` with a linear gradient from `a` to `b`.
func fill(_ ctx: CGContext, _ path: CGPath, _ g: CGGradient, from a: CGPoint, to b: CGPoint) {
    ctx.saveGState()
    ctx.addPath(path)
    ctx.clip()
    ctx.drawLinearGradient(g, start: a, end: b, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    ctx.restoreGState()
}

func polygon(_ points: [(CGFloat, CGFloat)]) -> CGPath {
    let p = CGMutablePath()
    p.addLines(between: points.map { CGPoint(x: $0.0, y: $0.1) })
    p.closeSubpath()
    return p
}

// MARK: sailboat.png — flat artwork on a transparent background, four colours

func sailboat() {
    let ctx = canvas(800, 800)
    let ink = rgb(0x000000), sea = rgb(0x4f86b5), sky = rgb(0xcfe6f2), cream = rgb(0xfdf3c4)
    ctx.setLineWidth(14)
    ctx.setLineJoin(.round)
    ctx.setLineCap(.round)
    ctx.setStrokeColor(ink)

    func shape(_ path: CGPath, _ color: CGColor) {
        ctx.addPath(path); ctx.setFillColor(color); ctx.fillPath()
        ctx.addPath(path); ctx.strokePath()
    }

    // Mast.
    ctx.move(to: CGPoint(x: 400, y: 130)); ctx.addLine(to: CGPoint(x: 400, y: 560)); ctx.strokePath()
    // Sails.
    let main = CGMutablePath()
    main.move(to: CGPoint(x: 424, y: 170))
    main.addQuadCurve(to: CGPoint(x: 650, y: 520), control: CGPoint(x: 600, y: 330))
    main.addLine(to: CGPoint(x: 424, y: 520))
    main.closeSubpath()
    shape(main, cream)
    let jib = CGMutablePath()
    jib.move(to: CGPoint(x: 376, y: 220))
    jib.addQuadCurve(to: CGPoint(x: 190, y: 520), control: CGPoint(x: 250, y: 380))
    jib.addLine(to: CGPoint(x: 376, y: 520))
    jib.closeSubpath()
    shape(jib, sky)
    // Flag.
    shape(polygon([(400, 130), (480, 155), (400, 180)]), sea)
    // Hull.
    let hull = CGMutablePath()
    hull.move(to: CGPoint(x: 150, y: 560))
    hull.addLine(to: CGPoint(x: 650, y: 560))
    hull.addQuadCurve(to: CGPoint(x: 540, y: 680), control: CGPoint(x: 630, y: 660))
    hull.addLine(to: CGPoint(x: 260, y: 680))
    hull.addQuadCurve(to: CGPoint(x: 150, y: 560), control: CGPoint(x: 170, y: 660))
    hull.closeSubpath()
    shape(hull, sea)
    // Portholes.
    for x in [290, 400, 510] as [CGFloat] {
        shape(CGPath(ellipseIn: CGRect(x: x - 24, y: 596, width: 48, height: 48), transform: nil), cream)
    }
    // Waves.
    for (y, x0) in [(730, 130), (770, 210)] as [(CGFloat, CGFloat)] {
        ctx.move(to: CGPoint(x: x0, y: y))
        for i in 0..<4 {
            let x = x0 + CGFloat(i) * 120
            ctx.addQuadCurve(to: CGPoint(x: x + 60, y: y), control: CGPoint(x: x + 30, y: y - 26))
            ctx.addQuadCurve(to: CGPoint(x: x + 120, y: y), control: CGPoint(x: x + 90, y: y + 26))
        }
        ctx.strokePath()
    }
    save(ctx, "sailboat.png", opaque: false)
}

// MARK: dial.png — a glossy control knob, smooth gradients throughout

func dial() {
    let ctx = canvas(1024, 1024)
    let all = CGPath(rect: CGRect(x: 0, y: 0, width: 1024, height: 1024), transform: nil)
    fill(ctx, all, gradient([(0, rgb(0xc3c7cc)), (1, rgb(0x858b93))]), from: CGPoint(x: 0, y: 0), to: CGPoint(x: 0, y: 1024))

    let c = CGPoint(x: 512, y: 512)
    func disc(_ r: CGFloat) -> CGPath { CGPath(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r), transform: nil) }

    // Soft shadow under the bezel.
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -28), blur: 60, color: rgb(0x000000, 0.55))
    ctx.addPath(disc(410)); ctx.setFillColor(rgb(0x101012)); ctx.fillPath()
    ctx.restoreGState()
    // Bezel and face.
    fill(ctx, disc(410), gradient([(0, rgb(0x3a3a40)), (1, rgb(0x060607))]), from: CGPoint(x: 0, y: 102), to: CGPoint(x: 0, y: 922))
    fill(ctx, disc(372), gradient([(0, rgb(0x08080a)), (1, rgb(0x2e2e33))]), from: CGPoint(x: 0, y: 140), to: CGPoint(x: 0, y: 884))
    fill(ctx, disc(340), gradient([(0, rgb(0xf26a45)), (0.55, rgb(0xd9391c)), (1, rgb(0xa51b08))]),
         from: CGPoint(x: 0, y: 172), to: CGPoint(x: 0, y: 852))
    // Gloss.
    let gloss = CGPath(ellipseIn: CGRect(x: 232, y: 196, width: 560, height: 330), transform: nil)
    fill(ctx, gloss, gradient([(0, rgb(0xffffff, 0.5)), (1, rgb(0xffffff, 0))]), from: CGPoint(x: 0, y: 196), to: CGPoint(x: 0, y: 526))
    // Pointer.
    let pointer = CGPath(roundedRect: CGRect(x: 490, y: 210, width: 44, height: 190), cornerWidth: 22, cornerHeight: 22, transform: nil)
    fill(ctx, pointer, gradient([(0, rgb(0xffffff)), (1, rgb(0xd8dce0))]), from: CGPoint(x: 490, y: 0), to: CGPoint(x: 534, y: 0))
    save(ctx, "dial.png", opaque: true)
}

// MARK: landscape.png — photo-like: sky, sun, three ridges, water, sensor-style noise

func landscape() {
    let w = 800, h = 800
    let ctx = canvas(w, h)
    let all = CGPath(rect: CGRect(x: 0, y: 0, width: w, height: h), transform: nil)
    fill(ctx, all, gradient([(0, rgb(0x2f4f80)), (0.45, rgb(0xd88f72)), (0.62, rgb(0xf7cf98))]),
         from: CGPoint(x: 0, y: 0), to: CGPoint(x: 0, y: 800))
    // Sun with glow.
    let sun = CGPoint(x: 540, y: 400)
    ctx.drawRadialGradient(gradient([(0, rgb(0xfff3cf, 0.9)), (1, rgb(0xfff3cf, 0))]), startCenter: sun, startRadius: 40,
                           endCenter: sun, endRadius: 260, options: [])
    ctx.addPath(CGPath(ellipseIn: CGRect(x: sun.x - 56, y: sun.y - 56, width: 112, height: 112), transform: nil))
    ctx.setFillColor(rgb(0xfff6dc)); ctx.fillPath()

    // Ridges: sums of sines, nearer ones darker.
    func ridge(base: CGFloat, amp: CGFloat, phase: CGFloat, top: UInt32, bottom: UInt32) {
        var pts: [(CGFloat, CGFloat)] = [(0, 560)]
        for x in stride(from: 0, through: 800, by: 8) {
            let t = CGFloat(x) / 800
            let y = base - amp * (0.6 * sin(t * 7 + phase) + 0.3 * sin(t * 17 + phase * 2.3) + 0.1 * sin(t * 41 + phase * 5))
            pts.append((CGFloat(x), y))
        }
        pts.append((800, 560))
        fill(ctx, polygon(pts), gradient([(0, rgb(top)), (1, rgb(bottom))]), from: CGPoint(x: 0, y: base - amp), to: CGPoint(x: 0, y: 560))
    }
    ridge(base: 430, amp: 70, phase: 0.4, top: 0x8a86a6, bottom: 0xb89a9c)
    ridge(base: 480, amp: 55, phase: 2.1, top: 0x566384, bottom: 0x7d7890)
    ridge(base: 525, amp: 38, phase: 4.0, top: 0x2b3850, bottom: 0x43506a)

    // Water with the sun's reflection.
    let water = CGPath(rect: CGRect(x: 0, y: 560, width: 800, height: 240), transform: nil)
    fill(ctx, water, gradient([(0, rgb(0x6f7f9c)), (1, rgb(0x162336))]), from: CGPoint(x: 0, y: 560), to: CGPoint(x: 0, y: 800))
    for i in 0..<14 {
        let y = 572 + CGFloat(i) * 16
        let half = 90 - CGFloat(i) * 4 + 18 * sin(CGFloat(i) * 1.7)
        ctx.addPath(CGPath(ellipseIn: CGRect(x: sun.x - half, y: y, width: 2 * half, height: 7), transform: nil))
        ctx.setFillColor(rgb(0xffe9bd, 0.55 - CGFloat(i) * 0.03)); ctx.fillPath()
    }

    // Deterministic per-pixel noise (the canvas is opaque, so the bytes are plain RGB).
    let data = ctx.data!.assumingMemoryBound(to: UInt8.self)
    var state: UInt32 = 0x2545_f491
    for i in 0..<(w * h) {
        state = state &* 1_664_525 &+ 1_013_904_223
        let n = Int((state >> 24) % 13) - 6
        for ch in 0..<3 {
            data[i * 4 + ch] = UInt8(max(0, min(255, Int(data[i * 4 + ch]) + n)))
        }
    }
    save(ctx, "landscape.png", opaque: true)
}

// MARK: mug_small.png — a small drawing with cross-hatched shading

func mug() {
    let ctx = canvas(192, 192)
    ctx.setFillColor(rgb(0xf4efe4)); ctx.fill(CGRect(x: 0, y: 0, width: 192, height: 192))
    let ink = rgb(0x14110f)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)

    func hatch(in clip: CGPath, spacing: CGFloat, color: CGColor, width: CGFloat, cross: Bool) {
        ctx.saveGState()
        ctx.addPath(clip); ctx.clip()
        ctx.setStrokeColor(color); ctx.setLineWidth(width)
        for d in stride(from: -192 as CGFloat, through: 384, by: spacing) {
            ctx.move(to: CGPoint(x: d, y: 0)); ctx.addLine(to: CGPoint(x: d + 192, y: 192))
            if cross { ctx.move(to: CGPoint(x: d, y: 192)); ctx.addLine(to: CGPoint(x: d + 192, y: 0)) }
        }
        ctx.strokePath()
        ctx.restoreGState()
    }

    // Wall behind, lightly hatched; table edge.
    hatch(in: CGPath(rect: CGRect(x: 0, y: 0, width: 192, height: 132), transform: nil), spacing: 9, color: rgb(0xb9b2c9), width: 1, cross: false)
    ctx.setStrokeColor(ink); ctx.setLineWidth(2.5)
    ctx.move(to: CGPoint(x: 6, y: 132)); ctx.addLine(to: CGPoint(x: 186, y: 132)); ctx.strokePath()
    // Shadow on the table.
    let shadow = CGPath(ellipseIn: CGRect(x: 52, y: 138, width: 118, height: 26), transform: nil)
    hatch(in: shadow, spacing: 5, color: rgb(0x6d5f80), width: 1.2, cross: true)

    // Handle.
    ctx.setStrokeColor(ink); ctx.setLineWidth(9)
    ctx.addArc(center: CGPoint(x: 128, y: 96), radius: 24, startAngle: -.pi / 2, endAngle: .pi / 2, clockwise: false)
    ctx.strokePath()
    ctx.setStrokeColor(rgb(0xc9603f)); ctx.setLineWidth(4)
    ctx.addArc(center: CGPoint(x: 128, y: 96), radius: 24, startAngle: -.pi / 2, endAngle: .pi / 2, clockwise: false)
    ctx.strokePath()

    // Body, with a cross-hatched shaded side.
    let body = CGPath(roundedRect: CGRect(x: 48, y: 58, width: 82, height: 88), cornerWidth: 10, cornerHeight: 10, transform: nil)
    ctx.addPath(body); ctx.setFillColor(rgb(0xc9603f)); ctx.fillPath()
    ctx.saveGState()
    ctx.addPath(body); ctx.clip()
    hatch(in: CGPath(rect: CGRect(x: 96, y: 58, width: 40, height: 90), transform: nil), spacing: 5, color: rgb(0x5a2418), width: 1.2, cross: true)
    ctx.restoreGState()
    ctx.addPath(body); ctx.setStrokeColor(ink); ctx.setLineWidth(3); ctx.strokePath()
    // Rim and coffee.
    let rim = CGPath(ellipseIn: CGRect(x: 48, y: 48, width: 82, height: 22), transform: nil)
    ctx.addPath(rim); ctx.setFillColor(rgb(0x3b2317)); ctx.fillPath()
    ctx.addPath(rim); ctx.strokePath()
    // Highlight.
    ctx.setStrokeColor(rgb(0xf2c9a8)); ctx.setLineWidth(4)
    ctx.move(to: CGPoint(x: 60, y: 82)); ctx.addLine(to: CGPoint(x: 60, y: 126)); ctx.strokePath()
    // Steam.
    ctx.setStrokeColor(ink); ctx.setLineWidth(2)
    for x in [72, 92, 110] as [CGFloat] {
        ctx.move(to: CGPoint(x: x, y: 42))
        ctx.addCurve(to: CGPoint(x: x, y: 10), control1: CGPoint(x: x - 12, y: 32), control2: CGPoint(x: x + 12, y: 20))
        ctx.strokePath()
    }
    save(ctx, "mug_small.png", opaque: true)
}

sailboat()
dial()
landscape()
mug()
