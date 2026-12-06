import AppKit
import SwiftUI
import VectorizerMacCore

/// The image viewer: an `NSScrollView` with magnification (pinch, ⌘-scroll or mouse wheel
/// to zoom; drag or two-finger scroll to pan) around a flipped document view whose
/// coordinates are image pixels. A click (no drag) on a shape reports the image point.
struct CanvasView: NSViewRepresentable {
    var document: VectorizerDocument

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> CanvasScrollView {
        let scroll = CanvasScrollView()
        scroll.contentView = CenteringClipView()
        scroll.drawsBackground = true
        scroll.backgroundColor = .underPageBackgroundColor
        scroll.hasHorizontalScroller = true
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.allowsMagnification = true
        scroll.minMagnification = 0.02
        scroll.maxMagnification = 64
        let canvas = CanvasDocumentView(frame: .zero)
        scroll.documentView = canvas
        context.coordinator.canvas = canvas
        return scroll
    }

    func updateNSView(_ scroll: CanvasScrollView, context: Context) {
        guard let canvas = context.coordinator.canvas else { return }
        let size = document.imageSize
        if canvas.frame.size != size {
            canvas.frame = CGRect(origin: .zero, size: size)
        }
        canvas.layer(document.layer, bitmap: document.displayedBitmap, vector: document.vectorPreview,
                     segmentation: document.segmentationPreview)
        canvas.update(regions: document.regions, hitTester: document.hitTester,
                      interactive: document.canMarkBackground)
        let doc = document
        canvas.onClick = { point in doc.toggleBackground(at: point) }
        canvas.eyedropper = document.eyedropperActive && document.layer == .bitmap
        canvas.onSample = { point, blend in doc.sampleColor(at: point, blend: blend) }

        let zoom = document.zoomCommand
        if zoom.serial != context.coordinator.zoomSerial {
            context.coordinator.zoomSerial = zoom.serial
            // Layout may not have happened yet for a new image; apply on the next turn.
            DispatchQueue.main.async { scroll.apply(zoom.command) }
        }
    }

    @MainActor
    final class Coordinator {
        var canvas: CanvasDocumentView?
        var zoomSerial = -1
    }
}

/// Keeps the document centred when it is smaller than the viewport.
final class CenteringClipView: NSClipView {
    override func constrainBoundsRect(_ proposedBounds: NSRect) -> NSRect {
        var rect = super.constrainBoundsRect(proposedBounds)
        guard let doc = documentView else { return rect }
        let frame = doc.frame
        if rect.width > frame.width { rect.origin.x = (frame.width - rect.width) / 2 }
        if rect.height > frame.height { rect.origin.y = (frame.height - rect.height) / 2 }
        return rect
    }
}

final class CanvasScrollView: NSScrollView {
    /// Mouse wheel (no precise deltas) or ⌘-scroll zooms around the cursor; trackpad
    /// scrolling pans.
    override func scrollWheel(with event: NSEvent) {
        let zoomGesture = !event.hasPreciseScrollingDeltas || event.modifierFlags.contains(.command)
        guard zoomGesture, let doc = documentView else { return super.scrollWheel(with: event) }
        let delta = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY * 0.01 : event.scrollingDeltaY * 0.1
        guard delta != 0 else { return }
        let point = doc.convert(event.locationInWindow, from: nil)
        let target = (magnification * pow(2, delta)).clamped(minMagnification, maxMagnification)
        setMagnification(target, centeredAt: point)
    }

    func apply(_ command: ZoomCommand) {
        guard let doc = documentView, doc.bounds.width > 0, doc.bounds.height > 0 else { return }
        switch command {
        case .fit:
            magnify(toFit: doc.bounds.insetBy(dx: -8, dy: -8))
        case .actualSize:
            // Zoom to 100%: one screen pixel per bitmap pixel.
            let backing = window?.backingScaleFactor ?? 2
            setMagnification(1 / backing, centeredAt: CGPoint(x: doc.bounds.midX, y: doc.bounds.midY))
        case .zoomIn, .zoomOut:
            let visible = contentView.documentVisibleRect
            let factor: CGFloat = command == .zoomIn ? 2 : 0.5
            setMagnification((magnification * factor).clamped(minMagnification, maxMagnification),
                             centeredAt: CGPoint(x: visible.midX, y: visible.midY))
        }
    }
}

extension CGFloat {
    func clamped(_ lo: CGFloat, _ hi: CGFloat) -> CGFloat { Swift.min(Swift.max(self, lo), hi) }
}

/// Draws one layer (bitmap / vector / segmentation) in image pixel coordinates, with
/// background-marked shapes highlighted and the shape under the cursor outlined.
final class CanvasDocumentView: NSView {
    private var layerKind: CanvasLayer = .bitmap
    private var bitmap: CGImage?
    private var vector: CGImage?
    private var segmentation: CGImage?
    private var hitTester = RegionHitTester.empty
    private var hiddenIDs: Set<Int32> = []
    private var interactive = false
    private var hovered: Int32? {
        didSet { if hovered != oldValue { needsDisplay = true; updateCursor() } }
    }
    var onClick: ((CGPoint) -> Void)?
    /// Palette page with a swatch selected: clicks sample the bitmap.
    var eyedropper = false {
        didSet { if eyedropper != oldValue { window?.invalidateCursorRects(for: self); updateCursor() } }
    }
    /// (image point, ctrl held = blend).
    var onSample: ((CGPoint, Bool) -> Void)?

    private var dragOrigin: NSPoint?
    private var lastDragPoint: NSPoint?
    private var didDrag = false

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func layer(_ kind: CanvasLayer, bitmap: CGImage?, vector: CGImage?, segmentation: CGImage?) {
        guard kind != layerKind || bitmap !== self.bitmap || vector !== self.vector || segmentation !== self.segmentation else { return }
        layerKind = kind
        self.bitmap = bitmap
        self.vector = vector
        self.segmentation = segmentation
        needsDisplay = true
    }

    func update(regions: [Region], hitTester: RegionHitTester, interactive: Bool) {
        let hidden = Set(regions.lazy.filter(\.isHidden).map(\.id))
        let shapesChanged = hitTester.shapes.count != self.hitTester.shapes.count
            || hitTester.shapes.first?.path !== self.hitTester.shapes.first?.path
        if shapesChanged || hidden != hiddenIDs || interactive != self.interactive {
            self.hitTester = hitTester
            hiddenIDs = hidden
            self.interactive = interactive
            if !interactive { hovered = nil }
            needsDisplay = true
        }
    }

    private var magnification: CGFloat { enclosingScrollView?.magnification ?? 1 }

    // MARK: Drawing

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        let imageRect = bounds

        // Transparency checkerboard behind the vector layer (removed shapes show through)
        // and behind bitmaps with alpha.
        if layerKind == .vector || bitmap?.alphaInfo.hasAlpha == true {
            drawCheckerboard(ctx, in: imageRect.intersection(dirtyRect))
        }

        let image: CGImage? = switch layerKind {
        case .bitmap: bitmap
        case .vector: vector
        case .segmentation: segmentation ?? bitmap
        }
        if let image {
            ctx.saveGState()
            // Show pixels as squares when zoomed in (QA of segmentation / sub-pixel output).
            ctx.interpolationQuality = magnification >= 2 ? .none : .high
            ctx.translateBy(x: 0, y: imageRect.height)
            ctx.scaleBy(x: 1, y: -1)
            ctx.draw(image, in: CGRect(origin: .zero, size: imageRect.size))
            ctx.restoreGState()
        }

        let line = 1.5 / magnification
        // Shapes marked as background: tinted on the bitmap/segmentation layers (they are
        // already gone from the vector render), dashed outline on all layers.
        for id in hiddenIDs {
            guard let shape = hitTester.shape(id), shape.bounds.intersects(dirtyRect) else { continue }
            ctx.saveGState()
            ctx.addPath(shape.path)
            if layerKind != .vector {
                ctx.setFillColor(NSColor.systemRed.withAlphaComponent(0.35).cgColor)
                ctx.fillPath(using: .evenOdd)
                ctx.addPath(shape.path)
            }
            ctx.setStrokeColor(NSColor.systemRed.cgColor)
            ctx.setLineWidth(line)
            ctx.setLineDash(phase: 0, lengths: [4 / magnification, 3 / magnification])
            ctx.strokePath()
            ctx.restoreGState()
        }

        if interactive, let id = hovered, let shape = hitTester.shape(id) {
            ctx.saveGState()
            ctx.addPath(shape.path)
            ctx.setStrokeColor(NSColor.white.cgColor)
            ctx.setLineWidth(line * 2.5)
            ctx.strokePath()
            ctx.addPath(shape.path)
            ctx.setStrokeColor(NSColor.controlAccentColor.cgColor)
            ctx.setLineWidth(line * 1.5)
            ctx.strokePath()
            ctx.restoreGState()
        }
    }

    /// Checkerboard in image coordinates, cells sized so a large image stays cheap
    /// (a pattern colour showed seams under magnification).
    private func drawCheckerboard(_ ctx: CGContext, in rect: CGRect) {
        guard !rect.isEmpty else { return }
        let cell = max(8, (max(bounds.width, bounds.height) / 120).rounded())
        ctx.setFillColor(CGColor(gray: 0.93, alpha: 1))
        ctx.fill(rect)
        let path = CGMutablePath()
        let c0 = Int(floor(rect.minX / cell)), c1 = Int(ceil(rect.maxX / cell))
        let r0 = Int(floor(rect.minY / cell)), r1 = Int(ceil(rect.maxY / cell))
        for r in r0..<r1 {
            for c in c0..<c1 where (r + c) & 1 == 0 {
                path.addRect(CGRect(x: CGFloat(c) * cell, y: CGFloat(r) * cell, width: cell, height: cell))
            }
        }
        ctx.saveGState()
        ctx.clip(to: rect)
        ctx.setFillColor(CGColor(gray: 0.8, alpha: 1))
        ctx.addPath(path)
        ctx.fillPath()
        ctx.restoreGState()
    }

    // MARK: Mouse

    /// SF Symbol eyedropper with the hot spot at the tip (bottom left).
    private static let eyedropperCursor: NSCursor = {
        let config = NSImage.SymbolConfiguration(pointSize: 18, weight: .regular)
        guard let symbol = NSImage(systemSymbolName: "eyedropper", accessibilityDescription: "Eyedropper")?
            .withSymbolConfiguration(config) else { return .crosshair }
        let size = symbol.size
        let image = NSImage(size: size, flipped: false) { rect in
            // White halo so the cursor shows on dark images.
            NSGraphicsContext.current?.cgContext.setShadow(offset: .zero, blur: 2, color: NSColor.white.cgColor)
            symbol.draw(in: rect)
            return true
        }
        return NSCursor(image: image, hotSpot: NSPoint(x: 1, y: size.height - 1))
    }()

    /// Ctrl-click arrives as a right-click on some setups; treat it as an eyedropper blend.
    override func rightMouseDown(with event: NSEvent) {
        guard eyedropper else { return super.rightMouseDown(with: event) }
        let point = convert(event.locationInWindow, from: nil)
        if bounds.contains(point) { onSample?(point, true) }
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect, .cursorUpdate],
                                       owner: self, userInfo: nil))
    }

    override func mouseMoved(with event: NSEvent) {
        guard interactive else { hovered = nil; return }
        hovered = hitTester.region(at: convert(event.locationInWindow, from: nil))
    }

    override func mouseExited(with event: NSEvent) { hovered = nil }

    override func cursorUpdate(with event: NSEvent) { updateCursor() }

    private func updateCursor() {
        if eyedropper && !(dragOrigin != nil && didDrag) {
            Self.eyedropperCursor.set()
        } else if dragOrigin != nil && didDrag {
            NSCursor.closedHand.set()
        } else if interactive && hovered != nil {
            NSCursor.pointingHand.set()
        } else {
            NSCursor.openHand.set()
        }
    }

    override func mouseDown(with event: NSEvent) {
        dragOrigin = event.locationInWindow
        lastDragPoint = event.locationInWindow
        didDrag = false
    }

    override func mouseDragged(with event: NSEvent) {
        guard let origin = dragOrigin, let last = lastDragPoint, let clip = enclosingScrollView?.contentView else { return }
        let p = event.locationInWindow
        if !didDrag, hypot(p.x - origin.x, p.y - origin.y) > 3 {
            didDrag = true
            updateCursor()
        }
        guard didDrag else { return }
        let m = magnification
        var o = clip.bounds.origin
        o.x -= (p.x - last.x) / m
        o.y += (p.y - last.y) / m   // window is y-up, this view is y-down
        clip.scroll(to: clip.constrainBoundsRect(NSRect(origin: o, size: clip.bounds.size)).origin)
        enclosingScrollView?.reflectScrolledClipView(clip)
        lastDragPoint = p
    }

    override func mouseUp(with event: NSEvent) {
        defer { dragOrigin = nil; lastDragPoint = nil; didDrag = false; updateCursor() }
        guard !didDrag else { return }
        let point = convert(event.locationInWindow, from: nil)
        guard bounds.contains(point) else { return }
        if eyedropper {
            onSample?(point, event.modifierFlags.contains(.control))
            return
        }
        onClick?(point)
        if interactive { hovered = hitTester.region(at: point) }
    }
}

private extension CGImageAlphaInfo {
    var hasAlpha: Bool {
        switch self {
        case .none, .noneSkipFirst, .noneSkipLast: false
        default: true
        }
    }
}
