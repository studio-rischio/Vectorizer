import CoreGraphics

/// Click → region lookup over the engine's flattened compound paths (even-odd, so holes
/// do not hit). When several regions contain the point (stacked output), the one with the
/// smallest bounding box wins: that is the shape drawn on top / the one the user sees.
///
/// `@unchecked Sendable`: the only non-Sendable members are `CGPath`s, which are immutable
/// copies made in `init` and never mutated; immutable CGPath is thread-safe.
public struct RegionHitTester: @unchecked Sendable {
    public struct Shape: @unchecked Sendable {
        public let id: Int32
        public let bounds: CGRect
        public let path: CGPath
        public let area: CGFloat
    }

    public let shapes: [Shape]

    public init(regions: [Region]) {
        shapes = regions.map { r in
            let p = CGMutablePath()
            for line in r.polylines where line.count > 2 {
                p.addLines(between: line)
                p.closeSubpath()
            }
            return Shape(id: r.id, bounds: r.bounds, path: p.copy() ?? p, area: r.bounds.width * r.bounds.height)
        }
    }

    public static let empty = RegionHitTester(regions: [])

    /// `point` in image pixel coordinates.
    public func region(at point: CGPoint) -> Int32? {
        var best: Shape?
        for s in shapes where s.bounds.insetBy(dx: -0.5, dy: -0.5).contains(point) {
            guard s.path.contains(point, using: .evenOdd) else { continue }
            if best == nil || s.area < best!.area { best = s }
        }
        return best?.id
    }

    public func shape(_ id: Int32) -> Shape? { shapes.first { $0.id == id } }
}
