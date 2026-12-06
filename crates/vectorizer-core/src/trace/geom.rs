//! Pure geometry predicates.
//!
//! Coordinates are y-down lattice units (pixels). The tolerances and the strict / inclusive
//! choices are intentional and must not be changed: the `0 / ±1 / ±2` return
//! convention of the sign predicates is relied on by the smoother's inversion bookkeeping.

use crate::types::Vec2;

/// Perpendicular-distance tolerance for "point on line" tests (`1e-4`).
pub const PERP_TOL: f64 = 1e-4;
/// Squared-distance tolerance for "point coincides with endpoint" tests (`1e-8`).
pub const COINCIDE_TOL2: f64 = 1e-8;

/// Parameters `(s, t)` of the intersection of the infinite lines through segment
/// A = `p1→p2` and segment B = `p3→p4`, i.e. `p1 + s·A = p3 + t·B`.
///
/// `None` when the lines are exactly parallel (`cross(A, B) == 0`).
pub fn intersection_params(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Option<(f64, f64)> {
    let a = p2 - p1;
    let b = p4 - p3;
    let den = b.y * a.x - b.x * a.y;
    if den == 0.0 {
        return None;
    }
    let d = p1 - p3;
    let s = (b.x * d.y - b.y * d.x) / den;
    let t = (a.x * d.y - d.x * a.y) / den;
    Some((s, t))
}

/// The point `p1 + s·A` on the line through A, together with
/// whether the two segments properly cross (`0 < s < 1 && 0 < t < 1`, strict: touching
/// endpoints do not count). `None` when parallel .
pub fn find_intersection(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> Option<(Vec2, bool)> {
    let (s, t) = intersection_params(p1, p2, p3, p4)?;
    let hit = 0.0 < s && s < 1.0 && 0.0 < t && t < 1.0;
    Some((p1 + (p2 - p1) * s, hit))
}

/// Strict proper crossing of segments `p1→p2` and `p3→p4`.
pub fn is_intersection(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> bool {
    matches!(find_intersection(p1, p2, p3, p4), Some((_, true)))
}

/// Whether `p` lies on the segment `s→e`. `u` is the caller-supplied unit direction `s→e`
/// (left unnormalised by callers when the segment has zero length).
///
/// True when `p` is within [`PERP_TOL`] of the line and either coincides with an endpoint
/// (squared distance < [`COINCIDE_TOL2`]) or projects into `[0, |e − s|]`. For a negative
/// projection only endpoint coincidence counts.
pub fn is_point_on_line_segment(p: Vec2, s: Vec2, e: Vec2, u: Vec2) -> bool {
    let d = p - s;
    let perp = (d.y * u.x - d.x * u.y).abs();
    if perp >= PERP_TOL {
        return false;
    }
    let t = u.y * d.y + u.x * d.x;
    let near_e = (p - e).norm2() < COINCIDE_TOL2;
    let near_s = (p - s).norm2() < COINCIDE_TOL2;
    if t >= 0.0 { near_e || near_s || t <= (e - s).norm() } else { near_s || near_e }
}

/// Unit vector, or the input unchanged when its length is zero .
fn unit_or_self(v: Vec2) -> Vec2 {
    let n = v.norm();
    if n > 0.0 { v / n } else { v }
}

/// Cross-product sign for segments A = `p1→p2`, B = `p3→p4`.
///
/// Returns `0` (parallel or no contact), `±1` (an endpoint of one segment lies on the other,
/// within the tolerances: touch / T-junction / shared endpoint) or `±2` (strict proper
/// crossing). The sign is the sign of `cross(A, B)` (`+1` when `cross ≥ 0`, never reached
/// for `cross == 0`).
pub fn cross_product_sign(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2) -> i32 {
    let a = p2 - p1;
    let b = p4 - p3;
    let mut c = b.y * a.x - b.x * a.y;
    if c == 0.0 {
        return 0;
    }
    let sg = if c < 0.0 { -1 } else { 1 };
    let ua = unit_or_self(a);
    let ub = unit_or_self(b);
    if is_point_on_line_segment(p1, p3, p4, ub)
        || is_point_on_line_segment(p2, p3, p4, ub)
        || is_point_on_line_segment(p3, p1, p2, ua)
        || is_point_on_line_segment(p4, p1, p2, ua)
    {
        return sg;
    }
    let d = p1 - p3;
    let mut u = b.x * d.y - b.y * d.x;
    let mut v = a.x * d.y - a.y * d.x;
    if c < 0.0 {
        c = -c;
        u = -u;
        v = -v;
    }
    if u <= 0.0 || c <= v {
        return 0;
    }
    if u < c && 0.0 < v { 2 * sg } else { 0 }
}

/// Project `p` onto the unit circle around `center` (unchanged offset when it is the centre).
fn to_unit_circle(p: Vec2, center: Vec2) -> Vec2 {
    unit_or_self(p - center)
}

/// Like [`cross_product_sign`] on the unit circle: every point is translated by
/// `-center` and normalised (when non-zero), then [`cross_product_sign`] is applied.
/// Tests whether two wedges sharing the node `center` interleave.
pub fn cross_product_sign_on_unit_circle(p1: Vec2, p2: Vec2, p3: Vec2, p4: Vec2, center: Vec2) -> i32 {
    cross_product_sign(
        to_unit_circle(p1, center),
        to_unit_circle(p2, center),
        to_unit_circle(p3, center),
        to_unit_circle(p4, center),
    )
}

/// Cross-product sign of a ray from `p` along `d` (not normalised)
/// against segment `s0→s1`. Returns `0`, `±1` (the ray's line passes within [`PERP_TOL`]
/// of a segment endpoint, measured with the unnormalised `d`) or `±2`
/// (proper crossing). Sign = sign of `cross(d, s1 − s0)`.
pub fn ray_cross_product_sign(p: Vec2, d: Vec2, s0: Vec2, s1: Vec2) -> i32 {
    let e = s1 - s0;
    let c = d.cross(e);
    if c == 0.0 {
        return 0;
    }
    if d.cross(s1 - p).abs() < PERP_TOL || d.cross(s0 - p).abs() < PERP_TOL {
        return if c > 0.0 { 1 } else { -1 };
    }
    let ps = p - s0;
    let ee = e.x * ps.y - e.y * ps.x;
    let g = d.cross(ps);
    if c <= 0.0 {
        if c < g && ee <= 0.0 && g < 0.0 {
            return -2;
        }
    } else if g < c && ee >= 0.0 && g > 0.0 {
        return 2;
    }
    0
}

/// Inside normal at `cur` given its loop neighbours. The sign convention is fixed and not
/// verified against orientation; the result is normalised when non-zero.
pub fn inside_normal(prev: Vec2, cur: Vec2, next: Vec2) -> Vec2 {
    let u = (prev - cur).normalized();
    let v = (next - cur).normalized();
    let mut n = Vec2::new(u.y - v.y, v.x - u.x);
    let s = u + v;
    if n.norm2() < s.norm2() {
        n = if u.x * v.y - u.y * v.x > 0.0 { -s } else { s };
    }
    unit_or_self(n)
}

/// Point-in-polygon test on a closed polygon: even–odd ray cast towards +x with half-open
/// edge rule (`prev.y <= y < cur.y` or `cur.y <= y < prev.y`).
pub fn is_inside_polygon(points: &[Vec2], p: Vec2) -> bool {
    let n = points.len();
    if n == 0 {
        return false;
    }
    let mut inside = false;
    let mut prev = points[n - 1];
    for &cur in points {
        let spans = (prev.y <= p.y && p.y < cur.y) || (cur.y <= p.y && p.y < prev.y);
        if spans && prev.y != cur.y {
            let x_cross = prev.x + (p.y - prev.y) * (cur.x - prev.x) / (cur.y - prev.y);
            if p.x < x_cross {
                inside = !inside;
            }
        }
        prev = cur;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn strict_intersection() {
        assert!(is_intersection(v(0., 0.), v(2., 2.), v(0., 2.), v(2., 0.)));
        let (p, hit) = find_intersection(v(0., 0.), v(2., 2.), v(0., 2.), v(2., 0.)).unwrap();
        assert!(hit);
        assert!((p - v(1., 1.)).norm() < 1e-12);
        // Touching at an endpoint is not an intersection.
        assert!(!is_intersection(v(0., 0.), v(1., 1.), v(1., 1.), v(2., 0.)));
        // Parallel.
        assert!(find_intersection(v(0., 0.), v(1., 0.), v(0., 1.), v(1., 1.)).is_none());
        // Non-meeting segments still report the line point.
        let (p, hit) = find_intersection(v(0., 0.), v(1., 0.), v(3., -1.), v(3., 1.)).unwrap();
        assert!(!hit);
        assert!((p - v(3., 0.)).norm() < 1e-12);
    }

    #[test]
    fn cross_sign_cases() {
        // A = +x, B = +y: cross(A,B) = 1 > 0.
        assert_eq!(cross_product_sign(v(-1., 0.), v(1., 0.), v(0., -1.), v(0., 1.)), 2);
        assert_eq!(cross_product_sign(v(-1., 0.), v(1., 0.), v(0., 1.), v(0., -1.)), -2);
        // T-junction: P3 lies on A.
        assert_eq!(cross_product_sign(v(-1., 0.), v(1., 0.), v(0., 0.), v(0., 1.)), 1);
        // Shared endpoint.
        assert_eq!(cross_product_sign(v(0., 0.), v(1., 0.), v(1., 0.), v(1., -1.)), -1);
        // Disjoint.
        assert_eq!(cross_product_sign(v(0., 0.), v(1., 0.), v(5., -1.), v(5., 1.)), 0);
        // Parallel.
        assert_eq!(cross_product_sign(v(0., 0.), v(1., 0.), v(0., 0.), v(2., 0.)), 0);
        // Within tolerance of touching.
        assert_eq!(cross_product_sign(v(-1., 0.), v(1., 0.), v(0., 0.5e-4), v(0., 1.)), 1);
    }

    #[test]
    fn unit_circle_variant_tests_wedge_interleave() {
        let c = v(0., 0.);
        // Edges a→c→b and d→c→e around the shared node c; directions interleave.
        assert_eq!(cross_product_sign_on_unit_circle(v(-3., 0.), v(5., 0.), v(0., -2.), v(0., 4.), c).abs(), 2);
        assert_eq!(cross_product_sign_on_unit_circle(v(-3., 0.), v(0., -5.), v(4., 1.), v(7., 2.), c), 0);
    }

    #[test]
    fn point_on_segment() {
        let s = v(0., 0.);
        let e = v(2., 0.);
        let u = v(1., 0.);
        assert!(is_point_on_line_segment(v(1., 0.), s, e, u));
        assert!(is_point_on_line_segment(v(2., 0.), s, e, u));
        assert!(!is_point_on_line_segment(v(2.5, 0.), s, e, u));
        assert!(!is_point_on_line_segment(v(-0.5, 0.), s, e, u));
        assert!(is_point_on_line_segment(v(-1e-5, 0.), s, e, u));
        assert!(!is_point_on_line_segment(v(1., 1e-3), s, e, u));
    }

    #[test]
    fn ray_sign() {
        assert_eq!(ray_cross_product_sign(v(0., 0.), v(1., 0.), v(2., -1.), v(2., 1.)), 2);
        assert_eq!(ray_cross_product_sign(v(0., 0.), v(1., 0.), v(2., 1.), v(2., -1.)), -2);
        assert_eq!(ray_cross_product_sign(v(0., 0.), v(1., 0.), v(-2., -1.), v(-2., 1.)), 0);
        assert_eq!(ray_cross_product_sign(v(0., 0.), v(1., 0.), v(2., 0.), v(2., 1.)), 1);
    }

    #[test]
    fn polygon_inside() {
        let sq = [v(0., 0.), v(2., 0.), v(2., 2.), v(0., 2.)];
        assert!(is_inside_polygon(&sq, v(1., 1.)));
        assert!(!is_inside_polygon(&sq, v(3., 1.)));
    }

    #[test]
    fn inside_normal_is_unit() {
        let n = inside_normal(v(0., 0.), v(1., 0.), v(1., 1.));
        assert!((n.norm() - 1.0).abs() < 1e-12);
    }
}
