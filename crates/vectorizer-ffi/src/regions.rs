//! Region list for hit testing: each region's compound path (outer outline plus the holes
//! its children cut, as in the cut-out exports) flattened to polylines.
use vectorizer_core::Stage;
use vectorizer_core::export::{self, ExportOptions, StackMode};
use vectorizer_core::pipeline::Pipeline;
use vectorizer_core::types::{Curve, Vec2, VectorGraph};

/// A point in image pixel coordinates (origin top-left, y down).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VZPoint {
    pub x: f64,
    pub y: f64,
}

/// An axis-aligned rectangle in image pixel coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VZRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// One closed polyline: `points[first_point .. first_point + point_count]` of the list
/// (the closing edge back to the first point is implied).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VZPolyline {
    pub first_point: usize,
    pub point_count: usize,
}

/// One region. Its compound path is `polylines[first_polyline .. first_polyline +
/// polyline_count]`: the first is the outer outline, the rest are holes (opposite winding;
/// the nonzero or even-odd rule both give the region's area). Hit-test with either rule.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VZRegion {
    /// Stable until the segmentation re-runs; pass to `vz_pipeline_set_region_hidden`.
    pub id: i32,
    /// Straight RGBA8 fill colour. Regions with alpha <= 10 are not exported (transparent
    /// background).
    pub color: [u8; 4],
    pub num_pixels: u32,
    pub hidden: bool,
    /// Bounding box of the outer outline.
    pub bounds: VZRect,
    pub first_polyline: usize,
    pub polyline_count: usize,
}

/// An owned region list; free with `vz_region_list_free`. The three arrays are flat; a
/// region indexes `polylines`, a polyline indexes `points`. Pointers may be dangling (but
/// non-NULL) when the matching count is zero.
#[repr(C)]
pub struct VZRegionList {
    pub regions: *const VZRegion,
    pub region_count: usize,
    pub polylines: *const VZPolyline,
    pub polyline_count: usize,
    pub points: *const VZPoint,
    pub point_count: usize,
}

/// The graph whose geometry matches the current region ids: the fitted graph if fitting
/// is up to date, else the smoothed graph if smoothing is, else the traced graph.
fn geometry_graph(p: &mut Pipeline) -> Option<&VectorGraph> {
    let stale = p.stale_stages().unwrap_or_else(|_| vec![Stage::Smooth, Stage::Fit]);
    if !stale.contains(&Stage::Fit) && p.fitted_graph().is_some() {
        p.fitted_graph()
    } else if !stale.contains(&Stage::Smooth) && p.smoothed_graph().is_some() {
        p.smoothed_graph()
    } else {
        p.traced_graph()
    }
}

fn point(v: Vec2) -> VZPoint {
    VZPoint { x: v.x, y: v.y }
}

/// Append the flattened `c` (traversed backwards if `reversed`) without its start point.
fn flatten_curve(g: &VectorGraph, c: &Curve, reversed: bool, out: &mut Vec<VZPoint>) {
    match *c {
        Curve::Line { from, to } => out.push(point(g.node(if reversed { from } else { to }).pos)),
        Curve::Cubic { from, to, c1, c2 } => {
            let (p0, p3) = (g.node(from).pos, g.node(to).pos);
            let (p0, c1, c2, p3) = if reversed { (p3, c2, c1, p0) } else { (p0, c1, c2, p3) };
            let len = (c1 - p0).norm() + (c2 - c1).norm() + (p3 - c2).norm();
            // About one sample per pixel of control-polygon length, 1..=32 samples.
            let n = (len.ceil() as usize).clamp(1, 32);
            for i in 1..=n {
                let t = i as f64 / n as f64;
                let u = 1.0 - t;
                let b = p0 * (u * u * u) + c1 * (3.0 * u * u * t) + c2 * (3.0 * u * t * t) + p3 * (t * t * t);
                out.push(point(b));
            }
        }
    }
}

/// Close a subpath: drop the repeated start point and degenerate (< 3 point) loops.
fn finish_subpath(points: &mut Vec<VZPoint>, start: usize) -> usize {
    if points.len() > start + 1 && points.last() == points.get(start) {
        points.pop();
    }
    let n = points.len() - start;
    if n < 3 {
        points.truncate(start);
        0
    } else {
        n
    }
}

/// Owned arrays behind a [`VZRegionList`].
#[derive(Default)]
struct Lists {
    regions: Vec<VZRegion>,
    polylines: Vec<VZPolyline>,
    points: Vec<VZPoint>,
}

fn collect(p: &mut Pipeline) -> Lists {
    let summaries = p.regions();
    let mut lists = Lists::default();
    let Some(g) = geometry_graph(p) else { return lists };
    let opts = ExportOptions { stack_mode: StackMode::CutOuts, stroke_shapes: false };
    let holes = export::compound_paths(g, &opts);
    for s in summaries {
        let r = s.id as usize;
        let first_polyline = lists.polylines.len();
        let mut bounds = VZRect { x: 0.0, y: 0.0, width: 0.0, height: 0.0 };
        if let Some(region) = g.regions.get(r) {
            // Outer outline.
            let curves = export::region_curves(region);
            let start = lists.points.len();
            if let Some(c0) = curves.first() {
                lists.points.push(point(g.node(c0.from_node()).pos));
                for c in curves.iter() {
                    flatten_curve(g, c, false, &mut lists.points);
                }
            }
            let n = finish_subpath(&mut lists.points, start);
            if n > 0 {
                lists.polylines.push(VZPolyline { first_point: start, point_count: n });
                let pts = &lists.points[start..];
                let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                for q in pts {
                    x0 = x0.min(q.x);
                    y0 = y0.min(q.y);
                    x1 = x1.max(q.x);
                    y1 = y1.max(q.y);
                }
                bounds = VZRect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
                // Holes: each loop is stored in the child's order and walked backwards.
                for lp in holes.get(r).into_iter().flatten() {
                    let start = lists.points.len();
                    for (k, cr) in lp.iter().rev().enumerate() {
                        let child = &g.regions[cr.region as usize];
                        let cc = export::region_curves(child);
                        let Some(c) = cc.get(cr.curve) else { continue };
                        if k == 0 {
                            lists.points.push(point(g.node(c.to_node()).pos));
                        }
                        flatten_curve(g, c, true, &mut lists.points);
                    }
                    let n = finish_subpath(&mut lists.points, start);
                    if n > 0 {
                        lists.polylines.push(VZPolyline { first_point: start, point_count: n });
                    }
                }
            }
        }
        lists.regions.push(VZRegion {
            id: s.id as i32,
            color: s.color,
            num_pixels: s.num_pixels,
            hidden: s.hidden,
            bounds,
            first_polyline,
            polyline_count: lists.polylines.len() - first_polyline,
        });
    }
    lists
}

fn leak<T>(v: Vec<T>) -> (*const T, usize) {
    let b = v.into_boxed_slice();
    let n = b.len();
    (Box::into_raw(b).cast::<T>().cast_const(), n)
}

pub(crate) fn build(p: &mut Pipeline) -> VZRegionList {
    let lists = collect(p);
    let (regions, region_count) = leak(lists.regions);
    let (polylines, polyline_count) = leak(lists.polylines);
    let (points, point_count) = leak(lists.points);
    VZRegionList { regions, region_count, polylines, polyline_count, points, point_count }
}

/// # Safety
/// `list` comes from [`build`] (boxed) and has not been freed.
pub(crate) unsafe fn free(list: *mut VZRegionList) {
    // SAFETY: the arrays are leaked boxed slices of exactly these lengths.
    unsafe {
        let l = Box::from_raw(list);
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(l.regions.cast_mut(), l.region_count)));
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(l.polylines.cast_mut(), l.polyline_count)));
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(l.points.cast_mut(), l.point_count)));
    }
}
