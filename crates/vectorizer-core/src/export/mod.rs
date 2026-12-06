//! Stage 7: export.
//!
//! All writers share one front end:
//!
//! 1. [`compound_paths`] rebuilds the hole table:
//!    for every region R, the boundary pieces of its direct children (regions whose
//!    `enclosing` is R) that border R, linked into closed loops by shared vertex ids.
//! 2. [`plan`] resolves curves to coordinates and orders the shapes: region order for
//!    [`StackMode::Stack`] / [`StackMode::CutOuts`], colour groups in order of first
//!    appearance for [`StackMode::CutOutsGrouped`]. Every
//!    region's outline is its own `Region::curves` in stored order; each hole loop is the
//!    child's boundary traversed backwards, so outer and hole windings are opposite and the
//!    nonzero fill rule (the only one any format uses) leaves the hole empty.
//! 3. The format writers ([`svg`], [`pdf`], [`png`]) walk the plan, applying their own alpha
//!    gate ([`MIN_ALPHA_SVG_PDF`]) and coordinate convention (SVG/PNG raw pixels, PDF y-up).
//!
//! Hidden regions (`Region::hidden`) are omitted, but their parents
//! still cut a hole for them, and in grouped mode their colour group is still opened and
//! closed (an empty `<g>` in SVG).
//!
//! When a region has no fitted curves yet (`Region::curves` empty), its loop is exported as
//! straight lines between consecutive loop nodes, i.e. the unfitted polygon.
pub mod pdf;
pub mod png;
pub mod svg;

use std::borrow::Cow;
use std::collections::HashMap;

use crate::Result;
use crate::types::{Curve, Region, RegionId, Rgba8, RgbaImage, Vec2, VectorGraph};

/// How overlapping regions are written: stacked, as cut-outs, or as cut-outs grouped by
/// colour (default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackMode {
    Stack,
    CutOuts,
    CutOutsGrouped,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportOptions {
    pub stack_mode: StackMode,
    /// Stroke each shape in its own colour at width 0.09375 (seam defence). Default: off.
    pub stroke_shapes: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { stack_mode: StackMode::CutOutsGrouped, stroke_shapes: false }
    }
}

/// Regions are written by SVG and PDF only when `alpha > MIN_ALPHA_SVG_PDF`.
/// The PNG renderer uses the same gate so that it matches the SVG.
pub const MIN_ALPHA_SVG_PDF: u8 = 10;

/// Stroke width used when [`ExportOptions::stroke_shapes`] is set, in output units.
pub const STROKE_WIDTH: f64 = 0.09375;

/// Write `graph` as an SVG document.
pub fn svg(graph: &VectorGraph, opts: &ExportOptions) -> Result<String> {
    svg::write(graph, opts)
}
/// Write `graph` as an uncompressed PDF 1.4 file.
pub fn pdf(graph: &VectorGraph, opts: &ExportOptions) -> Result<Vec<u8>> {
    pdf::write(graph, opts)
}
/// Render `graph` to RGBA at `scale` output pixels per graph unit, over transparent.
pub fn png(graph: &VectorGraph, opts: &ExportOptions, scale: f64) -> Result<RgbaImage> {
    png::render(graph, opts, scale)
}

// ---------------------------------------------------------------- hole table

/// One boundary curve of a region: `graph.regions[region]`'s curve number `curve`
/// (index into `Region::curves`, or into the implicit line list of an unfitted loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CurveRef {
    pub region: RegionId,
    pub curve: usize,
}

/// A hole loop as stored in the hole table: child curves in the CHILD's traversal order,
/// chained so that each curve ends where the next begins. Writers emit it backwards.
pub type HoleLoop = Vec<CurveRef>;

/// The hole table, indexed by region.
///
/// For each region R and each direct child C (`C.enclosing == Some(R)`, ascending ids), the
/// runs of consecutive curves of C whose neighbour across the curve is R are collected; runs
/// are linked into loops where the first curve of run b starts at the vertex where the last
/// curve of run a ends (one successor per run, the last match wins). Children that touch
/// each other therefore produce a single hole loop around the whole cluster. Hidden children
/// are included: the parent still cuts their hole.
///
/// Open chains of runs are kept, so that no boundary piece is lost.
///
/// In [`StackMode::Stack`] no holes are written and every entry is empty.
pub fn compound_paths(graph: &VectorGraph, opts: &ExportOptions) -> Vec<Vec<HoleLoop>> {
    let n = graph.regions.len();
    let mut table = vec![Vec::new(); n];
    if opts.stack_mode == StackMode::Stack {
        return table;
    }
    let mut children: Vec<Vec<RegionId>> = vec![Vec::new(); n];
    for (i, r) in graph.regions.iter().enumerate() {
        if let Some(p) = r.enclosing.filter(|&p| (p as usize) < n && p as usize != i) {
            children[p as usize].push(i as RegionId);
        }
    }
    for (parent, kids) in children.iter().enumerate() {
        if kids.is_empty() {
            continue;
        }
        let parent = parent as RegionId;
        // Runs of (child curve ref, from vertex, to vertex).
        let mut runs: Vec<Vec<(CurveRef, u32, u32)>> = Vec::new();
        for &child in kids {
            let region = &graph.regions[child as usize];
            let curves = region_curves(region);
            let nbrs = curve_neighbours(region, &curves);
            let mut run: Vec<(CurveRef, u32, u32)> = Vec::new();
            for (k, (c, nb)) in curves.iter().zip(&nbrs).enumerate() {
                if *nb == Some(parent) {
                    run.push((CurveRef { region: child, curve: k }, c.from_node(), c.to_node()));
                } else if !run.is_empty() {
                    runs.push(std::mem::take(&mut run));
                }
            }
            if !run.is_empty() {
                runs.push(run);
            }
        }
        // One successor per run; the last match wins (self-links allowed).
        let succ: Vec<Option<usize>> = runs
            .iter()
            .map(|a| {
                let end = a.last().map(|e| e.2);
                runs.iter().rposition(|b| b.first().map(|e| e.1) == end)
            })
            .collect();
        let mut visited = vec![false; runs.len()];
        for start in 0..runs.len() {
            let mut cur = Some(start);
            let mut lp: HoleLoop = Vec::new();
            while let Some(i) = cur.filter(|&i| !visited[i]) {
                visited[i] = true;
                lp.extend(runs[i].iter().map(|e| e.0));
                cur = succ[i];
            }
            if !lp.is_empty() {
                table[parent as usize].push(lp);
            }
        }
    }
    table
}

/// The curves of a region in traversal order: its fitted curves, or, before fitting, one
/// [`Curve::Line`] per loop edge (`loop_nodes[i] → loop_nodes[i + 1]`, cyclic).
pub fn region_curves(region: &Region) -> Cow<'_, [Curve]> {
    if !region.curves.is_empty() {
        return Cow::Borrowed(&region.curves);
    }
    let l = &region.loop_nodes;
    let n = l.len();
    if n < 2 {
        return Cow::Owned(Vec::new());
    }
    Cow::Owned((0..n).map(|i| Curve::Line { from: l[i], to: l[(i + 1) % n] }).collect())
}

/// Region across each curve: the
/// `other_region` of the first loop edge the curve covers. Curves are located on the loop by
/// walking it in order; a curve whose start node is not on the loop gets `None`.
fn curve_neighbours(region: &Region, curves: &[Curve]) -> Vec<Option<RegionId>> {
    let l = &region.loop_nodes;
    let n = l.len();
    let find = |node: u32, start: usize, offsets: std::ops::Range<usize>| {
        offsets.map(|o| (start + o) % n).find(|&p| l[p] == node)
    };
    let mut pos: Option<usize> = None;
    curves
        .iter()
        .map(|c| {
            if n == 0 {
                return None;
            }
            let p = find(c.from_node(), pos.unwrap_or(0), 0..n);
            pos = p.and_then(|p| find(c.to_node(), p, 1..n + 1));
            p.and_then(|p| region.elements.get((p + 1) % n)).and_then(|e| e.other_region)
        })
        .collect()
}

// ---------------------------------------------------------------- resolved geometry

/// A boundary primitive with resolved coordinates, in drawing order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Segment {
    Line { p0: Vec2, p1: Vec2 },
    Cubic { p0: Vec2, c1: Vec2, c2: Vec2, p3: Vec2 },
}

impl Segment {
    fn from_curve(graph: &VectorGraph, c: &Curve) -> Segment {
        match *c {
            Curve::Line { from, to } => Segment::Line { p0: graph.node(from).pos, p1: graph.node(to).pos },
            Curve::Cubic { from, to, c1, c2 } => {
                Segment::Cubic { p0: graph.node(from).pos, c1, c2, p3: graph.node(to).pos }
            }
        }
    }
    /// The same geometry traversed in the opposite direction.
    pub fn reversed(self) -> Segment {
        match self {
            Segment::Line { p0, p1 } => Segment::Line { p0: p1, p1: p0 },
            Segment::Cubic { p0, c1, c2, p3 } => Segment::Cubic { p0: p3, c1: c2, c2: c1, p3: p0 },
        }
    }
    pub fn start(&self) -> Vec2 {
        match *self {
            Segment::Line { p0, .. } | Segment::Cubic { p0, .. } => p0,
        }
    }
    pub fn end(&self) -> Vec2 {
        match *self {
            Segment::Line { p1, .. } => p1,
            Segment::Cubic { p3, .. } => p3,
        }
    }
}

/// One written shape: the outer outline followed by its hole loops. Each subpath starts
/// with a moveto to the first segment's start; a single close ends the whole compound path.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub region: RegionId,
    pub color: Rgba8,
    /// `subpaths[0]` is the outer outline; the rest are holes (opposite winding).
    pub subpaths: Vec<Vec<Segment>>,
}

impl Shape {
    pub fn has_holes(&self) -> bool {
        self.subpaths.len() > 1
    }
}

/// A run of shapes written together. In [`StackMode::CutOutsGrouped`] this is a colour
/// group (`grouped == true`: `<g>` in SVG, one fill per group in PDF); otherwise every
/// region forms its own ungrouped entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeGroup {
    pub color: Rgba8,
    pub grouped: bool,
    /// Visible members only; may be empty when every member is hidden.
    pub shapes: Vec<Shape>,
}

/// Everything a writer needs, in write order.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportPlan {
    /// Canvas size in pixels (the point size is the same since the scale is 1).
    pub width: u32,
    pub height: u32,
    pub groups: Vec<ShapeGroup>,
}

impl ExportPlan {
    /// Groups that pass a writer's alpha gate (`alpha > min_alpha`).
    pub fn visible_groups(&self, min_alpha: u8) -> impl Iterator<Item = &ShapeGroup> {
        self.groups.iter().filter(move |g| g.color[3] > min_alpha)
    }
}

/// The canvas is the rounded maximum node coordinate (compare first, then round, per axis).
pub fn canvas_size(graph: &VectorGraph) -> (u32, u32) {
    let (mut w, mut h) = (0i64, 0i64);
    for n in &graph.nodes {
        if (w as f64) < n.pos.x {
            w = (n.pos.x + 0.5) as i64;
        }
        if (h as f64) < n.pos.y {
            h = (n.pos.y + 0.5) as i64;
        }
    }
    (w.clamp(0, u32::MAX as i64) as u32, h.clamp(0, u32::MAX as i64) as u32)
}

/// Builds the write order and resolved geometry for `graph`.
pub fn plan(graph: &VectorGraph, opts: &ExportOptions) -> ExportPlan {
    let holes = compound_paths(graph, opts);
    let shape = |r: usize| -> Option<Shape> {
        let region = &graph.regions[r];
        if region.hidden {
            return None;
        }
        let outer: Vec<Segment> = region_curves(region).iter().map(|c| Segment::from_curve(graph, c)).collect();
        if outer.is_empty() {
            return None;
        }
        let mut subpaths = vec![outer];
        for lp in &holes[r] {
            // Stored in the child's order; written backwards with each piece reversed.
            let sub: Vec<Segment> = lp
                .iter()
                .rev()
                .map(|cr| {
                    let child = &graph.regions[cr.region as usize];
                    Segment::from_curve(graph, &region_curves(child)[cr.curve]).reversed()
                })
                .collect();
            subpaths.push(sub);
        }
        Some(Shape { region: r as RegionId, color: region.color, subpaths })
    };

    let groups = if opts.stack_mode == StackMode::CutOutsGrouped {
        // Group by the 32-bit colour in order of first appearance; members stay ascending.
        let mut index: HashMap<Rgba8, usize> = HashMap::new();
        let mut order: Vec<(Rgba8, Vec<usize>)> = Vec::new();
        for (i, r) in graph.regions.iter().enumerate() {
            let g = *index.entry(r.color).or_insert_with(|| {
                order.push((r.color, Vec::new()));
                order.len() - 1
            });
            order[g].1.push(i);
        }
        order
            .into_iter()
            .map(|(color, members)| ShapeGroup {
                color,
                grouped: true,
                shapes: members.into_iter().filter_map(shape).collect(),
            })
            .collect()
    } else {
        (0..graph.regions.len())
            .map(|r| ShapeGroup { color: graph.regions[r].color, grouped: false, shapes: shape(r).into_iter().collect() })
            .collect()
    };
    let (width, height) = canvas_size(graph);
    ExportPlan { width, height, groups }
}

#[cfg(test)]
pub(crate) mod test_graphs;
#[cfg(test)]
mod tests;
