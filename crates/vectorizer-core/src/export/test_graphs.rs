//! Hand-built vector graphs for the exporter tests.
use std::collections::HashMap;

use crate::types::{ContourElement, Curve, Node, NodeId, Region, RegionId, Rgba8, Vec2, VectorGraph};

pub const RED: Rgba8 = [200, 30, 40, 255];
pub const BLUE: Rgba8 = [20, 40, 220, 255];
pub const GREEN: Rgba8 = [30, 180, 60, 255];

/// Builds a graph on the corner lattice, sharing nodes by position.
pub struct Builder {
    pub g: VectorGraph,
    ids: HashMap<(i64, i64), NodeId>,
}

impl Builder {
    pub fn new(width: u32, height: u32) -> Self {
        Self { g: VectorGraph { width, height, ..Default::default() }, ids: HashMap::new() }
    }

    pub fn node(&mut self, x: f64, y: f64) -> NodeId {
        let key = ((x * 1024.0).round() as i64, (y * 1024.0).round() as i64);
        let nodes = &mut self.g.nodes;
        *self.ids.entry(key).or_insert_with(|| {
            let p = Vec2::new(x, y);
            nodes.push(Node { pos: p, pos0: p, ..Default::default() });
            (nodes.len() - 1) as NodeId
        })
    }

    /// Adds a region whose loop visits `pts` (clockwise on screen). `others[i]` is the
    /// region across the edge ENDING at `pts[i]` (from `pts[i-1]`, cyclic).
    pub fn region(
        &mut self,
        color: Rgba8,
        pts: &[(f64, f64)],
        others: &[Option<RegionId>],
        enclosing: Option<RegionId>,
    ) -> RegionId {
        assert_eq!(pts.len(), others.len());
        let loop_nodes: Vec<NodeId> = pts.iter().map(|&(x, y)| self.node(x, y)).collect();
        let elements = others.iter().map(|&o| ContourElement { other_region: o, flags: 0, span: 1 }).collect();
        let mut r = Region { color, loop_nodes, elements, enclosing, palette_index: -1, ..Default::default() };
        r.area = self.g.loop_area(&r);
        self.g.regions.push(r);
        (self.g.regions.len() - 1) as RegionId
    }
}

/// One `Curve::Line` per loop edge, as the fitter would produce for a polygon.
pub fn loop_lines(r: &Region) -> Vec<Curve> {
    let l = &r.loop_nodes;
    (0..l.len()).map(|i| Curve::Line { from: l[i], to: l[(i + 1) % l.len()] }).collect()
}

/// One straight-looking `Curve::Cubic` per loop edge (control points at 1/3 and 2/3).
pub fn loop_cubics(g: &VectorGraph, r: &Region) -> Vec<Curve> {
    loop_lines(r)
        .into_iter()
        .map(|c| {
            let (a, b) = (g.node(c.from_node()).pos, g.node(c.to_node()).pos);
            Curve::Cubic { from: c.from_node(), to: c.to_node(), c1: a + (b - a) / 3.0, c2: a + (b - a) * (2.0 / 3.0) }
        })
        .collect()
}

/// Square with corners (x0, y0)–(x1, y1), clockwise on screen, starting top-left.
pub fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> [(f64, f64); 4] {
    [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
}

/// 10×10 canvas: region 0 (red) fills it; region 1 (blue, fitted as cubics) is an island
/// (3,3)–(7,7); region 2 (green, hidden, lines) is an island (1,1)–(2,2). Region 0 has lines.
pub fn hole_graph() -> VectorGraph {
    let mut b = Builder::new(10, 10);
    let r0 = b.region(RED, &square(0.0, 0.0, 10.0, 10.0), &[None; 4], None);
    b.region(BLUE, &square(3.0, 3.0, 7.0, 7.0), &[Some(r0); 4], Some(r0));
    b.region(GREEN, &square(1.0, 1.0, 2.0, 2.0), &[Some(r0); 4], Some(r0));
    let mut g = b.g;
    g.regions[0].curves = loop_lines(&g.regions[0]);
    g.regions[1].curves = loop_cubics(&g, &g.regions[1]);
    g.regions[2].curves = loop_lines(&g.regions[2]);
    g.regions[2].hidden = true;
    g
}
