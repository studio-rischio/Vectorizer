//! Shared data types.
//!
//! Conventions:
//! * images are row-major, origin top-left, y down;
//! * the vector graph lives on the pixel-corner lattice: node (x, y) is the top-left corner
//!   of pixel (x, y), x ∈ [0, W], y ∈ [0, H], f64, no half-pixel shift;
//! * region loops have the region on their right (clockwise on screen, positive shoelace area);
//! * holes are not loops: `Region::enclosing` names the containing region (stacked model).

use std::ops::{Add, AddAssign, Div, Index, IndexMut, Mul, Neg, Sub, SubAssign};

// ---------------------------------------------------------------- colours and images

/// 8-bit RGBA, in that byte order.
pub type Rgba8 = [u8; 4];

/// Float RGBA in [0, 1].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color4 {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color4 {
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }
    pub fn from_rgba8(c: Rgba8) -> Self {
        Self::new(c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0)
    }
    pub fn to_rgba8(self) -> Rgba8 {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [q(self.r), q(self.g), q(self.b), q(self.a)]
    }
    pub fn as_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
    /// Squared Euclidean distance over all four channels.
    pub fn dist2(self, o: Color4) -> f32 {
        let d = [self.r - o.r, self.g - o.g, self.b - o.b, self.a - o.a];
        d.iter().map(|x| x * x).sum()
    }
}

/// 8-bit RGBA raster.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// `width * height` pixels, row-major.
    pub pixels: Vec<Rgba8>,
}

impl RgbaImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, pixels: vec![[0, 0, 0, 0]; (width as usize) * (height as usize)] }
    }
    pub fn filled(width: u32, height: u32, c: Rgba8) -> Self {
        Self { width, height, pixels: vec![c; (width as usize) * (height as usize)] }
    }
    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        debug_assert!(x < self.width && y < self.height);
        (y as usize) * (self.width as usize) + x as usize
    }
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> Rgba8 {
        self.pixels[self.idx(x, y)]
    }
    #[inline]
    pub fn set(&mut self, x: u32, y: u32, c: Rgba8) {
        let i = self.idx(x, y);
        self.pixels[i] = c;
    }
    pub fn len(&self) -> usize {
        self.pixels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }
    pub fn has_alpha(&self) -> bool {
        self.pixels.iter().any(|p| p[3] != 255)
    }
}

// ---------------------------------------------------------------- segmentation

/// Per-pixel segment labels. `-1` = unassigned.
#[derive(Clone, Debug, PartialEq)]
pub struct LabelMap {
    pub width: u32,
    pub height: u32,
    pub labels: Vec<i32>,
}

impl LabelMap {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, labels: vec![-1; (width as usize) * (height as usize)] }
    }
    #[inline]
    pub fn idx(&self, x: u32, y: u32) -> usize {
        (y as usize) * (self.width as usize) + x as usize
    }
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> i32 {
        self.labels[self.idx(x, y)]
    }
    #[inline]
    pub fn set(&mut self, x: u32, y: u32, v: i32) {
        let i = self.idx(x, y);
        self.labels[i] = v;
    }
    pub fn max_label(&self) -> i32 {
        self.labels.iter().copied().max().unwrap_or(-1)
    }
}

/// Running statistics for one segment .
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SegmentStats {
    pub num_pixels: u32,
    /// Sum of the four channels in [0, 1] units over all member pixels.
    pub color_sum: [f64; 4],
    /// Index into the palette, or -1 when the segment uses its mean colour.
    pub palette_index: i32,
}

impl SegmentStats {
    pub fn mean_color(&self) -> Color4 {
        if self.num_pixels == 0 {
            return Color4::default();
        }
        let n = self.num_pixels as f64;
        Color4::new(
            (self.color_sum[0] / n) as f32,
            (self.color_sum[1] / n) as f32,
            (self.color_sum[2] / n) as f32,
            (self.color_sum[3] / n) as f32,
        )
    }
}

/// Output of the segmentation stage and input to the tracer.
#[derive(Clone, Debug, PartialEq)]
pub struct Segmentation {
    pub labels: LabelMap,
    /// Indexed by label. Length = max_label + 1.
    pub segments: Vec<SegmentStats>,
    /// Palette the segments refer to via `palette_index` (may be empty).
    pub palette: Palette,
}

impl Segmentation {
    /// Display colour of a segment: palette colour when `palette_index >= 0`, else rounded mean.
    pub fn segment_color(&self, label: usize) -> Rgba8 {
        let s = &self.segments[label];
        if s.palette_index >= 0 {
            self.palette.colors[s.palette_index as usize].to_rgba8()
        } else {
            s.mean_color().to_rgba8()
        }
    }
}

// ---------------------------------------------------------------- palette

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Palette {
    pub colors: Vec<Color4>,
}

impl Palette {
    pub fn len(&self) -> usize {
        self.colors.len()
    }
    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }
    /// Index of the nearest colour by squared RGBA distance; ties keep the lowest index.
    pub fn nearest(&self, c: Color4) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, p) in self.colors.iter().enumerate() {
            let d = p.dist2(c);
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(i, _)| i)
    }
}

/// One candidate palette with its scores.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteCandidate {
    pub palette: Palette,
    /// `log10(Σ squared RGBA error over pixels + 1)`;
    /// the classifier's tree thresholds are in these log units.
    pub distortion: f64,
    /// `distortion + (k − 2) · cost_per_color` (lower is better).
    pub score: f64,
}

// ---------------------------------------------------------------- geometry

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn dot(self, o: Vec2) -> f64 {
        self.x * o.x + self.y * o.y
    }
    /// z-component of the 2-D cross product.
    pub fn cross(self, o: Vec2) -> f64 {
        self.x * o.y - self.y * o.x
    }
    pub fn norm2(self) -> f64 {
        self.dot(self)
    }
    pub fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
    pub fn normalized(self) -> Vec2 {
        let n = self.norm();
        if n == 0.0 { Vec2::ZERO } else { self / n }
    }
    /// Rotate 90° counter-clockwise in a y-up frame: (x, y) → (-y, x).
    pub fn perp(self) -> Vec2 {
        Vec2::new(-self.y, self.x)
    }
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f64> for Vec2 {
    type Output = Vec2;
    fn mul(self, s: f64) -> Vec2 {
        Vec2::new(self.x * s, self.y * s)
    }
}
impl Mul<Vec2> for f64 {
    type Output = Vec2;
    fn mul(self, v: Vec2) -> Vec2 {
        v * self
    }
}
impl Div<f64> for Vec2 {
    type Output = Vec2;
    fn div(self, s: f64) -> Vec2 {
        Vec2::new(self.x / s, self.y / s)
    }
}
impl Neg for Vec2 {
    type Output = Vec2;
    fn neg(self) -> Vec2 {
        Vec2::new(-self.x, -self.y)
    }
}
impl AddAssign for Vec2 {
    fn add_assign(&mut self, o: Vec2) {
        self.x += o.x;
        self.y += o.y;
    }
}
impl SubAssign for Vec2 {
    fn sub_assign(&mut self, o: Vec2) {
        self.x -= o.x;
        self.y -= o.y;
    }
}

// ---------------------------------------------------------------- vector graph

pub type NodeId = u32;
pub type RegionId = u32;

/// Node classification from the tracer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NodeKind {
    /// Ordinary boundary vertex; free to move during smoothing.
    #[default]
    Interior,
    /// On the image border; slides along the border only. Every `Border` node that survives
    /// tracer thinning is a border junction, so smoothing and fitting must treat it as a
    /// breakpoint exactly like `Hard`.
    Border,
    /// Hard breakpoint (junction of ≥3 regions, image corner, or punctured corner):
    /// exempt from the smoothness prior, never crossed by a Bézier.
    Hard,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    /// Current position on the corner lattice (f64 pixels).
    pub pos: Vec2,
    /// Position as traced (the type-0 measurement tether target).
    pub pos0: Vec2,
    pub kind: NodeKind,
    /// Stage-private bits (inversion flag 0x10, delete 0x40, barrier 0x80).
    pub flags: u32,
}

/// Per-region bookkeeping for the edge that ENDS at loop position `i`
/// (from `loop_nodes[i-1]` to `loop_nodes[i]`, cyclic).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContourElement {
    /// Region on the other side of this edge, if any (None at the image border).
    pub other_region: Option<RegionId>,
    /// Bit 0: punctured corner at the end node (prior exempt). Other bits stage-private.
    pub flags: u32,
    /// Number of original lattice steps this element spans after thinning.
    pub span: u32,
}

/// A fitted boundary primitive in traversal order of the owning region's loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    Line { from: NodeId, to: NodeId },
    /// Cubic Bézier P0 = nodes[from].pos, P1 = c1, P2 = c2, P3 = nodes[to].pos.
    Cubic { from: NodeId, to: NodeId, c1: Vec2, c2: Vec2 },
}

impl Curve {
    pub fn from_node(&self) -> NodeId {
        match *self {
            Curve::Line { from, .. } | Curve::Cubic { from, .. } => from,
        }
    }
    pub fn to_node(&self) -> NodeId {
        match *self {
            Curve::Line { to, .. } | Curve::Cubic { to, .. } => to,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Region {
    pub color: Rgba8,
    pub num_pixels: u32,
    pub palette_index: i32,
    /// Closed loop of node indices, region on the right. No repeated first node.
    pub loop_nodes: Vec<NodeId>,
    /// One element per loop position; `elements[i]` describes the edge ending at `loop_nodes[i]`.
    pub elements: Vec<ContourElement>,
    /// Region that directly contains this one (hole relationship), if any.
    pub enclosing: Option<RegionId>,
    /// Filled by the Bézier fitter; one entry per boundary run, in loop order.
    pub curves: Vec<Curve>,
    /// Omit on export (user marked as background).
    pub hidden: bool,
    /// Signed area from the shoelace formula over `loop_nodes` (positive expected).
    pub area: f64,
}

/// The shared planar boundary graph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorGraph {
    pub width: u32,
    pub height: u32,
    pub nodes: Vec<Node>,
    pub regions: Vec<Region>,
}

impl VectorGraph {
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }
    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id as usize]
    }
    /// Shoelace area of a region loop with the current node positions (positive = clockwise on screen).
    pub fn loop_area(&self, r: &Region) -> f64 {
        let n = r.loop_nodes.len();
        if n < 3 {
            return 0.0;
        }
        let mut a = 0.0;
        for i in 0..n {
            let p = self.nodes[r.loop_nodes[i] as usize].pos;
            let q = self.nodes[r.loop_nodes[(i + 1) % n] as usize].pos;
            a += p.cross(q);
        }
        // y-down frame: clockwise-on-screen loops give a positive value with this sign.
        0.5 * a
    }
    /// Structural checks every stage may rely on. Returns the first violation found.
    pub fn validate(&self) -> std::result::Result<(), String> {
        for (ri, r) in self.regions.iter().enumerate() {
            if r.loop_nodes.len() < 3 {
                return Err(format!("region {ri}: loop has {} nodes", r.loop_nodes.len()));
            }
            if r.elements.len() != r.loop_nodes.len() {
                return Err(format!("region {ri}: {} elements for {} nodes", r.elements.len(), r.loop_nodes.len()));
            }
            for &n in &r.loop_nodes {
                if n as usize >= self.nodes.len() {
                    return Err(format!("region {ri}: node {n} out of range"));
                }
            }
            if let Some(e) = r.enclosing {
                if e as usize >= self.regions.len() || e as usize == ri {
                    return Err(format!("region {ri}: bad enclosing {e}"));
                }
            }
            if self.loop_area(r) <= 0.0 {
                return Err(format!("region {ri}: non-positive area"));
            }
            // Reciprocity: if we say `o` is across edge i, then `o` must have an element pointing back
            // at us, or we must lie inside `o` (hole relationship) with `o` as our enclosing region.
            for (ei, e) in r.elements.iter().enumerate() {
                if let Some(o) = e.other_region {
                    let o_us = o as usize;
                    if o_us >= self.regions.len() {
                        return Err(format!("region {ri} element {ei}: other_region {o} out of range"));
                    }
                    let back = self.regions[o_us].elements.iter().any(|f| f.other_region == Some(ri as RegionId));
                    let hole = r.enclosing == Some(o) || self.regions[o_us].enclosing == Some(ri as RegionId);
                    if !back && !hole {
                        return Err(format!("region {ri} element {ei}: other_region {o} does not point back"));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Index<NodeId> for VectorGraph {
    type Output = Node;
    fn index(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }
}
impl IndexMut<NodeId> for VectorGraph {
    fn index_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_loop_area_is_positive_when_clockwise_on_screen() {
        // y-down: (0,0) → (1,0) → (1,1) → (0,1) is clockwise on screen.
        let mut g = VectorGraph { width: 1, height: 1, ..Default::default() };
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            g.nodes.push(Node { pos: Vec2::new(x, y), pos0: Vec2::new(x, y), ..Default::default() });
        }
        let r = Region { loop_nodes: vec![0, 1, 2, 3], elements: vec![ContourElement::default(); 4], ..Default::default() };
        assert_eq!(g.loop_area(&r), 1.0);
        g.regions.push(r);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn palette_nearest_breaks_ties_low() {
        let p = Palette { colors: vec![Color4::new(0.0, 0.0, 0.0, 1.0), Color4::new(0.0, 0.0, 0.0, 1.0)] };
        assert_eq!(p.nearest(Color4::new(0.1, 0.0, 0.0, 1.0)), Some(0));
    }
}
