//! Stage 4: boundary tracing into the shared [`VectorGraph`].
//!
//! Steps:
//!
//! 1. **Node enumeration** on the pixel-corner lattice: every border lattice
//!    point is a node, numbered first (left column, right column, top row, bottom row); then
//!    every interior lattice point touched by a label-changing unit edge, in raster order.
//! 2. **Walk**: one outer loop per region, region on the right-hand side (clockwise on
//!    screen), 4-connected region pixels (at multi-exit points the walk keeps hugging the
//!    pixel of the incoming edge).
//! 3. **Junction pass**: a node is hard when fewer than 2 of the 6 pairwise label
//!    equalities around the point hold (outside = −1), plus the four image corners.
//! 4. **Thinning**: border non-hard nodes are deleted; when not
//!    anti-aliased, long straight runs and regular staircases are thinned with the 6-row
//!    pattern table; then the node array and loops are compacted.
//! 5. **Enclosing region**: first ascending neighbour whose own neighbour list does
//!    not contain this region.
//!
//! The pure geometry predicates live in [`geom`].

pub mod geom;

#[cfg(test)]
mod tests;

use crate::types::{ContourElement, Node, NodeKind, Region, RegionId, Segmentation, Vec2, VectorGraph};
use crate::{Error, Progress, Result, Stage};

/// Move directions `0 = left, 1 = down, 2 = right, 3 = up` (y down).
const DIR_X: [i64; 4] = [-1, 0, 1, 0];
const DIR_Y: [i64; 4] = [0, 1, 0, -1];
/// Pixels around a lattice point P, as offsets from P: `c0 = TL, c1 = BL, c2 = BR, c3 = TR`.
/// Moving along direction `k`, pixel `pix[k]` is on the right, `pix[(k+1)%4]` on the left.
const PIX_X: [i64; 4] = [-1, -1, 0, 0];
const PIX_Y: [i64; 4] = [-1, 0, 0, -1];
/// Corners of a pixel in the order TL, TR, BR, BL.
const CORNER_X: [i64; 4] = [0, 1, 1, 0];
const CORNER_Y: [i64; 4] = [0, 0, 1, 1];

/// Node flag: delete during compaction.
const FLAG_DELETE: u8 = 0x40;
/// Node flag: border node / barrier for pattern runs.
const FLAG_BARRIER: u8 = 0x80;

/// Minimum dense loop length for pattern thinning (`N > 0x13`).
const MIN_PATTERN_LOOP: usize = 20;
/// Warm-up steps of the pattern state machine (`0x1e`).
const WARM_UP: usize = 30;
/// Cap of the run counter (`0x1f`).
const RUN_CAP: u32 = 31;
/// Minimum run before the pattern table is consulted.
const MIN_RUN: u32 = 5;

/// One row of the pattern table.
struct Pattern {
    /// Window length in steps.
    n: u32,
    /// Step history to match, `n` bits, oldest step = MSB.
    match_bits: u32,
    /// Keep mask over the `n + 1` window nodes, oldest node = MSB; 1 = keep.
    replace_bits: u32,
}

/// MSB-first packing of a 0/1 string.
const fn make_bits(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut v = 0u32;
    let mut i = 0;
    while i < b.len() {
        v = (v << 1) | (b[i] - b'0') as u32;
        i += 1;
    }
    v
}

/// Build a pattern row, enforcing `5 <= n <= 31` at compile time.
const fn pattern(n: u32, m: &str, r: &str) -> Pattern {
    assert!(m.len() == n as usize && r.len() == n as usize + 1 && n >= 5 && n <= 31);
    Pattern { n, match_bits: make_bits(m), replace_bits: make_bits(r) }
}

/// The pattern table; order matters (first match wins).
const PATTERNS: [Pattern; 6] = [
    pattern(5, "00000", "100001"),
    pattern(9, "010101010", "1001001001"),
    pattern(9, "010010010", "1001001001"),
    pattern(13, "1000100010001", "10000100100001"),
    pattern(10, "0010000100", "10000100001"),
    pattern(10, "0101001010", "10000100001"),
];

/// Returns `(window length, keep mask)` of the first matching row.
fn pattern_match(xbits: u32, ybits: u32, run: u32) -> Option<(u32, u32)> {
    PATTERNS.iter().find_map(|p| {
        if p.n > run {
            return None;
        }
        let m = (1u32 << p.n) - 1;
        ((xbits & m) == p.match_bits || (ybits & m) == p.match_bits).then_some((p.n, p.replace_bits))
    })
}

/// A node of the dense (pre-compaction) graph.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseNode {
    pub x: u32,
    pub y: u32,
    /// Hard breakpoint.
    pub hard: bool,
    /// Tracer-private flags (`0x40` delete, `0x80` barrier).
    pub flags: u8,
}

/// Output of the walk + junction pass, before thinning.
#[derive(Clone, Debug)]
pub(crate) struct DenseGraph {
    pub width: u32,
    pub height: u32,
    pub nodes: Vec<DenseNode>,
    /// Number of border nodes (the first `2(W+H)` ids).
    pub num_border: usize,
    /// Per region: node ids of the outer loop, one per unit lattice step.
    pub loops: Vec<Vec<u32>>,
    /// Per region: label on the far side of the step `loops[i] → loops[i+1]` (−1 = none).
    pub step_nbr: Vec<Vec<i32>>,
    /// Per region: sorted, de-duplicated neighbour labels of the outer loop (no −1).
    pub neighbours: Vec<Vec<u32>>,
}

impl DenseGraph {
    /// Shoelace area of a dense loop (positive = clockwise on screen).
    pub fn loop_area(&self, r: usize) -> f64 {
        let l = &self.loops[r];
        let n = l.len();
        let mut a = 0i64;
        for i in 0..n {
            let p = self.nodes[l[i] as usize];
            let q = self.nodes[l[(i + 1) % n] as usize];
            a += p.x as i64 * q.y as i64 - p.y as i64 * q.x as i64;
        }
        a as f64 * 0.5
    }
}

/// Lattice-level state of the tracer (the tracer object).
struct Tracer<'a> {
    w: i64,
    h: i64,
    labels: &'a [i32],
    /// `(W+1)·(H+1)` node index map, −1 = not a node.
    node_idx: Vec<i32>,
    /// `(W+1)·(H+1)` visited map holding a region id or −1.
    visited: Vec<i32>,
}

/// One outgoing candidate edge at a lattice point.
#[derive(Clone, Copy)]
struct Candidate {
    q: (i64, i64),
    pixel_a: (i64, i64),
    nbr: i32,
}

impl Tracer<'_> {
    /// Label of pixel `(x, y)`, −1 outside the image.
    #[inline]
    fn label(&self, x: i64, y: i64) -> i32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h { -1 } else { self.labels[(y * self.w + x) as usize] }
    }

    /// Index of lattice point `(x, y)` in the `(W+1)·(H+1)` maps.
    #[inline]
    fn lat(&self, x: i64, y: i64) -> usize {
        (y * (self.w + 1) + x) as usize
    }

    /// Enumerate boundary nodes. Fills `node_idx`, returns the node coordinates in id order.
    fn enumerate_nodes(&mut self) -> Vec<(u32, u32)> {
        let (w, h) = (self.w, self.h);
        let mut touched = vec![false; ((w + 1) * (h + 1)) as usize];
        for y in 0..h {
            for x in 0..w {
                let l = self.label(x, y);
                if x + 1 < w && l != self.label(x + 1, y) {
                    // Vertical unit edge on lattice line x+1 from y to y+1.
                    touched[self.lat(x + 1, y)] = true;
                    touched[self.lat(x + 1, y + 1)] = true;
                }
                if y + 1 < h && l != self.label(x, y + 1) {
                    // Horizontal unit edge on lattice line y+1 from x to x+1.
                    touched[self.lat(x, y + 1)] = true;
                    touched[self.lat(x + 1, y + 1)] = true;
                }
            }
        }
        let mut order = Vec::with_capacity((2 * (w + h)) as usize);
        order.extend((0..=h).map(|y| (0, y)));
        order.extend((0..=h).map(|y| (w, y)));
        order.extend((1..w).map(|x| (x, 0)));
        order.extend((1..w).map(|x| (x, h)));
        for y in 1..h {
            for x in 1..w {
                if touched[self.lat(x, y)] {
                    order.push((x, y));
                }
            }
        }
        for (id, &(x, y)) in order.iter().enumerate() {
            let i = self.lat(x, y);
            self.node_idx[i] = id as i32;
        }
        order.into_iter().map(|(x, y)| (x as u32, y as u32)).collect()
    }

    /// Trace the boundary of region `r` from `(x0, y0)`. Returns the dense loop and the per-step neighbour labels.
    fn trace_boundary(&mut self, r: i32, x0: i64, y0: i64) -> Result<(Vec<u32>, Vec<i32>)> {
        let (w, h) = (self.w, self.h);
        // Each directed unit edge can be followed at most once, which bounds the walk.
        let cap = 4 * ((w + 1) * (h + 1)) as usize + 4;
        let mut p = (x0, y0);
        let mut prev_a: Option<(i64, i64)> = None;
        let mut loop_nodes = Vec::new();
        let mut nbrs = Vec::new();
        loop {
            if loop_nodes.len() > cap {
                return Err(stage_err(format!("walk of region {r} did not close")));
            }
            loop_nodes.push(self.node_idx[self.lat(p.0, p.1)] as u32);
            let mut cands = [Candidate { q: (0, 0), pixel_a: (0, 0), nbr: -1 }; 4];
            let mut n = 0;
            // Each qualifying candidate is written into slot n before the visited test, so a
            // rejected one stays in slot n. With n == 0 that stale entry is the closing move
            // into the (visited) start point.
            let mut stale: Option<Candidate> = None;
            for k in 0..4 {
                let q = (p.0 + DIR_X[k], p.1 + DIR_Y[k]);
                if q.0 < 0 || q.1 < 0 || q.0 > w || q.1 > h {
                    continue;
                }
                let a = (p.0 + PIX_X[k], p.1 + PIX_Y[k]);
                let k1 = (k + 1) % 4;
                let la = self.label(a.0, a.1);
                let lb = self.label(p.0 + PIX_X[k1], p.1 + PIX_Y[k1]);
                if la == r && self.node_idx[self.lat(q.0, q.1)] >= 0 && la != lb {
                    let c = Candidate { q, pixel_a: a, nbr: lb };
                    if self.visited[self.lat(q.0, q.1)] != r {
                        cands[n] = c;
                        n += 1;
                    } else {
                        stale = Some(c);
                    }
                }
            }
            if n < 2 {
                let i = self.lat(p.0, p.1);
                self.visited[i] = r;
            }
            let chosen = match (n, prev_a) {
                (0, _) => stale.ok_or_else(|| stage_err(format!("walk of region {r} is stuck")))?,
                // Multi-exit point: keep hugging the pixel of the incoming edge (4-connectivity).
                (2.., Some(pa)) => match cands[..n].iter().find(|c| c.pixel_a == pa) {
                    Some(c) => *c,
                    // No candidate on the incoming pixel (would otherwise spin); fall back.
                    None => cands[0],
                },
                _ => cands[0],
            };
            prev_a = Some(chosen.pixel_a);
            nbrs.push(chosen.nbr);
            p = chosen.q;
            if self.visited[self.lat(p.0, p.1)] == r {
                break;
            }
        }
        if p != (x0, y0) {
            // Only possible for a segment that is not 4-connected (the walk can then slip onto
            // a diagonal component and stop at a visited point that is not the start).
            return Err(stage_err(format!("segment {r} is not 4-connected: its outer walk does not close")));
        }
        Ok((loop_nodes, nbrs))
    }
}

fn stage_err(msg: String) -> Error {
    Error::Stage { stage: Stage::Trace, msg }
}

fn check_progress(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Trace, frac) { Ok(()) } else { Err(Error::Cancelled) }
}

/// Node enumeration, walk and junction pass (everything before thinning).
pub(crate) fn trace_dense(seg: &Segmentation, progress: &dyn Progress) -> Result<DenseGraph> {
    let lm = &seg.labels;
    let (w, h) = (lm.width as i64, lm.height as i64);
    if lm.labels.len() != (w * h) as usize {
        return Err(stage_err(format!("label map has {} entries for {w}x{h}", lm.labels.len())));
    }
    let num_regions = seg.segments.len();
    if let Some(&bad) = lm.labels.iter().find(|&&l| l < -1 || l as i64 >= num_regions as i64) {
        return Err(stage_err(format!("label {bad} out of range (segments: {num_regions})")));
    }
    let lattice = ((w + 1) * (h + 1)) as usize;
    let mut t = Tracer { w, h, labels: &lm.labels, node_idx: vec![-1; lattice], visited: vec![-1; lattice] };
    let (coords, num_border) =
        if w > 0 && h > 0 { (t.enumerate_nodes(), (2 * (w + h)) as usize) } else { (Vec::new(), 0) };
    let mut nodes: Vec<DenseNode> = coords
        .iter()
        .map(|&(x, y)| DenseNode {
            x,
            y,
            // Hard only at the image corners.
            hard: (x == 0 || x as i64 == w) && (y == 0 || y as i64 == h),
            flags: 0,
        })
        .collect();

    let mut loops: Vec<Vec<u32>> = vec![Vec::new(); num_regions];
    let mut step_nbr: Vec<Vec<i32>> = vec![Vec::new(); num_regions];
    let mut traced = 0usize;
    for y in 0..h {
        for x in 0..w {
            let r = t.label(x, y);
            if r < 0 || !loops[r as usize].is_empty() {
                continue;
            }
            // First corner (TL, TR, BR, BL) that is a node; always TL in practice.
            let Some(c) = (0..4).find(|&c| t.node_idx[t.lat(x + CORNER_X[c], y + CORNER_Y[c])] >= 0) else {
                continue;
            };
            let (l, nb) = t.trace_boundary(r, x + CORNER_X[c], y + CORNER_Y[c])?;
            loops[r as usize] = l;
            step_nbr[r as usize] = nb;
            traced += 1;
            if traced % 1024 == 0 {
                check_progress(progress, 0.6 * traced as f32 / num_regions.max(1) as f32)?;
            }
        }
    }

    // Junction pass: fewer than 2 of the 6 pairwise equalities = ≥ 3 distinct labels.
    for n in nodes.iter_mut() {
        let (x, y) = (n.x as i64, n.y as i64);
        let l0 = t.label(x - 1, y - 1);
        let l1 = t.label(x - 1, y);
        let l2 = t.label(x, y);
        let l3 = t.label(x, y - 1);
        let eq = [l1 == l2, l0 == l2, l0 == l1, l0 == l3, l1 == l3, l2 == l3].iter().filter(|&&b| b).count();
        if eq < 2 {
            n.hard = true;
        }
    }

    let neighbours = step_nbr
        .iter()
        .map(|nb| {
            let mut v: Vec<u32> = nb.iter().filter(|&&l| l >= 0).map(|&l| l as u32).collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();

    Ok(DenseGraph { width: w as u32, height: h as u32, nodes, num_border, loops, step_nbr, neighbours })
}

/// Thinning steps A and B: sets the delete / barrier flags on `g.nodes`.
/// `skip_patterns` (= anti-aliased) disables step B.
fn mark_redundant_nodes(g: &mut DenseGraph, skip_patterns: bool) {
    // Step A: border thinning. Corners are hard, so "skip the corners" is implied by `!hard`.
    for n in &mut g.nodes[..g.num_border] {
        if !n.hard {
            n.flags |= FLAG_DELETE;
        }
        n.flags |= FLAG_BARRIER;
    }
    if skip_patterns {
        return;
    }
    // Step B: straight-run / staircase thinning, per region in index order; flags are global.
    let nodes = &mut g.nodes;
    for l in &g.loops {
        let n = l.len();
        if n < MIN_PATTERN_LOOP {
            continue;
        }
        let (mut xbits, mut ybits, mut run) = (0u32, 0u32, 0u32);
        let (mut last_dx, mut last_dy) = (0i64, 0i64);
        for k in 1..=n + WARM_UP {
            let ia = l[(k - 1) % n] as usize;
            let ib = l[k % n] as usize;
            let (a, b) = (nodes[ia], nodes[ib]);
            let eligible = a.flags & FLAG_DELETE == 0 && b.flags & FLAG_BARRIER == 0 && !a.hard && !b.hard;
            if !eligible {
                (xbits, ybits, run, last_dx, last_dy) = (0, 0, 0, 0, 0);
                continue;
            }
            if k > WARM_UP {
                nodes[ia].flags |= FLAG_BARRIER;
            }
            // Lattice coordinates are integers, so rounding is the identity here.
            let dx = a.x as i64 - b.x as i64;
            let dy = a.y as i64 - b.y as i64;
            if (dx != last_dx && last_dx != 0 && dx != 0) || (dy != last_dy && last_dy != 0 && dy != 0) {
                (xbits, ybits, run) = (0, 0, 0);
            }
            if dx != 0 {
                last_dx = dx;
            }
            if dy != 0 {
                last_dy = dy;
            }
            xbits = (xbits << 1) | (dx != 0) as u32;
            ybits = (ybits << 1) | (dy != 0) as u32;
            run = (run + 1).min(RUN_CAP);
            if run >= MIN_RUN
                && let Some((m, mut mask)) = pattern_match(xbits, ybits, run)
            {
                // Window of m+1 nodes ending at B (mask bit 0), going backwards.
                for i in 0..=m as usize {
                    if mask & 1 == 0 {
                        nodes[l[(n + k - i) % n] as usize].flags |= FLAG_DELETE | FLAG_BARRIER;
                    }
                    mask >>= 1;
                }
                (xbits, ybits, run, last_dx, last_dy) = (0, 0, 0, 0, 0);
            }
        }
    }
}

/// Map a dense node to its [`NodeKind`]: image corners and interior hard nodes are `Hard`,
/// other border lattice points `Border` (after thinning every surviving non-corner border
/// node is a border junction), the rest `Interior`.
fn node_kind(n: &DenseNode, w: u32, h: u32) -> NodeKind {
    let on_x = n.x == 0 || n.x == w;
    let on_y = n.y == 0 || n.y == h;
    if on_x && on_y {
        NodeKind::Hard
    } else if on_x || on_y {
        NodeKind::Border
    } else if n.hard {
        NodeKind::Hard
    } else {
        NodeKind::Interior
    }
}

/// Step C (compaction) plus region attributes and the enclosing pass: builds the graph.
fn build_graph(g: &DenseGraph, seg: &Segmentation) -> VectorGraph {
    let mut map = vec![u32::MAX; g.nodes.len()];
    let mut nodes = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if n.flags & FLAG_DELETE == 0 {
            map[i] = nodes.len() as u32;
            let pos = Vec2::new(n.x as f64, n.y as f64);
            nodes.push(Node { pos, pos0: pos, kind: node_kind(n, g.width, g.height), flags: 0 });
        }
    }
    let mut graph = VectorGraph { width: g.width, height: g.height, nodes, regions: Vec::new() };

    for (r, stats) in seg.segments.iter().enumerate() {
        let dense = &g.loops[r];
        let nbr = &g.step_nbr[r];
        let n = dense.len();
        let mut loop_nodes = Vec::new();
        let mut elements: Vec<ContourElement> = Vec::new();
        let (mut first, mut last) = (0, 0);
        for (i, &old) in dense.iter().enumerate() {
            let new = map[old as usize];
            if new == u32::MAX {
                continue;
            }
            if loop_nodes.is_empty() {
                first = i;
            }
            // The element describes the run of unit steps ending at this node. The neighbour
            // is constant along a run (it can only change at a hard node), so the last step's
            // neighbour stands for the whole run.
            let other = nbr[(i + n - 1) % n];
            elements.push(ContourElement {
                other_region: (other >= 0).then_some(other as RegionId),
                flags: 0,
                span: (i - last) as u32,
            });
            loop_nodes.push(new);
            last = i;
        }
        if let Some(e0) = elements.first_mut() {
            // Wrap run: from the last kept node through the loop end to the first kept node.
            e0.span = (n - last + first) as u32;
        }
        let mut region = Region {
            color: seg.segment_color(r),
            num_pixels: stats.num_pixels,
            palette_index: stats.palette_index,
            loop_nodes,
            elements,
            ..Default::default()
        };
        region.area = graph.loop_area(&region);
        region.enclosing =
            g.neighbours[r].iter().copied().find(|&q| g.neighbours[q as usize].binary_search(&(r as u32)).is_err());
        graph.regions.push(region);
    }
    graph
}

/// Trace `seg` into the shared boundary graph.
///
/// `anti_aliased` gates the pattern thinning (pattern thinning runs only when it is `false`); border
/// thinning always runs. One [`Region`] is produced per entry of `seg.segments`
/// (region id = label); a segment without pixels gets an empty loop, and a segment with
/// several 4-connected components keeps only the component of its first raster pixel.
pub fn run(seg: &Segmentation, anti_aliased: bool, progress: &dyn Progress) -> Result<VectorGraph> {
    check_progress(progress, 0.0)?;
    let mut dense = trace_dense(seg, progress)?;
    check_progress(progress, 0.6)?;
    mark_redundant_nodes(&mut dense, anti_aliased);
    check_progress(progress, 0.8)?;
    let graph = build_graph(&dense, seg);
    check_progress(progress, 1.0)?;
    Ok(graph)
}
