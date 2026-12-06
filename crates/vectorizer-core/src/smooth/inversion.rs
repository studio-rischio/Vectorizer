//! Inversion detection of the AA smoother: neighbour lists, base sign offset, per-region and
//! global flagging, and countdown decrement.
//!
//! A region loop is *inverted* where it crosses itself or a neighbouring loop. The test walks
//! the loop edge by edge and intersects each edge `a → b` with the edges that start at the
//! "IRIC neighbours" of `a` (every loop reference within 5 px of `a`'s traced position, at most
//! the 50 nearest). Any contact flags both endpoints. The signed crossings with the region's own
//! loop are summed into a running winding offset, which starts at the ray-cast
//! [`base_sign_offset`] (0 for a healthy loop); while it is non-zero every visited node is
//! flagged too, so the part of the loop between two self-crossings is flagged as a whole.
//!
//! Flagging a node sets [`NODE_INVERSION_MASK`] (`0x02 | 0x04 | 0x10`) and the countdown to
//! [`INVERSION_COUNTDOWN_START`]. The smoother's `Problem` reads bit `0x10` (extra quadratic
//! prior with weight `P`) and the countdown (`M·countdown·|p − p0|²`). Bit `0x10` is never
//! cleared and the countdown never drops below 1 (decrementing only affects values
//! `> 1`).
//!
//! This file is a child module of `generative` (declared there with `#[path]`).

use crate::smooth::{INVERSION_COUNTDOWN_START, NODE_INVERSION_MASK, inversion_countdown, set_inversion_countdown};
use crate::trace::geom::{cross_product_sign, cross_product_sign_on_unit_circle, inside_normal, ray_cross_product_sign};
use crate::types::{Node, Vec2, VectorGraph};

/// `Node.flags` bit 0x02: flagged by the current inversion test (cleared at the start of each
/// region test; counts as "newly flagged" when it was clear).
pub const NODE_INVERTED_NOW: u32 = 0x02;
/// `Node.flags` bit 0x04: tested and found healthy (also part of [`NODE_INVERSION_MASK`]).
pub const NODE_TESTED: u32 = 0x04;
/// Transient flag bits (0..3), cleared at the start of each region test (`flags &= !0x0f`).
const NODE_TRANSIENT_BITS: u32 = 0x0f;
/// IRIC neighbourhood: squared distance strictly below 25 (5 px) ...
const IRIC_RADIUS2: f64 = 25.0;
/// ... among the 50 nearest loop references.
const IRIC_K: usize = 50;
/// A ray-cast re-probe is forced after this many consecutive offset-flagged nodes (`0x14`).
const REPROBE_AFTER: i32 = 20;

/// One loop reference `(region, loop position)`; the referenced edge starts there.
type Ref = (u32, u32);

/// Precomputed IRIC neighbour lists (built from the traced positions `pos0`, i.e. before the
/// AA position shift).
#[derive(Clone, Debug, Default)]
pub struct InversionChecker {
    /// CSR offsets into `refs`, one entry per node plus one.
    offsets: Vec<u32>,
    refs: Vec<Ref>,
}

impl InversionChecker {
    /// For every node on some loop, the loop references among the 50
    /// nearest (by `pos0`, ties by reference order) with squared distance `< 25` whose node is a
    /// different node. Reference order is region-major, then loop position.
    pub fn new(graph: &VectorGraph) -> Self {
        let all: Vec<Ref> = graph
            .regions
            .iter()
            .enumerate()
            .flat_map(|(ri, r)| (0..r.loop_nodes.len() as u32).map(move |p| (ri as u32, p)))
            .collect();
        let node_of = |&(r, p): &Ref| graph.regions[r as usize].loop_nodes[p as usize];
        let n_nodes = graph.nodes.len();
        let mut on_loop = vec![false; n_nodes];
        for rf in &all {
            on_loop[node_of(rf) as usize] = true;
        }

        // Uniform grid with 5 px cells over the traced positions.
        const CELL: f64 = 5.0;
        let gw = (graph.width as f64 / CELL).floor() as usize + 2;
        let gh = (graph.height as f64 / CELL).floor() as usize + 2;
        let cell_of = |p: Vec2| {
            let cx = ((p.x / CELL).floor().max(0.0) as usize).min(gw - 1);
            let cy = ((p.y / CELL).floor().max(0.0) as usize).min(gh - 1);
            (cx, cy)
        };
        let mut cells: Vec<Vec<u32>> = vec![Vec::new(); gw * gh];
        for (i, rf) in all.iter().enumerate() {
            let (cx, cy) = cell_of(graph.nodes[node_of(rf) as usize].pos0);
            cells[cy * gw + cx].push(i as u32);
        }

        let k_max = IRIC_K.min(all.len());
        let mut offsets = Vec::with_capacity(n_nodes + 1);
        let mut refs = Vec::new();
        let mut cand: Vec<(f64, u32)> = Vec::new();
        offsets.push(0);
        for (k, n) in graph.nodes.iter().enumerate() {
            if on_loop[k] {
                let q = n.pos0;
                let (cx, cy) = cell_of(q);
                cand.clear();
                for y in cy.saturating_sub(1)..=(cy + 1).min(gh - 1) {
                    for x in cx.saturating_sub(1)..=(cx + 1).min(gw - 1) {
                        for &i in &cells[y * gw + x] {
                            let d2 = (graph.nodes[node_of(&all[i as usize]) as usize].pos0 - q).norm2();
                            if d2 < IRIC_RADIUS2 {
                                cand.push((d2, i));
                            }
                        }
                    }
                }
                cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                cand.truncate(k_max);
                refs.extend(cand.iter().map(|&(_, i)| all[i as usize]).filter(|rf| node_of(rf) as usize != k));
            }
            offsets.push(refs.len() as u32);
        }
        Self { offsets, refs }
    }

    /// IRIC neighbours of node `k` as `(region, loop position)` references.
    pub fn neighbours(&self, k: u32) -> &[Ref] {
        let k = k as usize;
        if k + 1 >= self.offsets.len() {
            return &[];
        }
        &self.refs[self.offsets[k] as usize..self.offsets[k + 1] as usize]
    }

    /// Tests region `r` and returns the number of nodes newly flagged
    /// (bit 0x02 was clear before).
    pub fn flag_region(&self, graph: &mut VectorGraph, r: usize) -> u32 {
        let n = graph.regions[r].loop_nodes.len();
        if n == 0 {
            return 0;
        }
        let mut base = base_sign_offset(graph, r, 0);
        for i in 0..n {
            let k = graph.regions[r].loop_nodes[i] as usize;
            graph.nodes[k].flags &= !NODE_TRANSIENT_BITS;
        }
        let mut count = 0;
        let mut signed_total = 0i32;
        let mut consecutive = 0i32;
        let mut i = 0usize;
        loop {
            let mut i9 = i;
            // Walk edges while they have hits; `b` is the end node of the first edge without.
            let b = loop {
                let a = graph.regions[r].loop_nodes[i9];
                i = i9 + 1;
                let b = graph.regions[r].loop_nodes[i % n];
                if self.neighbours(a).is_empty() {
                    break b;
                }
                let (abs_sum, signed_sum) = self.edge_hits(graph, r, i9, a, b);
                signed_total += signed_sum;
                if abs_sum == 0 {
                    break b;
                }
                count += flag_node(&mut graph.nodes[a as usize]);
                count += flag_node(&mut graph.nodes[b as usize]);
                i9 = i;
                if i >= n {
                    return count;
                }
            };
            let nb = &mut graph.nodes[b as usize];
            if base + signed_total == 0 {
                nb.flags |= NODE_TESTED;
                consecutive = 0;
            } else {
                count += flag_node(nb);
                if consecutive < REPROBE_AFTER {
                    consecutive += 1;
                } else {
                    base = base_sign_offset(graph, r, i9);
                    signed_total = 0;
                    consecutive = -0x7fff_ffff;
                }
            }
            if i >= n {
                return count;
            }
        }
    }

    /// Contacts of edge `a → b` (loop position `i` of region `r`) with the edges starting at
    /// `a`'s IRIC neighbours: `(Σ|sign|, Σ sign over the region's own edges)`.
    fn edge_hits(&self, graph: &VectorGraph, r: usize, i: usize, a: u32, b: u32) -> (i32, i32) {
        let lp = &graph.regions[r].loop_nodes;
        let n = lp.len();
        let pos = |k: u32| graph.nodes[k as usize].pos;
        let (mut abs_sum, mut signed_sum) = (0, 0);
        for &(rr, p) in self.neighbours(a) {
            let rl = &graph.regions[rr as usize].loop_nodes;
            let m = rl.len();
            let p = p as usize;
            let (c, d) = (rl[p], rl[(p + 1) % m]);
            if rr as usize == r && b == d {
                // The loop passes `b` twice: do the two wedges at `b` interleave?
                let e = lp[(i + 2) % n];
                let f = rl[(p + 2) % m];
                let res = cross_product_sign_on_unit_circle(pos(a), pos(e), pos(c), pos(f), pos(b));
                abs_sum += res.abs();
                signed_sum += res;
            } else if b != d && b != c && a != c && a != d {
                let res = cross_product_sign(pos(a), pos(b), pos(c), pos(d));
                abs_sum += res.abs();
                if rr as usize == r {
                    signed_sum += res;
                }
            }
        }
        (abs_sum, signed_sum)
    }

    /// Decrement every countdown `> 1`, then test every
    /// region. Returns decrements plus newly flagged nodes.
    pub fn flag_all(&self, graph: &mut VectorGraph) -> u32 {
        let mut count = decrement_counts(graph);
        for r in 0..graph.regions.len() {
            count += self.flag_region(graph, r);
        }
        count
    }
}

/// Flag a node: `flags |= 0x16`, countdown 3. Returns 1 when bit 0x02 was clear.
fn flag_node(n: &mut Node) -> u32 {
    let fresh = n.flags & NODE_INVERTED_NOW == 0;
    n.flags |= NODE_INVERSION_MASK;
    set_inversion_countdown(n, INVERSION_COUNTDOWN_START);
    fresh as u32
}

/// Decrement every countdown `> 1`; returns how many.
pub fn decrement_counts(graph: &mut VectorGraph) -> u32 {
    let mut count = 0;
    for n in &mut graph.nodes {
        let cd = inversion_countdown(n);
        if cd > 1 {
            set_inversion_countdown(n, cd - 1);
            count += 1;
        }
    }
    count
}

/// Base sign offset of loop node `i` of region `r`: cast a ray from loop node `i` along its inside normal and sum
/// [`ray_cross_product_sign`] over every loop edge not incident to `i`. Returns `2 − sum`, which
/// is 0 for a healthy (simple, clockwise-on-screen) loop. An odd sum (the ray grazes a vertex)
/// is replaced by 0.
pub fn base_sign_offset(graph: &VectorGraph, r: usize, i: usize) -> i32 {
    let lp = &graph.regions[r].loop_nodes;
    let n = lp.len();
    if n == 0 {
        return 2;
    }
    let pos = |k: usize| graph.nodes[lp[k % n] as usize].pos;
    let cur = pos(i);
    let normal = inside_normal(pos(i + n - 1), cur, pos(i + 1));
    let mut sum = 0;
    if n > 2 {
        for m in 0..n - 2 {
            sum += ray_cross_product_sign(cur, normal, pos(i + 1 + m), pos(i + 2 + m));
        }
        if sum % 2 != 0 {
            sum = 0;
        }
    }
    2 - sum
}
