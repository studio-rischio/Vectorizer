//! Measurement type 1 (anti-aliased path): the generative model, an exact-area
//! polygon rasteriser compared against the input image.
//!
//! # Potential
//!
//! `U = ½ Σ_pixels Σ_{c=0..3} (rendered_c − input_c)²` with colours in `[0, 1]`
//! (`byte / 255`). Rendering:
//!
//! 1. **Breadcrumbs**: every edge of every region loop is walked with a DDA
//!    over the pixel grid. A crumb is dropped for the start vertex, two crumbs at every
//!    crossing of a grid line (one in each pixel; four at an exact pixel corner) and one for the
//!    end vertex when it lies on a grid line. Each crumb remembers its region, the loop position
//!    of its edge, its position on the pixel border (`perimeter`, clockwise from the top-left
//!    corner, `-1` inside) and the loop's turning accumulated up to its edge (`winding`).
//!    A region whose total turning differs from 2π by more than 0.001 is flagged for an
//!    inversion check.
//! 2. **Closing**: per pixel, the crumbs of each region form one run. Runs of one
//!    crumb are dropped. Between consecutive border crumbs of a run (and between the last and the
//!    first), synthetic corner crumbs are inserted walking the pixel border in the direction
//!    given by the sign of the turning between them. Runs left with ≤ 2
//!    crumbs (zero-area slivers) are removed. Each run is now the region clipped to the pixel.
//! 3. **Colour**: run areas `A_g` by the shoelace formula; the pixel colour
//!    is `Σ A_g·colour(R_g)`, then corrected for islands (below). A pixel with a negative area in
//!    a region of ≥ 5 loop nodes, or whose coverage still does not sum to 1 ± 0.001, is invalid:
//!    its regions are flagged for an inversion check and it renders as the input colour (zero
//!    error, no gradient).
//!
//! # Compositing rule (islands)
//!
//! Loops are outer boundaries only; a hole is a separate region whose `enclosing` region's loop
//! covers it too (stacked model). When the coverage of a pixel is not 1:
//!
//! * the first region `P = parent(R_g)` of a run that is missing from the pixel becomes the
//!   pixel's *background*: `colour += colour(P)`, coverage `+= 1`, entry `(P, 1)` appended;
//! * then, for every run `g` in order: if `parent(R_g)` is present among the entries (background
//!   included), `A_g` is subtracted from that entry's weight and `colour(parent)·A_g` from the
//!   colour; if `R_g` has no parent and a background exists, the same is done with the
//!   background. The subtracted amount is the run's *current* weight (it may already have been
//!   reduced by its own children earlier in the list).
//!
//! # Gradient
//!
//! `∂U/∂A_g = (∂colour/∂A_g)·r` with `r = rendered − input`, and the
//! shoelace derivative `∂A/∂a = ½(b.y, −b.x)`, `∂A/∂b = ½(−a.y, a.x)` for every consecutive crumb
//! pair. A crumb that is a polygon vertex passes its gradient to its node; a crossing crumb lies
//! at a fixed coordinate `c_f` on edge `n0 → n1` and passes the free component through
//! `s = (c_f − n1_f)/(n0_f − n1_f)`: `∂c_u/∂n0 = (s, −s·ρ)`, `∂c_u/∂n1 = (1−s, −(1−s)·ρ)` with
//! `ρ = (n0_u − n1_u)/(n0_f − n1_f)` (in (u, f) components). Synthetic corners are fixed.
//!
//! # Parallelism and determinism
//!
//! The regions are split into a fixed number of contiguous chunks; each chunk drops its crumbs
//! into its own per-row buckets (in parallel). A row task concatenates the row's buckets in
//! chunk order, which reproduces the serial drop order (region, then edge), sorts them by pixel
//! keeping that order, and closes, colours and differentiates its pixels. Each row produces its
//! own error sum and its own ordered list of gradient contributions; they are reduced in row
//! order, so results are bit-identical to the serial path ([`Generative::set_parallel`]) and do
//! not depend on the thread count or on how rows are grouped into tasks.
//!
//! # Implementation notes
//!
//! * Pixels without crumbs show the colour of the region that covers them at the traced
//!   positions, so the potential is a pure function of the positions.
//! * `∂colour/∂A_g` is the exact derivative of the compositing above.
//! * A vertex crumb lying exactly on a grid line passes its full gradient to the vertex.
//! * Rendering and gradient colours are `f64`. The initial position shift uses
//!   `segment::weights` (`f32` colours).
//! * Every run of ≤ 2 crumbs is removed when closing a pixel.
//! * The DDA has an iteration cap (non-finite positions would otherwise spin).

use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use rayon::prelude::*;

use super::Measurement;
use super::optimizer::IterationEvent;
use crate::segment::weights::{BlendSource, color_f, compute_pixel_f};
use crate::types::{RgbaImage, Vec2, VectorGraph};

#[cfg(test)]
#[path = "generative_tests.rs"]
mod generative_tests;

use super::inversion::{InversionChecker, decrement_counts};

/// Byte → `[0, 1]` (`0.00392156862745098`).
const INV255: f64 = 1.0 / 255.0;
/// `|Σ coverage − 1| ≤ 0.001` makes a pixel valid.
const COVERAGE_TOL: f64 = 0.001;
/// `|total turning − 2π| > 0.001` flags a region for an inversion check.
const WINDING_TOL: f64 = 0.001;
/// A negative run area makes the pixel bad only in regions with at least this many loop nodes.
const MIN_LOOP_FOR_BAD: u32 = 5;
/// Full inversion check every 10 iterations.
pub const INVERSION_FULL_CHECK_PERIOD: u32 = 10;
/// Number of `rayon` tasks per pass. Fixed (not per thread) and small: one evaluation is only
/// a few milliseconds of work, and every extra task wakes another idle worker, which costs more
/// than it saves (measured: 4 tasks beat 12).
const PAR_TASKS: usize = 4;
/// Initial node position: diagonal weight and clamp.
const DIAG: f64 = std::f64::consts::FRAC_1_SQRT_2;
const INIT_SHIFT_CLAMP: f64 = 0.333;

// BreadCrumb flag bits.
const CR_BORDER: u32 = 0x01;
const CR_CORNER: u32 = 0x02;
const CR_VERTEX: u32 = 0x04;
const CR_END: u32 = 0x10;
const CR_HLINE: u32 = 0x80;
const CR_VLINE: u32 = 0x100;
const F_VERTEX_INSIDE: u32 = 0x004;
const F_START_H: u32 = 0x085;
const F_START_V: u32 = 0x105;
const F_START_CORNER: u32 = 0x187;
const F_END_H: u32 = 0x095;
const F_END_V: u32 = 0x115;
const F_END_CORNER: u32 = 0x197;
const F_CROSS_H: u32 = 0x081;
const F_CROSS_V: u32 = 0x101;
const F_CROSS_CORNER: u32 = 0x183;
const F_SYNTHETIC: u32 = 0x18b;
/// `node_index` of a synthetic corner crumb.
const SYNTHETIC_NODE: i32 = -2;

/// One breadcrumb. The pixel row is implied by the
/// bucket it lives in.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Crumb {
    x: f64,
    y: f64,
    /// Clockwise position on the pixel border in `[0, 4]` (top-left corner = 0 or 4), `-1` for
    /// a vertex strictly inside the pixel.
    perim: f64,
    /// Turning of the loop accumulated up to this crumb's edge (0 for synthetic corners).
    winding: f64,
    px: u32,
    flags: u32,
    /// Loop position of the edge start; [`SYNTHETIC_NODE`] for inserted corners.
    node: i32,
    region: u32,
}

/// One closed run of a valid pixel, ready for the gradient.
#[derive(Clone, Copy, Debug)]
struct RunRec {
    start: u32,
    end: u32,
    region: u32,
    /// `½ (∂colour/∂A)·(rendered − input)`.
    w: f64,
}

/// A pixel that had crumbs after closing.
#[derive(Clone, Copy, Debug)]
struct PixelRec {
    x: u32,
    colour: [f64; 4],
    /// `false`: invalid pixel, rendered as the input colour.
    valid: bool,
}

/// Per-row result of the last potential evaluation (and the gradient cache).
#[derive(Clone, Debug, Default)]
struct RowCache {
    /// `Σ_covered (err − base_err)` over this row's pixels with crumbs.
    delta: f64,
    crumbs: Vec<Crumb>,
    runs: Vec<RunRec>,
    pixels: Vec<PixelRec>,
    flagged: Vec<u32>,
    invalid: u32,
    /// Gradient contributions of this row, in accumulation order.
    grad: Vec<(u32, Vec2)>,
    // Scratch buffers.
    bucket: Vec<Crumb>,
    /// Sort keys `(px << 32) | index into bucket`.
    keys: Vec<u64>,
    /// One pixel's crumbs in drop order.
    pixel: Vec<Crumb>,
    closed: Vec<Crumb>,
    spans: Vec<(u32, u32)>,
    entries: Vec<(u32, f64)>,
    coef: Vec<f64>,
    dcol: Vec<[f64; 4]>,
}

/// Read-only state shared by the row workers.
struct Shared<'s> {
    image: &'s RgbaImage,
    colours: &'s [[f64; 4]],
    parent: &'s [Option<u32>],
    loop_len: &'s [u32],
    base_err: &'s [f64],
}

/// Statistics of the last potential evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Pixels with crumbs after closing.
    pub covered: u32,
    /// Covered pixels that fell back to the input colour.
    pub invalid: u32,
    /// Crumbs dropped.
    pub crumbs: u64,
}

/// The generative measurement model (see the module documentation).
pub struct Generative<'a> {
    image: &'a RgbaImage,
    width: usize,
    height: usize,
    /// Region colour in `[0, 1]`.
    colours: Vec<[f64; 4]>,
    /// `Region::enclosing`.
    parent: Vec<Option<u32>>,
    loop_len: Vec<u32>,
    /// Region covering each pixel at the traced positions (`u32::MAX`: none).
    base_label: Vec<u32>,
    /// `Σ_c (base_colour − input)²` per pixel, and its row sums.
    base_err: Vec<f64>,
    row_base: Vec<f64>,
    parallel: bool,
    /// Regions split into contiguous chunks of similar loop length; each chunk drops its crumbs
    /// into its own row buckets.
    chunks: Vec<DropChunk>,
    rows: Vec<RowCache>,
    /// Per-row work estimate for balancing the parallel tasks (reused).
    load: Vec<usize>,
    /// Regions flagged by the last render.
    flagged: BTreeSet<u32>,
    stats: RenderStats,
    inversion: Option<InversionChecker>,
}

impl<'a> Generative<'a> {
    /// Set-up: called once per smoother run, before the first phase, with
    /// the graph at its traced positions (`pos0` is what matters).
    pub fn new(image: &'a RgbaImage, graph: &VectorGraph) -> Self {
        let (width, height) = (image.width as usize, image.height as usize);
        debug_assert_eq!((graph.width as usize, graph.height as usize), (width, height), "image and graph sizes differ");
        let colours: Vec<[f64; 4]> = graph.regions.iter().map(|r| r.color.map(|b| b as f64 * INV255)).collect();
        let parent = graph.regions.iter().map(|r| r.enclosing).collect();
        let loop_len = graph.regions.iter().map(|r| r.loop_nodes.len() as u32).collect();
        let base_label = traced_labels(graph, width, height);
        let mut base_err = vec![0.0; width * height];
        let mut row_base = vec![0.0; height];
        for (y, rb) in row_base.iter_mut().enumerate() {
            let mut s = 0.0;
            for x in 0..width {
                let i = y * width + x;
                let e = match base_label[i] {
                    u32::MAX => 0.0,
                    l => sq_err(&colours[l as usize], image.pixels[i]),
                };
                base_err[i] = e;
                s += e;
            }
            *rb = s;
        }
        Self {
            image,
            width,
            height,
            colours,
            parent,
            loop_len,
            base_label,
            base_err,
            row_base,
            parallel: true,
            chunks: drop_chunks(graph, height),
            rows: vec![RowCache::default(); height],
            load: Vec::with_capacity(height),
            flagged: BTreeSet::new(),
            stats: RenderStats::default(),
            inversion: None,
        }
    }

    /// Process pixel rows with `rayon` (default) or serially. Results are bit-identical.
    pub fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Regions flagged for an inversion check by the last potential evaluation.
    pub fn flagged_regions(&self) -> &BTreeSet<u32> {
        &self.flagged
    }

    /// Statistics of the last potential evaluation.
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// Render the graph at its current positions: RGBA in `[0, 1]`, row-major. Also leaves the
    /// render cache valid for [`Measurement::add_gradient`].
    pub fn render(&mut self, graph: &VectorGraph) -> Vec<[f64; 4]> {
        self.evaluate(graph);
        let mut out: Vec<[f64; 4]> = self
            .base_label
            .iter()
            .zip(&self.image.pixels)
            .map(|(&l, &p)| if l == u32::MAX { p.map(|b| b as f64 * INV255) } else { self.colours[l as usize] })
            .collect();
        for (y, row) in self.rows.iter().enumerate() {
            for p in &row.pixels {
                out[y * self.width + p.x as usize] = p.colour;
            }
        }
        out
    }

    /// The IRIC neighbour lists, built on first use from the traced positions.
    fn checker(&mut self, graph: &VectorGraph) -> &InversionChecker {
        self.inversion.get_or_insert_with(|| InversionChecker::new(graph))
    }

    /// Test every region flagged by the last render
    /// (ascending), clear the set, return 1 when any node was newly flagged.
    pub fn check_flagged_regions(&mut self, graph: &mut VectorGraph) -> u32 {
        let regions = std::mem::take(&mut self.flagged);
        if regions.is_empty() {
            return 0;
        }
        let checker = self.checker(graph);
        let total: u32 = regions.iter().map(|&r| checker.flag_region(graph, r as usize)).sum();
        (total > 0) as u32
    }

    /// Full inversion check (decrement countdowns, test every region).
    pub fn flag_inversion_nodes(&mut self, graph: &mut VectorGraph) -> u32 {
        self.checker(graph).flag_all(graph)
    }

    /// Drop crumbs, close and colour every row, return `U`.
    fn evaluate(&mut self, graph: &VectorGraph) -> f64 {
        if self.parallel { on_worker(|| self.evaluate_inner(graph)) } else { self.evaluate_inner(graph) }
    }

    fn evaluate_inner(&mut self, graph: &VectorGraph) -> f64 {
        debug_assert_eq!(graph.regions.len(), self.colours.len(), "graph topology changed");
        let (width, height) = (self.width as i64, self.height as i64);
        let drop = |c: &mut DropChunk| c.drop_crumbs(graph, width, height);
        if self.parallel {
            self.chunks.par_iter_mut().for_each(drop);
        } else {
            self.chunks.iter_mut().for_each(drop);
        }
        self.flagged.clear();
        self.flagged.extend(self.chunks.iter().flat_map(|c| c.flagged.iter().copied()));
        let crumbs: u64 = self.chunks.iter().flat_map(|c| c.rows.iter()).map(|b| b.len() as u64).sum();

        let shared = Shared {
            image: self.image,
            colours: &self.colours,
            parent: &self.parent,
            loop_len: &self.loop_len,
            base_err: &self.base_err,
        };
        let chunks = &self.chunks;
        if self.parallel {
            self.load.clear();
            self.load.extend((0..self.height).map(|y| chunks.iter().map(|c| c.rows[y].len()).sum::<usize>()));
            balanced_parts(&mut self.rows, &self.load).into_par_iter().for_each(|(y0, part)| {
                for (i, rc) in part.iter_mut().enumerate() {
                    process_row(&shared, chunks, y0 + i, rc);
                }
            });
        } else {
            for (y, rc) in self.rows.iter_mut().enumerate() {
                process_row(&shared, chunks, y, rc);
            }
        }

        let mut total = 0.0;
        let mut stats = RenderStats { crumbs, ..Default::default() };
        for (rc, base) in self.rows.iter().zip(&self.row_base) {
            total += base + rc.delta;
            self.flagged.extend(rc.flagged.iter().copied());
            stats.covered += rc.pixels.len() as u32;
            stats.invalid += rc.invalid;
        }
        self.stats = stats;
        0.5 * total
    }

    /// Gradient from the cache of the last [`evaluate`](Self::evaluate).
    fn gradient(&mut self, graph: &VectorGraph, grad: &mut [Vec2]) {
        if self.parallel {
            on_worker(|| self.gradient_inner(graph, grad));
        } else {
            self.gradient_inner(graph, grad);
        }
    }

    fn gradient_inner(&mut self, graph: &VectorGraph, grad: &mut [Vec2]) {
        if self.parallel {
            self.load.clear();
            self.load.extend(self.rows.iter().map(|rc| rc.crumbs.len()));
            balanced_parts(&mut self.rows, &self.load).into_par_iter().for_each(|(_, part)| {
                part.iter_mut().for_each(|rc| row_gradient(graph, rc));
            });
        } else {
            self.rows.iter_mut().for_each(|rc| row_gradient(graph, rc));
        }
        for rc in &self.rows {
            for &(k, v) in &rc.grad {
                grad[k as usize] += v;
            }
        }
    }

    /// Initial position of every node not on the image border.
    fn shift_initial_positions(&self, graph: &mut VectorGraph) {
        let (w, h) = (self.width as i64, self.height as i64);
        // Palette-index mode: a pixel's id is its region's palette index.
        // Regions without one (mean-colour segmentation) get a private id instead.
        let n_pal = graph.regions.iter().map(|r| r.palette_index + 1).max().unwrap_or(0).max(0) as i64;
        let ids: Vec<i64> = graph
            .regions
            .iter()
            .enumerate()
            .map(|(ri, r)| if r.palette_index >= 0 { r.palette_index as i64 } else { n_pal + ri as i64 })
            .collect();
        let mut id_colour = vec![[0.0f32; 4]; (n_pal + graph.regions.len() as i64) as usize];
        for (ri, &id) in ids.iter().enumerate() {
            id_colour[id as usize] = color_f(graph.regions[ri].color);
        }
        let id_at = |x: i64, y: i64| -> i64 {
            if x < 0 || y < 0 || x >= w || y >= h {
                return -1;
            }
            match self.base_label[(y * w + x) as usize] {
                u32::MAX => -1,
                l => ids[l as usize],
            }
        };
        let source = TracedBlendSource { width: self.width, height: self.height, image: self.image, id_colour: &id_colour, id_at: &id_at };
        let (gw, gh) = (graph.width as f64, graph.height as f64);
        let shifts: Vec<(usize, Vec2)> = graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !(n.pos0.x == 0.0 || n.pos0.x == gw || n.pos0.y == 0.0 || n.pos0.y == gh))
            .map(|(k, n)| {
                // The 2×2 pixel block around the lattice point.
                let (i, j) = (n.pos0.x as i64 - 1, n.pos0.y as i64 - 1);
                let block = [id_at(i, j), id_at(i + 1, j), id_at(i, j + 1), id_at(i + 1, j + 1)];
                let mut m = [0.0f64; 4];
                for dj in 0..2 {
                    for di in 0..2 {
                        let (x, y) = (i + di, j + dj);
                        if x < 0 || y < 0 || x >= w || y >= h {
                            continue;
                        }
                        // Soft palette weights of this pixel (`compute_pixel_f`, no 24-bit mode).
                        let blend = compute_pixel_f(&source, x as usize, y as usize, -1, -1, false);
                        let pids = &blend.ids[..blend.n];
                        // Weight of each block label in this pixel's blend, own label (entry 0)
                        // excluded; the four lookups count a repeated label repeatedly.
                        for id in block {
                            if let Some(p) = pids.iter().position(|&q| i64::from(q) == id) {
                                if p > 0 {
                                    m[(di + 2 * dj) as usize] += blend.weights[p];
                                }
                            }
                        }
                    }
                }
                let dx = 0.5 * (-DIAG * (m[2] - m[1]) - DIAG * (m[0] - m[3]));
                let dy = 0.5 * (DIAG * (m[2] - m[1]) - DIAG * (m[0] - m[3]));
                let c = |v: f64| v.clamp(-INIT_SHIFT_CLAMP, INIT_SHIFT_CLAMP);
                (k, Vec2::new(c(dx), c(dy)))
            })
            .collect();
        for (k, d) in shifts {
            graph.nodes[k].pos += d;
        }
    }
}

impl Measurement for Generative<'_> {
    fn potential(&mut self, graph: &VectorGraph) -> f64 {
        self.evaluate(graph)
    }

    fn add_gradient(&mut self, graph: &VectorGraph, grad: &mut [Vec2]) {
        self.gradient(graph, grad);
    }

    fn initialize_positions(&mut self, graph: &mut VectorGraph) {
        self.shift_initial_positions(graph);
    }

    /// End-of-iteration inversion checks.
    fn end_of_iteration(&mut self, graph: &mut VectorGraph, iteration: u32, optimizer_type: i32) -> IterationEvent {
        if optimizer_type == 0 {
            let changed = if iteration % INVERSION_FULL_CHECK_PERIOD == INVERSION_FULL_CHECK_PERIOD - 1 {
                self.flag_inversion_nodes(graph)
            } else {
                self.check_flagged_regions(graph)
            };
            if changed != 0 { IterationEvent::ForceCgReset } else { IterationEvent::None }
        } else {
            let decremented = decrement_counts(graph);
            let flagged = self.check_flagged_regions(graph);
            if decremented as i64 != -(flagged as i64) { IterationEvent::ResetBestYet } else { IterationEvent::None }
        }
    }

    /// The final full inversion check.
    fn finish(&mut self, graph: &mut VectorGraph) {
        self.flag_inversion_nodes(graph);
    }
}

fn sq_err(c: &[f64; 4], p: [u8; 4]) -> f64 {
    (0..4).map(|k| (c[k] - p[k] as f64 * INV255).powi(2)).sum()
}

/// Run `op` on a `rayon` worker thread. The smoother is driven from the caller's thread; every
/// parallel iterator started from a non-worker thread is injected into the pool and blocks on a
/// latch, a wake-up round trip that costs more than the work of one pass. Entering the pool once
/// per evaluation makes the passes inside it start from a worker (results are unaffected).
fn on_worker<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    rayon::scope(|_| op())
}

/// Split `rows` into at most [`PAR_TASKS`] contiguous parts of similar total `load`, each with
/// the index of its first row. Rows are independent, so the split never affects results.
fn balanced_parts<'r>(rows: &'r mut [RowCache], load: &[usize]) -> Vec<(usize, &'r mut [RowCache])> {
    let total: usize = load.iter().sum();
    let target = total.div_ceil(PAR_TASKS).max(1);
    let mut parts = Vec::with_capacity(PAR_TASKS + 1);
    let mut rest = rows;
    let (mut start, mut acc) = (0, 0);
    for (y, &l) in load.iter().enumerate() {
        acc += l;
        if acc >= target || y + 1 == load.len() {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(y + 1 - start);
            parts.push((start, part));
            rest = tail;
            start = y + 1;
            acc = 0;
        }
    }
    parts
}

// ---------------------------------------------------------------- breadcrumbs

/// Contiguous range of regions whose crumbs are dropped by one task.
#[derive(Clone, Debug, Default)]
struct DropChunk {
    regions: std::ops::Range<usize>,
    /// One crumb bucket per pixel row, in drop order.
    rows: Vec<Vec<Crumb>>,
    /// Regions whose total turning is not 2π.
    flagged: Vec<u32>,
}

/// Split the regions into at most [`PAR_TASKS`] contiguous chunks of similar total loop length.
fn drop_chunks(graph: &VectorGraph, height: usize) -> Vec<DropChunk> {
    let total: usize = graph.regions.iter().map(|r| r.loop_nodes.len()).sum();
    let target = total.div_ceil(PAR_TASKS).max(1);
    let mut chunks = Vec::new();
    let (mut start, mut acc) = (0, 0);
    for (ri, r) in graph.regions.iter().enumerate() {
        acc += r.loop_nodes.len();
        if acc >= target || ri + 1 == graph.regions.len() {
            chunks.push(DropChunk { regions: start..ri + 1, rows: vec![Vec::new(); height], flagged: Vec::new() });
            start = ri + 1;
            acc = 0;
        }
    }
    chunks
}

impl DropChunk {
    /// The crumb-dropping half of the potential for this chunk's regions.
    fn drop_crumbs(&mut self, graph: &VectorGraph, width: i64, height: i64) {
        for b in &mut self.rows {
            b.clear();
        }
        self.flagged.clear();
        let mut dropper = Dropper { width, height, rows: &mut self.rows, region: 0, node: 0, winding: 0.0 };
        for ri in self.regions.clone() {
            let lp = &graph.regions[ri].loop_nodes;
            let n = lp.len();
            if n == 0 {
                continue;
            }
            let pos = |i: usize| graph.nodes[lp[i % n] as usize].pos;
            let angle = |i: usize| {
                let d = pos(i + 1) - pos(i);
                d.y.atan2(d.x)
            };
            dropper.region = ri as u32;
            let mut winding = 0.0;
            let mut prev = angle(0);
            for e in 0..=n {
                if e > 0 {
                    let a = angle(e % n);
                    let mut turn = a - prev;
                    if turn > PI {
                        turn -= TAU;
                    } else if turn < -PI {
                        turn += TAU;
                    }
                    winding += turn;
                    prev = a;
                }
                if e < n {
                    dropper.node = e as i32;
                    dropper.winding = winding;
                    dropper.drop_edge(pos(e), pos(e + 1));
                }
            }
            if (winding - TAU).abs() > WINDING_TOL {
                self.flagged.push(ri as u32);
            }
        }
    }
}

/// Crumb sink of one region edge.
struct Dropper<'b> {
    width: i64,
    height: i64,
    rows: &'b mut [Vec<Crumb>],
    region: u32,
    node: i32,
    winding: f64,
}

impl Dropper<'_> {
    /// Store a crumb in pixel `(px, py)`
    /// if it is inside the image, computing its border position.
    fn put(&mut self, px: i64, py: i64, flags: u32, x: f64, y: f64) {
        if px < 0 || py < 0 || px >= self.width || py >= self.height {
            return;
        }
        let (fx, fy) = (px as f64, py as f64);
        let perim = if flags & CR_BORDER == 0 {
            -1.0
        } else if flags & CR_VLINE == 0 {
            // On a horizontal line: top edge runs 0 → 1, bottom edge 2 → 3.
            if fy != y { 3.0 - (x - fx) } else { x - fx }
        } else if fx != x {
            // Right edge 1 → 2.
            (y - fy) + 1.0
        } else {
            // Left edge 3 → 4.
            4.0 - (y - fy)
        };
        self.rows[py as usize].push(Crumb {
            x,
            y,
            perim,
            winding: self.winding,
            px: px as u32,
            flags,
            node: self.node,
            region: self.region,
        });
    }

    /// Walk the edge `p → q`, including the pixel-index shifts for vertices on grid lines and
    /// the truncating integer casts.
    fn drop_edge(&mut self, p: Vec2, q: Vec2) {
        let d = q - p;
        let (fx, fy) = (p.x.floor(), p.y.floor());
        if p.x != fx && p.y != fy {
            self.put(fx as i64, fy as i64, F_VERTEX_INSIDE, p.x, p.y);
        } else {
            // On a grid line: the crumb goes into the pixel the edge heads into.
            let sx = if d.x < 0.0 { -1 } else { 0 };
            let sy = if d.y < 0.0 { -1 } else { 0 };
            let (ix, iy) = (fx as i64, fy as i64);
            let (px, py, f) = if p.x != fx {
                (ix, iy + sy, F_START_H)
            } else if p.y != fy {
                (ix + sx, iy, F_START_V)
            } else {
                (ix + sx, iy + sy, F_START_CORNER)
            };
            self.put(px, py, f, p.x, p.y);
        }
        if !(d.x.is_finite() && d.y.is_finite()) {
            return;
        }
        let cap = d.x.abs().ceil() as usize + d.y.abs().ceil() as usize + 4;
        let (mut cx, mut cy) = (p.x, p.y);
        for _ in 0..cap {
            let (tx, nx) = if d.x > 0.0 {
                let nx = cx.floor() + 1.0;
                ((nx - p.x) / d.x, nx)
            } else if d.x < 0.0 {
                let nx = cx.ceil() - 1.0;
                ((nx - p.x) / d.x, nx)
            } else {
                (2.0, cx)
            };
            let (ty, ny) = if d.y > 0.0 {
                let ny = cy.floor() + 1.0;
                ((ny - p.y) / d.y, ny)
            } else if d.y < 0.0 {
                let ny = cy.ceil() - 1.0;
                ((ny - p.y) / d.y, ny)
            } else {
                (2.0, cy)
            };
            if tx >= 1.0 && ty >= 1.0 {
                // End vertex: dropped here only when it lies on a grid line (into the pixel the
                // edge arrives from); otherwise it is the next edge's start crumb.
                let (qx, qy) = (q.x.floor(), q.y.floor());
                if q.x != qx && q.y != qy {
                    return;
                }
                let sx = if d.x > 0.0 { -1 } else { 0 };
                let sy = if d.y > 0.0 { -1 } else { 0 };
                let (ix, iy) = (q.x as i64, q.y as i64);
                let (px, py, f) = if q.x != qx {
                    (ix, iy + sy, F_END_H)
                } else if q.y != qy {
                    (ix + sx, iy, F_END_V)
                } else {
                    (ix + sx, iy + sy, F_END_CORNER)
                };
                self.put(px, py, f, q.x, q.y);
                return;
            }
            // Crossing of a horizontal line (y fixed) or a vertical line (x fixed).
            let (x, y, f, ox, oy) =
                if ty <= tx { (ty * d.x + p.x, ny, F_CROSS_H, 0, -1) } else { (nx, tx * d.y + p.y, F_CROSS_V, -1, 0) };
            let (ix, iy) = (x as i64, y as i64);
            if ix as f64 != x || iy as f64 != y {
                self.put(ix, iy, f, x, y);
                self.put(ix + ox, iy + oy, f, x, y);
            } else {
                for (ox, oy) in [(0, 0), (-1, 0), (0, -1), (-1, -1)] {
                    self.put(ix + ox, iy + oy, F_CROSS_CORNER, x, y);
                }
            }
            cx = x;
            cy = y;
        }
    }
}

// ---------------------------------------------------------------- per-pixel work

/// Close, colour and cache one pixel row.
fn process_row(sh: &Shared, chunks: &[DropChunk], y: usize, rc: &mut RowCache) {
    rc.delta = 0.0;
    rc.crumbs.clear();
    rc.runs.clear();
    rc.pixels.clear();
    rc.flagged.clear();
    rc.invalid = 0;
    // The row's crumbs in drop order (chunks hold ascending region ranges), then grouped by
    // pixel keeping that order (region, then edge) within each pixel.
    let mut bucket = std::mem::take(&mut rc.bucket);
    bucket.clear();
    for c in chunks {
        bucket.extend_from_slice(&c.rows[y]);
    }
    // Sort compact unique keys `(px << 32) | position` instead of the 56-byte crumbs: the same
    // `(px, drop order)` order, a fraction of the memory traffic.
    let mut keys = std::mem::take(&mut rc.keys);
    keys.clear();
    keys.extend(bucket.iter().enumerate().map(|(i, c)| (u64::from(c.px) << 32) | i as u64));
    keys.sort_unstable();
    let mut pixel = std::mem::take(&mut rc.pixel);
    let mut closed = std::mem::take(&mut rc.closed);
    let mut spans = std::mem::take(&mut rc.spans);
    let mut i = 0;
    while i < keys.len() {
        let px = (keys[i] >> 32) as u32;
        pixel.clear();
        while i < keys.len() && (keys[i] >> 32) as u32 == px {
            pixel.push(bucket[(keys[i] & 0xffff_ffff) as usize]);
            i += 1;
        }
        closed.clear();
        spans.clear();
        close_pixel(&pixel, px, y as u32, sh.loop_len, &mut closed, &mut spans);
        if !spans.is_empty() {
            pixel_colour(sh, px as usize, y, &closed, &spans, rc);
        }
    }
    rc.closed = closed;
    rc.spans = spans;
    rc.pixel = pixel;
    rc.keys = keys;
    rc.bucket = bucket;
}

/// Close one pixel's crumbs (in drop order): every region's crumbs form one
/// run; runs of one crumb are dropped, corners inserted, runs of ≤ 2 crumbs removed. Appends
/// the closed runs to `out` and their ranges to `spans`.
fn close_pixel(list: &[Crumb], px: u32, py: u32, loop_len: &[u32], out: &mut Vec<Crumb>, spans: &mut Vec<(u32, u32)>) {
    let mut i = 0;
    while i < list.len() {
        let region = list[i].region;
        let mut j = i + 1;
        while j < list.len() && list[j].region == region {
            j += 1;
        }
        if j - i >= 2 {
            let n = loop_len[region as usize] as i32;
            let start = out.len();
            for k in i..j - 1 {
                out.push(list[k]);
                if corners_between(&list[k], &list[k + 1], n) {
                    insert_corners(&list[k], &list[k + 1], px, py, out);
                }
            }
            out.push(list[j - 1]);
            if corners_closing(&list[j - 1], &list[i], n) {
                insert_corners(&list[j - 1], &list[i], px, py, out);
            }
            if out.len() - start <= 2 {
                out.truncate(start);
            } else {
                spans.push((start as u32, out.len() as u32));
            }
        }
        i = j;
    }
}

/// Consecutive vertex crumbs of edges `e` and `e + 1` at the same border point.
fn same_point_consecutive(c1: &Crumb, c2: &Crumb, n: i32) -> bool {
    n > 0 && (c1.node + 1) % n == c2.node && c1.perim == c2.perim
}

/// Whether corner insertion applies: both crumbs on the pixel border, on different edges, not the
/// same point reached twice, and not two corners on a common pixel edge.
fn corners_between(c1: &Crumb, c2: &Crumb, n: i32) -> bool {
    c1.flags & c2.flags & CR_BORDER != 0
        && c1.node != c2.node
        && !same_point_consecutive(c1, c2, n)
        && (c1.flags & c2.flags & CR_CORNER == 0 || (c1.x != c2.x && c1.y != c2.y))
}

/// Whether closing the run from its last crumb back to its first.
fn corners_closing(last: &Crumb, first: &Crumb, n: i32) -> bool {
    last.flags & first.flags & CR_BORDER != 0 && !same_point_consecutive(last, first, n)
}

/// Synthetic crumbs at the pixel corners passed when
/// walking the border from `c1` to `c2`, clockwise (increasing perimeter) when the loop turns
/// by a non-negative amount between them, else counter-clockwise.
fn insert_corners(c1: &Crumb, c2: &Crumb, px: u32, py: u32, out: &mut Vec<Crumb>) {
    let mut dw = c2.winding - c1.winding;
    if c2.node < c1.node {
        dw += TAU;
    }
    let corner = |k: i32| {
        let u = k.rem_euclid(4);
        Crumb {
            x: (px + u32::from(u == 1 || u == 2)) as f64,
            y: (py + u32::from(u >= 2)) as f64,
            perim: u as f64,
            winding: 0.0,
            px,
            flags: F_SYNTHETIC,
            node: SYNTHETIC_NODE,
            region: c1.region,
        }
    };
    if dw >= 0.0 {
        let t = c2.perim.ceil() as i32;
        let end = if c1.perim <= c2.perim { t } else { t + 4 };
        let mut k = (c1.perim + 1.0) as i32;
        while k < end {
            out.push(corner(k));
            k += 1;
        }
    } else {
        let t = c2.perim.floor() as i32;
        let end = if c2.perim <= c1.perim { t } else { t - 4 };
        let mut k = (c1.perim - 5.0) as i32 + 4;
        while end < k {
            out.push(corner(k));
            k -= 1;
        }
    }
}

/// Pixel colour plus the per-run gradient weights.
fn pixel_colour(sh: &Shared, px: usize, py: usize, closed: &[Crumb], spans: &[(u32, u32)], rc: &mut RowCache) {
    let input = sh.image.pixels[py * sh.image.width as usize + px].map(|b| b as f64 * INV255);
    let entries = &mut rc.entries;
    entries.clear();
    let mut colour = [0.0f64; 4];
    let mut total = 0.0;
    let mut bad = false;
    for &(s, e) in spans {
        let run = &closed[s as usize..e as usize];
        let mut a = 0.0;
        for k in 0..run.len() - 1 {
            a += run[k].x * run[k + 1].y - run[k].y * run[k + 1].x;
        }
        let (l, f) = (run[run.len() - 1], run[0]);
        let a = (l.x * f.y - l.y * f.x + a) * 0.5;
        let r = run[0].region;
        let c = &sh.colours[r as usize];
        for ch in 0..4 {
            colour[ch] += c[ch] * a;
        }
        entries.push((r, a));
        total += a;
        if a < 0.0 && sh.loop_len[r as usize] >= MIN_LOOP_FOR_BAD {
            bad = true;
        }
    }
    let nruns = entries.len();
    // ∂colour/∂A_g (exact derivative of the compositing below).
    let dcol = &mut rc.dcol;
    dcol.clear();
    dcol.extend(entries.iter().map(|&(r, _)| sh.colours[r as usize]));
    let mut valid = !bad;
    if !bad && (total - 1.0).abs() > COVERAGE_TOL {
        // Island fix-up through `Region.enclosing`.
        let mut background: Option<u32> = None;
        for i in 0..nruns {
            if let Some(p) = sh.parent[entries[i].0 as usize] {
                if !entries[..nruns].iter().any(|e| e.0 == p) && background.is_none() {
                    background = Some(p);
                }
            }
        }
        if let Some(b) = background {
            let c = &sh.colours[b as usize];
            for ch in 0..4 {
                colour[ch] += c[ch];
            }
            total += 1.0;
            entries.push((b, 1.0));
        }
        // coef[e·nruns + g] = ∂(weight of entry e)/∂A_g.
        let ne = entries.len();
        let coef = &mut rc.coef;
        coef.clear();
        coef.resize(ne * nruns, 0.0);
        for g in 0..nruns {
            coef[g * nruns + g] = 1.0;
        }
        for i in 0..nruns {
            let target = match sh.parent[entries[i].0 as usize] {
                Some(p) => entries.iter().position(|e| e.0 == p),
                None => background.map(|_| ne - 1),
            };
            if let Some(j) = target {
                let a = entries[i].1;
                let c = sh.colours[entries[j].0 as usize];
                for ch in 0..4 {
                    colour[ch] -= c[ch] * a;
                }
                entries[j].1 -= a;
                total -= a;
                for g in 0..nruns {
                    let ci = coef[i * nruns + g];
                    if ci != 0.0 {
                        coef[j * nruns + g] -= ci;
                        for ch in 0..4 {
                            dcol[g][ch] -= c[ch] * ci;
                        }
                    }
                }
            }
        }
        if entries.iter().any(|e| e.1 < 0.0) {
            valid = false;
        }
    }
    if valid && (total - 1.0).abs() > COVERAGE_TOL {
        valid = false;
    }
    let x = px as u32;
    if !valid {
        rc.flagged.extend(entries.iter().map(|e| e.0));
        rc.invalid += 1;
        rc.delta -= sh.base_err[py * sh.image.width as usize + px];
        rc.pixels.push(PixelRec { x, colour: input, valid: false });
        return;
    }
    let r: [f64; 4] = std::array::from_fn(|ch| colour[ch] - input[ch]);
    let err: f64 = r.iter().map(|v| v * v).sum();
    rc.delta += err - sh.base_err[py * sh.image.width as usize + px];
    rc.pixels.push(PixelRec { x, colour, valid: true });
    let offset = rc.crumbs.len() as u32;
    rc.crumbs.extend_from_slice(closed);
    for (g, &(s, e)) in spans.iter().enumerate() {
        let w = 0.5 * (0..4).map(|ch| dcol[g][ch] * r[ch]).sum::<f64>();
        rc.runs.push(RunRec { start: offset + s, end: offset + e, region: closed[s as usize].region, w });
    }
}

/// Gradient of every valid pixel of a row, as an ordered contribution list.
fn row_gradient(graph: &VectorGraph, rc: &mut RowCache) {
    let out = &mut rc.grad;
    out.clear();
    for run in &rc.runs {
        let lp = &graph.regions[run.region as usize].loop_nodes;
        let (s, e) = (run.start as usize, run.end as usize);
        let w = run.w;
        for k in s..e {
            let a = &rc.crumbs[k];
            let b = &rc.crumbs[if k + 1 < e { k + 1 } else { s }];
            propagate(graph, lp, a, Vec2::new(w * b.y, -w * b.x), out);
            propagate(graph, lp, b, Vec2::new(-w * a.y, w * a.x), out);
        }
    }
}

/// Pass the gradient `g` w.r.t. crumb `c`'s position on to the loop nodes it depends on.
fn propagate(graph: &VectorGraph, lp: &[u32], c: &Crumb, g: Vec2, out: &mut Vec<(u32, Vec2)>) {
    if c.node < 0 {
        return;
    }
    let n = lp.len();
    let mut i = c.node as usize % n;
    if c.flags & CR_END != 0 {
        i = (i + 1) % n;
    }
    if c.flags & CR_VERTEX != 0 {
        push(out, lp[i], g);
        return;
    }
    let i2 = (i + 1) % n;
    let (n0, n1) = (graph.nodes[lp[i] as usize].pos, graph.nodes[lp[i2] as usize].pos);
    // Free axis u (0 = x, 1 = y) of the crossing; the edge's own direction decides when it runs
    // along the grid line.
    let u = if c.flags & CR_HLINE == 0 {
        if n0.x == n1.x { usize::from(n0.y == n1.y) } else { 1 }
    } else {
        usize::from(n0.y == n1.y)
    };
    let comp = |v: Vec2, k: usize| if k == 0 { v.x } else { v.y };
    let f = 1 - u;
    let den = comp(n0, f) - comp(n1, f);
    if den == 0.0 {
        return;
    }
    let s = (comp(Vec2::new(c.x, c.y), f) - comp(n1, f)) / den;
    let ratio = (comp(n0, u) - comp(n1, u)) / den;
    let gu = comp(g, u);
    let vec = |du: f64, df: f64| if u == 0 { Vec2::new(du, df) } else { Vec2::new(df, du) };
    push(out, lp[i], vec(s * gu, -s * ratio * gu));
    push(out, lp[i2], vec((1.0 - s) * gu, -(1.0 - s) * ratio * gu));
}

/// Append a contribution, adding it to the previous one when it is for the same node (consecutive
/// crumbs mostly share nodes; this shrinks the serial merge). Both execution paths do the same.
fn push(out: &mut Vec<(u32, Vec2)>, node: u32, g: Vec2) {
    match out.last_mut() {
        Some((k, v)) if *k == node => *v += g,
        _ => out.push((node, g)),
    }
}

// ---------------------------------------------------------------- traced label raster

/// Region covering each pixel centre at the traced positions (`pos0`): even–odd scanline fill
/// of every loop, outer regions first (by depth of the `enclosing` chain) so islands paint over
/// their parents.
fn traced_labels(graph: &VectorGraph, width: usize, height: usize) -> Vec<u32> {
    let nr = graph.regions.len();
    let depth = |mut r: usize| {
        let mut d = 0;
        while let Some(e) = graph.regions[r].enclosing {
            d += 1;
            r = e as usize;
            if d > nr {
                break;
            }
        }
        d
    };
    let mut order: Vec<(usize, usize)> = (0..nr).map(|r| (depth(r), r)).collect();
    order.sort();
    let mut labels = vec![u32::MAX; width * height];
    let mut rows: Vec<Vec<f64>> = vec![Vec::new(); height];
    for &(_, r) in &order {
        let lp = &graph.regions[r].loop_nodes;
        let n = lp.len();
        if n < 3 {
            continue;
        }
        let (mut ylo, mut yhi) = (usize::MAX, 0);
        for i in 0..n {
            let p = graph.nodes[lp[i] as usize].pos0;
            let q = graph.nodes[lp[(i + 1) % n] as usize].pos0;
            if p.y == q.y {
                continue;
            }
            let (a, b) = if p.y < q.y { (p, q) } else { (q, p) };
            // Pixel centres y + 0.5 in [a.y, b.y).
            let y0 = ((a.y - 0.5).ceil().max(0.0)) as usize;
            let y1 = ((b.y - 0.5).ceil().max(0.0) as usize).min(height);
            for (y, row) in rows.iter_mut().enumerate().take(y1).skip(y0) {
                let yc = y as f64 + 0.5;
                row.push(a.x + (yc - a.y) * (b.x - a.x) / (b.y - a.y));
            }
            if y0 < y1 {
                ylo = ylo.min(y0);
                yhi = yhi.max(y1);
            }
        }
        for (y, row) in rows.iter_mut().enumerate().take(yhi).skip(ylo.min(yhi)) {
            row.sort_by(f64::total_cmp);
            for pair in row.chunks_exact(2) {
                let x0 = ((pair[0] - 0.5).ceil().max(0.0) as usize).min(width);
                let x1 = ((pair[1] - 0.5).ceil().max(0.0) as usize).min(width);
                for l in &mut labels[y * width + x0..y * width + x1] {
                    *l = r as u32;
                }
            }
            row.clear();
        }
    }
    labels
}

// ---------------------------------------------------------------- soft palette weights

/// The traced labels as a soft-weights source in palette-index mode: a pixel's id is its
/// region's palette index (or a private id for regions without one), colours are `color_f` of the region colour.
struct TracedBlendSource<'s> {
    width: usize,
    height: usize,
    image: &'s RgbaImage,
    id_colour: &'s [[f32; 4]],
    id_at: &'s dyn Fn(i64, i64) -> i64,
}

impl BlendSource for TracedBlendSource<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn id_at(&self, x: usize, y: usize) -> i32 {
        (self.id_at)(x as i64, y as i64) as i32
    }
    fn color_of(&self, id: i32) -> [f32; 4] {
        self.id_colour[id as usize]
    }
    fn pixel_color(&self, x: usize, y: usize) -> [f32; 4] {
        color_f(self.image.get(x as u32, y as u32))
    }
}
