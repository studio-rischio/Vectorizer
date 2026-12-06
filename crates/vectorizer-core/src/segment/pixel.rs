//! PixelSegmenter: quadtree over-segmentation + annealed merge-and-swap.
//!
//! All loops run in raster order and act immediately
//! (Gauss–Seidel): merges go through the union–find, swaps write labels, and later decisions in
//! the same sweep see the updated statistics. Only order-independent per-pixel work is
//! parallelised (see `assign_nearest_palette`).

use std::collections::BTreeSet;

use rayon::prelude::*;

use super::pixel_map::{N4, N8, boundary_mask_update8};
use super::segmentation::PixelSegmentation;
use crate::params::EngineParams;
use crate::progress::{Progress, Stage};
use crate::types::{Palette, Rgba8};
use crate::{Error, Result};

/// Which neighbour pairs [`PixelSegmenter::merge_and_swap_loop`] visits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeConnectedness {
    /// 0: forward 4-neighbour pairs (E, S), merge or swap.
    Connected4,
    /// 1: all 8 neighbours, merge or swap.
    Connected8,
    /// 2: forward 4-neighbour pairs, merge whenever either side is below `min_num_pixels`.
    MinNumPixels,
}

/// Outcome of [`PixelSegmenter::consider_merge_and_swap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeSwap {
    Nothing = 0,
    Merged = 1,
    /// `k1` moved into `b`.
    SwappedFirst = 2,
    /// `k2` moved into `a`.
    SwappedSecond = 3,
}

/// Threshold constant (10.0, not a preset parameter), used only by
/// `cluster_colors_and_generate_palette`.
pub const CLUSTER_THRESH: f32 = 10.0;

/// Segments with more than this many pixels are "big" in `cluster_colors_and_generate_palette`.
const BIG_SEGMENT_MIN: i32 = 10;
/// At most this many big segments are considered.
const MAX_BIG_SEGMENTS: usize = 100;

/// Side of the top-level quadtree blocks.
const QUADTREE_BLOCK: usize = 16;

/// `lambda_factor = expf(logf(λ_f/λ_i) / (max_iterations · rise_fraction))`, single precision.
/// A non-finite result (λ_i ≤ 0, zero rise length) degenerates to a jump
/// straight to `λ_final` on the first step.
pub fn lambda_factor(lambda_initial: f32, lambda_final: f32, max_iterations: i32, rise_fraction: f32) -> f32 {
    let f = ((lambda_final / lambda_initial).ln() / (max_iterations as f32 * rise_fraction)).exp();
    if f.is_finite() { f } else { f32::INFINITY }
}

/// One λ step: `λ ← min(λ · factor, λ_final)`.
#[inline]
pub fn step_lambda(lambda: f32, factor: f32, lambda_final: f32) -> f32 {
    (lambda * factor).min(lambda_final)
}

/// The full λ schedule: entry `t` is the λ used during merge-and-swap iteration `t`.
pub fn lambda_schedule(lambda_initial: f32, lambda_final: f32, max_iterations: i32, rise_fraction: f32) -> Vec<f32> {
    let f = lambda_factor(lambda_initial, lambda_final, max_iterations, rise_fraction);
    let mut l = lambda_initial;
    (0..max_iterations.max(0))
        .map(|_| {
            let cur = l;
            l = step_lambda(l, f, lambda_final);
            cur
        })
        .collect()
}

/// Ward merge metric with the optional size penalty, in (RGBA/255)² units.
///
/// `|S_a|²/n_a + |S_b|²/n_b − |S_a+S_b|²/(n_a+n_b)` is evaluated in the algebraically identical,
/// cancellation-free form `n_a·n_b/(n_a+n_b) · |μ_a − μ_b|²`.
pub fn merge_metric(n_a: i32, sum_a: &[f64; 4], n_b: i32, sum_b: &[f64; 4], size_penalty_weight: f32, size_penalty_power: f32) -> f64 {
    let (na, nb) = (f64::from(n_a), f64::from(n_b));
    let mut d2 = 0.0;
    for c in 0..4 {
        let d = (sum_a[c] / na - sum_b[c] / nb) / 255.0;
        d2 += d * d;
    }
    let mut m = na * nb / (na + nb) * d2;
    if size_penalty_weight > 0.0 {
        let p = f64::from(size_penalty_power);
        m -= f64::from(size_penalty_weight) * (1.0 / nb.powf(p) + 1.0 / na.powf(p) - 1.0 / (na + nb).powf(p));
    }
    m
}

/// Squared RGBA distance of a pixel to a segment mean, both in 0..255 units.
#[inline]
fn dist2_255(p: Rgba8, mean: &[f64; 4]) -> f64 {
    (0..4).map(|c| (f64::from(p[c]) - mean[c]).powi(2)).sum()
}

#[inline]
fn check_progress(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Segment, frac.clamp(0.0, 1.0)) { Ok(()) } else { Err(Error::Cancelled) }
}

/// Quadtree over-segmentation plus annealed merge-and-swap (parameters are the preset values).
#[derive(Clone, Debug)]
pub struct PixelSegmenter {
    pub max_iterations: i32,
    pub lambda_pre: f32,
    pub lambda_initial: f32,
    pub lambda_final: f32,
    pub min_num_pixels: i32,
    pub num_iter_btwn_renum: i32,
    pub rise_fraction: f32,
    pub size_penalty_weight: f32,
    pub size_penalty_power: f32,
    pub cluster_thresh: f32,
    /// Current λ.
    pub lambda: f32,
    /// Per-iteration multiplier.
    pub lambda_factor: f32,
}

impl PixelSegmenter {
    /// Parameters as single-precision floats.
    pub fn new(p: &EngineParams) -> Self {
        Self {
            max_iterations: p.max_iterations,
            lambda_pre: p.lambda_pre as f32,
            lambda_initial: p.lambda_initial as f32,
            lambda_final: p.lambda_final as f32,
            min_num_pixels: p.min_num_pixels,
            num_iter_btwn_renum: p.num_iter_btwn_renum,
            rise_fraction: p.rise_fraction as f32,
            size_penalty_weight: p.size_penalty_weight as f32,
            size_penalty_power: p.size_penalty_power as f32,
            cluster_thresh: CLUSTER_THRESH,
            lambda: p.lambda_initial as f32,
            lambda_factor: 1.0,
        }
    }

    /// Reset the segmentation and the λ schedule.
    pub fn initialize(&mut self, seg: &mut PixelSegmentation) {
        seg.initialize();
        self.lambda = self.lambda_initial;
        self.lambda_factor = lambda_factor(self.lambda_initial, self.lambda_final, self.max_iterations, self.rise_fraction);
    }

    /// The quadtree pass alone. Ids start at `w·h`.
    pub fn pre_segmentation(&self, seg: &mut PixelSegmentation, progress: &dyn Progress) -> Result<()> {
        let (w, h) = (seg.width(), seg.height());
        let mut qt = QuadTree { threshold: f64::from(self.lambda_pre), labels: &mut seg.map.labels, image: seg.image, w, h };
        let mut next_id = (w * h) as i64;
        for by in (0..h).step_by(QUADTREE_BLOCK) {
            check_progress(progress, 0.05 * by as f32 / h.max(1) as f32)?;
            for bx in (0..w).step_by(QUADTREE_BLOCK) {
                qt.visit(bx, by, QUADTREE_BLOCK, &mut next_id, true);
            }
        }
        Ok(())
    }

    /// Refresh statistics every `num_iter_btwn_renum`.
    pub fn consider_renumbering_segments(&self, seg: &mut PixelSegmentation, it: i32) {
        if self.num_iter_btwn_renum > 0 && (it + 1) % self.num_iter_btwn_renum == 0 {
            seg.update_statistics();
        }
    }

    /// Full over-segmentation: quadtree, annealed merge/swap sweeps, optional diagonal extrusion
    /// (`diag_extr`) and the minimum-size pass.
    pub fn over_segmentation(&mut self, seg: &mut PixelSegmentation, diag_extr: bool, progress: &dyn Progress) -> Result<()> {
        self.pre_segmentation(seg, progress)?;
        seg.update_statistics();
        let saved_min = self.min_num_pixels;
        if diag_extr {
            self.min_num_pixels = 0;
        }
        let iters = self.max_iterations.max(0);
        for it in 0..iters {
            check_progress(progress, 0.05 + 0.85 * it as f32 / iters as f32)?;
            self.merge_and_swap_loop(seg, MergeConnectedness::Connected4);
            self.consider_renumbering_segments(seg, it);
            self.lambda = step_lambda(self.lambda, self.lambda_factor, self.lambda_final);
        }
        if diag_extr {
            self.merge_and_swap_loop(seg, MergeConnectedness::Connected8);
            seg.perform_diagonal_extrusions();
            self.min_num_pixels = saved_min;
        }
        check_progress(progress, 0.9)?;
        seg.update_statistics();
        if self.min_num_pixels > 0 {
            self.merge_and_swap_loop(seg, MergeConnectedness::MinNumPixels);
            seg.update_statistics();
        }
        seg.compact();
        Ok(())
    }

    /// One sweep over the image in raster order, `j` outer, `i` inner.
    pub fn merge_and_swap_loop(&mut self, seg: &mut PixelSegmentation, t: MergeConnectedness) {
        let (w, h) = (seg.width() as i64, seg.height() as i64);
        let neighbours: &[(i32, i32)] = match t {
            MergeConnectedness::Connected4 | MergeConnectedness::MinNumPixels => &N4[..2],
            MergeConnectedness::Connected8 => &N8[..],
        };
        for j in 0..h {
            for i in 0..w {
                let k = (j * w + i) as usize;
                let mut a = seg.map.id_of(k);
                for &(di, dj) in neighbours {
                    let (ni, nj) = (i + i64::from(di), j + i64::from(dj));
                    if ni < 0 || nj < 0 || ni >= w || nj >= h {
                        continue;
                    }
                    let k2 = (nj * w + ni) as usize;
                    let b = seg.map.id_of(k2);
                    if a == b {
                        continue;
                    }
                    match t {
                        MergeConnectedness::MinNumPixels => {
                            let (na, nb) = (seg.segments[a as usize].num_pixels, seg.segments[b as usize].num_pixels);
                            if na < self.min_num_pixels || nb < self.min_num_pixels {
                                merge_segments(seg, a, b);
                                a = seg.map.id_of(k);
                            }
                        }
                        _ => {
                            if self.consider_merge_and_swap(seg, k, k2, a, b) != MergeSwap::Nothing {
                                a = seg.map.id_of(k);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Merge segments `a` and `b` (of pixels `k1`, `k2`) if the Ward metric is below
    /// λ (or a min-size merge on the λ plateau), else try moving one of the two pixels across.
    pub fn consider_merge_and_swap(&self, seg: &mut PixelSegmentation, k1: usize, k2: usize, a: i32, b: i32) -> MergeSwap {
        let sa = seg.segments[a as usize];
        let sb = seg.segments[b as usize];
        let m = merge_metric(sa.num_pixels, &sa.sum, sb.num_pixels, &sb.sum, self.size_penalty_weight, self.size_penalty_power);
        // Merge iff !(λ <= m), so a NaN metric merges.
        if f64::from(self.lambda).partial_cmp(&m).is_none_or(|o| o.is_gt()) {
            merge_segments(seg, a, b);
            return MergeSwap::Merged;
        }
        if self.lambda == self.lambda_final && (sa.num_pixels < self.min_num_pixels || sb.num_pixels < self.min_num_pixels) {
            merge_segments(seg, a, b);
            return MergeSwap::Merged;
        }
        let (mean_a, mean_b) = (sa.mean255(), sb.mean255());
        let p = seg.image[k1];
        if dist2_255(p, &mean_b) < dist2_255(p, &mean_a) {
            swap_pixel(seg, k1, a, b);
            return MergeSwap::SwappedFirst;
        }
        let q = seg.image[k2];
        if dist2_255(q, &mean_a) < dist2_255(q, &mean_b) {
            swap_pixel(seg, k2, b, a);
            return MergeSwap::SwappedSecond;
        }
        MergeSwap::Nothing
    }

    /// Merge every segment smaller than `min_num_pixels` into a neighbour.
    pub fn enforce_min_num_pixels(&mut self, seg: &mut PixelSegmentation) {
        if self.min_num_pixels <= 0 {
            return;
        }
        self.merge_and_swap_loop(seg, MergeConnectedness::MinNumPixels);
        seg.update_statistics();
    }

    /// Build a palette from the segment colours. Labels become palette indices;
    /// the caller runs `update_statistics` to turn them back into connected components.
    ///
    /// The "snap small segments to a big segment's colour" branch is intentionally inert:
    /// `best` starts at `−cluster_thresh` and `d ≥ 0`, so it never fires.
    pub fn cluster_colors_and_generate_palette(&self, seg: &mut PixelSegmentation) {
        let n = (seg.map.max_id() + 1).max(0) as usize;
        let mut colors_uc: Vec<Rgba8> = Vec::with_capacity(n);
        let mut big: BTreeSet<(i32, i32)> = BTreeSet::new();
        for id in 0..n {
            let s = &seg.segments[id];
            if s.num_pixels >= BIG_SEGMENT_MIN {
                big.insert((s.num_pixels, id as i32));
            }
            colors_uc.push(s.mean_truncated());
        }
        // Big segments: the largest entries first, at most 100.
        let big_ids: Vec<usize> = big.iter().rev().take(MAX_BIG_SEGMENTS).map(|&(_, id)| id as usize).collect();
        for id in 0..n {
            let s = seg.segments[id];
            if s.num_pixels < BIG_SEGMENT_MIN && !big_ids.is_empty() {
                let mut best = f64::from(-self.cluster_thresh);
                let mut best_id = id;
                let ms = s.mean255();
                for &b in &big_ids {
                    let mb = seg.segments[b].mean255();
                    let d = f64::from(s.num_pixels) * (0..4).map(|c| ((ms[c] - mb[c]) / 255.0).powi(2)).sum::<f64>();
                    if d < best {
                        best = d;
                        best_id = b;
                    }
                }
                if best_id != id {
                    colors_uc[id] = colors_uc[best_id];
                }
            }
        }
        seg.palette_map.clear();
        for (id, &c) in colors_uc.iter().enumerate() {
            seg.segments[id].palette_index = seg.palette_map.try_add(c);
        }
        seg.palette = seg.palette_map.to_palette();
        for k in 0..seg.map.len() {
            let id = seg.map.id_of(k);
            seg.map.labels[k] = seg.segments[id as usize].palette_index;
        }
        seg.map.reset_redirects();
        seg.update_max_id(seg.palette.len() as i32 - 1);
        for (i, s) in seg.segments.iter_mut().take(seg.palette.len()).enumerate() {
            s.palette_index = i as i32;
        }
    }

    /// Affinity cost of pixel `(i, j)` for palette entry `pidx`; unused by the pipeline.
    /// Colour distance to the palette entry plus 0.5 per differing 4-neighbour (raw labels).
    pub fn compute_affinity_cost(seg: &PixelSegmentation, mask: &mut [i8], i: usize, j: usize, pidx: i32, clear_mask: bool) -> f64 {
        assert!((pidx as usize) < seg.palette.len(), "palette index out of range");
        let (w, h) = (seg.width() as i64, seg.height() as i64);
        let k = j * seg.width() + i;
        let p = seg.image[k];
        let pc = seg.palette.colors[pidx as usize].as_array();
        let mut cost: f64 = (0..4).map(|c| (f64::from(p[c]) / 255.0 - f64::from(pc[c])).powi(2)).sum();
        let mut any_diff = false;
        for &(di, dj) in &N4 {
            let (ni, nj) = (i as i64 + i64::from(di), j as i64 + i64::from(dj));
            if ni >= 0 && nj >= 0 && ni < w && nj < h && seg.map.labels[(nj * w + ni) as usize] != pidx {
                cost += 0.5;
                any_diff = true;
            }
        }
        if !any_diff && clear_mask {
            mask[k] = 0;
        }
        cost
    }

    /// Potts relaxation of palette labels over the boundary mask. Unused by the pipeline
    /// (which uses the nearest-palette + diagonal-extrusion path); kept as a building block.
    pub fn affinity_loop(&self, seg: &mut PixelSegmentation) {
        let mut mask = boundary_mask_update8(&seg.map, 1);
        let (w, h) = (seg.width(), seg.height());
        for _ in 0..self.max_iterations.max(0) {
            for j in 0..h {
                for i in 0..w {
                    let k = j * w + i;
                    if mask[k] == 0 {
                        continue;
                    }
                    let cur = seg.map.labels[k];
                    let mut best = Self::compute_affinity_cost(seg, &mut mask, i, j, cur, true);
                    let mut best_id = cur;
                    for &(di, dj) in &N4 {
                        let (ni, nj) = (i as i64 + i64::from(di), j as i64 + i64::from(dj));
                        if ni < 0 || nj < 0 || ni >= w as i64 || nj >= h as i64 {
                            continue;
                        }
                        let nb = seg.map.labels[nj as usize * w + ni as usize];
                        if nb != cur && nb != best_id {
                            let c = Self::compute_affinity_cost(seg, &mut mask, i, j, nb, false);
                            if c < best {
                                best = c;
                                best_id = nb;
                            }
                        }
                    }
                    if best_id != cur {
                        seg.map.labels[k] = best_id;
                        for &(di, dj) in &N4 {
                            let (ni, nj) = (i as i64 + i64::from(di), j as i64 + i64::from(dj));
                            if ni >= 0 && nj >= 0 && ni < w as i64 && nj < h as i64 {
                                mask[nj as usize * w + ni as usize] = 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Absorb segment `b` into `a` through the union–find. `b`'s palette index
/// is left untouched.
pub fn merge_segments(seg: &mut PixelSegmentation, a: i32, b: i32) {
    seg.map.redirect(a, b);
    let sb = std::mem::take(&mut seg.segments[b as usize]);
    seg.segments[b as usize].palette_index = sb.palette_index;
    let sa = &mut seg.segments[a as usize];
    sa.num_pixels += sb.num_pixels;
    for c in 0..4 {
        sa.sum[c] += sb.sum[c];
    }
}

/// Move pixel `k` between segments, updating both records.
pub fn swap_pixel(seg: &mut PixelSegmentation, k: usize, from: i32, to: i32) {
    let p = seg.image[k];
    seg.map.labels[k] = to;
    seg.segments[to as usize].add_pixel(p);
    let f = &mut seg.segments[from as usize];
    f.remove_pixel(p);
    if f.num_pixels == 0 {
        seg.map.note_segment_emptied();
    }
}

/// Label every pixel with its nearest palette index (squared
/// RGBA distance in [0, 1] units, ties to the lowest index). Per-pixel independent, so it runs
/// in parallel; the result is identical to a sequential pass.
pub fn assign_nearest_palette(seg: &mut PixelSegmentation, palette: &Palette) {
    let image = seg.image;
    seg.map.labels.par_iter_mut().zip(image.par_iter()).for_each(|(l, &p)| {
        *l = palette.nearest(crate::types::Color4::from_rgba8(p)).map_or(-1, |i| i as i32);
    });
}

/// The quadtree of the pre-segmentation pass. Colour maths in f64.
struct QuadTree<'b> {
    threshold: f64,
    labels: &'b mut [i32],
    image: &'b [Rgba8],
    w: usize,
    h: usize,
}

#[derive(Clone, Copy, Default)]
struct BlockStats {
    sum: [f64; 4],
    sumsq: [f64; 4],
    count: u32,
    var: f64,
}

impl QuadTree<'_> {
    fn set_block(&mut self, x: usize, y: usize, s: usize, id: i64) {
        let id = i32::try_from(id).expect("quadtree id overflow");
        for yy in y..(y + s).min(self.h) {
            let row = yy * self.w;
            if x < self.w {
                self.labels[row + x..row + (x + s).min(self.w)].fill(id);
            }
        }
    }

    /// Visit the block at `(x, y)` of side `s`: accumulate its statistics and, if the variance
    /// is too high, label the low-variance quadrants (the whole block when `assign`).
    fn visit(&mut self, x: usize, y: usize, s: usize, next_id: &mut i64, assign: bool) -> BlockStats {
        if x >= self.w || y >= self.h {
            return BlockStats::default();
        }
        if s == 1 {
            let p = self.image[y * self.w + x];
            let mut st = BlockStats { count: 1, ..Default::default() };
            for (c, &b) in p.iter().enumerate() {
                let v = f64::from(b) * 0.003_921_568_627_450_98;
                st.sum[c] = v;
                st.sumsq[c] = v * v;
            }
            return st;
        }
        let hs = s / 2;
        let quads = [(x, y), (x + hs, y), (x, y + hs), (x + hs, y + hs)];
        let mut q = [BlockStats::default(); 4];
        let mut total = BlockStats::default();
        for (qi, &(qx, qy)) in quads.iter().enumerate() {
            q[qi] = self.visit(qx, qy, hs, next_id, false);
            for c in 0..4 {
                total.sum[c] += q[qi].sum[c];
                total.sumsq[c] += q[qi].sumsq[c];
            }
            total.count += q[qi].count;
        }
        total.var = if total.count > 0 {
            let n = f64::from(total.count);
            let ss: f64 = total.sumsq.iter().sum();
            let s2: f64 = total.sum.iter().map(|v| v * v).sum();
            (ss - s2 / n) / n
        } else {
            0.0
        };
        if total.var <= self.threshold {
            if assign {
                self.set_block(x, y, s, *next_id);
                *next_id += 1;
            }
        } else {
            for (qi, &(qx, qy)) in quads.iter().enumerate() {
                if q[qi].var <= self.threshold {
                    self.set_block(qx, qy, hs, *next_id);
                    *next_id += 1;
                }
            }
        }
        total
    }
}
