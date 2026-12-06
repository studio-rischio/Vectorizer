//! Sub-pixel segmenter: the anti-aliased artwork path.
//!
//! [`execute`] is the anti-aliased branch of `segment::run`, entered after the ordinary
//! over-segmentation: [`SubPixelSegmenter::execute`] (the merge phases), then — depending on the
//! fixed-palette / anti-aliasing-rejection / colour-clustering switches — `cluster_colors`,
//! `snap_colors_to_palette`, `flag_shadow_segments`,
//! `split_and_merge_flagged_segments_from_blurry_image` and `flatten_to`, ending in the state
//! the `subpixel_execute` contract of `segment::run` requires.
//!
//! The model: every pixel of a segment's boundary zone is explained as a convex blend of the
//! colours of the segments around it ([`weights`]); a pixel's cost is the squared residual of
//! that blend plus a penalty when its own segment's weight is small. Segments merge greedily
//! (Gauss–Seidel, raster order of ids, first-best neighbour) whenever the energy change is below
//! `lambda_f`, so a one-pixel anti-aliasing strip between two flat colours is absorbed: its
//! pixels are well explained as blends of the two sides.
//!
//! Sweeps run in a fixed order. Only independent per-pixel cost evaluations (the costs of
//! one zone, the candidate neighbours of one segment, the candidates of `cluster_colors`) run in
//! parallel, always reduced in the sequential order, so results do not depend on scheduling.

pub mod features;
pub mod segmentation;
pub use super::weights;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, HashSet};

use rayon::prelude::*;

use self::features::{FeatureVector, update_all_feature_vectors};
use self::segmentation::{FLAG_CONFIRMED, FLAG_SHADOW, SelfWeightParams, SubPixelSegmentation, nearest_palette_index};
use super::pixel::PixelSegmenter;
use super::segmentation::PixelSegmentation;
use super::SegmentConfig;
use crate::classify::{file_type_code, is_probably_not_false_positive, is_probably_shadowing_segment};
use crate::params::EngineParams;
use crate::progress::Stage;
use crate::types::{Palette, RgbaImage};
use crate::{Error, Progress, Result};

/// Maximum merge-loop passes per phase (hard-coded 20).
pub const MAX_PASSES: i32 = 20;
/// `cluster_colors`: at most this many big segments are candidates.
const MAX_BIG_SEGMENTS: usize = 100;
/// `split_and_merge_beaches`: a beach is strip-like when adjacency / pixels ≤ this.
const BEACH_THINNESS: f64 = 1.2;
/// Candidate-neighbour work (zone pixels × neighbours) above which `merge_loop` evaluates the
/// candidates of one segment in parallel.
const PAR_MIN_WORK: usize = 2048;

/// How `split_and_merge_beaches` reassigns beach pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BeachMode {
    /// The zone scan aborts at the first foreign zone pixel (it tests the beach's own
    /// `num_interior == 0`, which always holds there), and the heaviest-id selection returns
    /// the pixel's own id. The pass is therefore intentionally inert.
    #[default]
    Inert,
    /// Collect the beach's own zone pixels and hand each to the neighbour
    /// with the largest blend weight while its cost has not risen by `beach_lambda_f`.
    Intended,
}

/// Switches that [`SegmentConfig`] does not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubPixelOptions {
    /// The input's [`file_type_code`] (`.gif` 0, `.jpeg` 1, `.png` 2,
    /// else −1), second argument of both shadow classifiers.
    pub file_type: i32,
    /// Debug dump mode; `false` in normal use.
    /// When set, dissolutions are always undone, the final `cluster_colors` is skipped and the
    /// flags are recomputed after the split/merge (the CSV dumps themselves are not written).
    pub debug: bool,
    pub beach_mode: BeachMode,
}

impl Default for SubPixelOptions {
    /// PNG input (all reference fixtures are PNG), no debug mode, inert beach pass.
    fn default() -> Self {
        Self { file_type: file_type_code(".png"), debug: false, beach_mode: BeachMode::Inert }
    }
}

/// The `subpixel_execute` entry of `segment::run` (default [`SubPixelOptions`]).
///
/// Entry: `seg` holds the compacted pixel over-segmentation. Exit: labels are palette-index
/// components after `seg.update_statistics()`, `seg.palette` is filled (the generated palette
/// in flexible mode, `palette` in fixed mode) and every record carries its `palette_index`.
pub fn execute(
    seg: &mut PixelSegmentation,
    _ps: &mut PixelSegmenter,
    img: &RgbaImage,
    palette: Option<&Palette>,
    params: &EngineParams,
    cfg: &SegmentConfig,
    progress: &dyn Progress,
) -> Result<()> {
    execute_with(seg, img, palette, params, cfg, &SubPixelOptions::default(), progress)
}

/// [`execute`] with explicit [`SubPixelOptions`].
pub fn execute_with(
    seg: &mut PixelSegmentation,
    img: &RgbaImage,
    palette: Option<&Palette>,
    params: &EngineParams,
    cfg: &SegmentConfig,
    opts: &SubPixelOptions,
    progress: &dyn Progress,
) -> Result<()> {
    if let Some(p) = palette {
        // The engine palette holds the user's palette in fixed-palette mode.
        seg.palette = p.clone();
    }
    let mut sp = SubPixelSegmenter::new(seg, img, params, *opts);
    sp.execute(progress)?;
    if palette.is_none() {
        if cfg.aa_rejection {
            if cfg.cluster_colors {
                sp.cluster_colors();
                sp.seg.flatten_to();
            }
            sp.flag_shadow_segments();
            sp.split_and_merge_flagged_segments_from_blurry_image();
        }
        if !opts.debug && cfg.cluster_colors {
            sp.cluster_colors();
        }
    } else {
        if cfg.aa_rejection {
            sp.snap_colors_to_palette();
            sp.seg.flatten_to();
            sp.flag_shadow_segments();
            sp.split_and_merge_flagged_segments_from_blurry_image();
        }
        if !opts.debug {
            sp.cluster_colors();
            sp.snap_colors_to_palette();
        }
    }
    sp.seg.flatten_to();
    sp.finalize();
    report(progress, 0.95)
}

fn report(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Segment, frac) { Ok(()) } else { Err(Error::Cancelled) }
}

/// The sub-pixel segmenter with its [`SubPixelSegmentation`].
pub struct SubPixelSegmenter<'s, 'a> {
    pub seg: SubPixelSegmentation<'s, 'a>,
    img: &'s RgbaImage,
    /// `lambda_f` (float).
    pub lambda_f: f32,
    /// `beach_lambda_f` (float).
    pub beach_lambda_f: f32,
    /// `color_cluster_margin` (float).
    pub color_cluster_margin: f32,
    /// `use_connected_24_iteration`.
    pub use_connected_24: bool,
    /// `mode24`: while set, a segment's size is its interior pixel count.
    mode24: bool,
    /// Feature vectors, one per id at `flag_shadow_segments` time.
    pub features: Vec<FeatureVector>,
    opts: SubPixelOptions,
}

impl<'s, 'a> SubPixelSegmenter<'s, 'a> {
    pub fn new(px: &'s mut PixelSegmentation<'a>, img: &'s RgbaImage, p: &EngineParams, opts: SubPixelOptions) -> Self {
        let sw = SelfWeightParams {
            eps: p.sub_self_weight_eps as f32,
            penalty_low: p.sub_self_weight_penalty_low as f32,
            penalty_high: p.sub_self_weight_penalty_high as f32,
        };
        Self {
            seg: SubPixelSegmentation::new(px, sw),
            img,
            lambda_f: p.sub_lambda_f as f32,
            beach_lambda_f: p.sub_beach_lambda_f as f32,
            color_cluster_margin: p.sub_color_cluster_margin as f32,
            use_connected_24: p.sub_use_connected_24_iteration,
            mode24: false,
            features: Vec::new(),
            opts,
        }
    }

    /// Reset: `mode24 = false; seg.initialize(0, true)`.
    pub fn initialize(&mut self) {
        self.mode24 = false;
        self.seg.initialize(true);
    }

    /// The merge phases in order.
    pub fn execute(&mut self, progress: &dyn Progress) -> Result<()> {
        let tick = |f: f32| report(progress, 0.9 + 0.04 * f);
        tick(0.0)?;
        self.initialize();
        let max = i32::MAX;
        // Phase A: very small segments into equally small neighbours, bound rising 1, 2, 3, …
        let mut m = self.merge_loop(1, 1);
        let mut i = 0;
        while m > 0 && i < MAX_PASSES {
            tick(0.1)?;
            m = self.merge_loop(i + 2, i + 2);
            i += 1;
        }
        self.seg.rebuild(self.mode24, false);
        // Phase B: small current segment into any neighbour.
        m = self.merge_loop(max, 1);
        i = 0;
        while m > 0 && i < MAX_PASSES {
            tick(0.3)?;
            m = self.merge_loop(max, i + 2);
            i += 1;
        }
        // Phase C: anything into anything.
        i = 0;
        loop {
            m = self.merge_loop(max, max);
            if m == 0 || i >= MAX_PASSES {
                break;
            }
            tick(0.5)?;
            i += 1;
        }
        if self.use_connected_24 {
            self.mode24 = true;
            self.seg.rebuild(true, false);
            i = 0;
            loop {
                m = self.merge_loop(max, MAX_PASSES);
                if m == 0 || i >= MAX_PASSES {
                    break;
                }
                tick(0.6)?;
                i += 1;
            }
            self.mode24 = false;
            self.seg.rebuild(false, false);
        }
        self.split_and_merge_beaches();
        self.seg.px.perform_diagonal_extrusions();
        tick(0.7)?;
        self.seg.rebuild(self.mode24, false);
        i = 0;
        loop {
            m = self.merge_loop(max, 4);
            if m == 0 || i >= MAX_PASSES {
                break;
            }
            tick(0.8)?;
            i += 1;
        }
        self.seg.rebuild(self.mode24, false);
        tick(1.0)
    }

    /// One Gauss–Seidel pass over the ids;
    /// each live segment no larger than `max_cur_size` is absorbed into the neighbour with the
    /// smallest `ΔE < lambda_f`. Returns the number of merges.
    pub fn merge_loop(&mut self, max_nbr_pixels: i32, max_cur_size: i32) -> i32 {
        let lambda = f64::from(self.lambda_f);
        // The pair cache is keyed `(cur << 16) | nbr` in an `int`, so ids ≥ 65536 can collide
        // across segments; this is intentional and part of the merge order.
        let mut pair_cache: HashSet<i32> = HashSet::new();
        let mut merges = 0;
        let n = self.seg.num_ids();
        let mut zone: Vec<u32> = Vec::new();
        let mut candidates: Vec<i32> = Vec::new();
        for cur in 0..n {
            let c = cur as i32;
            let s = &self.seg.subs[cur];
            let size = if self.mode24 { s.num_interior } else { s.num_pixels };
            if size > max_cur_size || !self.seg.px.map.is_canonical(c) || s.zone.is_empty() {
                continue;
            }
            zone.clear();
            zone.extend(s.zone.iter().copied());
            // Distinct candidate neighbours in zone order, filtered by the pair cache and
            // `max_nbr_pixels`.
            candidates.clear();
            for &q in &zone {
                let nbr = self.seg.px.map.id_of(q as usize);
                if nbr == c {
                    continue;
                }
                let key = (nbr as u32 | (c as u32) << 16) as i32;
                if pair_cache.contains(&key) || self.seg.subs[nbr as usize].num_pixels > max_nbr_pixels {
                    continue;
                }
                pair_cache.insert(key);
                candidates.push(nbr);
            }
            if candidates.is_empty() {
                continue;
            }
            // E(cur) = interior + cached boundary; identical for every candidate.
            let e_cur = self.seg.interior_cost(c, -1) + self.seg.cached_boundary_cost(c);
            let metric = |nbr: i32| -> f64 {
                let mut d = self.seg.interior_cost(c, nbr) - e_cur;
                if d <= lambda {
                    d += self.seg.ctx().cost_sum(&zone, nbr, c);
                }
                d
            };
            let metrics: Vec<f64> = if zone.len() * candidates.len() >= PAR_MIN_WORK && candidates.len() > 1 {
                candidates.par_iter().map(|&nb| metric(nb)).collect()
            } else {
                candidates.iter().map(|&nb| metric(nb)).collect()
            };
            let mut best = -1;
            let mut best_metric = lambda;
            for (&nb, &d) in candidates.iter().zip(&metrics) {
                if d < best_metric {
                    best = nb;
                }
                best_metric = best_metric.min(d);
            }
            if best >= 0 {
                self.seg.merge_segments(best, c);
                merges += 1;
            }
        }
        merges
    }

    /// `ΔE` of relabelling `b` as `a` (pruned like [`Self::merge_loop`]).
    pub fn compute_merge_metric(&mut self, a: i32, b: i32) -> f64 {
        let lambda = f64::from(self.lambda_f);
        let e = self.seg.segment_cost(b, -1);
        let mut d = self.seg.interior_cost(b, a) - e;
        if d <= lambda {
            d += self.seg.boundary_cost(false, false, b, a);
        }
        d
    }

    /// Merge `b` into `a` iff the metric is below `lambda_f`.
    pub fn consider_merge(&mut self, a: i32, b: i32) -> bool {
        let merge = self.compute_merge_metric(a, b) < f64::from(self.lambda_f);
        if merge {
            self.seg.merge_segments(a, b);
        }
        merge
    }

    /// Placeholder returning 0; unused by the pipeline.
    pub fn compute_color_angle(&self, _a: i32, _b: i32, _c: i32, _d: i32, _e: i32, _f: i32) -> i32 {
        0
    }

    /// Segments with fewer than 3 interior pixels adopt
    /// the colour (and palette index) of one of the 100 largest segments when that lowers their
    /// energy by more than `color_cluster_margin`. Nothing is merged.
    pub fn cluster_colors(&mut self) {
        let n = self.seg.num_ids();
        // Big segments: descending (num_interior, id) over num_interior > 2.
        let big_set: BTreeSet<(i32, i32)> =
            self.seg.subs[..n].iter().enumerate().filter(|(_, s)| s.num_interior > 2).map(|(i, s)| (s.num_interior, i as i32)).collect();
        let big: Vec<i32> = big_set.iter().rev().take(MAX_BIG_SEGMENTS).map(|&(_, id)| id).collect();
        if big.is_empty() {
            return;
        }
        let margin = f64::from(self.color_cluster_margin);
        let mut zone = Vec::new();
        for cur in 0..n {
            if self.seg.subs[cur].num_interior >= 3 {
                continue;
            }
            let c = cur as i32;
            let budget0 = self.seg.interior_cost(c, -1) + self.seg.cached_boundary_cost(c) - margin;
            zone.clear();
            zone.extend(self.seg.subs[cur].zone.iter().copied());
            // Each candidate's partial sum is evaluated against the initial budget (in parallel);
            // replaying the sequential budget updates on those values gives exactly the sequential
            // decisions, because a sum that bails out above `budget0 − ci` also exceeds every
            // later, smaller budget.
            let eval = |b: i32| -> (f64, Option<f64>) {
                let ci = self.seg.interior_cost(c, b);
                if ci < budget0 { (ci, Some(self.seg.boundary_cost_up_to(budget0 - ci, &zone, c, b))) } else { (ci, None) }
            };
            let evals: Vec<(f64, Option<f64>)> =
                if zone.len() * big.len() >= PAR_MIN_WORK { big.par_iter().map(|&b| eval(b)).collect() } else { big.iter().map(|&b| eval(b)).collect() };
            let mut budget = budget0;
            let mut best = c;
            for (&b, &(ci, cb)) in big.iter().zip(&evals) {
                if ci < budget
                    && let Some(cb) = cb
                    && ci + cb < budget
                {
                    budget = ci + cb;
                    best = b;
                }
            }
            if best != c {
                let (color, pi) = (self.seg.subs[best as usize].color, self.seg.subs[best as usize].palette_index);
                let s = &mut self.seg.subs[cur];
                s.color = color;
                s.palette_index = pi;
            }
        }
    }

    /// Equal to `snap_colors_to_palette_loop(0)`: every segment
    /// without a palette entry takes its nearest palette colour (raster order of first pixel;
    /// each segment is independent).
    pub fn snap_colors_to_palette(&mut self) {
        self.snap_colors_to_palette_loop(0);
    }

    /// Like [`Self::snap_colors_to_palette`], for segments with at least `min_interior`
    /// interior pixels.
    pub fn snap_colors_to_palette_loop(&mut self, min_interior: i32) {
        if self.seg.px.palette.is_empty() {
            return;
        }
        for k in 0..self.seg.px.map.len() {
            let id = self.seg.px.map.id_of(k) as usize;
            let s = &self.seg.subs[id];
            if s.palette_index >= 0 || s.num_interior < min_interior {
                continue;
            }
            let j = nearest_palette_index(&self.seg.px.palette, s.color);
            let c = self.seg.px.palette.colors[j];
            let s = &mut self.seg.subs[id];
            s.color = [c.r, c.g, c.b, c.a];
            s.palette_index = j as i32;
        }
    }

    /// Reassign thin beach segments' pixels. Intentionally inert by default ([`BeachMode`]).
    pub fn split_and_merge_beaches(&mut self) {
        let n = self.seg.num_ids();
        let w = self.seg.width() as i64;
        let intended = self.opts.beach_mode == BeachMode::Intended;
        for cur in 0..n {
            let c = cur as i32;
            if !self.seg.px.map.is_canonical(c) || self.seg.subs[cur].num_interior != 0 {
                continue;
            }
            let zone: Vec<u32> = self.seg.subs[cur].zone.iter().copied().collect();
            let mut own = Vec::new();
            let mut aborted = false;
            for &q in &zone {
                if self.seg.px.map.id_of(q as usize) == c {
                    own.push(q);
                } else if !intended && self.seg.subs[cur].num_interior == 0 {
                    aborted = true;
                    break;
                }
            }
            if aborted || own.is_empty() {
                continue;
            }
            let mut adj = 0usize;
            for &q in &own {
                let (x, y) = ((q as i64) % w, (q as i64) / w);
                let mut id = |x: i64, y: i64| self.seg.px.map.id_at(x, y);
                let (up, down, left, right) = (id(x, y - 1), id(x, y + 1), id(x - 1, y), id(x + 1, y));
                adj += usize::from(c == right || c == left) + usize::from(c == up || c == down);
            }
            if adj as f64 / own.len() as f64 > BEACH_THINNESS {
                continue;
            }
            loop {
                let mut moved = 0;
                let mut i = 0;
                while i < own.len() {
                    let q = own[i] as usize;
                    let c0 = self.seg.pixel_cost[q];
                    let ctx = self.seg.ctx();
                    let b = ctx.blend(q, -1, c);
                    let cost = ctx.cost_of_blend(q, &b);
                    if cost - c0 < self.beach_lambda_f {
                        let id = if intended { b.heaviest_segment_id() } else { b.own_segment_id() };
                        self.seg.px.map.labels[q] = id;
                        self.seg.pixel_cost[q] = cost;
                        own.remove(i);
                        moved += 1;
                    } else {
                        i += 1;
                    }
                }
                if moved == 0 || own.is_empty() {
                    break;
                }
            }
        }
    }

    /// Features for every segment, then flag bit 0
    /// where `is_probably_shadowing_segment` fires.
    pub fn flag_shadow_segments(&mut self) {
        self.features = update_all_feature_vectors(&mut self.seg, self.img);
        for (s, f) in self.seg.subs.iter_mut().zip(&self.features) {
            if is_probably_shadowing_segment(f, self.opts.file_type) {
                s.flags |= FLAG_SHADOW;
            }
        }
    }

    /// Dissolve every flagged
    /// segment into its unflagged 4-neighbours (greedy nearest pixel colour), measure the
    /// energy before and after (24-neighbourhoods), and keep the dissolution only where
    /// `is_probably_not_false_positive` confirms it.
    pub fn split_and_merge_flagged_segments_from_blurry_image(&mut self) {
        let n = self.seg.num_ids().min(self.seg.subs.len());
        let mut flag_idx = vec![-1i32; n];
        let mut orig: Vec<i32> = Vec::new();
        for (s, fi) in flag_idx.iter_mut().enumerate() {
            if self.seg.subs[s].flags & FLAG_SHADOW != 0 {
                *fi = orig.len() as i32;
                orig.push(s as i32);
            }
        }
        let nf = orig.len();
        if nf == 0 {
            return;
        }
        self.seg.rebuild(true, true);
        let mut before = vec![0f32; nf];
        let mut zone_foreign: Vec<Vec<u32>> = vec![Vec::new(); nf];
        for (f, &s) in orig.iter().enumerate() {
            before[f] += self.seg.interior_cost(s, -1) as f32;
            for &q in &self.seg.subs[s as usize].zone {
                let t = self.seg.px.map.labels[q as usize];
                before[f] += self.seg.pixel_cost[q as usize];
                if t != s {
                    zone_foreign[f].push(q);
                }
            }
        }
        let mut pixels: Vec<Vec<u32>> = vec![Vec::new(); nf];
        for (k, &l) in self.seg.px.map.labels.iter().enumerate() {
            let fi = flag_idx[l as usize];
            if fi >= 0 {
                pixels[fi as usize].push(k as u32);
            }
        }
        for work in &pixels {
            self.dissolve(work);
        }
        let saved = self.seg.px.map.clone();
        self.seg.renumber();
        self.seg.initialize(false);
        self.seg.rebuild(true, true);
        let ctx = self.seg.ctx();
        let after: Vec<f32> = (0..nf)
            .map(|f| {
                let a: f32 = ctx.costs(&pixels[f], -1, -1).iter().sum::<f32>();
                ctx.costs(&zone_foreign[f], -1, -1).iter().fold(a, |acc, &c| acc + c)
            })
            .collect();
        self.seg.px.map = saved;
        for (f, &s) in orig.iter().enumerate() {
            let cnt = pixels[f].len() + zone_foreign[f].len();
            let v = &mut self.features[s as usize];
            let (b, a) = (before[f], after[f]);
            v[features::BEFORE_COST] = f64::from(b);
            v[features::AFTER_COST] = f64::from(a);
            v[features::BEFORE_MEAN_COST] = f64::from(b / cnt as f32);
            v[features::AFTER_MEAN_COST] = f64::from(a / cnt as f32);
            v[features::DELTA_COST] = f64::from(a - b);
            v[features::DELTA_MEAN_COST] = f64::from(a - b) / cnt as f64;
            if self.opts.debug || !is_probably_not_false_positive(v, self.opts.file_type) {
                for &p in &pixels[f] {
                    self.seg.px.map.labels[p as usize] = s;
                }
            }
        }
        self.seg.renumber();
        self.seg.initialize(false);
        if self.opts.debug {
            for (s, fi) in flag_idx.iter().enumerate().take(self.seg.subs.len()) {
                let v = &self.features[s];
                let mut flags = 0;
                if is_probably_shadowing_segment(v, self.opts.file_type) {
                    flags |= FLAG_SHADOW;
                }
                if *fi >= 0 && is_probably_not_false_positive(v, self.opts.file_type) {
                    flags |= FLAG_CONFIRMED;
                }
                self.seg.subs[s].flags = flags;
            }
        }
    }

    /// The greedy dissolution of one flagged segment: repeatedly give the pixel with the
    /// cheapest swap cost (first in raster order on ties) to its
    /// nearest unflagged 4-neighbour's segment.
    ///
    /// A pixel's swap cost depends only on its four neighbours, so after each move only the
    /// neighbours of the moved pixel are re-evaluated, with an ordered set giving the
    /// `(cost, list position)` minimum. When no remaining pixel has an unflagged neighbour the
    /// remaining pixels stay in place.
    fn dissolve(&mut self, work: &[u32]) {
        let w = self.seg.width();
        let h = self.seg.height();
        let pos_of: std::collections::HashMap<u32, usize> = work.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let mut alive = vec![true; work.len()];
        let mut current: Vec<Option<(f32, i32)>> = work.iter().map(|&p| self.seg.swap_cost(p as usize)).collect();
        // Costs are squared distances (≥ 0), so the IEEE bit pattern orders them.
        let mut queue: BTreeSet<(u32, usize)> =
            current.iter().enumerate().filter_map(|(i, c)| c.map(|(cost, _)| (cost.to_bits(), i))).collect();
        while let Some((_, i)) = queue.pop_first() {
            let (_, id) = current[i].expect("queued pixels have a candidate");
            let p = work[i] as usize;
            self.seg.px.map.labels[p] = id;
            alive[i] = false;
            let (x, y) = (p % w, p / w);
            let nbrs = [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)];
            for (qx, qy) in nbrs {
                if qx >= w || qy >= h {
                    continue;
                }
                let q = (qy * w + qx) as u32;
                let Some(&j) = pos_of.get(&q) else { continue };
                if !alive[j] {
                    continue;
                }
                if let Some((cost, _)) = current[j] {
                    queue.remove(&(cost.to_bits(), j));
                }
                current[j] = self.seg.swap_cost(q as usize);
                if let Some((cost, _)) = current[j] {
                    queue.insert((cost.to_bits(), j));
                }
            }
        }
    }

    /// Drop the features and the sub-pixel records.
    pub fn finalize(&mut self) {
        self.features = Vec::new();
        self.seg.finalize();
    }
}
