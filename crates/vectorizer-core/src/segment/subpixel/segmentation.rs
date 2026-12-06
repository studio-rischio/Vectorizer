//! [`SubPixelSegment`] / [`SubPixelSegmentation`].
//!
//! The sub-pixel segmentation shares the [`PixelMap`] and the palette with the ordinary
//! [`PixelSegmentation`] (`px` below). It keeps its own per-segment records
//! (statistics, the boundary *zone*, the colour estimate, flags) and the per-pixel cost cache.
//!
//! There are no per-pixel palette indices or blend weights stored: the palette index is per
//! segment, and blend weights are recomputed on demand by the blend solver ([`super::weights`])
//! (only the scalar pixel cost is cached, and only for zone pixels).
//!
//! Sums are `f64` of the `f32` pixel colours (`byte / 255`); costs are evaluated in `f64`.

use std::collections::BTreeSet;

use rayon::prelude::*;

use super::super::pixel_map::PixelMap;
use super::super::segmentation::PixelSegmentation;
use super::weights::{Blend, BlendSource, color_f, compute_pixel_f, neighbour_table};
use crate::types::{Palette, Rgba8};

/// `flags` bit 0: the shadow classifier fired (`is_probably_shadowing_segment`).
pub const FLAG_SHADOW: u8 = 1;
/// `flags` bit 1: confirmed by `is_probably_not_false_positive` (debug mode only).
pub const FLAG_CONFIRMED: u8 = 2;

/// Zones larger than this are costed in parallel (fixed chunks, summed in order).
const PAR_MIN_PIXELS: usize = 512;

/// The three self-weight parameters of the pixel cost (stored as `f32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfWeightParams {
    pub eps: f32,
    pub penalty_low: f32,
    pub penalty_high: f32,
}

/// One sub-pixel segment record.
#[derive(Clone, Debug, PartialEq)]
pub struct SubPixelSegment {
    /// All pixels of the segment.
    pub num_pixels: i32,
    /// Σ float pixel colour over all pixels.
    pub sum: [f64; 4],
    /// Σ float pixel colour² over all pixels.
    pub sum_sq: [f64; 4],
    /// `-1` = the segment uses its own colour; else index into the shared palette.
    pub palette_index: i32,
    /// Boundary zone: own pixels with a foreign neighbour and every foreign pixel in the
    /// 8/24-neighbourhood of one of them. Ascending pixel index.
    pub zone: BTreeSet<u32>,
    /// Pixels with no foreign neighbour.
    pub num_interior: i32,
    pub interior_sum: [f64; 4],
    pub interior_sum_sq: [f64; 4],
    /// [`FLAG_SHADOW`] / [`FLAG_CONFIRMED`].
    pub flags: u8,
    /// The segment's own colour estimate.
    pub color: [f32; 4],
}

impl Default for SubPixelSegment {
    fn default() -> Self {
        Self {
            num_pixels: 0,
            sum: [0.0; 4],
            sum_sq: [0.0; 4],
            palette_index: -1,
            zone: BTreeSet::new(),
            num_interior: 0,
            interior_sum: [0.0; 4],
            interior_sum_sq: [0.0; 4],
            flags: 0,
            color: [0.0; 4],
        }
    }
}

impl SubPixelSegment {
    /// Everything but `palette_index` to zero,
    /// including the flags and the colour.
    pub fn clear(&mut self) {
        let palette_index = self.palette_index;
        *self = Self { palette_index, ..Self::default() };
    }

    /// Add a pixel: count, sum and sum of squares.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    pub fn add_pixel(&mut self, c: [f32; 4]) {
        self.num_pixels += 1;
        for i in 0..4 {
            let v = f64::from(c[i]);
            self.sum[i] += v;
            self.sum_sq[i] += v * v;
        }
    }

    /// The interior statistics of one pixel.
    #[inline]
    #[allow(clippy::needless_range_loop)]
    pub fn add_interior(&mut self, c: [f32; 4]) {
        self.num_interior += 1;
        for i in 0..4 {
            let v = f64::from(c[i]);
            self.interior_sum[i] += v;
            self.interior_sum_sq[i] += v * v;
        }
    }

    /// Add the counts and sums of `other`, zeroing them there.
    /// Zone, flags, colour and palette index are untouched.
    pub fn eat(&mut self, other: &mut SubPixelSegment) {
        self.num_pixels += other.num_pixels;
        self.num_interior += other.num_interior;
        for i in 0..4 {
            self.sum[i] += other.sum[i];
            self.sum_sq[i] += other.sum_sq[i];
            self.interior_sum[i] += other.interior_sum[i];
            self.interior_sum_sq[i] += other.interior_sum_sq[i];
        }
        other.num_pixels = 0;
        other.num_interior = 0;
        other.sum = [0.0; 4];
        other.sum_sq = [0.0; 4];
        other.interior_sum = [0.0; 4];
        other.interior_sum_sq = [0.0; 4];
    }

    /// Mean of all pixels (`sum / num_pixels` in `f32`), zero for an empty segment.
    pub fn mean(&self) -> [f32; 4] {
        if self.num_pixels <= 0 {
            return [0.0; 4];
        }
        let n = f64::from(self.num_pixels);
        self.sum.map(|s| (s / n) as f32)
    }
}

/// Read-only view used by every pixel-cost evaluation (and shared across rayon workers).
#[derive(Clone, Copy)]
pub struct CostCtx<'v> {
    pub map: &'v PixelMap,
    pub subs: &'v [SubPixelSegment],
    pub palette: &'v Palette,
    pub image: &'v [Rgba8],
    pub use24: bool,
    pub sw: SelfWeightParams,
}

impl BlendSource for CostCtx<'_> {
    #[inline]
    fn width(&self) -> usize {
        self.map.width
    }
    #[inline]
    fn height(&self) -> usize {
        self.map.height
    }
    #[inline]
    fn id_at(&self, x: usize, y: usize) -> i32 {
        self.map.resolve(y * self.map.width + x)
    }
    #[inline]
    fn color_of(&self, id: i32) -> [f32; 4] {
        color_ref(self.subs, self.palette, id)
    }
    #[inline]
    fn pixel_color(&self, x: usize, y: usize) -> [f32; 4] {
        color_f(self.image[y * self.map.width + x])
    }
}

/// The palette colour when `palette_index >= 0`, else the segment colour.
#[inline]
pub fn color_ref(subs: &[SubPixelSegment], palette: &Palette, id: i32) -> [f32; 4] {
    let s = &subs[id as usize];
    if s.palette_index >= 0 {
        let c = palette.colors[s.palette_index as usize];
        [c.r, c.g, c.b, c.a]
    } else {
        s.color
    }
}

impl CostCtx<'_> {
    /// The blend of neighbouring segment colours at pixel `k`.
    #[inline]
    pub fn blend(&self, k: usize, new_id: i32, old_id: i32) -> Blend {
        let w = self.map.width;
        compute_pixel_f(self, k % w, k / w, new_id, old_id, self.use24)
    }

    /// The cost of pixel `k` given an already computed blend.
    #[inline]
    pub fn cost_of_blend(&self, k: usize, b: &Blend) -> f32 {
        let p = color_f(self.image[k]);
        let d = [p[0] - b.color[0], p[1] - b.color[1], p[2] - b.color[2], p[3] - b.color[3]];
        let sw = b.self_weight;
        let mut pen = 0.0f64;
        if 0.0 < 1.0 - sw {
            pen = (1.0 - sw) * f64::from(self.sw.penalty_low);
        }
        let t = f64::from(self.sw.eps) - sw;
        if 0.0 < t {
            pen += t * f64::from(self.sw.penalty_high);
        }
        (f64::from(d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0) + pen) as f32
    }

    /// Cost of pixel `k` with `old_id` relabelled `new_id`.
    #[inline]
    pub fn pixel_cost(&self, k: usize, new_id: i32, old_id: i32) -> f32 {
        let b = self.blend(k, new_id, old_id);
        self.cost_of_blend(k, &b)
    }

    /// Costs of `pixels` with `old_id` relabelled `new_id`, in order (parallel for large inputs;
    /// the result does not depend on scheduling).
    pub fn costs(&self, pixels: &[u32], new_id: i32, old_id: i32) -> Vec<f32> {
        if pixels.len() >= PAR_MIN_PIXELS {
            pixels.par_iter().map(|&q| self.pixel_cost(q as usize, new_id, old_id)).collect()
        } else {
            pixels.iter().map(|&q| self.pixel_cost(q as usize, new_id, old_id)).collect()
        }
    }

    /// `Σ f32 cost` accumulated in `f64`, in order.
    pub fn cost_sum(&self, pixels: &[u32], new_id: i32, old_id: i32) -> f64 {
        if pixels.len() >= PAR_MIN_PIXELS {
            self.costs(pixels, new_id, old_id).iter().map(|&c| f64::from(c)).sum()
        } else {
            pixels.iter().map(|&q| f64::from(self.pixel_cost(q as usize, new_id, old_id))).sum()
        }
    }
}

/// The sub-pixel segmentation over a borrowed [`PixelSegmentation`].
pub struct SubPixelSegmentation<'s, 'a> {
    /// The ordinary segmentation: shared map, palette and image; the target of `flatten_to`.
    pub px: &'s mut PixelSegmentation<'a>,
    /// Segment records, indexed by id (`len() > map.max_id()`).
    pub subs: Vec<SubPixelSegment>,
    /// Per-pixel cost cache; only zone pixels are ever written.
    pub pixel_cost: Vec<f32>,
    /// The segment records are valid.
    pub valid: bool,
    /// 24-neighbourhood for the current build.
    pub use24: bool,
    pub sw: SelfWeightParams,
    stack: Vec<usize>,
}

impl<'s, 'a> SubPixelSegmentation<'s, 'a> {
    pub fn new(px: &'s mut PixelSegmentation<'a>, sw: SelfWeightParams) -> Self {
        Self { px, subs: Vec::new(), pixel_cost: Vec::new(), valid: false, use24: false, sw, stack: Vec::new() }
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.px.map.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.px.map.height
    }

    /// `map.max_id + 1`.
    #[inline]
    pub fn num_ids(&self) -> usize {
        (self.px.map.max_id() + 1).max(0) as usize
    }

    /// The read-only cost view.
    #[inline]
    pub fn ctx(&self) -> CostCtx<'_> {
        CostCtx { map: &self.px.map, subs: &self.subs, palette: &self.px.palette, image: self.px.image, use24: self.use24, sw: self.sw }
    }

    /// Palette colour of segment `id`, else its own colour.
    #[inline]
    pub fn color_ref(&self, id: i32) -> [f32; 4] {
        color_ref(&self.subs, &self.px.palette, id)
    }

    /// Palette indices are in use: records are valid and record 0 has a palette index.
    pub fn is_using_palette_indices(&self) -> bool {
        self.valid && self.subs.first().is_some_and(|s| s.palette_index >= 0)
    }

    /// Prepare for a rebuild. The record array is reallocated only when its size changes, so
    /// equal-size re-initialisations keep the old records until the rebuild clears them.
    pub fn initialize(&mut self, reset_palette: bool) {
        let n = self.num_ids();
        if self.subs.len() != n {
            self.subs = vec![SubPixelSegment::default(); n];
        }
        let wh = self.width() * self.height();
        self.pixel_cost.clear();
        self.pixel_cost.resize(wh, 0.0);
        if reset_palette {
            self.reset_palette_indices();
        }
        self.rebuild(false, false);
        self.valid = true;
    }

    /// Set every `palette_index` of ids `0..=maxId` to −1.
    pub fn reset_palette_indices(&mut self) {
        let n = self.num_ids().min(self.subs.len());
        for s in &mut self.subs[..n] {
            s.palette_index = -1;
        }
    }

    /// 4-connected components in raster order of first pixel; palette indices are carried over
    /// when in use. Unlike [`PixelSegmentation::renumber`] it does not touch the other record
    /// fields (the rebuild that follows clears them).
    pub fn renumber(&mut self) {
        let have_pal = self.is_using_palette_indices();
        let old_pal: Vec<i32> = if have_pal { self.subs.iter().map(|s| s.palette_index).collect() } else { Vec::new() };
        let map = &mut self.px.map;
        map.flush_redirects_if_dirty();
        let mut n: i32 = 0;
        let mut pal = Vec::new();
        for k in 0..map.len() {
            let l = map.labels[k];
            if l >= 0 {
                if have_pal {
                    pal.push(old_pal.get(l as usize).copied().unwrap_or(-1));
                }
                map.flood_fill(l, !n, k, &mut self.stack);
                n += 1;
            }
        }
        for l in &mut map.labels {
            *l = !*l;
        }
        map.set_max_id(n - 1);
        let n = n as usize;
        if self.subs.len() < n {
            self.subs.resize(n, SubPixelSegment::default());
        }
        if have_pal {
            for (s, &p) in self.subs.iter_mut().zip(&pal) {
                s.palette_index = p;
            }
        }
        self.valid = true;
    }

    /// Optional renumber,
    /// statistics, zones, colour estimates (mean of all pixels below 3 interior pixels, else the
    /// per-channel upper median of the interior pixels) and all pixel costs.
    pub fn rebuild(&mut self, use24: bool, keep_flags: bool) {
        if !keep_flags {
            self.renumber();
        }
        self.use24 = use24;
        let using_pal = self.is_using_palette_indices();
        self.px.map.flush_redirects_if_dirty();
        let n = self.num_ids();
        if self.subs.len() < n {
            self.subs.resize(n, SubPixelSegment::default());
        }
        for s in &mut self.subs[..n] {
            let f = s.flags;
            s.clear();
            if keep_flags {
                s.flags = f;
            }
        }
        let (w, h) = (self.width(), self.height());
        let table = neighbour_table(use24);
        let labels = &self.px.map.labels;
        let image = self.px.image;
        let subs = &mut self.subs;
        let mut interior = if using_pal { Vec::new() } else { vec![false; w * h] };
        // Zone members are collected per segment and turned into the ordered sets once (sorted,
        // deduplicated): the same sets as inserting one by one, without a B-tree insert per
        // neighbour test.
        let mut zones: Vec<Vec<u32>> = vec![Vec::new(); n];
        for y in 0..h {
            for x in 0..w {
                let k = y * w + x;
                let s = labels[k] as usize;
                let mut foreign = false;
                for &(dx, dy) in table {
                    let (qx, qy) = (x as i64 + i64::from(dx), y as i64 + i64::from(dy));
                    if qx < 0 || qy < 0 || qx >= w as i64 || qy >= h as i64 {
                        continue;
                    }
                    let q = qy as usize * w + qx as usize;
                    if labels[q] as usize != s {
                        zones[s].push(q as u32);
                        foreign = true;
                    }
                }
                let c = color_f(image[k]);
                subs[s].add_pixel(c);
                if foreign {
                    zones[s].push(k as u32);
                } else {
                    subs[s].add_interior(c);
                    if !using_pal {
                        interior[k] = true;
                    }
                }
            }
        }
        subs[..n].par_iter_mut().zip(zones).for_each(|(seg, mut z)| {
            z.sort_unstable();
            z.dedup();
            seg.zone = z.into_iter().collect();
        });
        if !using_pal {
            self.estimate_colors(&interior);
        }
        self.update_all_pixel_costs();
    }

    /// The colour estimates of `rebuild` (interior median or the mean of all pixels).
    fn estimate_colors(&mut self, interior: &[bool]) {
        let n = self.num_ids();
        // Interior pixel values grouped per segment in raster order, as one flat buffer with
        // per-segment offsets.
        let mut offset = vec![0usize; n + 1];
        for (i, s) in self.subs[..n].iter().enumerate() {
            offset[i + 1] = offset[i] + s.num_interior as usize;
        }
        let mut fill = offset.clone();
        let mut values = vec![[0u8; 4]; offset[n]];
        for (k, (&l, &inside)) in self.px.map.labels.iter().zip(interior).enumerate() {
            if inside {
                let s = l as usize;
                values[fill[s]] = self.px.image[k];
                fill[s] += 1;
            }
        }
        let mut scratch = Vec::new();
        for (i, s) in self.subs[..n].iter_mut().enumerate() {
            if s.num_interior < 3 {
                s.color = s.mean();
            } else {
                let vals = &values[offset[i]..offset[i + 1]];
                let k = vals.len() / 2;
                let mut med = [0u8; 4];
                for (c, m) in med.iter_mut().enumerate() {
                    scratch.clear();
                    scratch.extend(vals.iter().map(|p| p[c]));
                    *m = *scratch.select_nth_unstable(k).1;
                }
                s.color = color_f(med);
            }
        }
    }

    /// Every own zone pixel of every segment gets its pixel cost with no relabelling. Each
    /// such pixel is independent, so they run in parallel.
    pub fn update_all_pixel_costs(&mut self) {
        let n = self.num_ids();
        let mut own = Vec::new();
        for (s, seg) in self.subs[..n].iter().enumerate() {
            own.extend(seg.zone.iter().copied().filter(|&q| self.px.map.resolve(q as usize) == s as i32));
        }
        let costs = self.ctx().costs(&own, -1, -1);
        for (&q, c) in own.iter().zip(costs) {
            self.pixel_cost[q as usize] = c;
        }
    }

    /// `Σ_interior |p − col|²` in closed form,
    /// with `col` the colour of `as_id` (or `s`). Channel 3's variance is intentionally not clamped.
    #[allow(clippy::needless_range_loop)]
    pub fn interior_cost(&self, s: i32, as_id: i32) -> f64 {
        let seg = &self.subs[s as usize];
        if seg.num_interior <= 0 {
            return 0.0;
        }
        let col = self.color_ref(if as_id >= 0 { as_id } else { s });
        let n = f64::from(seg.num_interior);
        let mut total = 0.0;
        for c in 0..4 {
            let mu = seg.interior_sum[c] / n;
            let mut var = seg.interior_sum_sq[c] - mu * mu * n;
            if c < 3 && var <= 0.0 {
                var = 0.0;
            }
            let d = f64::from(col[c]) - mu;
            total += var + d * d * n;
        }
        total
    }

    /// Boundary cost of segment `s` as `as_id`: the cached sum, or recomputed (and stored when
    /// `store`).
    pub fn boundary_cost(&mut self, use_cached: bool, store: bool, s: i32, as_id: i32) -> f64 {
        let zone = &self.subs[s as usize].zone;
        if use_cached {
            return zone.iter().map(|&q| f64::from(self.pixel_cost[q as usize])).sum();
        }
        let pixels: Vec<u32> = zone.iter().copied().collect();
        let costs = self.ctx().costs(&pixels, as_id, s);
        let mut total = 0.0;
        for (&q, c) in pixels.iter().zip(costs) {
            if store {
                self.pixel_cost[q as usize] = c;
            }
            total += f64::from(c);
        }
        total
    }

    /// The cached boundary sum `Σ_{q ∈ zone(s)} pixel_cost[q]`.
    pub fn cached_boundary_cost(&self, s: i32) -> f64 {
        self.subs[s as usize].zone.iter().map(|&q| f64::from(self.pixel_cost[q as usize])).sum()
    }

    /// Interior + boundary (cached when `as_id < 0`).
    pub fn segment_cost(&mut self, s: i32, as_id: i32) -> f64 {
        let interior = self.interior_cost(s, as_id);
        interior + self.boundary_cost(as_id < 0, false, s, as_id)
    }

    /// The running uncached sum, returned as soon
    /// as it exceeds `budget`. For an empty zone it returns `budget` itself.
    pub fn boundary_cost_up_to(&self, budget: f64, zone: &[u32], s: i32, as_id: i32) -> f64 {
        if zone.is_empty() {
            return budget;
        }
        let ctx = self.ctx();
        let mut total = 0.0;
        for &q in zone {
            total += f64::from(ctx.pixel_cost(q as usize, as_id, s));
            if budget < total {
                return total;
            }
        }
        total
    }

    /// Cost of segment `s` with trial colour `col`. Intentionally, the trial colour stays in
    /// place when the interior cost alone reaches `budget`.
    pub fn segment_cost_color_f(&mut self, s: i32, col: [f32; 4], budget: f64) -> f64 {
        let old = self.subs[s as usize].color;
        self.subs[s as usize].color = col;
        let mut c = self.interior_cost(s, -1);
        if c < budget {
            c += self.boundary_cost(false, false, s, -1);
            self.subs[s as usize].color = old;
        }
        c
    }

    /// Pixel `k` and all its in-bounds neighbours
    /// resolve to `id`.
    pub fn is_interior(&self, id: i32, k: usize, use24: bool) -> bool {
        let map = &self.px.map;
        if map.resolve(k) != id {
            return false;
        }
        let w = map.width as i64;
        let (x, y) = ((k % map.width) as i64, (k / map.width) as i64);
        neighbour_table(use24).iter().all(|&(dx, dy)| {
            let (qx, qy) = (x + i64::from(dx), y + i64::from(dy));
            qx < 0 || qy < 0 || qx >= w || qy >= map.height as i64 || map.resolve((qy * w + qx) as usize) == id
        })
    }

    /// Redirect, add the statistics, recompute and
    /// cache the costs over the absorbed zone, merge the zones and promote shared-border pixels
    /// that became interior. `keep`'s colour is not re-estimated until the next rebuild.
    pub fn merge_segments(&mut self, keep: i32, absorb: i32) {
        self.px.map.redirect(keep, absorb);
        let (k, a) = (keep as usize, absorb as usize);
        let mut absorbed = std::mem::take(&mut self.subs[a]);
        self.subs[k].eat(&mut absorbed);
        // Put the (now empty) record back, keeping its zone for the cost pass below.
        self.subs[a] = absorbed;
        self.boundary_cost(false, true, absorb, keep);
        let zone = std::mem::take(&mut self.subs[a].zone);
        let use24 = self.use24;
        for q in zone {
            if !self.subs[k].zone.insert(q) && self.is_interior(keep, q as usize, use24) {
                let c = color_f(self.px.image[q as usize]);
                let seg = &mut self.subs[k];
                seg.add_interior(c);
                seg.zone.remove(&q);
            }
        }
    }

    /// The unflagged
    /// 4-neighbour (W, E, N, S order) whose *pixel* colour is nearest to `p`'s, strict `<`.
    /// Uses the raw labels (the map is flushed when this runs).
    pub fn swap_cost(&self, k: usize) -> Option<(f32, i32)> {
        let (w, h) = (self.width(), self.height());
        let (x, y) = ((k % w) as i64, (k / w) as i64);
        let c = color_f(self.px.image[k]);
        let mut best = 1e10f32;
        let mut id = -1;
        let mut found = false;
        for (qx, qy) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
            if qx < 0 || qy < 0 || qx >= w as i64 || qy >= h as i64 {
                continue;
            }
            let q = qy as usize * w + qx as usize;
            let t = self.px.map.labels[q];
            if self.subs[t as usize].flags & FLAG_SHADOW != 0 {
                continue;
            }
            let p = color_f(self.px.image[q]);
            let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2], p[3] - c[3]];
            let d2 = d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0;
            if d2 < best {
                best = d2;
                id = t;
                found = true;
            }
        }
        found.then_some((best, id))
    }

    /// Colour of segment `id` as bytes: `v·255 + 0.5` truncated, of the palette colour or the
    /// segment colour.
    pub fn color_uc(&self, id: usize) -> Rgba8 {
        self.color_ref(id as i32).map(|v| (f64::from(v) * 255.0 + 0.5) as i32 as u8)
    }

    /// Every
    /// segment's colour becomes a palette entry, exact duplicates sharing one entry.
    pub fn generate_palette_from_segments(&mut self) {
        if self.is_using_palette_indices() {
            return;
        }
        self.px.palette_map.clear();
        for id in 0..self.num_ids() {
            let c = self.color_uc(id);
            self.subs[id].palette_index = self.px.palette_map.try_add(c);
        }
        self.px.palette = self.px.palette_map.to_palette();
    }

    /// Every pixel's label becomes its segment's palette index; then the base segmentation is
    /// sized, given `segment(i).palette_index = i` and updated (4-connected components carrying
    /// the palette index).
    ///
    /// Leaves the base segmentation in the state the `subpixel_execute` contract requires.
    pub fn flatten_to(&mut self) {
        self.px.map.flush_redirects_if_dirty();
        if !self.is_using_palette_indices() {
            self.generate_palette_from_segments();
        }
        // Segments without a palette entry cannot occur on the routes of `execute` (record 0
        // decides, and every route assigns all records).
        // Snap any such segment to its nearest palette colour instead of corrupting the map.
        let n = self.num_ids();
        if self.subs[..n].iter().any(|s| s.palette_index < 0) && !self.px.palette.is_empty() {
            for s in &mut self.subs[..n] {
                if s.palette_index < 0 {
                    s.palette_index = nearest_palette_index(&self.px.palette, s.color) as i32;
                }
            }
        }
        for l in &mut self.px.map.labels {
            *l = self.subs[*l as usize].palette_index;
        }
        let count = self.px.palette.len() as i32;
        let new_max = self.px.map.max_id().max(count);
        self.px.update_max_id(new_max);
        self.px.assign_palette_indices_from_map();
        self.px.update_statistics();
    }

    /// Drop the records and the cost cache.
    pub fn finalize(&mut self) {
        self.valid = false;
        self.subs = Vec::new();
        self.pixel_cost = Vec::new();
    }
}

/// `argmin_j |c − palette[j]|²` over 4 channels in `float`, ties → lowest `j`.
pub fn nearest_palette_index(palette: &Palette, c: [f32; 4]) -> usize {
    let d = |j: usize| {
        let p = palette.colors[j];
        let e = [c[0] - p.r, c[1] - p.g, c[2] - p.b, c[3] - p.a];
        e[3] * e[3] + e[2] * e[2] + e[1] * e[1] + e[0] * e[0] + 0.0
    };
    let mut best = 0;
    let mut bd = d(0);
    for j in 1..palette.len() {
        let dj = d(j);
        if dj < bd {
            bd = dj;
            best = j;
        }
    }
    best
}
