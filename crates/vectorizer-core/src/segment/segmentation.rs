//! `PixelSegmentation`: per-segment records over a [`PixelMap`], connected-component
//! renumbering, statistics, palette generation and diagonal extrusion.
//!
//! Colour sums are kept in **byte units** (Σ of the 0..255 channel values) as `f64`. Those sums
//! are exact integers (f64 represents integers exactly up to 2^53), so adding and removing pixels
//! never drifts, and the [0, 1]-unit sums are `sum / 255`.

use std::collections::BTreeMap;

use super::pixel_map::PixelMap;
use crate::types::{Color4, LabelMap, Palette, Rgba8, SegmentStats, Segmentation};

/// One segment record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub num_pixels: i32,
    /// Σ of the RGBA byte values (0..255 units) over the member pixels.
    pub sum: [f64; 4],
    /// `-1` = no palette entry; else index into the segmentation's palette.
    pub palette_index: i32,
}

impl Default for Segment {
    fn default() -> Self {
        Self { num_pixels: 0, sum: [0.0; 4], palette_index: -1 }
    }
}

impl Segment {
    /// Reset count and sums to zero. Keeps `palette_index`.
    #[inline]
    pub fn clear(&mut self) {
        self.num_pixels = 0;
        self.sum = [0.0; 4];
    }

    /// Add a pixel to the count and sums.
    #[inline]
    pub fn add_pixel(&mut self, p: Rgba8) {
        self.num_pixels += 1;
        for (s, &v) in self.sum.iter_mut().zip(&p) {
            *s += f64::from(v);
        }
    }

    /// Remove a pixel from the count and sums.
    #[inline]
    pub fn remove_pixel(&mut self, p: Rgba8) {
        self.num_pixels -= 1;
        debug_assert!(self.num_pixels >= 0, "num_pixels >= 0");
        for (s, &v) in self.sum.iter_mut().zip(&p) {
            *s -= f64::from(v);
        }
    }

    /// Mean colour in byte units (0..255 per channel); zero for an empty segment.
    #[inline]
    pub fn mean255(&self) -> [f64; 4] {
        if self.num_pixels <= 0 {
            return [0.0; 4];
        }
        let n = f64::from(self.num_pixels);
        [self.sum[0] / n, self.sum[1] / n, self.sum[2] / n, self.sum[3] / n]
    }

    /// The mean rounded half up per channel, computed exactly on the integer sums.
    pub fn mean_rounded(&self) -> Rgba8 {
        if self.num_pixels <= 0 {
            return [0; 4];
        }
        let n = i64::from(self.num_pixels);
        self.sum.map(|s| ((2 * (s as i64) + n) / (2 * n)).clamp(0, 255) as u8)
    }

    /// The **truncated** mean per channel, used by `cluster_colors_and_generate_palette`,
    /// computed exactly on the integer sums.
    pub fn mean_truncated(&self) -> Rgba8 {
        if self.num_pixels <= 0 {
            return [0; 4];
        }
        let n = i64::from(self.num_pixels);
        self.sum.map(|s| ((s as i64) / n).clamp(0, 255) as u8)
    }
}

/// Colour map keyed by packed RGBA bytes:
/// exact-match deduplication with sequential indices.
#[derive(Clone, Debug, Default)]
pub struct PaletteMap {
    map: BTreeMap<u32, i32>,
}

impl PaletteMap {
    #[inline]
    fn key(c: Rgba8) -> u32 {
        u32::from_le_bytes(c)
    }

    /// Remove all entries.
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Existing index, else the next sequential index.
    pub fn try_add(&mut self, c: Rgba8) -> i32 {
        let next = self.map.len() as i32;
        *self.map.entry(Self::key(c)).or_insert(next)
    }

    /// Index or `-1`.
    pub fn find(&self, c: Rgba8) -> i32 {
        self.map.get(&Self::key(c)).copied().unwrap_or(-1)
    }

    /// Build the palette: `colors[idx] = key bytes / 255`.
    pub fn to_palette(&self) -> Palette {
        let mut colors = vec![Color4::default(); self.map.len()];
        for (&key, &idx) in &self.map {
            colors[idx as usize] = Color4::from_rgba8(key.to_le_bytes());
        }
        Palette { colors }
    }
}

/// Label map + per-segment records + palette over one image, shared with the segmenters.
#[derive(Clone, Debug)]
pub struct PixelSegmentation<'a> {
    /// The (preprocessed) image, row-major.
    pub image: &'a [Rgba8],
    pub map: PixelMap,
    /// Indexed by segment id; `len() > map.max_id()` whenever `has_segments`.
    pub segments: Vec<Segment>,
    pub has_segments: bool,
    pub palette: Palette,
    pub palette_map: PaletteMap,
    /// Reused flood-fill stack.
    stack: Vec<usize>,
}

impl<'a> PixelSegmentation<'a> {
    pub fn new(image: &'a [Rgba8], width: usize, height: usize) -> Self {
        assert_eq!(image.len(), width * height, "image size mismatch");
        Self {
            image,
            map: PixelMap::new(width, height),
            segments: Vec::new(),
            has_segments: false,
            palette: Palette::default(),
            palette_map: PaletteMap::default(),
            stack: Vec::new(),
        }
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.map.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.map.height
    }

    /// `labels[k] = k`, redirects reset, segment records freed.
    pub fn initialize(&mut self) {
        for (k, l) in self.map.labels.iter_mut().enumerate() {
            *l = k as i32;
        }
        self.map.reset_redirects();
        self.has_segments = false;
        self.segments.clear();
    }

    /// Drop the segment records (the label map stays).
    pub fn finalize(&mut self) {
        self.has_segments = false;
        self.segments.clear();
    }

    /// Whether palette indices are in use; decided by record 0 only.
    pub fn is_using_palette_indices(&self) -> bool {
        self.has_segments && self.segments.first().is_some_and(|s| s.palette_index >= 0)
    }

    /// Set the map's max id and make room for `m + 1` records
    /// (keeping existing records when palette indices are in use, fresh ones otherwise).
    pub fn update_max_id(&mut self, m: i32) {
        self.map.set_max_id(m);
        let need = (m + 1).max(0) as usize;
        if self.segments.len() < need {
            if !self.is_using_palette_indices() {
                self.segments.clear();
            }
            self.segments.resize(need, Segment::default());
        }
        self.has_segments = true;
    }

    /// Trim the records and redirect table to `max_id + 1`.
    pub fn compact(&mut self) {
        let n = (self.map.max_id() + 1).max(0) as usize;
        self.segments.resize(n, Segment::default());
        self.map.compact();
    }

    /// Record of the segment containing pixel `k` (redirect-resolved).
    #[inline]
    pub fn segment_of(&mut self, k: usize) -> &mut Segment {
        let id = self.map.id_of(k);
        &mut self.segments[id as usize]
    }

    /// Colour of segment `id`: palette colour when the segment has one, else the rounded mean.
    pub fn color_uc(&self, id: usize) -> Rgba8 {
        let s = &self.segments[id];
        if s.palette_index >= 0 {
            let c = self.palette.colors[s.palette_index as usize];
            let q = |v: f32| ((v * 255.0 + 0.5) as i32).clamp(0, 255) as u8;
            [q(c.r), q(c.g), q(c.b), q(c.a)]
        } else {
            s.mean_rounded()
        }
    }

    /// Assign palette indices: `segment(i).palette_index = i` for `i < palette.len()`.
    pub fn assign_palette_indices_from_map(&mut self) {
        let n = self.palette.len();
        if self.segments.len() < n {
            self.segments.resize(n, Segment::default());
        }
        for (i, s) in self.segments.iter_mut().take(n).enumerate() {
            s.palette_index = i as i32;
        }
        self.has_segments = true;
    }

    /// 4-connected component relabelling in raster order of first pixel,
    /// carrying palette indices through when they are in use.
    pub fn renumber(&mut self) {
        let have_pal = self.is_using_palette_indices();
        let old_pal: Vec<i32> = if have_pal { self.segments.iter().map(|s| s.palette_index).collect() } else { Vec::new() };
        self.map.flush_redirects_if_dirty();
        let mut n: i32 = 0;
        let mut pal_list = Vec::new();
        let mut stack = std::mem::take(&mut self.stack);
        for k in 0..self.map.len() {
            let l = self.map.labels[k];
            if l >= 0 {
                if have_pal {
                    pal_list.push(old_pal.get(l as usize).copied().unwrap_or(-1));
                }
                self.map.flood_fill(l, !n, k, &mut stack);
                n += 1;
            }
        }
        self.stack = stack;
        self.map.set_max_id(n - 1);
        let n = n as usize;
        if have_pal {
            self.segments.resize(n, Segment::default());
            for (s, &pi) in self.segments.iter_mut().zip(&pal_list) {
                s.palette_index = pi;
            }
        } else {
            self.segments.clear();
            self.segments.resize(n, Segment::default());
        }
        self.has_segments = true;
        for l in &mut self.map.labels {
            *l = !*l;
        }
    }

    /// Renumber, then recompute counts and colour sums.
    pub fn update_statistics(&mut self) {
        self.renumber();
        let n = (self.map.max_id() + 1) as usize;
        for s in self.segments.iter_mut().take(n) {
            s.clear();
        }
        // After renumber the labels are canonical, so `id_of(k) == labels[k]`.
        for (&l, &p) in self.map.labels.iter().zip(self.image) {
            self.segments[l as usize].add_pixel(p);
        }
    }

    /// Each segment's rounded mean becomes a palette entry,
    /// exact RGBA duplicates sharing one entry.
    pub fn generate_palette_from_segments(&mut self) {
        if self.is_using_palette_indices() {
            // Palette indices are already in use: keep the existing palette.
            return;
        }
        self.palette_map.clear();
        let n = (self.map.max_id() + 1) as usize;
        for id in 0..n {
            let c = self.segments[id].mean_rounded();
            self.segments[id].palette_index = self.palette_map.try_add(c);
        }
        self.palette = self.palette_map.to_palette();
    }

    /// RGBA colour of pixel `(x, y)` in [0, 1] units, or `None` outside the image.
    #[inline]
    fn color01(&self, x: i64, y: i64) -> Option<[f64; 4]> {
        if x < 0 || y < 0 || x >= self.width() as i64 || y >= self.height() as i64 {
            return None;
        }
        let p = self.image[y as usize * self.width() + x as usize];
        Some(p.map(|v| f64::from(v) / 255.0))
    }

    /// Second colour difference `Σ_c ((c0 − 2c1 + c2)/255)²`; 0 when `p0` or `p2` is outside.
    fn curvature(&self, p0: (i64, i64), p1: (i64, i64), p2: (i64, i64)) -> f64 {
        match (self.color01(p0.0, p0.1), self.color01(p1.0, p1.1), self.color01(p2.0, p2.1)) {
            (Some(a), Some(b), Some(c)) => (0..4).map(|i| (a[i] - 2.0 * b[i] + c[i]).powi(2)).sum(),
            _ => 0.0,
        }
    }

    fn dist2_01(&self, p: (i64, i64), q: (i64, i64)) -> f64 {
        match (self.color01(p.0, p.1), self.color01(q.0, q.1)) {
            (Some(a), Some(b)) => (0..4).map(|i| (a[i] - b[i]).powi(2)).sum(),
            _ => 0.0,
        }
    }

    /// Make each 4-disconnected diagonal pair of
    /// one segment 4-connected by relabelling one off-diagonal pixel, unless that would break
    /// the relabelled pixel's own segment. Raster order; writes raw labels immediately.
    ///
    /// Segment statistics are **not** updated (callers follow with
    /// `update_statistics`).
    pub fn perform_diagonal_extrusions(&mut self) {
        #[derive(PartialEq)]
        enum Line {
            Main,
            Anti,
        }
        let (w, h) = (self.width() as i64, self.height() as i64);
        for j in 0..h - 1 {
            for i in 0..w - 1 {
                let a = self.map.id_at(i, j);
                let b = self.map.id_at(i + 1, j);
                let c = self.map.id_at(i, j + 1);
                let d = self.map.id_at(i + 1, j + 1);
                if !(d != b && a != b && a != c && d != c && (c == b || a == d)) {
                    continue;
                }
                let line = if a == d && c == b {
                    let main = self.curvature((i - 1, j - 1), (i, j), (i + 1, j + 1))
                        + self.curvature((i, j - 1), (i + 1, j), (i + 2, j + 1))
                        + self.curvature((i - 1, j), (i, j + 1), (i + 1, j + 2))
                        + self.curvature((i, j), (i + 1, j + 1), (i + 2, j + 2));
                    let anti = self.curvature((i - 1, j + 1), (i, j), (i + 1, j - 1))
                        + self.curvature((i, j + 1), (i + 1, j), (i + 2, j - 1))
                        + self.curvature((i - 1, j + 2), (i, j + 1), (i + 1, j))
                        + self.curvature((i, j + 2), (i + 1, j + 1), (i + 2, j));
                    if anti < main {
                        Line::Anti
                    } else if main < anti {
                        Line::Main
                    } else {
                        continue;
                    }
                } else if a == d {
                    Line::Main
                } else {
                    Line::Anti
                };
                // fill, candidate pixels P1/P2, topology direction, the two line pixels L1/L2.
                let (fill, p1, p2, dir, l1, l2) = match line {
                    Line::Main => (a, (i + 1, j), (i, j + 1), (1, -1), (i, j), (i + 1, j + 1)),
                    Line::Anti => (c, (i, j), (i + 1, j + 1), (-1, -1), (i + 1, j), (i, j + 1)),
                };
                let t1 = self.map.would_change_topology(p1.0, p1.1, dir.0, dir.1);
                let t2 = self.map.would_change_topology(p2.0, p2.1, -dir.0, -dir.1);
                let target = match (t1, t2) {
                    (false, false) => {
                        let d1 = self.dist2_01(l1, p1) + self.dist2_01(l2, p1);
                        let d2 = self.dist2_01(l1, p2) + self.dist2_01(l2, p2);
                        if d1 < d2 { p1 } else { p2 }
                    }
                    (true, false) => p2,
                    (false, true) => p1,
                    (true, true) => continue,
                };
                let k = self.map.index_of(target.0 as usize, target.1 as usize);
                self.map.labels[k] = fill;
            }
        }
    }

    /// Export as the stage's public [`Segmentation`]. Call after a final `update_statistics`
    /// (labels canonical and compact).
    pub fn to_segmentation(&mut self) -> Segmentation {
        self.map.flush_redirects_if_dirty();
        let n = (self.map.max_id() + 1).max(0) as usize;
        let segments = self.segments[..n.min(self.segments.len())]
            .iter()
            .map(|s| SegmentStats {
                num_pixels: s.num_pixels.max(0) as u32,
                color_sum: s.sum.map(|v| v / 255.0),
                palette_index: s.palette_index,
            })
            .collect();
        Segmentation {
            labels: LabelMap { width: self.width() as u32, height: self.height() as u32, labels: self.map.labels.clone() },
            segments,
            palette: self.palette.clone(),
        }
    }
}
