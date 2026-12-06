//! Stage 2: palette estimation (the palette finder).
//!
//! Pipeline of one [`find_palettes`] call:
//!
//! 1. Build a table of the distinct RGBA colours of the input (parallel sort) with per-colour
//!    pixel counts and, in anti-aliased mode, summed edge weights / intensities ([`samples`]).
//! 2. Fill the 4-D RGBA colour histogram (16⁴ or 8⁴ bins) and extract its peaks, sorted by
//!    descending `(weight, r, g, b, a)` ([`histogram`]).
//! 3. For every k = 2..=12: k-means seeded with the first k peaks (random colours beyond the
//!    peak count), at most 10 iterations, then the cost `log10(Σ|err|² + 1) + (k − 2)·cost_per_color`
//!    and an 8-bit snap of the palette ([`kmeans`]).
//!
//! Every k-means step works on the distinct-colour table rather than on individual pixels. This
//! is algebraically identical to per-pixel loops (the assignment of a pixel only
//! depends on its colour, and every mean is a weighted sum) but much cheaper on logos.
//! Parallel reductions use fixed-size chunks merged in chunk order, so the result does not depend
//! on the number of rayon threads.

mod histogram;
mod kmeans;
mod samples;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::params::EngineParams;
use crate::types::{Color4, LabelMap, Palette, PaletteCandidate, Rgba8, RgbaImage};
use crate::{Error, Progress, Result, Stage};

pub use histogram::{ColorHistogram, Peak};
pub use samples::{EdgeWeights, compute_edge_weights};

/// Smallest candidate palette size.
pub const MIN_COLORS: usize = 2;
/// Largest candidate palette size.
pub const MAX_COLORS: usize = 12;

/// Byte → float factor (`0.003921569f32`).
pub(crate) const INV255: f32 = 0.003921569;

/// Byte RGBA → float RGBA (`b * 0.003921569`).
#[inline]
pub(crate) fn to_f32(c: Rgba8) -> [f32; 4] {
    [c[0] as f32 * INV255, c[1] as f32 * INV255, c[2] as f32 * INV255, c[3] as f32 * INV255]
}

/// Squared Euclidean distance over all four channels, in `f32`.
#[inline]
pub(crate) fn dist2(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// Index of the nearest colour, strict `<` so the lowest index wins ties.
#[inline]
pub(crate) fn nearest_index(p: &[f32; 4], palette: &[[f32; 4]]) -> usize {
    let mut best = 0;
    let mut best_d = dist2(p, &palette[0]);
    for (j, c) in palette.iter().enumerate().skip(1) {
        let d = dist2(p, c);
        if d < best_d {
            best_d = d;
            best = j;
        }
    }
    best
}

/// Packed colour key `r | g<<8 | b<<16 | a<<24` (the four bytes read as a little-endian `u32`).
#[inline]
pub fn pack_rgba(c: Rgba8) -> u32 {
    u32::from_le_bytes(c)
}

/// Inverse of [`pack_rgba`].
#[inline]
pub fn unpack_rgba(key: u32) -> Rgba8 {
    key.to_le_bytes()
}

/// Float → byte quantisation `(int)(f * 255 + 0.5)`, truncated to a byte
/// (the result is masked with `& 0xff`, so out-of-range values wrap rather than clamp).
#[inline]
pub fn quantize_channel(f: f32) -> u8 {
    ((f * 255.0 + 0.5) as i32 & 0xff) as u8
}

/// Quantise a float colour to 8 bits with [`quantize_channel`].
#[inline]
pub fn quantize_color(c: Color4) -> Rgba8 {
    [quantize_channel(c.r), quantize_channel(c.g), quantize_channel(c.b), quantize_channel(c.a)]
}

// ---------------------------------------------------------------- random colours

/// Source of uniform numbers in `[0, 1)` (or `(0, 1)`) used for random k-means colours.
///
/// Two generators implement it: the Lehmer generator [`LehmerRng`], whose sequence depends
/// on how many draws earlier stages made, and a seeded [`Xoshiro256PlusPlus`], which the
/// public entry point uses so results do not depend on earlier draws.
pub trait UnitRng {
    fn next_unit(&mut self) -> f32;
}

impl UnitRng for Xoshiro256PlusPlus {
    fn next_unit(&mut self) -> f32 {
        self.random::<f32>()
    }
}

/// Lehmer generator: `state = state * 2003 % 9973`, returns `state / 9973`.
///
/// The state starts at 1 and is advanced by every palette run (and, in AA presets, the
/// contour smoother's start jitter). The caller owns this value and threads it through
/// consecutive runs ([`RngSource::Builtin`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LehmerRng {
    pub state: i32,
}

impl Default for LehmerRng {
    fn default() -> Self {
        Self { state: 1 }
    }
}

impl UnitRng for LehmerRng {
    fn next_unit(&mut self) -> f32 {
        self.state = (self.state * 2003) % 9973;
        (self.state as f64 / 9973.0) as f32
    }
}

/// Where the palette finder's random k-means colours come from.
#[derive(Debug)]
pub enum RngSource<'a> {
    /// A caller-owned Lehmer generator; the state is advanced in place, so the next run
    /// continues the sequence.
    Builtin(&'a mut LehmerRng),
    /// A fresh `Xoshiro256PlusPlus` seeded with this value (the same sequence as [`find_palettes`]).
    Seeded(u64),
}

impl RngSource<'_> {
    /// Run `f` with the selected generator.
    pub fn with<T>(self, f: impl FnOnce(&mut dyn UnitRng) -> T) -> T {
        match self {
            RngSource::Builtin(state) => f(state),
            RngSource::Seeded(seed) => f(&mut Xoshiro256PlusPlus::seed_from_u64(seed)),
        }
    }
}

// ---------------------------------------------------------------- detailed results

/// One k-means result with its palette, cost terms and weights.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteResult {
    /// Number of colours (= `candidate.palette.len()`; dead clusters are kept as `(0,0,0,0)`).
    pub k: usize,
    /// Palette (snapped to 8 bit) plus `distortion` and `score`:
    /// `distortion = log10(sum_sq_error + 1)`, `score = distortion + color_cost`.
    pub candidate: PaletteCandidate,
    /// `(k − 2) · cost_per_color`.
    pub color_cost: f64,
    /// Σ over pixels of the squared RGBA error in [0, 1] units (before the log).
    pub sum_sq_error: f64,
    /// Per-colour weight accumulated by the final assignment pass: pixel
    /// counts, or summed edge *intensities* in anti-aliased mode. Feeds the
    /// classifier features f51..f61.
    pub weights: Vec<f64>,
    /// Number of k-means iterations actually run (1..=10).
    pub iterations: u32,
}

/// Full output of the palette finder: candidates plus the histogram facts the classifier needs.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteAnalysis {
    /// Results for k = 2..=12, in that order.
    pub results: Vec<PaletteResult>,
    /// Histogram peaks in seeding order (descending weight, then descending r, g, b, a).
    pub peaks: Vec<Peak>,
    /// Number of distinct packed RGBA values in the image (feature f0).
    pub num_distinct_colors: usize,
    /// `width · height` (feature f1).
    pub num_pixels: usize,
}

impl PaletteAnalysis {
    /// The plain candidates (contract output of [`find_palettes`]).
    pub fn candidates(&self) -> Vec<PaletteCandidate> {
        self.results.iter().map(|r| r.candidate.clone()).collect()
    }
    /// Result for `k` colours, if it was computed.
    pub fn for_k(&self, k: usize) -> Option<&PaletteResult> {
        self.results.iter().find(|r| r.k == k)
    }
}

// ---------------------------------------------------------------- entry points

/// Candidate palettes for k = 2..=12, each scored.
///
/// `candidates[i]` has `k = i + 2` colours. `distortion = log10(Σ|err|² + 1)` and
/// `score = distortion + (k − 2)·cost_per_color`.
/// Random colours (only used when k exceeds the number of histogram peaks or a cluster empties)
/// come from a [`Xoshiro256PlusPlus`] seeded with `seed`.
pub fn find_palettes(img: &RgbaImage, params: &EngineParams, seed: u64, progress: &dyn Progress) -> Result<Vec<PaletteCandidate>> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    Ok(find_palettes_detailed(img, params, &mut rng, progress)?.candidates())
}

/// [`find_palettes`] with the full per-candidate record, the peaks, and a caller-chosen RNG.
pub fn find_palettes_detailed(
    img: &RgbaImage,
    params: &EngineParams,
    rng: &mut dyn UnitRng,
    progress: &dyn Progress,
) -> Result<PaletteAnalysis> {
    find_palettes_range(img, params, MIN_COLORS..=MAX_COLORS, rng, progress)
}

/// Run the palette search for every k in `ks`. The histogram and colour table are built once and shared.
pub fn find_palettes_range(
    img: &RgbaImage,
    params: &EngineParams,
    ks: std::ops::RangeInclusive<usize>,
    rng: &mut dyn UnitRng,
    progress: &dyn Progress,
) -> Result<PaletteAnalysis> {
    run(img, params, ks, rng, None, progress)
}

/// [`find_palettes_detailed`] (k = 2..=12, Xoshiro seeded with `seed`) with a caller-supplied
/// edge buffer instead of one computed from `img`. Only used when `params.is_anti_aliased`;
/// otherwise every pixel weighs 1 and `weights` is ignored (it is never read then).
///
/// When `weights` has the dimensions of `img` the result equals [`find_palettes_detailed`]
/// with the same seed. A **larger** buffer is supported for the classification run: the edge
/// buffer is computed on the full-resolution image, the pixels are then downsampled to
/// `w × h`, and the palette finder reads the `W × H` buffer. Two index rules apply:
///
/// * the histogram weights and the per-colour accumulated intensities use the downsampled
///   pixel's **linear index** `i = y·w + x`, i.e. they read `edges[i]` — the first `w·h`
///   bytes of the full-resolution raster, which wrap across its rows;
/// * the k-means mean weights use `(x, y)` with the buffer's **own** width (`W·y + x`), i.e.
///   they read the top-left `w × h` crop of the full-resolution buffer (weight cast to `f32`).
///
/// Neither is rescaled or clamped (in bounds because `w ≤ W` and `h ≤ H`). A buffer smaller
/// than `img` in either dimension, or whose `edges.len() != width·height`, is rejected with
/// [`Error::InvalidParameter`].
pub fn find_palettes_detailed_with_weights(
    img: &RgbaImage,
    params: &EngineParams,
    seed: u64,
    weights: &EdgeWeights,
    progress: &dyn Progress,
) -> Result<PaletteAnalysis> {
    find_palettes_detailed_with_weights_rng(img, params, RngSource::Seeded(seed), weights, progress)
}

/// [`find_palettes_detailed_with_weights`] with an explicit [`RngSource`] (Lehmer or seeded).
pub fn find_palettes_detailed_with_weights_rng(
    img: &RgbaImage,
    params: &EngineParams,
    rng: RngSource<'_>,
    weights: &EdgeWeights,
    progress: &dyn Progress,
) -> Result<PaletteAnalysis> {
    if weights.edges.len() != weights.width as usize * weights.height as usize {
        return Err(Error::InvalidParameter("palette finder: edge buffer does not match its dimensions".into()));
    }
    if weights.width < img.width || weights.height < img.height {
        return Err(Error::InvalidParameter(format!(
            "palette finder: edge buffer {}x{} smaller than image {}x{}",
            weights.width, weights.height, img.width, img.height
        )));
    }
    rng.with(|r| run(img, params, MIN_COLORS..=MAX_COLORS, r, Some(weights), progress))
}

fn run(
    img: &RgbaImage,
    params: &EngineParams,
    ks: std::ops::RangeInclusive<usize>,
    rng: &mut dyn UnitRng,
    edges: Option<&EdgeWeights>,
    progress: &dyn Progress,
) -> Result<PaletteAnalysis> {
    if img.is_empty() {
        return Err(Error::InvalidParameter("palette finder: empty image".into()));
    }
    if img.pixels.len() != img.width as usize * img.height as usize {
        return Err(Error::InvalidParameter("palette finder: pixel buffer does not match dimensions".into()));
    }
    if *ks.start() < 1 {
        return Err(Error::InvalidParameter("palette finder: k must be at least 1".into()));
    }
    if !progress.report(Stage::Palette, 0.0) {
        return Err(Error::Cancelled);
    }

    let table = samples::ColorTable::build(img, params, edges);
    let bins = if params.use_16_hist_bins { 16 } else { 8 };
    let hist = histogram::ColorHistogram::from_table(&table, bins);
    let peaks = hist.find_peaks(params.use_26_connected_peaks);

    let total = ks.clone().count().max(1) as f32;
    let mut results = Vec::with_capacity(ks.clone().count());
    for (n, k) in ks.enumerate() {
        let r = kmeans::find_palette(&table, &peaks, k, params, rng);
        results.push(r);
        if !progress.report(Stage::Palette, (n + 1) as f32 / total) {
            return Err(Error::Cancelled);
        }
    }

    Ok(PaletteAnalysis { results, peaks, num_distinct_colors: table.len(), num_pixels: img.len() })
}

/// Nearest-palette-colour label per pixel (squared RGBA distance, ties → lowest index).
///
/// Uses `f32` arithmetic. An empty palette yields an all `-1` map.
pub fn assign_nearest(img: &RgbaImage, palette: &Palette) -> LabelMap {
    let mut out = LabelMap::new(img.width, img.height);
    if palette.is_empty() {
        return out;
    }
    let pal: Vec<[f32; 4]> = palette.colors.iter().map(|c| c.as_array()).collect();
    const CHUNK: usize = 4096;
    out.labels.par_chunks_mut(CHUNK).zip(img.pixels.par_chunks(CHUNK)).for_each(|(lab, pix)| {
        for (l, p) in lab.iter_mut().zip(pix) {
            *l = nearest_index(&to_f32(*p), &pal) as i32;
        }
    });
    out
}

// ---------------------------------------------------------------- palette ↔ index map

/// Packed 8-bit RGBA → palette index, with indices
/// handed out in insertion order. Used by the fixed-palette segmenter to go from segment colours
/// back to palette indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PaletteMap {
    map: BTreeMap<u32, i32>,
}

impl PaletteMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear, then `try_add(quantize(colour))` for every colour.
    pub fn from_palette(palette: &Palette) -> Self {
        let mut m = Self::new();
        for c in &palette.colors {
            m.try_add(quantize_color(*c));
        }
        m
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Existing index if present (and not -1), else the next insertion index.
    pub fn try_add(&mut self, c: Rgba8) -> i32 {
        let key = pack_rgba(c);
        if let Some(&v) = self.map.get(&key)
            && v != -1
        {
            return v;
        }
        // The index is `map.size()` before inserting, so an existing `-1` entry counts.
        let idx = self.map.len() as i32;
        self.map.insert(key, idx);
        idx
    }

    /// Exact match or -1.
    pub fn find(&self, c: Rgba8) -> i32 {
        self.find_key(pack_rgba(c))
    }

    /// Exact match on a packed key, or -1.
    pub fn find_key(&self, key: u32) -> i32 {
        self.map.get(&key).copied().unwrap_or(-1)
    }

    /// A palette with `colors[idx] = unpack(key) / 255`.
    /// Returns `None` if an index is out of range.
    pub fn to_palette(&self) -> Option<Palette> {
        let mut colors = vec![Color4::default(); self.map.len()];
        for (&key, &idx) in &self.map {
            if idx < 0 || idx as usize >= colors.len() {
                return None;
            }
            let f = to_f32(unpack_rgba(key));
            colors[idx as usize] = Color4::new(f[0], f[1], f[2], f[3]);
        }
        Some(Palette { colors })
    }
}

/// Lookup in a palette without a prebuilt map: index of the first colour whose 8-bit
/// quantisation equals `c`, or -1.
pub fn find_color_in_palette(palette: &Palette, c: Rgba8) -> i32 {
    palette.colors.iter().position(|p| quantize_color(*p) == c).map_or(-1, |i| i as i32)
}
