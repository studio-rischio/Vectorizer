//! Palette search for one k: k-means initialisation, iteration, cost and 8-bit snap.

use rayon::prelude::*;

use super::histogram::Peak;
use super::samples::{CHUNK, ColorTable, Spatial};
use super::{INV255, PaletteResult, UnitRng, dist2, nearest_index, quantize_channel, to_f32};
use crate::params::EngineParams;
use crate::types::{Color4, Palette, PaletteCandidate};

/// At most this many assignment passes.
const MAX_ITERATIONS: usize = 10;
/// Converged when no channel of any colour moved by this much or more.
const CONVERGENCE: f32 = 0.01;

/// Random initial colour: draws b, then g, then r; alpha = 1.
fn random_color(rng: &mut dyn UnitRng) -> [f32; 4] {
    let b = rng.next_unit();
    let g = rng.next_unit();
    let r = rng.next_unit();
    [r, g, b, 1.0]
}

/// Per-cluster sums of one assignment pass.
struct Sums {
    /// Σ mean_weight · colour.
    mean: Vec<[f64; 4]>,
    /// Σ mean_weight (cluster sizes).
    weight: Vec<f64>,
    /// Σ accum_weight (`Palette.weights` when accumulating).
    accum: Vec<f64>,
}

impl Sums {
    fn zero(k: usize) -> Self {
        Self { mean: vec![[0.0; 4]; k], weight: vec![0.0; k], accum: vec![0.0; k] }
    }
    fn merge(&mut self, o: &Sums) {
        for j in 0..self.weight.len() {
            for c in 0..4 {
                self.mean[j][c] += o.mean[j][c];
            }
            self.weight[j] += o.weight[j];
            self.accum[j] += o.accum[j];
        }
    }
}

/// Nearest-colour assignment over the colour table, fused with the sums the mean update needs.
/// Chunks are fixed-size and merged in order, so the result is thread-count independent.
fn assign_and_sum(table: &ColorTable, palette: &[[f32; 4]], labels: &mut [u32]) -> Sums {
    let k = palette.len();
    let parts: Vec<Sums> = labels
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(ci, lab)| {
            let base = ci * CHUNK;
            let mut s = Sums::zero(k);
            for (o, l) in lab.iter_mut().enumerate() {
                let c = base + o;
                let col = &table.colors[c];
                let j = nearest_index(col, palette);
                *l = j as u32;
                let mw = table.mean_weight[c];
                for (acc, &v) in s.mean[j].iter_mut().zip(col) {
                    *acc += mw * f64::from(v);
                }
                s.weight[j] += mw;
                s.accum[j] += table.accum_weight[c];
            }
            s
        })
        .collect();
    let mut total = Sums::zero(k);
    for p in &parts {
        total.merge(p);
    }
    total
}

/// Palette search for one k on a prepared colour table and peak list.
pub(crate) fn find_palette(
    table: &ColorTable,
    peaks: &[Peak],
    k: usize,
    params: &EngineParams,
    rng: &mut dyn UnitRng,
) -> PaletteResult {
    // Initialisation.
    let mut palette: Vec<[f32; 4]> =
        (0..k).map(|i| if i < peaks.len() { to_f32(peaks[i].color) } else { random_color(rng) }).collect();

    // Iteration.
    let mut labels = vec![0u32; table.len()];
    let mut counts = vec![0.0f64; k];
    let mut weights = vec![0.0f64; k];
    let mut converged = false;
    let mut iterations = 0;
    for iter in 0..MAX_ITERATIONS {
        iterations = iter as u32 + 1;
        let accumulate = converged || iter == MAX_ITERATIONS - 1;
        let sums = assign_and_sum(table, &palette, &mut labels);
        if accumulate {
            weights.clone_from(&sums.accum);
        }
        if converged {
            break;
        }
        // Mean colours (the table's mean_weight already
        // encodes whether they are weighted).
        let mut max_delta = 0.0f32;
        for (j, old) in palette.iter_mut().enumerate() {
            let new = if sums.weight[j] <= 0.0 {
                random_color(rng)
            } else {
                let w = sums.weight[j];
                [
                    (sums.mean[j][0] / w) as f32,
                    (sums.mean[j][1] / w) as f32,
                    (sums.mean[j][2] / w) as f32,
                    (sums.mean[j][3] / w) as f32,
                ]
            };
            for (o, n) in old.iter().zip(&new) {
                max_delta = max_delta.max((o - n).abs());
            }
            *old = new;
        }
        counts.clone_from(&sums.weight);
        if max_delta < CONVERGENCE {
            converged = true;
        }
    }
    // Dead clusters become transparent black.
    for (c, &n) in palette.iter_mut().zip(&counts) {
        if n == 0.0 {
            *c = [0.0; 4];
        }
    }

    // Cost, with the labels of the last assignment pass and the final colours.
    let sum_sq_error = match &table.spatial {
        None => cost_flat(table, &palette, &labels),
        Some(sp) => cost_anti_aliased(table, sp, &palette, &labels),
    };
    let distortion = ((sum_sq_error as f32) as f64 + 1.0).log10() as f32;
    let color_cost = (k as f32 - 2.0) * params.cost_per_color as f32;
    let score = color_cost + distortion;

    // Snap to 8 bit (mask, not clamp).
    let colors = palette
        .iter()
        .map(|c| {
            let q = |v: f32| f32::from(quantize_channel(v)) * INV255;
            Color4::new(q(c[0]), q(c[1]), q(c[2]), q(c[3]))
        })
        .collect();

    PaletteResult {
        k,
        candidate: PaletteCandidate {
            palette: Palette { colors },
            distortion: f64::from(distortion),
            score: f64::from(score),
        },
        color_cost: f64::from(color_cost),
        sum_sq_error,
        weights,
        iterations,
    }
}

/// Non-AA cost: Σ count · |palette[label] − colour|².
fn cost_flat(table: &ColorTable, palette: &[[f32; 4]], labels: &[u32]) -> f64 {
    let parts: Vec<f64> = labels
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(ci, lab)| {
            let base = ci * CHUNK;
            lab.iter()
                .enumerate()
                .map(|(o, &l)| {
                    let c = base + o;
                    table.count[c] * f64::from(dist2(&palette[l as usize], &table.colors[c]))
                })
                .sum::<f64>()
        })
        .collect();
    parts.iter().sum()
}

/// AA cost: pixels near a label change (boundary mask level 2) are predicted by a blend of the
/// labels in their 3×3 neighbourhood.
///
/// The 1-label case uses the palette colour; the 2-label case is a regularised projection
/// onto the segment between the two colours; with ≥3 labels the pixel's own palette colour
/// is used.
fn cost_anti_aliased(table: &ColorTable, sp: &Spatial, palette: &[[f32; 4]], color_labels: &[u32]) -> f64 {
    let (w, h) = (sp.width, sp.height);
    // Horizontal bands processed in parallel, each with a 3-row halo so that the mask (reach 2)
    // and the 3×3 blend neighbourhood inside the band are exact. Fixed band height → the
    // f64 reduction order does not depend on the thread count.
    const BAND: usize = 32;
    const HALO: usize = 3;
    let bands: Vec<f64> = (0..h.div_ceil(BAND))
        .into_par_iter()
        .map(|b| {
            let (y0, y1) = (b * BAND, ((b + 1) * BAND).min(h));
            let (a, e) = (y0.saturating_sub(HALO), (y1 + HALO).min(h));
            let sub_h = e - a;
            let labels: Vec<u32> = sp.pixel_to_color[a * w..e * w].iter().map(|&c| color_labels[c as usize]).collect();
            let mask = boundary_mask(w, sub_h, &labels);
            let label = |x: usize, y: usize| labels[y * w + x];
            let mut s = 0.0f64;
            for y in (y0 - a)..(y1 - a) {
                for x in 0..w {
                    let i = y * w + x;
                    let p = &table.colors[sp.pixel_to_color[a * w + i] as usize];
                    let own = labels[i];
                    let predicted =
                        if mask[i] { blend_prediction(p, own, x, y, w, sub_h, &label, palette) } else { palette[own as usize] };
                    s += f64::from(dist2(&predicted, p));
                }
            }
            s
        })
        .collect();
    bands.iter().sum()
}

/// Blend prediction for one pixel in palette mode, 8-neighbourhood.
#[allow(clippy::too_many_arguments)]
fn blend_prediction(
    p: &[f32; 4],
    own: u32,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    label: &dyn Fn(usize, usize) -> u32,
    palette: &[[f32; 4]],
) -> [f32; 4] {
    let mut other: Option<u32> = None;
    let mut distinct = 1;
    for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
        for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
            let l = label(nx, ny);
            if l == own || other == Some(l) {
                continue;
            }
            if other.is_none() {
                other = Some(l);
                distinct = 2;
            } else {
                distinct = 3;
            }
        }
    }
    let c0 = palette[own as usize];
    match (distinct, other) {
        (2, Some(o)) => {
            let c1 = palette[o as usize];
            let d = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
            let l2 = d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0;
            if l2 <= 0.0 {
                return c0;
            }
            let l2 = f64::from(l2);
            let dot = (p[3] - c0[3]) * d[3] + (p[2] - c0[2]) * d[2] + (p[1] - c0[1]) * d[1] + (p[0] - c0[0]) * d[0] + 0.0;
            let mut t = f64::from(dot) / l2;
            t += (1.0 - 2.0 * t) * (0.01 / (l2 + 0.02));
            let t = t.clamp(0.0, 1.0) as f32;
            [c0[0] + d[0] * t, c0[1] + d[1] * t, c0[2] + d[2] * t, c0[3] + d[3] * t]
        }
        _ => c0,
    }
}

/// Boundary mask (level ≥ 1) as a boolean image: level 2 = pixels of a 2×2 window whose
/// labels differ; level 1 = pixels sharing a 2×2 window with a level-2 pixel.
pub(crate) fn boundary_mask(w: usize, h: usize, labels: &[u32]) -> Vec<bool> {
    if w < 2 || h < 2 {
        return vec![false; w * h];
    }
    let (ww, wh) = (w - 1, h - 1);
    // Window (x, y) covers pixels x..=x+1, y..=y+1; a pixel is flagged if any window holding it is.
    let spread = |win: &[bool]| -> Vec<bool> {
        let mut out = vec![false; w * h];
        for y in 0..h {
            let (y0, y1) = (y.saturating_sub(1), y.min(wh - 1));
            for x in 0..w {
                let (x0, x1) = (x.saturating_sub(1), x.min(ww - 1));
                out[y * w + x] = (y0..=y1).any(|wy| (x0..=x1).any(|wx| win[wy * ww + wx]));
            }
        }
        out
    };
    let window_any = |f: &dyn Fn(usize) -> bool| -> Vec<bool> {
        let mut out = vec![false; ww * wh];
        for y in 0..wh {
            for x in 0..ww {
                let i = y * w + x;
                out[y * ww + x] = f(i) || f(i + 1) || f(i + w) || f(i + w + 1);
            }
        }
        out
    };
    let changed = {
        let mut out = vec![false; ww * wh];
        for y in 0..wh {
            for x in 0..ww {
                let i = y * w + x;
                let l = labels[i];
                out[y * ww + x] = l != labels[i + 1] || l != labels[i + w] || l != labels[i + w + 1];
            }
        }
        out
    };
    let level2 = spread(&changed);
    let touches2 = window_any(&|i| level2[i]);
    spread(&touches2)
}
