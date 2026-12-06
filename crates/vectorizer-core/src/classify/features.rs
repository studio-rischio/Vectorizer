//! Feature vectors of the classifiers.
//!
//! * [`image_features`] — the 20-vector of image-type features.
//! * [`palette_features`] — the 62-vector of palette-mode features.
//!
//! Two deliberate peculiarities of the arithmetic are part of what the
//! trees were trained on and must be kept:
//!
//! * the nearest-peak search for the f14..f16 clusters compares the pixel in `[0, 1]` units with
//!   the peak colour in raw byte units (`p/255 − peak_byte`), so in practice it picks the peak
//!   with the smallest byte norm;
//! * the f14..f16 deviation is the *signed* sum of the four channel differences, squared.
//!
//! Edge weights come from the palette module's edge-weight computation
//! ([`crate::palette::compute_edge_weights`]) and the colour histogram is the palette
//! module's [`crate::palette::ColorHistogram`] (zeroing and total weight live there too).

use std::collections::HashSet;

use rayon::prelude::*;

use crate::palette::{EdgeWeights, PaletteAnalysis, Peak, compute_edge_weights, pack_rgba};
use crate::params::EngineParams;
use crate::preprocess::gaussian5x5;
use crate::segment::pixel_map::{PixelMap, boundary_mask_update8};
use crate::types::{Rgba8, RgbaImage, Segmentation};
use crate::{Error, Result};

/// Byte → float factor (`0.003921569f`).
const INV255: f32 = 0.003921569;

#[inline]
fn to_f32(c: Rgba8) -> [f32; 4] {
    [c[0] as f32 * INV255, c[1] as f32 * INV255, c[2] as f32 * INV255, c[3] as f32 * INV255]
}

#[inline]
fn dist2(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]
}

/// Reflected neighbour indices `(minus, plus)` along one axis (`x > 0 ? x−1 : x+1`,
/// `x < n−1 ? x+1 : x−1`); a dimension of 1 reflects onto itself.
#[inline]
fn reflect(x: usize, n: usize) -> (usize, usize) {
    let m = if x > 0 { x - 1 } else { (x + 1).min(n - 1) };
    let p = if x + 1 < n { x + 1 } else { x.saturating_sub(1) };
    (m, p)
}

// ---------------------------------------------------------------- SignalImage

/// Signal arrays, row-major, `f32`.
#[derive(Clone, Debug, PartialEq)]
pub struct SignalImage {
    /// `|p − p(x±1)|² + |p − p(y±1)|²` summed over the 4 reflected neighbours (max 16).
    pub grad_energy: Vec<f32>,
    /// `|b − mean of the 4 reflected neighbours of b|²` on the 5×5-Gaussian-blurred image (max 4).
    pub blur_laplacian: Vec<f32>,
}

/// Gradient energy of `img` and Laplacian energy of its
/// blur ([`gaussian5x5`]). The vertical neighbour rule is the horizontal one
/// by symmetry.
pub fn signal_image(img: &RgbaImage) -> SignalImage {
    let (w, h) = (img.width as usize, img.height as usize);
    let blurred = gaussian5x5(img);
    let mut grad_energy = vec![0f32; w * h];
    let mut blur_laplacian = vec![0f32; w * h];
    let px = |x: usize, y: usize| to_f32(img.pixels[y * w + x]);
    let bx = |x: usize, y: usize| to_f32(blurred.pixels[y * w + x]);
    if w == 0 {
        return SignalImage { grad_energy, blur_laplacian };
    }
    // Every output pixel depends only on the inputs: rows run in parallel, results identical.
    grad_energy.par_chunks_mut(w).zip(blur_laplacian.par_chunks_mut(w)).enumerate().for_each(|(y, (g_row, l_row))| {
        let (ym, yp) = reflect(y, h);
        for x in 0..w {
            let (xm, xp) = reflect(x, w);
            let p = px(x, y);
            g_row[x] = dist2(&p, &px(xp, y)) + dist2(&p, &px(xm, y)) + dist2(&p, &px(x, yp)) + dist2(&p, &px(x, ym));
            let b = bx(x, y);
            let n = [bx(xp, y), bx(xm, y), bx(x, yp), bx(x, ym)];
            let mut m = [0f32; 4];
            for (c, mc) in m.iter_mut().enumerate() {
                *mc = 0.25 * (n[0][c] + n[1][c] + n[2][c] + n[3][c]);
            }
            l_row[x] = dist2(&b, &m);
        }
    });
    SignalImage { grad_energy, blur_laplacian }
}

// ---------------------------------------------------------------- ColorHistogram

/// The palette finder's histogram, shared: `add`, `total`, `zero_out`, `find_peaks`.
pub use crate::palette::ColorHistogram;

// ---------------------------------------------------------------- edge profile

/// Strong-edge test with threshold 0.1:
/// six pixels `x−2..x+3` (or `y−2..y+3`), luma `0.11·c0 + 0.59·c1 + 0.30·c2` in storage order,
/// five first differences made positive at the centre, tails clipped to monotone, then the
/// whole profile divided by its sum. Strong = the central step is the maximum and its *raw*
/// value is `> 0.1`. Returns the normalised profile when strong.
fn strong_edge_profile(img: &RgbaImage, x: usize, y: usize, horizontal: bool) -> Option<[f32; 5]> {
    let w = img.width as usize;
    let luma = |k: usize| {
        let (px, py) = if horizontal { (x + k - 2, y) } else { (x, y + k - 2) };
        let p = to_f32(img.pixels[py * w + px]);
        p[0] * 0.11 + p[1] * 0.59 + p[2] * 0.3
    };
    let l: [f32; 6] = std::array::from_fn(luma);
    let mut d: [f32; 5] = std::array::from_fn(|k| l[k + 1] - l[k]);
    if d[2] < 0.0 {
        d = d.map(|v| -v);
    }
    if d[3] < 0.0 {
        d[3] = 0.0;
        d[4] = 0.0;
    } else if d[4] < 0.0 {
        d[4] = 0.0;
    }
    if d[1] < 0.0 {
        d[1] = 0.0;
        d[0] = 0.0;
    } else if d[0] < 0.0 {
        d[0] = 0.0;
    }
    // Left-to-right max chain: m = max(max(max(max(d0, d1), d2), d3), d4).
    let m = d.iter().skip(1).fold(d[0], |m, &v| if v <= m { m } else { v });
    let sum = 0.0 + d[0] + d[1] + d[2] + d[3] + d[4];
    let strong = m == d[2] && 0.1 < d[2];
    strong.then(|| d.map(|v| v / sum))
}

/// Mean normalised step profile over all strong horizontal and
/// vertical edges at pixels `x ∈ [2, W−4]`, `y ∈ [2, H−4]`; zero when none (or W, H < 6).
pub fn edge_profile(img: &RgbaImage) -> [f32; 5] {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut acc = [0f32; 5];
    let mut count = 0u32;
    if w < 6 || h < 6 {
        return acc;
    }
    // The profiles are found per row in parallel; the f32 sums are then taken serially in
    // (y, x, horizontal-then-vertical) order, so the result is unchanged.
    let rows: Vec<Vec<[f32; 5]>> = (2..=h - 4)
        .into_par_iter()
        .map(|y| {
            (2..=w - 4)
                .flat_map(|x| [true, false].map(|horizontal| strong_edge_profile(img, x, y, horizontal)))
                .flatten()
                .collect()
        })
        .collect();
    for p in rows.iter().flatten() {
        for (a, v) in acc.iter_mut().zip(p) {
            *a += v;
        }
        count += 1;
    }
    if count != 0 {
        let c = count as f32;
        acc = acc.map(|v| v / c);
    }
    acc
}

// ---------------------------------------------------------------- 20-vector

/// The 20-vector plus the intermediate quantities worth reporting.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageFeatures {
    /// `f[0..20]` in feature order.
    pub f: [f32; 20],
    /// Number of peaks of the edge-weighted 16-bin histogram (before the "no peak" fallback).
    pub num_peaks: usize,
}

/// The 20 image-type features of
/// `img` (the full-resolution working image the trial segmentation ran on) and `trial` (its
/// `classify` segmentation). `params` supplies the edge weights (42 / 0.0032 in
/// `classify`).
///
/// Index map: f0/f1 RMS of gradient / blur-Laplacian energy; f2..f4 edge profile; f5..f8
/// residual vs. trial-segment means (boundary share, all, boundary, interior); f9 N; f10 S;
/// f11 S/N; f12 S/√N; f13 distinct colours; f14..f16 edge-weighted kurtosis, 2nd and 4th
/// moment of the deviation from the nearest-peak cluster mean; f17..f19 histogram mass left
/// after zeroing peak bins / peak neighbourhoods / peak-to-peak lines.
pub fn image_features(img: &RgbaImage, trial: &Segmentation, params: &EngineParams) -> Result<ImageFeatures> {
    image_features_with_edges(img, trial, &compute_edge_weights(img, params))
}

/// [`image_features`] with a precomputed edge buffer of `img`. The classification run builds
/// it once and hands the same buffer to the palette finder afterwards.
pub fn image_features_with_edges(img: &RgbaImage, trial: &Segmentation, edges: &EdgeWeights) -> Result<ImageFeatures> {
    let (w, h) = (img.width as usize, img.height as usize);
    let n = w * h;
    if n == 0 || img.pixels.len() != n {
        return Err(Error::InvalidParameter("classify: empty image or pixel buffer does not match dimensions".into()));
    }
    if trial.labels.width as usize != w || trial.labels.height as usize != h {
        return Err(Error::InvalidParameter("classify: trial segmentation size differs from the image".into()));
    }

    let signal = signal_image(img);
    let mut map = PixelMap::new(w, h);
    map.labels.clone_from(&trial.labels.labels);
    let mask = boundary_mask_update8(&map, 2);
    if edges.width != img.width || edges.height != img.height || edges.edges.len() != n {
        return Err(Error::InvalidParameter("classify: edge buffer size differs from the image".into()));
    }
    let weight = |k: usize| edges.weight(k);

    // Edge-weighted 16-bin histogram, peaks, and the three "mass off the peaks" ratios.
    let mut hist = ColorHistogram::new(16);
    for (k, &p) in img.pixels.iter().enumerate() {
        hist.add(p, weight(k));
    }
    let mut peaks = hist.find_peaks(true);
    let num_peaks = peaks.len();
    let total0 = hist.total();
    for p in &peaks {
        hist.zero_out(p.color, false);
    }
    let total1 = hist.total();
    let saved = hist.clone();
    for p in &peaks {
        hist.zero_out(p.color, true);
    }
    let total2 = hist.total();
    hist = saved;
    for i in 0..peaks.len() {
        let a = to_f32(peaks[i].color);
        for pj in &peaks[i + 1..] {
            let b = to_f32(pj.color);
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]];
            let steps = ((d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0).sqrt() * 16.0) as i32;
            if steps > -3 {
                let steps = steps + 2;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let c: Rgba8 = std::array::from_fn(|c| ((d[c] * t + a[c]) * 255.0 + 0.5) as i32 as u8);
                    hist.zero_out(c, false);
                }
            }
        }
    }
    let total3 = hist.total();
    if peaks.is_empty() {
        peaks.push(Peak { color: [0; 4], weight: n as f64 });
    }
    let k_clusters = peaks.len().min(12);
    let peak_bytes: Vec<[f32; 4]> = peaks[..k_clusters].iter().map(|p| p.color.map(f32::from)).collect();

    // Pass 1: nearest peak (compares a [0,1] pixel with a raw byte peak, see the module doc), weighted cluster sums,
    // RMS accumulators, residual vs. the trial-segment mean, distinct colours.
    let mut cluster = vec![0u8; n];
    let mut acc_color = vec![[0f32; 4]; k_clusters];
    let mut acc_w = vec![0f32; k_clusters];
    let (mut sum_a2, mut sum_b2) = (0f32, 0f32);
    let (mut res_int, mut res_bnd, mut res_all) = (0f32, 0f32, 0f32);
    let (mut cnt_int, mut cnt_bnd) = (0u32, 0u32);
    let mut sum_w = 0f32;
    let mut distinct: HashSet<u32> = HashSet::new();
    let peak_dist = |p: &[f32; 4], q: &[f32; 4]| {
        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2], p[3] - q[3]];
        d[0] * d[0] + 0.0 + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]
    };
    for k in 0..n {
        let p = to_f32(img.pixels[k]);
        let mut best = 0usize;
        if k_clusters > 1 {
            let mut best_d = f64::from(peak_dist(&p, &peak_bytes[0]));
            for (j, q) in peak_bytes.iter().enumerate().skip(1) {
                let dj = f64::from(peak_dist(&p, q));
                if best_d > dj {
                    best = j;
                }
                best_d = best_d.min(dj);
            }
        }
        cluster[k] = best as u8;
        let wf = weight(k) as f32;
        for c in 0..4 {
            acc_color[best][c] += p[c] * wf;
        }
        acc_w[best] += wf;
        let a = signal.grad_energy[k];
        sum_a2 += a * a;
        let b = signal.blur_laplacian[k];
        sum_b2 += b * b;

        let label = trial.labels.labels[k];
        let mean = usize::try_from(label)
            .ok()
            .and_then(|l| trial.segments.get(l))
            .filter(|s| s.num_pixels > 0)
            .map(|s| {
                let cnt = s.num_pixels as f32;
                s.color_sum.map(|v| v as f32 / cnt)
            })
            .unwrap_or([0.0; 4]);
        let r = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2], p[3] - mean[3]];
        let resid = r[3] * r[3] + r[2] * r[2] + r[1] * r[1] + r[0] * r[0] + 0.0;
        if mask[k] == 0 {
            res_int += resid;
            cnt_int += 1;
        } else {
            res_bnd += resid;
            cnt_bnd += 1;
        }
        distinct.insert(pack_rgba(img.pixels[k]));
        sum_w += wf;
        res_all += resid;
    }
    let means: Vec<[f32; 4]> = acc_color.iter().zip(&acc_w).map(|(c, &wsum)| c.map(|v| v / wsum)).collect();

    // Pass 2: edge-weighted moments of the signed channel-sum deviation from the cluster mean.
    let (mut m2, mut m4) = (1e-6f32, 0f32);
    for k in 0..n {
        let p = to_f32(img.pixels[k]);
        let wf = weight(k) as f32;
        let m = &means[cluster[k] as usize];
        let d = (p[0] - m[0]) + 0.0 + (p[1] - m[1]) + (p[2] - m[2]) + (p[3] - m[3]);
        let e = d * d;
        m2 += wf * e;
        m4 += wf * (e * e);
    }

    if cnt_int != 0 {
        res_int /= cnt_int as f32;
    }
    if cnt_bnd != 0 {
        res_bnd /= cnt_bnd as f32;
    }
    if cnt_int + cnt_bnd != 0 {
        res_all /= (cnt_int + cnt_bnd) as f32;
    }
    let nf = n as f32;
    let segments = (trial.labels.max_label() + 1) as f32;
    let prof = edge_profile(img);
    let f15 = m2 / sum_w;
    let f16 = m4 / sum_w;

    let mut f = [0f32; 20];
    f[0] = (sum_a2 / nf).sqrt();
    f[1] = (sum_b2 / nf).sqrt();
    f[2] = (prof[0] + prof[4]) * 0.5;
    f[3] = (prof[1] + prof[3]) * 0.5;
    f[4] = prof[2];
    f[5] = if 0.0 < res_int + res_bnd { res_bnd / (res_int + res_bnd) } else { 0.0 };
    f[6] = res_all;
    f[7] = res_bnd;
    f[8] = res_int;
    f[9] = nf;
    f[10] = segments;
    f[11] = segments / nf;
    f[12] = segments / nf.sqrt();
    f[13] = distinct.len() as f32;
    f[14] = f16 / (f15 * f15) + -3.0;
    f[15] = f15;
    f[16] = f16;
    f[17] = (total1 / total0) as f32;
    f[18] = (total2 / total0) as f32;
    f[19] = (total3 / total0) as f32;
    Ok(ImageFeatures { f, num_peaks })
}

// ---------------------------------------------------------------- 62-vector

/// The 62-feature vector from the palette
/// finder's output. Requires results for every k = 2..=12.
pub fn palette_features(a: &PaletteAnalysis) -> Result<[f64; 62]> {
    let mut d = [0f64; 13];
    let mut s = [0f64; 13];
    let mut min_w = [0f64; 13];
    for k in 2..=12 {
        let r = a.for_k(k).ok_or_else(|| Error::InvalidParameter(format!("classify: palette analysis lacks k = {k}")))?;
        d[k] = r.candidate.distortion;
        s[k] = r.candidate.score;
        min_w[k] = r.weights.iter().copied().reduce(f64::min).unwrap_or(0.0);
    }
    // 13 slots, 0 and 1 are (1e6, -1) dummies; sorted ascending by (value, k).
    let sorted = |v: &[f64; 13]| {
        let mut slots: Vec<(f64, i32)> = (0..13).map(|k| if k < 2 { (1e6, -1) } else { (v[k], k as i32) }).collect();
        slots.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        slots
    };
    let ss = sorted(&s);
    let ds = sorted(&d);
    let rank = |slots: &[(f64, i32)], k: usize| slots.iter().position(|&(_, j)| j == k as i32).unwrap_or(0) as f64;
    let d_min = (2..=12).map(|k| d[k]).fold(f64::INFINITY, f64::min);
    let d_max = (2..=12).map(|k| d[k]).fold(f64::NEG_INFINITY, f64::max);

    let mut f = [0f64; 62];
    f[0] = a.num_distinct_colors as f64;
    f[1] = a.num_pixels as f64;
    for i in 0..4 {
        f[2 + i] = f64::from(ss[i].1);
        f[6 + i] = f64::from(ds[i].1);
        f[10 + i] = ds[i].0;
    }
    for k in 2..=12 {
        f[14 + k - 2] = rank(&ss, k);
        f[25 + k - 2] = rank(&ds, k);
        f[38 + k - 2] = (d[k] - d_min) / (d_max - d_min);
        f[51 + k - 2] = min_w[k];
    }
    f[36] = a.peaks.len() as f64;
    f[37] = a.peaks.iter().map(|p| p.weight).reduce(f64::min).unwrap_or(0.0);
    f[49] = d_min;
    f[50] = d_max;
    Ok(f)
}
