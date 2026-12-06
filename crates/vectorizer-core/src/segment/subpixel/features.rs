//! The 42 per-segment features of the shadow classifiers.
//!
//! Index ↔ name: see the constants below. The definitions are fixed by the trained trees:
//! `curve_srs` accumulates the curvature itself (not its square root), `gray_level` weights
//! channels (0, 1, 2) by (0.11, 0.59, 0.30), `color_gradient_match` (40) is never written, and
//! feature 41 is the residual of the pixels off the segment's principal colour line. Features
//! 33..=38 are filled later by the flagged-segment dissolve step.

use std::collections::BTreeSet;

use super::super::pixel_map::boundary_mask_update8;
use super::weights::color_f;
use super::segmentation::SubPixelSegmentation;
use crate::classify::signal_image;
use crate::types::RgbaImage;

/// Number of features per segment.
pub const NUM_FEATURES: usize = 42;
/// One feature vector, in the order the classify trees index it.
pub type FeatureVector = [f64; NUM_FEATURES];

pub const GRADIENT_SSQ: usize = 0;
pub const CURVE_SSQ: usize = 1;
pub const GRADIENT_RSS: usize = 2;
pub const CURVE_RSS: usize = 3;
pub const GRADIENT_RMS: usize = 4;
pub const CURVE_RMS: usize = 5;
pub const GRADIENT_SRS: usize = 6;
pub const CURVE_SRS: usize = 7;
pub const NUM_PIXELS: usize = 8;
pub const NUM_INTERIOR_PIXELS: usize = 9;
pub const NUM_CORE_PIXELS: usize = 10;
pub const NUM_NEIGHBORS: usize = 11;
pub const NUM_EMPTY_NEIGHBORS: usize = 12;
pub const NUM_BIG5_NEIGHBORS: usize = 13;
pub const NUM_BIG10_NEIGHBORS: usize = 14;
pub const NUM_BIG15_NEIGHBORS: usize = 15;
pub const NUM_BIG_INTERIOR5_NEIGHBORS: usize = 16;
pub const NUM_BIG_INTERIOR10_NEIGHBORS: usize = 17;
pub const NUM_BIG_INTERIOR15_NEIGHBORS: usize = 18;
pub const NUM_LIGHTER_NEIGHBORS: usize = 19;
pub const NUM_DARKER_NEIGHBORS: usize = 20;
pub const GRAY_LEVEL: usize = 21;
pub const VARIANCE: usize = 22;
pub const INTERIOR_TO_BOUNDARY_RATIO: usize = 23;
pub const HEIGHT_TO_WIDTH_SPAN: usize = 24;
pub const GRADIENT_SSQ_PER_PIXEL: usize = 25;
pub const CURVE_SSQ_PER_PIXEL: usize = 26;
pub const GRADIENT_RSS_PER_PIXEL: usize = 27;
pub const CURVE_RSS_PER_PIXEL: usize = 28;
pub const GRADIENT_RMS_PER_PIXEL: usize = 29;
pub const CURVE_RMS_PER_PIXEL: usize = 30;
pub const GRADIENT_SRS_PER_PIXEL: usize = 31;
pub const CURVE_SRS_PER_PIXEL: usize = 32;
pub const BEFORE_COST: usize = 33;
pub const AFTER_COST: usize = 34;
pub const BEFORE_MEAN_COST: usize = 35;
pub const AFTER_MEAN_COST: usize = 36;
pub const DELTA_COST: usize = 37;
pub const DELTA_MEAN_COST: usize = 38;
pub const DISTANCE_TO_CLOSEST_BIG_COLOR: usize = 39;
pub const COLOR_GRADIENT_MATCH: usize = 40;
/// Unnamed in the CSV header: Σ over pixels of the squared residual off the colour line.
pub const COLOR_LINE_RESIDUAL: usize = 41;

/// `gray(c) = 0.11·c0 + 0.59·c1 + 0.30·c2` (weights per stored channel index).
#[inline]
fn gray(c: [f32; 4]) -> f64 {
    f64::from(c[0]) * 0.11 + f64::from(c[1]) * 0.59 + f64::from(c[2]) * 0.3
}

/// Power iteration on a 4×4 matrix: start at (1,1,1,1); each round
/// normalise `y = M v` into `v`, recompute `y = M v` and the Rayleigh value `y·v`; stop when it
/// changes by less than the tolerance. Returns the (unit) dominant eigenvector.
fn power_method(m: &[[f64; 4]; 4], iterations: usize, tol: f64) -> [f64; 4] {
    let mul = |v: &[f64; 4]| -> [f64; 4] {
        let mut y = [0.0; 4];
        for (r, yr) in y.iter_mut().enumerate() {
            // y_r = Σ_c M[c][r] v_c (M is symmetric anyway).
            *yr = (0..4).map(|c| m[c][r] * v[c]).sum();
        }
        y
    };
    let mut v = [1.0; 4];
    let mut eig = 0.0;
    let mut y = mul(&v);
    for _ in 0..iterations {
        let norm = y.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 0.0 {
            y = y.map(|a| a / norm);
        }
        v = y;
        y = mul(&v);
        let ray: f64 = (0..4).map(|i| y[i] * v[i]).sum();
        if (eig - ray).abs() < tol {
            break;
        }
        eig = ray;
    }
    v
}

/// Compute all feature vectors. Drops every palette index, rebuilds with 8-neighbourhoods and
/// returns one feature vector per segment id (`0..=max_id`). `img` is the segmented image.
#[allow(clippy::needless_range_loop)]
pub fn update_all_feature_vectors(sp: &mut SubPixelSegmentation, img: &RgbaImage) -> Vec<FeatureVector> {
    sp.reset_palette_indices();
    sp.rebuild(false, false);
    let n = sp.num_ids();
    let (w, h) = (sp.width(), sp.height());
    let signal = signal_image(img);
    let mask = boundary_mask_update8(&sp.px.map, 2);
    let labels = &sp.px.map.labels;
    let image = sp.px.image;
    let mut f = vec![[0f64; NUM_FEATURES]; n];
    let mut scatter = vec![[[0f64; 4]; 4]; n];

    // Pass 1: signal sums, core pixels and the colour scatter matrices.
    for k in 0..w * h {
        let s = labels[k] as usize;
        let (g, cv) = (signal.grad_energy[k], signal.blur_laplacian[k]);
        let v = &mut f[s];
        v[GRADIENT_SSQ] += f64::from(g);
        v[CURVE_SSQ] += f64::from(cv);
        v[GRADIENT_SRS] += f64::from(g.sqrt());
        v[CURVE_SRS] += f64::from(cv); // the curvature sum is taken without a square root
        if mask[k] == 0 {
            v[NUM_CORE_PIXELS] += 1.0;
        }
        let c = color_f(image[k]).map(f64::from);
        let m = &mut scatter[s];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, e) in row.iter_mut().enumerate() {
                *e += c[i] * c[j];
            }
        }
    }

    // Covariance M/n − μμᵀ and its dominant eigenvector per segment.
    let mut means = vec![[0f64; 4]; n];
    let mut axes = vec![[0f64; 4]; n];
    for s in 0..n {
        f[s][COLOR_LINE_RESIDUAL] = 0.0;
        let seg = &sp.subs[s];
        let cnt = f64::from(seg.num_pixels);
        let mu = seg.sum.map(|v| v / cnt);
        let mut m = scatter[s];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, e) in row.iter_mut().enumerate() {
                *e = *e / cnt - mu[i] * mu[j];
            }
        }
        means[s] = mu;
        axes[s] = power_method(&m, 10, 1e-6);
    }

    // Pass 2: residual of each pixel off its segment's colour line.
    for k in 0..w * h {
        let s = labels[k] as usize;
        let c = color_f(image[k]).map(f64::from);
        let (mu, e) = (&means[s], &axes[s]);
        let t: f64 = (0..4).map(|i| (c[i] - mu[i]) * e[i]).sum();
        let r2: f64 = (0..4).map(|i| (c[i] - (e[i] * t + mu[i])).powi(2)).sum();
        f[s][COLOR_LINE_RESIDUAL] += r2;
    }

    // Per-segment features. The "big" colours of feature 39 are precomputed once.
    let big: Vec<[f32; 4]> = sp.subs[..n].iter().filter(|t| t.num_interior > 10).map(|t| t.color).collect();
    for s in 0..n {
        let seg = &sp.subs[s];
        let v = &mut f[s];
        let cnt = f64::from(seg.num_pixels);
        v[GRADIENT_RSS] = v[GRADIENT_SSQ].sqrt();
        v[CURVE_RSS] = v[CURVE_SSQ].sqrt();
        v[GRADIENT_RMS] = (v[GRADIENT_SSQ] / cnt).sqrt();
        v[CURVE_RMS] = (v[CURVE_SSQ] / cnt).sqrt();
        v[NUM_PIXELS] = cnt;
        v[NUM_INTERIOR_PIXELS] = f64::from(seg.num_interior);
        v[GRADIENT_SSQ_PER_PIXEL] = v[GRADIENT_SSQ] / cnt;
        v[CURVE_SSQ_PER_PIXEL] = v[CURVE_SSQ] / cnt;
        v[GRADIENT_RSS_PER_PIXEL] = v[GRADIENT_SSQ].sqrt() / cnt;
        v[CURVE_RSS_PER_PIXEL] = v[CURVE_SSQ].sqrt() / cnt;
        v[GRADIENT_RMS_PER_PIXEL] = (v[GRADIENT_SSQ] / cnt).sqrt() / cnt;
        v[CURVE_RMS_PER_PIXEL] = (v[CURVE_SSQ] / cnt).sqrt() / cnt;
        v[GRADIENT_SRS_PER_PIXEL] = v[GRADIENT_SRS] / cnt;
        v[CURVE_SRS_PER_PIXEL] = v[CURVE_SRS] / cnt;
        // Includes t == s when s itself is big (then the distance is 0).
        v[DISTANCE_TO_CLOSEST_BIG_COLOR] = big
            .iter()
            .map(|b| {
                let d = [b[0] - seg.color[0], b[1] - seg.color[1], b[2] - seg.color[2], b[3] - seg.color[3]];
                f64::from(d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0)
            })
            .fold(1e100, f64::min);
        let own_gray = gray(sp.color_ref(s as i32));
        v[GRAY_LEVEL] = own_gray;
        v[VARIANCE] = (0..4).map(|c| seg.sum_sq[c] / cnt - (seg.sum[c] / cnt).powi(2)).sum();
        v[INTERIOR_TO_BOUNDARY_RATIO] = f64::from(seg.num_interior) / seg.zone.len() as f64;
        // Raw ids over the zone (own id included) and the zone's bounding box; the box starts
        // at max = 0, min = (w, h).
        let mut nbrs = BTreeSet::new();
        let (mut max_x, mut min_x, mut max_y, mut min_y) = (0i64, w as i64, 0i64, h as i64);
        for &q in &seg.zone {
            nbrs.insert(labels[q as usize]);
            let (x, y) = ((q as usize % w) as i64, (q as usize / w) as i64);
            max_x = max_x.max(x);
            min_x = min_x.min(x);
            max_y = max_y.max(y);
            min_y = min_y.min(y);
        }
        v[HEIGHT_TO_WIDTH_SPAN] = (max_x - min_x) as f64 / (max_y - min_y) as f64;
        v[NUM_NEIGHBORS] = nbrs.len() as f64 - 1.0;
        for &t in nbrs.iter().filter(|&&t| t != s as i32) {
            let ts = &sp.subs[t as usize];
            let ni = ts.num_interior;
            if ni == 0 {
                v[NUM_EMPTY_NEIGHBORS] += 1.0;
            } else if ni > 4 {
                v[NUM_BIG_INTERIOR5_NEIGHBORS] += 1.0;
                if ni > 9 {
                    v[NUM_BIG_INTERIOR10_NEIGHBORS] += 1.0;
                    if ni > 14 {
                        v[NUM_BIG_INTERIOR15_NEIGHBORS] += 1.0;
                    }
                }
            }
            let np = ts.num_pixels;
            if np > 4 {
                v[NUM_BIG5_NEIGHBORS] += 1.0;
                if np > 9 {
                    v[NUM_BIG10_NEIGHBORS] += 1.0;
                    if np > 14 {
                        v[NUM_BIG15_NEIGHBORS] += 1.0;
                    }
                }
            }
            if gray(sp.color_ref(t)) <= own_gray {
                v[NUM_DARKER_NEIGHBORS] += 1.0;
            } else {
                v[NUM_LIGHTER_NEIGHBORS] += 1.0;
            }
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_method_finds_the_dominant_axis() {
        // Covariance of points spread along (1, 1, 0, 0).
        let m = [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.01, 0.0], [0.0, 0.0, 0.0, 0.0]];
        let e = power_method(&m, 10, 1e-6);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((e[0] - s).abs() < 1e-6 && (e[1] - s).abs() < 1e-6 && e[2].abs() < 1e-3, "{e:?}");
        // Zero matrix: M v = 0 on the first round, so the zero vector comes back (as in sla).
        let z = power_method(&[[0.0; 4]; 4], 10, 1e-6);
        assert_eq!(z, [0.0; 4]);
    }
}
