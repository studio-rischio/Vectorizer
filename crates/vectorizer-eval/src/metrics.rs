//! Raster-vs-raster fidelity metrics.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::raster::{RgbaImage, WHITE, composite_over};
use crate::svg_stats::hex_rgb;

/// Per-pixel RGB L2 above which a pixel counts as mismatched (0..441 scale).
pub const MISMATCH_THRESHOLD: f64 = 30.0;

/// Pixels with alpha below this get the "background" IoU label.
pub const COVERAGE_THRESHOLD: u8 = 128;

/// Dimension mismatch between the two rasters.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("raster sizes differ: {a:?} vs {b:?}")]
pub struct DimMismatch {
    pub a: [u32; 2],
    pub b: [u32; 2],
}

/// Palettes used to label pixels for the per-colour IoU.
#[derive(Clone, Copy, Debug)]
pub struct Palettes<'a> {
    /// Fill colours of the reference (raster `a`).
    pub reference: &'a [[u8; 3]],
    /// Fill colours of the candidate (raster `b`); use `reference` again for a PNG.
    pub candidate: &'a [[u8; 3]],
}

/// IoU of one reference colour's region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorIou {
    /// Reference fill, `#rrggbb` (`"none"` for the background entry).
    pub ref_color: String,
    /// The candidate fill mapped to `ref_color` that is nearest to it, if any maps.
    pub our_color: Option<String>,
    /// All candidate fills whose nearest reference fill is `ref_color`.
    pub mapped: Vec<String>,
    /// |A ∩ B| / |A ∪ B| over pixels with this label; `None` when the union is empty.
    pub iou: Option<f64>,
    /// Pixels of raster `a` with this label.
    pub ref_pixels: u64,
    /// Pixels of raster `b` with this label (after mapping).
    pub our_pixels: u64,
    /// `true` for the background label: pixels with alpha < [`COVERAGE_THRESHOLD`]
    /// (unpainted canvas of an SVG, transparent pixels of a PNG).
    #[serde(default)]
    pub background: bool,
}

/// Result of [`compare_rasters`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// `[width, height]`.
    pub dims: [u32; 2],
    /// Mean per-pixel RGB Euclidean distance (0..441.67), both rasters over white.
    pub mean_l2: f64,
    /// 99th percentile (nearest-rank) of the per-pixel distance.
    pub p99_l2: f64,
    pub max_l2: f64,
    /// Fraction of pixels with distance > [`MISMATCH_THRESHOLD`].
    pub mismatch_area: f64,
    /// One entry per reference fill colour in reference palette order, then one
    /// background entry. Empty when no palettes were supplied.
    pub per_color_iou: Vec<ColorIou>,
    /// Unweighted mean of the defined `per_color_iou[].iou` values (background included
    /// when its union is non-empty).
    pub mean_iou: Option<f64>,
}

fn d2(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3).map(|k| (a[k] as i32 - b[k] as i32).pow(2)).sum()
}

fn nearest(c: [u8; 3], pal: &[[u8; 3]]) -> usize {
    // Ties go to the earlier palette entry.
    (0..pal.len()).min_by_key(|&i| d2(c, pal[i])).unwrap_or(0)
}

/// Labels every pixel with the index of its nearest palette colour (RGB, cached), or
/// `pal.len()` (background) when its alpha is below [`COVERAGE_THRESHOLD`].
fn label(img: &RgbaImage, pal: &[[u8; 3]]) -> Vec<u16> {
    let mut cache: HashMap<[u8; 3], u16> = HashMap::new();
    img.pixels
        .iter()
        .map(|p| {
            if p[3] < COVERAGE_THRESHOLD {
                return pal.len() as u16;
            }
            let c = [p[0], p[1], p[2]];
            *cache.entry(c).or_insert_with(|| nearest(c, pal) as u16)
        })
        .collect()
}

/// Compares two straight-alpha rasters of equal size.
///
/// Distances are RGB L2 after compositing both onto opaque white (a no-op for opaque
/// inputs). With `palettes`, each covered pixel of `a` is labelled with its nearest
/// reference fill and each covered pixel of `b` with its nearest candidate fill, which is
/// then mapped to that fill's nearest reference fill; pixels with alpha <
/// [`COVERAGE_THRESHOLD`] get the background label. IoU is computed per label.
pub fn compare_rasters(
    a: &RgbaImage,
    b: &RgbaImage,
    palettes: Option<Palettes<'_>>,
) -> Result<Metrics, DimMismatch> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err(DimMismatch {
            a: [a.width, a.height],
            b: [b.width, b.height],
        });
    }
    let n = a.pixels.len();
    let (ac, bc) = (composite_over(a, WHITE), composite_over(b, WHITE));
    let mut dist: Vec<f32> = ac
        .pixels
        .iter()
        .zip(&bc.pixels)
        .map(|(p, q)| (d2([p[0], p[1], p[2]], [q[0], q[1], q[2]]) as f32).sqrt())
        .collect();
    let (mean_l2, mismatch_area, max_l2) = if n == 0 {
        (0.0, 0.0, 0.0)
    } else {
        let sum: f64 = dist.iter().map(|&d| d as f64).sum();
        let mism = dist
            .iter()
            .filter(|&&d| d as f64 > MISMATCH_THRESHOLD)
            .count();
        let max = dist.iter().copied().fold(0.0f32, f32::max) as f64;
        (sum / n as f64, mism as f64 / n as f64, max)
    };
    let p99_l2 = if n == 0 {
        0.0
    } else {
        let k = ((0.99 * n as f64).ceil() as usize).clamp(1, n) - 1;
        *dist.select_nth_unstable_by(k, f32::total_cmp).1 as f64
    };

    let per_color_iou = palettes.map(|p| color_iou(a, b, p)).unwrap_or_default();
    let defined: Vec<f64> = per_color_iou.iter().filter_map(|c| c.iou).collect();
    let mean_iou =
        (!defined.is_empty()).then(|| defined.iter().sum::<f64>() / defined.len() as f64);

    Ok(Metrics {
        dims: [a.width, a.height],
        mean_l2,
        p99_l2,
        max_l2,
        mismatch_area,
        per_color_iou,
        mean_iou,
    })
}

fn color_iou(a: &RgbaImage, b: &RgbaImage, p: Palettes<'_>) -> Vec<ColorIou> {
    let (rp, cp) = (p.reference, p.candidate);
    if rp.is_empty() || cp.is_empty() {
        return Vec::new();
    }
    let bg = rp.len();
    // Candidate label -> reference label; background maps to background.
    let mut map: Vec<u16> = cp.iter().map(|&c| nearest(c, rp) as u16).collect();
    map.push(bg as u16);
    let la = label(a, rp);
    let lb = label(b, cp);
    let k = bg + 1;
    let (mut inter, mut ca, mut cb) = (vec![0u64; k], vec![0u64; k], vec![0u64; k]);
    for (&x, &y) in la.iter().zip(&lb) {
        let y = map[y as usize];
        ca[x as usize] += 1;
        cb[y as usize] += 1;
        if x == y {
            inter[x as usize] += 1;
        }
    }
    (0..k)
        .map(|r| {
            let union = ca[r] + cb[r] - inter[r];
            let iou = (union > 0).then(|| inter[r] as f64 / union as f64);
            if r == bg {
                return ColorIou {
                    ref_color: "none".to_owned(),
                    our_color: Some("none".to_owned()),
                    mapped: vec!["none".to_owned()],
                    iou,
                    ref_pixels: ca[r],
                    our_pixels: cb[r],
                    background: true,
                };
            }
            let mapped: Vec<usize> = (0..cp.len()).filter(|&i| map[i] as usize == r).collect();
            let our = mapped.iter().copied().min_by_key(|&i| d2(cp[i], rp[r]));
            ColorIou {
                ref_color: hex_rgb(rp[r]),
                our_color: our.map(|i| hex_rgb(cp[i])),
                mapped: mapped.iter().map(|&i| hex_rgb(cp[i])).collect(),
                iou,
                ref_pixels: ca[r],
                our_pixels: cb[r],
                background: false,
            }
        })
        .collect()
}
