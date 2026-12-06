//! Distinct-colour table and the edge weights.

use rayon::prelude::*;

use super::{dist2, to_f32};
use crate::params::EngineParams;
use crate::types::{Rgba8, RgbaImage};

/// Chunk length for order-preserving parallel reductions (independent of the thread count).
pub(crate) const CHUNK: usize = 4096;

/// An edge-magnitude byte per pixel plus the scale/floor that turn it into a weight.
///
/// Normally computed from the same image the palette finder runs on ([`compute_edge_weights`]).
/// The classification run instead computes the edge buffer on the full-resolution picture and
/// runs the palette finder on the downsampled one, so the buffer may be larger than the palette
/// input; see
/// [`find_palettes_detailed_with_weights`](super::find_palettes_detailed_with_weights)
/// for the exact indexing.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeWeights {
    pub width: u32,
    pub height: u32,
    /// `(u8)(int) clamp(sqrt(Σ|Δrgba|²)·255/√12, 0, 255)`, row-major.
    pub edges: Vec<u8>,
    /// Edge weight scale (preset 42).
    pub scale: f64,
    /// Edge weight floor (preset 0.0032).
    pub floor: f64,
}

impl EdgeWeights {
    /// Weight of the `i`-th entry of the buffer (linear index).
    #[inline]
    pub fn weight(&self, i: usize) -> f64 {
        edge_weight(self.edges[i], self.scale, self.floor)
    }
    /// Weight at `(x, y)`: index `y · self.width + x` (the buffer's own width).
    #[inline]
    pub fn weight_at(&self, x: usize, y: usize) -> f64 {
        debug_assert!(x < self.width as usize && y < self.height as usize);
        self.weight(y * self.width as usize + x)
    }
    /// Edge intensity `edge / 255` (linear index).
    #[inline]
    pub fn intensity(&self, i: usize) -> f64 {
        self.edges[i] as f64 / 255.0
    }
    /// All weights in buffer order (convenience for other stages).
    pub fn weights(&self) -> Vec<f64> {
        (0..self.edges.len()).map(|i| self.weight(i)).collect()
    }
}

/// Edge buffer of `img` with `params.edge_weight_scale` / `edge_weight_floor`.
pub fn compute_edge_weights(img: &RgbaImage, params: &EngineParams) -> EdgeWeights {
    EdgeWeights {
        width: img.width,
        height: img.height,
        edges: edge_image(img),
        scale: params.edge_weight_scale,
        floor: params.edge_weight_floor,
    }
}

/// Distinct colours of the image with the per-colour weights every stage of the palette finder
/// needs. In non-AA mode all weights equal the pixel count.
pub(crate) struct ColorTable {
    pub bytes: Vec<Rgba8>,
    pub colors: Vec<[f32; 4]>,
    /// Number of pixels with this colour.
    pub count: Vec<f64>,
    /// Histogram weight: pixel count (non-AA) or Σ edge weight by linear index (AA).
    pub hist_weight: Vec<f64>,
    /// k-means mean weight: pixel count (non-AA) or Σ edge weight at `(x, y)`, as `f32` (AA).
    pub mean_weight: Vec<f64>,
    /// Accumulation weight: pixel count (non-AA) or Σ edge intensity by linear index (AA).
    pub accum_weight: Vec<f64>,
    /// AA mode only: data needed for the spatial cost (boundary mask + blends).
    pub spatial: Option<Spatial>,
}

/// Per-pixel data for the anti-aliased cost path.
pub(crate) struct Spatial {
    pub width: usize,
    pub height: usize,
    /// Pixel → index into the colour table.
    pub pixel_to_color: Vec<u32>,
}

impl ColorTable {
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Build the table. In AA mode `edges` supplies the edge buffer (fresh from `img` when
    /// `None`); it must be at least as large as `img` in both dimensions (checked by the caller).
    pub fn build(img: &RgbaImage, params: &EngineParams, edges: Option<&EdgeWeights>) -> Self {
        let aa = params.is_anti_aliased;
        let n = img.pixels.len();
        let w = img.width as usize;
        let fresh;
        let edges = match (aa, edges) {
            (false, _) => None,
            (true, Some(e)) => Some(e),
            (true, None) => {
                fresh = compute_edge_weights(img, params);
                Some(&fresh)
            }
        };

        // Sort (packed colour, pixel index): a total order, so the result is deterministic, and
        // within one colour the pixels stay in raster order (weights are summed in that order).
        let mut keys: Vec<u64> =
            img.pixels.par_iter().enumerate().map(|(i, p)| (u64::from(super::pack_rgba(*p)) << 32) | i as u64).collect();
        keys.par_sort_unstable();

        let mut bytes = Vec::new();
        let mut count = Vec::new();
        let mut hist_weight = Vec::new();
        let mut mean_weight = Vec::new();
        let mut accum_weight = Vec::new();
        let mut pixel_to_color = if aa { vec![0u32; n] } else { Vec::new() };
        let mut prev: Option<u32> = None;
        for &k in &keys {
            let key = (k >> 32) as u32;
            let idx = (k & 0xffff_ffff) as usize;
            if prev != Some(key) {
                prev = Some(key);
                bytes.push(super::unpack_rgba(key));
                count.push(0.0);
                hist_weight.push(0.0);
                mean_weight.push(0.0);
                accum_weight.push(0.0);
            }
            let c = bytes.len() - 1;
            count[c] += 1.0;
            if let Some(e) = edges {
                // The histogram and accumulation weights use the linear pixel index into the
                // edge buffer; the mean weight uses (x, y) with the buffer's own width and
                // casts the weight to float.
                hist_weight[c] += e.weight(idx);
                mean_weight[c] += f64::from(e.weight_at(idx % w, idx / w) as f32);
                accum_weight[c] += e.intensity(idx);
                pixel_to_color[idx] = c as u32;
            }
        }
        if !aa {
            hist_weight.clone_from(&count);
            mean_weight.clone_from(&count);
            accum_weight.clone_from(&count);
        }
        let colors = bytes.iter().map(|b| to_f32(*b)).collect();
        let spatial = aa.then_some(Spatial { width: img.width as usize, height: img.height as usize, pixel_to_color });
        Self { bytes, colors, count, hist_weight, mean_weight, accum_weight, spatial }
    }
}

/// Edge weight: `v = (edge / −255) · scale + 1; floor <= v ? v : floor`.
#[inline]
pub(crate) fn edge_weight(edge: u8, scale: f64, floor: f64) -> f64 {
    let v = (edge as f64 / -255.0) * scale + 1.0;
    if floor <= v { v } else { floor }
}
/// Edge buffer: reflected 4-neighbour gradient magnitude,
/// `sqrt(Σ|Δrgba|²) · 255 / 3.4641016`, clamped and truncated to a byte. `f32` arithmetic.
pub(crate) fn edge_image(img: &RgbaImage) -> Vec<u8> {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut out = vec![0u8; w * h];
    let px = |x: usize, y: usize| to_f32(img.pixels[y * w + x]);
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        // Reflect at the borders; a 1-pixel dimension reflects onto itself.
        let ya = if y > 0 { y - 1 } else { (y + 1).min(h - 1) };
        let yb = if y + 1 < h { y + 1 } else { y.saturating_sub(1) };
        for (x, o) in row.iter_mut().enumerate() {
            let xa = if x > 0 { x - 1 } else { (x + 1).min(w - 1) };
            let xb = if x + 1 < w { x + 1 } else { x.saturating_sub(1) };
            let c = px(x, y);
            let s = dist2(&px(x, ya), &c) + dist2(&px(x, yb), &c) + dist2(&px(xa, y), &c) + dist2(&px(xb, y), &c);
            let e = s.sqrt() * 255.0 / 3.464_101_6_f32;
            *o = e.clamp(0.0, 255.0) as u8;
        }
    });
    out
}
