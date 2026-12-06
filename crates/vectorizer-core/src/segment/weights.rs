//! Per-pixel blend weights of the sub-pixel segmenter.
//!
//! For a pixel with `n` distinct segment ids in its 8- (or 24-) neighbourhood (own id first)
//! the pixel colour is explained as a convex blend of the segments' colours:
//!
//! ```text
//! minimise ½ wᵀ(AᵀA + 0.01·I)w − (Aᵀp)ᵀw   subject to  Σ w = 1,  w ≥ 0
//! ```
//!
//! with `A` the 3×n matrix of segment colours (RGB only) and `p` the pixel's RGB. `n == 1` is
//! trivial, `n == 2` has the closed form (4 channels, with the shrink-to-½
//! term), `n ≥ 3` runs a primal active-set QP ([`solve_qp`]): constraints
//! `w_k = 0` are only ever added, one per round, for the most negative weight.
//!
//! Everything is a pure function of a [`BlendSource`] (ids + colours), so the segmenter can
//! evaluate pixels in parallel. The solver state (`ids`, `w`) is returned in [`Blend`].

use nalgebra::{SMatrix, SVector};

use crate::segment::pixel_map::N8;

/// Byte → float factor (1/255 in single precision).
pub const INV255: f32 = 0.003921569;

/// Maximum number of distinct ids per pixel (own + 8), the cap of [`update_neighbors`].
pub const MAX_IDS: usize = 9;

/// 24-neighbourhood offsets: the 8-neighbourhood first, then the outer 5×5 ring.
pub const N24: [(i32, i32); 24] = [
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (-1, 1),
    (1, -1),
    (-1, -1),
    (1, 1),
    (-2, -2),
    (-2, -1),
    (-2, 0),
    (-2, 1),
    (-2, 2),
    (2, -2),
    (2, -1),
    (2, 0),
    (2, 1),
    (2, 2),
    (-1, -2),
    (0, -2),
    (1, -2),
    (-1, 2),
    (0, 2),
    (1, 2),
];

/// The neighbour offset table for an 8- or 24-neighbourhood.
#[inline]
pub fn neighbour_table(use24: bool) -> &'static [(i32, i32)] {
    if use24 { &N24 } else { &N8 }
}

/// Pixel colour as floats: `byte / 255` per channel (single precision).
#[inline]
pub fn color_f(p: [u8; 4]) -> [f32; 4] {
    p.map(|v| f32::from(v) * INV255)
}

/// What the blend solver needs to know about the segmentation (raw segment ids,
/// colours via the segmentation's palette-or-own-colour lookup).
pub trait BlendSource {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// Resolved (redirect-following) segment id of pixel `(x, y)`, which is in bounds.
    fn id_at(&self, x: usize, y: usize) -> i32;
    /// Palette colour when the segment has a palette index, else its own.
    fn color_of(&self, id: i32) -> [f32; 4];
    /// Float colour of pixel `(x, y)`.
    fn pixel_color(&self, x: usize, y: usize) -> [f32; 4];

    /// Id at `(x, y)` with `old_id` replaced by `new_id`: `-1` outside the image; the
    /// resolved id, replaced by `new_id` when it equals `old_id` (no-op for `new_id < 0`).
    #[inline]
    fn id_with_replace(&self, x: i64, y: i64, new_id: i32, old_id: i32) -> i32 {
        if x < 0 || y < 0 || x >= self.width() as i64 || y >= self.height() as i64 {
            return -1;
        }
        let id = self.id_at(x as usize, y as usize);
        if new_id >= 0 && id == old_id { new_id } else { id }
    }
}

/// Result of [`compute_pixel_f`]: the fitted colour and the solver state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    /// Fitted colour `Σ w_k a_k` (RGBA for n ≤ 2; RGB fitted + the pixel's own alpha for n ≥ 3).
    pub color: [f32; 4],
    /// `w[0]`, the weight of the pixel's own segment.
    pub self_weight: f64,
    /// Number of distinct ids (1..=9; 0 only for an off-image pixel).
    pub n: usize,
    /// `ids[0..n]`, own id first.
    pub ids: [i32; MAX_IDS],
    /// Solved weights `w[0..n]`.
    pub weights: [f64; MAX_IDS],
}

impl Blend {
    /// Always returns `ids[0]` (the pixel's own id); the heaviest-id selection is
    /// intentionally trivial here. See [`Blend::heaviest_segment_id`] for the weight-based one.
    pub fn own_segment_id(&self) -> i32 {
        self.ids[0]
    }

    /// The id with the largest weight among the `n` ids of this call; the first maximum wins.
    pub fn heaviest_segment_id(&self) -> i32 {
        let mut best = 0;
        for k in 1..self.n {
            if self.weights[k] > self.weights[best] {
                best = k;
            }
        }
        self.ids[best]
    }
}

/// Distinct ids around the pixel, own id first,
/// in neighbour-table order, capped at 9.
pub fn update_neighbors(src: &impl BlendSource, x: usize, y: usize, new_id: i32, old_id: i32, use24: bool) -> (usize, [i32; MAX_IDS]) {
    let mut ids = [-1i32; MAX_IDS];
    let (xi, yi) = (x as i64, y as i64);
    let id0 = src.id_with_replace(xi, yi, new_id, old_id);
    ids[0] = id0;
    let mut n = usize::from(id0 >= 0);
    for &(dx, dy) in neighbour_table(use24) {
        let id = src.id_with_replace(xi + i64::from(dx), yi + i64::from(dy), new_id, old_id);
        if id < 0 {
            continue;
        }
        if n < 1 {
            ids[0] = id;
            n = 1;
        } else if !ids[..n].contains(&id) {
            ids[n] = id;
            n += 1;
            if n >= MAX_IDS {
                return (n, ids);
            }
        }
    }
    (n, ids)
}

/// Fit the blend of the neighbouring segments' colours to pixel `(x, y)`; `new_id` replaces
/// `old_id` among the neighbour ids (no-op for `new_id < 0`).
pub fn compute_pixel_f(src: &impl BlendSource, x: usize, y: usize, new_id: i32, old_id: i32, use24: bool) -> Blend {
    let (n, ids) = update_neighbors(src, x, y, new_id, old_id, use24);
    let mut weights = [0f64; MAX_IDS];
    if n < 2 {
        weights[0] = 1.0;
        let color = if ids[0] >= 0 { src.color_of(ids[0]) } else { [0.0; 4] };
        return Blend { color, self_weight: 1.0, n, ids, weights };
    }
    let p = src.pixel_color(x, y);
    if n == 2 {
        let c0 = src.color_of(ids[0]);
        let c1 = src.color_of(ids[1]);
        let d = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
        let l = d[3] * d[3] + d[2] * d[2] + d[1] * d[1] + d[0] * d[0] + 0.0;
        if l <= 0.0 {
            weights[0] = 0.5;
            weights[1] = 0.5;
            return Blend { color: c0, self_weight: 0.5, n, ids, weights };
        }
        let l64 = f64::from(l);
        let dot = (p[3] - c0[3]) * d[3] + (p[2] - c0[2]) * d[2] + (p[1] - c0[1]) * d[1] + (p[0] - c0[0]) * d[0] + 0.0;
        let mut t = f64::from(dot) / l64;
        t += (t * -2.0 + 1.0) * (0.01 / (l64 + 0.02));
        // `clamp` would keep a NaN; the comparisons here send it to 0.
        let t = if t >= 0.0 { t.min(1.0) } else { 0.0 };
        weights[0] = 1.0 - t;
        weights[1] = t;
        let tf = t as f32;
        let color = [c0[0] + d[0] * tf, c0[1] + d[1] * tf, c0[2] + d[2] * tf, c0[3] + d[3] * tf];
        return Blend { color, self_weight: 1.0 - t, n, ids, weights };
    }
    let mut cols = [[0f64; 3]; MAX_IDS];
    for (col, &id) in cols.iter_mut().zip(&ids[..n]) {
        let c = src.color_of(id);
        *col = [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])];
    }
    let rhs = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
    let sol = solve_qp(&cols[..n], rhs);
    weights[..n].copy_from_slice(&sol.weights[..n]);
    let color = [sol.fitted[0] as f32, sol.fitted[1] as f32, sol.fitted[2] as f32, p[3]];
    Blend { color, self_weight: sol.weights[0], n, ids, weights }
}

/// Output of [`solve_qp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QpSolution {
    /// `w[0..n]` (zero beyond `n`).
    pub weights: [f64; MAX_IDS],
    /// `A·w` (RGB).
    pub fitted: [f64; 3],
    /// Inequality constraints activated (statistic).
    pub constraints_added: usize,
}

type Mat9 = SMatrix<f64, 9, 9>;
type Vec9 = SVector<f64, 9>;

/// Solve the blend QP for `2 ≤ n = cols.len() ≤ 9` colour columns and pixel RGB `p`.
///
/// The matrices use fixed 9×9 storage. Unused coordinates are padded with an
/// identity block (and zero right-hand sides), which leaves the active `n×n` / `m×m` blocks
/// and their Cholesky factors exactly as in the unpadded problem.
pub fn solve_qp(cols: &[[f64; 3]], p: [f64; 3]) -> QpSolution {
    let n = cols.len();
    assert!((1..=MAX_IDS).contains(&n), "solve_qp: n = {n}");
    let mut a = SMatrix::<f64, 3, 9>::zeros();
    for (k, c) in cols.iter().enumerate() {
        for r in 0..3 {
            a[(r, k)] = c[r];
        }
    }
    // Setup: G = AᵀA + 0.01·I (n×n), then Cholesky.
    let mut g: Mat9 = a.transpose() * a;
    for k in 0..MAX_IDS {
        g[(k, k)] += if k < n { 0.01 } else { 1.0 };
    }
    let chol_g = g.cholesky().expect("Cholesky decomposition of A failed.");
    // Solve: b = Aᵀp; C row 0 = (1,…,1); rhs d = (1, 0, …).
    let b: Vec9 = a.transpose() * SVector::<f64, 3>::from(p);
    let mut c = Mat9::zeros();
    for k in 0..n {
        c[(0, k)] = 1.0;
    }
    let mut active = [false; MAX_IDS];
    let mut m = 1usize;
    let mut constraints_added = 0;
    let mut w: Vec9;
    loop {
        // Y = G⁻¹Cᵀ (column i solves row i of C), S = C·Y (m×m), v = Yᵀb − d.
        let y = chol_g.solve(&c.transpose());
        let mut s = c * y;
        for i in m..MAX_IDS {
            s[(i, i)] = 1.0;
        }
        let mut v: Vec9 = y.transpose() * b;
        v[0] -= 1.0;
        let chol_s = s.cholesky().expect("Cholesky decomposition of S failed.");
        let lambda = chol_s.solve(&v);
        // w = G⁻¹(b − Cᵀλ): the KKT point for the current active set.
        w = chol_g.solve(&(b - c.transpose() * lambda));
        let mut kmin = None;
        let mut most_negative = 0.0;
        for k in 0..n {
            if w[k] < most_negative && !active[k] {
                most_negative = w[k];
                kmin = Some(k);
            }
        }
        let Some(k) = kmin else { break };
        if w[k] >= -0.0001 {
            break;
        }
        // Unreachable for a feasible problem (every constraint added so far is active), so
        // stop rather than abort.
        debug_assert!(m < n, "active_constraints < active_m");
        if m >= n {
            break;
        }
        c.row_mut(m).fill(0.0);
        c[(m, k)] = 1.0;
        m += 1;
        active[k] = true;
        constraints_added += 1;
    }
    let fitted = a * w;
    let mut weights = [0f64; MAX_IDS];
    weights[..n].copy_from_slice(&w.as_slice()[..n]);
    QpSolution { weights, fitted: [fitted[0], fitted[1], fitted[2]], constraints_added }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny label grid with per-id colours.
    struct Grid {
        w: usize,
        h: usize,
        ids: Vec<i32>,
        colors: Vec<[f32; 4]>,
        pixels: Vec<[f32; 4]>,
    }

    impl BlendSource for Grid {
        fn width(&self) -> usize {
            self.w
        }
        fn height(&self) -> usize {
            self.h
        }
        fn id_at(&self, x: usize, y: usize) -> i32 {
            self.ids[y * self.w + x]
        }
        fn color_of(&self, id: i32) -> [f32; 4] {
            self.colors[id as usize]
        }
        fn pixel_color(&self, x: usize, y: usize) -> [f32; 4] {
            self.pixels[y * self.w + x]
        }
    }

    #[test]
    fn n24_is_the_5x5_ring_without_centre() {
        let mut seen: Vec<(i32, i32)> = N24.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 24);
        assert!(N24.iter().all(|&(x, y)| x.abs() <= 2 && y.abs() <= 2 && (x, y) != (0, 0)));
        assert_eq!(&N24[..8], &N8[..]);
    }

    #[test]
    fn two_colour_blend_is_the_shrunk_projection() {
        // ids: 0 0 1 ; the middle pixel is a 50/50 blend of black and white.
        let g = Grid {
            w: 3,
            h: 1,
            ids: vec![0, 0, 1],
            colors: vec![[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            pixels: vec![[0.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]],
        };
        let b = compute_pixel_f(&g, 1, 0, -1, -1, false);
        assert_eq!(b.n, 2);
        assert!((b.self_weight - 0.5).abs() < 1e-6, "{}", b.self_weight);
        // 25 % blend: t = 0.25 shrunk towards ½ by 0.5·0.01/3.02.
        let g2 = Grid { pixels: vec![[0.0; 4], [0.25, 0.25, 0.25, 1.0], [1.0; 4]], ..g };
        let b2 = compute_pixel_f(&g2, 1, 0, -1, -1, false);
        let t = 0.25f64;
        let expect = t + (1.0 - 2.0 * t) * (0.01 / (3.0 + 0.02));
        assert!((b2.weights[1] - expect).abs() < 1e-6);
        // Relabelling: own id 0 → 1 leaves a single id.
        let b3 = compute_pixel_f(&g2, 1, 0, 1, 0, false);
        assert_eq!((b3.n, b3.self_weight), (1, 1.0));
    }

    #[test]
    fn qp_recovers_convex_weights_and_clips_negative_ones() {
        let cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // An interior point of the simplex: weights ≈ (0.2, 0.3, 0.5) up to the ridge.
        let s = solve_qp(&cols, [0.2, 0.3, 0.5]);
        assert!((s.weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        for (w, e) in s.weights.iter().zip([0.2, 0.3, 0.5]) {
            assert!((w - e).abs() < 0.01, "{:?}", s.weights);
        }
        assert_eq!(s.constraints_added, 0);
        // Outside the simplex in the blue direction: blue's weight would be negative.
        let s = solve_qp(&cols, [0.6, 0.6, -0.4]);
        assert_eq!(s.constraints_added, 1);
        assert!(s.weights[2].abs() < 1e-12);
        assert!((s.weights[0] - 0.5).abs() < 1e-6 && (s.weights[1] - 0.5).abs() < 1e-6, "{:?}", s.weights);
        assert!(s.weights.iter().all(|&w| w >= -1e-4));
    }

    #[test]
    fn neighbours_are_capped_at_nine_and_heaviest_id() {
        // 5×5 with all-distinct ids: the 24-neighbourhood would give 25 ids; the cap is 9.
        let ids: Vec<i32> = (0..25).collect();
        let colors = (0..25).map(|i| [i as f32 / 25.0, 0.5, 0.5, 1.0]).collect();
        let g = Grid { w: 5, h: 5, ids, colors, pixels: vec![[0.3, 0.5, 0.5, 1.0]; 25] };
        let (n, ids) = update_neighbors(&g, 2, 2, -1, -1, true);
        assert_eq!(n, 9);
        assert_eq!(ids[0], 12);
        let b = compute_pixel_f(&g, 2, 2, -1, -1, false);
        assert_eq!(b.n, 9);
        assert_eq!(b.own_segment_id(), 12);
        let h = b.heaviest_segment_id();
        let k = b.ids.iter().position(|&i| i == h).unwrap();
        assert!(b.weights[..b.n].iter().all(|&w| w <= b.weights[k]));
    }
}
