//! Per-span cubic fit and the merge/swap segmentation of one run.
//!
//! Everything here works on a plain slice of points: `pts[0]` and `pts[len-1]` are the span's
//! end nodes (P0, P3 are pinned to them), the points in between are the data.

use crate::types::Vec2;

/// Diagonal preload (ridge) of the normal matrix.
pub const RIDGE: f64 = 1e-5;

/// Fraction of the passes over which the merge threshold is annealed (fixed, not a preset
/// parameter).
pub const ANNEAL_FRACTION: f64 = 0.5;

/// Result of fitting one span with P0/P3 pinned to its end points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanFit {
    pub p0: Vec2,
    pub c1: Vec2,
    pub c2: Vec2,
    pub p3: Vec2,
    /// Sum of squared residuals in pixel² (the merge statistic). Not normalised.
    pub sse: f64,
    /// Number of interior data points `m`.
    pub interior: usize,
}

/// Evaluate a cubic Bézier in Bernstein form.
#[inline]
pub fn eval_cubic(p0: Vec2, c1: Vec2, c2: Vec2, p3: Vec2, t: f64) -> Vec2 {
    let s = 1.0 - t;
    let (b0, b1, b2, b3) = (s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t);
    p0 * b0 + c1 * b1 + c2 * b2 + p3 * b3
}

/// Chord-length parameters of the interior points, computed once.
/// `total` includes the last chord to P3; a zero total divides by 1.
fn chord_params(pts: &[Vec2]) -> Vec<f64> {
    let m = pts.len().saturating_sub(2);
    let mut t = Vec::with_capacity(m);
    let mut acc = 0.0;
    for k in 0..m {
        acc += (pts[k + 1] - pts[k]).norm();
        t.push(acc);
    }
    if m > 0 {
        let total = acc + (pts[m + 1] - pts[m]).norm();
        let div = if total == 0.0 { 1.0 } else { total };
        for v in &mut t {
            *v /= div;
        }
    }
    t
}

/// Closed-form regularised least squares for P1, P2 with fixed ends.
///
/// Model selection by the number of interior points `m`: `m ≥ 4` cubic (two free points),
/// `m == 3` quadratic (one free point, degree-elevated), `m ≤ 2` the chord as a cubic
/// (`P1 = ¾P0 + ¼P3`, `P2 = ¼P0 + ¾P3`). For `m ∈ {1, 2}` the returned cost is the residual of
/// the *first* interior point only; this is intentional, the segmentation depends on it.
///
/// `pts` must hold at least one point (a zero-edge span returns cost 0).
pub fn fit_span(pts: &[Vec2]) -> SpanFit {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];
    let data = if pts.len() > 2 { &pts[1..pts.len() - 1] } else { &[][..] };
    let m = data.len();
    let chord = |sse: f64| SpanFit {
        p0,
        c1: p0 * 0.75 + p3 * 0.25,
        c2: p0 * 0.25 + p3 * 0.75,
        p3,
        sse,
        interior: m,
    };
    if m == 0 {
        return chord(0.0);
    }
    let t = chord_params(pts);
    if m <= 2 {
        let e = p0 * (1.0 - t[0]) + p3 * t[0] - data[0];
        return chord(e.norm2());
    }
    let (c1, c2) = if m == 3 {
        // Quadratic: Q1 per axis = Σ b·(d − (1−t)²Q0 − t²Q2) / (Σ b² + ridge), b = 2t(1−t).
        let (mut num, mut den) = (Vec2::ZERO, RIDGE);
        for (&tk, &d) in t.iter().zip(data) {
            let s = 1.0 - tk;
            let b = 2.0 * tk * s;
            num += (d - p0 * (s * s) - p3 * (tk * tk)) * b;
            den += b * b;
        }
        let q1 = num / den;
        // Exact degree elevation.
        ((p0 + q1 * 2.0) / 3.0, (q1 * 2.0 + p3) / 3.0)
    } else {
        // Two decoupled 2×2 normal systems (x and y share the matrix):
        // [[ΣB1², ΣB1B2], [ΣB1B2, ΣB2²]] + ridge·I.
        let (mut h11, mut h12, mut h22) = (RIDGE, 0.0, RIDGE);
        let (mut g1, mut g2) = (Vec2::ZERO, Vec2::ZERO);
        for (&tk, &d) in t.iter().zip(data) {
            let s = 1.0 - tk;
            let (b0, b1, b2, b3) = (s * s * s, 3.0 * tk * s * s, 3.0 * tk * tk * s, tk * tk * tk);
            let r = d - (p0 * b0 + p3 * b3);
            h11 += b1 * b1;
            h12 += b1 * b2;
            h22 += b2 * b2;
            g1 += r * b1;
            g2 += r * b2;
        }
        let det = h11 * h22 - h12 * h12;
        ((g1 * h22 - g2 * h12) / det, (g2 * h11 - g1 * h12) / det)
    };
    let sse = t.iter().zip(data).map(|(&tk, &d)| (eval_cubic(p0, c1, c2, p3, tk) - d).norm2()).sum();
    SpanFit { p0, c1, c2, p3, sse, interior: m }
}

/// Per-pass merge thresholds of the merge/swap loop.
///
/// Pass `j` uses `initial · ratio^j` while `j ≤ M·0.5` and exactly `final` afterwards, with
/// `ratio = expf((float)(ln(final/initial) / (M·0.5)))` computed in `f32`.
/// If the ratio is not finite (non-positive thresholds), it falls back to 1.
pub fn anneal_schedule(max_iterations: i32, initial: f64, final_: f64) -> Vec<f64> {
    let passes = max_iterations.max(0) as usize;
    let half = f64::from(max_iterations) * ANNEAL_FRACTION;
    let ratio = f64::from((((final_ / initial).ln() / half) as f32).exp());
    let ratio = if ratio.is_finite() && ratio > 0.0 { ratio } else { 1.0 };
    let mut thresh = initial;
    let mut out = Vec::with_capacity(passes);
    for iter in 0..passes {
        out.push(thresh);
        if iter as f64 >= half {
            thresh = final_;
        } else {
            thresh *= ratio;
        }
    }
    out
}

/// Candidate curve span: covers points `[start, start + len]` of the run.
#[derive(Clone, Copy, Debug)]
struct Fragment {
    start: usize,
    len: usize,
    next: Option<usize>,
    /// Cached SSE of `[start, start+len]`; `None` = dirty.
    cost: Option<f64>,
}

/// Merge/swap state for one run (initial fragments plus merge/swap).
struct Segmenter<'a> {
    pts: &'a [Vec2],
    frags: Vec<Fragment>,
}

impl Segmenter<'_> {
    fn sse(&self, a: usize, b: usize) -> f64 {
        fit_span(&self.pts[a..=b]).sse
    }

    fn cost(&mut self, i: usize) -> f64 {
        let f = self.frags[i];
        match f.cost {
            Some(c) => c,
            None => {
                let c = self.sse(f.start, f.start + f.len);
                self.frags[i].cost = Some(c);
                c
            }
        }
    }

    /// Merge if the SSE increase is below `thresh`, else try
    /// shifting the shared breakpoint back, then forward, accepting a strict SSE decrease.
    fn consider(&mut self, fi: usize, thresh: f64) {
        let gi = self.frags[fi].next.expect("consider needs a successor");
        let cf = self.cost(fi);
        let cg = self.cost(gi);
        let (f, g) = (self.frags[fi], self.frags[gi]);
        let cfg = self.sse(f.start, f.start + f.len + g.len);
        if cfg - (cf + cg) < thresh {
            let fr = &mut self.frags[fi];
            fr.len += g.len;
            fr.next = g.next;
            fr.cost = Some(cfg);
            return;
        }
        // Shift back (g takes f's last edge). f must keep ≥ 1 edge; guard it.
        if f.len >= 2 {
            let cg2 = self.sse(g.start - 1, g.start + g.len);
            let cf2 = self.sse(f.start, f.start + f.len - 1);
            if (cf2 - cf) + (cg2 - cg) < 0.0 {
                self.frags[fi].len -= 1;
                self.frags[fi].cost = Some(cf2);
                let gr = &mut self.frags[gi];
                gr.start -= 1;
                gr.len += 1;
                gr.cost = Some(cg2);
                return;
            }
        }
        // Shift forward (f takes g's first edge); g must keep ≥ 1 edge.
        if g.len >= 2 {
            let cf2 = self.sse(f.start, f.start + f.len + 1);
            let cg2 = self.sse(g.start + 1, g.start + g.len);
            if (cf2 - cf) + (cg2 - cg) < 0.0 {
                self.frags[fi].len += 1;
                self.frags[fi].cost = Some(cf2);
                let gr = &mut self.frags[gi];
                gr.start += 1;
                gr.len -= 1;
                gr.cost = Some(cg2);
            }
        }
    }
}

/// Merge/swap loop on one run of `pts.len() - 1` unit edges. Returns the final
/// fragments as `(start, len)` in run order; they tile `[0, pts.len() - 1]` exactly.
pub fn segment_run(pts: &[Vec2], schedule: &[f64]) -> Vec<(usize, usize)> {
    let edges = pts.len().saturating_sub(1);
    if edges == 0 {
        return Vec::new();
    }
    let frags = (0..edges)
        .map(|k| Fragment { start: k, len: 1, next: (k + 1 < edges).then_some(k + 1), cost: None })
        .collect();
    let mut s = Segmenter { pts, frags };
    for &thresh in schedule {
        // The head (fragment 0) is never removed: merges drop the successor.
        let mut f = Some(0);
        while let Some(fi) = f {
            if s.frags[fi].next.is_none() {
                break;
            }
            s.consider(fi, thresh);
            f = s.frags[fi].next;
        }
    }
    let mut out = Vec::new();
    let mut f = Some(0);
    while let Some(fi) = f {
        out.push((s.frags[fi].start, s.frags[fi].len));
        f = s.frags[fi].next;
    }
    out
}
