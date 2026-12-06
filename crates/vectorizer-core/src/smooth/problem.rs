//! The smoother's objective: total potential and gradient of one phase
//! over the state `x = [x_0, y_0, x_1, y_1, …]` of all nodes.

use super::optimizer::{IterationEvent, Objective};
use super::prior::{PriorKind, quadratic_gradient, quadratic_potential};
use super::{ELEM_PUNCTURED, Measurement, NODE_INVERSION_FLAGGED, inversion_countdown};
use crate::types::{Vec2, VectorGraph};
use crate::Result;

/// Regions with fewer pixels get the quadratic prior and the air-pressure term.
pub const SMALL_REGION_PIXELS: u32 = 8;
/// Margin band (px from the image border) for margin nodes.
const MARGIN_BAND: f32 = 1.1;
/// Margin nodes are clamped this far inside the image.
const MARGIN_CLAMP: f64 = 0.01;

/// How `after_move` and the gradient post-processing constrain one node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    Free,
    /// Interior node within 1.1 px of the border: clamped to `[0.01, W − 0.01] × [0.01, H − 0.01]`.
    Margin,
    /// On the left (x = 0) or right (x = W) border: x fixed, slides in y.
    VerticalBorder(f64),
    /// On the top (y = 0) or bottom (y = H) border: y fixed, slides in x.
    HorizontalBorder(f64),
    /// Image corner: fully fixed.
    Corner(Vec2),
}

/// Classify every node from its traced position. Margin membership uses the current
/// position in `f32` (`W as f32 − 1.1`).
pub fn constraints(graph: &VectorGraph) -> Vec<Constraint> {
    let (w, h) = (graph.width as f64, graph.height as f64);
    let (wf, hf) = (graph.width as f32, graph.height as f32);
    graph
        .nodes
        .iter()
        .map(|n| {
            let p0 = n.pos0;
            let on_x = p0.x == 0.0 || p0.x == w;
            let on_y = p0.y == 0.0 || p0.y == h;
            match (on_x, on_y) {
                (true, true) => Constraint::Corner(p0),
                (true, false) => Constraint::VerticalBorder(p0.x),
                (false, true) => Constraint::HorizontalBorder(p0.y),
                (false, false) => {
                    let (x, y) = (n.pos.x as f32, n.pos.y as f32);
                    if x < MARGIN_BAND || y < MARGIN_BAND || x > wf - MARGIN_BAND || y > hf - MARGIN_BAND {
                        Constraint::Margin
                    } else {
                        Constraint::Free
                    }
                }
            }
        })
        .collect()
}

/// What node `b` of a prior triple contributes for its region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TermBase {
    /// Region with < 8 pixels: quadratic prior regardless of `prior_types` and punctures.
    Quadratic,
    /// The phase's selected prior.
    Selected,
    /// Punctured corner (or, with `SmoothOptions::exempt_breakpoints`, a tracer breakpoint): no prior.
    Exempt,
}

/// One contour position `(a, b, c)` of one region.
#[derive(Clone, Copy, Debug)]
struct PriorTerm {
    a: u32,
    b: u32,
    c: u32,
    /// `ce_step` of `a → b` (element of `b`) and `b → c` (element of `c`).
    ce1: f64,
    ce2: f64,
    base: TermBase,
}

/// Phase weights.
#[derive(Clone, Copy, Debug)]
pub struct PhaseWeights {
    pub prior: PriorKind,
    /// `S = prior_strengths[phase]`.
    pub strength: f64,
    /// `A = air_pressure_weight`.
    pub air_pressure: f64,
    /// `P = anti_inv_pot_prior_scale`.
    pub inv_prior: f64,
    /// `M = anti_inv_pot_meas_scale`.
    pub inv_meas: f64,
}

/// Per-iteration callback (progress reporting / cancellation).
pub trait IterationHook {
    fn end_of_iteration(&mut self, iteration: u32) -> Result<()>;
}

/// The phase objective.
pub struct Problem<'a> {
    pub graph: &'a mut VectorGraph,
    measurement: &'a mut dyn Measurement,
    hook: Option<&'a mut dyn IterationHook>,
    constraints: &'a [Constraint],
    weights: PhaseWeights,
    terms: Vec<PriorTerm>,
    /// Regions with < 8 pixels and a usable loop.
    small: Vec<usize>,
    /// Anti-aliased mode: enables the inversion terms and hooks.
    anti_aliased: bool,
    /// The phase's optimizer type, passed to the measurement's AA hook.
    optimizer_type: i32,
    /// State of the last potential evaluation (the measurement's render cache is valid there).
    last_x: Vec<f64>,
    grad: Vec<Vec2>,
}

impl<'a> Problem<'a> {
    /// Build the objective of one phase. `breakpoint[k]` marks nodes exempt from every prior
    /// term (all `false` by default).
    pub fn new(
        graph: &'a mut VectorGraph,
        measurement: &'a mut dyn Measurement,
        constraints: &'a [Constraint],
        breakpoint: &[bool],
        weights: PhaseWeights,
        anti_aliased: bool,
        optimizer_type: i32,
    ) -> Self {
        let mut terms = Vec::new();
        let mut small = Vec::new();
        for (ri, r) in graph.regions.iter().enumerate() {
            let n = r.loop_nodes.len();
            if n < 3 {
                continue;
            }
            let is_small = r.num_pixels < SMALL_REGION_PIXELS;
            if is_small {
                small.push(ri);
            }
            for i in 0..n {
                let (ip, inx) = ((i + n - 1) % n, (i + 1) % n);
                let b = r.loop_nodes[i];
                let base = if breakpoint[b as usize] {
                    TermBase::Exempt
                } else if is_small {
                    TermBase::Quadratic
                } else if r.elements[i].flags & ELEM_PUNCTURED == 0 {
                    TermBase::Selected
                } else {
                    TermBase::Exempt
                };
                if base == TermBase::Exempt && !anti_aliased {
                    continue;
                }
                terms.push(PriorTerm {
                    a: r.loop_nodes[ip],
                    b,
                    c: r.loop_nodes[inx],
                    ce1: r.elements[i].span.max(1) as f64,
                    ce2: r.elements[inx].span.max(1) as f64,
                    base,
                });
            }
        }
        let n = graph.nodes.len();
        Self {
            graph,
            measurement,
            hook: None,
            constraints,
            weights,
            terms,
            small,
            anti_aliased,
            optimizer_type,
            last_x: Vec::new(),
            grad: vec![Vec2::ZERO; n],
        }
    }

    pub fn with_hook(mut self, hook: &'a mut dyn IterationHook) -> Self {
        self.hook = Some(hook);
        self
    }

    /// Current positions as a state vector.
    pub fn state(&self) -> Vec<f64> {
        self.graph.nodes.iter().flat_map(|n| [n.pos.x, n.pos.y]).collect()
    }

    /// Copy `x` into the node positions.
    pub fn sync(&mut self, x: &[f64]) {
        for (n, p) in self.graph.nodes.iter_mut().zip(x.chunks_exact(2)) {
            n.pos = Vec2::new(p[0], p[1]);
        }
    }

    #[inline]
    fn pos(&self, k: u32) -> Vec2 {
        self.graph.nodes[k as usize].pos
    }

    #[inline]
    fn flagged(&self, k: u32) -> bool {
        self.graph.nodes[k as usize].flags & NODE_INVERSION_FLAGGED != 0
    }

    /// Total potential at the synced positions; refreshes `Region.area` of small regions.
    fn total_potential(&mut self) -> f64 {
        let w = self.weights;
        let mut prior = 0.0;
        let mut flagged = 0.0;
        for t in &self.terms {
            let (pa, pb, pc) = (self.pos(t.a), self.pos(t.b), self.pos(t.c));
            match t.base {
                TermBase::Quadratic => prior += quadratic_potential(pa, pb, pc, t.ce1, t.ce2),
                TermBase::Selected => prior += w.prior.potential(pa, pb, pc, t.ce1, t.ce2),
                TermBase::Exempt => {}
            }
            if self.anti_aliased && self.flagged(t.b) {
                flagged += quadratic_potential(pa, pb, pc, t.ce1, t.ce2);
            }
        }
        let mut air = 0.0;
        for &ri in &self.small {
            let area = self.graph.loop_area(&self.graph.regions[ri]);
            let r = &mut self.graph.regions[ri];
            r.area = area;
            let e = area - r.num_pixels as f64;
            air += e * e;
        }
        let meas = self.measurement.potential(self.graph);
        let mut inv = 0.0;
        if self.anti_aliased {
            for n in &self.graph.nodes {
                let cd = inversion_countdown(n);
                if cd != 0 {
                    inv += cd as f64 * (n.pos - n.pos0).norm2();
                }
            }
        }
        meas + w.strength * prior + w.inv_prior * flagged + w.air_pressure * w.strength * air + w.inv_meas * inv
    }

    /// Gradient at the synced positions.
    /// The measurement cache must be valid for these positions.
    fn total_gradient(&mut self) {
        let w = self.weights;
        let g = &mut self.grad;
        g.iter_mut().for_each(|v| *v = Vec2::ZERO);
        let nodes = &self.graph.nodes;
        let pos = |k: u32| nodes[k as usize].pos;
        // (2) prior terms; flagged-node quadratic terms pre-divided by S (net weight P after (3)).
        let flagged_scale = if w.strength != 0.0 { w.inv_prior / w.strength } else { 0.0 };
        for t in &self.terms {
            let (pa, pb, pc) = (pos(t.a), pos(t.b), pos(t.c));
            let (mut ga, mut gc) = match t.base {
                TermBase::Quadratic => quadratic_gradient(pa, pb, pc, t.ce1, t.ce2),
                TermBase::Selected => w.prior.gradient(pa, pb, pc, t.ce1, t.ce2),
                TermBase::Exempt => (Vec2::ZERO, Vec2::ZERO),
            };
            if self.anti_aliased && nodes[t.b as usize].flags & NODE_INVERSION_FLAGGED != 0 {
                let (fa, fc) = quadratic_gradient(pa, pb, pc, t.ce1, t.ce2);
                ga += fa * flagged_scale;
                gc += fc * flagged_scale;
            }
            g[t.a as usize] += ga;
            g[t.b as usize] -= ga + gc;
            g[t.c as usize] += gc;
        }
        // (3) everything so far times S.
        g.iter_mut().for_each(|v| *v = *v * w.strength);
        // With S = 0 the flagged terms would vanish; add them with their absolute weight P.
        if w.strength == 0.0 && self.anti_aliased && w.inv_prior != 0.0 {
            for t in &self.terms {
                if nodes[t.b as usize].flags & NODE_INVERSION_FLAGGED != 0 {
                    let (pa, pb, pc) = (pos(t.a), pos(t.b), pos(t.c));
                    let (fa, fc) = quadratic_gradient(pa, pb, pc, t.ce1, t.ce2);
                    g[t.a as usize] += fa * w.inv_prior;
                    g[t.b as usize] -= (fa + fc) * w.inv_prior;
                    g[t.c as usize] += fc * w.inv_prior;
                }
            }
        }
        // (4) air pressure: derivative of the shoelace area.
        for &ri in &self.small {
            let r = &self.graph.regions[ri];
            let area = self.graph.loop_area(r);
            let k = (area - r.num_pixels as f64) * (2.0 * w.air_pressure * w.strength);
            let n = r.loop_nodes.len();
            for i in 0..n {
                let (ui, vi) = (r.loop_nodes[i], r.loop_nodes[(i + 1) % n]);
                let (u, v) = (pos(ui), pos(vi));
                g[ui as usize] += Vec2::new(v.y, -v.x) * (0.5 * k);
                g[vi as usize] += Vec2::new(-u.y, u.x) * (0.5 * k);
            }
        }
        // (5) measurement.
        self.measurement.add_gradient(self.graph, g);
        // (6) inversion pull-back.
        if self.anti_aliased {
            for (gk, n) in g.iter_mut().zip(nodes) {
                let cd = inversion_countdown(n);
                if cd != 0 {
                    *gk += (n.pos - n.pos0) * (cd as f64 * 2.0 * w.inv_meas);
                }
            }
        }
        // (7) border components.
        for (gk, c) in g.iter_mut().zip(self.constraints) {
            match c {
                Constraint::Free | Constraint::Margin => {}
                Constraint::VerticalBorder(_) => gk.x = 0.0,
                Constraint::HorizontalBorder(_) => gk.y = 0.0,
                Constraint::Corner(_) => *gk = Vec2::ZERO,
            }
        }
    }

    /// Unconstrained gradient (before the border zeroing) for the finite-difference tests.
    #[cfg(test)]
    pub fn raw_gradient(&mut self, x: &[f64]) -> Vec<f64> {
        self.sync(x);
        self.total_potential();
        let constraints = std::mem::take(&mut self.constraints);
        self.total_gradient();
        self.constraints = constraints;
        self.grad.iter().flat_map(|v| [v.x, v.y]).collect()
    }

    /// Potential at `x` without the `after_move` projection (tests).
    #[cfg(test)]
    pub fn raw_potential(&mut self, x: &[f64]) -> f64 {
        self.sync(x);
        self.total_potential()
    }
}

impl Objective for Problem<'_> {
    fn dim(&self) -> usize {
        2 * self.graph.nodes.len()
    }

    /// Project border nodes onto their border, then clamp margin nodes.
    fn after_move(&mut self, x: &mut [f64]) {
        let (w, h) = (self.graph.width as f64, self.graph.height as f64);
        for (p, c) in x.chunks_exact_mut(2).zip(self.constraints) {
            match *c {
                Constraint::Free => {}
                Constraint::Margin => {
                    p[0] = p[0].max(MARGIN_CLAMP).min(w - MARGIN_CLAMP);
                    p[1] = p[1].max(MARGIN_CLAMP).min(h - MARGIN_CLAMP);
                }
                Constraint::VerticalBorder(bx) => p[0] = bx,
                Constraint::HorizontalBorder(by) => p[1] = by,
                Constraint::Corner(q) => {
                    p[0] = q.x;
                    p[1] = q.y;
                }
            }
        }
    }

    fn potential(&mut self, x: &[f64]) -> f64 {
        self.sync(x);
        self.last_x.clear();
        self.last_x.extend_from_slice(x);
        self.total_potential()
    }

    fn gradient(&mut self, x: &[f64], g: &mut [f64]) {
        if self.last_x.as_slice() != x {
            // The measurement may cache its last render; make sure it describes `x`.
            self.potential(x);
        }
        self.total_gradient();
        for (o, v) in g.chunks_exact_mut(2).zip(&self.grad) {
            o[0] = v.x;
            o[1] = v.y;
        }
    }

    /// AA inversion checks, then progress.
    fn end_of_iteration(&mut self, x: &[f64], iteration: u32) -> Result<IterationEvent> {
        let mut ev = IterationEvent::None;
        if self.anti_aliased {
            self.sync(x);
            ev = self.measurement.end_of_iteration(self.graph, iteration, self.optimizer_type);
        }
        if let Some(h) = self.hook.as_deref_mut() {
            h.end_of_iteration(iteration)?;
        }
        Ok(ev)
    }

    /// Ask for a best-potential reset when AA and not already reset.
    fn after_cg_reset(&mut self, already_reset: bool) -> bool {
        self.anti_aliased && !already_reset
    }
}
