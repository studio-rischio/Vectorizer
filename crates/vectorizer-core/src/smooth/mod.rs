//! Stage 5: Bayesian contour smoothing (type-0 tether, priors, CG, puncturing, generative model).
//!
//!
//! The state is the position of every node of the shared boundary graph. Each enabled phase
//! minimises
//!
//! ```text
//! U = U_meas + S·Σ_r Σ_i T(r,i) + P·Σ_flagged Quad + A·S·Σ_small (area − num_pixels)² + M·Σ countdown·|p − p0|²
//! ```
//!
//! with Fletcher–Reeves CG ([`optimizer`]), then optionally punctures corners ([`puncture`]).
//! Border nodes slide along their border edge, image corners are fixed, and nodes within
//! 1.1 px of the border are kept 0.01 px inside the image.
//!
//! Prior coverage: the prior applies at every contour position of
//! every region, junctions (`Hard`) and border junctions (`Border`) included; regions with
//! < 8 pixels use the quadratic prior, and a position whose element carries
//! [`ELEM_PUNCTURED`] gets no prior term (in that region only). Interior `Hard` nodes move
//! freely. [`SmoothOptions::exempt_breakpoints`] is an opt-in option that exempts the
//! tracer's `Hard`/`Border` nodes from the prior.
pub mod generative;
pub mod inversion;
pub mod optimizer;
pub mod prior;
pub mod problem;
pub mod puncture;
pub mod tether;

#[cfg(test)]
mod tests;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::params::EngineParams;
use crate::progress::Stage;
use crate::types::{Node, NodeKind, RgbaImage, Vec2, VectorGraph};
use crate::{Error, Progress, Result};

use generative::Generative;
use optimizer::{CgReport, IterationEvent, Optimizer};
use prior::PriorKind;
use problem::{Constraint, IterationHook, PhaseWeights, Problem};
use tether::Tether;

/// `ContourElement.flags` bit 0: punctured corner at the element's end node (prior exempt).
pub const ELEM_PUNCTURED: u32 = 0x01;
/// `ContourElement.flags` bit 3: the end node was the turning maximum of its puncture window.
pub const ELEM_WINDOW_MAX: u32 = 0x08;

/// `Node.flags` bit 0x10: inversion-flagged node (extra quadratic prior with weight `P`).
/// Flagging sets `flags |= 0x16` (bits 0x02, 0x04 are further inversion bits).
pub const NODE_INVERSION_FLAGGED: u32 = 0x10;
/// `Node.flags` bits 0x02 | 0x04 | 0x10 set together when a node is flagged.
pub const NODE_INVERSION_MASK: u32 = 0x16;
/// `Node.flags` bits 8..16: the inversion countdown byte.
pub const NODE_COUNTDOWN_SHIFT: u32 = 8;
const NODE_COUNTDOWN_MASK: u32 = 0xff << NODE_COUNTDOWN_SHIFT;
/// Value the countdown is set to when an inversion is detected.
pub const INVERSION_COUNTDOWN_START: u32 = 3;

/// The node's inversion countdown (0 = no anti-inversion pull-back).
pub fn inversion_countdown(n: &Node) -> u32 {
    (n.flags & NODE_COUNTDOWN_MASK) >> NODE_COUNTDOWN_SHIFT
}

/// Set the node's inversion countdown (saturates at 255).
pub fn set_inversion_countdown(n: &mut Node, count: u32) {
    n.flags = (n.flags & !NODE_COUNTDOWN_MASK) | (count.min(0xff) << NODE_COUNTDOWN_SHIFT);
}

/// A measurement model: the data term `U_meas` of the smoother's potential.
///
/// # Contract (for `Generative`)
///
/// * The smoother writes the current state into `graph.nodes[k].pos` before every call; the
///   graph's topology, `pos0`, regions, colours and `Region::enclosing` are fixed during a
///   run. `Node.flags` may change between iterations (inversion bits, see the `NODE_*`
///   constants); `Region.area` of regions with < 8 pixels is refreshed before each
///   [`potential`](Measurement::potential) call.
/// * [`potential`](Measurement::potential) returns `U_meas` at those positions (weight 1; the
///   AA model renders here). It may cache
///   whatever it needs for the gradient.
/// * [`add_gradient`](Measurement::add_gradient) ADDS `∂U_meas/∂pos[k]` to `grad[k]` for
///   every node (`grad.len() == graph.nodes.len()`; do not zero it, other terms are already
///   in it). It is only called when the most recent `potential` call was made at exactly
///   the same positions, so a render cache is valid. Border components are zeroed by the smoother
///   afterwards, so the measurement need not care about constraints.
/// * The hooks below are called only when `Shared::is_anti_aliased` is set. Defaults do
///   nothing, which is correct for the tether models.
pub trait Measurement {
    /// `U_meas` at the graph's current positions.
    fn potential(&mut self, graph: &VectorGraph) -> f64;

    /// Add `∂U_meas/∂pos` into `grad` (see the trait contract).
    fn add_gradient(&mut self, graph: &VectorGraph, grad: &mut [Vec2]);

    /// AA only, once before the first phase and before the `perturbation_range` jitter:
    /// set the initial position of every non-border node.
    fn initialize_positions(&mut self, _graph: &mut VectorGraph) {}

    /// AA only, once per CG iteration after the line search:
    /// run the inversion checks (a full check every 10th iteration when `optimizer_type == 0`,
    /// else a check of the flagged regions only; or a countdown decrement for other optimizer
    /// types), update node flags and countdowns, and say whether the optimizer must reset.
    fn end_of_iteration(&mut self, _graph: &mut VectorGraph, _iteration: u32, _optimizer_type: i32) -> IterationEvent {
        IterationEvent::None
    }

    /// AA only, after the last phase: the final full inversion check.
    fn finish(&mut self, _graph: &mut VectorGraph) {}
}

/// Optional knobs. `Default` is the standard behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmoothOptions {
    /// Exempt the tracer's `Hard` and `Border` nodes (junctions, image corners) from every
    /// prior term. Off by default.
    pub exempt_breakpoints: bool,
    /// Run the generative model's (type-1 measurement) per-row work with `rayon` (default).
    /// Results are bit-identical either way; turn it off when the caller already parallelises
    /// across images.
    pub parallel: bool,
}

impl Default for SmoothOptions {
    fn default() -> Self {
        Self { exempt_breakpoints: false, parallel: true }
    }
}

/// What one phase did (for tests and timing).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseReport {
    pub phase: usize,
    pub cg: CgReport,
    /// Elements newly punctured after this phase.
    pub punctured: usize,
}

/// Validated settings of one phase.
struct PhasePlan {
    phase: usize,
    measurement: i32,
    weights: PhaseWeights,
}

/// Check every enabled phase up front (an invalid setting fails before any phase runs).
fn plan(params: &EngineParams) -> Result<Vec<PhasePlan>> {
    let mut plans = Vec::new();
    for p in 0..3 {
        if !params.is_enabled[p] {
            continue;
        }
        let m = params.measurement_types[p];
        if !(0..=2).contains(&m) {
            return Err(Error::InvalidParameter(format!("{m} is not a valid measurement model code")));
        }
        let prior = PriorKind::from_code(params.prior_types[p], params.length_penalty_weights[p])?;
        // Validates the line search type.
        Optimizer::new(&params.phases[p])?;
        plans.push(PhasePlan {
            phase: p,
            measurement: m,
            weights: PhaseWeights {
                prior,
                strength: params.prior_strengths[p],
                air_pressure: params.air_pressure_weight,
                inv_prior: params.anti_inv_pot_prior_scale,
                inv_meas: params.anti_inv_pot_meas_scale,
            },
        });
    }
    Ok(plans)
}

/// Progress reporting at the end of every iteration.
struct ProgressHook<'p> {
    progress: &'p dyn Progress,
    counter: u64,
    total: u64,
}

impl IterationHook for ProgressHook<'_> {
    fn end_of_iteration(&mut self, _iteration: u32) -> Result<()> {
        self.counter += 1;
        let frac = if self.total > 0 { (self.counter as f64 / self.total as f64).min(1.0) } else { 1.0 };
        if self.progress.report(Stage::Smooth, frac as f32) { Ok(()) } else { Err(Error::Cancelled) }
    }
}

/// Smooth node positions in place according to the preset's three phases.
pub fn run(graph: &mut VectorGraph, img: &RgbaImage, params: &EngineParams, seed: u64, progress: &dyn Progress) -> Result<()> {
    run_with_report(graph, img, params, seed, SmoothOptions::default(), progress).map(|_| ())
}

/// [`run`] with [`SmoothOptions`], returning per-phase statistics.
pub fn run_with_report(
    graph: &mut VectorGraph,
    img: &RgbaImage,
    params: &EngineParams,
    seed: u64,
    options: SmoothOptions,
    progress: &dyn Progress,
) -> Result<Vec<PhaseReport>> {
    let plans = plan(params)?;
    if !progress.report(Stage::Smooth, 0.0) {
        return Err(Error::Cancelled);
    }
    if graph.nodes.is_empty() {
        return Ok(Vec::new());
    }
    let aa = params.is_anti_aliased;

    // Margin nodes are classified at the traced positions, before any jitter.
    let constraints = problem::constraints(graph);
    let breakpoint: Vec<bool> =
        graph.nodes.iter().map(|n| options.exempt_breakpoints && n.kind != NodeKind::Interior).collect();
    let mut generative = plans.iter().any(|p| p.measurement == 1).then(|| {
        let mut g = Generative::new(img, graph);
        g.set_parallel(options.parallel);
        g
    });
    if aa {
        if let Some(g) = generative.as_mut() {
            g.initialize_positions(graph);
        }
        jitter(graph, &constraints, params.perturbation_range, seed);
    }

    let total: u64 = plans.iter().map(|p| params.phases[p.phase].cg_max_iter.max(0) as u64).sum();
    let mut hook = ProgressHook { progress, counter: 0, total };
    let mut reports = Vec::new();
    let mut cumul = 0;
    for plan in &plans {
        let p = plan.phase;
        cumul += params.phases[p].cg_max_iter.max(0) as u64;
        let mut quadratic = Tether::Quadratic;
        let mut hinge = Tether::Hinge;
        let measurement: &mut dyn Measurement = match plan.measurement {
            0 => &mut quadratic,
            2 => &mut hinge,
            _ => generative.as_mut().expect("generative model is set up when a phase uses type 1"),
        };
        let optimizer = Optimizer::new(&params.phases[p])?;
        let mut problem =
            Problem::new(graph, measurement, &constraints, &breakpoint, plan.weights, aa, params.optimizer_type[p])
                .with_hook(&mut hook);
        let mut x = problem.state();
        let cg = optimizer.run(&mut problem, &mut x)?;
        problem.sync(&x);
        // Progress jumps to the phase's cumulative budget (cumulative budget of the phases so far).
        hook.counter = cumul;
        let punctured = if params.do_puncture_corners[p] { puncture::puncture_corners(graph) } else { 0 };
        reports.push(PhaseReport { phase: p, cg, punctured });
    }
    if aa {
        if let Some(g) = generative.as_mut() {
            g.finish(graph);
        }
    }
    for i in 0..graph.regions.len() {
        graph.regions[i].area = graph.loop_area(&graph.regions[i]);
    }
    progress.report(Stage::Smooth, 1.0);
    Ok(reports)
}

/// Initial jitter (AA only): every non-border node moves by a uniform
/// offset in `[−pr, +pr)` per coordinate, drawn in node order (x then y).
fn jitter(graph: &mut VectorGraph, constraints: &[Constraint], pr: f64, seed: u64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for (n, c) in graph.nodes.iter_mut().zip(constraints) {
        if matches!(c, Constraint::Free | Constraint::Margin) {
            let u1: f64 = rng.random();
            let u2: f64 = rng.random();
            n.pos.x += u1 * (2.0 * pr) - pr;
            n.pos.y += u2 * (2.0 * pr) - pr;
        }
    }
}
