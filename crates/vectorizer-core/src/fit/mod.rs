//! Stage 6: cubic Bézier fitting per boundary run.
//!
//! Each region loop is split into runs at breakpoints, every run is segmented by a greedy
//! merge/swap over unit-edge fragments with an annealed SSE threshold, and every final fragment
//! is fitted once by closed-form regularised least squares with its ends pinned.
//!
//! # Breakpoints
//! A curve never crosses a node that is
//! * `NodeKind::Hard` or `NodeKind::Border` (junctions, image corners, border junctions),
//! * the end node of an element with `flags & 1` (punctured corner, set by the smoother), in
//!   any region, or
//! * visited more than once by the same loop (a diagonal pinch; treating it as a breakpoint
//!   keeps the outline well formed).
//!
//! # Shared boundaries
//! The node state machine is global: the first region (in region order)
//! whose loop reaches a free run segments and fits it, marking its keepers and interior nodes.
//! Every later region sees those nodes as already claimed, so both sides of a shared boundary
//! get the same breakpoints, and the curve is stored once and emitted mirrored (`from`/`to` in
//! the region's own traversal order, `c1`/`c2` swapped), so both sides are bit-identical.
//!
//! # Closed loops without breakpoints
//! Such a run starts at the loop position holding the lowest node id, which does not depend on
//! where the tracer happened to start the loop.
//!
//! # Lines
//! By default ([`run`]) a [`Curve::Line`] is emitted only between adjacent keepers (a span
//! with no interior node). Every span with an interior node is a [`Curve::Cubic`], including
//! the chord-as-cubic of spans with 1–2 interior points and flat cubics on straight runs.
//!
//! [`FitOptions::simplify_straight_cubics`] (off by default, via [`run_with`]) additionally
//! emits a `Line` for chord-as-cubic spans and for cubics whose control points both lie
//! within [`STRAIGHT_TOL`] of the chord segment.
//!
//! The computation is serial: the claim order of shared runs depends on region order.

mod bezier;
#[cfg(test)]
mod tests;

pub use bezier::{ANNEAL_FRACTION, RIDGE, SpanFit, anneal_schedule, eval_cubic, fit_span, segment_run};

use crate::params::EngineParams;
use crate::progress::Stage;
use crate::types::{Curve, NodeId, NodeKind, Vec2, VectorGraph};
use crate::{Error, Progress, Result};

/// Control points closer than this (pixels) to the chord segment make a fitted cubic a line.
/// The curve then deviates from the chord by at most `0.75 · STRAIGHT_TOL`.
pub const STRAIGHT_TOL: f64 = 0.01;

/// Fitter-private node state. `Free` is unclaimed, `Interior` is a
/// node inside a fitted span (curve index valid), `Fixed` is a hard breakpoint, run bound or
/// keeper chosen by merge/swap (treated alike once set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeState {
    Free,
    Interior(u32),
    Fixed,
}

/// One fitted keeper-to-keeper span, stored once in the traversal order of the region that
/// fitted it.
#[derive(Clone, Copy, Debug)]
struct StoredCurve {
    from: NodeId,
    /// First interior node (orientation check).
    second: NodeId,
    /// Last interior node (orientation check for the mirrored side).
    penultimate: NodeId,
    to: NodeId,
    c1: Vec2,
    c2: Vec2,
    line: bool,
}

/// Fitter options beyond the preset. `Default` is the standard behaviour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FitOptions {
    /// Emit [`Curve::Line`] instead of a
    /// cubic for spans fitted as the chord (1–2 interior points) and for cubics whose control
    /// points are within [`STRAIGHT_TOL`] of the chord. Changes the exported command structure
    /// (`L` instead of `C`); the geometry moves by at most `0.75·STRAIGHT_TOL`.
    pub simplify_straight_cubics: bool,
}

/// Fill `Region::curves` for every region (previous curves are replaced).
/// Same as [`run_with`] with `FitOptions::default()`.
pub fn run(graph: &mut VectorGraph, params: &EngineParams, progress: &dyn Progress) -> Result<()> {
    run_with(graph, params, FitOptions::default(), progress)
}

/// [`run`] with explicit [`FitOptions`].
pub fn run_with(graph: &mut VectorGraph, params: &EngineParams, opts: FitOptions, progress: &dyn Progress) -> Result<()> {
    report(progress, 0.0)?;
    let schedule = anneal_schedule(params.bezier_max_iterations, params.stat_thresh_initial, params.stat_thresh_final);
    let mut states = initial_states(graph);
    let mut curves: Vec<StoredCurve> = Vec::new();

    let nr = graph.regions.len();
    for ri in 0..nr {
        segment_region(graph, ri, &schedule, opts, &mut states, &mut curves);
        if ri % 4 == 0 {
            report(progress, 0.9 * (ri + 1) as f32 / nr as f32)?;
        }
    }
    for ri in 0..nr {
        let out = build_references(graph, ri, &states, &curves)?;
        graph.regions[ri].curves = out;
    }
    report(progress, 1.0)
}

fn report(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Fit, frac) { Ok(()) } else { Err(Error::Cancelled) }
}

/// Initial node states: every breakpoint starts `Fixed`.
fn initial_states(graph: &VectorGraph) -> Vec<NodeState> {
    let mut states: Vec<NodeState> = graph
        .nodes
        .iter()
        .map(|n| match n.kind {
            NodeKind::Hard | NodeKind::Border => NodeState::Fixed,
            NodeKind::Interior => NodeState::Free,
        })
        .collect();
    let mut seen = vec![u32::MAX; graph.nodes.len()];
    for (ri, r) in graph.regions.iter().enumerate() {
        for (&node, e) in r.loop_nodes.iter().zip(&r.elements) {
            if e.flags & 1 != 0 {
                states[node as usize] = NodeState::Fixed;
            }
        }
        for &node in &r.loop_nodes {
            if seen[node as usize] == ri as u32 {
                states[node as usize] = NodeState::Fixed;
            }
            seen[node as usize] = ri as u32;
        }
    }
    states
}

/// Segment one region: find each maximal free run and select its keepers.
fn segment_region(
    graph: &VectorGraph,
    ri: usize,
    schedule: &[f64],
    opts: FitOptions,
    states: &mut [NodeState],
    curves: &mut Vec<StoredCurve>,
) {
    let lp = &graph.regions[ri].loop_nodes;
    let n = lp.len();
    if n < 3 {
        return;
    }
    let ni = n as i64;
    let node = |p: i64| lp[p.rem_euclid(ni) as usize];
    for i in 0..n {
        if states[lp[i] as usize] != NodeState::Free {
            continue;
        }
        let mut a = follow_free(lp, i, -1, states) as i64;
        let mut b = follow_free(lp, i, 1, states) as i64;
        if a == b && states[node(a) as usize] == NodeState::Free {
            // Whole loop free: one closed run starting at the lowest node id.
            a = (0..n).min_by_key(|&p| lp[p]).expect("non-empty loop") as i64;
            b = a;
        }
        // make b > a
        b -= ni;
        while b <= a {
            b += ni;
        }
        select_keepers(graph, lp, (a, b), schedule, opts, states, curves);
    }
}

/// The loop position of the first node walking
/// from `p` in `dir` that is not free, or `p` if the walk wraps around.
fn follow_free(lp: &[NodeId], p: usize, dir: i64, states: &[NodeState]) -> usize {
    let n = lp.len() as i64;
    let start = lp[p];
    let mut q = n + dir + p as i64;
    loop {
        let pos = q.rem_euclid(n) as usize;
        let node = lp[pos];
        if node == start {
            return pos;
        }
        q += dir;
        if states[node as usize] != NodeState::Free {
            return pos;
        }
    }
}

/// Select keepers and fit every final fragment of the run `[a, b]`.
///
/// Fitting here instead of in a later pass is equivalent: node positions do not change, and the
/// first region that reaches a run is the one that segments it.
fn select_keepers(
    graph: &VectorGraph,
    lp: &[NodeId],
    (a, b): (i64, i64),
    schedule: &[f64],
    opts: FitOptions,
    states: &mut [NodeState],
    curves: &mut Vec<StoredCurve>,
) {
    let ni = lp.len() as i64;
    let node = |p: i64| lp[p.rem_euclid(ni) as usize];
    let pts: Vec<Vec2> = (a..=b).map(|p| graph.node(node(p)).pos).collect();
    for (start, len) in segment_run(&pts, schedule) {
        let s = a + start as i64;
        states[node(s) as usize] = NodeState::Fixed;
        if len < 2 {
            continue;
        }
        let fit = fit_span(&pts[start..=start + len]);
        let idx = curves.len() as u32;
        let (from, to) = (node(s), node(s + len as i64));
        let line = opts.simplify_straight_cubics && from != to && (fit.interior <= 2 || is_straight(&fit));
        curves.push(StoredCurve {
            from,
            second: node(s + 1),
            penultimate: node(s + len as i64 - 1),
            to,
            c1: fit.c1,
            c2: fit.c2,
            line,
        });
        for q in 1..len as i64 {
            states[node(s + q) as usize] = NodeState::Interior(idx);
        }
    }
    states[node(a) as usize] = NodeState::Fixed;
    states[node(b) as usize] = NodeState::Fixed;
}

/// Both control points within [`STRAIGHT_TOL`] of the chord segment.
fn is_straight(f: &SpanFit) -> bool {
    let d = f.p3 - f.p0;
    let len2 = d.norm2();
    let dist2 = |c: Vec2| {
        let u = if len2 > 0.0 { ((c - f.p0).dot(d) / len2).clamp(0.0, 1.0) } else { 0.0 };
        (c - (f.p0 + d * u)).norm2()
    };
    let tol2 = STRAIGHT_TOL * STRAIGHT_TOL;
    dist2(f.c1) <= tol2 && dist2(f.c2) <= tol2
}

/// Build one region's outline as lines and (possibly mirrored) cubics in loop order, starting at
/// the last non-interior position `≤ 0` (cyclically).
fn build_references(graph: &VectorGraph, ri: usize, states: &[NodeState], curves: &[StoredCurve]) -> Result<Vec<Curve>> {
    let lp = &graph.regions[ri].loop_nodes;
    let n = lp.len();
    if n < 3 {
        return Ok(Vec::new());
    }
    let ni = n as i64;
    let node = |p: i64| lp[p.rem_euclid(ni) as usize];
    let interior = |p: i64| match states[node(p) as usize] {
        NodeState::Interior(c) => Some(c),
        _ => None,
    };
    let err = |msg: String| Error::Stage { stage: Stage::Fit, msg: format!("region {ri}: {msg}") };
    let s = (0..ni).map(|k| -k).find(|&p| interior(p).is_none()).ok_or_else(|| err("loop has no keeper".into()))?;
    let mut out = Vec::new();
    let mut p = s;
    while p < s + ni {
        let cur = node(p);
        let Some(ci) = interior(p + 1) else {
            out.push(Curve::Line { from: cur, to: node(p + 1) });
            p += 1;
            continue;
        };
        let mut q = p + 1;
        while let Some(c) = interior(q) {
            if c != ci {
                return Err(err(format!("curve {ci} runs into curve {c} without a keeper")));
            }
            q += 1;
        }
        let end = node(q);
        let c = &curves[ci as usize];
        let forward = c.from == cur && c.second == node(p + 1) && c.to == end;
        let reversed = c.to == cur && c.penultimate == node(p + 1) && c.from == end;
        if !forward && !reversed {
            return Err(err(format!("curve {ci} does not match the loop between nodes {cur} and {end}")));
        }
        out.push(if c.line {
            Curve::Line { from: cur, to: end }
        } else if forward {
            Curve::Cubic { from: cur, to: end, c1: c.c1, c2: c.c2 }
        } else {
            Curve::Cubic { from: cur, to: end, c1: c.c2, c2: c.c1 }
        });
        p = q;
    }
    Ok(out)
}
