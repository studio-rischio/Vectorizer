//! Nonlinear conjugate gradient with quadratic/blind line searches and knock-out stopping.
//!
//! [`Optimizer`] drives an [`Objective`] with Fletcher–Reeves CG and line search types 0
//! (quadratic, 3-point parabola) and 5 (blind/seeing scheme). The other line search types
//! (1–4) are not implemented and are rejected.

use crate::params::OptimizerSettings;
use crate::{Error, Result};

/// `|gg_old|` below which the Fletcher–Reeves ratio is taken as 0.
const CG_DENOM_EPS: f64 = 1e-30;
/// Blind steps move `0.8 ·` the averaged step length.
const BLIND_STEP_FACTOR: f64 = 0.8;
/// Unexposed setting: per-iteration eps shrink in the quadratic line search.
const QUAD_EPS_SHRINK: f64 = 0.5;
/// Unexposed setting (default 1): restore the start state between the probes
/// of a quadratic line search instead of moving back relatively.
const RESTORE_START_STATE: bool = true;

/// What the container asks for at the end of an iteration (end-of-iteration callbacks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IterationEvent {
    #[default]
    None,
    /// Steepest-descent restart, then `after_cg_reset(false)`.
    ForceCgReset,
    /// Re-evaluate and make the current potential the best.
    ResetBestYet,
}

/// The objective being minimised: state size, potential, gradient and hooks.
///
/// The optimizer owns the state vector `x`; every change is followed by [`after_move`]
/// (which may project `x` in place) before the next evaluation.
///
/// [`after_move`]: Objective::after_move
pub trait Objective {
    /// Number of state coordinates.
    fn dim(&self) -> usize;
    /// Constraint projection after every state change.
    fn after_move(&mut self, x: &mut [f64]);
    /// Total potential at `x`.
    fn potential(&mut self, x: &[f64]) -> f64;
    /// Gradient at `x` into `g` (overwritten).
    fn gradient(&mut self, x: &[f64], g: &mut [f64]);
    /// Called once per CG iteration after the line search. Errors abort the run
    /// (cancellation).
    fn end_of_iteration(&mut self, _x: &[f64], _iteration: u32) -> Result<IterationEvent> {
        Ok(IterationEvent::None)
    }
    /// Called after a CG restart. Returning `true` asks the optimizer to re-evaluate and reset
    /// its best potential.
    fn after_cg_reset(&mut self, _already_reset: bool) -> bool {
        false
    }
}

/// Line search selected by `cg_line_search_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineSearch {
    Quadratic,
    Blind,
}

/// Statistics of one CG run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CgReport {
    /// Completed CG iterations.
    pub iterations: u32,
    /// Steepest-descent restarts (periodic, non-descent and forced).
    pub resets: u32,
    /// Total quadratic line-search iterations.
    pub line_search_iterations: u32,
    /// Potential evaluations.
    pub evaluations: u64,
    /// Potential at the start, then after every line search.
    pub history: Vec<f64>,
    /// Final potential (re-evaluated at exit).
    pub final_potential: f64,
}

/// Conjugate-gradient optimizer for one phase's settings.
pub struct Optimizer {
    s: OptimizerSettings,
    line_search: LineSearch,
    /// Iteration counter.
    iter: u32,
    /// Current potential.
    f: f64,
    /// Best potential so far.
    f_best: f64,
    /// Signed total step of the last line search.
    total_step: f64,
    /// `max_i |d_i|`, refreshed per line search when `cg_max_step_size > 0`.
    max_dir: f64,
    /// Line-search probe size.
    eps: f64,
    /// Blind step length, EMA of seeing-step totals.
    blind_step: f64,
    /// Blind cycle counter.
    blind_counter: i32,
    /// CG direction.
    d: Vec<f64>,
    /// Current gradient.
    g: Vec<f64>,
    /// Stored state.
    stored: Vec<f64>,
    report: CgReport,
}

impl Optimizer {
    /// Validate the settings (line search type 0 or 5).
    pub fn new(settings: &OptimizerSettings) -> Result<Self> {
        let line_search = match settings.cg_line_search_type {
            0 => LineSearch::Quadratic,
            5 => LineSearch::Blind,
            n => {
                return Err(Error::InvalidParameter(format!(
                    "cg_line_search_type {n} is not supported (only 0 = quadratic and 5 = blind are usable)"
                )));
            }
        };
        Ok(Self {
            s: settings.clone(),
            line_search,
            iter: 0,
            f: 0.0,
            f_best: 0.0,
            total_step: 0.0,
            max_dir: 0.0,
            eps: settings.cg_max_eps,
            blind_step: 0.0,
            blind_counter: 0,
            d: Vec::new(),
            g: Vec::new(),
            stored: Vec::new(),
            report: CgReport::default(),
        })
    }

    /// Minimise `obj` starting from `x` (modified in place).
    ///
    /// There is no best-state restore at exit: the final iterate is kept.
    pub fn run(mut self, obj: &mut dyn Objective, x: &mut [f64]) -> Result<CgReport> {
        let n = obj.dim();
        if n == 0 || x.len() != n {
            return Err(Error::InvalidParameter(format!("optimizer: state of length {} for dimension {n}", x.len())));
        }
        self.iter = 0;
        self.eps = self.s.cg_max_eps;
        self.total_step = 0.0;
        self.blind_counter = 0;
        self.d = vec![0.0; n];
        self.g = vec![0.0; n];
        self.stored = vec![0.0; n];
        self.basic_cg(obj, x)?;
        self.f = self.eval(obj, x);
        self.report.final_potential = self.f;
        self.report.iterations = self.iter;
        Ok(self.report)
    }

    fn eval(&mut self, obj: &mut dyn Objective, x: &[f64]) -> f64 {
        self.report.evaluations += 1;
        obj.potential(x)
    }

    /// `x += t·d`, then `after_move`.
    fn step(&self, obj: &mut dyn Objective, x: &mut [f64], t: f64) {
        for (xi, di) in x.iter_mut().zip(&self.d) {
            *xi += t * di;
        }
        obj.after_move(x);
    }

    fn store_state(&mut self, x: &[f64]) {
        self.stored.copy_from_slice(x);
    }

    fn recall_state(&self, x: &mut [f64]) {
        x.copy_from_slice(&self.stored);
    }

    /// Re-evaluate: `f = f_best = potential(x)`.
    fn reset_best_yet(&mut self, obj: &mut dyn Objective, x: &[f64]) {
        self.f = self.eval(obj, x);
        self.f_best = self.f;
    }

    /// Notify the objective of a restart, plus the optional best-potential reset it triggers.
    fn after_cg_reset(&mut self, obj: &mut dyn Objective, x: &[f64], already_reset: bool) {
        if obj.after_cg_reset(already_reset) {
            self.reset_best_yet(obj, x);
        }
    }

    /// Fletcher–Reeves with restarts and knock-out stopping.
    fn basic_cg(&mut self, obj: &mut dyn Objective, x: &mut [f64]) -> Result<()> {
        let s = self.s.clone();
        self.f = self.eval(obj, x);
        obj.gradient(x, &mut self.g);
        for (d, g) in self.d.iter_mut().zip(&self.g) {
            *d = -g;
        }
        let mut gg_old: f64 = self.g.iter().map(|g| g * g).sum();
        self.f_best = self.f;
        self.report.history.push(self.f);
        let mut knock = 0;
        self.iter = 0;
        while (self.iter as i64) < s.cg_max_iter as i64 {
            self.f_best = self.f_best.min(self.f);
            self.line_search(obj, x);
            self.report.history.push(self.f);
            match obj.end_of_iteration(x, self.iter)? {
                IterationEvent::None => {}
                IterationEvent::ResetBestYet => self.reset_best_yet(obj, x),
                IterationEvent::ForceCgReset => {
                    // Forced restart: d = −(current gradient array), i.e. the gradient of the
                    // previous iterate (the new one has not been computed yet).
                    self.after_cg_reset(obj, x, false);
                    for (d, g) in self.d.iter_mut().zip(&self.g) {
                        *d = -g;
                    }
                    self.report.resets += 1;
                }
            }

            // Knock-out check against the best potential (not the previous one).
            let diff = self.f_best - self.f;
            let rel = if self.f_best > 0.0 { diff / self.f_best } else { 0.0 };
            if rel < s.cg_rel_tol || (0.0 <= diff && diff < s.cg_abs_tol) {
                let k = knock;
                knock += 1;
                if k >= s.cg_knock_out_count_down && (s.cg_min_iter as i64) < self.iter as i64 {
                    break;
                }
            } else {
                knock = 0;
            }

            obj.gradient(x, &mut self.g);
            let gg_new: f64 = self.g.iter().map(|g| g * g).sum();
            let beta = if gg_old.abs() >= CG_DENOM_EPS { gg_new / gg_old } else { 0.0 };
            let mut dg = 0.0;
            for (d, g) in self.d.iter_mut().zip(&self.g) {
                *d = beta * *d - g;
                dg += *d * g;
            }
            let periodic = s.cg_iter_for_restart > 0 && self.iter % s.cg_iter_for_restart as u32 == 0;
            if -dg <= 0.0 || periodic {
                self.after_cg_reset(obj, x, true);
                for (d, g) in self.d.iter_mut().zip(&self.g) {
                    *d = -g;
                }
                self.report.resets += 1;
            }
            self.iter += 1;
            gg_old = gg_new;
        }
        Ok(())
    }

    /// Line search dispatch.
    fn line_search(&mut self, obj: &mut dyn Objective, x: &mut [f64]) {
        if self.s.cg_max_step_size > 0.0 {
            self.max_dir = self.d.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        }
        match self.line_search {
            LineSearch::Quadratic => {
                self.quadratic_line_search(obj, x);
            }
            LineSearch::Blind => self.blind_line_search(obj, x),
        }
    }

    /// Quadratic line search. Returns `f_end − f_start`.
    fn quadratic_line_search(&mut self, obj: &mut dyn Objective, x: &mut [f64]) -> f64 {
        let s = &self.s;
        let (smax, maxd) = (s.cg_max_step_size, self.max_dir);
        let (min_eps, max_eps) = (s.cg_min_eps, s.cg_max_eps);
        let (rel_tol, max_it) = (s.cg_quad_line_srch_rel_tol, s.cg_quad_line_srch_max_iter);
        let (use_eps_from_step, step_fraction) = (s.cg_use_eps_from_step, s.cg_step_fraction);

        if smax > 0.0 && self.eps * maxd > smax {
            self.eps = smax / maxd;
        }
        let eps0 = self.eps;
        let f_start = self.f;
        let mut total = 0.0;
        let mut it = 0;
        loop {
            let f0 = self.f;
            let eps = self.eps;
            if RESTORE_START_STATE {
                self.store_state(x);
            }
            self.step(obj, x, eps);
            let f1 = self.eval(obj, x);
            self.step(obj, x, eps);
            let f2 = self.eval(obj, x);
            let a = (f0 - 2.0 * f1 + f2) / (2.0 * eps * eps);
            // Minimiser of the parabola, as an offset from the current position x0 + 2·eps·d.
            let mut t = 0.0;
            if a > 0.0 {
                t = -(2.0 * a * eps + (f2 - f0) / (2.0 * eps)) / (2.0 * a);
            }
            if smax > 0.0 {
                let lim = smax / maxd;
                t = t.max(-lim).min(lim);
            }
            let (f3, cmp) = if t != 0.0 {
                self.step(obj, x, t);
                let f3 = self.eval(obj, x);
                (f3, f3)
            } else {
                (f2, f0 + 1.0)
            };
            let best3 = f0.min(f1).min(f2);
            let (step, f_end) = if best3 <= cmp {
                let k = if f2 < f0.min(f1) {
                    2.0
                } else if f1 < f0 {
                    1.0
                } else {
                    0.0
                };
                let chosen = eps * k;
                if RESTORE_START_STATE {
                    self.recall_state(x);
                    self.step(obj, x, chosen);
                } else {
                    self.step(obj, x, -((t + 2.0 * eps) - chosen));
                }
                (chosen, self.eval(obj, x))
            } else {
                (t + 2.0 * eps, f3)
            };
            total += step;
            self.total_step = total;
            self.f = f_end;
            self.eps = clamp(self.eps * QUAD_EPS_SHRINK, min_eps, max_eps);
            it += 1;
            let improving = f0 != 0.0 && (f0 - f_end) / f0 > rel_tol;
            if !(improving && it < max_it) {
                break;
            }
        }
        self.eps = if use_eps_from_step { clamp(total.abs() * step_fraction, min_eps, max_eps) } else { eps0 };
        self.report.line_search_iterations += it as u32;
        self.f - f_start
    }

    /// Blind line search: `cg_num_seeing_steps` real line searches, then up
    /// to `cg_num_blind_steps` single probes of `0.8 · s` along `d`, `s` being an EMA of the
    /// seeing steps' totals. A failed blind probe restores the state and returns to seeing mode.
    fn blind_line_search(&mut self, obj: &mut dyn Objective, x: &mut [f64]) {
        let seeing = self.s.cg_num_seeing_steps;
        let period = self.s.cg_num_seeing_steps + self.s.cg_num_blind_steps;
        let f_prev = self.f;
        if period > 0 {
            self.blind_counter %= period;
        }
        if self.blind_counter >= seeing {
            self.store_state(x);
            let mut s_eff = self.blind_step;
            let smax = self.s.cg_max_step_size;
            if smax > 0.0 && s_eff * self.max_dir > smax {
                s_eff = smax / self.max_dir;
            }
            self.step(obj, x, BLIND_STEP_FACTOR * s_eff);
            self.f = self.eval(obj, x);
            if self.f > f_prev {
                self.recall_state(x);
                self.f = f_prev;
                self.blind_counter = 0;
            }
        }
        if self.blind_counter < seeing {
            self.quadratic_line_search(obj, x);
            let blend = self.s.cg_blind_blend_latest;
            self.blind_step =
                if self.iter == 0 { self.total_step } else { (1.0 - blend) * self.blind_step + blend * self.total_step };
        }
        self.blind_counter += 1;
    }
}

/// `v` clamped to `[lo, hi]`, lower bound first (no panic when `lo > hi`).
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}
