//! Settings → `EngineParams`.
//!
//! Every stage starts from a freshly loaded preset and then applies a handful of
//! overrides:
//!
//! * palette finding: always `classify`; `is_anti_aliased` = `use_palette_aa`
//!   (advanced) or `category == ArtworkBlended` (basic); in advanced mode the colour
//!   sensitivity picks the histogram switches;
//! * segmentation: basic mode = the category/quality preset, nothing else; advanced
//!   mode = `artwork_blended_medium` with the λ schedule from `12 − complexity`, `min_num_pixels`,
//!   the three-state AA-rejection field and the clustering flag;
//! * contour smoothing and Bézier fitting (one shared block): basic = the preset;
//!   advanced = `artwork_blended_medium` with the log-linear prior/length interpolation, the
//!   measurement type from `use_contour_aa`, the corner rules and the fitter thresholds from
//!   `12 − curve_complexity`.
//!
//! The slider formulas are computed in double precision and rounded to `float` before being
//! stored in a double slot; [`as_float`] performs that rounding.

use crate::params::{EngineParams, Preset};
use crate::settings::{AdvancedSettings, ImageCategory, Quality};
use crate::{Error, Result};

/// The configuration a stage's parameters are derived from: basic (preset by category and
/// quality) or advanced (sliders over `artwork_blended_medium`).
#[derive(Clone, Debug, PartialEq)]
pub enum ModeConfig {
    Basic { category: ImageCategory, quality: Quality },
    Advanced(AdvancedSettings),
}

/// The two switches of the segmenter that are not preset parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentFlags {
    /// Reject anti-aliasing artefacts (shadow segments).
    pub aa_rejection: bool,
    /// Cluster segment colours.
    pub cluster_colors: bool,
}

impl Default for SegmentFlags {
    /// Both switches on, which basic mode never overrides.
    fn default() -> Self {
        Self { aa_rejection: true, cluster_colors: true }
    }
}

/// `prior_strengths_min` (non-AA), per phase.
pub const PRIOR_STRENGTHS_MIN: [f64; 3] = [0.05, 0.01, 0.45];
/// `prior_strengths_max` (non-AA).
pub const PRIOR_STRENGTHS_MAX: [f64; 3] = [20.0, 20.0, 20.0];
/// `prior_strengths_min_aa`.
pub const PRIOR_STRENGTHS_MIN_AA: [f64; 3] = [0.05, 0.01, 0.45];
/// `prior_strengths_max_aa`.
pub const PRIOR_STRENGTHS_MAX_AA: [f64; 3] = [10.0, 10.0, 10.0];
/// `length_penalty_weights_min` (non-AA).
pub const LENGTH_PENALTY_WEIGHTS_MIN: [f64; 3] = [0.5, 0.5, 0.5];
/// `length_penalty_weights_max` (non-AA).
pub const LENGTH_PENALTY_WEIGHTS_MAX: [f64; 3] = [40.0, 40.0, 40.0];
/// `length_penalty_weights_min_aa`.
pub const LENGTH_PENALTY_WEIGHTS_MIN_AA: [f64; 3] = [0.25, 0.05, 0.005];
/// `length_penalty_weights_max_aa`.
pub const LENGTH_PENALTY_WEIGHTS_MAX_AA: [f64; 3] = [10.0, 1.0, 1.0];

/// `ln(400) / 11`, the λ_final exponent step.
pub const LAMBDA_FINAL_STEP: f64 = 0.5446785951916348;
/// `ln(200) / 11`, the stat_thresh_final exponent step.
pub const STAT_THRESH_FINAL_STEP: f64 = 0.4816652151407306;

/// Round a double to `float` precision.
#[inline]
pub fn as_float(v: f64) -> f64 {
    v as f32 as f64
}

/// `12 − c` for a 1..=12 slider.
fn twelve_minus(c: u8) -> f64 {
    12.0 - f64::from(c)
}

/// `lambda_pre = lambda_initial = float((k + 1) · 1e-4)`, `k = 12 − complexity`.
pub fn lambda_pre(segmentation_complexity: u8) -> f64 {
    as_float((twelve_minus(segmentation_complexity) + 1.0) * 0.0001)
}

/// `lambda_final = float(exp(k · ln(400)/11) · 0.05)`, `k = 12 − complexity`.
pub fn lambda_final(segmentation_complexity: u8) -> f64 {
    as_float((twelve_minus(segmentation_complexity) * LAMBDA_FINAL_STEP).exp() * 0.05)
}

/// Log-linear interpolation from `min` at `s = 1` to `max` at `s = 12`:
/// `float(min · exp(ln(max/min)/11 · (s − 1)))`.
pub fn log_linear(min: f64, max: f64, s: u8) -> f64 {
    as_float(min * ((max / min).ln() / 11.0 * (f64::from(s) - 1.0)).exp())
}

/// Smoothing prior strengths for smoothness `s` (per phase).
pub fn prior_strengths(s: u8, aa: bool) -> [f64; 3] {
    let (lo, hi) = if aa { (PRIOR_STRENGTHS_MIN_AA, PRIOR_STRENGTHS_MAX_AA) } else { (PRIOR_STRENGTHS_MIN, PRIOR_STRENGTHS_MAX) };
    std::array::from_fn(|i| log_linear(lo[i], hi[i], s))
}

/// Length penalty weights for smoothness `s` (per phase).
pub fn length_penalty_weights(s: u8, aa: bool) -> [f64; 3] {
    let (lo, hi) = if aa {
        (LENGTH_PENALTY_WEIGHTS_MIN_AA, LENGTH_PENALTY_WEIGHTS_MAX_AA)
    } else {
        (LENGTH_PENALTY_WEIGHTS_MIN, LENGTH_PENALTY_WEIGHTS_MAX)
    };
    std::array::from_fn(|i| log_linear(lo[i], hi[i], s))
}

/// `stat_thresh_initial = float((k + 1) · 1e-4)`, `k = 12 − curve_complexity`.
pub fn stat_thresh_initial(curve_complexity: u8) -> f64 {
    as_float((twelve_minus(curve_complexity) + 1.0) * 0.0001)
}

/// `stat_thresh_final = float(exp(k · ln(200)/11) · 0.1)`, `k = 12 − curve_complexity`.
pub fn stat_thresh_final(curve_complexity: u8) -> f64 {
    as_float((twelve_minus(curve_complexity) * STAT_THRESH_FINAL_STEP).exp() * 0.1)
}

/// Check the slider ranges of the advanced settings.
pub fn validate_advanced(a: &AdvancedSettings) -> Result<()> {
    let slider = |name: &str, v: u8| {
        if (1..=12).contains(&v) { Ok(()) } else { Err(Error::InvalidParameter(format!("{name} must be in 1..=12, got {v}"))) }
    };
    slider("segmentation_complexity", a.segmentation_complexity)?;
    slider("contour_smoothness", a.contour_smoothness)?;
    slider("curve_complexity", a.curve_complexity)?;
    if a.color_sensitivity > 2 {
        return Err(Error::InvalidParameter(format!("color_sensitivity must be 0..=2, got {}", a.color_sensitivity)));
    }
    if a.anti_aliasing_rejection > 2 {
        return Err(Error::InvalidParameter(format!("anti_aliasing_rejection must be 0..=2, got {}", a.anti_aliasing_rejection)));
    }
    if a.min_num_pixels > i32::MAX as u32 {
        return Err(Error::InvalidParameter(format!("min_num_pixels too large: {}", a.min_num_pixels)));
    }
    Ok(())
}

/// Stage 1 (palette finding).
pub fn palette_params(mode: &ModeConfig) -> Result<EngineParams> {
    let mut p = EngineParams::preset(Preset::PALETTE_FINDING)?;
    match mode {
        ModeConfig::Basic { category, .. } => p.is_anti_aliased = *category == ImageCategory::ArtworkBlended,
        ModeConfig::Advanced(a) => {
            validate_advanced(a)?;
            p.is_anti_aliased = a.use_palette_aa;
            (p.use_16_hist_bins, p.use_26_connected_peaks) = match a.color_sensitivity {
                0 => (true, false),
                1 => (true, true),
                _ => (false, true),
            };
        }
    }
    Ok(p)
}

/// Stage 2 (segmentation): parameters plus the two [`SegmentFlags`] switches.
pub fn segment_params(mode: &ModeConfig) -> Result<(EngineParams, SegmentFlags)> {
    match mode {
        ModeConfig::Basic { category, quality } => {
            Ok((EngineParams::preset(Preset::for_category(*category, *quality))?, SegmentFlags::default()))
        }
        ModeConfig::Advanced(a) => {
            validate_advanced(a)?;
            let mut p = EngineParams::preset(Preset::ADVANCED_BASE)?;
            let pre = lambda_pre(a.segmentation_complexity);
            p.lambda_pre = pre;
            p.lambda_initial = pre;
            p.lambda_final = lambda_final(a.segmentation_complexity);
            p.min_num_pixels = a.min_num_pixels as i32;
            let (aa_rejection, is_aa) = match a.anti_aliasing_rejection {
                0 => (true, true),
                1 => (false, true),
                _ => (false, false),
            };
            p.is_anti_aliased = is_aa;
            Ok((p, SegmentFlags { aa_rejection, cluster_colors: a.cluster_colors }))
        }
    }
}

/// Stages 3 and 4 (contour smoothing and Bézier fitting share one block).
pub fn smooth_fit_params(mode: &ModeConfig) -> Result<EngineParams> {
    match mode {
        ModeConfig::Basic { category, quality } => EngineParams::preset(Preset::for_category(*category, *quality)),
        ModeConfig::Advanced(a) => {
            validate_advanced(a)?;
            let mut p = EngineParams::preset(Preset::ADVANCED_BASE)?;
            let (s, aa) = (a.contour_smoothness, a.use_contour_aa);
            p.measurement_types = [i32::from(aa); 3];
            p.prior_types = [3; 3];
            p.prior_strengths = prior_strengths(s, aa);
            p.length_penalty_weights = length_penalty_weights(s, aa);
            p.do_puncture_corners = [false; 3];
            p.is_enabled = [true; 3];
            if a.detect_sharp_corners {
                p.do_puncture_corners[1] = true;
            } else {
                p.is_enabled[1] = false;
            }
            p.stat_thresh_initial = stat_thresh_initial(a.curve_complexity);
            p.stat_thresh_final = stat_thresh_final(a.curve_complexity);
            p.is_anti_aliased = aa;
            Ok(p)
        }
    }
}

/// The smoothing-relevant view of the stage-3/4 parameters: the fitter fields are blanked
/// so that a curve-complexity change does not re-run the smoother (dirty-tracking key).
pub(crate) fn smoothing_key(p: &EngineParams) -> EngineParams {
    let mut k = p.clone();
    k.bezier_max_iterations = 0;
    k.stat_thresh_initial = 0.0;
    k.stat_thresh_final = 0.0;
    k
}

/// The fitter-relevant view of the stage-3/4 parameters (dirty-tracking key).
pub(crate) fn fitting_key(p: &EngineParams) -> (i32, u64, u64) {
    (p.bezier_max_iterations, p.stat_thresh_initial.to_bits(), p.stat_thresh_final.to_bits())
}
