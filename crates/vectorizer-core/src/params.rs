//! Engine parameters: the embedded preset files and their typed form.
//!
//! The struct layout is fixed. Field names equal the preset-file names
//! (`presets/artwork_crisp_high.txt`).

use crate::settings::{ImageCategory, Quality};
use crate::{Error, Result};

/// The embedded engine presets, numbered as `Shared::image_type_code`: ten base presets
/// plus three Very High presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Preset {
    ArtworkCrispLow = 0,
    ArtworkCrispMedium = 1,
    ArtworkCrispHigh = 2,
    ArtworkBlendedLow = 3,
    ArtworkBlendedMedium = 4,
    ArtworkBlendedHigh = 5,
    PhotoLow = 6,
    PhotoMedium = 7,
    PhotoHigh = 8,
    Classify = 9,
    /// `artwork_crisp_high` with the three values that vary across
    /// low/medium/high continued one step (`lambda_final` 1, 0.5, 0.1 → 0.05; `min_num_pixels`
    /// 4, 4, 3 → 1; `stat_thresh_final` 0.7, 0.6, 0.5 → 0.25). Tuned by eye.
    ArtworkCrispVeryHigh = 10,
    /// `artwork_blended_high` with `lambda_final` 0.1 → 0.05 and
    /// `stat_thresh_final` 0.2 → 0.1 (it already has no noise reduction and no minimum
    /// segment size).
    ArtworkBlendedVeryHigh = 11,
    /// `photo_high` with no noise reduction (`reduce_noise_order`
    /// 3, 2, 1 → 0), `lambda_final` 0.1 → 0.05, `min_num_pixels` 7 → 3 and
    /// `stat_thresh_final` 0.5 → 0.25.
    PhotoVeryHigh = 12,
}

impl Preset {
    pub const ALL: [Preset; 13] = [
        Preset::ArtworkCrispLow, Preset::ArtworkCrispMedium, Preset::ArtworkCrispHigh,
        Preset::ArtworkBlendedLow, Preset::ArtworkBlendedMedium, Preset::ArtworkBlendedHigh,
        Preset::PhotoLow, Preset::PhotoMedium, Preset::PhotoHigh,
        Preset::Classify,
        Preset::ArtworkCrispVeryHigh, Preset::ArtworkBlendedVeryHigh, Preset::PhotoVeryHigh,
    ];

    /// The embedded preset text.
    pub fn text(self) -> &'static str {
        match self {
            Preset::ArtworkCrispLow => include_str!("../presets/artwork_crisp_low.txt"),
            Preset::ArtworkCrispMedium => include_str!("../presets/artwork_crisp_medium.txt"),
            Preset::ArtworkCrispHigh => include_str!("../presets/artwork_crisp_high.txt"),
            Preset::ArtworkBlendedLow => include_str!("../presets/artwork_blended_low.txt"),
            Preset::ArtworkBlendedMedium => include_str!("../presets/artwork_blended_medium.txt"),
            Preset::ArtworkBlendedHigh => include_str!("../presets/artwork_blended_high.txt"),
            Preset::PhotoLow => include_str!("../presets/photo_low.txt"),
            Preset::PhotoMedium => include_str!("../presets/photo_medium.txt"),
            Preset::PhotoHigh => include_str!("../presets/photo_high.txt"),
            Preset::Classify => include_str!("../presets/classify.txt"),
            Preset::ArtworkCrispVeryHigh => include_str!("../presets/artwork_crisp_very_high.txt"),
            Preset::ArtworkBlendedVeryHigh => include_str!("../presets/artwork_blended_very_high.txt"),
            Preset::PhotoVeryHigh => include_str!("../presets/photo_very_high.txt"),
        }
    }
}

/// Conjugate-gradient settings for one contour-smoother phase (`ContourSmoother::phase_N.cg_*`).
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerSettings {
    pub cg_line_search_type: i32,
    pub cg_iter_for_restart: i32,
    pub cg_min_iter: i32,
    pub cg_max_iter: i32,
    pub cg_knock_out_count_down: i32,
    pub cg_use_eps_from_step: bool,
    pub cg_quad_line_srch_max_iter: i32,
    pub cg_min_eps: f64,
    pub cg_max_eps: f64,
    pub cg_step_fraction: f64,
    pub cg_rel_tol: f64,
    pub cg_abs_tol: f64,
    pub cg_quad_line_srch_rel_tol: f64,
    pub cg_max_step_size: f64,
    pub cg_num_blind_steps: i32,
    pub cg_num_seeing_steps: i32,
    pub cg_blind_blend_latest: f64,
}

/// All engine parameters of one preset. One struct, flat, named exactly as in the preset files.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineParams {
    // Shared
    pub is_anti_aliased: bool,
    pub image_type_code: i32,
    // Preprocessor
    pub filter_type: i32,
    pub reduce_noise_order: i32,
    // PaletteFinder
    pub cost_per_color: f64,
    pub use_16_hist_bins: bool,
    pub use_26_connected_peaks: bool,
    // EdgeImage
    pub edge_weight_scale: f64,
    pub edge_weight_floor: f64,
    // Segmenter
    pub max_iterations: i32,
    pub lambda_pre: f64,
    pub lambda_initial: f64,
    pub lambda_final: f64,
    pub min_num_pixels: i32,
    pub num_iter_btwn_renum: i32,
    pub rise_fraction: f64,
    pub size_penalty_weight: f64,
    pub size_penalty_power: f64,
    pub use_over_seg_diag_extr: bool,
    // SubPixelSegmenter
    pub sub_lambda_f: f64,
    pub sub_beach_lambda_f: f64,
    pub sub_color_cluster_margin: f64,
    pub sub_use_connected_24_iteration: bool,
    // SuperPixelSegmenter (unused by the pipeline; kept so every preset key has a field)
    pub super_lambda_f: f64,
    pub super_use_connected_24_iteration: bool,
    // SubPixelSegmentation
    pub sub_self_weight_eps: f64,
    pub sub_self_weight_penalty_low: f64,
    pub sub_self_weight_penalty_high: f64,
    // SuperPixels (unused by the pipeline)
    pub super_self_weight_eps: f64,
    pub super_self_weight_penalty_low: f64,
    pub super_self_weight_penalty_high: f64,
    // FlowField (unused by the pipeline)
    pub affinity_cost_scale: f64,
    // ContourSmoother, per phase 0..3
    pub measurement_types: [i32; 3],
    pub optimizer_type: [i32; 3],
    pub prior_types: [i32; 3],
    pub prior_strengths: [f64; 3],
    pub length_penalty_weights: [f64; 3],
    pub do_puncture_corners: [bool; 3],
    pub is_enabled: [bool; 3],
    pub length_barrier_weight: f64,
    pub air_pressure_weight: f64,
    pub perturbation_range: f64,
    pub puncture_flatness_thresh: f64,
    pub puncture_corner_thresh: f64,
    pub anti_inv_pot_meas_scale: f64,
    pub anti_inv_pot_prior_scale: f64,
    pub phases: [OptimizerSettings; 3],
    // BezierFitter
    pub bezier_max_iterations: i32,
    pub stat_thresh_initial: f64,
    pub stat_thresh_final: f64,
}


impl Preset {
    /// File name of the embedded preset (`artwork_crisp_high`, ...), without `.txt`.
    pub fn file_name(self) -> &'static str {
        match self {
            Preset::ArtworkCrispLow => "artwork_crisp_low",
            Preset::ArtworkCrispMedium => "artwork_crisp_medium",
            Preset::ArtworkCrispHigh => "artwork_crisp_high",
            Preset::ArtworkBlendedLow => "artwork_blended_low",
            Preset::ArtworkBlendedMedium => "artwork_blended_medium",
            Preset::ArtworkBlendedHigh => "artwork_blended_high",
            Preset::PhotoLow => "photo_low",
            Preset::PhotoMedium => "photo_medium",
            Preset::PhotoHigh => "photo_high",
            Preset::Classify => "classify",
            Preset::ArtworkCrispVeryHigh => "artwork_crisp_very_high",
            Preset::ArtworkBlendedVeryHigh => "artwork_blended_very_high",
            Preset::PhotoVeryHigh => "photo_very_high",
        }
    }

    /// Preset loaded in basic mode for a user category and quality.
    pub fn for_category(category: ImageCategory, quality: Quality) -> Preset {
        use ImageCategory::*;
        use Quality::*;
        match (category, quality) {
            (Photograph, VeryHigh) => Preset::PhotoVeryHigh,
            (ArtworkBlended, VeryHigh) => Preset::ArtworkBlendedVeryHigh,
            (ArtworkCrisp, VeryHigh) => Preset::ArtworkCrispVeryHigh,
            (Photograph, High) => Preset::PhotoHigh,
            (Photograph, Medium) => Preset::PhotoMedium,
            (Photograph, Low) => Preset::PhotoLow,
            (ArtworkBlended, High) => Preset::ArtworkBlendedHigh,
            (ArtworkBlended, Medium) => Preset::ArtworkBlendedMedium,
            (ArtworkBlended, Low) => Preset::ArtworkBlendedLow,
            (ArtworkCrisp, High) => Preset::ArtworkCrispHigh,
            (ArtworkCrisp, Medium) => Preset::ArtworkCrispMedium,
            (ArtworkCrisp, Low) => Preset::ArtworkCrispLow,
        }
    }

    /// Preset every advanced-mode run starts from.
    pub const ADVANCED_BASE: Preset = Preset::ArtworkBlendedMedium;
    /// Preset loaded for the palette-finding / classification stage.
    pub const PALETTE_FINDING: Preset = Preset::Classify;
}

impl EngineParams {
    /// Parse one of the embedded presets.
    pub fn preset(p: Preset) -> Result<EngineParams> {
        parse_preset(p.text())
    }
}

// ---------------------------------------------------------------- parser

/// Convert a parsed number to the target field type, rejecting values that do not fit.
trait FromValue: Sized {
    fn from_value(v: f64) -> std::result::Result<Self, String>;
    fn to_value(&self) -> f64;
}

impl FromValue for f64 {
    fn from_value(v: f64) -> std::result::Result<Self, String> {
        Ok(v)
    }
    fn to_value(&self) -> f64 {
        *self
    }
}

impl FromValue for i32 {
    fn from_value(v: f64) -> std::result::Result<Self, String> {
        if v.fract() == 0.0 && v >= i32::MIN as f64 && v <= i32::MAX as f64 {
            Ok(v as i32)
        } else {
            Err(format!("expected an integer, got {v}"))
        }
    }
    fn to_value(&self) -> f64 {
        *self as f64
    }
}

/// Flags are integers in the files; the engine tests them for non-zero. Only 0/1 are accepted.
impl FromValue for bool {
    fn from_value(v: f64) -> std::result::Result<Self, String> {
        match v {
            0.0 => Ok(false),
            1.0 => Ok(true),
            _ => Err(format!("expected 0 or 1, got {v}")),
        }
    }
    fn to_value(&self) -> f64 {
        if *self { 1.0 } else { 0.0 }
    }
}

fn set_scalar<T: FromValue>(place: &mut T, vals: &[f64]) -> std::result::Result<(), String> {
    let [v] = vals else { return Err(format!("expected 1 value, got {}", vals.len())) };
    *place = T::from_value(*v)?;
    Ok(())
}

fn set_triple<T: FromValue>(place: &mut [T; 3], vals: &[f64]) -> std::result::Result<(), String> {
    let [a, b, c] = vals else { return Err(format!("expected 3 values, got {}", vals.len())) };
    *place = [T::from_value(*a)?, T::from_value(*b)?, T::from_value(*c)?];
    Ok(())
}

/// Generates, for a list of `"key" => field` pairs on a struct:
/// * `$keys`: the list of keys,
/// * `$set(&mut S, key, &[f64]) -> Option<Result<(), String>>` (`None` = unknown key),
/// * `$get(&S, key) -> Option<Vec<f64>>` (used by the round-trip test).
///
/// `scalar` fields take exactly one value, `triple` fields exactly three.
macro_rules! field_table {
    ($S:ty, $keys:ident, $set:ident, $get:ident;
     $( $kind:ident $key:literal => $field:ident ),* $(,)?) => {
        const $keys: &[&str] = &[$($key),*];

        fn $set(p: &mut $S, key: &str, vals: &[f64]) -> Option<std::result::Result<(), String>> {
            match key {
                $( $key => Some(field_table!(@set $kind, p.$field, vals)), )*
                _ => None,
            }
        }

        #[cfg_attr(not(test), allow(dead_code))]
        fn $get(p: &$S, key: &str) -> Option<Vec<f64>> {
            match key {
                $( $key => Some(field_table!(@get $kind, p.$field)), )*
                _ => None,
            }
        }
    };
    (@set scalar, $place:expr, $vals:ident) => { set_scalar(&mut $place, $vals) };
    (@set triple, $place:expr, $vals:ident) => { set_triple(&mut $place, $vals) };
    (@get scalar, $place:expr) => { vec![$place.to_value()] };
    (@get triple, $place:expr) => { $place.iter().map(FromValue::to_value).collect() };
}

field_table! { EngineParams, ENGINE_KEYS, set_engine, get_engine;
    scalar "Shared::is_anti_aliased" => is_anti_aliased,
    scalar "Shared::image_type_code" => image_type_code,
    scalar "Preprocessor::filter_type" => filter_type,
    scalar "Preprocessor::reduce_noise_order" => reduce_noise_order,
    scalar "PaletteFinder::cost_per_color" => cost_per_color,
    scalar "PaletteFinder::use_16_hist_bins" => use_16_hist_bins,
    scalar "PaletteFinder::use_26_connected_peaks" => use_26_connected_peaks,
    scalar "EdgeImage::edge_weight_scale" => edge_weight_scale,
    scalar "EdgeImage::edge_weight_floor" => edge_weight_floor,
    scalar "Segmenter::max_iterations" => max_iterations,
    scalar "Segmenter::lambda_pre" => lambda_pre,
    scalar "Segmenter::lambda_initial" => lambda_initial,
    scalar "Segmenter::lambda_final" => lambda_final,
    scalar "Segmenter::min_num_pixels" => min_num_pixels,
    scalar "Segmenter::num_iter_btwn_renum" => num_iter_btwn_renum,
    scalar "Segmenter::rise_fraction" => rise_fraction,
    scalar "Segmenter::size_penalty_weight" => size_penalty_weight,
    scalar "Segmenter::size_penalty_power" => size_penalty_power,
    scalar "Segmenter::use_over_seg_diag_extr" => use_over_seg_diag_extr,
    scalar "SubPixelSegmenter::lambda_f" => sub_lambda_f,
    scalar "SubPixelSegmenter::beach_lambda_f" => sub_beach_lambda_f,
    scalar "SubPixelSegmenter::color_cluster_margin" => sub_color_cluster_margin,
    scalar "SubPixelSegmenter::use_connected_24_iteration" => sub_use_connected_24_iteration,
    scalar "SuperPixelSegmenter::lambda_f" => super_lambda_f,
    scalar "SuperPixelSegmenter::use_connected_24_iteration" => super_use_connected_24_iteration,
    scalar "SubPixelSegmentation::self_weight_eps" => sub_self_weight_eps,
    scalar "SubPixelSegmentation::self_weight_penalty_low" => sub_self_weight_penalty_low,
    scalar "SubPixelSegmentation::self_weight_penalty_high" => sub_self_weight_penalty_high,
    scalar "SuperPixels::self_weight_eps" => super_self_weight_eps,
    scalar "SuperPixels::self_weight_penalty_low" => super_self_weight_penalty_low,
    scalar "SuperPixels::self_weight_penalty_high" => super_self_weight_penalty_high,
    scalar "FlowField::affinity_cost_scale" => affinity_cost_scale,
    triple "ContourSmoother::measurement_types" => measurement_types,
    triple "ContourSmoother::optimizer_type" => optimizer_type,
    triple "ContourSmoother::prior_types" => prior_types,
    triple "ContourSmoother::prior_strengths" => prior_strengths,
    triple "ContourSmoother::length_penalty_weights" => length_penalty_weights,
    triple "ContourSmoother::do_puncture_corners" => do_puncture_corners,
    triple "ContourSmoother::is_enabled" => is_enabled,
    scalar "ContourSmoother::length_barrier_weight" => length_barrier_weight,
    scalar "ContourSmoother::air_pressure_weight" => air_pressure_weight,
    scalar "ContourSmoother::perturbation_range" => perturbation_range,
    scalar "ContourSmoother::puncture_flatness_thresh" => puncture_flatness_thresh,
    scalar "ContourSmoother::puncture_corner_thresh" => puncture_corner_thresh,
    scalar "ContourSmoother::anti_inv_pot_meas_scale" => anti_inv_pot_meas_scale,
    scalar "ContourSmoother::anti_inv_pot_prior_scale" => anti_inv_pot_prior_scale,
    scalar "BezierFitter::max_iterations" => bezier_max_iterations,
    scalar "BezierFitter::stat_thresh_initial" => stat_thresh_initial,
    scalar "BezierFitter::stat_thresh_final" => stat_thresh_final,
}

field_table! { OptimizerSettings, PHASE_KEYS, set_phase, get_phase;
    scalar "cg_line_search_type" => cg_line_search_type,
    scalar "cg_iter_for_restart" => cg_iter_for_restart,
    scalar "cg_min_iter" => cg_min_iter,
    scalar "cg_max_iter" => cg_max_iter,
    scalar "cg_knock_out_count_down" => cg_knock_out_count_down,
    scalar "cg_use_eps_from_step" => cg_use_eps_from_step,
    scalar "cg_quad_line_srch_max_iter" => cg_quad_line_srch_max_iter,
    scalar "cg_min_eps" => cg_min_eps,
    scalar "cg_max_eps" => cg_max_eps,
    scalar "cg_step_fraction" => cg_step_fraction,
    scalar "cg_rel_tol" => cg_rel_tol,
    scalar "cg_abs_tol" => cg_abs_tol,
    scalar "cg_quad_line_srch_rel_tol" => cg_quad_line_srch_rel_tol,
    scalar "cg_max_step_size" => cg_max_step_size,
    scalar "cg_num_blind_steps" => cg_num_blind_steps,
    scalar "cg_num_seeing_steps" => cg_num_seeing_steps,
    scalar "cg_blind_blend_latest" => cg_blind_blend_latest,
}

/// Prefix of the per-phase optimizer keys: `ContourSmoother::phase_N.cg_*`.
const PHASE_PREFIX: &str = "ContourSmoother::phase_";

impl OptimizerSettings {
    /// All-zero settings; only used as the parser's starting point.
    fn zeroed() -> Self {
        Self {
            cg_line_search_type: 0,
            cg_iter_for_restart: 0,
            cg_min_iter: 0,
            cg_max_iter: 0,
            cg_knock_out_count_down: 0,
            cg_use_eps_from_step: false,
            cg_quad_line_srch_max_iter: 0,
            cg_min_eps: 0.0,
            cg_max_eps: 0.0,
            cg_step_fraction: 0.0,
            cg_rel_tol: 0.0,
            cg_abs_tol: 0.0,
            cg_quad_line_srch_rel_tol: 0.0,
            cg_max_step_size: 0.0,
            cg_num_blind_steps: 0,
            cg_num_seeing_steps: 0,
            cg_blind_blend_latest: 0.0,
        }
    }
}

impl EngineParams {
    /// All-zero parameters; only used as the parser's starting point (every key is required).
    fn zeroed() -> Self {
        Self {
            is_anti_aliased: false,
            image_type_code: 0,
            filter_type: 0,
            reduce_noise_order: 0,
            cost_per_color: 0.0,
            use_16_hist_bins: false,
            use_26_connected_peaks: false,
            edge_weight_scale: 0.0,
            edge_weight_floor: 0.0,
            max_iterations: 0,
            lambda_pre: 0.0,
            lambda_initial: 0.0,
            lambda_final: 0.0,
            min_num_pixels: 0,
            num_iter_btwn_renum: 0,
            rise_fraction: 0.0,
            size_penalty_weight: 0.0,
            size_penalty_power: 0.0,
            use_over_seg_diag_extr: false,
            sub_lambda_f: 0.0,
            sub_beach_lambda_f: 0.0,
            sub_color_cluster_margin: 0.0,
            sub_use_connected_24_iteration: false,
            super_lambda_f: 0.0,
            super_use_connected_24_iteration: false,
            sub_self_weight_eps: 0.0,
            sub_self_weight_penalty_low: 0.0,
            sub_self_weight_penalty_high: 0.0,
            super_self_weight_eps: 0.0,
            super_self_weight_penalty_low: 0.0,
            super_self_weight_penalty_high: 0.0,
            affinity_cost_scale: 0.0,
            measurement_types: [0; 3],
            optimizer_type: [0; 3],
            prior_types: [0; 3],
            prior_strengths: [0.0; 3],
            length_penalty_weights: [0.0; 3],
            do_puncture_corners: [false; 3],
            is_enabled: [false; 3],
            length_barrier_weight: 0.0,
            air_pressure_weight: 0.0,
            perturbation_range: 0.0,
            puncture_flatness_thresh: 0.0,
            puncture_corner_thresh: 0.0,
            anti_inv_pot_meas_scale: 0.0,
            anti_inv_pot_prior_scale: 0.0,
            phases: [OptimizerSettings::zeroed(), OptimizerSettings::zeroed(), OptimizerSettings::zeroed()],
            bezier_max_iterations: 0,
            stat_thresh_initial: 0.0,
            stat_thresh_final: 0.0,
        }
    }
}

/// One non-comment line of a preset file: the key and its numeric values.
struct PresetLine<'a> {
    key: &'a str,
    values: Vec<f64>,
}

/// Split a line into key and values. Returns `Ok(None)` for blank and `#` comment lines.
///
/// Layout: `Section::name <run of dots> v1 [v2 v3]`. The dot leader is one or more tokens made
/// only of `.`; dots glued to the end of the key are stripped too. Numbers use C `%g`-style
/// notation, including three-digit exponents such as `1e-005`.
fn split_line(line: &str) -> std::result::Result<Option<PresetLine<'_>>, String> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return Ok(None);
    }
    let mut tokens = line.split_whitespace();
    let key = tokens.next().unwrap_or_default().trim_end_matches('.');
    if !key.contains("::") {
        return Err(format!("malformed key {key:?}"));
    }
    let values = tokens
        .filter(|t| !t.bytes().all(|b| b == b'.'))
        .map(|t| t.parse::<f64>().map_err(|_| format!("{key}: bad number {t:?}")))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err(format!("{key}: no value"));
    }
    Ok(Some(PresetLine { key, values }))
}

/// Apply one key/value line. `Ok(false)` = key not recognised.
fn apply(p: &mut EngineParams, key: &str, values: &[f64]) -> std::result::Result<bool, String> {
    if let Some(rest) = key.strip_prefix(PHASE_PREFIX) {
        let (n, field) = rest.split_once('.').ok_or_else(|| format!("malformed phase key {key:?}"))?;
        let n: usize = n.parse().map_err(|_| format!("bad phase index in {key:?}"))?;
        let phase = p.phases.get_mut(n).ok_or_else(|| format!("phase index {n} out of range in {key:?}"))?;
        return match set_phase(phase, field, values) {
            Some(r) => r.map(|()| true).map_err(|e| format!("{key}: {e}")),
            None => Ok(false),
        };
    }
    match set_engine(p, key, values) {
        Some(r) => r.map(|()| true).map_err(|e| format!("{key}: {e}")),
        None => Ok(false),
    }
}

/// Every key a complete preset file must define, in file order.
fn required_keys() -> impl Iterator<Item = String> {
    let engine = ENGINE_KEYS.iter().map(|k| k.to_string());
    let phases = (0..3).flat_map(|n| PHASE_KEYS.iter().map(move |f| format!("{PHASE_PREFIX}{n}.{f}")));
    engine.chain(phases)
}

/// Parse the preset text format:
/// `Section::name ........ value` with one or three whitespace-separated values
/// (three for the per-phase ContourSmoother vectors), `#` comments, blank lines,
/// and `ContourSmoother::phase_N.cg_*` lines.
///
/// Unknown keys are ignored; a later line for the same key overrides an earlier one. Every
/// known key must be present, because `EngineParams` has no defaults: a missing key is
/// reported as an error at line 0.
pub fn parse_preset(text: &str) -> Result<EngineParams> {
    let mut p = EngineParams::zeroed();
    let mut seen = std::collections::HashSet::new();
    for (i, raw) in text.lines().enumerate() {
        let err = |msg: String| Error::PresetParse { line: i + 1, msg };
        let Some(PresetLine { key, values }) = split_line(raw).map_err(err)? else { continue };
        if apply(&mut p, key, &values).map_err(err)? {
            seen.insert(key);
        }
    }
    let missing: Vec<String> = required_keys().filter(|k| !seen.contains(k.as_str())).collect();
    if !missing.is_empty() {
        return Err(Error::PresetParse { line: 0, msg: format!("missing keys: {}", missing.join(", ")) });
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Look a key up in parsed params, as numbers (bools as 0/1).
    fn lookup(p: &EngineParams, key: &str) -> Option<Vec<f64>> {
        if let Some(rest) = key.strip_prefix(PHASE_PREFIX) {
            let (n, field) = rest.split_once('.')?;
            return get_phase(&p.phases[n.parse::<usize>().ok()?], field);
        }
        get_engine(p, key)
    }

    #[test]
    fn every_preset_parses_and_round_trips() {
        for preset in Preset::ALL {
            let p = EngineParams::preset(preset).unwrap_or_else(|e| panic!("{preset:?}: {e}"));
            let mut lines = 0;
            for raw in preset.text().lines() {
                let Some(line) = split_line(raw).unwrap() else { continue };
                let got = lookup(&p, line.key).unwrap_or_else(|| panic!("{preset:?}: unknown key {}", line.key));
                assert_eq!(got, line.values, "{preset:?} {}", line.key);
                lines += 1;
            }
            // Every preset file defines exactly the known keys, once each.
            assert_eq!(lines, required_keys().count(), "{preset:?}");
            assert_eq!(p.image_type_code, preset as i32, "{preset:?} image_type_code");
        }
    }

    #[test]
    fn known_values() {
        let hi = EngineParams::preset(Preset::ArtworkCrispHigh).unwrap();
        assert_eq!(hi.prior_strengths, [10.0, 10.0, 20.0]);
        assert_eq!(hi.length_penalty_weights, [5.0, 0.5, 0.1]);
        assert_eq!(hi.do_puncture_corners, [false, true, false]);
        assert_eq!(hi.is_enabled, [true; 3]);
        assert!(!hi.is_anti_aliased);
        assert!(hi.use_16_hist_bins);
        assert_eq!(hi.sub_beach_lambda_f, 1e-5);
        assert_eq!(hi.super_lambda_f, 0.01);
        assert_eq!(hi.sub_self_weight_penalty_low, 0.01);
        assert_eq!(hi.super_self_weight_penalty_high, 1.0);
        assert_eq!(hi.bezier_max_iterations, 20);
        assert_eq!(hi.stat_thresh_initial, 1e-8);
        assert_eq!(hi.phases[0].cg_max_iter, 30);
        assert_eq!(hi.phases[1].cg_iter_for_restart, 100);
        assert_eq!(hi.phases[2].cg_max_iter, 500);
        assert_eq!(hi.phases[2].cg_min_eps, 1e-6);
        assert!(hi.phases[2].cg_use_eps_from_step);

        let aa = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
        assert_eq!(aa.measurement_types, [1, 1, 1]);
        assert!(aa.is_anti_aliased);

        assert_eq!(EngineParams::preset(Preset::PhotoLow).unwrap().max_iterations, 100);
        assert_eq!(EngineParams::preset(Preset::Classify).unwrap().image_type_code, 9);
    }

    #[test]
    fn line_syntax() {
        let l = split_line("ContourSmoother::phase_0.cg_quad_line_srch_max_iter .      1").unwrap().unwrap();
        assert_eq!(l.key, "ContourSmoother::phase_0.cg_quad_line_srch_max_iter");
        assert_eq!(l.values, vec![1.0]);
        let l = split_line("A::b........ 1e-005 2 -3.5  ").unwrap().unwrap();
        assert_eq!((l.key, l.values), ("A::b", vec![1e-5, 2.0, -3.5]));
        assert!(split_line("   ").unwrap().is_none());
        assert!(split_line("# Shared ").unwrap().is_none());
        assert!(split_line("A::b ..... x").is_err());
        assert!(split_line("A::b .....").is_err());
    }

    #[test]
    fn errors_carry_line_numbers() {
        let base = Preset::ArtworkCrispHigh.text();
        let bad = base.replace("Segmenter::max_iterations ...........................     50",
                               "Segmenter::max_iterations ........ 50.5");
        match parse_preset(&bad) {
            Err(Error::PresetParse { line, msg }) => {
                assert_eq!(line, 26);
                assert!(msg.contains("max_iterations"), "{msg}");
            }
            other => panic!("expected error, got {other:?}"),
        }
        let bad = base.replace("ContourSmoother::prior_strengths ....................     10     10     20",
                               "ContourSmoother::prior_strengths .... 10");
        assert!(matches!(parse_preset(&bad), Err(Error::PresetParse { .. })));
        let bad = base.replace("Shared::is_anti_aliased .............................      0", "");
        match parse_preset(&bad) {
            Err(Error::PresetParse { line: 0, msg }) => assert!(msg.contains("Shared::is_anti_aliased")),
            other => panic!("expected missing-key error, got {other:?}"),
        }
    }

    #[test]
    fn unknown_keys_ignored_and_later_lines_override() {
        let text = format!("{}\nFoo::bar .... 3\nBezierFitter::max_iterations .. 7\n", Preset::ArtworkCrispHigh.text());
        let p = parse_preset(&text).unwrap();
        assert_eq!(p.bezier_max_iterations, 7);
    }

    #[test]
    fn category_table() {
        use crate::settings::{ImageCategory::*, Quality::*};
        assert_eq!(Preset::for_category(Photograph, High), Preset::PhotoHigh);
        assert_eq!(Preset::for_category(ArtworkBlended, Medium), Preset::ArtworkBlendedMedium);
        assert_eq!(Preset::for_category(ArtworkCrisp, Low), Preset::ArtworkCrispLow);
        assert_eq!(Preset::for_category(ArtworkCrisp, VeryHigh), Preset::ArtworkCrispVeryHigh);
        assert_eq!(Preset::for_category(ArtworkBlended, VeryHigh), Preset::ArtworkBlendedVeryHigh);
        assert_eq!(Preset::for_category(Photograph, VeryHigh), Preset::PhotoVeryHigh);
        let names: std::collections::HashSet<_> = Preset::ALL.iter().map(|p| p.file_name()).collect();
        assert_eq!(names.len(), Preset::ALL.len(), "preset names are distinct");
    }
}
