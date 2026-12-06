//! Orchestration: settings → preset + overrides, stage cache with dirty tracking,
//! classification run, export wiring.
//!
//! Stage order: preprocess → [classify] → [palette] → segment → trace → smooth → fit.
//! Classification runs only when something is automatic (category, quality or palette);
//! palette finding only when the palette is a colour *count* chosen by the engine
//! (two colours, `FixedCount(n)`, or an automatic recommendation of either).
//!
//! # Dirty tracking
//! Every cached stage output carries a structural key made of exactly the inputs the stage
//! reads plus the generation number of its upstream output:
//!
//! | stage | key |
//! |---|---|
//! | preprocess | flatten colour (`None` = keep alpha) |
//! | classify | preprocess generation, seed, file extension, built-in-RNG flag |
//! | palette | preprocess generation, stage-1 `EngineParams` (classify + AA flag + sensitivity switches), k range, RNG (seed, or the Lehmer state left by the cached classification run) |
//! | segment | preprocess generation, stage-2 `EngineParams`, `SegmentConfig`, exact fixed-palette colours |
//! | trace | segment generation, tracer AA flag (stage-3 `is_anti_aliased`) |
//! | smooth | trace generation, stage-3 `EngineParams` without the fitter fields, seed |
//! | fit | smooth generation, `bezier_max_iterations`, `stat_thresh_initial/final` |
//!
//! Consequently a smoothing change re-runs smooth + fit; a curve-complexity change re-runs
//! only fit; palette size/colours re-run segmentation onward; flatten changes re-run
//! everything. The tracer is not re-run when only smoothing sliders change, and palette
//! candidates for 2..=12 are cached across colour-count changes.
//!
//! [`Pipeline::stale_stages`] is a dry run of the same driver. It is an upper bound: when an
//! upstream stage would re-run, every downstream stage is reported stale even if the re-run
//! might reproduce an identical output (the real run then skips it).
//!
//! # Transparency
//! `FlattenMode::Keep` (the default) keeps alpha: the working image is the premultiplied
//! input, and if it has a transparent area (alpha ≤ 10) a fixed palette gets a transparent
//! entry so that area becomes its own segment, which the exporters drop (see
//! [`Pipeline::fixed_palette_colors`]). Export switches stack mode to cut-outs whenever the
//! input has alpha or any region is hidden.
pub mod overrides;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::classify::{self, Classification};
use crate::export::{self, ExportOptions, StackMode};
use crate::params::{EngineParams, Preset};
use crate::preprocess::{self, Preprocessed};
use crate::segment::{self, SegmentConfig};
use crate::settings::{ImageCategory, PaletteMode, Quality, Settings};
use crate::types::{Color4, Palette, PaletteCandidate, RegionId, Rgba8, RgbaImage, Segmentation, VectorGraph};
use crate::{Error, Progress, Result, Stage, fit, palette, smooth, trace};

pub use overrides::{ModeConfig, SegmentFlags};

/// Largest palette accepted (a fixed palette or colour count above this is rejected).
pub const MAX_PALETTE_COLORS: usize = 24;

/// Colours with alpha at or below this byte value are "transparent": the exporters drop
/// them (`export::MIN_ALPHA_SVG_PDF`).
pub const TRANSPARENT_ALPHA_MAX: u8 = export::MIN_ALPHA_SVG_PDF;

// ---------------------------------------------------------------- recommendation

/// What the classifier recommends. Automatic mode
/// uses every field; basic mode only the fields the user left at `None` / `Auto`.
#[derive(Clone, Debug, PartialEq)]
pub struct Recommendation {
    pub category: ImageCategory,
    pub quality: Quality,
    /// `TwoColors`, `FixedCount(3..=12)` or `Flexible`.
    pub palette_mode: PaletteMode,
    /// 2..=12 (12 for flexible).
    pub num_colors: u8,
}

impl Recommendation {
    /// Map a classifier result: palette code 2 → two colours, 3..=12 → fixed count,
    /// 13 → flexible.
    pub fn from_classification(c: &Classification) -> Self {
        let palette_mode = match c.palette_mode_code {
            2 => PaletteMode::TwoColors,
            n @ 3..=12 => PaletteMode::FixedCount(n),
            _ => PaletteMode::Flexible,
        };
        Self { category: c.category, quality: c.quality, palette_mode, num_colors: c.num_colors() }
    }
}

// ---------------------------------------------------------------- resolved settings

/// The palette after resolving `Auto` and `TwoColors`.
#[derive(Clone, Debug, PartialEq)]
pub enum PaletteChoice {
    /// The segmenter generates its own palette.
    Flexible,
    /// Take the n-colour candidate from the palette finder.
    Count(u8),
    /// User-supplied colours.
    Colors(Vec<Color4>),
}

/// Settings with every automatic choice replaced by the recommendation.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedSettings {
    pub mode: ModeConfig,
    pub palette: PaletteChoice,
    /// `None` = keep alpha.
    pub flatten: Option<Rgba8>,
    pub seed: u64,
}

/// Whether `settings` need the classifier: basic mode with category or quality unset, or an
/// automatic palette in any mode.
pub fn needs_classification(settings: &Settings) -> bool {
    let basic_auto = settings.advanced.is_none() && (settings.category.is_none() || settings.quality.is_none());
    basic_auto || settings.palette == PaletteMode::Auto
}

/// Replace every automatic choice in `settings` by `rec` and validate the result.
pub fn resolve(settings: &Settings, rec: Option<&Recommendation>) -> Result<ResolvedSettings> {
    let need = |what: &str| {
        rec.ok_or_else(|| Error::InvalidParameter(format!("{what} is automatic but the image has not been classified")))
    };
    let mode = match &settings.advanced {
        Some(a) => {
            overrides::validate_advanced(a)?;
            ModeConfig::Advanced(a.clone())
        }
        None => ModeConfig::Basic {
            category: match settings.category {
                Some(c) => c,
                None => need("the image category")?.category,
            },
            quality: match settings.quality {
                Some(q) => q,
                None => need("the quality")?.quality,
            },
        },
    };
    let palette = match &settings.palette {
        PaletteMode::Auto => match &need("the palette")?.palette_mode {
            PaletteMode::TwoColors => PaletteChoice::Count(2),
            PaletteMode::FixedCount(n) => PaletteChoice::Count(*n),
            _ => PaletteChoice::Flexible,
        },
        PaletteMode::TwoColors => PaletteChoice::Count(2),
        PaletteMode::FixedCount(n) => {
            if !(2..=MAX_PALETTE_COLORS as u8).contains(n) {
                return Err(Error::InvalidParameter(format!("colour count must be 2..={MAX_PALETTE_COLORS}, got {n}")));
            }
            PaletteChoice::Count(*n)
        }
        PaletteMode::Fixed(cs) => {
            if cs.is_empty() || cs.len() > MAX_PALETTE_COLORS {
                return Err(Error::InvalidParameter(format!("a fixed palette needs 1..={MAX_PALETTE_COLORS} colours, got {}", cs.len())));
            }
            if cs.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
                return Err(Error::InvalidParameter("palette colour components must be in [0, 1]".into()));
            }
            PaletteChoice::Colors(settings.fixed_palette_colors().unwrap_or_default())
        }
        PaletteMode::Flexible => PaletteChoice::Flexible,
    };
    Ok(ResolvedSettings { mode, palette, flatten: settings.flatten_color(), seed: settings.seed })
}

// ---------------------------------------------------------------- progress / cancellation

/// A shareable cancellation flag (polled through the progress callback).
/// Clone it into the UI thread and call [`CancelToken::cancel`].
#[derive(Clone, Debug, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    pub fn reset(&self) {
        self.0.store(false, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Progress passthrough that also honours a [`CancelToken`].
pub struct Cancellable<'a> {
    pub inner: &'a dyn Progress,
    pub token: &'a CancelToken,
}

impl Progress for Cancellable<'_> {
    fn report(&self, stage: Stage, fraction: f32) -> bool {
        !self.token.is_cancelled() && self.inner.report(stage, fraction)
    }
}

// ---------------------------------------------------------------- UI views

/// Wall time of one stage of the last run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageTiming {
    pub stage: Stage,
    pub elapsed: Duration,
}

/// One region of the traced graph, for region lists and hiding regions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionSummary {
    pub id: RegionId,
    pub color: Rgba8,
    pub num_pixels: u32,
    pub palette_index: i32,
    pub hidden: bool,
}

/// Palette finder output for a contiguous k range.
#[derive(Clone, Debug, PartialEq)]
pub struct PaletteSet {
    /// k of `candidates[0]`.
    pub first_k: usize,
    pub candidates: Vec<PaletteCandidate>,
}

impl PaletteSet {
    /// The candidate with `k` colours, if computed.
    pub fn get(&self, k: usize) -> Option<&PaletteCandidate> {
        k.checked_sub(self.first_k).and_then(|i| self.candidates.get(i))
    }

    /// k of the candidate with the lowest score (ties → lowest k): the suggested palette size
    /// when the recommendation is flexible.
    pub fn best_score_k(&self) -> usize {
        let best = self.candidates.iter().enumerate().min_by(|a, b| a.1.score.total_cmp(&b.1.score)).map_or(0, |(i, _)| i);
        self.first_k + best
    }
}

// ---------------------------------------------------------------- cache keys

struct Cached<K, V> {
    key: K,
    generation: u64,
    value: V,
}

fn fresh<K: PartialEq, V>(c: &Option<Cached<K, V>>, key: &K) -> bool {
    c.as_ref().is_some_and(|c| c.key == *key)
}

#[derive(Clone, Debug, PartialEq)]
struct ClassifyKey {
    pre: u64,
    seed: u64,
    ext: String,
    /// `Settings::builtin_rng`: the palette run draws from the built-in Lehmer sequence
    /// (state starting at 1) instead of a seeded generator.
    builtin: bool,
}

/// Which generator the palette stage used (part of its cache key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PaletteRngKey {
    Seeded(u64),
    /// Lehmer start state = end state of the cached classification run.
    Builtin(palette::LehmerRng),
}

#[derive(Clone, Debug, PartialEq)]
struct PaletteKey {
    pre: u64,
    params: EngineParams,
    ks: (usize, usize),
    rng: PaletteRngKey,
}

/// Generator state after the cached palette run, so the set can be extended to larger k
/// as one longer run would have produced it.
#[derive(Clone, Debug)]
enum PaletteRngEnd {
    Seeded(Xoshiro256PlusPlus),
    Builtin(palette::LehmerRng),
}

/// The cached set was computed with the same inputs from the same first k and covers at
/// least `key.ks.1` (k-means runs k in ascending order from one stream, so a longer run's
/// prefix equals the shorter run).
fn palettes_cover(c: &Option<Cached<PaletteKey, PaletteSet>>, key: &PaletteKey) -> bool {
    c.as_ref().is_some_and(|c| key_covers(&c.key, key))
}

fn key_covers(have: &PaletteKey, want: &PaletteKey) -> bool {
    have.pre == want.pre && have.params == want.params && have.rng == want.rng && have.ks.0 == want.ks.0 && have.ks.1 >= want.ks.1
}

#[derive(Clone, Debug, PartialEq)]
struct SegmentKey {
    pre: u64,
    params: EngineParams,
    cfg: SegmentConfig,
    /// Exact fixed-palette colours (f32 bits), `None` = flexible.
    palette: Option<Vec<[u32; 4]>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TraceKey {
    seg: u64,
    aa: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct SmoothKey {
    trace: u64,
    params: EngineParams,
    seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FitKey {
    smooth: u64,
    params: (i32, u64, u64),
}

/// Position of a stage in the run order.
fn order(s: Stage) -> u8 {
    match s {
        Stage::Preprocess => 0,
        Stage::Classify => 1,
        Stage::Palette => 2,
        Stage::Segment => 3,
        Stage::Trace => 4,
        Stage::Smooth => 5,
        Stage::Fit => 6,
        Stage::Export => 7,
    }
}

fn is_transparent_color(c: Color4) -> bool {
    c.to_rgba8()[3] <= TRANSPARENT_ALPHA_MAX
}

/// k range the palette finder runs for a requested count `n`.
///
/// Basic mode computes 2..=12 in one pass (one RNG stream, so a candidate's result does not
/// depend on the requested count); advanced mode computes only the requested size. With a transparent area one extra candidate is needed (see
/// [`Pipeline::fixed_palette_colors`]).
fn palette_range(mode: &ModeConfig, n: u8, transparent: bool) -> (usize, usize) {
    let n = n as usize;
    let hi = n + usize::from(transparent);
    match mode {
        ModeConfig::Basic { .. } => (palette::MIN_COLORS, hi.max(palette::MAX_COLORS)),
        ModeConfig::Advanced(_) => (n, hi),
    }
}

/// Run the palette finder for `ks` from the generator described by `start`; returns the
/// analysis and the generator state afterwards.
fn run_palette_range(
    img: &RgbaImage,
    params: &EngineParams,
    ks: std::ops::RangeInclusive<usize>,
    start: PaletteRngKey,
    progress: &dyn Progress,
) -> Result<(palette::PaletteAnalysis, PaletteRngEnd)> {
    match start {
        PaletteRngKey::Seeded(seed) => continue_palette_range(img, params, ks, PaletteRngEnd::Seeded(Xoshiro256PlusPlus::seed_from_u64(seed)), progress),
        PaletteRngKey::Builtin(state) => continue_palette_range(img, params, ks, PaletteRngEnd::Builtin(state), progress),
    }
}

/// Run the palette finder for `ks`, continuing the generator `rng`.
fn continue_palette_range(
    img: &RgbaImage,
    params: &EngineParams,
    ks: std::ops::RangeInclusive<usize>,
    mut rng: PaletteRngEnd,
    progress: &dyn Progress,
) -> Result<(palette::PaletteAnalysis, PaletteRngEnd)> {
    let analysis = match &mut rng {
        PaletteRngEnd::Seeded(r) => palette::find_palettes_range(img, params, ks, r, progress)?,
        PaletteRngEnd::Builtin(r) => palette::find_palettes_range(img, params, ks, r, progress)?,
    };
    Ok((analysis, rng))
}

// ---------------------------------------------------------------- pipeline

/// The incremental pipeline: input image + settings + per-stage cache.
pub struct Pipeline {
    input: RgbaImage,
    file_ext: String,
    settings: Settings,
    /// The source has any alpha < 255.
    input_has_alpha: bool,
    /// The source has a transparent area (alpha ≤ [`TRANSPARENT_ALPHA_MAX`]).
    input_has_transparent_area: bool,
    next_gen: u64,
    pre: Option<Cached<Option<Rgba8>, Preprocessed>>,
    /// The third element is the Lehmer state after the classifier's palette run (built-in-RNG mode;
    /// `LehmerRng::default()` otherwise).
    classification: Option<Cached<ClassifyKey, (Classification, Recommendation, palette::LehmerRng)>>,
    palettes: Option<Cached<PaletteKey, PaletteSet>>,
    /// Generator state at the end of the cached palette run (see [`Pipeline::palette_candidates_up_to`]).
    palette_rng_end: Option<PaletteRngEnd>,
    segmentation: Option<Cached<SegmentKey, Segmentation>>,
    traced: Option<Cached<TraceKey, VectorGraph>>,
    smoothed: Option<Cached<SmoothKey, VectorGraph>>,
    fitted: Option<Cached<FitKey, VectorGraph>>,
    hidden: BTreeSet<RegionId>,
    timings: Vec<StageTiming>,
}

impl Pipeline {
    pub fn new(input: RgbaImage, settings: Settings) -> Self {
        let input_has_alpha = input.has_alpha();
        let input_has_transparent_area = input.pixels.iter().any(|p| p[3] <= TRANSPARENT_ALPHA_MAX);
        Self {
            input,
            file_ext: String::new(),
            settings,
            input_has_alpha,
            input_has_transparent_area,
            next_gen: 0,
            pre: None,
            classification: None,
            palettes: None,
            palette_rng_end: None,
            segmentation: None,
            traced: None,
            smoothed: None,
            fitted: None,
            hidden: BTreeSet::new(),
            timings: Vec::new(),
        }
    }

    /// Set the input file's extension (`"png"`, `".jpg"`, …); the classifier's trees test it
    /// (case-sensitive). Invalidates the classification.
    pub fn with_file_extension(mut self, ext: impl Into<String>) -> Self {
        self.file_ext = ext.into();
        self
    }

    pub fn input(&self) -> &RgbaImage {
        &self.input
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Replace the settings. Nothing runs; returns the stages the next [`Pipeline::run`]
    /// will execute (an upper bound, see the module doc).
    pub fn set_settings(&mut self, settings: Settings) -> Result<Vec<Stage>> {
        self.settings = settings;
        self.stale_stages()
    }

    /// Stages a full [`Pipeline::run`] would execute with the current settings, in order.
    pub fn stale_stages(&mut self) -> Result<Vec<Stage>> {
        self.drive(Stage::Fit, true, &crate::NoProgress)
    }

    /// Run every stale stage and return the fitted graph (hidden regions marked).
    pub fn run(&mut self, progress: &dyn Progress) -> Result<VectorGraph> {
        self.drive(Stage::Fit, false, progress)?;
        Ok(self.export_graph().expect("fit stage has run"))
    }

    /// Run the stale stages up to and including `target` (e.g. `Stage::Segment` for the
    /// segmentation preview). Returns the stages that actually ran.
    pub fn run_to(&mut self, target: Stage, progress: &dyn Progress) -> Result<Vec<Stage>> {
        self.drive(target.min_by_order(Stage::Fit), false, progress)
    }

    /// Run the classification (preprocess + `classify::classify_image` under classify)
    /// even if the settings do not need it, and return the recommendation.
    pub fn classify(&mut self, progress: &dyn Progress) -> Result<Recommendation> {
        self.drive(Stage::Classify, false, progress)?;
        Ok(self.recommendation().cloned().expect("classification has run"))
    }

    /// The settings with automatic choices resolved by the cached recommendation.
    pub fn resolved_settings(&self) -> Result<ResolvedSettings> {
        resolve(&self.settings, self.recommendation())
    }

    // ------------------------------------------------------------ cached results (as of the last run)

    pub fn preprocessed(&self) -> Option<&Preprocessed> {
        self.pre.as_ref().map(|c| &c.value)
    }
    pub fn classification(&self) -> Option<&Classification> {
        self.classification.as_ref().map(|c| &c.value.0)
    }
    pub fn recommendation(&self) -> Option<&Recommendation> {
        self.classification.as_ref().map(|c| &c.value.1)
    }
    pub fn palette_candidates(&self) -> Option<&PaletteSet> {
        self.palettes.as_ref().map(|c| &c.value)
    }

    /// Palette candidates for k = 2..=`k_max` (`k_max` clamped to 12..=24),
    /// computed with the current settings' palette parameters (basic-mode range). Runs
    /// preprocessing and classification if needed (in built-in-RNG mode the classifier's
    /// palette run precedes this one), reuses the cached set, and extends it beyond its last k
    /// by continuing the generator the previous run left, so the result equals one longer run.
    /// Extending never changes existing candidates, so downstream caches stay valid.
    pub fn palette_candidates_up_to(&mut self, k_max: usize, progress: &dyn Progress) -> Result<&PaletteSet> {
        let k_max = k_max.clamp(palette::MAX_COLORS, MAX_PALETTE_COLORS);
        self.drive(Stage::Classify, false, progress)?;
        let resolved = self.resolved_settings()?;
        let key = PaletteKey {
            pre: self.pre_gen(),
            params: overrides::palette_params(&resolved.mode)?,
            ks: (palette::MIN_COLORS, k_max),
            rng: self.palette_rng_key(resolved.seed),
        };
        // Any cached set from the same inputs and first k can be reused and extended.
        let first = PaletteKey { ks: (key.ks.0, key.ks.0), ..key.clone() };
        let t = Instant::now();
        let pre = &self.pre.as_ref().expect("preprocess has run").value;
        let input = pre.downsampled.as_ref().unwrap_or(&pre.working);
        match (&mut self.palettes, &self.palette_rng_end) {
            (Some(c), Some(end)) if key_covers(&c.key, &first) => {
                let have = c.key.ks.1;
                if have < k_max {
                    let (analysis, end) = continue_palette_range(input, &key.params, have + 1..=k_max, end.clone(), progress)?;
                    c.value.candidates.extend(analysis.candidates());
                    c.key.ks.1 = k_max;
                    self.palette_rng_end = Some(end);
                    self.record(Stage::Palette, t);
                }
            }
            _ => {
                let (analysis, end) = run_palette_range(input, &key.params, key.ks.0..=key.ks.1, key.rng, progress)?;
                let value = PaletteSet { first_k: key.ks.0, candidates: analysis.candidates() };
                let generation = self.bump();
                self.palettes = Some(Cached { key, generation, value });
                self.palette_rng_end = Some(end);
                self.record(Stage::Palette, t);
            }
        }
        Ok(&self.palettes.as_ref().expect("palettes computed").value)
    }

    /// k of the classifier's fixed-count recommendation, `None` when
    /// it recommends a flexible palette or has not run.
    pub fn recommended_palette_k(&self) -> Option<usize> {
        match self.recommendation()?.palette_mode {
            PaletteMode::TwoColors => Some(2),
            PaletteMode::FixedCount(n) => Some(n as usize),
            _ => None,
        }
    }

    /// The preprocessed working image with every pixel replaced by its nearest colour of
    /// `colors` (`palette::assign_nearest`), for comparing a candidate with the source.
    /// Requires the preprocess stage to have run.
    pub fn nearest_color_preview(&self, colors: &[Color4]) -> Result<RgbaImage> {
        if colors.is_empty() {
            return Err(Error::InvalidParameter("nearest-colour preview needs at least one colour".into()));
        }
        let pre = self.preprocessed().ok_or_else(|| Error::InvalidParameter("the image has not been preprocessed yet".into()))?;
        let img = &pre.working;
        let rgba: Vec<Rgba8> = colors.iter().map(|c| c.to_rgba8()).collect();
        let labels = palette::assign_nearest(img, &Palette { colors: colors.to_vec() });
        let pixels = labels.labels.iter().map(|&l| usize::try_from(l).ok().and_then(|l| rgba.get(l).copied()).unwrap_or([0, 0, 0, 0])).collect();
        Ok(RgbaImage { width: img.width, height: img.height, pixels })
    }

    /// The generator the palette stage starts from (part of its cache key).
    fn palette_rng_key(&self, seed: u64) -> PaletteRngKey {
        let builtin = self.settings.builtin_rng;
        match self.classification.as_ref() {
            Some(c) if builtin && c.key.builtin => PaletteRngKey::Builtin(c.value.2),
            _ if builtin => PaletteRngKey::Builtin(palette::LehmerRng::default()),
            _ => PaletteRngKey::Seeded(seed),
        }
    }
    pub fn segmentation(&self) -> Option<&Segmentation> {
        self.segmentation.as_ref().map(|c| &c.value)
    }
    /// Graph straight from the tracer (unsmoothed lattice positions, no curves).
    pub fn traced_graph(&self) -> Option<&VectorGraph> {
        self.traced.as_ref().map(|c| &c.value)
    }
    /// Graph after contour smoothing (no curves yet).
    pub fn smoothed_graph(&self) -> Option<&VectorGraph> {
        self.smoothed.as_ref().map(|c| &c.value)
    }
    /// Graph after Bézier fitting (hidden flags not applied; see [`Pipeline::export_graph`]).
    pub fn fitted_graph(&self) -> Option<&VectorGraph> {
        self.fitted.as_ref().map(|c| &c.value)
    }
    /// Per-stage wall times of the last run (only the stages that ran).
    pub fn last_timings(&self) -> &[StageTiming] {
        &self.timings
    }

    /// The segmentation painted with each segment's colour;
    /// unassigned pixels are transparent.
    pub fn segmentation_preview(&self) -> Option<RgbaImage> {
        let seg = self.segmentation()?;
        let colors: Vec<Rgba8> = (0..seg.segments.len()).map(|l| seg.segment_color(l)).collect();
        let pixels = seg
            .labels
            .labels
            .iter()
            .map(|&l| usize::try_from(l).ok().and_then(|l| colors.get(l).copied()).unwrap_or([0, 0, 0, 0]))
            .collect();
        Some(RgbaImage { width: seg.labels.width, height: seg.labels.height, pixels })
    }

    /// Regions of the traced graph (ids are stable until the segmentation re-runs).
    pub fn regions(&self) -> Vec<RegionSummary> {
        let Some(g) = self.traced_graph() else { return Vec::new() };
        g.regions
            .iter()
            .enumerate()
            .map(|(i, r)| RegionSummary {
                id: i as RegionId,
                color: r.color,
                num_pixels: r.num_pixels,
                palette_index: r.palette_index,
                hidden: self.hidden.contains(&(i as RegionId)),
            })
            .collect()
    }

    /// Mark a region as background (omitted on export). This is an export-time setting: no
    /// stage becomes stale. Cleared whenever the segmentation re-runs.
    pub fn set_region_hidden(&mut self, id: RegionId, hidden: bool) -> Result<()> {
        let n = self.traced_graph().map_or(0, |g| g.regions.len());
        if id as usize >= n {
            return Err(Error::InvalidParameter(format!("region {id} does not exist ({n} regions)")));
        }
        if hidden {
            self.hidden.insert(id);
        } else {
            self.hidden.remove(&id);
        }
        Ok(())
    }

    pub fn hidden_regions(&self) -> &BTreeSet<RegionId> {
        &self.hidden
    }

    /// The fitted graph with the hidden flags applied, ready for export.
    pub fn export_graph(&self) -> Option<VectorGraph> {
        let mut g = self.fitted_graph()?.clone();
        for &id in &self.hidden {
            if let Some(r) = g.regions.get_mut(id as usize) {
                r.hidden = true;
            }
        }
        Some(g)
    }

    /// `base` with the stack-mode rule applied: plain stacking is switched to cut-outs when
    /// the source has transparency or any region is hidden.
    pub fn effective_export_options(&self, base: &ExportOptions) -> ExportOptions {
        let mut opts = base.clone();
        if opts.stack_mode == StackMode::Stack && (self.input_has_alpha || !self.hidden.is_empty()) {
            opts.stack_mode = StackMode::CutOuts;
        }
        opts
    }

    fn graph_for_export(&self) -> Result<VectorGraph> {
        self.export_graph().ok_or_else(|| Error::NotReady("nothing to export: run the pipeline first".into()))
    }

    pub fn export_svg(&self, opts: &ExportOptions) -> Result<String> {
        export::svg(&self.graph_for_export()?, &self.effective_export_options(opts))
    }
    pub fn export_pdf(&self, opts: &ExportOptions) -> Result<Vec<u8>> {
        export::pdf(&self.graph_for_export()?, &self.effective_export_options(opts))
    }
    pub fn export_png(&self, opts: &ExportOptions, scale: f64) -> Result<RgbaImage> {
        export::png(&self.graph_for_export()?, &self.effective_export_options(opts), scale)
    }

    /// The colours handed to the fixed-palette segmenter, or `None` for flexible mode.
    ///
    /// With alpha kept and a transparent area in the source, the transparent area must be
    /// its own colour so the exporters can drop it:
    /// * `Count(n)`: candidate `n + 1` if it holds a transparent colour (n visible colours —
    ///   sailboat's "4 colours" is the k = 5 candidate: (0,0,0,0) + the four fills), else
    ///   candidate `n` plus (0,0,0,0);
    /// * user colours: (0,0,0,0) appended unless one is already transparent.
    pub fn fixed_palette_colors(&self, choice: &PaletteChoice, set: Option<&PaletteSet>) -> Result<Option<Vec<Color4>>> {
        let transparent = self.keeps_transparent_area(choice);
        let clear = Color4::new(0.0, 0.0, 0.0, 0.0);
        let with_clear = |mut cs: Vec<Color4>| {
            if transparent && !cs.iter().any(|&c| is_transparent_color(c)) {
                cs.push(clear);
            }
            cs
        };
        match choice {
            PaletteChoice::Flexible => Ok(None),
            PaletteChoice::Colors(cs) => Ok(Some(with_clear(cs.clone()))),
            PaletteChoice::Count(n) => {
                let set = set.ok_or_else(|| Error::InvalidParameter("palette candidates have not been computed".into()))?;
                let n = *n as usize;
                if transparent {
                    if let Some(c) = set.get(n + 1).filter(|c| c.palette.colors.iter().any(|&c| is_transparent_color(c))) {
                        return Ok(Some(c.palette.colors.clone()));
                    }
                }
                let c = set.get(n).ok_or_else(|| Error::InvalidParameter(format!("no {n}-colour palette candidate")))?;
                Ok(Some(with_clear(c.palette.colors.clone())))
            }
        }
    }

    fn keeps_transparent_area(&self, choice: &PaletteChoice) -> bool {
        !matches!(choice, PaletteChoice::Flexible) && self.settings.flatten_color().is_none() && self.input_has_transparent_area
    }

    // ------------------------------------------------------------ driver

    fn bump(&mut self) -> u64 {
        self.next_gen += 1;
        self.next_gen
    }

    fn record(&mut self, stage: Stage, t: Instant) {
        self.timings.push(StageTiming { stage, elapsed: t.elapsed() });
    }

    fn pre_gen(&self) -> u64 {
        self.pre.as_ref().map_or(0, |c| c.generation)
    }

    fn working(&self) -> &RgbaImage {
        &self.pre.as_ref().expect("preprocess has run").value.working
    }

    /// The shared driver behind [`Pipeline::run_to`] (`dry = false`) and
    /// [`Pipeline::stale_stages`] (`dry = true`, nothing is executed or mutated).
    /// Returns the stages run (or that would run), in order.
    fn drive(&mut self, target: Stage, dry: bool, progress: &dyn Progress) -> Result<Vec<Stage>> {
        if !dry {
            self.timings.clear();
        }
        let mut stale = Vec::new();
        // In a dry run, once a stage would re-run, every later stage is stale too.
        let mut tainted = false;
        let wants = |s: Stage| order(s) <= order(target);

        // Preprocess.
        let flatten = self.settings.flatten_color();
        if !fresh(&self.pre, &flatten) {
            stale.push(Stage::Preprocess);
            if dry {
                tainted = true;
            } else {
                let t = Instant::now();
                // The preprocessor reads no preset parameter that has an effect.
                let params = EngineParams::preset(Preset::PALETTE_FINDING)?;
                let value = preprocess::run(&self.input, &params, flatten, progress)?;
                let generation = self.bump();
                self.pre = Some(Cached { key: flatten, generation, value });
                self.record(Stage::Preprocess, t);
            }
        }
        if !wants(Stage::Classify) {
            return Ok(stale);
        }

        // Classification.
        // Built-in-RNG mode: in basic/automatic mode the classifier runs first, and its palette
        // run advances the global Lehmer state the later palette run continues from, so classify
        // whenever the engine will pick palette candidates. Advanced mode does not classify; its
        // palette run starts from state 1 unless a classification is cached.
        let builtin = self.settings.builtin_rng;
        let builtin_needs_classify = builtin
            && self.settings.advanced.is_none()
            && matches!(self.settings.palette, PaletteMode::TwoColors | PaletteMode::FixedCount(_));
        if needs_classification(&self.settings) || target == Stage::Classify || builtin_needs_classify {
            let key = ClassifyKey { pre: self.pre_gen(), seed: self.settings.seed, ext: self.file_ext.clone(), builtin };
            if tainted || !fresh(&self.classification, &key) {
                stale.push(Stage::Classify);
                if dry {
                    tainted = true;
                } else {
                    let t = Instant::now();
                    let mut lehmer = palette::LehmerRng::default();
                    let rng = if key.builtin { palette::RngSource::Builtin(&mut lehmer) } else { palette::RngSource::Seeded(key.seed) };
                    let c = classify::classify_image_rng(self.working(), &key.ext, rng, Default::default(), progress)?
                        .classification;
                    let rec = Recommendation::from_classification(&c);
                    let generation = self.bump();
                    self.classification = Some(Cached { key, generation, value: (c, rec, lehmer) });
                    self.record(Stage::Classify, t);
                }
            }
        }
        if !wants(Stage::Palette) {
            return Ok(stale);
        }
        if tainted {
            // Dry run with an unknown recommendation: report the upper bound.
            let palette_possible = !matches!(self.settings.palette, PaletteMode::Flexible | PaletteMode::Fixed(_));
            for s in [Stage::Palette, Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit] {
                if wants(s) && (s != Stage::Palette || palette_possible) {
                    stale.push(s);
                }
            }
            return Ok(stale);
        }

        // Palette candidates.
        let resolved = self.resolved_settings()?;
        let mode = resolved.mode.clone();
        if let PaletteChoice::Count(n) = resolved.palette {
            let key = PaletteKey {
                pre: self.pre_gen(),
                params: overrides::palette_params(&mode)?,
                ks: palette_range(&mode, n, self.keeps_transparent_area(&resolved.palette)),
                rng: self.palette_rng_key(resolved.seed),
            };
            if !palettes_cover(&self.palettes, &key) {
                stale.push(Stage::Palette);
                if dry {
                    tainted = true;
                } else {
                    let t = Instant::now();
                    let pre = &self.pre.as_ref().expect("preprocess has run").value;
                    let input = pre.downsampled.as_ref().unwrap_or(&pre.working);
                    let (analysis, end) = run_palette_range(input, &key.params, key.ks.0..=key.ks.1, key.rng, progress)?;
                    let value = PaletteSet { first_k: key.ks.0, candidates: analysis.candidates() };
                    let generation = self.bump();
                    self.palettes = Some(Cached { key, generation, value });
                    self.palette_rng_end = Some(end);
                    self.record(Stage::Palette, t);
                }
            }
        }
        if !wants(Stage::Segment) {
            return Ok(stale);
        }

        // Segmentation.
        let (seg_params, flags) = overrides::segment_params(&mode)?;
        let smooth_params = overrides::smooth_fit_params(&mode)?;
        let colors = if tainted { None } else { self.fixed_palette_colors(&resolved.palette, self.palette_candidates())? };
        let fixed = !matches!(resolved.palette, PaletteChoice::Flexible);
        let cfg = SegmentConfig {
            anti_aliased: seg_params.is_anti_aliased,
            fixed_palette: fixed,
            aa_rejection: flags.aa_rejection,
            cluster_colors: flags.cluster_colors,
            for_classification: false,
        };
        let seg_key = SegmentKey {
            pre: self.pre_gen(),
            params: seg_params,
            cfg,
            palette: colors.as_ref().map(|cs| cs.iter().map(|c| c.as_array().map(f32::to_bits)).collect()),
        };
        if tainted || !fresh(&self.segmentation, &seg_key) {
            stale.push(Stage::Segment);
            if dry {
                tainted = true;
            } else {
                let t = Instant::now();
                let pal = colors.map(|colors| Palette { colors });
                let opts = segment::SubPixelOptions {
                    file_type: crate::classify::file_type_code(&self.file_ext),
                    ..segment::SubPixelOptions::default()
                };
                let value = segment::run_with(self.working(), pal.as_ref(), &seg_key.params, &seg_key.cfg, &opts, progress)?;
                let generation = self.bump();
                self.segmentation = Some(Cached { key: seg_key, generation, value });
                self.hidden.clear();
                self.record(Stage::Segment, t);
            }
        }
        if !wants(Stage::Trace) {
            return Ok(stale);
        }

        // Tracing (the tracer reads the stage-3 `is_anti_aliased`).
        let trace_key = TraceKey { seg: self.segmentation.as_ref().map_or(0, |c| c.generation), aa: smooth_params.is_anti_aliased };
        if tainted || !fresh(&self.traced, &trace_key) {
            stale.push(Stage::Trace);
            if dry {
                tainted = true;
            } else {
                let t = Instant::now();
                let seg = &self.segmentation.as_ref().expect("segmentation has run").value;
                let value = trace::run(seg, trace_key.aa, progress)?;
                let generation = self.bump();
                self.traced = Some(Cached { key: trace_key, generation, value });
                self.record(Stage::Trace, t);
            }
        }
        if !wants(Stage::Smooth) {
            return Ok(stale);
        }

        // Contour smoothing.
        let smooth_key = SmoothKey {
            trace: self.traced.as_ref().map_or(0, |c| c.generation),
            params: overrides::smoothing_key(&smooth_params),
            seed: resolved.seed,
        };
        if tainted || !fresh(&self.smoothed, &smooth_key) {
            stale.push(Stage::Smooth);
            if dry {
                tainted = true;
            } else {
                let t = Instant::now();
                let mut g = self.traced.as_ref().expect("trace has run").value.clone();
                smooth::run(&mut g, self.working(), &smooth_params, smooth_key.seed, progress)?;
                let generation = self.bump();
                self.smoothed = Some(Cached { key: smooth_key, generation, value: g });
                self.record(Stage::Smooth, t);
            }
        }
        if !wants(Stage::Fit) {
            return Ok(stale);
        }

        // Bézier fitting.
        let fit_key =
            FitKey { smooth: self.smoothed.as_ref().map_or(0, |c| c.generation), params: overrides::fitting_key(&smooth_params) };
        if tainted || !fresh(&self.fitted, &fit_key) {
            stale.push(Stage::Fit);
            if !dry {
                let t = Instant::now();
                let mut g = self.smoothed.as_ref().expect("smooth has run").value.clone();
                fit::run(&mut g, &smooth_params, progress)?;
                let generation = self.bump();
                self.fitted = Some(Cached { key: fit_key, generation, value: g });
                self.record(Stage::Fit, t);
            }
        }
        Ok(stale)
    }
}

/// Clamp helper on [`Stage`] by run order.
trait StageOrder {
    fn min_by_order(self, other: Stage) -> Stage;
}

impl StageOrder for Stage {
    fn min_by_order(self, other: Stage) -> Stage {
        if order(self) <= order(other) { self } else { other }
    }
}
