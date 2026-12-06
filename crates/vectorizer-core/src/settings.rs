//! User-facing settings (what the wizard and CLI expose). Mapping to `EngineParams`
//! overrides is the pipeline's job (see `pipeline::overrides`).
//!
//! Modes: `advanced = Some(..)` is advanced mode (always starts from `artwork_blended_medium`);
//! otherwise basic mode, where `category`/`quality` left at `None` are filled from the
//! classifier's recommendation (automatic mode = both `None`).

use crate::types::{Color4, Rgba8};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ImageCategory {
    Photograph,
    /// "Artwork with blended edges" — anti-aliased.
    ArtworkBlended,
    /// "Artwork without blending" — crisp / aliased.
    ArtworkCrisp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Quality {
    /// Above `High`. Each category has its own
    /// preset for it (`Preset::ArtworkCrispVeryHigh`, `ArtworkBlendedVeryHigh`, `PhotoVeryHigh`).
    VeryHigh,
    High,
    Medium,
    Low,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PaletteMode {
    /// Let the classifier choose.
    Auto,
    TwoColors,
    /// User-supplied fixed palette (at most 24 colours).
    Fixed(Vec<[f32; 4]>),
    /// Fixed count, engine picks the colours.
    FixedCount(u8),
    /// Unlimited / flexible.
    Flexible,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FlattenMode {
    /// Composite alpha over this colour before processing (the user's explicit
    /// "flatten onto colour" choice).
    Color([u8; 4]),
    /// Keep alpha ("transparent" handling). The default: for
    /// opaque inputs flattening is a no-op anyway, and inputs with alpha are not flattened
    /// unless the user asks.
    Keep,
}

/// Advanced-mode sliders, 1..=12. `None` = not in advanced mode.
///
/// Ranges (validated by the pipeline): `color_sensitivity` 0 = Low, 1 = Medium, 2 = High;
/// `anti_aliasing_rejection` 0 = AA image, reject AA artefacts; 1 = AA image, keep them;
/// 2 = not an anti-aliased image; the three sliders `segmentation_complexity`,
/// `contour_smoothness`, `curve_complexity` are 1..=12.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdvancedSettings {
    pub color_sensitivity: u8,
    pub cluster_colors: bool,
    pub segmentation_complexity: u8,
    pub min_num_pixels: u32,
    pub anti_aliasing_rejection: u8,
    pub use_palette_aa: bool,
    pub use_contour_aa: bool,
    pub contour_smoothness: u8,
    pub detect_sharp_corners: bool,
    pub curve_complexity: u8,
}

impl Default for AdvancedSettings {
    /// Default slider positions.
    fn default() -> Self {
        Self {
            color_sensitivity: 1,
            cluster_colors: true,
            segmentation_complexity: 5,
            min_num_pixels: 0,
            anti_aliasing_rejection: 0,
            use_palette_aa: true,
            use_contour_aa: true,
            contour_smoothness: 6,
            detect_sharp_corners: true,
            curve_complexity: 6,
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Settings {
    /// `None` = automatic classification.
    pub category: Option<ImageCategory>,
    pub quality: Option<Quality>,
    pub palette: PaletteMode,
    pub flatten: FlattenMode,
    pub advanced: Option<AdvancedSettings>,
    /// RNG seed for k-means initialisation and AA perturbation (used when `builtin_rng` is off).
    pub seed: u64,
    /// Use a single Lehmer PRNG sequence across the run (state 1 at pipeline start; the
    /// classifier's palette run consumes first when it runs, then the k = 2..12 palette run), so
    /// k-means seeding is reproducible for the same wizard sequence. Default on;
    /// off = seeded Xoshiro from `seed`.
    pub builtin_rng: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            category: None,
            quality: None,
            palette: PaletteMode::Auto,
            flatten: FlattenMode::Keep,
            advanced: None,
            seed: 0,
            builtin_rng: true,
        }
    }
}

impl Settings {
    pub fn fixed_palette_colors(&self) -> Option<Vec<Color4>> {
        match &self.palette {
            PaletteMode::Fixed(cs) => Some(cs.iter().map(|c| Color4::new(c[0], c[1], c[2], c[3])).collect()),
            _ => None,
        }
    }
    pub fn flatten_color(&self) -> Option<Rgba8> {
        match self.flatten {
            FlattenMode::Color(c) => Some(c),
            FlattenMode::Keep => None,
        }
    }
}
