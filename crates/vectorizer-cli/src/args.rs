//! Settings flags shared by `convert`, `batch` and `eval`, and their mapping to
//! [`Settings`] / [`ExportOptions`].
use anyhow::{Result, bail};
use clap::{Args, ValueEnum};
use vectorizer_core::export::{ExportOptions, StackMode};
use vectorizer_core::settings::{AdvancedSettings, FlattenMode, ImageCategory, PaletteMode, Quality, Settings};

/// Image type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum TypeArg {
    /// Photograph.
    Photo,
    /// Artwork with blended (anti-aliased) edges.
    #[value(alias = "aa", alias = "artwork-blended")]
    Blended,
    /// Artwork without blending (crisp, aliased edges).
    #[value(alias = "artwork-crisp", alias = "logo")]
    Crisp,
}

impl From<TypeArg> for ImageCategory {
    fn from(t: TypeArg) -> Self {
        match t {
            TypeArg::Photo => ImageCategory::Photograph,
            TypeArg::Blended => ImageCategory::ArtworkBlended,
            TypeArg::Crisp => ImageCategory::ArtworkCrisp,
        }
    }
}

/// Input quality (artwork) / output detail (photo).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum QualityArg {
    /// More shapes and tighter curves than `high`.
    VeryHigh,
    High,
    Medium,
    Low,
}

impl From<QualityArg> for Quality {
    fn from(q: QualityArg) -> Self {
        match q {
            QualityArg::VeryHigh => Quality::VeryHigh,
            QualityArg::High => Quality::High,
            QualityArg::Medium => Quality::Medium,
            QualityArg::Low => Quality::Low,
        }
    }
}

/// Processing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ModeArg {
    /// The classifier picks type, quality and palette; explicit flags override single fields.
    Auto,
    /// `--type` is required; the rest may come from the classifier.
    Basic,
    /// Advanced sliders over artwork_blended_medium (implied by any advanced flag).
    Advanced,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SensitivityArg {
    Low,
    Medium,
    High,
}

/// The three-state "anti-aliasing artefact rejection" field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum AaRejectionArg {
    /// Anti-aliased image, reject AA artefacts (0, the default).
    Reject,
    /// Anti-aliased image, keep AA artefacts (1).
    Keep,
    /// Not an anti-aliased image (2).
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum StackArg {
    /// Shapes stacked on top of each other.
    Stack,
    /// Each shape cut out of the shapes below it.
    Cutouts,
    /// Cut-outs grouped by colour (`<g id="#rrggbbaa">`, the default).
    Grouped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FormatArg {
    Svg,
    Pdf,
    Png,
}

impl FormatArg {
    pub fn extension(self) -> &'static str {
        match self {
            FormatArg::Svg => "svg",
            FormatArg::Pdf => "pdf",
            FormatArg::Png => "png",
        }
    }
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "svg" => Some(FormatArg::Svg),
            "pdf" => Some(FormatArg::Pdf),
            "png" => Some(FormatArg::Png),
            _ => None,
        }
    }
}

/// Vectorization settings (image type and quality, palette, advanced sliders, export options).
#[derive(Args, Clone, Debug, PartialEq)]
pub struct SettingsArgs {
    /// Processing mode; default: advanced if any advanced flag is given, else automatic.
    #[arg(long, value_enum)]
    pub mode: Option<ModeArg>,
    /// Image type; omit for automatic classification.
    #[arg(long = "type", value_enum)]
    pub image_type: Option<TypeArg>,
    /// Input quality / output detail; omit for automatic classification.
    #[arg(long, value_enum)]
    pub quality: Option<QualityArg>,

    /// Fixed number of palette colours (2..=24), chosen by the palette finder.
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=24), conflicts_with_all = ["palette", "two_colors", "flexible"])]
    pub colors: Option<u8>,
    /// Fixed user palette: comma-separated `#rrggbb[aa]` colours.
    #[arg(long, conflicts_with_all = ["two_colors", "flexible"])]
    pub palette: Option<String>,
    /// Two-colour palette.
    #[arg(long, conflicts_with = "flexible")]
    pub two_colors: bool,
    /// Flexible (unlimited) palette.
    #[arg(long)]
    pub flexible: bool,
    /// Flatten alpha onto this colour (`#rrggbb[aa]`) before processing; default: keep alpha.
    #[arg(long)]
    pub flatten: Option<String>,
    /// RNG seed (palette k-means, classifier palette run, smoother perturbation). Without it the
    /// engine uses a fixed built-in sequence, so results are repeatable either way.
    #[arg(long)]
    pub seed: Option<u64>,

    /// [advanced] Colour sensitivity of the palette finder.
    #[arg(long, value_enum, help_heading = "Advanced")]
    pub color_sensitivity: Option<SensitivityArg>,
    /// [advanced] Disable the anti-aliasing engine of the palette finder.
    #[arg(long, help_heading = "Advanced")]
    pub no_palette_aa: bool,
    /// [advanced] Segmentation complexity 1..=12 (12 = most segments; default 5).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=12), help_heading = "Advanced")]
    pub complexity: Option<u8>,
    /// [advanced] Minimum number of pixels per segment (default 0).
    #[arg(long, help_heading = "Advanced")]
    pub min_pixels: Option<u32>,
    /// [advanced] Anti-aliasing artefact rejection.
    #[arg(long, value_enum, help_heading = "Advanced")]
    pub aa_rejection: Option<AaRejectionArg>,
    /// [advanced] Disable colour clustering.
    #[arg(long, help_heading = "Advanced")]
    pub no_cluster_colors: bool,
    /// [advanced] Contour smoothness 1..=12 (12 = smoothest; default 6).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=12), help_heading = "Advanced")]
    pub smoothness: Option<u8>,
    /// [advanced] Do not detect sharp corners.
    #[arg(long, help_heading = "Advanced")]
    pub no_sharp_corners: bool,
    /// [advanced] Curve complexity / number of nodes 1..=12 (12 = most nodes; default 6).
    #[arg(long, alias = "nodes", value_parser = clap::value_parser!(u8).range(1..=12), help_heading = "Advanced")]
    pub curve_complexity: Option<u8>,
    /// [advanced] Disable the anti-aliasing engine of the contour smoother.
    #[arg(long, help_heading = "Advanced")]
    pub no_contour_aa: bool,

    /// Stacking of shapes in the output (forced to cut-outs for transparent inputs).
    #[arg(long, value_enum, default_value = "grouped", help_heading = "Export")]
    pub stack_mode: StackArg,
    /// Stroke each shape in its own colour (seam defence).
    #[arg(long, help_heading = "Export")]
    pub stroke: bool,
    /// Scale factor for PNG output.
    #[arg(long, default_value_t = 1.0, help_heading = "Export")]
    pub png_scale: f64,
}

/// Parse `#rrggbb`, `#rrggbbaa` (leading `#` optional) into straight RGBA bytes.
pub fn parse_hex_color(s: &str) -> Result<[u8; 4]> {
    let h = s.trim().trim_start_matches('#');
    if !(h.len() == 6 || h.len() == 8) || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid colour {s:?}: expected #rrggbb or #rrggbbaa");
    }
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).expect("validated hex");
    Ok([byte(0), byte(2), byte(4), if h.len() == 8 { byte(6) } else { 255 }])
}

impl SettingsArgs {
    fn any_advanced(&self) -> bool {
        self.color_sensitivity.is_some()
            || self.no_palette_aa
            || self.complexity.is_some()
            || self.min_pixels.is_some()
            || self.aa_rejection.is_some()
            || self.no_cluster_colors
            || self.smoothness.is_some()
            || self.no_sharp_corners
            || self.curve_complexity.is_some()
            || self.no_contour_aa
    }

    /// The effective processing mode.
    pub fn effective_mode(&self) -> Result<ModeArg> {
        match self.mode {
            None if self.any_advanced() => Ok(ModeArg::Advanced),
            None => Ok(ModeArg::Auto),
            Some(m @ (ModeArg::Auto | ModeArg::Basic)) if self.any_advanced() => {
                bail!("advanced flags (--smoothness, --complexity, ...) need --mode advanced, not --mode {m:?}")
            }
            Some(m) => Ok(m),
        }
    }

    pub fn to_settings(&self) -> Result<Settings> {
        let mode = self.effective_mode()?;
        let advanced = match mode {
            ModeArg::Advanced => {
                if self.image_type.is_some() || self.quality.is_some() {
                    bail!("--type/--quality have no effect in advanced mode (it always starts from artwork_blended_medium)");
                }
                let d = AdvancedSettings::default();
                Some(AdvancedSettings {
                    color_sensitivity: self.color_sensitivity.map_or(d.color_sensitivity, |s| s as u8),
                    cluster_colors: !self.no_cluster_colors,
                    segmentation_complexity: self.complexity.unwrap_or(d.segmentation_complexity),
                    min_num_pixels: self.min_pixels.unwrap_or(d.min_num_pixels),
                    anti_aliasing_rejection: self.aa_rejection.map_or(d.anti_aliasing_rejection, |r| r as u8),
                    use_palette_aa: !self.no_palette_aa,
                    use_contour_aa: !self.no_contour_aa,
                    contour_smoothness: self.smoothness.unwrap_or(d.contour_smoothness),
                    detect_sharp_corners: !self.no_sharp_corners,
                    curve_complexity: self.curve_complexity.unwrap_or(d.curve_complexity),
                })
            }
            ModeArg::Basic if self.image_type.is_none() => bail!("--mode basic needs --type photo|blended|crisp"),
            _ => None,
        };
        let palette = if let Some(n) = self.colors {
            PaletteMode::FixedCount(n)
        } else if let Some(list) = &self.palette {
            let colors = list
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| parse_hex_color(s).map(|c| c.map(|b| f32::from(b) / 255.0)))
                .collect::<Result<Vec<_>>>()?;
            if colors.is_empty() || colors.len() > 24 {
                bail!("--palette needs 1..=24 colours, got {}", colors.len());
            }
            PaletteMode::Fixed(colors)
        } else if self.two_colors {
            PaletteMode::TwoColors
        } else if self.flexible {
            PaletteMode::Flexible
        } else {
            PaletteMode::Auto
        };
        let flatten = match self.flatten.as_deref() {
            None | Some("keep") => FlattenMode::Keep,
            Some(c) => FlattenMode::Color(parse_hex_color(c)?),
        };
        if !(self.png_scale.is_finite() && self.png_scale > 0.0) {
            bail!("--png-scale must be a positive number, got {}", self.png_scale);
        }
        Ok(Settings {
            category: if advanced.is_some() { None } else { self.image_type.map(Into::into) },
            quality: if advanced.is_some() { None } else { self.quality.map(Into::into) },
            palette,
            flatten,
            advanced,
            seed: self.seed.unwrap_or(0),
            builtin_rng: self.seed.is_none(),
        })
    }

    pub fn export_options(&self) -> ExportOptions {
        let stack_mode = match self.stack_mode {
            StackArg::Stack => StackMode::Stack,
            StackArg::Cutouts => StackMode::CutOuts,
            StackArg::Grouped => StackMode::CutOutsGrouped,
        };
        ExportOptions { stack_mode, stroke_shapes: self.stroke }
    }
}
