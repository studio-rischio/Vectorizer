//! Stage 1: automatic classification (image type / quality and palette mode).
//!
//! The classification run is, in order:
//!
//! 1. load the `classify` preset and build the full-resolution working image;
//! 2. a cheap crisp trial segmentation;
//! 3. the 20 image features, computed on the **full-resolution** image and the trial
//!    segmentation, then the image-type tree → `"photo 1"`, `"logo_aa N"`, `"logo 2"`; the
//!    anti-aliasing flag is `category != logo`;
//! 4. downsample the palette input; run the palette finder for k = 2..=12 with that
//!    anti-aliasing flag, reading the full-resolution edge buffer built in step 3 (see
//!    [`PaletteEdges`]); then the 62 palette features → the palette-mode tree.
//!
//! [`classify_image`] performs exactly this sequence. [`classify`] is the entry point for a
//! caller that already holds the trial segmentation and the plain candidates; it has to
//! reconstruct some palette-finder state (see its doc).
//!
//! The boolean trees used by later stages are exported as [`is_probably_shadowing_segment`],
//! [`is_probably_not_false_positive`] and [`is_probably_punctured_node`].

mod features;
mod trees;
#[cfg(test)]
mod tests;

pub use features::{
    ColorHistogram, ImageFeatures, SignalImage, edge_profile, image_features, image_features_with_edges, palette_features, signal_image,
};
pub use trees::{
    EXT_FEATURE, IMAGE_TYPE_EXTENSIONS, Split, image_type, image_type_traced, not_false_positive, palette_mode, palette_mode_traced,
    punctured_node, shadowing_segment,
};

use crate::palette::{self, PaletteAnalysis, PaletteResult};
use crate::params::{EngineParams, Preset};
use crate::segment::{self, SegmentConfig};
use crate::settings::{ImageCategory, Quality};
use crate::types::{PaletteCandidate, RgbaImage, Segmentation};
use crate::{Error, Progress, Result, Stage};

#[derive(Clone, Debug, PartialEq)]
pub struct Classification {
    pub category: ImageCategory,
    pub quality: Quality,
    /// 2 = two colours, 3..=12 = fixed palette of that size, 13 = flexible.
    pub palette_mode_code: u8,
    pub anti_aliased: bool,
}

impl Classification {
    /// Number of colours the recommendation implies: the code
    /// itself for 2..=12, 12 for flexible (13).
    pub fn num_colors(&self) -> u8 {
        self.palette_mode_code.min(12)
    }
    /// `true` when the classifier recommends the flexible (unlimited) palette.
    pub fn is_flexible(&self) -> bool {
        self.palette_mode_code >= 13
    }
}

// ---------------------------------------------------------------- extensions

/// Normalise an extension before any table lookup: leading dot added if missing, then the
/// alias map `.jpg` → `.jpeg`, `.tif` → `.tiff`. Comparison is case-sensitive.
pub fn canonical_extension(extension: &str) -> String {
    let e = if extension.starts_with('.') || extension.is_empty() { extension.to_string() } else { format!(".{extension}") };
    match e.as_str() {
        ".jpg" => ".jpeg".to_string(),
        ".tif" => ".tiff".to_string(),
        _ => e,
    }
}

/// File-type code derived from the input extension.
///
/// Compared after [`canonical_extension`]: `.gif` → 0, `.jpg`/`.jpeg` → 1, `.png` → 2, anything else → −1.
pub fn file_type_code(extension: &str) -> i32 {
    match canonical_extension(extension).as_str() {
        ".gif" => 0,
        ".jpg" | ".jpeg" => 1,
        ".png" => 2,
        _ => -1,
    }
}

/// Classifier label → (category, quality): `photo` →
/// Photograph, `logo_aa` → ArtworkBlended, `logo` → ArtworkCrisp; suffix 0 → Low, 1 → Medium,
/// 2 → High (quality codes 2 / 1 / 0).
pub fn parse_type_label(label: &str) -> Option<(ImageCategory, Quality)> {
    let (family, suffix) = label.split_once(' ')?;
    let category = match family {
        "photo" => ImageCategory::Photograph,
        "logo_aa" => ImageCategory::ArtworkBlended,
        "logo" => ImageCategory::ArtworkCrisp,
        _ => return None,
    };
    let quality = match suffix {
        "0" => Quality::Low,
        "1" => Quality::Medium,
        "2" => Quality::High,
        _ => return None,
    };
    Some((category, quality))
}

fn classification(label: &str, palette_mode_code: u8) -> Classification {
    // The tree only emits valid labels; the fallback is ArtworkBlended / Medium.
    let (category, quality) = parse_type_label(label).unwrap_or((ImageCategory::ArtworkBlended, Quality::Medium));
    Classification { category, quality, palette_mode_code, anti_aliased: category != ImageCategory::ArtworkCrisp }
}

fn label_is_anti_aliased(label: &str) -> bool {
    parse_type_label(label).is_none_or(|(c, _)| c != ImageCategory::ArtworkCrisp)
}

// ---------------------------------------------------------------- public tree wrappers

/// 42-feature shadow-segment tree used by the sub-pixel segmenter.
pub fn is_probably_shadowing_segment(f: &[f64; 42], file_type: i32) -> bool {
    shadowing_segment(f, file_type)
}
/// 42-feature false-positive tree of the sub-pixel split/merge.
pub fn is_probably_not_false_positive(f: &[f64; 42], file_type: i32) -> bool {
    not_false_positive(f, file_type)
}
/// 21-feature corner tree used by corner puncturing.
pub fn is_probably_punctured_node(f: &[f64; 21]) -> bool {
    punctured_node(f)
}

// ---------------------------------------------------------------- the classification run

/// Everything the classification run computed, for diagnostics and golden reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassificationReport {
    pub classification: Classification,
    /// Raw image-type label (`"photo 1"`, `"logo_aa 2"`, …).
    pub image_label: &'static str,
    pub image_features: ImageFeatures,
    /// Splits taken by the image-type tree, root first.
    pub image_path: Vec<Split>,
    pub palette_features: [f64; 62],
    /// Splits taken by the palette-mode tree, root first.
    pub palette_path: Vec<Split>,
    /// Palette finder output (on the downsampled image, with the classifier's AA flag).
    pub analysis: PaletteAnalysis,
    /// Number of segments of the trial segmentation.
    pub num_segments: usize,
}

/// The whole automatic classification (see the module doc). `working` is the preprocessed
/// working image (`preprocess::Preprocessed::working`: premultiplied, size-capped, flattened
/// only if the user asked for it). `file_ext` is the input file's extension (`"png"` or
/// `".png"`). `seed` seeds the palette finder's random colours.
pub fn classify_image(working: &RgbaImage, file_ext: &str, seed: u64, progress: &dyn Progress) -> Result<Classification> {
    Ok(classify_image_detailed(working, file_ext, seed, progress)?.classification)
}

/// Which edge buffer the palette finder sees during the classification run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaletteEdges {
    /// The full-resolution buffer built for the image features, read with downsampled
    /// indices (never rebuilt after the palette input is downsampled).
    #[default]
    FullResolution,
    /// A fresh edge buffer of the downsampled palette input.
    Fresh,
}

/// [`classify_image`] returning the features, tree paths and palette analysis as well.
pub fn classify_image_detailed(working: &RgbaImage, file_ext: &str, seed: u64, progress: &dyn Progress) -> Result<ClassificationReport> {
    classify_image_with(working, file_ext, seed, PaletteEdges::default(), progress)
}

/// [`classify_image_detailed`] with an explicit choice of the palette finder's edge buffer.
pub fn classify_image_with(
    working: &RgbaImage,
    file_ext: &str,
    seed: u64,
    palette_edges: PaletteEdges,
    progress: &dyn Progress,
) -> Result<ClassificationReport> {
    classify_image_rng(working, file_ext, palette::RngSource::Seeded(seed), palette_edges, progress)
}

/// [`classify_image_with`] with an explicit palette RNG. With [`palette::RngSource::Builtin`]
/// the classifier's palette run (k = 2..=12) advances the caller's Lehmer state; nothing else
/// in classification draws from it.
pub fn classify_image_rng(
    working: &RgbaImage,
    file_ext: &str,
    rng: palette::RngSource<'_>,
    palette_edges: PaletteEdges,
    progress: &dyn Progress,
) -> Result<ClassificationReport> {
    report(progress, 0.0)?;
    let params = EngineParams::preset(Preset::Classify)?;
    let cfg = SegmentConfig {
        anti_aliased: params.is_anti_aliased,
        fixed_palette: false,
        aa_rejection: false,
        cluster_colors: false,
        for_classification: true,
    };
    let trial = segment::run(working, None, &params, &cfg, progress)?;
    report(progress, 0.4)?;

    let ext = canonical_extension(file_ext);
    // The edge buffer is built once, on the full-resolution pixels, and is not rebuilt after
    // downsampling, so by default the palette finder reads this full-resolution buffer with
    // downsampled indices.
    let edges = palette::compute_edge_weights(working, &params);
    let image_features = image_features_with_edges(working, &trial, &edges)?;
    let mut image_path = Vec::new();
    let image_label = image_type_traced(&image_features.f, &ext, &mut image_path);
    report(progress, 0.6)?;

    // The anti-aliasing flag is set from the label before the palette run, and the palette
    // finder reads it (histogram, k-means and cost computation).
    let mut palette_params = params.clone();
    palette_params.is_anti_aliased = label_is_anti_aliased(image_label);
    let downsampled = crate::preprocess::downsample_for_palette(working);
    let palette_input = downsampled.as_ref().unwrap_or(working);
    let fresh;
    let palette_weights = match palette_edges {
        PaletteEdges::FullResolution => &edges,
        PaletteEdges::Fresh => {
            fresh = palette::compute_edge_weights(palette_input, &params);
            &fresh
        }
    };
    let analysis = palette::find_palettes_detailed_with_weights_rng(palette_input, &palette_params, rng, palette_weights, progress)?;
    let palette_features = palette_features(&analysis)?;
    let mut palette_path = Vec::new();
    let code = palette_mode_traced(&palette_features, &mut palette_path);
    report(progress, 1.0)?;

    Ok(ClassificationReport {
        classification: classification(image_label, code),
        image_label,
        image_features,
        image_path,
        palette_features,
        palette_path,
        analysis,
        num_segments: trial.segments.len(),
    })
}

/// Classify from an existing trial segmentation
/// and candidate palettes.
///
/// * `img` is the full-resolution working image `trial` was computed on (`classify`).
/// * `palettes` are the k = 2..=12 candidates in order, computed on the downsampled image.
/// * `file_type` is a [`file_type_code`]. The image-type tree tests a *different* extension
///   table (`.bmp .jpeg .png .tiff`); from the code only `.jpeg` (1) and `.png` (2) can be
///   recovered, so `.bmp`/`.tiff` inputs (code −1) are treated as "not in the table". Use
///   [`classify_image`] when the extension string is known.
///
/// Candidates do not carry the palette finder's peaks or cluster weights (features f36, f37,
/// f51..f61), so they are recomputed on the downsampled `img`: 16/8-bin peaks with the
/// classifier's anti-aliasing weighting, and per-colour weights from a nearest-colour
/// assignment to each candidate (pixel counts, or summed edge intensity when anti-aliased).
/// That matches the palette finder's final pass up to the 8-bit snap of the colours.
pub fn classify(img: &RgbaImage, trial: &Segmentation, palettes: &[PaletteCandidate], file_type: i32) -> Result<Classification> {
    let params = EngineParams::preset(Preset::Classify)?;
    let ext = match file_type {
        1 => ".jpeg",
        2 => ".png",
        _ => "",
    };
    let fi = image_features(img, trial, &params)?;
    let label = image_type(&fi.f, ext);
    let downsampled = crate::preprocess::downsample_for_palette(img);
    let palette_input = downsampled.as_ref().unwrap_or(img);
    let analysis = reconstruct_analysis(palette_input, palettes, label_is_anti_aliased(label), &params)?;
    let code = palette_mode(&palette_features(&analysis)?);
    Ok(classification(label, code))
}

/// Rebuild the parts of a [`PaletteAnalysis`] that plain candidates lack (see [`classify`]).
fn reconstruct_analysis(img: &RgbaImage, palettes: &[PaletteCandidate], anti_aliased: bool, params: &EngineParams) -> Result<PaletteAnalysis> {
    if palettes.len() != palette::MAX_COLORS - palette::MIN_COLORS + 1 {
        return Err(Error::InvalidParameter(format!("classify: expected 11 candidate palettes (k = 2..=12), got {}", palettes.len())));
    }
    let edges = anti_aliased.then(|| palette::compute_edge_weights(img, params));
    let mut hist = ColorHistogram::new(if params.use_16_hist_bins { 16 } else { 8 });
    for (k, &p) in img.pixels.iter().enumerate() {
        let w = edges.as_ref().map_or(1.0, |e| e.weight(k));
        hist.add(p, w);
    }
    let peaks = hist.find_peaks(params.use_26_connected_peaks);
    let mut keys: Vec<u32> = img.pixels.iter().map(|&p| palette::pack_rgba(p)).collect();
    keys.sort_unstable();
    keys.dedup();

    let mut results = Vec::with_capacity(palettes.len());
    for cand in palettes {
        let k = cand.palette.len();
        let labels = palette::assign_nearest(img, &cand.palette);
        let mut weights = vec![0f64; k];
        for (i, &l) in labels.labels.iter().enumerate() {
            if let Ok(l) = usize::try_from(l) {
                weights[l] += edges.as_ref().map_or(1.0, |e| e.intensity(i));
            }
        }
        results.push(PaletteResult {
            k,
            candidate: cand.clone(),
            color_cost: cand.score - cand.distortion,
            sum_sq_error: 10f64.powf(cand.distortion) - 1.0,
            weights,
            iterations: 0,
        });
    }
    Ok(PaletteAnalysis { results, peaks, num_distinct_colors: keys.len(), num_pixels: img.len() })
}

fn report(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Classify, frac) { Ok(()) } else { Err(Error::Cancelled) }
}
