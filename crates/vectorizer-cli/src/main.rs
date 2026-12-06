//! `vectorizer` command-line interface.
//!
//! * `info`: image size, alpha, preprocessing plan, preset(s);
//! * `convert`: one image through the pipeline to SVG / PDF / PNG;
//! * `batch`: many images in parallel (bounded pool), deterministic outputs;
//! * `eval`: convert the fixtures and compare with the reference SVGs and the sources.
//!
//! Exit codes: 0 success, 1 failure (any file in a batch), 2 usage error.
mod args;
mod run;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use vectorizer_core::io::load_image;
use vectorizer_core::params::{EngineParams, Preset};
use vectorizer_core::preprocess;
use vectorizer_core::settings::{ImageCategory, Quality};

use args::{FormatArg, QualityArg, SettingsArgs, TypeArg};

#[derive(Parser, Debug)]
#[command(name = "vectorizer", version, about = "Raster-to-vector conversion")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Show image size, alpha, preprocessing plan and the preset that would be loaded.
    Info {
        image: PathBuf,
        /// Image type; omit for automatic classification.
        #[arg(long = "type", value_enum)]
        image_type: Option<TypeArg>,
        /// Input quality; omit for automatic classification.
        #[arg(long, value_enum)]
        quality: Option<QualityArg>,
        /// Advanced mode (always starts from artwork_blended_medium).
        #[arg(long)]
        advanced: bool,
    },
    /// Vectorize one image.
    Convert {
        input: PathBuf,
        /// Output file (default: the input with the format's extension); the format comes
        /// from the extension unless --format is given.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, value_enum)]
        format: Option<FormatArg>,
        #[command(flatten)]
        settings: SettingsArgs,
        /// Print per-stage wall time.
        #[arg(long)]
        timings: bool,
        /// Write segmentation.png, traced.svg, smoothed.svg, fitted.svg and info.json here.
        #[arg(long, value_name = "DIR")]
        dump_stages: Option<PathBuf>,
        /// Mark a region (id from the Mac app or `--dump-stages` info.json) as background
        /// before export; repeatable.
        #[arg(long, value_name = "ID")]
        hide_region: Vec<u32>,
    },
    /// Vectorize many images (files or directories) in parallel.
    Batch {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output directory; each file is written as <stem>.<format>.
        #[arg(short, long = "out", visible_alias = "out-dir")]
        out: PathBuf,
        #[arg(long, value_enum, default_value = "svg")]
        format: FormatArg,
        /// Worker threads = images processed at once (default: all cores).
        #[arg(short, long)]
        jobs: Option<usize>,
        #[command(flatten)]
        settings: SettingsArgs,
        /// Print per-stage wall time for every file.
        #[arg(long)]
        timings: bool,
    },
    /// Convert the fixture PNGs with the settings of their manifest entry (or, with `--auto`,
    /// the command-line settings: automatic mode unless flags say otherwise) and compare with
    /// the reference SVGs and the sources.
    Eval {
        #[arg(long, default_value = "tests/fixtures")]
        fixtures: PathBuf,
        /// Where our SVGs are written (<name>.svg).
        #[arg(long, default_value = "target/eval")]
        out: PathBuf,
        /// Store the JSON report as the new baseline at this path.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Write the JSON report here.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Exit non-zero when a fixture misses the pass thresholds.
        #[arg(long)]
        strict: bool,
        /// Ignore the manifest: convert every fixture with the command-line settings
        /// (automatic mode unless settings flags are given).
        #[arg(long)]
        auto: bool,
        /// Fixture manifest (default: <fixtures>/manifest.toml).
        #[arg(long, conflicts_with = "auto")]
        manifest: Option<PathBuf>,
        #[command(flatten)]
        settings: SettingsArgs,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Info { image, image_type, quality, advanced } => {
            info(&image, image_type.map(Into::into), quality.map(Into::into), advanced)
        }
        Command::Convert { input, output, format, settings, timings, dump_stages, hide_region } => {
            run::convert(&input, output.as_deref(), format, &settings, timings, dump_stages.as_deref(), &hide_region)
        }
        Command::Batch { inputs, out, format, jobs, settings, timings } => run::batch(&inputs, &out, format, jobs, &settings, timings),
        Command::Eval { fixtures, out, baseline, json, strict, auto, manifest, settings } => {
            let source = if auto { run::EvalSettings::CommandLine } else { run::EvalSettings::Manifest(manifest) };
            run::eval(&fixtures, &out, json.as_deref(), baseline.as_deref(), strict, &source, &settings)
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// Presets selectable in basic mode for the given (possibly partial) choice, in table order.
fn candidate_presets(category: Option<ImageCategory>, quality: Option<Quality>) -> Vec<(ImageCategory, Quality, Preset)> {
    use ImageCategory::*;
    use Quality::*;
    let mut out = Vec::new();
    for c in [Photograph, ArtworkBlended, ArtworkCrisp] {
        for q in [VeryHigh, High, Medium, Low] {
            if category.is_none_or(|x| x == c) && quality.is_none_or(|x| x == q) {
                out.push((c, q, Preset::for_category(c, q)));
            }
        }
    }
    out
}

fn describe_preset(p: Preset) -> Result<String> {
    let e = EngineParams::preset(p).with_context(|| format!("parsing {}", p.file_name()))?;
    Ok(format!(
        "{} (image_type_code {}, anti-aliased {}, measurement types {:?})",
        p.file_name(),
        e.image_type_code,
        e.is_anti_aliased,
        e.measurement_types
    ))
}

fn info(path: &Path, category: Option<ImageCategory>, quality: Option<Quality>, advanced: bool) -> Result<()> {
    let img = load_image(path).with_context(|| format!("loading {}", path.display()))?;
    let (w, h) = (img.width, img.height);
    let n = w as u64 * h as u64;
    let min_alpha = img.pixels.iter().map(|p| p[3]).min().unwrap_or(255);
    println!("file:        {}", path.display());
    println!("size:        {w} x {h} ({n} pixels)");
    println!(
        "alpha:       {} (min alpha {min_alpha}; transparency test alpha<250: {})",
        if img.has_alpha() { "yes" } else { "no" },
        preprocess::is_transparent(&img)
    );

    let mut work = (w, h);
    if n > preprocess::CAP_MAX_PIXELS {
        let (f, nw, nh) = preprocess::compute_new_size(w, h, preprocess::CAP_MAX_PIXELS);
        println!("size cap:    exceeds {} px -> box filter 1/{f} -> {nw} x {nh}", preprocess::CAP_MAX_PIXELS);
        work = (nw, nh);
    } else {
        println!("size cap:    within {} px, no rescale", preprocess::CAP_MAX_PIXELS);
    }
    if n > preprocess::SHRINK_MAX_PIXELS {
        let (f, nw, nh) = preprocess::compute_new_size(w, h, preprocess::SHRINK_MAX_PIXELS);
        println!("shrink:      optional shrink to {} px would give 1/{f} -> {nw} x {nh}", preprocess::SHRINK_MAX_PIXELS);
    }
    match preprocess::downsampled_size(work.0, work.1) {
        Some((dw, dh)) => println!("palette/classify copy: nearest-neighbour {dw} x {dh}"),
        None => println!("palette/classify copy: full working image (<= {} px)", preprocess::DOWNSAMPLE_MAX_UNCHANGED),
    }

    println!("palette-finding preset: {}", describe_preset(Preset::PALETTE_FINDING)?);
    if advanced {
        println!("preset:      {} [advanced mode]", describe_preset(Preset::ADVANCED_BASE)?);
        return Ok(());
    }
    let candidates = candidate_presets(category, quality);
    if let [(_, _, p)] = candidates.as_slice() {
        println!("preset:      {}", describe_preset(*p)?);
    } else {
        let what = match (category, quality) {
            (None, None) => "type and quality chosen by the classifier",
            (Some(_), None) => "quality chosen by the classifier",
            _ => "type chosen by the classifier",
        };
        println!("preset:      automatic ({what}); candidates:");
        for (c, q, p) in candidates {
            println!("  {:<15} {:<7} {}", format!("{c:?}"), format!("{q:?}"), describe_preset(p)?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn candidates_filter() {
        assert_eq!(candidate_presets(None, None).len(), 12);
        assert_eq!(
            candidate_presets(Some(ImageCategory::ArtworkCrisp), Some(Quality::VeryHigh)),
            vec![(ImageCategory::ArtworkCrisp, Quality::VeryHigh, Preset::ArtworkCrispVeryHigh)]
        );
        assert_eq!(
            candidate_presets(Some(ImageCategory::Photograph), Some(Quality::VeryHigh)),
            vec![(ImageCategory::Photograph, Quality::VeryHigh, Preset::PhotoVeryHigh)]
        );
        assert_eq!(candidate_presets(Some(ImageCategory::Photograph), None).len(), 4);
        assert_eq!(
            candidate_presets(Some(ImageCategory::ArtworkCrisp), Some(Quality::High)),
            vec![(ImageCategory::ArtworkCrisp, Quality::High, Preset::ArtworkCrispHigh)]
        );
    }

    fn convert_settings(argv: &[&str]) -> anyhow::Result<vectorizer_core::settings::Settings> {
        let mut full = vec!["vectorizer", "convert", "x.png"];
        full.extend_from_slice(argv);
        match Cli::try_parse_from(full)?.command {
            Command::Convert { settings, .. } => settings.to_settings(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn settings_flags_map_to_settings() {
        use vectorizer_core::settings::{FlattenMode, PaletteMode};
        let s = convert_settings(&[]).unwrap();
        assert_eq!(s, vectorizer_core::settings::Settings::default(), "no flags = automatic mode, alpha kept");
        let s = convert_settings(&["--mode", "basic", "--type", "crisp", "--quality", "high", "--colors", "4", "--seed", "3"]).unwrap();
        assert_eq!((s.category, s.quality, s.palette.clone(), s.seed), (Some(ImageCategory::ArtworkCrisp), Some(Quality::High), PaletteMode::FixedCount(4), 3));
        assert!(s.advanced.is_none());
        let s = convert_settings(&["--palette", "#000000,#ffffff80", "--flatten", "#ff0000"]).unwrap();
        assert_eq!(s.palette, PaletteMode::Fixed(vec![[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 128.0 / 255.0]]));
        assert_eq!(s.flatten, FlattenMode::Color([255, 0, 0, 255]));
        assert_eq!(convert_settings(&["--two-colors"]).unwrap().palette, PaletteMode::TwoColors);
        assert_eq!(convert_settings(&["--flexible"]).unwrap().palette, PaletteMode::Flexible);
        // Advanced flags imply advanced mode.
        let s = convert_settings(&["--smoothness", "9", "--aa-rejection", "off", "--no-contour-aa", "--nodes", "3", "--color-sensitivity", "high"]).unwrap();
        let a = s.advanced.unwrap();
        assert_eq!((a.contour_smoothness, a.anti_aliasing_rejection, a.use_contour_aa, a.curve_complexity, a.color_sensitivity), (9, 2, false, 3, 2));
        assert_eq!(a.segmentation_complexity, 5, "unset sliders keep their defaults");
        // Errors.
        assert!(convert_settings(&["--mode", "basic"]).is_err(), "basic needs --type");
        assert!(convert_settings(&["--mode", "basic", "--type", "crisp", "--smoothness", "3"]).is_err());
        assert!(convert_settings(&["--mode", "advanced", "--type", "crisp"]).is_err());
        assert!(convert_settings(&["--colors", "4", "--flexible"]).is_err(), "palette flags conflict");
        assert!(convert_settings(&["--colors", "30"]).is_err());
        assert!(convert_settings(&["--smoothness", "13"]).is_err());
        assert!(convert_settings(&["--palette", "#12345"]).is_err());
    }

    #[test]
    fn parses_info_flags() {
        let cli = Cli::try_parse_from(["vectorizer", "info", "x.png", "--type", "aa", "--quality", "low"]).unwrap();
        match cli.command {
            Command::Info { image_type, quality, .. } => {
                assert_eq!(image_type, Some(TypeArg::Blended));
                assert_eq!(quality, Some(QualityArg::Low));
            }
            other => panic!("{other:?}"),
        }
    }
}
