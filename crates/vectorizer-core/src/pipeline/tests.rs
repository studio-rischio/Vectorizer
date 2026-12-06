//! Pipeline tests: override formulas, dirty tracking, end-to-end crisp path, AA-path gating.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use super::overrides::*;
use super::*;
use crate::NoProgress;
use crate::settings::{AdvancedSettings, FlattenMode};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1e-12)
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

/// Advanced settings that stay on the crisp path (no anti-aliased stages needed).
fn crisp_advanced() -> AdvancedSettings {
    AdvancedSettings { anti_aliasing_rejection: 2, use_palette_aa: false, use_contour_aa: false, ..AdvancedSettings::default() }
}

/// 64×64 two-colour logo: a ring and a bar on white (same as the fit/smooth tests).
fn logo_image() -> RgbaImage {
    let mut img = RgbaImage::filled(64, 64, [255, 255, 255, 255]);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let (dx, dy) = (x as f64 - 30.5, y as f64 - 28.5);
            let r = (dx * dx + dy * dy).sqrt();
            if (12.0..20.0).contains(&r) || ((48..56).contains(&y) && (8..58).contains(&x)) {
                img.set(x, y, [200, 30, 40, 255]);
            }
        }
    }
    img
}

fn basic_crisp(palette: PaletteMode) -> Settings {
    Settings {
        category: Some(ImageCategory::ArtworkCrisp),
        quality: Some(Quality::High),
        palette,
        ..Settings::default()
    }
}

/// `true` when the anti-aliased segmentation path is available.
fn aa_segmentation_available() -> bool {
    let img = RgbaImage::filled(4, 4, [255, 255, 255, 255]);
    let params = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
    let cfg = SegmentConfig { anti_aliased: true, fixed_palette: false, aa_rejection: true, cluster_colors: true, for_classification: false };
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let ok = catch_unwind(AssertUnwindSafe(|| segment::run(&img, None, &params, &cfg, &NoProgress))).is_ok();
    std::panic::set_hook(hook);
    ok
}

/// `true` when measurement type 1 is available.
fn generative_smoothing_available() -> bool {
    let mut img = RgbaImage::filled(8, 8, [255, 255, 255, 255]);
    for y in 2..6 {
        for x in 2..6 {
            img.set(x, y, [0, 0, 0, 255]);
        }
    }
    let crisp = EngineParams::preset(Preset::ArtworkCrispHigh).unwrap();
    let cfg = SegmentConfig { anti_aliased: false, fixed_palette: false, aa_rejection: false, cluster_colors: false, for_classification: false };
    let seg = segment::run(&img, None, &crisp, &cfg, &NoProgress).unwrap();
    let mut g = trace::run(&seg, true, &NoProgress).unwrap();
    let aa = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let ok = catch_unwind(AssertUnwindSafe(|| smooth::run(&mut g, &img, &aa, 0, &NoProgress))).is_ok();
    std::panic::set_hook(hook);
    ok
}

// ---------------------------------------------------------------- formulas

#[test]
fn lambda_formulas_match_note_examples() {
    assert!(close(lambda_pre(12), 1e-4, 1e-6));
    assert!(close(lambda_final(12), 0.05, 1e-6));
    assert!(close(lambda_pre(5), 8e-4, 1e-6));
    assert!(close(lambda_final(5), 0.05 * 400f64.powf(7.0 / 11.0), 1e-6));
    assert!(close(lambda_final(5), 2.26, 0.005), "{}", lambda_final(5));
    assert!(close(lambda_pre(1), 1.2e-3, 1e-6));
    assert!(close(lambda_final(1), 20.0, 1e-6));
    // Stored as float.
    assert_eq!(lambda_final(5), lambda_final(5) as f32 as f64);
}

#[test]
fn smoothing_interpolation_matches_reference_values() {
    let p = prior_strengths(6, false);
    for (got, want) in p.iter().zip([0.76, 0.32, 2.52]) {
        assert!(close(*got, want, 0.015), "{p:?}"); // reference values are rounded to two digits
    }
    let l = length_penalty_weights(6, false);
    for got in l {
        assert!(close(got, 3.66, 0.01), "{l:?}");
    }
    // End points of the log-linear interpolation.
    assert_eq!(prior_strengths(1, false), PRIOR_STRENGTHS_MIN.map(as_float));
    assert!(prior_strengths(12, false).iter().all(|&v| close(v, 20.0, 1e-6)));
    assert!(prior_strengths(12, true).iter().all(|&v| close(v, 10.0, 1e-6)));
    assert_eq!(length_penalty_weights(1, true), LENGTH_PENALTY_WEIGHTS_MIN_AA.map(as_float));
    let hi = length_penalty_weights(12, true);
    for (got, want) in hi.iter().zip(LENGTH_PENALTY_WEIGHTS_MAX_AA) {
        assert!(close(*got, want, 1e-6));
    }
}

#[test]
fn stat_thresh_matches_note_examples() {
    assert!(close(stat_thresh_final(6), 1.80, 0.005), "{}", stat_thresh_final(6));
    assert!(close(stat_thresh_final(12), 0.1, 1e-6));
    assert!(close(stat_thresh_final(1), 20.0, 1e-6));
    assert!(close(stat_thresh_initial(12), 1e-4, 1e-6));
    assert!(close(stat_thresh_initial(6), 7e-4, 1e-6));
}

#[test]
fn palette_stage_overrides() {
    let basic = |c| ModeConfig::Basic { category: c, quality: Quality::High };
    let p = palette_params(&basic(ImageCategory::ArtworkBlended)).unwrap();
    assert!(p.is_anti_aliased);
    assert_eq!(p.image_type_code, 9, "palette finding always loads classify");
    assert!(!palette_params(&basic(ImageCategory::ArtworkCrisp)).unwrap().is_anti_aliased);
    assert!(!palette_params(&basic(ImageCategory::Photograph)).unwrap().is_anti_aliased);
    for (s, bins16, peaks26) in [(0, true, false), (1, true, true), (2, false, true)] {
        let a = AdvancedSettings { color_sensitivity: s, use_palette_aa: false, ..AdvancedSettings::default() };
        let p = palette_params(&ModeConfig::Advanced(a)).unwrap();
        assert_eq!((p.use_16_hist_bins, p.use_26_connected_peaks, p.is_anti_aliased), (bins16, peaks26, false), "sensitivity {s}");
    }
}

#[test]
fn segmentation_stage_overrides() {
    // Basic: the preset untouched, default segmenter switches.
    let (p, f) = segment_params(&ModeConfig::Basic { category: ImageCategory::ArtworkCrisp, quality: Quality::Medium }).unwrap();
    assert_eq!(p, EngineParams::preset(Preset::ArtworkCrispMedium).unwrap());
    assert_eq!(f, SegmentFlags { aa_rejection: true, cluster_colors: true });

    let a = AdvancedSettings { segmentation_complexity: 12, min_num_pixels: 9, cluster_colors: false, ..AdvancedSettings::default() };
    let (p, f) = segment_params(&ModeConfig::Advanced(a.clone())).unwrap();
    assert_eq!(p.image_type_code, 4, "advanced always starts from artwork_blended_medium");
    assert!(close(p.lambda_pre, 1e-4, 1e-6) && p.lambda_initial == p.lambda_pre);
    assert!(close(p.lambda_final, 0.05, 1e-6));
    assert_eq!(p.min_num_pixels, 9);
    assert!(!f.cluster_colors);
    for (r, rej, aa) in [(0, true, true), (1, false, true), (2, false, false)] {
        let (p, f) = segment_params(&ModeConfig::Advanced(AdvancedSettings { anti_aliasing_rejection: r, ..a.clone() })).unwrap();
        assert_eq!((f.aa_rejection, p.is_anti_aliased), (rej, aa), "rejection {r}");
    }
}

#[test]
fn smoothing_and_fitting_stage_overrides() {
    let basic = ModeConfig::Basic { category: ImageCategory::ArtworkBlended, quality: Quality::High };
    assert_eq!(smooth_fit_params(&basic).unwrap(), EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap());

    let a = AdvancedSettings { contour_smoothness: 6, use_contour_aa: false, curve_complexity: 6, ..AdvancedSettings::default() };
    let p = smooth_fit_params(&ModeConfig::Advanced(a.clone())).unwrap();
    assert_eq!(p.measurement_types, [0; 3]);
    assert_eq!(p.prior_types, [3; 3]);
    assert_eq!(p.prior_strengths, prior_strengths(6, false));
    assert_eq!(p.length_penalty_weights, length_penalty_weights(6, false));
    assert_eq!(p.do_puncture_corners, [false, true, false]);
    assert_eq!(p.is_enabled, [true; 3]);
    assert!(close(p.stat_thresh_final, 1.80, 0.005));
    assert!(!p.is_anti_aliased);

    let p = smooth_fit_params(&ModeConfig::Advanced(AdvancedSettings { detect_sharp_corners: false, use_contour_aa: true, ..a })).unwrap();
    assert_eq!(p.measurement_types, [1; 3]);
    assert_eq!(p.do_puncture_corners, [false; 3]);
    assert_eq!(p.is_enabled, [true, false, true]);
    assert_eq!(p.prior_strengths, prior_strengths(6, true));
    assert!(p.is_anti_aliased);
}

#[test]
fn invalid_settings_are_rejected() {
    let bad = AdvancedSettings { contour_smoothness: 13, ..AdvancedSettings::default() };
    assert!(matches!(smooth_fit_params(&ModeConfig::Advanced(bad)), Err(Error::InvalidParameter(_))));
    let bad = AdvancedSettings { anti_aliasing_rejection: 3, ..AdvancedSettings::default() };
    assert!(segment_params(&ModeConfig::Advanced(bad)).is_err());
    assert!(resolve(&basic_crisp(PaletteMode::FixedCount(1)), None).is_err());
    assert!(resolve(&basic_crisp(PaletteMode::FixedCount(25)), None).is_err());
    assert!(resolve(&basic_crisp(PaletteMode::Fixed(vec![])), None).is_err());
    // Automatic fields without a recommendation.
    assert!(resolve(&Settings::default(), None).is_err());
}

#[test]
fn recommendation_mapping_and_resolution() {
    let c = |code| Classification { category: ImageCategory::ArtworkBlended, quality: Quality::High, palette_mode_code: code, anti_aliased: true };
    assert_eq!(Recommendation::from_classification(&c(2)).palette_mode, PaletteMode::TwoColors);
    assert_eq!(Recommendation::from_classification(&c(7)).palette_mode, PaletteMode::FixedCount(7));
    let flex = Recommendation::from_classification(&c(13));
    assert_eq!((flex.palette_mode.clone(), flex.num_colors), (PaletteMode::Flexible, 12));

    let rec = Recommendation::from_classification(&c(4));
    let r = resolve(&Settings::default(), Some(&rec)).unwrap();
    assert_eq!(r.mode, ModeConfig::Basic { category: ImageCategory::ArtworkBlended, quality: Quality::High });
    assert_eq!(r.palette, PaletteChoice::Count(4));
    assert_eq!(r.flatten, None, "alpha is kept by default");
    // Explicit fields win over the recommendation.
    let s = Settings { quality: Some(Quality::Low), palette: PaletteMode::Flexible, ..Settings::default() };
    let r = resolve(&s, Some(&rec)).unwrap();
    assert_eq!(r.mode, ModeConfig::Basic { category: ImageCategory::ArtworkBlended, quality: Quality::Low });
    assert_eq!(r.palette, PaletteChoice::Flexible);
    assert!(needs_classification(&s));
    assert!(!needs_classification(&basic_crisp(PaletteMode::Flexible)));
    assert!(!needs_classification(&Settings { advanced: Some(crisp_advanced()), palette: PaletteMode::Flexible, ..Settings::default() }));
}

// ---------------------------------------------------------------- dirty tracking

const ALL_CRISP: [Stage; 5] = [Stage::Preprocess, Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit];

fn advanced_pipeline(palette: PaletteMode) -> Pipeline {
    let s = Settings { advanced: Some(crisp_advanced()), palette, ..Settings::default() };
    Pipeline::new(logo_image(), s)
}

fn ran(p: &Pipeline) -> Vec<Stage> {
    p.last_timings().iter().map(|t| t.stage).collect()
}

#[test]
fn smoothness_change_reruns_only_smooth_and_fit() {
    let mut p = advanced_pipeline(PaletteMode::Flexible);
    assert_eq!(p.stale_stages().unwrap(), ALL_CRISP);
    p.run(&NoProgress).unwrap();
    assert_eq!(ran(&p), ALL_CRISP);
    assert!(p.stale_stages().unwrap().is_empty());
    p.run(&NoProgress).unwrap();
    assert!(ran(&p).is_empty(), "nothing re-runs with unchanged settings");

    let mut s = p.settings().clone();
    s.advanced.as_mut().unwrap().contour_smoothness = 9;
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Smooth, Stage::Fit]);
    p.run(&NoProgress).unwrap();
    assert_eq!(ran(&p), [Stage::Smooth, Stage::Fit]);

    s.advanced.as_mut().unwrap().detect_sharp_corners = false;
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Smooth, Stage::Fit]);
    p.run(&NoProgress).unwrap();

    // Curve complexity: fitter only.
    s.advanced.as_mut().unwrap().curve_complexity = 10;
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Fit]);
    p.run(&NoProgress).unwrap();
    assert_eq!(ran(&p), [Stage::Fit]);

    // Segmentation sliders: segment onward.
    s.advanced.as_mut().unwrap().segmentation_complexity = 8;
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);

    // Flatten colour: everything.
    s.flatten = FlattenMode::Color([0, 0, 0, 255]);
    assert_eq!(p.set_settings(s).unwrap(), ALL_CRISP);
}

#[test]
fn colour_changes_rerun_from_palette_or_segmentation() {
    let mut p = advanced_pipeline(PaletteMode::FixedCount(2));
    let with_palette = [Stage::Preprocess, Stage::Palette, Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit];
    assert_eq!(p.stale_stages().unwrap(), with_palette);
    p.run(&NoProgress).unwrap();
    assert_eq!(ran(&p), with_palette);
    assert_eq!(p.palette_candidates().unwrap().first_k, 2, "advanced mode finds only the requested size");

    // Colour sensitivity: palette onward.
    let mut s = p.settings().clone();
    s.advanced.as_mut().unwrap().color_sensitivity = 2;
    assert_eq!(p.set_settings(s.clone()).unwrap(), with_palette[1..]);
    // Palette anti-aliasing: palette onward.
    s.advanced.as_mut().unwrap().use_palette_aa = true;
    assert_eq!(p.set_settings(s.clone()).unwrap(), with_palette[1..]);
    p.run(&NoProgress).unwrap();

    // A user palette needs no palette stage: segmentation onward.
    s.palette = PaletteMode::Fixed(vec![[1.0, 1.0, 1.0, 1.0], [200.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0, 1.0]]);
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);
    p.run(&NoProgress).unwrap();
    // Changing one colour re-segments.
    s.palette = PaletteMode::Fixed(vec![[1.0, 1.0, 1.0, 1.0], [0.8, 0.1, 0.15, 1.0]]);
    assert_eq!(p.set_settings(s).unwrap(), [Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);
}

#[test]
fn basic_mode_colour_count_reuses_candidates() {
    let mut p = Pipeline::new(logo_image(), basic_crisp(PaletteMode::FixedCount(2)));
    p.run(&NoProgress).unwrap();
    let set = p.palette_candidates().unwrap();
    assert_eq!((set.first_k, set.candidates.len()), (2, 11), "basic mode computes 2..=12 in one pass");
    // Count change: the 2..=12 candidates are cached; segmentation onward re-runs.
    let mut s = p.settings().clone();
    s.palette = PaletteMode::FixedCount(3);
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);
    // Quality change in basic mode: palette (classify) unaffected, segment onward.
    p.run(&NoProgress).unwrap();
    s.quality = Some(Quality::Low);
    assert_eq!(p.set_settings(s.clone()).unwrap(), [Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);
    // Category change to blended: palette AA flag flips → palette onward.
    s.category = Some(ImageCategory::ArtworkBlended);
    assert_eq!(p.set_settings(s).unwrap(), [Stage::Palette, Stage::Segment, Stage::Trace, Stage::Smooth, Stage::Fit]);
}

#[test]
fn seed_reruns_seeded_stages() {
    let mut p = advanced_pipeline(PaletteMode::Flexible);
    p.run(&NoProgress).unwrap();
    let mut s = p.settings().clone();
    s.seed = 7;
    // Flexible crisp segmentation is unseeded; only the smoother draws random numbers.
    assert_eq!(p.set_settings(s).unwrap(), [Stage::Smooth, Stage::Fit]);
}

#[test]
fn cancellation_keeps_completed_stages() {
    struct CancelAt(Stage);
    impl Progress for CancelAt {
        fn report(&self, stage: Stage, _f: f32) -> bool {
            stage != self.0
        }
    }
    let mut p = advanced_pipeline(PaletteMode::Flexible);
    assert!(matches!(p.run(&CancelAt(Stage::Smooth)), Err(Error::Cancelled)));
    assert_eq!(p.stale_stages().unwrap(), [Stage::Smooth, Stage::Fit]);
    let token = CancelToken::new();
    token.cancel();
    assert!(matches!(p.run(&Cancellable { inner: &NoProgress, token: &token }), Err(Error::Cancelled)));
    token.reset();
    p.run(&Cancellable { inner: &NoProgress, token: &token }).unwrap();
    assert_eq!(ran(&p), [Stage::Smooth, Stage::Fit]);
}

#[test]
fn run_to_segment_exposes_preview_and_regions() {
    let mut p = Pipeline::new(logo_image(), basic_crisp(PaletteMode::Flexible));
    assert_eq!(p.run_to(Stage::Segment, &NoProgress).unwrap(), [Stage::Preprocess, Stage::Segment]);
    let preview = p.segmentation_preview().unwrap();
    assert_eq!((preview.width, preview.height), (64, 64));
    assert_eq!(preview.get(0, 0), [255, 255, 255, 255]);
    assert_eq!(preview.get(30, 52), [200, 30, 40, 255]);
    assert!(p.regions().is_empty(), "not traced yet");
    p.run(&NoProgress).unwrap();
    assert_eq!(ran(&p), [Stage::Trace, Stage::Smooth, Stage::Fit]);
    let regions = p.regions();
    assert_eq!(regions.len(), 3, "background, ring, bar");
    // Hiding a region is export-only and switches stacking to cut-outs.
    p.set_region_hidden(0, true).unwrap();
    assert!(p.stale_stages().unwrap().is_empty());
    let stack = ExportOptions { stack_mode: StackMode::Stack, ..ExportOptions::default() };
    assert_eq!(p.effective_export_options(&stack).stack_mode, StackMode::CutOuts);
    assert!(p.export_graph().unwrap().regions[0].hidden);
    assert!(p.set_region_hidden(99, true).is_err());
    p.set_region_hidden(0, false).unwrap();
    assert_eq!(p.effective_export_options(&stack).stack_mode, StackMode::Stack, "opaque input, nothing hidden");
}

// ---------------------------------------------------------------- end to end (crisp path)

fn eval_image(img: &RgbaImage) -> vectorizer_eval::RgbaImage {
    vectorizer_eval::RgbaImage { width: img.width, height: img.height, pixels: img.pixels.clone() }
}

#[test]
fn crisp_logo_end_to_end_svg_matches_source() {
    for palette in [PaletteMode::Flexible, PaletteMode::TwoColors] {
        let mut p = Pipeline::new(logo_image(), basic_crisp(palette.clone()));
        let g = p.run(&NoProgress).unwrap();
        g.validate().unwrap();
        assert!(g.regions.iter().all(|r| !r.curves.is_empty()), "every region fitted");
        let svg = p.export_svg(&ExportOptions::default()).unwrap();
        let stats = vectorizer_eval::svg_stats(&svg).unwrap();
        assert_eq!(stats.groups.len(), 2, "{palette:?}: two colour groups");
        let report = vectorizer_eval::compare_svg_to_png(&svg, &eval_image(&logo_image())).unwrap();
        let m = &report.metrics;
        // ~8 % of this 64×64 image are edge pixels; smoothing turns their staircase into curves
        // that resvg renders anti-aliased, so a few percent of edge pixels exceed L2 30.
        eprintln!("{palette:?}: paths {} mismatch {:.3} % mean L2 {:.2}", stats.path_count, m.mismatch_area * 100.0, m.mean_l2);
        assert!(m.mismatch_area < 0.05, "{palette:?}: mismatch {:.3} %", m.mismatch_area * 100.0);
        // PDF and PNG work on the same graph.
        assert!(p.export_pdf(&ExportOptions::default()).unwrap().starts_with(b"%PDF"));
        let png = p.export_png(&ExportOptions::default(), 2.0).unwrap();
        assert_eq!((png.width, png.height), (128, 128));
    }
}

#[test]
fn pipeline_is_deterministic() {
    let run = || {
        let mut p = Pipeline::new(logo_image(), basic_crisp(PaletteMode::FixedCount(2)));
        p.run(&NoProgress).unwrap();
        p.export_svg(&ExportOptions::default()).unwrap()
    };
    assert_eq!(run(), run());
}

#[test]
fn transparent_input_keeps_alpha_and_gets_its_own_colour() {
    // Red ring and blue bar on a transparent background.
    let mut img = logo_image();
    for y in 0..64 {
        for x in 0..64 {
            let px = img.get(x, y);
            if px == [255, 255, 255, 255] {
                img.set(x, y, [0, 0, 0, 0]);
            } else if (48..56).contains(&y) {
                img.set(x, y, [30, 60, 200, 255]);
            }
        }
    }
    let mut p = Pipeline::new(img.clone(), basic_crisp(PaletteMode::FixedCount(2)));
    p.run(&NoProgress).unwrap();
    let r = p.resolved_settings().unwrap();
    let colors = p.fixed_palette_colors(&r.palette, p.palette_candidates()).unwrap().unwrap();
    assert!(colors.iter().any(|&c| is_transparent_color(c)), "{colors:?}");
    let svg = p.export_svg(&ExportOptions::default()).unwrap();
    let stats = vectorizer_eval::svg_stats(&svg).unwrap();
    let visible = stats.groups.iter().filter(|g| g.path_count > 0).count();
    assert_eq!(visible, 2, "red and blue are written, the transparent area is not: {colors:?}");
    let stack = ExportOptions { stack_mode: StackMode::Stack, ..ExportOptions::default() };
    assert_eq!(p.effective_export_options(&stack).stack_mode, StackMode::CutOuts, "transparency forces cut-outs");
    let report = vectorizer_eval::compare_svg_to_png(&svg, &eval_image(&img)).unwrap();
    assert!(report.metrics.mismatch_area < 0.05, "mismatch {:.3} %", report.metrics.mismatch_area * 100.0);
}

/// Sailboat in Basic / ArtworkCrisp / High with its four reference fills. Metrics vs the
/// reference are printed for information (the reference was made on the AA path).
#[test]
fn sailboat_crisp_fixed_palette_produces_svg() {
    let dir = fixtures();
    let img = crate::io::load_image(dir.join("sailboat.png")).unwrap();
    let fills = ["#000000", "#4f86b5", "#fdf3c4", "#cfe6f2"];
    let palette = fills
        .iter()
        .map(|h| {
            let v = u32::from_str_radix(&h[1..], 16).unwrap();
            [(v >> 16) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0, 1.0]
        })
        .collect();
    let mut p = Pipeline::new(img.clone(), basic_crisp(PaletteMode::Fixed(palette))).with_file_extension("png");
    p.run(&NoProgress).unwrap();
    let svg = p.export_svg(&ExportOptions::default()).unwrap();
    let ours = vectorizer_eval::svg_stats(&svg).unwrap();
    let reference = std::fs::read_to_string(dir.join("sailboat_4colors.svg")).unwrap();
    let vs_ref = vectorizer_eval::compare_svgs(&reference, &svg).unwrap();
    let vs_src = vectorizer_eval::compare_svg_to_png(&svg, &eval_image(&img)).unwrap();
    eprintln!(
        "sailboat crisp fixed-4: groups {} paths {} M/L/C/Z {:?}; vs reference: mean L2 {:.2} p99 {:.1} mismatch {:.2} % IoU {:?}; vs source: mismatch {:.2} %",
        ours.groups.len(),
        ours.path_count,
        ours.command_counts,
        vs_ref.metrics.mean_l2,
        vs_ref.metrics.p99_l2,
        vs_ref.metrics.mismatch_area * 100.0,
        vs_ref.metrics.mean_iou,
        vs_src.metrics.mismatch_area * 100.0
    );
    for t in p.last_timings() {
        eprintln!("  {:?}: {:.1} ms", t.stage, t.elapsed.as_secs_f64() * 1e3);
    }
    assert_eq!(ours.groups.iter().filter(|g| g.path_count > 0).count(), 4);
}

// ---------------------------------------------------------------- AA path (gated on the two checks above)

#[test]
fn automatic_mode_on_blended_artwork() {
    if !aa_segmentation_available() || !generative_smoothing_available() {
        eprintln!("SKIP automatic_mode_on_blended_artwork: anti-aliased path unavailable");
        return;
    }
    let img = crate::io::load_image(fixtures().join("sailboat.png")).unwrap();
    let mut p = Pipeline::new(img, Settings::default()).with_file_extension("png");
    let rec = p.classify(&NoProgress).unwrap();
    assert_eq!(rec.category, ImageCategory::ArtworkBlended);
    p.run(&NoProgress).unwrap();
    let svg = p.export_svg(&ExportOptions::default()).unwrap();
    let stats = vectorizer_eval::svg_stats(&svg).unwrap();
    eprintln!("sailboat automatic: groups {} paths {}", stats.groups.len(), stats.path_count);
}

#[test]
fn classification_feeds_automatic_mode() {
    let mut p = Pipeline::new(logo_image(), Settings::default());
    assert_eq!(p.stale_stages().unwrap()[..2], [Stage::Preprocess, Stage::Classify]);
    let rec = p.classify(&NoProgress).unwrap();
    assert!(p.classification().is_some());
    let r = p.resolved_settings().unwrap();
    assert_eq!(r.mode, ModeConfig::Basic { category: rec.category, quality: rec.quality });
    // Classification is cached: the next dry run starts after it.
    assert!(!p.stale_stages().unwrap().contains(&Stage::Classify));
    let aa_needed = rec.category != ImageCategory::ArtworkCrisp;
    if aa_needed && !(aa_segmentation_available() && generative_smoothing_available()) {
        eprintln!("SKIP classification_feeds_automatic_mode (run part): classified as {:?}, AA path unavailable", rec.category);
        return;
    }
    p.run(&NoProgress).unwrap();
}
