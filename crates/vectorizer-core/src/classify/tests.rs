//! Classifier tests: table-driven tree tests, feature smoke tests, fixture goldens.

use super::*;
use crate::NoProgress;
use crate::palette::Peak;
use crate::types::{Color4, Palette};

// ---------------------------------------------------------------- helpers

/// Sparse feature assignment `(index, value)` for hand-built test vectors.
type Sparse<T> = &'static [(usize, T)];

fn f20(pairs: &[(usize, f32)]) -> [f32; 20] {
    let mut f = [0f32; 20];
    for &(i, v) in pairs {
        f[i] = v;
    }
    f
}
fn f62(pairs: &[(usize, f64)]) -> [f64; 62] {
    let mut f = [0f64; 62];
    for &(i, v) in pairs {
        f[i] = v;
    }
    f
}
fn f42(pairs: &[(usize, f64)]) -> [f64; 42] {
    let mut f = [0f64; 42];
    for &(i, v) in pairs {
        f[i] = v;
    }
    f
}
fn f21(pairs: &[(usize, f64)]) -> [f64; 21] {
    let mut f = [0f64; 21];
    for &(i, v) in pairs {
        f[i] = v;
    }
    f
}

fn classify_params() -> EngineParams {
    EngineParams::preset(Preset::Classify).unwrap()
}

fn trial(img: &RgbaImage) -> Segmentation {
    let p = classify_params();
    let cfg = SegmentConfig { anti_aliased: false, fixed_palette: false, aa_rejection: false, cluster_colors: false, for_classification: true };
    segment::run(img, None, &p, &cfg, &NoProgress).unwrap()
}

fn two_colour_logo(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.set(x, y, if x < w / 2 { [200, 30, 30, 255] } else { [20, 40, 220, 255] });
        }
    }
    img
}

fn noisy_gradient(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    let mut s: u32 = 12345;
    let mut noise = || {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
        ((s >> 16) % 61) as i32 - 30
    };
    for y in 0..h {
        for x in 0..w {
            let base = [(x * 255 / w) as i32, (y * 255 / h) as i32, 128];
            let c = base.map(|b| (b + noise()).clamp(0, 255) as u8);
            img.set(x, y, [c[0], c[1], c[2], 255]);
        }
    }
    img
}

// ---------------------------------------------------------------- trees

#[test]
fn image_type_tree_leaves() {
    let cases: &[(Sparse<f32>, &str, &str)] = &[
        (&[], "", "logo_aa 2"),
        (&[(4, 1.0)], "", "logo 2"),
        (&[(4, 1.0), (18, 1e-3), (0, 0.5)], "", "logo_aa 1"),
        (&[(4, 1.0), (18, 1e-3)], "", "logo_aa 2"),
        (&[(18, 0.02), (5, 0.9), (2, 0.02), (0, 0.3), (3, 0.2)], "", "logo_aa 2"),
        (&[(18, 0.02), (5, 0.9), (2, 0.02), (0, 0.3), (3, 0.1)], "", "photo 1"),
        (&[(18, 0.02), (5, 0.9), (4, 0.99)], "", "logo 2"),
        (&[(18, 0.02), (5, 0.5), (2, 0.1), (0, 1.0)], "", "logo_aa 0"),
        (&[(18, 0.02), (5, 0.5), (2, 0.1), (0, 0.5)], "", "photo 1"),
        (&[(18, 0.02), (5, 0.5), (15, 0.05), (10, 10000.0)], "", "logo_aa 1"),
        (&[(18, 0.02), (5, 0.5), (15, 0.05), (10, 100.0)], "", "photo 1"),
        // The extension-table leaf.
        (&[(18, 0.001), (4, 0.7), (2, 0.025)], ".png", "logo_aa 1"),
        (&[(18, 0.001), (4, 0.7), (2, 0.025)], ".jpeg", "logo_aa 1"),
        (&[(18, 0.001), (4, 0.7), (2, 0.025)], ".gif", "logo_aa 2"),
        (&[(18, 0.001), (4, 0.7), (2, 0.025)], "", "logo_aa 2"),
        (&[(16, 0.2), (13, 10.0)], "", "logo_aa 0"),
        (&[(16, 0.2), (13, 100.0)], "", "logo_aa 1"),
        (&[(16, 0.2), (11, 0.01)], "", "logo_aa 2"),
        (&[(18, 0.005), (2, 0.05), (12, 3.0)], "", "logo_aa 1"),
        (&[(18, 0.005), (2, 0.02), (12, 3.0)], "", "photo 1"),
        (&[(3, 0.1), (2, 0.015), (9, 500000.0), (19, 1e-6)], "", "logo_aa 2"),
        (&[(3, 0.1), (2, 0.015), (9, 500000.0)], "", "logo_aa 1"),
        (&[(3, 0.1), (2, 0.015), (8, 0.001)], "", "logo_aa 1"),
        (&[(3, 0.1), (2, 0.015)], "", "logo_aa 2"),
    ];
    for (i, (pairs, ext, want)) in cases.iter().enumerate() {
        let f = f20(pairs);
        let mut path = Vec::new();
        assert_eq!(image_type_traced(&f, ext, &mut path), *want, "case {i}: {pairs:?} {ext}");
        assert_eq!(path[0].feature, 18, "root split is f18");
        assert!(parse_type_label(want).is_some());
    }
}

#[test]
fn image_type_threshold_is_inclusive_and_nan_takes_else() {
    // f4 exactly at 0.960049 (as f32) goes to the >= side.
    assert_eq!(image_type(&f20(&[(4, 0.960049)]), ""), "logo 2");
    let mut f = f20(&[(4, 1.0)]);
    f[18] = f32::NAN; // NaN >= t is false at the root and at the f18 >= 5.16e-07 split.
    assert_eq!(image_type(&f, ""), "logo 2");
}

#[test]
fn palette_mode_tree_leaves() {
    let cases: &[(&[(usize, f64)], u8)] = &[
        (&[], 3),
        (&[(37, 40.0)], 2),
        (&[(51, 300.0)], 2),
        (&[(50, 2.0), (36, 3.0), (39, 0.4), (13, 1.0)], 13),
        (&[(50, 2.0), (36, 3.0), (39, 0.4)], 13),
        (&[(50, 2.6), (36, 3.0), (39, 0.4)], 4),
        (&[(50, 2.0), (36, 3.0), (39, 0.1)], 3),
        (&[(50, 2.0), (36, 2.0)], 2),
        (&[(50, 2.0), (51, 1000.0)], 2),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (36, 6.0), (3, 9.0), (44, 0.2)], 9),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (36, 6.0), (3, 9.0)], 8),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (36, 6.0), (16, 7.0), (42, 0.5)], 7),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (36, 6.0), (16, 7.0)], 6),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (36, 6.0)], 13),
        (&[(50, 3.0), (40, 0.5), (15, 8.0), (41, 0.2)], 4),
        (&[(50, 3.0), (40, 0.5), (15, 8.0)], 5),
        (&[(50, 3.0), (40, 0.5), (51, 2100.0), (0, 1000.0)], 3),
        (&[(50, 3.0), (40, 0.5), (51, 2100.0)], 2),
        (&[(50, 3.0), (40, 0.5), (36, 7.0)], 8),
        (&[(50, 3.0), (40, 0.5), (36, 7.0), (10, 2.0)], 13),
        (&[(50, 3.0), (40, 0.5), (13, 3.0), (36, 8.0)], 13),
        (&[(50, 4.0), (40, 0.5), (13, 3.0)], 5),
        (&[(50, 4.0), (40, 0.5), (13, 3.0), (41, 0.2)], 13),
        (&[(50, 3.0), (40, 0.5), (13, 3.0), (51, 4000.0)], 2),
        (&[(50, 3.0), (40, 0.1), (39, 0.5), (15, 7.0)], 4),
        (&[(50, 3.0), (40, 0.1), (39, 0.5), (12, 3.0)], 13),
        (&[(50, 3.0), (40, 0.1), (39, 0.5), (36, 4.0)], 4),
        (&[(50, 3.0), (40, 0.1), (39, 0.35), (36, 4.0)], 3),
        (&[(50, 3.0), (40, 0.1)], 3),
    ];
    for (i, (pairs, want)) in cases.iter().enumerate() {
        let mut path = Vec::new();
        assert_eq!(palette_mode_traced(&f62(pairs), &mut path), *want, "case {i}: {pairs:?}");
        assert_eq!(path[0].feature, 50);
    }
}

#[test]
fn shadowing_tree_leaves() {
    let cases: &[(&[(usize, f64)], bool)] = &[
        (&[], false),
        (&[(14, 2.0)], true),
        (&[(14, 2.0), (20, 2.0)], false),
        (&[(14, 2.0), (5, 0.05), (22, 0.2)], true),
        (&[(14, 2.0), (5, 0.05)], false),
        (&[(23, 0.01), (22, 0.02)], true),
        (&[(23, 0.01)], false),
        (&[(23, 0.01), (39, 0.02)], true),
        (&[(23, 0.01), (5, 0.05), (22, 0.02)], false),
        (&[(23, 0.03), (22, 0.02)], false),
        (&[(18, 2.0)], false),
        (&[(18, 2.0), (20, 1.0)], true),
        (&[(18, 2.0), (20, 1.0), (1, 0.02)], false),
        (&[(18, 2.0), (20, 1.0), (19, 1.0), (41, 0.5)], false),
        (&[(18, 2.0), (20, 1.0), (19, 1.0), (0, 10.0)], true),
        (&[(18, 2.0), (20, 1.0), (19, 1.0), (0, 50.0)], false),
        (&[(18, 2.0), (20, 1.0), (19, 1.0), (21, 0.2), (11, 3.0)], true),
        (&[(18, 2.0), (20, 1.0), (19, 1.0), (21, 0.2), (11, 6.0)], false),
    ];
    for (i, (pairs, want)) in cases.iter().enumerate() {
        for ft in [-1, 0, 1, 2] {
            assert_eq!(is_probably_shadowing_segment(&f42(pairs), ft), *want, "case {i} ft {ft}");
        }
    }
}

#[test]
fn not_false_positive_tree_leaves() {
    let cases: &[(Sparse<f64>, i32, bool)] = &[
        (&[(37, 4.0)], -1, true),
        (&[(37, 4.0), (35, 1.0)], 0, false),
        (&[(28, 0.05)], 0, true),
        (&[(28, 0.05), (34, 1.0)], 2, false),
        (&[(28, 0.05), (0, 4.0)], 2, true),
        (&[(28, 0.05)], 1, false),
        (&[], -1, false),
        (&[], 0, false),
        (&[], 1, true),
        (&[], 2, true),
        (&[(4, 1.0)], -1, true),
        (&[(39, 0.01)], -1, true),
    ];
    for (i, (pairs, ft, want)) in cases.iter().enumerate() {
        assert_eq!(is_probably_not_false_positive(&f42(pairs), *ft), *want, "case {i}");
    }
}

#[test]
fn punctured_node_tree_leaves() {
    let cases: &[(&[(usize, f64)], bool)] = &[
        (&[], false),
        (&[(6, 0.4), (0, 0.5)], false),
        (&[(6, 0.5), (0, 0.1)], true),
        (&[(6, 0.4), (0, 0.01)], true),
        (&[(6, 0.4), (0, 0.1), (2, 0.001)], true),
        (&[(6, 0.4), (0, 0.1), (2, 0.1)], false),
        (&[(6, 2.0)], true),
        (&[(6, 1.0)], false),
        (&[(6, 1.0), (15, 1.0), (16, 0.2)], false),
        (&[(6, 1.5), (15, 1.0)], true),
        (&[(6, 1.0), (15, 1.0), (2, 0.5), (0, 0.5)], true),
        (&[(6, 1.0), (15, 1.0), (2, 0.5), (0, 0.5), (8, 1.0)], false),
        (&[(6, 1.0), (15, 1.0), (2, 0.1), (8, 1.0), (0, 1.0)], true),
        (&[(6, 1.0), (15, 1.0), (2, 0.5), (0, 0.1), (8, 1.0)], true),
    ];
    for (i, (pairs, want)) in cases.iter().enumerate() {
        assert_eq!(is_probably_punctured_node(&f21(pairs)), *want, "case {i}");
    }
}

// ---------------------------------------------------------------- mappings

#[test]
fn extension_codes_and_labels() {
    assert_eq!(file_type_code(".gif"), 0);
    assert_eq!(file_type_code("jpg"), 1);
    assert_eq!(file_type_code(".jpeg"), 1);
    assert_eq!(file_type_code("png"), 2);
    assert_eq!(file_type_code(".bmp"), -1);
    assert_eq!(file_type_code(".PNG"), -1, "extension matching is case-sensitive");
    assert_eq!(canonical_extension("tif"), ".tiff");
    assert_eq!(canonical_extension(".jpg"), ".jpeg");
    assert_eq!(parse_type_label("photo 1"), Some((ImageCategory::Photograph, Quality::Medium)));
    assert_eq!(parse_type_label("logo_aa 0"), Some((ImageCategory::ArtworkBlended, Quality::Low)));
    assert_eq!(parse_type_label("logo 2"), Some((ImageCategory::ArtworkCrisp, Quality::High)));
    assert_eq!(parse_type_label("bogus 1"), None);
    let c = classification("logo 2", 13);
    assert!(!c.anti_aliased && c.is_flexible() && c.num_colors() == 12);
    let c = classification("logo_aa 1", 4);
    assert!(c.anti_aliased && !c.is_flexible() && c.num_colors() == 4);
}

// ---------------------------------------------------------------- features

#[test]
fn flat_two_colour_logo_features() {
    let img = two_colour_logo(40, 40);
    let t = trial(&img);
    let fi = image_features(&img, &t, &classify_params()).unwrap();
    let f = fi.f;
    assert_eq!(f[9], 1600.0);
    assert_eq!(f[10], 2.0, "two segments");
    assert_eq!(f[13], 2.0, "two distinct colours");
    assert!(f[6] < 1e-6 && f[7] < 1e-6 && f[8] < 1e-6, "no residual vs segment means: {f:?}");
    assert!(f[0] < 0.5, "gradient energy only on the seam: {}", f[0]);
    assert!((f[4] - 1.0).abs() < 1e-6, "a hard step is the whole profile: {}", f[4]);
    assert_eq!(f[2], 0.0);
    assert_eq!(fi.num_peaks, 2);
    assert_eq!(f[17], 0.0, "all mass on the two peak bins");
}

#[test]
fn noisy_gradient_features_are_photo_like() {
    let logo = two_colour_logo(64, 64);
    let fl = image_features(&logo, &trial(&logo), &classify_params()).unwrap().f;
    let img = noisy_gradient(64, 64);
    let t = trial(&img);
    let f = image_features(&img, &t, &classify_params()).unwrap().f;
    assert!(f[0] > 0.1, "gradient RMS {}", f[0]);
    // (f1 is not compared: the blurred red/blue seam has more Laplacian energy than blurred noise.)
    assert!(f[6] > 1e-3 && f[6] > 1e3 * fl[6].max(1e-9), "residual vs trial segments {} (logo {})", f[6], fl[6]);
    assert!(f[13] > 1000.0);
    assert!(f[10] > 2.0);
    assert!(f[18] > fl[18]);
}

#[test]
fn edge_profile_of_ramps() {
    // Two-pixel ramp: steps split over d2 and d3 → strong at the first of them, profile 1/2, 1/2.
    let mut img = RgbaImage::new(12, 12);
    for y in 0..12 {
        for x in 0..12 {
            let v = match x {
                0..=5 => 0,
                6 => 128,
                _ => 255,
            };
            img.set(x, y, [v, v, v, 255]);
        }
    }
    let p = edge_profile(&img);
    assert!(p[2] > 0.4 && p[2] < 0.6 && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{p:?}");
}

#[test]
fn histogram_zeroing_and_peaks() {
    let mut h = ColorHistogram::new(16);
    h.add([8, 8, 8, 255], 5.0);
    h.add([24, 8, 8, 255], 3.0);
    h.add([200, 200, 200, 255], 4.0);
    let peaks = h.find_peaks(true);
    assert_eq!(peaks.len(), 2);
    assert_eq!(peaks[0], Peak { color: [8, 8, 8, 248], weight: 5.0 });
    let mut n = h.clone();
    n.zero_out([8, 8, 8, 255], false);
    assert_eq!(n.total(), 7.0);
    n.zero_out([8, 8, 8, 255], true);
    assert_eq!(n.total(), 4.0);
}

#[test]
fn palette_feature_ranks_and_normalisation() {
    let mut results = Vec::new();
    for k in 2..=12usize {
        let d = 3.0 - 0.2 * k as f64; // distortion falls with k
        let s = d + (k as f64 - 2.0) * 0.15;
        let palette = Palette { colors: vec![Color4::default(); k] };
        results.push(PaletteResult {
            k,
            candidate: PaletteCandidate { palette, distortion: d, score: s },
            color_cost: s - d,
            sum_sq_error: 0.0,
            weights: (0..k).map(|i| 10.0 + i as f64).collect(),
            iterations: 1,
        });
    }
    let a = PaletteAnalysis { results, peaks: vec![Peak { color: [0; 4], weight: 7.0 }, Peak { color: [9; 4], weight: 3.0 }], num_distinct_colors: 99, num_pixels: 1000 };
    let f = palette_features(&a).unwrap();
    assert_eq!((f[0], f[1]), (99.0, 1000.0));
    assert_eq!(&f[6..10], &[12.0, 11.0, 10.0, 9.0], "lowest distortions at high k");
    assert_eq!(&f[2..6], &[12.0, 11.0, 10.0, 9.0], "score slope -0.05 per k");
    assert_eq!(f[25 + 10], 0.0, "k = 12 has distortion rank 0");
    assert_eq!(f[25], 10.0, "k = 2 has distortion rank 10");
    assert!((f[49] - 0.6).abs() < 1e-12 && (f[50] - 2.6).abs() < 1e-12);
    assert!((f[38] - 1.0).abs() < 1e-12 && f[48].abs() < 1e-12);
    assert_eq!((f[36], f[37]), (2.0, 3.0));
    assert_eq!(f[51], 10.0);
    assert!(palette_features(&PaletteAnalysis { results: vec![], ..a }).is_err());
}

#[test]
fn contract_classify_and_full_run_agree_on_synthetic_logo() {
    let img = two_colour_logo(48, 48);
    let t = trial(&img);
    let cands = crate::palette::find_palettes(&img, &classify_params(), 1, &NoProgress).unwrap();
    let c = classify(&img, &t, &cands, 2).unwrap();
    let r = classify_image_detailed(&img, "png", 1, &NoProgress).unwrap();
    assert_eq!(c.category, r.classification.category);
    assert_eq!(c.quality, r.classification.quality);
    assert_eq!(r.num_segments, 2);
    assert_eq!(r.classification.anti_aliased, r.classification.category != ImageCategory::ArtworkCrisp);
    assert!(classify(&img, &t, &cands[..3], 2).is_err());
}

#[test]
fn classify_image_cancels() {
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, _: f32) -> bool {
            false
        }
    }
    assert!(matches!(classify_image(&two_colour_logo(8, 8), "png", 0, &Cancel), Err(Error::Cancelled)));
}

// ---------------------------------------------------------------- goldens

fn fixture_report(name: &str) -> ClassificationReport {
    fixture_report_with(name, PaletteEdges::default())
}

fn fixture_report_with(name: &str, edges: PaletteEdges) -> ClassificationReport {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name);
    let raw = crate::io::load_image(&path).unwrap();
    // Keep transparency (spec: Transparency): no flatten, premultiplied working image.
    let working = crate::preprocess::run(&raw, &classify_params(), None, &NoProgress).unwrap().working;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let r = classify_image_with(&working, ext, 0, edges, &NoProgress).unwrap();
    println!("== {name} ({edges:?}): label {:?} -> {:?}, palette code {}, segments {}", r.image_label, r.classification, r.classification.palette_mode_code, r.num_segments);
    println!("   f20 = {:?}", r.image_features.f);
    let path_str = |p: &[Split]| {
        p.iter().map(|s| format!("f{}{}{}", if s.feature == EXT_FEATURE { 99 } else { s.feature }, if s.ge { ">=" } else { "<" }, s.threshold)).collect::<Vec<_>>().join(" ")
    };
    println!("   image path: {}", path_str(&r.image_path));
    let pf = &r.palette_features;
    println!("   f62 = {:?}", pf.iter().enumerate().map(|(i, v)| format!("{i}:{v:.4}")).collect::<Vec<_>>().join(" "));
    println!("   palette path: {}", path_str(&r.palette_path));
    r
}

#[test]
fn golden_sailboat() {
    let r = fixture_report("sailboat.png");
    assert_eq!(r.classification.category, ImageCategory::ArtworkBlended);
    assert!(r.classification.anti_aliased);
}

// With the default full-resolution edge buffer sailboat gets 6 colours; with a fresh
// downsampled edge image it gets 5 (the SVG's four fills plus the transparent background).

#[test]
fn golden_sailboat_fresh_edges_gives_5_colours() {
    assert_eq!(fixture_report_with("sailboat.png", PaletteEdges::Fresh).classification.palette_mode_code, 5);
}

#[test]
fn golden_dial() {
    let r = fixture_report("dial.png");
    assert_eq!(r.classification.category, ImageCategory::ArtworkBlended);
    assert_eq!(r.classification.palette_mode_code, 13, "unlimited colours");
}

// The noisy, gradient-filled landscape is a photograph; the hatched drawing is blended artwork.
// Both get the flexible palette (13).
#[test]
fn golden_landscape_and_mug_category() {
    for (name, category) in [("landscape.png", ImageCategory::Photograph), ("mug_small.png", ImageCategory::ArtworkBlended)] {
        let r = fixture_report(name);
        assert_eq!(r.classification.category, category, "{name}");
        assert_eq!(r.classification.palette_mode_code, 13, "{name}");
    }
}

