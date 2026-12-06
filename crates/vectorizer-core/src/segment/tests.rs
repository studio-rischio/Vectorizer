//! Tests for the pixel segmenter.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::pixel::{self, MergeConnectedness, lambda_factor, lambda_schedule, merge_metric};
use super::*;
use crate::NoProgress;
use crate::params::OptimizerSettings;
use crate::types::{Color4, Rgba8};

/// Parameters of the artwork_crisp_high preset.
fn logo_high() -> EngineParams {
    let phase = |restart: i32, min_iter: i32, max_iter: i32| OptimizerSettings {
        cg_line_search_type: 0,
        cg_iter_for_restart: restart,
        cg_min_iter: min_iter,
        cg_max_iter: max_iter,
        cg_knock_out_count_down: 10,
        cg_use_eps_from_step: true,
        cg_quad_line_srch_max_iter: 1,
        cg_min_eps: 1e-6,
        cg_max_eps: 0.01,
        cg_step_fraction: 0.1,
        cg_rel_tol: 1e-5,
        cg_abs_tol: 1e-5,
        cg_quad_line_srch_rel_tol: 0.001,
        cg_max_step_size: 0.3,
        cg_num_blind_steps: 50,
        cg_num_seeing_steps: 2,
        cg_blind_blend_latest: 0.5,
    };
    EngineParams {
        is_anti_aliased: false,
        image_type_code: 2,
        filter_type: 1,
        reduce_noise_order: 0,
        cost_per_color: 0.15,
        use_16_hist_bins: true,
        use_26_connected_peaks: true,
        edge_weight_scale: 42.0,
        edge_weight_floor: 0.0032,
        max_iterations: 50,
        lambda_pre: 0.0001,
        lambda_initial: 0.0001,
        lambda_final: 0.1,
        min_num_pixels: 3,
        num_iter_btwn_renum: 1,
        rise_fraction: 0.4,
        size_penalty_weight: 0.0,
        size_penalty_power: 1.0,
        use_over_seg_diag_extr: true,
        sub_lambda_f: 0.1,
        sub_beach_lambda_f: 1e-5,
        sub_color_cluster_margin: 0.1,
        sub_use_connected_24_iteration: false,
        super_lambda_f: 0.01,
        super_use_connected_24_iteration: false,
        sub_self_weight_eps: 0.1,
        sub_self_weight_penalty_low: 0.01,
        sub_self_weight_penalty_high: 1.0,
        super_self_weight_eps: 0.1,
        super_self_weight_penalty_low: 0.01,
        super_self_weight_penalty_high: 1.0,
        affinity_cost_scale: 0.0001,
        measurement_types: [0, 0, 0],
        optimizer_type: [0, 0, 0],
        prior_types: [3, 3, 3],
        prior_strengths: [10.0, 10.0, 20.0],
        length_penalty_weights: [5.0, 0.5, 0.1],
        do_puncture_corners: [false, true, false],
        is_enabled: [true, true, true],
        length_barrier_weight: 0.1,
        air_pressure_weight: 5.0,
        perturbation_range: 0.01,
        puncture_flatness_thresh: 0.2,
        puncture_corner_thresh: 1.2,
        anti_inv_pot_meas_scale: 1.5,
        anti_inv_pot_prior_scale: 1.5,
        phases: [phase(10, 10, 30), phase(100, 50, 200), phase(100, 20, 500)],
        bezier_max_iterations: 20,
        stat_thresh_initial: 1e-8,
        stat_thresh_final: 0.5,
    }
}

/// photo_low's segmenter values on top of the artwork preset (only the segmenter reads them).
fn photo_low_segmenter() -> EngineParams {
    EngineParams {
        max_iterations: 100,
        lambda_pre: 0.001,
        lambda_initial: 0.001,
        lambda_final: 10.0,
        min_num_pixels: 2,
        use_over_seg_diag_extr: false,
        ..logo_high()
    }
}

const CRISP: SegmentConfig =
    SegmentConfig { anti_aliased: false, fixed_palette: false, aa_rejection: false, cluster_colors: false, for_classification: false };
const FIXED: SegmentConfig = SegmentConfig { fixed_palette: true, ..CRISP };

fn noisy(w: u32, h: u32, seed: u64, amp: i32, f: impl Fn(u32, u32) -> Rgba8) -> RgbaImage {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let base = f(x, y);
            let mut p = base;
            for c in 0..3 {
                p[c] = (i32::from(base[c]) + rng.random_range(-amp..=amp)).clamp(0, 255) as u8;
            }
            img.set(x, y, p);
        }
    }
    img
}

/// Every label in range, every segment 4-connected and non-empty, stats consistent.
fn check_invariants(s: &Segmentation) {
    let n = s.segments.len();
    let w = s.labels.width as usize;
    let mut counts = vec![0u32; n];
    for &l in &s.labels.labels {
        assert!(l >= 0 && (l as usize) < n, "label {l} out of range 0..{n}");
        counts[l as usize] += 1;
    }
    for (id, seg) in s.segments.iter().enumerate() {
        assert_eq!(seg.num_pixels, counts[id], "segment {id} count");
        assert!(seg.num_pixels > 0, "segment {id} empty");
    }
    // Connected components == segments.
    let mut map = pixel_map::PixelMap::new(w, s.labels.height as usize);
    map.labels = s.labels.labels.clone();
    let mut st = Vec::new();
    let mut comps = 0;
    for k in 0..map.len() {
        if map.labels[k] >= 0 {
            let l = map.labels[k];
            map.flood_fill(l, -1 - comps, k, &mut st);
            comps += 1;
        }
    }
    assert_eq!(comps as usize, n, "segments must be 4-connected components");
}

#[test]
fn lambda_schedule_matches_closed_form() {
    for (li, lf, n, rise) in [(1e-4f32, 0.1f32, 50, 0.4f32), (1e-3, 10.0, 100, 0.4), (1e-4, 0.05, 50, 0.4)] {
        let f = lambda_factor(li, lf, n, rise);
        let expected_f = ((lf / li).ln() / (n as f32 * rise)).exp();
        assert_eq!(f, expected_f);
        let sched = lambda_schedule(li, lf, n, rise);
        assert_eq!(sched.len(), n as usize);
        assert_eq!(sched[0], li);
        let r = f64::from(n as f32 * rise);
        for (t, &l) in sched.iter().enumerate() {
            let t = t as f64;
            // λ_t = λ_i (λ_f/λ_i)^{t/r} during the rise, λ_f afterwards.
            let want = if t < r { f64::from(li) * (f64::from(lf) / f64::from(li)).powf(t / r) } else { f64::from(lf) };
            assert!((f64::from(l) - want).abs() <= 1e-4 * want, "t={t}: {l} vs {want}");
            assert!(l <= lf);
            if t >= r.ceil() + 1.0 {
                assert_eq!(l, lf, "plateau must be exact float equality at t={t}");
            }
        }
        // Monotone non-decreasing.
        assert!(sched.windows(2).all(|p| p[0] <= p[1]));
    }
    // Degenerate: no rise → straight to λ_final after the first step.
    let s = lambda_schedule(1e-4, 0.1, 3, 0.0);
    assert_eq!(s, vec![1e-4, 0.1, 0.1]);
}

#[test]
fn merge_metric_equals_ward_sum_form() {
    let sa = [10.0 * 200.0, 10.0 * 30.0, 10.0 * 40.0, 10.0 * 255.0];
    let sb = [3.0 * 180.0, 3.0 * 60.0, 3.0 * 10.0, 3.0 * 255.0];
    let (na, nb) = (10.0f64, 3.0f64);
    let norm2 = |v: [f64; 4]| v.iter().map(|x| (x / 255.0).powi(2)).sum::<f64>();
    let sum = [sa[0] + sb[0], sa[1] + sb[1], sa[2] + sb[2], sa[3] + sb[3]];
    let ward = norm2(sa) / na + norm2(sb) / nb - norm2(sum) / (na + nb);
    let m = merge_metric(10, &sa, 3, &sb, 0.0, 1.0);
    assert!((m - ward).abs() < 1e-12, "{m} vs {ward}");
    let pen = merge_metric(10, &sa, 3, &sb, 0.5, 2.0);
    let want = ward - 0.5 * (1.0 / 100.0 + 1.0 / 9.0 - 1.0 / 169.0);
    assert!((pen - want).abs() < 1e-12);
}

#[test]
fn two_flat_regions_with_noise_give_two_segments() {
    for params in [logo_high(), photo_low_segmenter()] {
        let img = noisy(48, 40, 7, 6, |x, _| if x < 20 { [200, 40, 40, 255] } else { [30, 60, 190, 255] });
        let s = run(&img, None, &params, &CRISP, &NoProgress).unwrap();
        check_invariants(&s);
        assert_eq!(s.segments.len(), 2, "diag_extr={}", params.use_over_seg_diag_extr);
        for y in 0..40 {
            for x in 0..48 {
                let want = if x < 20 { s.labels.get(0, 0) } else { s.labels.get(47, 0) };
                assert_eq!(s.labels.get(x, y), want, "pixel ({x},{y})");
            }
        }
        assert_ne!(s.labels.get(0, 0), s.labels.get(47, 0));
        // Palette filled, segments carry their entry, colours close to the flat bases.
        assert_eq!(s.palette.len(), 2);
        let left = s.segment_color(s.labels.get(0, 0) as usize);
        assert!(left.iter().zip([200u8, 40, 40, 255]).all(|(&a, b)| a.abs_diff(b) <= 2), "{left:?}");
        for seg in &s.segments {
            assert!(seg.palette_index >= 0);
            assert!((seg.mean_color().a - 1.0).abs() < 1e-6);
        }
    }
}

#[test]
fn speckles_below_min_num_pixels_are_absorbed() {
    // Flat background with isolated 1- and 2-pixel specks of a far colour, plus one 3×3 blob.
    let specks = [(5u32, 5u32), (20, 7), (21, 7), (12, 25), (30, 30)];
    let img = RgbaImage {
        width: 40,
        height: 36,
        pixels: (0..36u32)
            .flat_map(|y| (0..40u32).map(move |x| (x, y)))
            .map(|(x, y)| {
                if specks.contains(&(x, y)) || ((25..28).contains(&x) && (10..13).contains(&y)) {
                    [0, 0, 0, 255]
                } else {
                    [250, 250, 250, 255]
                }
            })
            .collect(),
    };
    for (cfg, palette) in [(CRISP, None), (FIXED, Some(Palette { colors: vec![Color4::new(1.0, 1.0, 1.0, 1.0), Color4::new(0.0, 0.0, 0.0, 1.0)] }))] {
        let s = run(&img, palette.as_ref(), &logo_high(), &cfg, &NoProgress).unwrap();
        check_invariants(&s);
        assert_eq!(s.segments.len(), 2, "fixed={}", cfg.fixed_palette);
        let bg = s.labels.get(0, 0);
        for &(x, y) in &specks {
            assert_eq!(s.labels.get(x, y), bg, "speck at ({x},{y}) not absorbed");
        }
        assert_ne!(s.labels.get(26, 11), bg, "3×3 blob (9 px ≥ min_num_pixels) must survive");
    }
}

#[test]
fn fixed_palette_labels_exactly() {
    let pal = Palette {
        colors: vec![Color4::from_rgba8([255, 255, 255, 255]), Color4::from_rgba8([220, 30, 30, 255]), Color4::from_rgba8([20, 20, 120, 255])],
    };
    // Background, a red rectangle, and a blue disc touching nothing else; noisy pixels.
    let f = |x: u32, y: u32| -> Rgba8 {
        let (dx, dy) = (x as i32 - 40, y as i32 - 20);
        if dx * dx + dy * dy < 100 {
            [20, 20, 120, 255]
        } else if (5..20).contains(&x) && (8..30).contains(&y) {
            [220, 30, 30, 255]
        } else {
            [255, 255, 255, 255]
        }
    };
    let img = noisy(56, 40, 3, 10, f);
    let s = run(&img, Some(&pal), &logo_high(), &FIXED, &NoProgress).unwrap();
    check_invariants(&s);
    assert_eq!(s.segments.len(), 3);
    assert_eq!(s.palette, pal);
    for y in 0..40 {
        for x in 0..56 {
            let want = pal.nearest(Color4::from_rgba8(f(x, y))).unwrap() as i32;
            let l = s.labels.get(x, y) as usize;
            assert_eq!(s.segments[l].palette_index, want, "pixel ({x},{y})");
            assert_eq!(s.segment_color(l), pal.colors[want as usize].to_rgba8());
        }
    }
    let regions = s.build_regions_input();
    assert_eq!(regions.len(), 3);
    assert_eq!(regions.iter().map(|r| r.num_pixels).sum::<u32>(), 56 * 40);
    // Missing palette is an error, not a panic.
    assert!(run(&img, None, &logo_high(), &FIXED, &NoProgress).is_err());
}

#[test]
fn diagonal_extrusion_connects_a_one_pixel_diagonal_line() {
    // A 1-px dark diagonal on white: 8-connected only. After the fixed-palette path (which runs
    // the extrusion) the line must be a single 4-connected segment.
    let n = 12u32;
    let img = RgbaImage {
        width: n,
        height: n,
        pixels: (0..n * n).map(|k| if k % n == k / n { [0, 0, 0, 255] } else { [255, 255, 255, 255] }).collect(),
    };
    let pal = Palette { colors: vec![Color4::new(1.0, 1.0, 1.0, 1.0), Color4::new(0.0, 0.0, 0.0, 1.0)] };
    let params = EngineParams { min_num_pixels: 0, ..logo_high() };
    let s = run(&img, Some(&pal), &params, &FIXED, &NoProgress).unwrap();
    check_invariants(&s);
    let dark: Vec<_> = s.segments.iter().filter(|g| g.palette_index == 1).collect();
    assert_eq!(dark.len(), 1, "line must be one segment");
    assert!(dark[0].num_pixels > n, "extrusion adds off-diagonal pixels");
    // Without extrusion the diagonal would be n separate 1-pixel components.
}

#[test]
fn quadtree_and_renumber_on_flat_image() {
    let img = RgbaImage::filled(37, 21, [10, 20, 30, 255]);
    let mut seg = PixelSegmentation::new(&img.pixels, 37, 21);
    let mut ps = PixelSegmenter::new(&logo_high());
    ps.initialize(&mut seg);
    ps.pre_segmentation(&mut seg, &NoProgress).unwrap();
    assert!(seg.map.labels.iter().all(|&l| l >= (37 * 21)), "quadtree ids start at w*h");
    seg.update_statistics();
    // Each 16×16 tile gets its own id, and renumber only joins equal labels: 3×2 tiles.
    assert_eq!(seg.map.max_id(), 5);
    assert_eq!(seg.segments[0].num_pixels, 256);
    assert_eq!(seg.segments.iter().map(|g| g.num_pixels).sum::<i32>(), 37 * 21);
    assert_eq!(seg.segments[0].mean_rounded(), [10, 20, 30, 255]);
    // The merge loop then fuses the identical tiles at the first λ.
    ps.merge_and_swap_loop(&mut seg, MergeConnectedness::Connected4);
    seg.update_statistics();
    assert_eq!(seg.map.max_id(), 0);
}

#[test]
fn quadtree_splits_high_variance_blocks_to_pixels() {
    // Checkerboard: every 2×2 block has high variance, so all pixels become singletons
    // (4-connected components of a checkerboard are single pixels anyway).
    let img = RgbaImage {
        width: 16,
        height: 16,
        pixels: (0..256u32).map(|k| if (k % 16 + k / 16) % 2 == 0 { [0, 0, 0, 255] } else { [255, 255, 255, 255] }).collect(),
    };
    let mut seg = PixelSegmentation::new(&img.pixels, 16, 16);
    let mut ps = PixelSegmenter::new(&logo_high());
    ps.initialize(&mut seg);
    ps.pre_segmentation(&mut seg, &NoProgress).unwrap();
    let mut ids = seg.map.labels.clone();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 256);
}

#[test]
fn consider_merge_and_swap_moves_a_misassigned_pixel() {
    // Segment a = {k0 (dark), k1 (white)}, b = {k2..} white: k1 should swap into b.
    let px: Vec<Rgba8> = vec![[0, 0, 0, 255], [0, 0, 0, 255], [0, 0, 0, 255], [255, 255, 255, 255], [255, 255, 255, 255], [255, 255, 255, 255]];
    let mut seg = PixelSegmentation::new(&px, 6, 1);
    seg.map.labels = vec![0, 0, 0, 0, 1, 1];
    seg.update_statistics();
    let mut ps = PixelSegmenter::new(&logo_high());
    ps.initialize(&mut seg);
    seg.map.labels = vec![0, 0, 0, 0, 1, 1];
    seg.update_statistics();
    // k1 = 3 (white, in a), k2 = 4 (white, in b).
    let r = ps.consider_merge_and_swap(&mut seg, 3, 4, 0, 1);
    assert_eq!(r, pixel::MergeSwap::SwappedFirst);
    assert_eq!(seg.segments[0].num_pixels, 3);
    assert_eq!(seg.segments[1].num_pixels, 3);
    assert_eq!(seg.segments[1].sum[0], 3.0 * 255.0);
    // Now identical colours with λ > 0 merge.
    let r = ps.consider_merge_and_swap(&mut seg, 4, 5, 1, 1);
    assert_eq!(r, pixel::MergeSwap::Merged);
    let _ = MergeConnectedness::Connected4;
}

#[test]
fn min_size_pass_merges_into_first_scanned_neighbour() {
    let px = vec![[0u8, 0, 0, 255]; 5];
    let mut seg = PixelSegmentation::new(&px, 5, 1);
    seg.map.labels = vec![0, 0, 1, 2, 2];
    seg.update_statistics();
    let mut ps = PixelSegmenter::new(&EngineParams { min_num_pixels: 2, ..logo_high() });
    ps.min_num_pixels = 2;
    ps.merge_and_swap_loop(&mut seg, MergeConnectedness::MinNumPixels);
    seg.update_statistics();
    // The 1-pixel segment joins the segment scanned first (its W neighbour, via E of k=1);
    // the 2-pixel segment is not below the minimum and stays.
    assert_eq!(seg.map.max_id(), 1);
    assert_eq!(seg.segments[0].num_pixels, 3);
    assert_eq!(seg.segments[1].num_pixels, 2);
}

#[test]
fn deterministic_and_cancellable() {
    let img = noisy(40, 30, 11, 20, |x, y| if (x / 10 + y / 10) % 2 == 0 { [240, 200, 10, 255] } else { [10, 90, 30, 255] });
    let a = run(&img, None, &logo_high(), &CRISP, &NoProgress).unwrap();
    let b = run(&img, None, &logo_high(), &CRISP, &NoProgress).unwrap();
    assert_eq!(a, b);
    check_invariants(&a);
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, f: f32) -> bool {
            f < 0.5
        }
    }
    assert!(matches!(run(&img, None, &logo_high(), &CRISP, &Cancel), Err(Error::Cancelled)));
}

#[test]
fn affinity_loop_relaxes_isolated_label() {
    // Unused by the pipeline; check it behaves as a Potts relaxation.
    let px = vec![[255u8, 255, 255, 255]; 9];
    let mut seg = PixelSegmentation::new(&px, 3, 3);
    seg.palette = Palette { colors: vec![Color4::new(1.0, 1.0, 1.0, 1.0), Color4::new(0.9, 0.9, 0.9, 1.0)] };
    seg.map.labels = vec![0, 0, 0, 0, 1, 0, 0, 0, 0];
    let ps = PixelSegmenter { max_iterations: 2, ..PixelSegmenter::new(&logo_high()) };
    ps.affinity_loop(&mut seg);
    assert!(seg.map.labels.iter().all(|&l| l == 0));
}

// ------------------------------------------------------------------ golden

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name)
}

/// Alpha flattening for the tests: composite over white, alpha → 255.
fn load_flattened(name: &str) -> RgbaImage {
    let im = image::open(fixture(name)).expect("fixture").to_rgba8();
    let (w, h) = im.dimensions();
    let pixels = im
        .pixels()
        .map(|p| {
            let a = u32::from(p[3]);
            let f = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
            [f(p[0]), f(p[1]), f(p[2]), 255]
        })
        .collect();
    RgbaImage { width: w, height: h, pixels }
}

/// The four `fill="#rrggbb"` colours of sailboat_4colors.svg, in group order.
fn sailboat_palette() -> Palette {
    let svg = std::fs::read_to_string(fixture("sailboat_4colors.svg")).unwrap();
    let mut colors: Vec<Color4> = Vec::new();
    for part in svg.split("fill=\"#").skip(1) {
        let hex = &part[..6];
        let v = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
        let c = Color4::from_rgba8([v(0), v(2), v(4), 255]);
        if !colors.contains(&c) {
            colors.push(c);
        }
    }
    assert_eq!(colors.len(), 4);
    Palette { colors }
}

/// Segments as the reference SVG counts them: one `<path>` per region (holes are extra
/// subpaths of the enclosing region's path, not paths of their own), and the transparent
/// background is not exported. Returns (non-background segments, those with ≥ `min_px` pixels).
fn svg_comparable_counts(s: &Segmentation, transparent: &[bool], min_px: u32) -> (usize, usize, Vec<usize>) {
    let mut bg = vec![false; s.segments.len()];
    for (k, &l) in s.labels.labels.iter().enumerate() {
        if transparent[k] {
            bg[l as usize] = true;
        }
    }
    let mut per_colour = vec![0usize; s.palette.len()];
    let fg: Vec<_> = s.segments.iter().enumerate().filter(|(i, _)| !bg[*i]).map(|(_, g)| g).collect();
    for g in fg.iter().filter(|g| g.num_pixels >= min_px) {
        per_colour[g.palette_index as usize] += 1;
    }
    (fg.len(), fg.iter().filter(|g| g.num_pixels >= min_px).count(), per_colour)
}

/// Visible-region threshold for the golden comparison: the crisp paths keep
/// anti-aliasing slivers of 3..~60 px that the sub-pixel path removes.
const GOLDEN_MIN_PX: u32 = 100;

#[test]
fn golden_sailboat_fixed_palette_segment_count() {
    let img = load_flattened("sailboat.png");
    let transparent: Vec<bool> = image::open(fixture("sailboat.png")).unwrap().to_rgba8().pixels().map(|p| p[3] == 0).collect();
    let pal = sailboat_palette();
    let t = std::time::Instant::now();
    let s = run(&img, Some(&pal), &logo_high(), &FIXED, &NoProgress).unwrap();
    let dt = t.elapsed();
    check_invariants(&s);
    let svg = std::fs::read_to_string(fixture("sailboat_4colors.svg")).unwrap();
    let paths = svg.matches("<path").count();
    assert_eq!(paths, 14);
    let (fg, visible, per_colour) = svg_comparable_counts(&s, &transparent, GOLDEN_MIN_PX);
    eprintln!(
        "sailboat fixed-palette: {} segments total, {fg} non-background, {visible} non-background with >= {GOLDEN_MIN_PX} px \
         (per palette colour {per_colour:?}); SVG: {paths} paths; {dt:?}",
        s.segments.len()
    );
    let lo = (paths as f64 * 0.85).floor() as usize;
    let hi = (paths as f64 * 1.15).ceil() as usize;
    assert!((lo..=hi).contains(&visible), "{visible} visible regions vs {paths} paths (±15 %)");
}

#[test]
fn golden_sailboat_flexible_palette_runs() {
    let img = load_flattened("sailboat.png");
    let t = std::time::Instant::now();
    let s = run(&img, None, &logo_high(), &CRISP, &NoProgress).unwrap();
    let dt = t.elapsed();
    check_invariants(&s);
    let transparent: Vec<bool> = image::open(fixture("sailboat.png")).unwrap().to_rgba8().pixels().map(|p| p[3] == 0).collect();
    let (fg, visible, _) = svg_comparable_counts(&s, &transparent, GOLDEN_MIN_PX);
    eprintln!(
        "sailboat flexible (artwork_crisp_high): {} segments, {} palette colours, {fg} non-background, {visible} with >= {GOLDEN_MIN_PX} px; {dt:?}",
        s.segments.len(),
        s.palette.len()
    );
    assert!((12..=16).contains(&visible), "{visible} visible regions vs 14 paths");
}
