//! Tests for the palette finder.

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::histogram::ColorHistogram;
use super::samples::{ColorTable, edge_image};
use super::*;
use crate::NoProgress;
use crate::params::{EngineParams, OptimizerSettings};

/// Classify-preset values for the fields the palette finder reads; the rest are placeholders.
fn classify_params() -> EngineParams {
    let phase = OptimizerSettings {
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
    };
    EngineParams {
        is_anti_aliased: false,
        image_type_code: 9,
        filter_type: 1,
        reduce_noise_order: 0,
        cost_per_color: 0.15,
        use_16_hist_bins: true,
        use_26_connected_peaks: true,
        edge_weight_scale: 42.0,
        edge_weight_floor: 0.0032,
        max_iterations: 5,
        lambda_pre: 1e-5,
        lambda_initial: 1e-4,
        lambda_final: 0.1,
        min_num_pixels: 0,
        num_iter_btwn_renum: 1,
        rise_fraction: 0.4,
        size_penalty_weight: 0.0,
        size_penalty_power: 1.0,
        use_over_seg_diag_extr: false,
        sub_lambda_f: 0.1,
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
        phases: [phase.clone(), phase.clone(), phase],
        bezier_max_iterations: 0,
        stat_thresh_initial: 0.0,
        stat_thresh_final: 0.0,
    }
}

/// Standard normal via Box–Muller.
fn gauss(rng: &mut Xoshiro256PlusPlus) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Vertical stripes of the given colours, each pixel perturbed by N(0, sigma²) per RGB channel.
fn noisy_stripes(colors: &[[u8; 3]], w: u32, h: u32, sigma: f64, seed: u64) -> RgbaImage {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut img = RgbaImage::new(w, h);
    let n = colors.len() as u32;
    for y in 0..h {
        for x in 0..w {
            let c = colors[(x * n / w) as usize];
            let mut p = [0u8, 0, 0, 255];
            for ch in 0..3 {
                p[ch] = (c[ch] as f64 + sigma * gauss(&mut rng)).round().clamp(0.0, 255.0) as u8;
            }
            img.set(x, y, p);
        }
    }
    img
}

fn max_channel_delta(a: Rgba8, b: [u8; 3]) -> u8 {
    (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap()
}

/// Every true colour has a palette colour within `tol` 8-bit units per channel; returns deltas.
fn match_colors(palette: &Palette, truth: &[[u8; 3]]) -> Vec<(([u8; 3], Rgba8), u8)> {
    truth
        .iter()
        .map(|t| {
            palette
                .colors
                .iter()
                .map(|c| {
                    let q = c.to_rgba8();
                    ((*t, q), max_channel_delta(q, *t))
                })
                .min_by_key(|(_, d)| *d)
                .unwrap()
        })
        .collect()
}

fn check_synthetic(truth: &[[u8; 3]], seed: u64) {
    let img = noisy_stripes(truth, 120, 90, 4.0, seed);
    let params = classify_params();
    let cands = find_palettes(&img, &params, 7, &NoProgress).unwrap();
    assert_eq!(cands.len(), 11);
    for (i, c) in cands.iter().enumerate() {
        assert_eq!(c.palette.len(), i + 2);
        assert!(c.distortion.is_finite() && c.score.is_finite());
    }
    let k = truth.len();
    let cand = &cands[k - 2];
    for ((t, got), d) in match_colors(&cand.palette, truth) {
        assert!(d <= 3, "k={k}: colour {t:?} recovered as {got:?} (Δ={d})");
    }
    // "At the right k": the lowest score is attained at the true number of colours.
    let best = cands.iter().enumerate().min_by(|a, b| a.1.score.total_cmp(&b.1.score)).unwrap().0 + 2;
    assert_eq!(best, k, "scores: {:?}", cands.iter().map(|c| c.score).collect::<Vec<_>>());
}

#[test]
fn palette_synthetic_two_colors() {
    check_synthetic(&[[20, 30, 200], [240, 220, 30]], 1);
}

#[test]
fn palette_synthetic_three_colors() {
    check_synthetic(&[[200, 30, 40], [30, 180, 60], [250, 250, 250]], 2);
}

#[test]
fn palette_synthetic_five_colors() {
    check_synthetic(&[[10, 10, 10], [230, 40, 40], [40, 200, 70], [50, 70, 220], [245, 240, 230]], 3);
}

#[test]
fn palette_synthetic_anti_aliased_mode() {
    // AA mode exercises the edge-weighted histogram/means and the boundary blend cost.
    let truth = [[20, 30, 200], [240, 220, 30], [250, 250, 250]];
    let img = noisy_stripes(&truth, 120, 90, 2.0, 4);
    let mut params = classify_params();
    params.is_anti_aliased = true;
    let a = find_palettes_detailed(&img, &params, &mut Xoshiro256PlusPlus::seed_from_u64(1), &NoProgress).unwrap();
    let r = a.for_k(3).unwrap();
    for ((t, got), d) in match_colors(&r.candidate.palette, &truth) {
        assert!(d <= 3, "colour {t:?} recovered as {got:?} (Δ={d})");
    }
    // Weights are edge intensities in AA mode: small but non-negative.
    assert!(r.weights.iter().all(|&w| w >= 0.0));
}

#[test]
fn palette_eight_bins_and_six_connected() {
    let truth = [[20, 30, 200], [240, 220, 30], [250, 250, 250]];
    let img = noisy_stripes(&truth, 120, 90, 3.0, 5);
    let mut params = classify_params();
    params.use_16_hist_bins = false;
    params.use_26_connected_peaks = false;
    let cands = find_palettes(&img, &params, 1, &NoProgress).unwrap();
    for ((t, got), d) in match_colors(&cands[1].palette, &truth) {
        assert!(d <= 3, "colour {t:?} recovered as {got:?} (Δ={d})");
    }
}

#[test]
fn palette_deterministic_across_runs_and_thread_counts() {
    let img = noisy_stripes(&[[10, 10, 10], [230, 40, 40], [40, 200, 70], [50, 70, 220]], 200, 150, 12.0, 9);
    for aa in [false, true] {
        let mut params = classify_params();
        params.is_anti_aliased = aa;
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| find_palettes(&img, &params, 42, &NoProgress).unwrap())
        };
        let a = run(1);
        let b = run(4);
        let c = run(4);
        assert_eq!(a, b, "aa={aa}");
        assert_eq!(b, c, "aa={aa}");
    }
}

#[test]
fn palette_random_fill_when_few_peaks() {
    // Two flat colours → two peaks; k > 2 needs random colours, which must depend on the seed only.
    let mut img = RgbaImage::filled(10, 10, [255, 0, 0, 255]);
    for x in 0..5 {
        for y in 0..10 {
            img.set(x, y, [0, 0, 255, 255]);
        }
    }
    let params = classify_params();
    let a = find_palettes_detailed(&img, &params, &mut LehmerRng::default(), &NoProgress).unwrap();
    assert_eq!(a.peaks.len(), 2);
    let r2 = a.for_k(2).unwrap();
    assert_eq!(r2.sum_sq_error, 0.0);
    assert_eq!(r2.candidate.distortion, 0.0);
    let got: Vec<Rgba8> = r2.candidate.palette.colors.iter().map(|c| c.to_rgba8()).collect();
    assert!(got.contains(&[255, 0, 0, 255]) && got.contains(&[0, 0, 255, 255]), "{got:?}");
    // Score = (k − 2) · cost_per_color when the fit is exact.
    let r5 = a.for_k(5).unwrap();
    assert!((r5.candidate.score - 0.45).abs() < 1e-6, "{}", r5.candidate.score);
    assert_eq!(r5.weights.iter().sum::<f64>(), 100.0);
    let x = find_palettes(&img, &params, 3, &NoProgress).unwrap();
    let y = find_palettes(&img, &params, 3, &NoProgress).unwrap();
    assert_eq!(x, y);
}

#[test]
fn palette_peak_order_and_threshold() {
    // Bin weights: colour A ×5, B ×5 (tie → descending r,g,b,a), C ×1 (below threshold 2).
    let mut px = Vec::new();
    px.extend(std::iter::repeat_n([16u8, 0, 0, 255], 5)); // bin (1,0,0,15)
    px.extend(std::iter::repeat_n([200u8, 0, 0, 255], 5)); // bin (12,0,0,15)
    px.push([0u8, 200, 0, 255]);
    let img = RgbaImage { width: px.len() as u32, height: 1, pixels: px };
    let table = ColorTable::build(&img, &classify_params(), None);
    let peaks = ColorHistogram::from_table(&table, 16).find_peaks(true);
    assert_eq!(peaks.len(), 2);
    assert_eq!(peaks[0].color, [200, 8, 8, 248]);
    assert_eq!(peaks[1].color, [24, 8, 8, 248]);
    assert_eq!(peaks[0].weight, 5.0);
}

#[test]
fn palette_peaks_26_vs_6_connected() {
    // Two diagonal-adjacent bins: with 26-connectivity only the heavier is a peak.
    let mut px = Vec::new();
    px.extend(std::iter::repeat_n([0u8, 0, 0, 255], 4)); // bin (0,0,0)
    px.extend(std::iter::repeat_n([16u8, 16, 0, 255], 3)); // bin (1,1,0): diagonal neighbour
    let img = RgbaImage { width: px.len() as u32, height: 1, pixels: px };
    let table = ColorTable::build(&img, &classify_params(), None);
    let h = ColorHistogram::from_table(&table, 16);
    assert_eq!(h.find_peaks(true).len(), 1);
    assert_eq!(h.find_peaks(false).len(), 2);
}

#[test]
fn palette_vm_lehmer_sequence() {
    let mut r = LehmerRng::default();
    let a = r.next_unit();
    let b = r.next_unit();
    assert!((a - 2003.0 / 9973.0).abs() < 1e-7);
    assert!((b - ((2003 * 2003) % 9973) as f32 / 9973.0).abs() < 1e-7);
}

#[test]
fn palette_assign_nearest_ties_low_and_empty() {
    let img = RgbaImage { width: 3, height: 1, pixels: vec![[0, 0, 0, 255], [128, 128, 128, 255], [255, 255, 255, 255]] };
    let pal = Palette { colors: vec![Color4::new(0.0, 0.0, 0.0, 1.0), Color4::new(1.0, 1.0, 1.0, 1.0), Color4::new(1.0, 1.0, 1.0, 1.0)] };
    let m = assign_nearest(&img, &pal);
    assert_eq!(m.labels, vec![0, 1, 1]);
    assert_eq!(assign_nearest(&img, &Palette::default()).labels, vec![-1, -1, -1]);
}

#[test]
fn palette_map_helpers() {
    let mut m = PaletteMap::new();
    assert_eq!(m.try_add([1, 2, 3, 255]), 0);
    assert_eq!(m.try_add([9, 9, 9, 255]), 1);
    assert_eq!(m.try_add([1, 2, 3, 255]), 0);
    assert_eq!(m.find([9, 9, 9, 255]), 1);
    assert_eq!(m.find([0, 0, 0, 0]), -1);
    assert_eq!(pack_rgba([1, 2, 3, 4]), 0x0403_0201);
    let p = m.to_palette().unwrap();
    assert_eq!(p.colors[1].to_rgba8(), [9, 9, 9, 255]);
    let rebuilt = PaletteMap::from_palette(&p);
    assert_eq!(rebuilt, m);
    assert_eq!(find_color_in_palette(&p, [1, 2, 3, 255]), 0);
    assert_eq!(quantize_channel(1.5), (383 & 0xff) as u8);
}

#[test]
fn palette_edge_image_flat_and_step() {
    let mut img = RgbaImage::filled(4, 3, [100, 100, 100, 255]);
    assert!(edge_image(&img).iter().all(|&e| e == 0));
    for y in 0..3 {
        img.set(3, y, [255, 255, 255, 255]);
    }
    let e = edge_image(&img);
    assert_eq!(e[0], 0);
    // Pixel (2,0): one horizontal neighbour differs by 155/255 in three channels.
    let expect = ((3.0f32 * (155.0 * INV255) * (155.0 * INV255)).sqrt() * 255.0 / 3.464_101_6) as u8;
    assert_eq!(e[2], expect);
}

#[test]
fn palette_cancellation() {
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, f: f32) -> bool {
            f < 0.5
        }
    }
    let img = noisy_stripes(&[[0, 0, 0], [255, 255, 255]], 20, 20, 2.0, 1);
    assert!(matches!(find_palettes(&img, &classify_params(), 0, &Cancel), Err(Error::Cancelled)));
}

/// Literal boundary-mask computation (level 2), for checking the vectorised mask.
fn boundary_mask_reference(w: usize, h: usize, ids: &[u32]) -> Vec<u8> {
    let mut m = vec![0u8; w * h];
    let quad = |x: usize, y: usize| [y * w + x, y * w + x + 1, (y + 1) * w + x, (y + 1) * w + x + 1];
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let q = quad(x, y);
            if q.iter().any(|&i| ids[i] != ids[q[0]]) {
                q.iter().for_each(|&i| m[i] = 2);
            }
        }
    }
    for l in (1..2u8).rev() {
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                let q = quad(x, y);
                if q.iter().any(|&i| m[i] > l) {
                    q.iter().for_each(|&i| {
                        if m[i] == 0 {
                            m[i] = l;
                        }
                    });
                }
            }
        }
    }
    m
}

#[test]
fn palette_boundary_mask_matches_update8() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    for &(w, h) in &[(2usize, 2usize), (7, 5), (23, 17), (40, 3)] {
        // Sparse random label blobs so that both mask levels and zero cells occur.
        let mut ids = vec![0u32; w * h];
        for _ in 0..(w * h / 25).max(1) {
            let i = rng.random_range(0..w * h);
            ids[i] = rng.random_range(1..4);
        }
        let got = super::kmeans::boundary_mask(w, h, &ids);
        let want: Vec<bool> = boundary_mask_reference(w, h, &ids).iter().map(|&v| v > 0).collect();
        assert_eq!(got, want, "{w}x{h}");
    }
}

// ---------------------------------------------------------------- explicit edge buffers

fn aa_params() -> EngineParams {
    EngineParams { is_anti_aliased: true, ..classify_params() }
}

#[test]
fn palette_explicit_fresh_weights_match_internal() {
    let img = noisy_stripes(&[[10, 10, 10], [230, 40, 40], [40, 200, 70], [50, 70, 220]], 90, 70, 6.0, 21);
    for params in [aa_params(), classify_params()] {
        let fresh = compute_edge_weights(&img, &params);
        let a = find_palettes_detailed_with_weights(&img, &params, 5, &fresh, &NoProgress).unwrap();
        let b = find_palettes_detailed(&img, &params, &mut Xoshiro256PlusPlus::seed_from_u64(5), &NoProgress).unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn palette_full_resolution_weights() {
    let full = noisy_stripes(&[[10, 10, 10], [230, 40, 40], [40, 200, 70], [250, 250, 250]], 160, 120, 5.0, 22);
    let params = aa_params();
    let stale = compute_edge_weights(&full, &params);
    // Nearest-neighbour downsample by 2 (any smaller image works).
    let mut small = RgbaImage::new(70, 50);
    for y in 0..50 {
        for x in 0..70 {
            small.set(x, y, full.get(2 * x + 1, 2 * y + 1));
        }
    }
    let a = find_palettes_detailed_with_weights(&small, &params, 1, &stale, &NoProgress).unwrap();
    let b = find_palettes_detailed_with_weights(&small, &params, 1, &stale, &NoProgress).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.results.len(), 11);
    // The supplied larger buffer really is used: it differs from fresh weights on the small image.
    let fresh = find_palettes_detailed_with_weights(&small, &params, 1, &compute_edge_weights(&small, &params), &NoProgress).unwrap();
    assert_ne!(a, fresh);
    // Indexing: histogram uses linear index, means use (x, y) with the buffer's width.
    let table = ColorTable::build(&small, &params, Some(&stale));
    let c0 = small.pixels[0];
    let ci = table.bytes.iter().position(|b| *b == c0).unwrap();
    let (mut hist, mut mean) = (0.0, 0.0);
    for (i, p) in small.pixels.iter().enumerate() {
        if *p == c0 {
            hist += stale.weight(i);
            mean += f64::from(stale.weight_at(i % 70, i / 70) as f32);
        }
    }
    assert_eq!(table.hist_weight[ci], hist);
    assert_eq!(table.mean_weight[ci], mean);
    // A buffer smaller than the image is rejected.
    assert!(find_palettes_detailed_with_weights(&full, &params, 1, &compute_edge_weights(&small, &params), &NoProgress).is_err());
}

// ---------------------------------------------------------------- RNG sources

#[test]
fn palette_rng_source_seeded_is_bit_identical_and_builtin_threads_state() {
    // 3 colours → 3 peaks, so k ≥ 4 draws random colours.
    let img = noisy_stripes(&[[200, 30, 40], [30, 180, 60], [250, 250, 250]], 60, 40, 0.0, 3);
    let params = aa_params();
    let w = compute_edge_weights(&img, &params);
    let seeded = find_palettes_detailed_with_weights_rng(&img, &params, RngSource::Seeded(9), &w, &NoProgress).unwrap();
    let plain = find_palettes_detailed_with_weights(&img, &params, 9, &w, &NoProgress).unwrap();
    assert_eq!(seeded, plain);

    // Lehmer source: the state advances in place; a second run continues the same sequence that a
    // single LehmerRng would produce across both runs.
    let mut st = LehmerRng::default();
    let a = find_palettes_detailed_with_weights_rng(&img, &params, RngSource::Builtin(&mut st), &w, &NoProgress).unwrap();
    assert_ne!(st, LehmerRng::default());
    let mid = st;
    let b = find_palettes_detailed_with_weights_rng(&img, &params, RngSource::Builtin(&mut st), &w, &NoProgress).unwrap();
    let mut one = LehmerRng::default();
    let a2 = find_palettes_range(&img, &params, MIN_COLORS..=MAX_COLORS, &mut one, &NoProgress).unwrap();
    assert_eq!(one, mid);
    let b2 = find_palettes_range(&img, &params, MIN_COLORS..=MAX_COLORS, &mut one, &NoProgress).unwrap();
    assert_eq!((a, b), (a2, b2));
    assert_eq!(one, st);
}

// ---------------------------------------------------------------- golden test on sailboat.png
//
// sailboat.png has a fully transparent background; the reference SVG has no background path, i.e.
// the transparent background is its own (unexported) colour. Two readings of the
// input therefore make sense and both are tested:
// * flattened over black (premultiplied RGBA with alpha forced to 255): the transparent area
//   merges with the black fill, so the k = 4 candidate must contain the four fills;
// * unflattened premultiplied RGBA: transparent pixels are (0,0,0,0), so the k = 5 candidate
//   must be {(0,0,0,0)} ∪ the four fills.
// The palette path downsamples 800×800 to 387×387 (see `downsample_for_palette`).

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name)
}

/// Load a PNG as premultiplied RGBA8 (the engine works on premultiplied pixels).
fn load_png_premultiplied(name: &str) -> RgbaImage {
    let img = image::open(fixture(name)).expect("fixture").to_rgba8();
    let (w, h) = img.dimensions();
    let pm = |c: u8, a: u8| ((c as f32 / 255.0 * a as f32 / 255.0) * 255.0 + 0.5) as u8;
    let pixels = img.pixels().map(|p| [pm(p[0], p[3]), pm(p[1], p[3]), pm(p[2], p[3]), p[3]]).collect();
    RgbaImage { width: w, height: h, pixels }
}

/// The distinct `fill="#rrggbb"` values of an SVG, in order of first appearance.
fn svg_fills(name: &str) -> Vec<[u8; 3]> {
    let text = std::fs::read_to_string(fixture(name)).expect("svg fixture");
    let mut out = Vec::new();
    for part in text.split("fill=\"#").skip(1) {
        let v = u32::from_str_radix(&part[..6], 16).expect("hex fill");
        let c = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Premultiplied flatten over black: `bg·(1−a) + p` with bg = 0, alpha → 255.
fn flatten_black(img: &RgbaImage) -> RgbaImage {
    let pixels = img.pixels.iter().map(|p| [p[0], p[1], p[2], 255]).collect();
    RgbaImage { width: img.width, height: img.height, pixels }
}

/// Nearest-neighbour point sampling to ~150 000 pixels when the image has more than 200 000
/// (mirrors the preprocess stage).
fn downsample_for_palette(img: &RgbaImage) -> RgbaImage {
    let (w, h) = (img.width as usize, img.height as usize);
    if w * h < 200_001 {
        return img.clone();
    }
    let s = (150_000.0 / (w * h) as f64).sqrt();
    let nw = (w as f64 * s + 0.5) as usize;
    let nh = (h as f64 * s + 0.5) as usize;
    let mut out = Vec::with_capacity(nw * nh);
    for oy in 0..nh {
        let sy = (((oy as f64 + 0.5) * (h as f64 / nh as f64)) as usize).min(h - 1);
        for ox in 0..nw {
            let sx = (((ox as f64 + 0.5) * (w as f64 / nw as f64)) as usize).min(w - 1);
            out.push(img.pixels[sy * w + sx]);
        }
    }
    RgbaImage { width: nw as u32, height: nh as u32, pixels: out }
}

/// Runs the finder, prints the k-candidate and per-fill deltas, returns the worst channel delta
/// over (every fill → nearest palette colour) and (every opaque palette colour → nearest fill).
fn golden_sailboat(img: &RgbaImage, aa: bool, k: usize, label: &str) -> u8 {
    let fills = svg_fills("sailboat_4colors.svg");
    assert_eq!(fills.len(), 4, "fills: {fills:?}");
    let mut params = classify_params();
    params.is_anti_aliased = aa;
    let t = std::time::Instant::now();
    let cands = find_palettes(img, &params, 0, &NoProgress).unwrap();
    let dt = t.elapsed();
    let cand = &cands[k - 2];
    let got: Vec<Rgba8> = cand.palette.colors.iter().map(|c| c.to_rgba8()).collect();
    println!("[{label}] {}x{} aa={aa} find_palettes {dt:?}", img.width, img.height);
    println!("[{label}] k={k} palette {got:?} distortion {:.4} score {:.4}", cand.distortion, cand.score);
    let opaque: Vec<Rgba8> = got.iter().copied().filter(|c| c[3] != 0).collect();
    let mut worst = 0;
    for f in &fills {
        let (best, d) = opaque.iter().map(|g| (*g, max_channel_delta(*g, *f))).min_by_key(|x| x.1).unwrap();
        let signed: Vec<i32> = (0..3).map(|c| best[c] as i32 - f[c] as i32).collect();
        println!("[{label}]   fill #{:02x}{:02x}{:02x} <- {best:?} delta {signed:?} max {d}", f[0], f[1], f[2]);
        worst = worst.max(d);
    }
    for g in &opaque {
        worst = worst.max(fills.iter().map(|f| max_channel_delta(*g, *f)).min().unwrap());
    }
    worst
}

#[test]
fn palette_golden_sailboat_k4() {
    // Logo AA presets (palette parameters = classify's, with is_anti_aliased = 1).
    let img = downsample_for_palette(&flatten_black(&load_png_premultiplied("sailboat.png")));
    let worst = golden_sailboat(&img, true, 4, "black/AA");
    assert!(worst <= 2, "worst ΔRGB {worst} > 2");
}

#[test]
fn palette_golden_sailboat_k4_classify_preset() {
    // classify (non-AA): unweighted means are pulled towards anti-aliased edge pixels
    // (Δ = 2 here, 3 at full resolution).
    let img = downsample_for_palette(&flatten_black(&load_png_premultiplied("sailboat.png")));
    let worst = golden_sailboat(&img, false, 4, "black/classify");
    assert!(worst <= 2, "worst ΔRGB {worst} > 2");
}

#[test]
fn palette_golden_sailboat_transparent_k5() {
    let img = downsample_for_palette(&load_png_premultiplied("sailboat.png"));
    let worst = golden_sailboat(&img, true, 5, "transparent/AA");
    assert!(worst <= 2, "worst ΔRGB {worst} > 2");
    let cands = find_palettes(&img, &EngineParams { is_anti_aliased: true, ..classify_params() }, 0, &NoProgress).unwrap();
    assert!(cands[3].palette.colors.iter().any(|c| c.to_rgba8() == [0, 0, 0, 0]));
}

#[test]
fn palette_golden_sailboat_full_resolution() {
    // No downsampling (also the performance figure); same tolerance.
    let img = flatten_black(&load_png_premultiplied("sailboat.png"));
    let worst = golden_sailboat(&img, true, 4, "black/AA full-res");
    assert!(worst <= 2, "worst ΔRGB {worst} > 2");
    let worst = golden_sailboat(&img, false, 4, "black/classify full-res");
    assert!(worst <= 3, "worst ΔRGB {worst} > 3");
}

#[test]
#[ignore]
fn palette_bench_parts() {
    let img = downsample_for_palette(&flatten_black(&load_png_premultiplied("sailboat.png")));
    let mut params = classify_params();
    params.is_anti_aliased = true;
    let t = std::time::Instant::now();
    let table = ColorTable::build(&img, &params, None);
    println!("table {:?} ({} colours)", t.elapsed(), table.len());
    let t = std::time::Instant::now();
    let peaks = ColorHistogram::from_table(&table, 16).find_peaks(true);
    println!("peaks {:?} ({})", t.elapsed(), peaks.len());
    let mut rng = LehmerRng::default();
    for k in 2..=12 {
        let t = std::time::Instant::now();
        let r = super::kmeans::find_palette(&table, &peaks, k, &params, &mut rng);
        println!("k={k} {:?} iters {}", t.elapsed(), r.iterations);
    }
}
