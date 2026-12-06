//! Tests of the generative model (measurement type 1) and the inversion bookkeeping.

use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::smooth::inversion::{InversionChecker, NODE_TESTED, base_sign_offset};
use super::*;
use crate::NoProgress;
use crate::params::{EngineParams, Preset};
use crate::segment::{self, SegmentConfig};
use crate::smooth::{
    INVERSION_COUNTDOWN_START, NODE_INVERSION_FLAGGED, NODE_INVERSION_MASK, SmoothOptions, inversion_countdown,
    run_with_report, set_inversion_countdown,
};
use crate::trace;
use crate::types::{Color4, LabelMap, Node, Palette, SegmentStats, Segmentation};

// ---------------------------------------------------------------- helpers

/// Segmentation from a label function, one palette colour per label.
fn seg_from(w: u32, h: u32, colours: &[[u8; 4]], label: impl Fn(u32, u32) -> i32) -> Segmentation {
    let mut labels = LabelMap::new(w, h);
    for y in 0..h {
        for x in 0..w {
            labels.set(x, y, label(x, y));
        }
    }
    let mut segments: Vec<SegmentStats> =
        (0..colours.len()).map(|i| SegmentStats { palette_index: i as i32, ..Default::default() }).collect();
    for &l in &labels.labels {
        let s = &mut segments[l as usize];
        s.num_pixels += 1;
        let c = Color4::from_rgba8(colours[l as usize]).as_array();
        for (sum, v) in s.color_sum.iter_mut().zip(c) {
            *sum += v as f64;
        }
    }
    let palette = Palette { colors: colours.iter().map(|&c| Color4::from_rgba8(c)).collect() };
    Segmentation { labels, segments, palette }
}

fn seg_from_rows(rows: &[&str], colours: &[[u8; 4]]) -> Segmentation {
    let h = rows.len() as u32;
    let w = rows[0].len() as u32;
    seg_from(w, h, colours, |x, y| (rows[y as usize].as_bytes()[x as usize] - b'0') as i32)
}

const C0: [u8; 4] = [230, 240, 250, 255];
const C1: [u8; 4] = [40, 80, 160, 255];
const C2: [u8; 4] = [200, 60, 30, 255];

fn three_region_label(x: u32, y: u32) -> i32 {
    let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
    let blob = (fx - 10.0).powi(2) + (fy - 6.5).powi(2) < 49.0;
    let island = (fx - 10.0).powi(2) + (fy - 7.0).powi(2) < 4.0;
    if island {
        2
    } else if blob {
        1
    } else {
        0
    }
}

/// 3-region 20×20 graph: background, a blob touching the top border, an island in the blob.
fn three_region_graph() -> (Segmentation, VectorGraph) {
    let seg = seg_from(20, 20, &[C0, C1, C2], three_region_label);
    let g = trace::run(&seg, true, &NoProgress).unwrap();
    g.validate().unwrap();
    assert_eq!(g.regions[2].enclosing, Some(1), "the island must be enclosed by the blob");
    (seg, g)
}

/// Anti-aliased rendering (8×8 supersampling) of shapes shifted by `(sx, sy)` from the label
/// function, with the given colours; adds a little seeded noise.
fn aa_image(w: u32, h: u32, colours: &[[u8; 4]], sx: f64, sy: f64, noise: f64, label: impl Fn(f64, f64) -> usize) -> RgbaImage {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f64; 4];
            for j in 0..8 {
                for i in 0..8 {
                    let (px, py) = (x as f64 + (i as f64 + 0.5) / 8.0 - sx, y as f64 + (j as f64 + 0.5) / 8.0 - sy);
                    let c = colours[label(px, py)];
                    for k in 0..4 {
                        acc[k] += c[k] as f64 / 64.0;
                    }
                }
            }
            let px: [u8; 4] = std::array::from_fn(|k| {
                let n = if k < 3 { (rng.random::<f64>() - 0.5) * noise } else { 0.0 };
                (acc[k] + n).round().clamp(0.0, 255.0) as u8
            });
            img.set(x, y, px);
        }
    }
    img
}

fn three_region_image() -> RgbaImage {
    aa_image(20, 20, &[C0, C1, C2], 0.3, -0.2, 6.0, |x, y| {
        let blob = (x - 10.0).powi(2) + (y - 6.5).powi(2) < 47.0;
        let island = (x - 10.0).powi(2) + (y - 7.0).powi(2) < 5.0;
        if island {
            2
        } else if blob {
            1
        } else {
            0
        }
    })
}

/// Jitter interior nodes by up to `amp`, border nodes along their border, corners fixed.
fn jitter(g: &mut VectorGraph, amp: f64, seed: u64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let (w, h) = (g.width as f64, g.height as f64);
    for n in &mut g.nodes {
        let (on_x, on_y) = (n.pos0.x == 0.0 || n.pos0.x == w, n.pos0.y == 0.0 || n.pos0.y == h);
        let dx = (rng.random::<f64>() * 2.0 - 1.0) * amp;
        let dy = (rng.random::<f64>() * 2.0 - 1.0) * amp;
        if !on_x {
            n.pos.x += dx;
        }
        if !on_y {
            n.pos.y += dy;
        }
    }
}

/// Which coordinates of node `n` may move (border nodes slide, corners are fixed).
fn free_axes(g: &VectorGraph, n: &Node) -> [bool; 2] {
    let (w, h) = (g.width as f64, g.height as f64);
    [!(n.pos0.x == 0.0 || n.pos0.x == w), !(n.pos0.y == 0.0 || n.pos0.y == h)]
}

fn set_coord(g: &mut VectorGraph, k: usize, axis: usize, v: f64) {
    if axis == 0 {
        g.nodes[k].pos.x = v;
    } else {
        g.nodes[k].pos.y = v;
    }
}

fn coord(g: &VectorGraph, k: usize, axis: usize) -> f64 {
    if axis == 0 { g.nodes[k].pos.x } else { g.nodes[k].pos.y }
}

/// Max-norm relative error of the analytic gradient against central differences.
fn gradient_rel_err(img: &RgbaImage, g: &VectorGraph) -> (f64, f64) {
    let mut gm = Generative::new(img, g);
    gm.potential(g);
    assert_eq!(gm.stats().invalid, 0, "jittered test graph must render without invalid pixels");
    let mut grad = vec![Vec2::ZERO; g.nodes.len()];
    gm.add_gradient(g, &mut grad);
    let h = 1e-6;
    let mut probe = g.clone();
    let (mut max_err, mut max_fd) = (0.0f64, 0.0f64);
    for (k, gk) in grad.iter().enumerate() {
        let free = free_axes(g, &g.nodes[k]);
        for (axis, _) in free.iter().enumerate().filter(|(_, f)| **f) {
            let x0 = coord(g, k, axis);
            set_coord(&mut probe, k, axis, x0 + h);
            let up = gm.potential(&probe);
            set_coord(&mut probe, k, axis, x0 - h);
            let um = gm.potential(&probe);
            set_coord(&mut probe, k, axis, x0);
            let fd = (up - um) / (2.0 * h);
            let an = if axis == 0 { gk.x } else { gk.y };
            max_err = max_err.max((fd - an).abs());
            max_fd = max_fd.max(fd.abs());
        }
    }
    (max_err / max_fd, max_fd)
}

// ---------------------------------------------------------------- gradient

#[test]
fn gradient_matches_finite_differences_three_regions() {
    let (_, g0) = three_region_graph();
    let img = three_region_image();
    for seed in 0..6 {
        let mut g = g0.clone();
        jitter(&mut g, 0.3, seed);
        let (rel, scale) = gradient_rel_err(&img, &g);
        eprintln!("seed {seed}: rel err {rel:.3e}, max |dU| {scale:.3e}");
        assert!(scale > 1e-3, "gradient is trivially small");
        assert!(rel < 1e-4, "seed {seed}: relative gradient error {rel:e}");
    }
}

/// Island compositing in pixels where the parent's boundary is present too (the gradient must
/// match the potential there).
#[test]
fn gradient_matches_with_parent_boundary_in_island_pixels() {
    // Region 2 is an island of 1 and touches 1's outer boundary diagonally across pixels.
    let rows = ["000000000", "011111110", "012211110", "012211110", "011111110", "000000000"];
    let seg = seg_from_rows(&rows, &[C0, C1, C2]);
    let g0 = trace::run(&seg, true, &NoProgress).unwrap();
    assert_eq!(g0.regions[2].enclosing, Some(1));
    let img = aa_image(9, 6, &[C2, C0, C1], 0.25, 0.1, 10.0, |x, y| ((x * 3.0 + y * 5.0) as usize) % 3);
    for seed in 0..4 {
        let mut g = g0.clone();
        jitter(&mut g, 0.35, 100 + seed);
        let (rel, _) = gradient_rel_err(&img, &g);
        assert!(rel < 1e-4, "seed {seed}: relative gradient error {rel:e}");
    }
}

// ---------------------------------------------------------------- rendering

#[test]
fn lattice_render_reproduces_label_colours() {
    let rows = [
        "0000000000000",
        "0111110002220",
        "0133310022220",
        "0134310002200",
        "0133311111100",
        "0111115551100",
        "0000015651100",
        "0777015551100",
        "0777000000000",
    ];
    let colours =
        [C0, C1, C2, [10, 200, 10, 255], [255, 0, 255, 128], [90, 90, 90, 255], [0, 0, 0, 0], [250, 250, 0, 255]];
    for (seg, name) in [(seg_from_rows(&rows, &colours), "hand map"), (three_region_graph().0, "three regions")] {
        let g = trace::run(&seg, true, &NoProgress).unwrap();
        let img = RgbaImage::filled(seg.labels.width, seg.labels.height, [0, 0, 0, 255]);
        let mut gm = Generative::new(&img, &g);
        let out = gm.render(&g);
        assert_eq!(gm.stats().invalid, 0, "{name}");
        assert!(gm.stats().covered > 0);
        for y in 0..seg.labels.height {
            for x in 0..seg.labels.width {
                let want = seg.segment_color(seg.labels.get(x, y) as usize).map(|b| b as f64 / 255.0);
                let got = out[(y * seg.labels.width + x) as usize];
                for k in 0..4 {
                    assert!((got[k] - want[k]).abs() < 1e-12, "{name}: pixel ({x},{y}) {got:?} != {want:?}");
                }
            }
        }
        // The potential is then exactly the label image's error.
        let label_img = RgbaImage {
            width: seg.labels.width,
            height: seg.labels.height,
            pixels: seg.labels.labels.iter().map(|&l| seg.segment_color(l as usize)).collect(),
        };
        let mut gm2 = Generative::new(&label_img, &g);
        assert!(gm2.potential(&g).abs() < 1e-20, "{name}");
    }
}

#[test]
fn half_pixel_coverage() {
    let black = [0, 0, 0, 255];
    let white = [255, 255, 255, 255];
    let seg = seg_from(4, 4, &[black, white], |x, _| (x >= 2) as i32);
    let g0 = trace::run(&seg, true, &NoProgress).unwrap();
    let img = RgbaImage::filled(4, 4, black);

    // Shift the whole boundary x = 2 to x = 2.5: column 2 is half black, half white.
    let mut g = g0.clone();
    for n in &mut g.nodes {
        if n.pos0.x == 2.0 {
            n.pos.x = 2.5;
        }
    }
    let mut gm = Generative::new(&img, &g);
    let out = gm.render(&g);
    assert_eq!(gm.stats().invalid, 0);
    for y in 0..4 {
        for x in 0..4 {
            let v = out[y * 4 + x];
            let want = match x {
                0 | 1 => 0.0,
                2 => 0.5,
                _ => 1.0,
            };
            assert!((v[0] - want).abs() < 1e-12 && (v[3] - 1.0).abs() < 1e-12, "pixel ({x},{y}): {v:?}");
        }
    }

    // Diagonal: move the boundary node (2, 2) to (3, 2); pixels (2, 1) and (2, 2) are cut along
    // their diagonal and covered half by each region.
    let mut g = g0.clone();
    let k = g.nodes.iter().position(|n| n.pos0 == Vec2::new(2.0, 2.0)).unwrap();
    g.nodes[k].pos = Vec2::new(3.0, 2.0);
    let out = Generative::new(&img, &g).render(&g);
    for (x, y) in [(2, 1), (2, 2)] {
        assert!((out[y * 4 + x][0] - 0.5).abs() < 1e-12, "pixel ({x},{y}): {:?}", out[y * 4 + x]);
    }
    assert!((out[4 + 1][0]).abs() < 1e-12 && (out[3 * 4 + 3][0] - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------- inversions

fn square_graph() -> VectorGraph {
    let seg = seg_from(12, 12, &[C0, C1], |x, y| ((4..8).contains(&x) && (4..8).contains(&y)) as i32);
    trace::run(&seg, true, &NoProgress).unwrap()
}

#[test]
fn healthy_loops_are_not_flagged() {
    let (_, g3) = three_region_graph();
    for (mut g, amp) in [(square_graph(), 0.0), (square_graph(), 0.2), (g3.clone(), 0.0), (g3, 0.25)] {
        jitter(&mut g, amp, 3);
        let checker = InversionChecker::new(&g);
        for r in 0..g.regions.len() {
            assert_eq!(base_sign_offset(&g, r, 0), 0, "region {r}, jitter {amp}");
        }
        assert_eq!(checker.flag_all(&mut g), 0, "jitter {amp}");
        for r in &g.regions {
            for &k in &r.loop_nodes {
                let f = g.nodes[k as usize].flags;
                assert_eq!(f & NODE_INVERSION_FLAGGED, 0);
                assert_ne!(f & NODE_TESTED, 0, "every node of a healthy loop is marked tested");
            }
        }
    }
}

#[test]
fn inverted_loop_is_detected_and_flagged() {
    let mut g = square_graph();
    jitter(&mut g, 0.05, 11);
    let img = RgbaImage::filled(12, 12, C0);
    let mut gm = Generative::new(&img, &g);
    gm.potential(&g);
    assert!(gm.flagged_regions().is_empty());

    // Figure 8: mirror the lower half of the square (y > 6) in x. The edges (8,6)→(4,7) and
    // (8,7)→(4,6) now cross and the lower lobe runs counter-clockwise (total turning 0).
    let healthy = g.clone();
    for &k in &g.regions[1].loop_nodes.clone() {
        let n = &mut g.nodes[k as usize];
        if n.pos0.y > 6.0 {
            n.pos.x = 12.0 - n.pos.x;
        }
    }
    gm.potential(&g);
    assert!(gm.flagged_regions().contains(&1), "the renderer must flag the inverted region");
    assert!(gm.stats().invalid > 0, "pixels of the reversed lobe have negative coverage");

    // `end_of_iteration` on an ordinary iteration tests exactly the flagged regions.
    let ev = gm.end_of_iteration(&mut g, 2, 0);
    assert_eq!(ev, IterationEvent::ForceCgReset);
    assert!(gm.flagged_regions().is_empty(), "the flagged set is consumed");
    let crossing: Vec<usize> = g.regions[1]
        .loop_nodes
        .iter()
        .map(|&k| k as usize)
        .filter(|&k| [Vec2::new(8.0, 6.0), Vec2::new(4.0, 7.0), Vec2::new(8.0, 7.0), Vec2::new(4.0, 6.0)].contains(&g.nodes[k].pos0))
        .collect();
    assert_eq!(crossing.len(), 4);
    for &k in &crossing {
        assert_eq!(g.nodes[k].flags & NODE_INVERSION_MASK, NODE_INVERSION_MASK, "node {:?}", g.nodes[k].pos0);
        assert_eq!(inversion_countdown(&g.nodes[k]), INVERSION_COUNTDOWN_START);
    }
    // The background loop (image border) is untouched.
    for &b in &g.regions[0].loop_nodes {
        assert_eq!(g.nodes[b as usize].flags & NODE_INVERSION_FLAGGED, 0);
    }

    // A fold (one node pulled across the opposite edge) keeps the total turning at 2π and
    // renders with consistent positive coverage, so the renderer does not flag it;
    // the geometric test (and hence the 10-iteration full check) does.
    let mut g = healthy;
    let k = g.nodes.iter().position(|n| n.pos0 == Vec2::new(6.0, 4.0)).unwrap();
    g.nodes[k].pos = Vec2::new(6.1, 9.3);
    gm.potential(&g);
    assert!(!gm.flagged_regions().contains(&1));
    assert_eq!(gm.end_of_iteration(&mut g, 9, 0), IterationEvent::ForceCgReset);
    assert_eq!(g.nodes[k].flags & NODE_INVERSION_MASK, NODE_INVERSION_MASK);
    assert_eq!(inversion_countdown(&g.nodes[k]), INVERSION_COUNTDOWN_START);
    let checker = InversionChecker::new(&g);
    assert!(checker.flag_region(&mut g, 1) > 0);
}

#[test]
fn end_of_iteration_schedule() {
    let mut g = square_graph();
    jitter(&mut g, 0.1, 5);
    let img = RgbaImage::filled(12, 12, C0);
    let mut gm = Generative::new(&img, &g);
    let k = g.regions[1].loop_nodes[3] as usize;
    set_inversion_countdown(&mut g.nodes[k], 3);
    gm.potential(&g);
    // Other iterations only look at regions flagged by the renderer: none.
    for it in [0, 4, 8, 10] {
        assert_eq!(gm.end_of_iteration(&mut g, it, 0), IterationEvent::None, "iteration {it}");
    }
    assert_eq!(inversion_countdown(&g.nodes[k]), 3);
    // Iterations 9, 19, ...: full check, which decrements countdowns > 1.
    assert_eq!(gm.end_of_iteration(&mut g, 9, 0), IterationEvent::ForceCgReset);
    assert_eq!(inversion_countdown(&g.nodes[k]), 2);
    assert_eq!(gm.end_of_iteration(&mut g, 19, 0), IterationEvent::ForceCgReset);
    assert_eq!(inversion_countdown(&g.nodes[k]), 1);
    // Countdowns stop at 1; nothing changes any more.
    assert_eq!(gm.end_of_iteration(&mut g, 29, 0), IterationEvent::None);
    assert_eq!(inversion_countdown(&g.nodes[k]), 1);
    // optimizer_type != 0: decrement every iteration, a best-potential reset when anything changed.
    set_inversion_countdown(&mut g.nodes[k], 2);
    assert_eq!(gm.end_of_iteration(&mut g, 3, 1), IterationEvent::ResetBestYet);
    assert_eq!(gm.end_of_iteration(&mut g, 4, 1), IterationEvent::None);
}

// ---------------------------------------------------------------- determinism

fn logo_aa_image() -> RgbaImage {
    aa_image(64, 64, &[[255, 255, 255, 255], [20, 40, 140, 255]], 0.0, 0.0, 0.0, |x, y| {
        let disc = (x - 30.0).powi(2) + (y - 28.0).powi(2) < 17.3 * 17.3;
        let bar = (8.3..55.6).contains(&x) && (50.4..57.7).contains(&y);
        (disc || bar) as usize
    })
}

fn logo_aa_graph(params: &EngineParams) -> (RgbaImage, VectorGraph) {
    let img = logo_aa_image();
    let cfg = SegmentConfig {
        anti_aliased: false,
        fixed_palette: false,
        aa_rejection: false,
        cluster_colors: false,
        for_classification: false,
    };
    let seg = segment::run(&img, None, params, &cfg, &NoProgress).unwrap();
    let g = trace::run(&seg, true, &NoProgress).unwrap();
    g.validate().unwrap();
    (img, g)
}

#[test]
fn serial_and_parallel_are_bit_identical() {
    let params = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
    let (img, mut g) = logo_aa_graph(&params);
    jitter(&mut g, 0.3, 21);
    let eval = |parallel: bool| {
        let mut gm = Generative::new(&img, &g);
        gm.set_parallel(parallel);
        let u = gm.potential(&g);
        let mut grad = vec![Vec2::new(1.0, -1.0); g.nodes.len()];
        gm.add_gradient(&g, &mut grad);
        (u.to_bits(), grad.iter().map(|v| (v.x.to_bits(), v.y.to_bits())).collect::<Vec<_>>(), gm.render(&g))
    };
    let serial = eval(false);
    let parallel = eval(true);
    let single_thread = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| eval(true));
    assert_eq!(serial.0, parallel.0);
    assert_eq!(serial.1, parallel.1);
    assert_eq!(serial.2, parallel.2);
    assert_eq!(serial.0, single_thread.0);
    assert_eq!(serial.1, single_thread.1);
}

#[test]
fn add_gradient_adds() {
    let (_, mut g) = three_region_graph();
    jitter(&mut g, 0.2, 2);
    let img = three_region_image();
    let mut gm = Generative::new(&img, &g);
    gm.potential(&g);
    let mut a = vec![Vec2::ZERO; g.nodes.len()];
    gm.add_gradient(&g, &mut a);
    let mut b = vec![Vec2::new(1.0, -1.0); g.nodes.len()];
    gm.add_gradient(&g, &mut b);
    for (x, y) in a.iter().zip(&b) {
        assert!((y.x - x.x - 1.0).abs() < 1e-12 && (y.y - x.y + 1.0).abs() < 1e-12);
    }
}

#[test]
fn initial_shift_moves_towards_the_soft_edge() {
    // Vertical edge at x = 5 in the labels; the image's true edge is at x = 5.4 (the pixel
    // column 5 is 40 % dark). Interior nodes on the edge must move right, by at most 0.333.
    let dark = [0, 0, 0, 255];
    let light = [255, 255, 255, 255];
    let seg = seg_from(10, 8, &[dark, light], |x, _| (x >= 5) as i32);
    let mut g = trace::run(&seg, true, &NoProgress).unwrap();
    let img = aa_image(10, 8, &[dark, light], 0.4, 0.0, 0.0, |x, _| (x >= 5.0) as usize);
    let gm = Generative::new(&img, &g);
    gm.shift_initial_positions(&mut g);
    for n in &g.nodes {
        let d = n.pos - n.pos0;
        if n.pos0.x == 5.0 && n.pos0.y > 0.0 && n.pos0.y < 8.0 {
            assert!(d.x > 0.1 && d.x <= 0.333 + 1e-12, "{:?} moved by {d:?}", n.pos0);
            assert!(d.y.abs() < 1e-12);
        } else if n.pos0.y == 0.0 || n.pos0.y == 8.0 {
            assert_eq!(d, Vec2::ZERO, "border nodes are not shifted");
        }
    }
}

// ---------------------------------------------------------------- full runs

#[test]
fn logo_high_aa_full_run() {
    let params = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
    let (img, traced) = logo_aa_graph(&params);
    let mut g = traced.clone();
    let t = Instant::now();
    let reports = run_with_report(&mut g, &img, &params, 0, SmoothOptions::default(), &NoProgress).unwrap();
    let dt = t.elapsed();
    let iters: Vec<u32> = reports.iter().map(|r| r.cg.iterations).collect();
    let evals: u64 = reports.iter().map(|r| r.cg.evaluations).sum();
    let flagged = g.nodes.iter().filter(|n| n.flags & NODE_INVERSION_FLAGGED != 0).count();
    eprintln!(
        "logo AA 64x64: {} nodes, {} regions, iterations {iters:?}, {evals} evaluations, punctured {}, \
         {flagged} inversion-flagged nodes, {dt:?}",
        g.nodes.len(),
        g.regions.len(),
        reports[1].punctured
    );
    assert_eq!(reports.len(), 3);
    for r in &reports {
        let h = &r.cg.history;
        assert!(h.iter().all(|v| v.is_finite()));
        assert!(h.last().unwrap() < h.first().unwrap(), "phase {}: potential did not decrease: {h:?}", r.phase);
    }
    g.validate().unwrap();
    let (w, h) = (g.width as f64, g.height as f64);
    for n in &g.nodes {
        assert!(n.pos.x.is_finite() && n.pos.y.is_finite());
        if n.pos0.x == 0.0 || n.pos0.x == w {
            assert_eq!(n.pos.x, n.pos0.x);
        }
        if n.pos0.y == 0.0 || n.pos0.y == h {
            assert_eq!(n.pos.y, n.pos0.y);
        }
    }
    // The measurement must have improved the fit to the image.
    let mut before = traced.clone();
    let mut gm = Generative::new(&img, &before);
    let u_before = gm.potential(&before);
    let u_after = gm.potential(&g);
    eprintln!("U_meas traced {u_before:.4} -> smoothed {u_after:.4}");
    assert!(u_after < u_before);
    // Determinism, and the serial measurement path through `SmoothOptions` gives the same graph.
    run_with_report(&mut before, &img, &params, 0, SmoothOptions::default(), &NoProgress).unwrap();
    assert_eq!(before, g);
    let mut serial = traced.clone();
    let opts = SmoothOptions { parallel: false, ..SmoothOptions::default() };
    run_with_report(&mut serial, &img, &params, 0, opts, &NoProgress).unwrap();
    assert_eq!(serial, g);
}

#[test]
#[ignore = "timing on the sailboat fixture; run with --release --ignored --nocapture"]
fn sailboat_aa_timing() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/sailboat.png");
    let img = crate::io::load_image(path).unwrap();
    let params = EngineParams::preset(Preset::ArtworkBlendedHigh).unwrap();
    let cands = crate::palette::find_palettes(&img, &EngineParams::preset(Preset::Classify).unwrap(), 0, &NoProgress).unwrap();
    let pal = cands.iter().find(|c| c.palette.len() == 4).unwrap().palette.clone();
    let cfg = SegmentConfig {
        anti_aliased: false,
        fixed_palette: true,
        aa_rejection: false,
        cluster_colors: false,
        for_classification: false,
    };
    let seg = segment::run(&img, Some(&pal), &params, &cfg, &NoProgress).unwrap();
    let traced = trace::run(&seg, true, &NoProgress).unwrap();

    // One render + gradient, serial vs parallel.
    let mut gj = traced.clone();
    jitter(&mut gj, 0.1, 1);
    for parallel in [false, true] {
        let mut gm = Generative::new(&img, &gj);
        gm.set_parallel(parallel);
        let t = Instant::now();
        let reps = 20;
        for _ in 0..reps {
            gm.potential(&gj);
            let mut grad = vec![Vec2::ZERO; gj.nodes.len()];
            gm.add_gradient(&gj, &mut grad);
        }
        eprintln!(
            "sailboat eval+grad (parallel={parallel}): {:?} per evaluation, {:?}",
            t.elapsed() / reps,
            gm.stats()
        );
    }

    let mut times = Vec::new();
    for threads in [1, 0] {
        let mut g = traced.clone();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let t = Instant::now();
        let reports =
            pool.install(|| run_with_report(&mut g, &img, &params, 0, SmoothOptions::default(), &NoProgress).unwrap());
        let dt = t.elapsed();
        let iters: Vec<u32> = reports.iter().map(|r| r.cg.iterations).collect();
        let evals: u64 = reports.iter().map(|r| r.cg.evaluations).sum();
        let flagged = g.nodes.iter().filter(|n| n.flags & NODE_INVERSION_FLAGGED != 0).count();
        eprintln!(
            "sailboat AA {}x{} ({} threads): {} nodes, {} regions, iterations {iters:?}, {evals} evaluations, \
             punctured {}, {flagged} inversion-flagged, smooth {dt:?}",
            img.width,
            img.height,
            pool.current_num_threads(),
            g.nodes.len(),
            g.regions.len(),
            reports[1].punctured
        );
        g.validate().unwrap();
        times.push((dt, g));
    }
    assert_eq!(times[0].1, times[1].1, "thread count changed the result");
    eprintln!("speedup {:.2}x", times[0].0.as_secs_f64() / times[1].0.as_secs_f64());
}


