//! Synthetic tests for the contour smoother.

use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::problem::{Constraint, PhaseWeights, Problem, constraints};
use super::puncture::corner_features;
use crate::classify::is_probably_punctured_node as is_probably_punctured;
use super::*;
use crate::NoProgress;
use crate::params::Preset;
use crate::segment::{self, SegmentConfig};
use crate::trace;
use crate::types::{ContourElement, LabelMap, Palette, Region, SegmentStats, Segmentation};

// ---------------------------------------------------------------- helpers

fn logo_high() -> EngineParams {
    EngineParams::preset(Preset::ArtworkCrispHigh).unwrap()
}

fn node(x: f64, y: f64, kind: NodeKind) -> Node {
    Node { pos: Vec2::new(x, y), pos0: Vec2::new(x, y), kind, flags: 0 }
}

fn region(loop_nodes: Vec<u32>, spans: Vec<u32>, num_pixels: u32) -> Region {
    let elements = spans.into_iter().map(|span| ContourElement { other_region: None, flags: 0, span }).collect();
    Region { loop_nodes, elements, num_pixels, color: [0, 0, 0, 255], palette_index: -1, ..Default::default() }
}

/// Build a segmentation from rows of digits (one label per pixel).
fn seg_from_rows(rows: &[String]) -> Segmentation {
    let h = rows.len() as u32;
    let w = rows[0].len() as u32;
    let labels: Vec<i32> = rows.iter().flat_map(|r| r.bytes().map(|b| (b - b'0') as i32)).collect();
    let k = labels.iter().copied().max().unwrap() + 1;
    let mut segments = vec![SegmentStats { palette_index: -1, ..Default::default() }; k as usize];
    for &l in &labels {
        let s = &mut segments[l as usize];
        s.num_pixels += 1;
        let c = (l as f64 + 1.0) / (k as f64 + 1.0);
        s.color_sum = [s.color_sum[0] + c, s.color_sum[1] + c, s.color_sum[2] + c, s.color_sum[3] + 1.0];
    }
    Segmentation { labels: LabelMap { width: w, height: h, labels }, segments, palette: Palette::default() }
}

fn picture(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Vec<String> {
    (0..h).map(|y| (0..w).map(|x| (b'0' + f(x, y)) as char).collect()).collect()
}

fn smooth(g: &mut VectorGraph, params: &EngineParams, seed: u64) -> Vec<PhaseReport> {
    let img = RgbaImage::new(g.width, g.height);
    run_with_report(g, &img, params, seed, SmoothOptions::default(), &NoProgress).expect("smooth")
}

/// Random small graph: several jittered circular loops (one small, with air pressure; one
/// sharing the first loop's nodes in reverse, like the region on the other side), random
/// spans, punctures, breakpoints and, when `aa`, inversion flags and countdowns.
fn random_graph(seed: u64, aa: bool, exempt: bool) -> (VectorGraph, Vec<bool>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut g = VectorGraph { width: 40, height: 40, ..Default::default() };
    for ri in 0..3 {
        let k = rng.random_range(5..10);
        let (cx, cy) = (rng.random_range(10.0..30.0), rng.random_range(10.0..30.0));
        let rad = if ri == 1 { 1.5 } else { rng.random_range(3.0..6.0) };
        let first = g.nodes.len() as u32;
        for j in 0..k {
            let th = j as f64 / k as f64 * std::f64::consts::TAU;
            let mut n = node(cx + rad * th.cos(), cy + rad * th.sin(), NodeKind::Interior);
            n.pos.x += rng.random_range(-0.3..0.3);
            n.pos.y += rng.random_range(-0.3..0.3);
            if rng.random_bool(0.15) {
                n.kind = NodeKind::Hard;
            }
            if aa && rng.random_bool(0.3) {
                n.flags |= NODE_INVERSION_MASK;
            }
            if aa && rng.random_bool(0.3) {
                set_inversion_countdown(&mut n, rng.random_range(1..4));
            }
            g.nodes.push(n);
        }
        let loop_nodes: Vec<u32> = (first..first + k).collect();
        let spans = (0..k).map(|_| rng.random_range(1..4)).collect();
        let npix = if ri == 1 { 5 } else { 60 };
        let mut r = region(loop_nodes, spans, npix);
        for e in &mut r.elements {
            if rng.random_bool(0.2) {
                e.flags |= ELEM_PUNCTURED;
            }
        }
        g.regions.push(r);
    }
    // The outside of region 0 (shared nodes, reversed loop, small so it has air pressure too).
    let mut rev = g.regions[0].loop_nodes.clone();
    rev.reverse();
    let spans = (0..rev.len()).map(|_| rng.random_range(1..3)).collect();
    g.regions.push(region(rev, spans, 7));
    let breakpoint = g.nodes.iter().map(|n| exempt && n.kind != NodeKind::Interior).collect();
    (g, breakpoint)
}

fn weights(prior: PriorKind) -> PhaseWeights {
    PhaseWeights { prior, strength: 10.0, air_pressure: 5.0, inv_prior: 1.5, inv_meas: 1.5 }
}

/// Max-norm relative error of the analytic gradient against central differences.
fn gradient_rel_err(prior: PriorKind, tether: Tether, seed: u64, aa: bool, exempt: bool) -> f64 {
    let (mut g, breakpoint) = random_graph(seed, aa, exempt);
    let cons = vec![Constraint::Free; g.nodes.len()];
    let mut meas = tether;
    let mut p = Problem::new(&mut g, &mut meas, &cons, &breakpoint, weights(prior), aa, 0);
    let x = p.state();
    let ga = p.raw_gradient(&x);
    let h = 1e-6;
    let mut max_err: f64 = 0.0;
    let mut max_g: f64 = 0.0;
    for i in 0..x.len() {
        let mut xp = x.clone();
        xp[i] += h;
        let fp = p.raw_potential(&xp);
        xp[i] -= 2.0 * h;
        let fm = p.raw_potential(&xp);
        let fd = (fp - fm) / (2.0 * h);
        max_err = max_err.max((fd - ga[i]).abs());
        max_g = max_g.max(ga[i].abs());
    }
    max_err / max_g.max(1e-12)
}

/// Sum of |turning angle| over the interior nodes of a polyline.
fn total_turning(pts: &[Vec2]) -> f64 {
    pts.windows(3)
        .map(|w| {
            let (d1, d2) = (w[1] - w[0], w[2] - w[1]);
            d1.cross(d2).atan2(d1.dot(d2)).abs()
        })
        .sum()
}

// ---------------------------------------------------------------- priors and gradient

#[test]
fn gradient_matches_finite_differences() {
    let priors = [PriorKind::Quadratic, PriorKind::Angular { length_weight: 0.5 }, PriorKind::Angular { length_weight: 5.0 }];
    let mut worst: f64 = 0.0;
    for seed in 0..8 {
        for prior in priors {
            for tether in [Tether::Quadratic, Tether::Hinge] {
                for aa in [false, true] {
                    for exempt in [false, true] {
                        let e = gradient_rel_err(prior, tether, seed, aa, exempt);
                        assert!(e < 1e-5, "seed {seed} {prior:?} {tether:?} aa={aa} exempt={exempt}: rel err {e:e}");
                        worst = worst.max(e);
                    }
                }
            }
        }
    }
    eprintln!("worst gradient rel err {worst:e}");
}

#[test]
fn hinge_gradient_with_large_displacements() {
    // Move nodes well beyond the 0.7 px free zone so the hinge is active.
    let (mut g, bp) = random_graph(3, false, false);
    for (i, n) in g.nodes.iter_mut().enumerate() {
        n.pos0 = n.pos + Vec2::new(if i % 2 == 0 { 1.3 } else { -0.2 }, 0.9);
    }
    let cons = vec![Constraint::Free; g.nodes.len()];
    let mut meas = Tether::Hinge;
    let mut p = Problem::new(&mut g, &mut meas, &cons, &bp, weights(PriorKind::Quadratic), false, 0);
    let x = p.state();
    let ga = p.raw_gradient(&x);
    let h = 1e-6;
    for i in 0..x.len() {
        let mut xp = x.clone();
        xp[i] += h;
        let fp = p.raw_potential(&xp);
        xp[i] -= 2.0 * h;
        let fm = p.raw_potential(&xp);
        let fd = (fp - fm) / (2.0 * h);
        assert!((fd - ga[i]).abs() <= 1e-5 * ga[i].abs().max(1.0), "coord {i}: {fd} vs {}", ga[i]);
    }
}

#[test]
fn tether_type0_formula() {
    let mut g = VectorGraph { width: 10, height: 10, ..Default::default() };
    g.nodes.push(node(1.0, 2.0, NodeKind::Interior));
    g.nodes.push(node(5.0, 5.0, NodeKind::Interior));
    g.nodes[0].pos = Vec2::new(1.5, 1.0);
    let mut t = Tether::Quadratic;
    assert_eq!(t.potential(&g), 0.25 + 1.0);
    let mut grad = vec![Vec2::ZERO; 2];
    t.add_gradient(&g, &mut grad);
    assert_eq!(grad, vec![Vec2::new(1.0, -2.0), Vec2::ZERO]);
}

#[test]
fn angular_prior_values() {
    let (a, b) = (Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0));
    // Straight, equal spans: only the regulariser remains.
    let straight = prior::angular_potential(a, b, Vec2::new(2.0, 0.0), 1.0, 1.0, 5.0);
    assert!((straight - 0.001f64.sqrt()).abs() < 1e-15);
    // Right angle: sqrt(2.001); length term L·(l2/ce2 − l1/ce1)² with l2 = 2, ce2 = 1.
    let corner = prior::angular_potential(a, b, Vec2::new(1.0, 2.0), 1.0, 1.0, 0.5);
    assert!((corner - (0.5 + 2.001f64.sqrt())).abs() < 1e-12);
    assert!(PriorKind::from_code(1, 0.0).is_err());
    assert!(PriorKind::from_code(2, 0.0).is_err());
}

// ---------------------------------------------------------------- optimizer on a staircase

/// 20-step staircase from image corner (0,0) to (10,10), closed through corner (0,10).
fn staircase_graph() -> (VectorGraph, usize) {
    let mut g = VectorGraph { width: 10, height: 10, ..Default::default() };
    let mut loop_nodes = Vec::new();
    let mut spans = Vec::new();
    for s in 0..=20u32 {
        let (x, y) = (s.div_ceil(2) as f64, (s / 2) as f64);
        let corner = s == 0 || s == 20;
        g.nodes.push(node(x, y, if corner { NodeKind::Hard } else { NodeKind::Interior }));
        loop_nodes.push(s);
        spans.push(1);
    }
    g.nodes.push(node(0.0, 10.0, NodeKind::Hard));
    loop_nodes.push(21);
    spans.push(10);
    spans[0] = 10; // edge (0,10) → (0,0) ends at node 0
    g.regions.push(region(loop_nodes, spans, 55));
    g.validate().unwrap();
    (g, 21)
}

#[test]
fn staircase_gets_straighter_and_potential_is_monotone() {
    let (mut g, n_stair) = staircase_graph();
    let stair = |g: &VectorGraph| (0..n_stair).map(|i| g.nodes[i].pos).collect::<Vec<_>>();
    let before = total_turning(&stair(&g));
    let reports = smooth(&mut g, &logo_high(), 1);
    let after = total_turning(&stair(&g));
    eprintln!("staircase turning {before:.3} -> {after:.3} rad");
    assert!(after < 0.25 * before, "turning {before} -> {after}");
    assert_eq!(reports.len(), 3);
    for r in &reports {
        assert!(r.cg.iterations > 0);
        for w in r.cg.history.windows(2) {
            assert!(w[1] <= w[0] + 1e-12 * w[0].abs(), "phase {}: potential rose {} -> {}", r.phase, w[0], w[1]);
        }
        assert!(r.cg.history.last().unwrap() < r.cg.history.first().unwrap(), "phase {} made no progress", r.phase);
    }
    // Fixed endpoints (image corners) did not move; the border nodes stayed on their border.
    assert_eq!(g.nodes[0].pos, Vec2::new(0.0, 0.0));
    assert_eq!(g.nodes[20].pos, Vec2::new(10.0, 10.0));
    assert_eq!(g.nodes[21].pos, Vec2::new(0.0, 10.0));
    assert_eq!(g.nodes[1].pos.y, 0.0);
    assert_eq!(g.nodes[19].pos.x, 10.0);
    g.validate().unwrap();
    assert!((g.regions[0].area - g.loop_area(&g.regions[0])).abs() < 1e-12);
}

#[test]
fn junction_nodes_carry_the_prior_and_move_freely() {
    // Mark a mid-staircase node as a junction (`Hard`). By default it keeps its prior term and
    // moves like any interior node; only the opt-in option exempts it.
    let (mut g, n_stair) = staircase_graph();
    g.nodes[10].kind = NodeKind::Hard;
    let traced = g.clone();
    let cons = constraints(&g);
    let w = weights(PriorKind::Angular { length_weight: 0.5 });
    let pot = |exempt: bool| {
        let mut g = traced.clone();
        let bp: Vec<bool> = g.nodes.iter().map(|n| exempt && n.kind != NodeKind::Interior).collect();
        let mut meas = Tether::Quadratic;
        let mut p = Problem::new(&mut g, &mut meas, &cons, &bp, w, false, 0);
        let x = p.state();
        p.raw_potential(&x)
    };
    // The junction's own term (a 90° turn) is present by default and absent when exempt.
    assert!(pot(false) > pot(true) + 1.0);

    smooth(&mut g, &logo_high(), 1);
    assert_ne!(g.nodes[10].pos, g.nodes[10].pos0, "interior junction must move");
    let turn_at_10 = |g: &VectorGraph| total_turning(&[g.nodes[9].pos, g.nodes[10].pos, g.nodes[11].pos]);
    let default_turn = turn_at_10(&g);
    assert!(total_turning(&(0..n_stair).map(|i| g.nodes[i].pos).collect::<Vec<_>>()) < 1.6);

    let mut e = traced.clone();
    let img = RgbaImage::new(e.width, e.height);
    run_with_report(&mut e, &img, &logo_high(), 1, SmoothOptions { exempt_breakpoints: true, ..SmoothOptions::default() }, &NoProgress).unwrap();
    let exempt = turn_at_10(&e);
    assert_ne!(g, e, "the option must change the result");
    assert!(default_turn < exempt, "turning at the junction: default {default_turn} vs exempt {exempt}");
}

// ---------------------------------------------------------------- puncturing

#[test]
fn decision_tree_on_canonical_windows() {
    let pts = |v: [(f64, f64); 7]| v.map(|(x, y)| Vec2::new(x, y));
    let straight = pts([(0., 0.), (1., 0.), (2., 0.), (3., 0.), (4., 0.), (5., 0.), (6., 0.)]);
    let corner = pts([(0., 0.), (1., 0.), (2., 0.), (3., 0.), (3., 1.), (3., 2.), (3., 3.)]);
    let stair = pts([(0., 0.), (1., 0.), (1., 1.), (2., 1.), (2., 2.), (3., 2.), (3., 3.)]);
    assert!(!is_probably_punctured(&corner_features(&straight)));
    let f = corner_features(&corner);
    assert_eq!(f[6], 2.0);
    assert_eq!(f[15], 1.0);
    assert!(is_probably_punctured(&f));
    assert!(!is_probably_punctured(&corner_features(&stair)));
}

/// Element flags of region `r` keyed by traced position of the element's end node.
fn punctured_positions(g: &VectorGraph, r: usize) -> Vec<(f64, f64)> {
    let reg = &g.regions[r];
    reg.loop_nodes
        .iter()
        .zip(&reg.elements)
        .filter(|(_, e)| e.flags & ELEM_PUNCTURED != 0)
        .map(|(&n, _)| (g.nodes[n as usize].pos0.x, g.nodes[n as usize].pos0.y))
        .collect()
}

#[test]
fn right_angle_corners_are_punctured_staircase_is_not() {
    // L-shaped region (label 1) in a 28×28 background.
    let l_shape = picture(28, 28, |x, y| u8::from((4..22).contains(&x) && (4..11).contains(&y) || (4..11).contains(&x) && (4..22).contains(&y)));
    let seg = seg_from_rows(&l_shape);
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    let reports = smooth(&mut g, &logo_high(), 7);
    g.validate().unwrap();
    assert!(reports[1].punctured > 0);
    let p = punctured_positions(&g, 1);
    for corner in [(4.0, 4.0), (22.0, 4.0), (22.0, 11.0), (11.0, 22.0), (4.0, 22.0), (11.0, 11.0)] {
        assert!(p.contains(&corner), "corner {corner:?} not punctured; punctured: {p:?}");
    }
    assert_eq!(p.len(), 6, "only the six corners are punctured: {p:?}");
    for (r, reg) in g.regions.iter().enumerate() {
        for (&n, e) in reg.loop_nodes.iter().zip(&reg.elements) {
            if e.flags & ELEM_PUNCTURED != 0 {
                assert_eq!(g.nodes[n as usize].kind, NodeKind::Hard, "region {r}");
            }
        }
    }

    // Without the flag nothing is punctured.
    let mut params = logo_high();
    params.do_puncture_corners = [false; 3];
    let mut g2 = trace::run(&seg, false, &NoProgress).unwrap();
    smooth(&mut g2, &params, 7);
    assert!(g2.regions.iter().all(|r| r.elements.iter().all(|e| e.flags & ELEM_PUNCTURED == 0)));

    // A 45° staircase edge (top-left triangle x + y < 28) is not punctured away from the border.
    let tri = picture(28, 28, |x, y| u8::from(x + y < 28));
    let seg = seg_from_rows(&tri);
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    smooth(&mut g, &logo_high(), 7);
    g.validate().unwrap();
    for r in 0..g.regions.len() {
        for (x, y) in punctured_positions(&g, r) {
            let interior = x > 3.0 && y > 3.0 && x < 25.0 && y < 25.0;
            assert!(!interior, "staircase node ({x}, {y}) punctured in region {r}");
        }
    }
}

// ---------------------------------------------------------------- full pipeline

/// Two-colour 64×64 logo: dark disc plus a bar on white.
fn logo_image() -> RgbaImage {
    let mut img = RgbaImage::filled(64, 64, [255, 255, 255, 255]);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let (dx, dy) = (x as f64 + 0.5 - 30.0, y as f64 + 0.5 - 28.0);
            let disc = dx * dx + dy * dy < 17.0 * 17.0;
            let bar = (8..56).contains(&x) && (50..58).contains(&y);
            if disc || bar {
                img.set(x, y, [20, 40, 140, 255]);
            }
        }
    }
    img
}

fn logo_graph(params: &EngineParams) -> (RgbaImage, VectorGraph) {
    let img = logo_image();
    let cfg = SegmentConfig {
        anti_aliased: false,
        fixed_palette: false,
        aa_rejection: false,
        cluster_colors: false,
        for_classification: false,
    };
    let seg = segment::run(&img, None, params, &cfg, &NoProgress).unwrap();
    let g = trace::run(&seg, false, &NoProgress).unwrap();
    g.validate().unwrap();
    (img, g)
}

fn assert_on_border(g: &VectorGraph) {
    let (w, h) = (g.width as f64, g.height as f64);
    for (k, n) in g.nodes.iter().enumerate() {
        let (p, p0) = (n.pos, n.pos0);
        if p0.x == 0.0 || p0.x == w {
            assert_eq!(p.x, p0.x, "node {k}");
        }
        if p0.y == 0.0 || p0.y == h {
            assert_eq!(p.y, p0.y, "node {k}");
        }
        assert!((0.0..=w).contains(&p.x) && (0.0..=h).contains(&p.y), "node {k} left the image: {p:?}");
    }
}

#[test]
fn logo_high_on_synthetic_logo() {
    let params = logo_high();
    let (img, mut g) = logo_graph(&params);
    let traced = g.clone();
    let t = Instant::now();
    let reports = run_with_report(&mut g, &img, &params, 0, SmoothOptions::default(), &NoProgress).unwrap();
    let dt = t.elapsed();
    let iters: Vec<u32> = reports.iter().map(|r| r.cg.iterations).collect();
    let evals: u64 = reports.iter().map(|r| r.cg.evaluations).sum();
    eprintln!(
        "logo 64x64: {} nodes, {} regions, iterations {iters:?}, {evals} evaluations, punctured {}, {dt:?}",
        g.nodes.len(),
        g.regions.len(),
        reports[1].punctured
    );
    g.validate().unwrap();
    assert_on_border(&g);
    assert_ne!(g, traced, "nothing moved");
    // Determinism.
    let mut g2 = traced.clone();
    run(&mut g2, &img, &params, 0, &NoProgress).unwrap();
    assert_eq!(g, g2);
}

#[test]
fn bordered_graph_border_nodes_stay_on_border() {
    // Three vertical stripes: every stripe boundary meets the top and bottom border.
    let stripes = picture(30, 20, |x, y| if x < 9 { 0 } else if x < 19 + (y % 3) { 1 } else { 2 });
    let seg = seg_from_rows(&stripes);
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    assert!(g.nodes.iter().any(|n| n.kind == NodeKind::Border));
    smooth(&mut g, &logo_high(), 0);
    g.validate().unwrap();
    assert_on_border(&g);
}

#[test]
fn anti_aliased_tether_run_is_seeded_and_deterministic() {
    let mut params = logo_high();
    params.is_anti_aliased = true;
    params.measurement_types = [0, 0, 0];
    params.phases.iter_mut().for_each(|s| s.cg_line_search_type = 5);
    let (img, traced) = logo_graph(&logo_high());
    let go = |seed| {
        let mut g = traced.clone();
        run(&mut g, &img, &params, seed, &NoProgress).unwrap();
        g
    };
    let (a, b, c) = (go(5), go(5), go(6));
    assert_eq!(a, b);
    assert_ne!(a, c);
    a.validate().unwrap();
    assert_on_border(&a);
}

#[test]
fn invalid_codes_are_rejected() {
    let (img, g) = logo_graph(&logo_high());
    let check = |f: &dyn Fn(&mut EngineParams)| {
        let mut p = logo_high();
        f(&mut p);
        let mut g = g.clone();
        let before = g.clone();
        assert!(matches!(run(&mut g, &img, &p, 0, &NoProgress), Err(Error::InvalidParameter(_))));
        assert_eq!(g, before, "graph must be untouched on a parameter error");
    };
    check(&|p| p.prior_types[2] = 1);
    check(&|p| p.prior_types[0] = 2);
    check(&|p| p.measurement_types[1] = 3);
    check(&|p| p.phases[1].cg_line_search_type = 1);
    check(&|p| p.phases[0].cg_line_search_type = 3);
    // A disabled phase is not validated.
    let mut p = logo_high();
    p.is_enabled[2] = false;
    p.prior_types[2] = 1;
    let mut g2 = g.clone();
    assert!(run(&mut g2, &img, &p, 0, &NoProgress).is_ok());
}

#[test]
fn cancellation() {
    struct Stop;
    impl Progress for Stop {
        fn report(&self, _: Stage, f: f32) -> bool {
            f < 0.1
        }
    }
    let (img, mut g) = logo_graph(&logo_high());
    assert!(matches!(run(&mut g, &img, &logo_high(), 0, &Stop), Err(Error::Cancelled)));
}

#[test]
#[ignore = "timing on the sailboat fixture; run with --ignored --nocapture"]
fn sailboat_timing() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/sailboat.png");
    let img = crate::io::load_image(path).unwrap();
    let params = logo_high();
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
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    let t = Instant::now();
    let reports = run_with_report(&mut g, &img, &params, 0, SmoothOptions::default(), &NoProgress).unwrap();
    let dt = t.elapsed();
    let iters: Vec<u32> = reports.iter().map(|r| r.cg.iterations).collect();
    let evals: u64 = reports.iter().map(|r| r.cg.evaluations).sum();
    eprintln!(
        "sailboat {}x{}: {} nodes, {} regions, iterations {iters:?}, {evals} evaluations, punctured {}, smooth {dt:?}",
        img.width,
        img.height,
        g.nodes.len(),
        g.regions.len(),
        reports[1].punctured
    );
    g.validate().unwrap();
    assert_on_border(&g);
}

#[test]
fn constraints_classification() {
    let mut g = VectorGraph { width: 10, height: 8, ..Default::default() };
    for (x, y) in [(0.0, 0.0), (0.0, 3.0), (10.0, 3.0), (4.0, 0.0), (4.0, 8.0), (1.0, 4.0), (5.0, 4.0), (8.95, 4.0)] {
        g.nodes.push(node(x, y, NodeKind::Interior));
    }
    let c = constraints(&g);
    assert_eq!(c[0], Constraint::Corner(Vec2::new(0.0, 0.0)));
    assert_eq!(c[1], Constraint::VerticalBorder(0.0));
    assert_eq!(c[2], Constraint::VerticalBorder(10.0));
    assert_eq!(c[3], Constraint::HorizontalBorder(0.0));
    assert_eq!(c[4], Constraint::HorizontalBorder(8.0));
    assert_eq!(c[5], Constraint::Margin);
    assert_eq!(c[6], Constraint::Free);
    assert_eq!(c[7], Constraint::Margin);
}

