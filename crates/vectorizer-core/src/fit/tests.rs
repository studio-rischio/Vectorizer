//! Tests for the Bézier fitter.

use std::time::Instant;

use super::*;
use crate::NoProgress;
use crate::params::Preset;
use crate::segment::{self, SegmentConfig};
use crate::trace;
use crate::types::{ContourElement, LabelMap, Node, Palette, Region, RgbaImage, SegmentStats, Segmentation};

fn logo_high() -> EngineParams {
    EngineParams::preset(Preset::ArtworkCrispHigh).expect("preset")
}

/// A single-region graph from a closed polyline (clockwise on screen) with the given kinds.
fn polygon_graph(pts: &[(Vec2, NodeKind)]) -> VectorGraph {
    let nodes = pts.iter().map(|&(p, kind)| Node { pos: p, pos0: p, kind, flags: 0 }).collect();
    let n = pts.len();
    let mut g = VectorGraph { width: 1000, height: 1000, nodes, regions: Vec::new() };
    let r = Region {
        loop_nodes: (0..n as NodeId).collect(),
        elements: vec![ContourElement { span: 1, ..Default::default() }; n],
        ..Default::default()
    };
    g.regions.push(r);
    g.regions[0].area = g.loop_area(&g.regions[0]);
    g.validate().expect("valid polygon");
    g
}

/// Position of a curve's start and end control points.
fn ends(g: &VectorGraph, c: &Curve) -> (Vec2, Vec2) {
    (g.node(c.from_node()).pos, g.node(c.to_node()).pos)
}

fn eval_curve(g: &VectorGraph, c: &Curve, t: f64) -> Vec2 {
    let (p0, p3) = ends(g, c);
    match *c {
        Curve::Line { .. } => p0 + (p3 - p0) * t,
        Curve::Cubic { c1, c2, .. } => eval_cubic(p0, c1, c2, p3, t),
    }
}

/// The curves cover the loop exactly once, in loop order, chained (`to` = next `from`,
/// cyclically), and no curve passes through a breakpoint node.
fn check_coverage(g: &VectorGraph, ri: usize) {
    let r = &g.regions[ri];
    let lp = &r.loop_nodes;
    let n = lp.len();
    assert!(!r.curves.is_empty(), "region {ri}: no curves");
    let first = r.curves[0].from_node();
    let mut p = lp.iter().position(|&x| x == first).expect("first curve starts on the loop");
    let mut steps = 0;
    for (k, c) in r.curves.iter().enumerate() {
        assert_eq!(lp[p % n], c.from_node(), "region {ri} curve {k}: from");
        let next = &r.curves[(k + 1) % r.curves.len()];
        assert_eq!(c.to_node(), next.from_node(), "region {ri} curve {k}: chain");
        loop {
            p += 1;
            steps += 1;
            assert!(steps <= n, "region {ri}: curves overrun the loop");
            let node = lp[p % n];
            if node == c.to_node() {
                break;
            }
            assert_eq!(g.node(node).kind, NodeKind::Interior, "region {ri} curve {k} crosses breakpoint {node}");
        }
    }
    assert_eq!(steps, n, "region {ri}: curves cover {steps} of {n} edges");
}

// ---------------------------------------------------------------- span fit and schedule

#[test]
fn collinear_data_gives_flat_cubic() {
    let pts: Vec<Vec2> = (0..=10).map(|i| Vec2::new(3.0 + i as f64, 7.0 + 2.0 * i as f64)).collect();
    let f = fit_span(&pts);
    assert_eq!(f.interior, 9);
    assert!(f.sse < 1e-6, "sse {}", f.sse);
    assert!(is_straight(&f));
}

#[test]
fn model_selection_by_interior_count() {
    let arc = |m: usize| -> Vec<Vec2> {
        (0..m + 2).map(|i| {
            let a = i as f64 / (m + 1) as f64 * 1.5;
            Vec2::new(10.0 * a.cos(), 10.0 * a.sin())
        })
        .collect()
    };
    // m = 0: zero cost.
    assert_eq!(fit_span(&arc(0)).sse, 0.0);
    // m = 1, 2: chord, cost = first point's residual only (intentional).
    for m in [1, 2] {
        let pts = arc(m);
        let f = fit_span(&pts);
        assert_eq!(f.c1, pts[0] * 0.75 + pts[m + 1] * 0.25);
        let t0 = (pts[1] - pts[0]).norm() / (0..=m).map(|k| (pts[k + 1] - pts[k]).norm()).sum::<f64>();
        let e = pts[0] * (1.0 - t0) + pts[m + 1] * t0 - pts[1];
        assert!((f.sse - e.norm2()).abs() < 1e-12);
    }
    // m = 3: degree-elevated quadratic, so 3P1 − P0 = 3P2 − P3 (both equal 2·Q1).
    let pts = arc(3);
    let f = fit_span(&pts);
    let d = (f.c1 * 3.0 - f.p0) - (f.c2 * 3.0 - f.p3);
    assert!(d.norm() < 1e-9, "not an elevated quadratic: {d:?}");
    // m ≥ 4: a true cubic fits a quarter-ish arc closely.
    let f = fit_span(&arc(20));
    assert!(f.sse < 0.05, "sse {}", f.sse);
}

#[test]
fn annealing_matches_notes_formula() {
    let (init, fin) = (1e-8, 0.5);
    let s = anneal_schedule(20, init, fin);
    assert_eq!(s.len(), 20);
    let ratio = f64::from((((fin / init).ln() / 10.0) as f32).exp());
    assert!((ratio - 5e7f64.powf(0.1)).abs() < 1e-5);
    assert_eq!(s[0], init);
    for j in 1..=10 {
        assert_eq!(s[j], s[j - 1] * ratio, "pass {j}");
        let closed = init * ratio.powi(j as i32);
        assert!((s[j] - closed).abs() <= 1e-12 * closed);
    }
    assert!((s[10] - fin).abs() < 1e-5 * fin, "thresh_10 = {}", s[10]);
    for (j, &v) in s.iter().enumerate().skip(11) {
        assert_eq!(v, fin, "pass {j}");
    }
    // Odd M: passes j with j − 1 < M/2 ramp, the rest hold `final`.
    let s = anneal_schedule(7, 1e-4, 0.01);
    let r = f64::from((((0.01f64 / 1e-4).ln() / 3.5) as f32).exp());
    for j in 0..=4 {
        let closed = 1e-4 * r.powi(j);
        assert!((s[j as usize] - closed).abs() <= 1e-12 * closed);
    }
    assert_eq!(&s[5..], &[0.01, 0.01]);
    assert!(anneal_schedule(0, 1e-8, 0.5).is_empty());
}

#[test]
fn segment_run_tiles_the_run() {
    let pts: Vec<Vec2> = (0..60).map(|i| Vec2::new(i as f64, if i % 7 == 0 { 1.0 } else { 0.0 })).collect();
    let frags = segment_run(&pts, &anneal_schedule(20, 1e-8, 0.5));
    let mut next = 0;
    for &(s, l) in &frags {
        assert_eq!(s, next);
        assert!(l >= 1);
        next = s + l;
    }
    assert_eq!(next, pts.len() - 1);
}

// ---------------------------------------------------------------- whole-graph tests

#[test]
fn circle_fits_with_few_accurate_curves() {
    let (c, rad) = (Vec2::new(150.0, 150.0), 100.0);
    let pts: Vec<(Vec2, NodeKind)> = (0..1000)
        .map(|i| {
            let a = i as f64 / 1000.0 * std::f64::consts::TAU;
            (c + Vec2::new(a.cos(), a.sin()) * rad, NodeKind::Interior)
        })
        .collect();
    let mut g = polygon_graph(&pts);
    run(&mut g, &logo_high(), &NoProgress).unwrap();
    check_coverage(&g, 0);
    let curves = &g.regions[0].curves;
    assert!(curves.len() <= 8, "{} curves", curves.len());
    assert!(curves.iter().all(|c| matches!(c, Curve::Cubic { .. })));
    // Closed run starts at the lowest node id.
    assert_eq!(curves[0].from_node(), 0);
    // Max deviation: curve samples from the circle, and data points from the curves.
    let samples: Vec<Vec2> =
        curves.iter().flat_map(|cv| (0..=400).map(|k| eval_curve(&g, cv, k as f64 / 400.0)).collect::<Vec<_>>()).collect();
    let radial = samples.iter().map(|p| ((*p - c).norm() - rad).abs()).fold(0.0, f64::max);
    let data = pts.iter().map(|(p, _)| samples.iter().map(|s| (*s - *p).norm()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    eprintln!("circle: {} curves, radial err {radial:.4}, data err {data:.4}", curves.len());
    assert!(radial < 0.5 && data < 0.5, "radial {radial}, data {data}");
}

/// Axis-aligned 20-px square with a node on every lattice point and 4 Hard corners.
fn dense_square() -> (VectorGraph, usize) {
    let side = 20;
    let corner = |i: usize| if i % side == 0 { NodeKind::Hard } else { NodeKind::Interior };
    // Clockwise on screen: top edge left→right, right edge down, bottom right→left, left up.
    let pts: Vec<(Vec2, NodeKind)> = (0..4 * side)
        .map(|i| {
            let (k, s) = (i / side, (i % side) as f64);
            let p = match k {
                0 => Vec2::new(10.0 + s, 10.0),
                1 => Vec2::new(30.0, 10.0 + s),
                2 => Vec2::new(30.0 - s, 30.0),
                _ => Vec2::new(10.0, 30.0 - s),
            };
            (p, corner(i))
        })
        .collect();
    (polygon_graph(&pts), side)
}

/// Default: each side is one run between Hard corners with 19 collinear interior
/// points. Every merge raises the SSE by ~0 (< any threshold), so each run collapses to one
/// fragment, which is fitted as a (flat) cubic, never a line. Expect 4 flat cubics, corner to corner.
#[test]
fn square_gives_four_flat_cubics_by_default() {
    let (mut g, side) = dense_square();
    run(&mut g, &logo_high(), &NoProgress).unwrap();
    check_coverage(&g, 0);
    let curves = g.regions[0].curves.clone();
    assert_eq!(curves.len(), 4, "{curves:?}");
    for (k, c) in curves.iter().enumerate() {
        let (from, to) = ((k * side) as NodeId, (((k + 1) % 4) * side) as NodeId);
        let Curve::Cubic { from: f, to: t, c1, c2 } = *c else { panic!("curve {k} is not a cubic: {c:?}") };
        assert_eq!((f, t), (from, to));
        let (p0, p3) = (g.node(from).pos, g.node(to).pos);
        let fit = SpanFit { p0, c1, c2, p3, sse: 0.0, interior: side - 1 };
        assert!(is_straight(&fit), "curve {k} not flat: {c:?}");
    }
}

/// A side with exactly 1–2 interior points is the chord-as-cubic (¾/¼ control points), still a
/// cubic by default; with no interior point it is a line.
#[test]
fn chord_spans_stay_cubic_by_default() {
    // Triangle-ish loop: Hard nodes at 0, 3, 5; 0→3 has 2 interior points, 3→5 one, 5→0 none.
    let pts = [
        (Vec2::new(0.0, 0.0), NodeKind::Hard),
        (Vec2::new(3.0, 0.5), NodeKind::Interior),
        (Vec2::new(6.0, 0.0), NodeKind::Interior),
        (Vec2::new(9.0, 0.0), NodeKind::Hard),
        (Vec2::new(9.0, 4.0), NodeKind::Interior),
        (Vec2::new(9.0, 9.0), NodeKind::Hard),
    ];
    let mut g = polygon_graph(&pts);
    run(&mut g, &logo_high(), &NoProgress).unwrap();
    check_coverage(&g, 0);
    let p = |i: usize| pts[i].0;
    let cs = &g.regions[0].curves;
    assert_eq!(cs.len(), 3, "{cs:?}");
    assert!(cs.contains(&Curve::Cubic { from: 0, to: 3, c1: p(0) * 0.75 + p(3) * 0.25, c2: p(0) * 0.25 + p(3) * 0.75 }));
    assert!(cs.contains(&Curve::Cubic { from: 3, to: 5, c1: p(3) * 0.75 + p(5) * 0.25, c2: p(3) * 0.25 + p(5) * 0.75 }));
    assert!(cs.contains(&Curve::Line { from: 5, to: 0 }));
    // With the simplify toggle the chord spans become lines.
    run_with(&mut g, &logo_high(), FitOptions { simplify_straight_cubics: true }, &NoProgress).unwrap();
    assert!(g.regions[0].curves.iter().all(|c| matches!(c, Curve::Line { .. })));
}

#[test]
fn square_gives_four_lines_when_simplifying() {
    let (mut g, side) = dense_square();
    run_with(&mut g, &logo_high(), FitOptions { simplify_straight_cubics: true }, &NoProgress).unwrap();
    check_coverage(&g, 0);
    let curves = &g.regions[0].curves;
    assert_eq!(curves.len(), 4, "{curves:?}");
    for (k, c) in curves.iter().enumerate() {
        assert_eq!(*c, Curve::Line { from: (k * side) as NodeId, to: (((k + 1) % 4) * side) as NodeId });
    }
}

#[test]
fn punctured_flag_is_a_breakpoint() {
    // A circle with one punctured node: curves must start/end there.
    let pts: Vec<(Vec2, NodeKind)> = (0..200)
        .map(|i| {
            let a = i as f64 / 200.0 * std::f64::consts::TAU;
            (Vec2::new(50.0 + 30.0 * a.cos(), 50.0 + 30.0 * a.sin()), NodeKind::Interior)
        })
        .collect();
    let mut g = polygon_graph(&pts);
    g.regions[0].elements[77].flags |= 1;
    run(&mut g, &logo_high(), &NoProgress).unwrap();
    let r = &g.regions[0];
    assert!(r.curves.iter().any(|c| c.to_node() == 77));
    assert!(r.curves.iter().any(|c| c.from_node() == 77));
}

/// Row-major labels → segmentation (labels 0..k).
fn seg_from(w: u32, h: u32, labels: Vec<i32>) -> Segmentation {
    let k = labels.iter().copied().max().unwrap() + 1;
    let mut segments = vec![SegmentStats { palette_index: -1, ..Default::default() }; k as usize];
    for &l in &labels {
        let s = &mut segments[l as usize];
        s.num_pixels += 1;
        for (i, v) in s.color_sum.iter_mut().enumerate() {
            *v += if i == 3 { 1.0 } else { l as f64 / k as f64 };
        }
    }
    Segmentation { labels: LabelMap { width: w, height: h, labels }, segments, palette: Palette::default() }
}

#[test]
fn shared_runs_are_mirrored_bit_identically() {
    // Two regions split by a wavy vertical boundary, plus a rectangle straddling it lower down
    // (gives interior junctions).
    let (w, h) = (48u32, 48u32);
    let mut labels = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let b = 20.0 + 6.0 * (y as f64 / 6.0).sin();
            let l = if (36..42).contains(&y) && (14..30).contains(&x) { 2 } else if (x as f64) < b { 0 } else { 1 };
            labels.push(l);
        }
    }
    let seg = seg_from(w, h, labels);
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    g.validate().unwrap();
    run(&mut g, &logo_high(), &NoProgress).unwrap();
    for ri in 0..g.regions.len() {
        check_coverage(&g, ri);
    }
    let mirror = |c: &Curve| match *c {
        Curve::Line { from, to } => Curve::Line { from: to, to: from },
        Curve::Cubic { from, to, c1, c2 } => Curve::Cubic { from: to, to: from, c1: c2, c2: c1 },
    };
    let mut matched_cubics = 0;
    for a in 0..g.regions.len() {
        for b in 0..g.regions.len() {
            if a == b {
                continue;
            }
            for c in &g.regions[a].curves {
                // Any curve of `b` with the reversed end pair must be the exact mirror.
                for d in &g.regions[b].curves {
                    if d.from_node() == c.to_node() && d.to_node() == c.from_node() {
                        assert_eq!(*d, mirror(c), "regions {a}/{b}");
                        if matches!(c, Curve::Cubic { .. }) {
                            matched_cubics += 1;
                        }
                    }
                }
            }
        }
    }
    // Every curve of region 1 on its boundary with region 0 has a mirror in region 0.
    let r1 = &g.regions[1];
    let lp = &r1.loop_nodes;
    let n = lp.len();
    for c in &r1.curves {
        let p = lp.iter().position(|&x| x == c.from_node()).unwrap();
        if r1.elements[(p + 1) % n].other_region == Some(0) {
            assert!(g.regions[0].curves.contains(&mirror(c)), "unmatched shared curve {c:?}");
        }
    }
    assert!(matched_cubics >= 2, "only {matched_cubics} shared cubics");
}

/// 64×64 two-colour logo: a ring and a bar on a white background.
fn logo_image() -> RgbaImage {
    let mut img = RgbaImage::filled(64, 64, [255, 255, 255, 255]);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let (dx, dy) = (x as f64 - 30.5, y as f64 - 28.5);
            let r = (dx * dx + dy * dy).sqrt();
            let ring = (12.0..20.0).contains(&r);
            let bar = (48..56).contains(&y) && (8..58).contains(&x);
            if ring || bar {
                img.set(x, y, [200, 30, 40, 255]);
            }
        }
    }
    img
}

fn logo_pipeline(params: &EngineParams) -> VectorGraph {
    let cfg = SegmentConfig { anti_aliased: false, fixed_palette: false, aa_rejection: false, cluster_colors: false, for_classification: false };
    let seg = segment::run(&logo_image(), None, params, &cfg, &NoProgress).unwrap();
    trace::run(&seg, false, &NoProgress).unwrap()
}

#[test]
fn logo_covers_every_loop_and_is_deterministic() {
    let params = logo_high();
    let g0 = logo_pipeline(&params);
    let mut g = g0.clone();
    let t = Instant::now();
    run(&mut g, &params, &NoProgress).unwrap();
    let el = t.elapsed();
    let total: usize = g.regions.iter().map(|r| r.curves.len()).sum();
    let cubics: usize = g.regions.iter().flat_map(|r| &r.curves).filter(|c| matches!(c, Curve::Cubic { .. })).count();
    eprintln!("logo: {} regions, {total} curves ({cubics} cubic), fit {el:?}", g.regions.len());
    assert!(g.regions.len() >= 3);
    assert!(cubics > 0);
    for ri in 0..g.regions.len() {
        if g.regions[ri].loop_nodes.len() >= 3 {
            check_coverage(&g, ri);
        }
    }
    // Deterministic, and idempotent on an already-fitted graph.
    let mut g2 = g0.clone();
    run(&mut g2, &params, &NoProgress).unwrap();
    assert_eq!(g, g2);
    run(&mut g2, &params, &NoProgress).unwrap();
    assert_eq!(g, g2);
}

#[test]
fn cancellation_is_reported() {
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, _: f32) -> bool {
            false
        }
    }
    let mut g = logo_pipeline(&logo_high());
    assert!(matches!(run(&mut g, &logo_high(), &Cancel), Err(Error::Cancelled)));
}

/// Timing on the sailboat fixture: palette (k = 4) → fixed-palette segment → trace → fit.
/// Run with `cargo test --release -p vectorizer-core fit::tests::sailboat_timing -- --ignored --nocapture`.
#[test]
#[ignore]
fn sailboat_timing() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/sailboat.png");
    let img = crate::io::load_image(path).unwrap();
    let params = logo_high();
    let t = Instant::now();
    let cands = crate::palette::find_palettes(&img, &params, 0, &NoProgress).unwrap();
    let pal = cands.iter().find(|c| c.palette.len() == 4).unwrap().palette.clone();
    let t_pal = t.elapsed();
    let cfg = SegmentConfig { anti_aliased: false, fixed_palette: true, aa_rejection: false, cluster_colors: false, for_classification: false };
    let t = Instant::now();
    let seg = segment::run(&img, Some(&pal), &params, &cfg, &NoProgress).unwrap();
    let t_seg = t.elapsed();
    let t = Instant::now();
    let mut g = trace::run(&seg, false, &NoProgress).unwrap();
    let t_trace = t.elapsed();
    let t = Instant::now();
    run(&mut g, &params, &NoProgress).unwrap();
    let t_fit = t.elapsed();
    let total: usize = g.regions.iter().map(|r| r.curves.len()).sum();
    let cubics: usize = g.regions.iter().flat_map(|r| &r.curves).filter(|c| matches!(c, Curve::Cubic { .. })).count();
    let nodes: usize = g.regions.iter().map(|r| r.loop_nodes.len()).sum();
    let mut gs = g.clone();
    run_with(&mut gs, &params, FitOptions { simplify_straight_cubics: true }, &NoProgress).unwrap();
    let s_total: usize = gs.regions.iter().map(|r| r.curves.len()).sum();
    let s_cubics: usize = gs.regions.iter().flat_map(|r| &r.curves).filter(|c| matches!(c, Curve::Cubic { .. })).count();
    eprintln!("sailboat simplify_straight_cubics: {s_total} curves ({s_cubics} cubic, {} line)", s_total - s_cubics);
    eprintln!(
        "sailboat {}x{}: {} regions, {nodes} loop nodes, {total} curves ({cubics} cubic); palette {t_pal:?}, segment {t_seg:?}, trace {t_trace:?}, fit {t_fit:?}",
        img.width,
        img.height,
        g.regions.len()
    );
    for ri in 0..g.regions.len() {
        if g.regions[ri].loop_nodes.len() >= 3 {
            check_coverage(&g, ri);
        }
    }
}
