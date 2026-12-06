//! Synthetic tests for the boundary tracer.

use std::collections::{HashMap, HashSet, VecDeque};

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::*;
use crate::NoProgress;
use crate::types::{LabelMap, NodeId, Palette, SegmentStats};

/// Build a segmentation from a row-major label slice (labels must be 0..k, k = max + 1).
fn seg_from(w: u32, h: u32, labels: &[i32]) -> Segmentation {
    assert_eq!(labels.len(), (w * h) as usize);
    let k = labels.iter().copied().max().unwrap_or(-1) + 1;
    let mut segments = vec![SegmentStats { palette_index: -1, ..Default::default() }; k as usize];
    for &l in labels {
        if l >= 0 {
            let s = &mut segments[l as usize];
            s.num_pixels += 1;
            let c = (l as f64 + 1.0) / (k as f64 + 1.0);
            for (i, v) in s.color_sum.iter_mut().enumerate() {
                *v += if i == 3 { 1.0 } else { c };
            }
        }
    }
    Segmentation {
        labels: LabelMap { width: w, height: h, labels: labels.to_vec() },
        segments,
        palette: Palette::default(),
    }
}

/// Parse a picture: one row per line, one digit (label) per pixel.
fn seg_from_rows(rows: &[&str]) -> Segmentation {
    let h = rows.len() as u32;
    let w = rows[0].len() as u32;
    let labels: Vec<i32> = rows.iter().flat_map(|r| r.bytes().map(|b| (b - b'0') as i32)).collect();
    seg_from(w, h, &labels)
}

fn trace(seg: &Segmentation, anti_aliased: bool) -> VectorGraph {
    let g = run(seg, anti_aliased, &NoProgress).expect("trace");
    g.validate().expect("validate");
    check_structure(&g, seg);
    g
}

fn pos(g: &VectorGraph, id: NodeId) -> (f64, f64) {
    let p = g.node(id).pos;
    (p.x, p.y)
}

fn loop_coords(g: &VectorGraph, r: usize) -> Vec<(f64, f64)> {
    g.regions[r].loop_nodes.iter().map(|&n| pos(g, n)).collect()
}

/// Directed edge `(from, to)` → every `(region, other_region)` that traverses it.
type EdgeMap = HashMap<(NodeId, NodeId), Vec<(usize, Option<RegionId>)>>;

/// Directed edges of every loop.
fn directed_edges(g: &VectorGraph) -> EdgeMap {
    let mut m: HashMap<_, Vec<_>> = HashMap::new();
    for (r, reg) in g.regions.iter().enumerate() {
        let n = reg.loop_nodes.len();
        for i in 0..n {
            let a = reg.loop_nodes[(i + n - 1) % n];
            let b = reg.loop_nodes[i];
            m.entry((a, b)).or_default().push((r, reg.elements[i].other_region));
        }
    }
    m
}

/// Invariants beyond `validate()`: reciprocal `other_region`, spans, stored area, node usage.
fn check_structure(g: &VectorGraph, seg: &Segmentation) {
    let edges = directed_edges(g);
    for (&(a, b), owners) in &edges {
        for &(r, other) in owners {
            assert_ne!(a, b, "region {r}: degenerate edge");
            let Some(s) = other else { continue };
            assert_ne!(s as usize, r);
            match edges.get(&(b, a)).and_then(|v| v.iter().find(|&&(q, _)| q == s as usize)) {
                Some(&(_, back)) => assert_eq!(back, Some(r as RegionId), "edge {a}->{b} of region {r}"),
                // Missing reverse edge: r lies in a hole of s, which only traces its outer loop.
                None => assert_eq!(g.regions[r].enclosing, Some(s), "edge {a}->{b} of region {r} vs {s}"),
            }
        }
    }
    let dense = trace_dense(seg, &NoProgress).unwrap();
    let mut used = HashSet::new();
    for (r, reg) in g.regions.iter().enumerate() {
        let total: u32 = reg.elements.iter().map(|e| e.span).sum();
        assert_eq!(total as usize, dense.loops[r].len(), "region {r}: spans");
        assert_eq!(reg.area, g.loop_area(reg));
        assert_eq!(reg.num_pixels, seg.segments[r].num_pixels);
        assert_eq!(reg.color, seg.segment_color(r));
        used.extend(reg.loop_nodes.iter().copied());
    }
    assert_eq!(used.len(), g.nodes.len(), "every surviving node is on some loop");
    for n in &g.nodes {
        let on_x = n.pos.x == 0.0 || n.pos.x == g.width as f64;
        let on_y = n.pos.y == 0.0 || n.pos.y == g.height as f64;
        match n.kind {
            NodeKind::Border => assert!(on_x ^ on_y),
            NodeKind::Interior => assert!(!on_x && !on_y),
            NodeKind::Hard => assert!(on_x == on_y),
        }
        assert_eq!(n.pos, n.pos0);
    }
}

#[test]
fn single_square_in_background() {
    let seg = seg_from_rows(&["0000", "0110", "0110", "0000"]);
    for aa in [false, true] {
        let g = trace(&seg, aa);
        // Background: border thinned to the four corners, clockwise from the TL corner.
        assert_eq!(loop_coords(&g, 0), vec![(0., 0.), (4., 0.), (4., 4.), (0., 4.)]);
        assert!(g.regions[0].elements.iter().all(|e| e.other_region.is_none()));
        assert_eq!(g.regions[0].elements.iter().map(|e| e.span).collect::<Vec<_>>(), vec![4, 4, 4, 4]);
        assert_eq!(g.regions[0].area, 16.0);
        assert_eq!(g.regions[0].enclosing, None);
        // Square: dense (8 nodes < 20, no pattern thinning), starts at its TL corner, heads east.
        assert_eq!(
            loop_coords(&g, 1),
            vec![(1., 1.), (2., 1.), (3., 1.), (3., 2.), (3., 3.), (2., 3.), (1., 3.), (1., 2.)]
        );
        assert!(g.regions[1].elements.iter().all(|e| e.other_region == Some(0) && e.span == 1));
        assert_eq!(g.regions[1].area, 4.0);
        assert_eq!(g.regions[1].enclosing, Some(0));
        assert_eq!(g.nodes.len(), 4 + 8);
        assert!(g.nodes[..4].iter().all(|n| n.kind == NodeKind::Hard));
        assert!(g.nodes[4..].iter().all(|n| n.kind == NodeKind::Interior));
    }
}

#[test]
fn two_adjacent_rectangles_share_nodes() {
    let seg = seg_from_rows(&["0011", "0011"]);
    let g = trace(&seg, false);
    let l0 = loop_coords(&g, 0);
    let l1 = loop_coords(&g, 1);
    assert_eq!(l0, vec![(0., 0.), (2., 0.), (2., 1.), (2., 2.), (0., 2.)]);
    assert_eq!(l1, vec![(2., 0.), (4., 0.), (4., 2.), (2., 2.), (2., 1.)]);
    // Shared lattice points are shared node indices.
    let r0 = &g.regions[0].loop_nodes;
    let r1 = &g.regions[1].loop_nodes;
    assert_eq!(r0[1], r1[0]);
    assert_eq!(r0[2], r1[4]);
    assert_eq!(r0[3], r1[3]);
    // Border junctions are Border nodes, the interior shared point is Interior.
    assert_eq!(g.node(r0[1]).kind, NodeKind::Border);
    assert_eq!(g.node(r0[2]).kind, NodeKind::Interior);
    // Opposite traversal of the shared edge with reciprocal other_region.
    assert_eq!(g.regions[0].elements[2].other_region, Some(1)); // (2,0) -> (2,1)
    assert_eq!(g.regions[0].elements[3].other_region, Some(1)); // (2,1) -> (2,2)
    assert_eq!(g.regions[1].elements[4].other_region, Some(0)); // (2,2) -> (2,1)
    assert_eq!(g.regions[1].elements[0].other_region, Some(0)); // (2,1) -> (2,0)
    assert_eq!(g.regions[0].elements[1].other_region, None); // (0,0) -> (2,0) along the border
    assert_eq!(g.regions[0].elements[1].span, 2);
    assert_eq!(g.regions[0].area, 4.0);
    assert_eq!(g.regions[1].area, 4.0);
    assert_eq!(g.regions[0].enclosing, None);
    assert_eq!(g.regions[1].enclosing, None);
}

#[test]
fn nested_holes_use_enclosing() {
    let seg = seg_from_rows(&["00000", "01110", "01210", "01110", "00000"]);
    let g = trace(&seg, false);
    assert_eq!(g.regions[0].enclosing, None);
    assert_eq!(g.regions[1].enclosing, Some(0));
    assert_eq!(g.regions[2].enclosing, Some(1));
    // Outer loops only: areas include the holes; all positive (region on the right).
    assert_eq!(g.regions.iter().map(|r| r.area).collect::<Vec<_>>(), vec![25.0, 9.0, 1.0]);
    // Region 1's loop does not touch its hole: none of its elements border region 2.
    assert!(g.regions[1].elements.iter().all(|e| e.other_region == Some(0)));
    assert!(g.regions[2].elements.iter().all(|e| e.other_region == Some(1)));
}

#[test]
fn checkerboard_four_labels() {
    let seg = seg_from_rows(&["01", "23"]);
    let g = trace(&seg, false);
    assert_eq!(g.regions.len(), 4);
    for r in &g.regions {
        assert_eq!(r.area, 1.0);
        assert_eq!(r.enclosing, None);
        assert_eq!(r.loop_nodes.len(), 4);
    }
    // The centre point has four distinct labels: one hard node shared by all four loops.
    let centre = g.nodes.iter().position(|n| n.pos == Vec2::new(1., 1.)).unwrap() as NodeId;
    assert_eq!(g.node(centre).kind, NodeKind::Hard);
    assert!(g.regions.iter().all(|r| r.loop_nodes.contains(&centre)));
}

#[test]
fn checkerboard_diagonal_pixels_are_not_merged() {
    // Label 0 on diagonal pixels (a disconnected segment, which the segmenter never produces).
    // At the checkerboard point (1,1) region 0 has two open exits and keeps hugging the pixel
    // of the incoming edge: only the first pixel's 4-component is traced.
    let seg = seg_from_rows(&["01", "20"]);
    let g = run(&seg, false, &NoProgress).unwrap();
    g.validate().unwrap();
    assert_eq!(loop_coords(&g, 0), vec![(0., 0.), (1., 0.), (1., 1.), (0., 1.)]);
    assert_eq!(g.regions[0].area, 1.0);
    assert_eq!(g.regions[0].num_pixels, 2);
    assert_eq!(g.regions[1].area, 1.0);
    assert_eq!(g.regions[2].area, 1.0);
    // Here region 0's first pixel is (1,0) and its hugging exit at (1,1) leads into the
    // visited start point, so the literal walk slips onto the diagonal pixel and stops at a
    // point that is not the start: rejected as a violated 4-connectivity precondition.
    let seg = seg_from_rows(&["10", "01"]);
    assert!(matches!(run(&seg, false, &NoProgress), Err(Error::Stage { .. })));
}

#[test]
fn checkerboard_point_on_outer_loop_is_passed_twice() {
    // Region 0 touches itself diagonally at lattice point (2,2): TR and BL pixels are 0,
    // TL is 1 and BR is 2. The walk hugs the incoming pixel and passes the point twice.
    let seg = seg_from_rows(&["000", "010", "002"]);
    let g = trace(&seg, true);
    let l = loop_coords(&g, 0);
    assert_eq!(
        l,
        vec![(0., 0.), (3., 0.), (3., 2.), (2., 2.), (2., 1.), (1., 1.), (1., 2.), (2., 2.), (2., 3.), (0., 3.)]
    );
    assert_eq!(g.regions[0].area, 7.0);
    assert_eq!(g.regions[1].enclosing, None); // region 1 lies on region 0's outer loop
}

/// A 40-pixel horizontal edge between two bands: interior nodes on y = 1.
fn straight_edge_nodes(anti_aliased: bool) -> Vec<f64> {
    let mut labels = vec![0; 40];
    labels.extend(vec![1; 40]);
    let seg = seg_from(40, 2, &labels);
    let g = trace(&seg, anti_aliased);
    let mut xs: Vec<f64> = g.nodes.iter().filter(|n| n.pos.y == 1.0).map(|n| n.pos.x).collect();
    xs.sort_by(f64::total_cmp);
    xs
}

#[test]
fn straight_edge_thinning() {
    let dense = straight_edge_nodes(true);
    assert_eq!(dense, (0..=40).map(f64::from).collect::<Vec<_>>());
    // Pattern #0 (5 straight steps, keep both ends) resets after each match, so a straight run
    // keeps one node every 5 steps, starting from the first eligible node (39) walking west.
    let thin = straight_edge_nodes(false);
    assert_eq!(thin, vec![0., 1., 2., 3., 4., 9., 14., 19., 24., 29., 34., 39., 40.]);
}

#[test]
fn straight_border_edge_is_thinned_to_endpoints() {
    let seg = seg_from(40, 3, &[0; 120]);
    for aa in [false, true] {
        let g = trace(&seg, aa);
        assert_eq!(g.nodes.len(), 4);
        assert_eq!(loop_coords(&g, 0), vec![(0., 0.), (40., 0.), (40., 3.), (0., 3.)]);
        assert_eq!(g.regions[0].elements.iter().map(|e| e.span).collect::<Vec<_>>(), vec![3, 40, 3, 40]);
    }
}

#[test]
fn staircase_is_thinned() {
    // A 1:1 diagonal staircase between two regions in a 24x24 image.
    let n = 24;
    let labels: Vec<i32> = (0..n * n).map(|i| if i % n > i / n { 1 } else { 0 }).collect();
    let seg = seg_from(n as u32, n as u32, &labels);
    let dense = trace(&seg, true);
    let thin = trace(&seg, false);
    assert!(thin.nodes.len() < dense.nodes.len());
    assert!(thin.regions.iter().all(|r| r.area > 0.0));
}

#[test]
fn rejects_out_of_range_labels() {
    let mut seg = seg_from_rows(&["01"]);
    seg.segments.pop();
    assert!(run(&seg, false, &NoProgress).is_err());
}

#[test]
fn cancellation() {
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, _: f32) -> bool {
            false
        }
    }
    assert!(matches!(run(&seg_from_rows(&["0"]), false, &Cancel), Err(Error::Cancelled)));
}

/// Relabel into 4-connected components (the tracer assumes connected segments).
fn components4(w: usize, h: usize, raw: &[i32]) -> Vec<i32> {
    let mut out = vec![-1; w * h];
    let mut next = 0;
    for start in 0..w * h {
        if out[start] >= 0 {
            continue;
        }
        out[start] = next;
        let mut q = VecDeque::from([start]);
        while let Some(i) = q.pop_front() {
            let (x, y) = (i % w, i / w);
            let mut nb = Vec::with_capacity(4);
            if x > 0 {
                nb.push(i - 1);
            }
            if x + 1 < w {
                nb.push(i + 1);
            }
            if y > 0 {
                nb.push(i - w);
            }
            if y + 1 < h {
                nb.push(i + w);
            }
            for j in nb {
                if out[j] < 0 && raw[j] == raw[start] {
                    out[j] = next;
                    q.push_back(j);
                }
            }
        }
        next += 1;
    }
    out
}

/// Pixels inside the outer boundary of region `r`: everything not 8-connected to the
/// outside through non-`r` pixels (4-connected foreground pairs with 8-connected background).
fn filled_area(w: usize, h: usize, labels: &[i32], r: i32) -> usize {
    let (pw, ph) = (w + 2, h + 2);
    let is_r = |x: usize, y: usize| x >= 1 && y >= 1 && x <= w && y <= h && labels[(y - 1) * w + (x - 1)] == r;
    let mut seen = vec![false; pw * ph];
    let mut q = VecDeque::from([(0usize, 0usize)]);
    seen[0] = true;
    let mut outside = 0;
    while let Some((x, y)) = q.pop_front() {
        if x >= 1 && y >= 1 && x <= w && y <= h {
            outside += 1;
        }
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx < 0 || ny < 0 || nx >= pw as i64 || ny >= ph as i64 {
                    continue;
                }
                let (nx, ny) = (nx as usize, ny as usize);
                if !seen[ny * pw + nx] && !is_r(nx, ny) {
                    seen[ny * pw + nx] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }
    w * h - outside
}

#[test]
fn random_label_maps_validate() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x7e4);
    for case in 0..400 {
        let w = rng.random_range(1..=12usize);
        let h = rng.random_range(1..=12usize);
        let k = rng.random_range(1..=4i32);
        let raw: Vec<i32> = (0..w * h).map(|_| rng.random_range(0..k)).collect();
        let labels = components4(w, h, &raw);
        let seg = seg_from(w as u32, h as u32, &labels);

        let dense = trace_dense(&seg, &NoProgress).unwrap();
        for (r, s) in seg.segments.iter().enumerate() {
            let area = dense.loop_area(r);
            let filled = filled_area(w, h, &labels, r as i32);
            assert_eq!(area, filled as f64, "case {case}: region {r} dense area");
            assert!(area >= s.num_pixels as f64);
            if filled == s.num_pixels as usize {
                assert_eq!(area, s.num_pixels as f64);
            }
        }
        let aa = trace(&seg, true);
        for (r, reg) in aa.regions.iter().enumerate() {
            // Border thinning only removes collinear points: area unchanged.
            assert_eq!(reg.area, dense.loop_area(r), "case {case}: region {r} area after border thinning");
        }
        trace(&seg, false);
    }
}

#[test]
fn random_large_maps_validate_with_pattern_thinning() {
    // Blobby maps (large regions, long loops) exercise the pattern state machine.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    for _ in 0..40 {
        let w = rng.random_range(20..=48usize);
        let h = rng.random_range(20..=48usize);
        let centres: Vec<(f64, f64)> = (0..rng.random_range(2..=6))
            .map(|_| (rng.random_range(0.0..w as f64), rng.random_range(0.0..h as f64)))
            .collect();
        let raw: Vec<i32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let d = |c: &(f64, f64)| (x - c.0).powi(2) + 0.7 * (y - c.1).powi(2);
                (0..centres.len()).min_by(|&a, &b| d(&centres[a]).total_cmp(&d(&centres[b]))).unwrap() as i32
            })
            .collect();
        let labels = components4(w, h, &raw);
        let seg = seg_from(w as u32, h as u32, &labels);
        let thin = trace(&seg, false);
        let dense = trace(&seg, true);
        assert!(thin.nodes.len() <= dense.nodes.len());
    }
}
