//! Synthetic-input tests for the harness, plus a smoke run over tests/fixtures.

use std::path::Path;

use vectorizer_eval::fixtures::{discover, run_fixtures};
use vectorizer_eval::{
    CommandCounts, WHITE, compare_rasters, compare_svgs, rasterize_svg, svg_stats,
};

/// Two rects in the exporter's format: 100×100 grey background, 40×40 red square.
fn two_rects(dx: f64) -> String {
    format!(
        r##"<?xml version="1.0" encoding="UTF-8" ?>
<svg width="100pt" height="100pt" viewBox="0 0 100 100" version="1.1" xmlns="http://www.w3.org/2000/svg">
<g id="#808080ff">
<path fill="#808080" opacity="1.00" d=" M 0.00 0.00 L 100.00 0.00 L 100.00 100.00 L 0.00 100.00 Z" />
</g>
<g id="#ff0000ff">
<path fill="#ff0000" opacity="1.00" d=" M {x0:.2} 30.00 L {x1:.2} 30.00 L {x1:.2} 70.00 L {x0:.2} 70.00 Z" />
</g>
</svg>
"##,
        x0 = 30.0 + dx,
        x1 = 70.0 + dx
    )
}

#[test]
fn two_rect_stats() {
    let s = svg_stats(&two_rects(0.0)).unwrap();
    assert_eq!(s.view_box, Some([0.0, 0.0, 100.0, 100.0]));
    assert_eq!(s.groups.len(), 2);
    assert_eq!(s.path_count, 2);
    assert_eq!(
        s.command_counts,
        CommandCounts {
            m: 2,
            l: 6,
            c: 0,
            z: 2
        }
    );
    assert!(
        (s.total_path_length - 560.0).abs() < 1e-9,
        "{}",
        s.total_path_length
    );
    assert_eq!(s.bbox, Some([0.0, 0.0, 100.0, 100.0]));
    let g = &s.groups[1];
    assert_eq!(g.id.as_deref(), Some("#ff0000ff"));
    assert_eq!(g.color, Some([255, 0, 0, 255]));
    assert_eq!(g.fill.as_deref(), Some("#ff0000"));
    assert_eq!(g.opacity, 1.0);
    assert_eq!((g.path_count, g.length), (1, 160.0));
    assert_eq!(s.fill_palette(), vec![[128, 128, 128], [255, 0, 0]]);
}

#[test]
fn raster_is_viewbox_sized_and_deterministic() {
    let svg = two_rects(0.0);
    let a = rasterize_svg(&svg, WHITE).unwrap();
    let b = rasterize_svg(&svg, WHITE).unwrap();
    assert_eq!((a.width, a.height), (100, 100)); // not 133×133 (100pt)
    assert_eq!(a, b);
    assert_eq!(a.pixels[50 * 100 + 50], [255, 0, 0, 255]);
    assert_eq!(a.pixels[5 * 100 + 5], [128, 128, 128, 255]);
}

#[test]
fn identical_svgs_give_zero_metrics() {
    let svg = two_rects(0.0);
    let r = compare_svgs(&svg, &svg).unwrap();
    let m = &r.metrics;
    assert_eq!(
        (m.mean_l2, m.p99_l2, m.max_l2, m.mismatch_area),
        (0.0, 0.0, 0.0, 0.0)
    );
    assert_eq!(m.mean_iou, Some(1.0));
    let (fills, bg): (Vec<_>, Vec<_>) = m.per_color_iou.iter().partition(|c| !c.background);
    assert_eq!(fills.len(), 2);
    assert!(
        fills
            .iter()
            .all(|c| c.iou == Some(1.0) && c.ref_pixels == c.our_pixels)
    );
    // The canvas is fully painted, so the background label is empty.
    assert_eq!(bg.len(), 1);
    assert_eq!((bg[0].iou, bg[0].ref_pixels), (None, 0));
}

#[test]
fn unpainted_canvas_gets_background_label() {
    // Only the red square: the rest of the canvas is unpainted and must not be
    // attributed to the red fill.
    let full = two_rects(0.0);
    let start = full.find("<g id=\"#808080ff\">").unwrap();
    let end = full.find("<g id=\"#ff0000ff\">").unwrap();
    let svg = format!("{}{}", &full[..start], &full[end..]);
    let m = compare_svgs(&svg, &svg).unwrap().metrics;
    let red = m
        .per_color_iou
        .iter()
        .find(|c| c.ref_color == "#ff0000")
        .unwrap();
    let bg = m.per_color_iou.iter().find(|c| c.background).unwrap();
    assert_eq!((red.ref_pixels, bg.ref_pixels), (1600, 8400));
    assert_eq!((red.iou, bg.iou), (Some(1.0), Some(1.0)));
}

#[test]
fn translated_copy_has_expected_mismatch() {
    // Shifting the 40×40 square by 5 px exposes 5×40 px on one side and covers 5×40 on
    // the other: 400 / 10000 = 4 %.
    let r = compare_svgs(&two_rects(0.0), &two_rects(5.0)).unwrap();
    let m = &r.metrics;
    assert!(
        (0.035..=0.045).contains(&m.mismatch_area),
        "{}",
        m.mismatch_area
    );
    assert!(m.mean_l2 > 0.0 && m.p99_l2 > 30.0);
    // Red IoU: 35×40 / 45×40.
    let red = m
        .per_color_iou
        .iter()
        .find(|c| c.ref_color == "#ff0000")
        .unwrap();
    assert!(
        (red.iou.unwrap() - 35.0 / 45.0).abs() < 0.01,
        "{:?}",
        red.iou
    );
}

#[test]
fn dimension_mismatch_is_an_error() {
    let small = two_rects(0.0).replace("viewBox=\"0 0 100 100\"", "viewBox=\"0 0 50 50\"");
    let a = rasterize_svg(&two_rects(0.0), WHITE).unwrap();
    let b = rasterize_svg(&small, WHITE).unwrap();
    assert!(compare_rasters(&a, &b, None).is_err());
}

#[test]
fn circle_length_within_one_percent() {
    // Four-cubic circle, k = 4/3·(√2−1).
    let (cx, cy, r) = (50.0, 50.0, 40.0);
    let k = 0.552_284_749_8 * r;
    let d = format!(
        "M {x1} {cy} C {x1} {a} {b} {y1} {cx} {y1} C {c} {y1} {x0} {a} {x0} {cy} \
         C {x0} {e} {c} {y0} {cx} {y0} C {b} {y0} {x1} {e} {x1} {cy} Z",
        x1 = cx + r,
        x0 = cx - r,
        y1 = cy + r,
        y0 = cy - r,
        a = cy + k,
        b = cx + k,
        c = cx - k,
        e = cy - k,
    );
    let g = vectorizer_eval::parse_path_data(&d).unwrap();
    let want = 2.0 * std::f64::consts::PI * r;
    assert!(
        (g.length - want).abs() / want < 0.01,
        "{} vs {}",
        g.length,
        want
    );
    assert_eq!(
        g.commands,
        CommandCounts {
            m: 1,
            l: 0,
            c: 4,
            z: 1
        }
    );
    let bb = g.bbox.unwrap();
    assert!(
        (bb[0] - 10.0).abs() < 0.1 && (bb[3] - 90.0).abs() < 0.1,
        "{bb:?}"
    );
}

fn fixture_dir() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures"))
}

#[test]
fn fixtures_are_paired() {
    let pairs = discover(fixture_dir()).unwrap();
    let names: Vec<(&str, &str)> = pairs
        .iter()
        .map(|p| (p.name.as_str(), p.settings.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("dial_high_unlimited_colors", "high_unlimited_colors"),
            ("landscape_8colors", "8colors"),
            ("mug_small_detail_high", "detail_high"),
            ("sailboat_4colors", "4colors"),
        ]
    );
}

#[test]
fn fixture_structure_matches_reference_files() {
    let read = |n: &str| std::fs::read_to_string(fixture_dir().join(n)).unwrap();
    let cases = [
        ("sailboat_4colors.svg", 4, 14),
        ("dial_high_unlimited_colors.svg", 74, 80),
        ("landscape_8colors.svg", 8, 30),
        ("mug_small_detail_high.svg", 9, 303),
    ];
    for (file, groups, paths) in cases {
        let s = svg_stats(&read(file)).unwrap();
        assert_eq!((s.groups.len(), s.path_count), (groups, paths), "{file}");
        assert!(
            s.groups
                .iter()
                .all(|g| g.opacity == 1.0 && g.path_count > 0)
        );
        assert_eq!(s.command_counts.z, paths, "{file}: every path closes once");
    }
}

#[test]
fn fixture_self_comparison_is_zero() {
    let run = run_fixtures(fixture_dir()).unwrap();
    assert_eq!(run.fixtures.len(), 4);
    for f in &run.fixtures {
        assert_eq!(f.self_metrics.mismatch_area, 0.0, "{}", f.name);
        assert_eq!(f.self_metrics.max_l2, 0.0, "{}", f.name);
        assert_eq!(f.png_dims, f.self_metrics.dims);
        assert!(f.png_metrics.mean_l2 > 0.0);
    }
}
