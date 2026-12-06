//! Exporter tests: hole table, SVG structure and bytes, PDF layout, PNG vs resvg.
use super::test_graphs::*;
use super::*;
use crate::types::{Curve, Vec2};
use vectorizer_eval::raster::{TRANSPARENT, WHITE, composite_over, rasterize_svg};
use vectorizer_eval::svg_stats::{CommandCounts, svg_stats};

const HEADER: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">\n";

fn opts(stack_mode: StackMode) -> ExportOptions {
    ExportOptions { stack_mode, stroke_shapes: false }
}

fn cc(m: usize, l: usize, c: usize, z: usize) -> CommandCounts {
    CommandCounts { m, l, c, z }
}

fn pixel(img: &vectorizer_eval::RgbaImage, x: u32, y: u32) -> [u8; 4] {
    img.pixels[(y * img.width + x) as usize]
}

// ---------------------------------------------------------------- hole table

#[test]
fn hole_table_lists_children_including_hidden() {
    let g = hole_graph();
    g.validate().unwrap();
    let t = compound_paths(&g, &ExportOptions::default());
    assert_eq!(t.len(), 3);
    let refs = |r: u32| (0..4).map(|curve| CurveRef { region: r, curve }).collect::<Vec<_>>();
    assert_eq!(t[0], vec![refs(1), refs(2)]);
    assert!(t[1].is_empty() && t[2].is_empty());
    assert!(compound_paths(&g, &opts(StackMode::Stack)).iter().all(Vec::is_empty));
}

/// Two touching islands A | B inside R give ONE hole loop around the pair.
#[test]
fn touching_children_form_one_hole_loop() {
    let mut b = Builder::new(12, 8);
    let r = b.region(RED, &square(0.0, 0.0, 12.0, 8.0), &[None; 4], None);
    let (a_id, b_id) = (1, 2);
    // A: elements end at (2,2) [left, R], (6,2) [top, R], (6,6) [right, B], (2,6) [bottom, R].
    b.region(BLUE, &square(2.0, 2.0, 6.0, 6.0), &[Some(r), Some(r), Some(b_id), Some(r)], Some(r));
    // B: elements end at (6,2) [left, A], (10,2) [top, R], (10,6) [right, R], (6,6) [bottom, R].
    b.region(GREEN, &square(6.0, 2.0, 10.0, 6.0), &[Some(a_id), Some(r), Some(r), Some(r)], Some(r));
    let g = b.g; // unfitted: curves come from the loops
    g.validate().unwrap();
    let t = compound_paths(&g, &ExportOptions::default());
    assert_eq!(t[0].len(), 1, "one loop around both islands: {:?}", t[0]);
    let lp = &t[0][0];
    assert_eq!(lp.len(), 6);
    // Chained: each piece ends where the next starts, and the loop closes.
    let ends = |c: &CurveRef| {
        let cv = region_curves(&g.regions[c.region as usize])[c.curve];
        (cv.from_node(), cv.to_node())
    };
    for k in 0..lp.len() {
        assert_eq!(ends(&lp[k]).1, ends(&lp[(k + 1) % lp.len()]).0);
    }

    let svg = svg::write(&g, &ExportOptions::default()).unwrap();
    let st = svg_stats(&svg).unwrap();
    assert_eq!(st.groups[0].commands, cc(2, 4 + 6, 0, 1));
    let img = rasterize_svg(&svg, WHITE).unwrap();
    assert_eq!(pixel(&img, 1, 1), RED);
    assert_eq!(pixel(&img, 4, 4), BLUE);
    assert_eq!(pixel(&img, 8, 4), GREEN);
}

#[test]
fn neighbours_follow_fitted_curves_spanning_several_edges() {
    // Child loop with 8 nodes, fitted as 2 lines each spanning 4 edges, all bordering R.
    let mut b = Builder::new(10, 10);
    let r = b.region(RED, &square(0.0, 0.0, 10.0, 10.0), &[None; 4], None);
    let pts = [(2.0, 2.0), (4.0, 2.0), (6.0, 2.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0), (2.0, 6.0), (2.0, 4.0)];
    let c = b.region(BLUE, &pts, &[Some(r); 8], Some(r));
    let mut g = b.g;
    let l = g.regions[c as usize].loop_nodes.clone();
    g.regions[c as usize].curves = vec![Curve::Line { from: l[0], to: l[4] }, Curve::Line { from: l[4], to: l[0] }];
    let t = compound_paths(&g, &ExportOptions::default());
    assert_eq!(t[0], vec![vec![CurveRef { region: c, curve: 0 }, CurveRef { region: c, curve: 1 }]]);
}

// ---------------------------------------------------------------- SVG

#[test]
fn svg_grouped_matches_hand_written_document() {
    let svg = svg::write(&hole_graph(), &ExportOptions::default()).unwrap();
    let expected = String::from(HEADER)
        + "<svg width=\"10pt\" height=\"10pt\" viewBox=\"0 0 10 10\" version=\"1.1\" xmlns=\"http://www.w3.org/2000/svg\">"
        + "\n<g id=\"#c81e28ff\">"
        + "\n<path fill=\"#c81e28\" opacity=\"1.00\" d=\" M 0.00 0.00 L 10.00 0.00 L 10.00 10.00 L 0.00 10.00 L 0.00 0.00"
        + " M 3.00 3.00 C 3.00 4.33 3.00 5.67 3.00 7.00 C 4.33 7.00 5.67 7.00 7.00 7.00 C 7.00 5.67 7.00 4.33 7.00 3.00 C 5.67 3.00 4.33 3.00 3.00 3.00"
        + " M 1.00 1.00 L 1.00 2.00 L 2.00 2.00 L 2.00 1.00 L 1.00 1.00 Z\" />"
        + "\n</g>"
        + "\n<g id=\"#1428dcff\">"
        + "\n<path fill=\"#1428dc\" opacity=\"1.00\" d=\" M 3.00 3.00 C 4.33 3.00 5.67 3.00 7.00 3.00 C 7.00 4.33 7.00 5.67 7.00 7.00 C 5.67 7.00 4.33 7.00 3.00 7.00 C 3.00 5.67 3.00 4.33 3.00 3.00 Z\" />"
        + "\n</g>"
        + "\n<g id=\"#1eb43cff\">"
        + "\n</g>"
        + "\n</svg>\n";
    assert_eq!(svg, expected);
}

#[test]
fn svg_structure_and_hole_winding() {
    let svg = svg::write(&hole_graph(), &ExportOptions::default()).unwrap();
    let st = svg_stats(&svg).unwrap();
    assert_eq!(st.view_box, Some([0.0, 0.0, 10.0, 10.0]));
    let ids: Vec<_> = st.groups.iter().map(|g| g.id.as_deref().unwrap()).collect();
    assert_eq!(ids, ["#c81e28ff", "#1428dcff", "#1eb43cff"]);
    let counts: Vec<_> = st.groups.iter().map(|g| g.path_count).collect();
    assert_eq!(counts, [1, 1, 0]); // the hidden region's group stays, empty
    assert_eq!(st.groups[0].commands, cc(3, 8, 4, 1));
    assert_eq!(st.groups[1].commands, cc(1, 0, 4, 1));
    assert_eq!(st.command_counts, cc(4, 8, 8, 2));

    // Nonzero fill: both holes are empty in the parent; the hidden one shows the background.
    let img = rasterize_svg(&svg, WHITE).unwrap();
    assert_eq!(pixel(&img, 1, 1), WHITE, "hidden region must be cut out");
    assert_eq!(pixel(&img, 5, 5), BLUE);
    assert_eq!(pixel(&img, 8, 8), RED);
    // Without the island drawn on top, its hole is transparent too.
    let mut g = hole_graph();
    g.regions[1].hidden = true;
    let img = rasterize_svg(&svg::write(&g, &ExportOptions::default()).unwrap(), TRANSPARENT).unwrap();
    assert_eq!(pixel(&img, 5, 5)[3], 0);
    assert_eq!(pixel(&img, 8, 8), RED);
}

#[test]
fn svg_stack_and_cutout_modes() {
    let g = hole_graph();
    let stack = svg::write(&g, &opts(StackMode::Stack)).unwrap();
    assert!(!stack.contains("<g"));
    let st = svg_stats(&stack).unwrap();
    assert_eq!(st.path_count, 2);
    assert_eq!(st.command_counts, cc(2, 4, 4, 2)); // outer loops only
    // Painter's algorithm: the hidden region is not painted, so the parent shows through.
    let img = rasterize_svg(&stack, WHITE).unwrap();
    assert_eq!(pixel(&img, 1, 1), RED);
    assert_eq!(pixel(&img, 5, 5), BLUE);

    let cut = svg::write(&g, &opts(StackMode::CutOuts)).unwrap();
    assert!(!cut.contains("<g"));
    assert_eq!(svg_stats(&cut).unwrap().command_counts, cc(4, 8, 8, 2));
    // Same paths as grouped mode, just without the group wrappers.
    let grouped = svg::write(&g, &ExportOptions::default()).unwrap();
    let strip = |s: &str| s.lines().filter(|l| !l.starts_with("<g") && !l.starts_with("</g")).collect::<Vec<_>>().join("\n");
    assert_eq!(strip(&cut), strip(&grouped));
}

#[test]
fn grouping_follows_first_appearance_and_keeps_member_order() {
    let mut b = Builder::new(9, 3);
    for (i, c) in [RED, BLUE, RED, GREEN, BLUE].into_iter().enumerate() {
        let x = i as f64;
        b.region(c, &square(x, 0.0, x + 1.0, 3.0), &[None; 4], None);
    }
    let p = plan(&b.g, &ExportOptions::default());
    let summary: Vec<_> = p.groups.iter().map(|g| (g.color, g.shapes.iter().map(|s| s.region).collect::<Vec<_>>())).collect();
    assert_eq!(summary, vec![(RED, vec![0, 2]), (BLUE, vec![1, 4]), (GREEN, vec![3])]);
    assert_eq!((p.width, p.height), (5, 3)); // canvas = max node coordinate, not graph.width
}

#[test]
fn alpha_gate_opacity_and_stroke() {
    let mut b = Builder::new(4, 1);
    for (i, a) in [10u8, 11, 128, 250, 251].into_iter().enumerate() {
        let x = i as f64 * 0.5;
        b.region([1, 2, i as u8, a], &square(x, 0.0, x + 0.5, 1.0), &[None; 4], None);
    }
    let svg = svg::write(&b.g, &ExportOptions { stack_mode: StackMode::CutOutsGrouped, stroke_shapes: true }).unwrap();
    assert!(!svg.contains("#0102000a"), "alpha 10 is dropped with its group");
    let ops: Vec<_> = svg.match_indices("opacity=\"").map(|(i, _)| &svg[i + 9..i + 13]).collect();
    assert_eq!(ops, ["0.04", "0.50", "0.98", "1.00"]);
    assert!(svg.contains("<path fill=\"#010201\" stroke=\"#010201\" stroke-width=\"0.09375\" opacity=\"0.04\" d=\" M 0.50 0.00"));
}

#[test]
fn unfitted_regions_export_their_polygon() {
    let mut g = hole_graph();
    for r in &mut g.regions {
        r.curves.clear();
    }
    let unfitted = svg::write(&g, &ExportOptions::default()).unwrap();
    for i in 0..g.regions.len() {
        g.regions[i].curves = loop_lines(&g.regions[i]);
    }
    assert_eq!(unfitted, svg::write(&g, &ExportOptions::default()).unwrap());
}

#[test]
fn number_formatting_matches_printf() {
    // printf rounds the exact binary value half-to-even; so does Rust's `{:.2}`.
    let mut w = svg::SvgWriter::new(1, 1);
    w.start_shape([0, 0, 0, 255], false);
    w.move_to(Vec2::new(0.125, 0.375));
    w.line_to(Vec2::new(2.675, -0.001));
    w.cubic_to(Vec2::new(1.005, 0.625), Vec2::new(99.995, 1e-9), Vec2::new(1234.5678, 0.0));
    w.end_shape();
    let s = w.finish();
    assert!(s.contains(" M 0.12 0.38 L 2.67 -0.00 C 1.00 0.62 100.00 0.00 1234.57 0.00 Z"), "{s}");
}

/// Re-serialises a fixture through [`svg::SvgWriter`] from its parsed commands.
fn reserialise(text: &str) -> String {
    let mut lines = text.split('\n');
    assert_eq!(lines.next(), Some(HEADER.lines().next().unwrap()));
    assert_eq!(lines.next(), Some(HEADER.lines().nth(1).unwrap()));
    let svg_line = lines.next().unwrap();
    let vb = svg_line.split("viewBox=\"0 0 ").nth(1).unwrap();
    let mut it = vb.split(['"', ' ']);
    let w: u32 = it.next().unwrap().parse().unwrap();
    let h: u32 = it.next().unwrap().parse().unwrap();
    let mut wr = Some(svg::SvgWriter::new(w, h));
    let mut alpha = 255u8;
    let mut out = None;
    let hex = |s: &str, i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap();
    for line in lines {
        let w = wr.as_mut().unwrap();
        if let Some(id) = line.strip_prefix("<g id=\"#") {
            alpha = hex(id, 6);
            w.start_group([hex(id, 0), hex(id, 2), hex(id, 4), alpha]);
        } else if line == "</g>" {
            w.end_group();
        } else if let Some(p) = line.strip_prefix("<path fill=\"#") {
            w.start_shape([hex(p, 0), hex(p, 2), hex(p, 4), alpha], p.contains(" stroke="));
            let d = p.split(" d=\"").nth(1).unwrap().strip_suffix("\" />").unwrap();
            let toks: Vec<&str> = d.split_whitespace().collect();
            let num = |i: usize| -> f64 { toks[i].parse().unwrap() };
            let pt = |i: usize| Vec2::new(num(i), num(i + 1));
            let mut i = 0;
            while i < toks.len() {
                match toks[i] {
                    "M" => w.move_to(pt(i + 1)),
                    "L" => w.line_to(pt(i + 1)),
                    "C" => w.cubic_to(pt(i + 1), pt(i + 3), pt(i + 5)),
                    "Z" => {
                        assert_eq!(i, toks.len() - 1);
                        w.end_shape();
                    }
                    t => panic!("unexpected token {t}"),
                }
                i += match toks[i] {
                    "M" | "L" => 3,
                    "C" => 7,
                    _ => 1,
                };
            }
        } else if line == "</svg>" {
            out = Some(wr.take().unwrap().finish());
            break;
        } else {
            panic!("unexpected line {line:?}");
        }
    }
    out.expect("no </svg>")
}

#[test]
fn fixture_svgs_reserialise_unchanged() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for name in [
        "sailboat_4colors.svg",
        "dial_high_unlimited_colors.svg",
        "landscape_8colors.svg",
        "mug_small_detail_high.svg",
    ] {
        let text = std::fs::read_to_string(dir.join(name)).unwrap();
        let ours = reserialise(&text);
        assert!(ours == text, "{name}: re-serialisation differs");
    }
}

// ---------------------------------------------------------------- PNG

/// The hole graph with a bulging island (real curves) and a half-transparent visible region.
fn curvy_graph() -> VectorGraph {
    let mut g = hole_graph();
    let c = Vec2::new(5.0, 5.0);
    for cv in &mut g.regions[1].curves {
        if let Curve::Cubic { c1, c2, .. } = cv {
            *c1 = *c1 + (*c1 - c) * 0.4;
            *c2 = *c2 + (*c2 - c) * 0.4;
        }
    }
    g.regions[2].hidden = false;
    g.regions[2].color = [30, 180, 60, 128];
    g
}

#[test]
fn png_matches_resvg_rendering_of_our_svg() {
    for g in [hole_graph(), curvy_graph()] {
        for o in [ExportOptions::default(), opts(StackMode::Stack)] {
            let svg = svg::write(&g, &o).unwrap();
            let theirs = composite_over(&rasterize_svg(&svg, TRANSPARENT).unwrap(), WHITE);
            let png = png::render(&g, &o, 1.0).unwrap();
            assert_eq!((png.width, png.height), (theirs.width, theirs.height));
            let ours = composite_over(
                &vectorizer_eval::RgbaImage { width: png.width, height: png.height, pixels: png.pixels },
                WHITE,
            );
            let close = ours
                .pixels
                .iter()
                .zip(&theirs.pixels)
                .filter(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.abs_diff(*y) <= 1))
                .count();
            let frac = close as f64 / ours.pixels.len() as f64;
            assert!(frac >= 0.99, "{:?}: only {:.4} of pixels within 1", o.stack_mode, frac);
        }
    }
}

#[test]
fn png_scales_and_rejects_bad_scale() {
    let g = hole_graph();
    let img = png::render(&g, &ExportOptions::default(), 4.0).unwrap();
    assert_eq!((img.width, img.height), (40, 40));
    assert_eq!(img.get(6, 6)[3], 0, "hidden hole is transparent");
    assert_eq!(img.get(20, 20), BLUE);
    assert_eq!(img.get(34, 34), RED);
    let stroked = png::render(&g, &ExportOptions { stroke_shapes: true, ..Default::default() }, 4.0).unwrap();
    assert_ne!(stroked.get(4, 6), img.get(4, 6), "stroke spills into the hole edge");
    assert!(png::render(&g, &ExportOptions::default(), 0.0).is_err());
}

// ---------------------------------------------------------------- PDF

/// Minimal structural parse: startxref → xref table → every object offset.
fn check_pdf(pdf: &[u8]) -> String {
    let text = String::from_utf8_lossy(pdf).into_owned();
    assert!(pdf.starts_with(b"%PDF-1.4\n%\xC3\x87\xC3\xAC\xC2\x8F\xC2\xA2\n"));
    assert!(text.ends_with("%%EOF\n"));
    let sx = text.rfind("startxref\n").unwrap();
    let xref: usize = text[sx + 10..].lines().next().unwrap().parse().unwrap();
    assert!(text[xref..].starts_with("xref\n0 9\n0000000000 65535 f \n"));
    let table = &pdf[xref + "xref\n0 9\n".len()..];
    for id in 1..=8usize {
        let entry = &table[id * 20..(id + 1) * 20];
        assert_eq!(&entry[10..], b" 00000 n \n", "entry {id} is 20 bytes");
        let off: usize = std::str::from_utf8(&entry[..10]).unwrap().parse().unwrap();
        assert!(pdf[off..].starts_with(format!("{id} 0 obj\n").as_bytes()), "object {id} at {off}");
    }
    assert!(text.contains("trailer\n<< /Size 9 /Root 1 0 R /Info 2 0 R\n>>\n"));
    // Stream length object agrees with the data between `stream\n` and `\nendstream`.
    let s = text.find("stream\n").unwrap() + 7;
    let e = text.find("\nendstream").unwrap();
    let len_at = text.find("6 0 obj\n").unwrap() + 8;
    let len: usize = text[len_at..].lines().next().unwrap().parse().unwrap();
    assert_eq!(len, e - s);
    text[s..e].to_owned()
}

#[test]
fn pdf_layout_and_content() {
    let pdf = pdf::write(&hole_graph(), &ExportOptions::default()).unwrap();
    let content = check_pdf(&pdf);
    let text = String::from_utf8_lossy(&pdf);
    let order: Vec<usize> = (1..=8).map(|i| text.find(&format!("\n{i} 0 obj\n")).unwrap()).collect();
    let mut file_order: Vec<usize> = (1..=8).collect();
    file_order.sort_by_key(|&i| order[i - 1]);
    assert_eq!(file_order, [5, 6, 4, 3, 1, 7, 8, 2]);
    assert!(text.contains("/MediaBox [0 0 10 10]"));
    let expected = "0.09375 w\n\
        0.784 0.118 0.157 RG\n0.784 0.118 0.157 rg\n\
        0.00 10.00 m\n10.00 10.00 l\n10.00 0.00 l\n0.00 0.00 l\n0.00 10.00 l\n\
        3.00 7.00 m\n3.00 5.67 3.00 4.33 3.00 3.00 c\n4.33 3.00 5.67 3.00 7.00 3.00 c\n\
        7.00 4.33 7.00 5.67 7.00 7.00 c\n5.67 7.00 4.33 7.00 3.00 7.00 c\n\
        1.00 9.00 m\n1.00 8.00 l\n2.00 8.00 l\n2.00 9.00 l\n1.00 9.00 l\n\
        f\n\
        0.078 0.157 0.863 RG\n0.078 0.157 0.863 rg\n\
        3.00 7.00 m\n4.33 7.00 5.67 7.00 7.00 7.00 c\n7.00 5.67 7.00 4.33 7.00 3.00 c\n\
        5.67 3.00 4.33 3.00 3.00 3.00 c\n3.00 4.33 3.00 5.67 3.00 7.00 c\n\
        f";
    assert_eq!(content, expected);
}

#[test]
fn pdf_groups_share_one_fill_and_track_alpha() {
    let mut b = Builder::new(3, 1);
    for (i, c) in [[9, 9, 9, 128], [9, 9, 9, 128], [1, 1, 1, 255], [2, 2, 2, 5]].into_iter().enumerate() {
        let x = i as f64 * 0.75;
        b.region(c, &square(x, 0.0, x + 0.75, 1.0), &[None; 4], None);
    }
    let pdf = pdf::write(&b.g, &ExportOptions { stroke_shapes: true, ..Default::default() }).unwrap();
    let content = check_pdf(&pdf);
    let text = String::from_utf8_lossy(&pdf);
    assert_eq!(content.matches(" rg\n").count(), 2, "one colour per group; alpha 5 dropped");
    assert_eq!(content.matches(" m\n").count(), 3);
    assert_eq!(content.matches("\nb\n").count() + usize::from(content.ends_with("\nb")), 2);
    assert!(content.contains("/GS128 gs\n") && content.contains("/GS255 gs\n"));
    assert!(text.contains("8 0 obj\n<</R7\n7 0 R\n/GS128 <</CA 0.502 /ca 0.502 >>\n/GS255 <</CA 1.000 /ca 1.000 >>\n>>endobj\n"));

    let ungrouped = pdf::write(&b.g, &opts(StackMode::CutOuts)).unwrap();
    let content = check_pdf(&ungrouped);
    assert_eq!(content.matches(" rg\n").count(), 3);
    assert_eq!(content.matches("\nf").count(), 3);
}

#[test]
fn empty_graph_exports() {
    let g = VectorGraph::default();
    let svg = svg::write(&g, &ExportOptions::default()).unwrap();
    assert!(svg.ends_with("viewBox=\"0 0 0 0\" version=\"1.1\" xmlns=\"http://www.w3.org/2000/svg\">\n</svg>\n"));
    assert_eq!(check_pdf(&pdf::write(&g, &ExportOptions::default()).unwrap()), "0.09375 w");
    assert_eq!(png::render(&g, &ExportOptions::default(), 1.0).unwrap().len(), 1);
}
