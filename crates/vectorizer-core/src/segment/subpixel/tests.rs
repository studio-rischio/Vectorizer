//! Tests for the sub-pixel segmenter.

use super::*;
use crate::NoProgress;
use crate::params::Preset;
use crate::segment::{self, SegmentConfig};
use crate::types::{Color4, Rgba8, Segmentation};

fn aa_params() -> EngineParams {
    EngineParams::preset(Preset::ArtworkBlendedHigh).expect("artwork_blended_high")
}

const AA: SegmentConfig = SegmentConfig { anti_aliased: true, fixed_palette: false, aa_rejection: true, cluster_colors: true, for_classification: false };

/// `w × h` image with `f(x, y)`.
fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> Rgba8) -> RgbaImage {
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(f(x, y));
        }
    }
    RgbaImage { width: w, height: h, pixels }
}

const LEFT: Rgba8 = [200, 40, 40, 255];
const RIGHT: Rgba8 = [30, 60, 200, 255];

fn mix(a: Rgba8, b: Rgba8, t: f64) -> Rgba8 {
    let m = |i: usize| (f64::from(a[i]) * (1.0 - t) + f64::from(b[i]) * t).round() as u8;
    [m(0), m(1), m(2), m(3)]
}

/// Two flat colours with a one-pixel 50/50 blended column at x = 32.
fn aa_edge() -> RgbaImage {
    image(64, 64, |x, _| match x.cmp(&32) {
        std::cmp::Ordering::Less => LEFT,
        std::cmp::Ordering::Equal => mix(LEFT, RIGHT, 0.5),
        std::cmp::Ordering::Greater => RIGHT,
    })
}

/// Pale yellow | one-pixel neutral grey line | dark blue: the grey is far off the colour line
/// between its neighbours, i.e. a dark outline/shadow rather than an anti-aliasing blend.
fn grey_stripe() -> RgbaImage {
    image(64, 64, |x, _| match x.cmp(&32) {
        std::cmp::Ordering::Less => [250, 240, 150, 255],
        std::cmp::Ordering::Equal => [110, 110, 110, 255],
        std::cmp::Ordering::Greater => [20, 40, 140, 255],
    })
}

fn check_invariants(s: &Segmentation) {
    let n = s.segments.len();
    let mut count = vec![0u32; n];
    for &l in &s.labels.labels {
        assert!(l >= 0 && (l as usize) < n, "label {l} out of range");
        count[l as usize] += 1;
    }
    for (i, g) in s.segments.iter().enumerate() {
        assert_eq!(g.num_pixels, count[i], "segment {i} count");
        assert!(g.palette_index >= 0 && (g.palette_index as usize) < s.palette.len(), "segment {i} palette index");
    }
}

/// Over-segmentation + [`SubPixelSegmenter::execute`] only, then `f` on the segmenter.
fn run_phases<R>(img: &RgbaImage, f: impl FnOnce(&mut SubPixelSegmenter) -> R) -> R {
    let params = aa_params();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut seg = PixelSegmentation::new(&img.pixels, w, h);
    let mut ps = PixelSegmenter::new(&params);
    ps.initialize(&mut seg);
    ps.over_segmentation(&mut seg, false, &NoProgress).unwrap();
    let mut sp = SubPixelSegmenter::new(&mut seg, img, &params, SubPixelOptions::default());
    sp.execute(&NoProgress).unwrap();
    f(&mut sp)
}

fn count_by_palette(s: &Segmentation) -> Vec<usize> {
    let mut c = vec![0; s.palette.len()];
    for g in &s.segments {
        c[g.palette_index as usize] += 1;
    }
    c
}

#[test]
fn aa_edge_gives_two_segments_and_half_blend_weight() {
    let img = aa_edge();
    run_phases(&img, |sp| {
        let live: Vec<usize> = (0..sp.seg.num_ids()).filter(|&s| sp.seg.subs[s].num_pixels > 0).collect();
        assert_eq!(live.len(), 2, "segments after the merge phases");
        for y in [0usize, 10, 33, 63] {
            let b = sp.seg.ctx().blend(y * 64 + 32, -1, -1);
            assert_eq!(b.n, 2);
            assert!((b.self_weight - 0.5).abs() <= 0.05, "blend weight {} at y = {y}", b.self_weight);
        }
    });
    let s = segment::run(&img, None, &aa_params(), &AA, &NoProgress).unwrap();
    check_invariants(&s);
    assert_eq!(s.segments.len(), 2, "no halo segment");
    assert_eq!(s.palette.len(), 2);
    // The blended column belongs to one of the two sides; each side keeps its colour.
    let colours: Vec<Rgba8> = s.palette.colors.iter().map(|c| c.to_rgba8()).collect();
    assert!(colours.contains(&LEFT) && colours.contains(&RIGHT), "{colours:?}");
    let no_rej = segment::run(&img, None, &aa_params(), &SegmentConfig { aa_rejection: false, cluster_colors: false, ..AA }, &NoProgress).unwrap();
    assert_eq!(no_rej.segments.len(), 2);
}

#[test]
fn grey_stripe_is_flagged_as_shadow_and_removed_under_rejection() {
    let img = grey_stripe();
    run_phases(&img, |sp| {
        assert_eq!(sp.seg.num_ids(), 3, "the off-line grey survives the merge phases");
        sp.flag_shadow_segments();
        let flagged: Vec<usize> = (0..3).filter(|&s| sp.seg.subs[s].flags & FLAG_SHADOW != 0).collect();
        assert_eq!(flagged.len(), 1);
        let s = flagged[0];
        assert_eq!(sp.seg.subs[s].num_pixels, 64);
        assert_eq!(sp.features[s][features::NUM_INTERIOR_PIXELS], 0.0);
        assert_eq!(sp.features[s][features::NUM_NEIGHBORS], 2.0);
        sp.split_and_merge_flagged_segments_from_blurry_image();
        assert_eq!(sp.seg.num_ids(), 2, "dissolution kept");
        let v = &sp.features[s];
        assert!(v[features::BEFORE_COST] > 0.0 && v[features::AFTER_COST] > 0.0);
    });
    let s = segment::run(&img, None, &aa_params(), &AA, &NoProgress).unwrap();
    check_invariants(&s);
    assert_eq!(s.segments.len(), 2);
    let kept = segment::run(&img, None, &aa_params(), &SegmentConfig { aa_rejection: false, ..AA }, &NoProgress).unwrap();
    check_invariants(&kept);
    assert_eq!(kept.segments.len(), 3, "without rejection the stripe stays");
}

#[test]
fn fixed_palette_aa_path_snaps_to_the_palette() {
    let img = aa_edge();
    let pal = Palette { colors: vec![Color4::from_rgba8(RIGHT), Color4::from_rgba8(LEFT), Color4::from_rgba8([0, 255, 0, 255])] };
    for rej in [true, false] {
        let cfg = SegmentConfig { fixed_palette: true, aa_rejection: rej, ..AA };
        let s = segment::run(&img, Some(&pal), &aa_params(), &cfg, &NoProgress).unwrap();
        check_invariants(&s);
        assert_eq!(s.palette, pal, "fixed palette is kept");
        assert_eq!(s.segments.len(), 2);
        assert_eq!(count_by_palette(&s), vec![1, 1, 0]);
        // Left half is palette entry 1, right half entry 0.
        let l = s.labels.labels[5 * 64 + 3] as usize;
        let r = s.labels.labels[5 * 64 + 60] as usize;
        assert_eq!((s.segments[l].palette_index, s.segments[r].palette_index), (1, 0));
    }
}

/// Anti-aliased disc and a stripe on a noisy background.
fn busy() -> RgbaImage {
    image(96, 80, |x, y| {
        let (dx, dy) = (f64::from(x) - 40.5, f64::from(y) - 38.5);
        let t = (20.0 - (dx * dx + dy * dy).sqrt() + 0.5).clamp(0.0, 1.0);
        let mut c = mix([240, 230, 200, 255], [40, 90, 30, 255], t);
        if x == 75 {
            c = [90, 90, 90, 255];
        }
        let n = ((x * 7919 + y * 104_729) % 7) as i32 - 3;
        c.map(|v| (i32::from(v) + n).clamp(0, 255) as u8)
    })
}

#[test]
fn deterministic() {
    let img = busy();
    let a = segment::run(&img, None, &aa_params(), &AA, &NoProgress).unwrap();
    let b = segment::run(&img, None, &aa_params(), &AA, &NoProgress).unwrap();
    check_invariants(&a);
    assert_eq!(a.labels.labels, b.labels.labels);
    assert_eq!(a.palette, b.palette);
    assert_eq!(a.segments, b.segments);
    let p = Palette { colors: vec![Color4::from_rgba8([240, 230, 200, 255]), Color4::from_rgba8([40, 90, 30, 255])] };
    let cfg = SegmentConfig { fixed_palette: true, ..AA };
    let a = segment::run(&img, Some(&p), &aa_params(), &cfg, &NoProgress).unwrap();
    let b = segment::run(&img, Some(&p), &aa_params(), &cfg, &NoProgress).unwrap();
    check_invariants(&a);
    assert_eq!(a.labels.labels, b.labels.labels);
}

#[test]
fn intended_beach_mode_runs() {
    let img = busy();
    let params = aa_params();
    let mut seg = PixelSegmentation::new(&img.pixels, 96, 80);
    let mut ps = PixelSegmenter::new(&params);
    ps.initialize(&mut seg);
    ps.over_segmentation(&mut seg, false, &NoProgress).unwrap();
    let opts = SubPixelOptions { beach_mode: BeachMode::Intended, ..SubPixelOptions::default() };
    execute_with(&mut seg, &img, None, &params, &AA, &opts, &NoProgress).unwrap();
    let s = seg.to_segmentation();
    check_invariants(&s);
}

#[test]
fn cancellation_is_reported() {
    struct Cancel;
    impl Progress for Cancel {
        fn report(&self, _: Stage, f: f32) -> bool {
            f < 0.9
        }
    }
    let r = segment::run(&aa_edge(), None, &aa_params(), &AA, &Cancel);
    assert!(matches!(r, Err(Error::Cancelled)));
}

// ------------------------------------------------------------------ golden

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name)
}

/// The fixture as the pipeline's working image: alpha kept, premultiplied.
fn load_working(name: &str) -> RgbaImage {
    crate::preprocess::premultiply(&crate::io::load_image(fixture(name)).expect("fixture"))
}

/// Counting rule: segments not containing a fully transparent source pixel; also those
/// with ≥ `min_px` pixels. Returns (non-background, visible, distinct colours of non-background).
fn svg_counts(s: &Segmentation, transparent: &[bool], min_px: u32) -> (usize, usize, usize) {
    let mut bg = vec![false; s.segments.len()];
    for (k, &l) in s.labels.labels.iter().enumerate() {
        if transparent[k] {
            bg[l as usize] = true;
        }
    }
    let fg: Vec<_> = s.segments.iter().enumerate().filter(|(i, _)| !bg[*i]).map(|(_, g)| g).collect();
    let mut cols: Vec<i32> = fg.iter().map(|g| g.palette_index).collect();
    cols.sort_unstable();
    cols.dedup();
    (fg.len(), fg.iter().filter(|g| g.num_pixels >= min_px).count(), cols.len())
}

fn svg_paths_and_groups(name: &str) -> (usize, usize) {
    let svg = std::fs::read_to_string(fixture(name)).unwrap();
    (svg.matches("<path").count(), svg.matches("<g").count())
}

#[test]
fn golden_mug_flexible_aa() {
    let img = load_working("mug_small.png");
    let transparent: Vec<bool> = crate::io::load_image(fixture("mug_small.png")).unwrap().pixels.iter().map(|p| p[3] == 0).collect();
    let t = std::time::Instant::now();
    let s = segment::run(&img, None, &aa_params(), &AA, &NoProgress).unwrap();
    let dt = t.elapsed();
    check_invariants(&s);
    let (paths, groups) = svg_paths_and_groups("mug_small_detail_high.svg");
    let (fg, visible, colours) = svg_counts(&s, &transparent, 10);
    eprintln!(
        "mug AA flexible: {} segments, {} palette colours; {fg} non-background ({visible} with >= 10 px), {colours} colours; SVG {paths} paths / {groups} groups; {dt:?}",
        s.segments.len(),
        s.palette.len()
    );
    // Region count within ±20 % of the SVG's paths.
    let (lo, hi) = ((paths as f64 * 0.8).floor() as usize, (paths as f64 * 1.2).ceil() as usize);
    assert!((lo..=hi).contains(&fg), "{fg} regions vs {paths} paths (±20 %)");
}

#[test]
fn golden_sailboat_fixed_aa() {
    let img = load_working("sailboat.png");
    let transparent: Vec<bool> = crate::io::load_image(fixture("sailboat.png")).unwrap().pixels.iter().map(|p| p[3] == 0).collect();
    let svg = std::fs::read_to_string(fixture("sailboat_4colors.svg")).unwrap();
    let mut colors: Vec<Color4> = Vec::new();
    for part in svg.split("fill=\"#").skip(1) {
        let v = |i: usize| u8::from_str_radix(&part[i..i + 2], 16).unwrap();
        let c = Color4::from_rgba8([v(0), v(2), v(4), 255]);
        if !colors.contains(&c) {
            colors.push(c);
        }
    }
    assert_eq!(colors.len(), 4);
    let (paths, _) = svg_paths_and_groups("sailboat_4colors.svg");
    let cfg = SegmentConfig { fixed_palette: true, ..AA };
    // 4 fills only: the transparent background snaps to the nearest fill, black, so the four
    // outline regions touching it join the background and 10 regions remain. 4 fills plus a
    // transparent entry (an unexported background colour): one region per SVG path.
    let mut with_bg = colors.clone();
    with_bg.push(Color4::default());
    for (label, pal, expected) in [("4 colours", Palette { colors }, 10), ("4 colours + transparent", Palette { colors: with_bg }, paths)] {
        let t = std::time::Instant::now();
        let s = segment::run(&img, Some(&pal), &aa_params(), &cfg, &NoProgress).unwrap();
        let dt = t.elapsed();
        check_invariants(&s);
        let (fg, visible, _) = svg_counts(&s, &transparent, 100);
        eprintln!("sailboat AA fixed ({label}): {} segments; {fg} non-background, {visible} with >= 100 px; SVG {paths} paths; {dt:?}", s.segments.len());
        // The AA path removes the anti-aliasing slivers: the raw count needs no size filter.
        assert_eq!(fg, expected, "{label}: non-background regions (SVG has {paths} paths)");
    }
}
