//! Drives the C ABI end to end exactly as a C/Swift caller would (raw pointers, status
//! codes, `vz_last_error`), and compares the SVG with `vectorizer convert`.
use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use vectorizer_ffi::*;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn sailboat_bytes() -> Vec<u8> {
    std::fs::read(repo_root().join("tests/fixtures/sailboat.png")).unwrap()
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(vz_last_error()) }.to_string_lossy().into_owned()
}

#[track_caller]
fn ok(status: VZStatus) {
    assert_eq!(status, VZStatus::Ok, "{}", last_error());
}

fn new_pipeline(bytes: &[u8]) -> *mut VZPipeline {
    let mut p = ptr::null_mut();
    ok(unsafe { vz_pipeline_new_from_bytes(bytes.as_ptr(), bytes.len(), c".png".as_ptr(), &mut p) });
    assert!(!p.is_null());
    p
}

fn settings(image_type: VZImageType, quality: VZQuality, palette: VZPaletteMode, colors: u32) -> VZSettings {
    VZSettings {
        image_type: image_type as i32,
        quality: quality as i32,
        palette_mode: palette as i32,
        color_count: colors,
        flatten: false,
        flatten_color: [0; 4],
        seed: 0,
    }
}

fn export(p: *mut VZPipeline, format: VZExportFormat, scale: f64) -> Vec<u8> {
    let mut buf = ptr::null_mut();
    ok(unsafe { vz_pipeline_export(p, format as i32, scale, ptr::null(), &mut buf) });
    let b = unsafe { &*buf };
    let v = unsafe { std::slice::from_raw_parts(b.data, b.len) }.to_vec();
    unsafe { vz_buffer_free(buf) };
    v
}

fn count_paths(svg: &str) -> usize {
    svg.matches("<path").count()
}

/// Progress log shared with the C callback through `user_data`.
#[derive(Default)]
struct Log {
    calls: AtomicUsize,
    stages: Mutex<Vec<VZStage>>,
    cancel_at: Option<VZStage>,
}

unsafe extern "C" fn on_progress(user_data: *mut c_void, stage: VZStage, fraction: f32) -> bool {
    let log = unsafe { &*(user_data as *const Log) };
    assert!((0.0..=1.0).contains(&fraction), "fraction {fraction}");
    log.calls.fetch_add(1, Ordering::Relaxed);
    let mut s = log.stages.lock().unwrap();
    if s.last() != Some(&stage) {
        s.push(stage);
    }
    log.cancel_at != Some(stage)
}

/// `target/<profile>/vectorizer`, built on demand.
fn cli_binary() -> PathBuf {
    let profile_dir = std::env::current_exe().unwrap().parent().unwrap().parent().unwrap().to_owned();
    let exe = profile_dir.join(format!("vectorizer{}", std::env::consts::EXE_SUFFIX));
    if !exe.exists() {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let mut cmd = Command::new(cargo);
        cmd.current_dir(repo_root()).args(["build", "-p", "vectorizer-cli", "--bin", "vectorizer"]);
        if profile_dir.file_name().is_some_and(|n| n == "release") {
            cmd.arg("--release");
        }
        assert!(cmd.status().unwrap().success(), "building the CLI failed");
    }
    exe
}

fn cli_svg(args: &[&str]) -> String {
    static RUN: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("vz-ffi-test-{}-{}", std::process::id(), RUN.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.svg");
    let status = Command::new(cli_binary())
        .arg("convert")
        .arg(repo_root().join("tests/fixtures/sailboat.png"))
        .arg("-o")
        .arg(&out)
        .args(args)
        .status()
        .unwrap();
    assert!(status.success(), "vectorizer convert failed");
    let svg = std::fs::read_to_string(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    svg
}

/// load → settings → classify → run with progress → regions → hide → export, then compare
/// with the CLI.
fn end_to_end(s: VZSettings, cli_args: &[&str]) {
    let bytes = sailboat_bytes();
    let p = new_pipeline(&bytes);

    let (mut w, mut h) = (0, 0);
    ok(unsafe { vz_pipeline_image_size(p, &mut w, &mut h) });
    assert!(w > 0 && h > 0);

    let mut defaults: VZSettings = unsafe { std::mem::zeroed() };
    ok(unsafe { vz_pipeline_get_settings(p, &mut defaults) });
    assert_eq!(defaults, settings(VZImageType::Auto, VZQuality::Auto, VZPaletteMode::Auto, 0));

    let mut stale = 0u32;
    ok(unsafe { vz_pipeline_set_settings(p, &s, &mut stale) });
    assert_ne!(stale & (1 << VZStage::Fit as u32), 0);
    let mut back: VZSettings = unsafe { std::mem::zeroed() };
    ok(unsafe { vz_pipeline_get_settings(p, &mut back) });
    assert_eq!(back, s);

    // Classify explicitly (the UI's "recommend" step) with a callback and a token.
    let token = vz_cancel_token_new();
    let log = Log::default();
    let mut rec = VZRecommendation { image_type: 0, quality: 0, palette_mode: 0, color_count: 0 };
    ok(unsafe { vz_pipeline_classify(p, Some(on_progress), &log as *const Log as *mut c_void, token, &mut rec) });
    assert!((1..=3).contains(&rec.image_type) && (1..=3).contains(&rec.quality), "{rec:?}");
    assert!((1..=3).contains(&rec.palette_mode) && (2..=12).contains(&rec.color_count), "{rec:?}");
    assert!(log.stages.lock().unwrap().contains(&VZStage::Classify));

    // Nothing to export yet.
    let mut buf = ptr::null_mut();
    assert_eq!(unsafe { vz_pipeline_export(p, VZExportFormat::Svg as i32, 1.0, ptr::null(), &mut buf) }, VZStatus::NotReady);
    assert!(buf.is_null() && !last_error().is_empty());

    let log = Log::default();
    ok(unsafe { vz_pipeline_run(p, Some(on_progress), &log as *const Log as *mut c_void, token) });
    assert!(log.calls.load(Ordering::Relaxed) > 0);
    let stages = log.stages.lock().unwrap().clone();
    for st in [VZStage::Segment, VZStage::Trace, VZStage::Smooth, VZStage::Fit] {
        assert!(stages.contains(&st), "{st:?} missing from {stages:?}");
    }
    ok(unsafe { vz_pipeline_stale_stages(p, &mut stale) });
    assert_eq!(stale, 0, "everything is fresh after a run");

    // Regions with flattened compound paths.
    let mut list = ptr::null_mut();
    ok(unsafe { vz_pipeline_regions(p, &mut list) });
    let l = unsafe { &*list };
    assert!(l.region_count > 0);
    let regions = unsafe { std::slice::from_raw_parts(l.regions, l.region_count) };
    let polylines = unsafe { std::slice::from_raw_parts(l.polylines, l.polyline_count) };
    let points = unsafe { std::slice::from_raw_parts(l.points, l.point_count) };
    let mut visible_with_outline = 0;
    for (i, r) in regions.iter().enumerate() {
        assert_eq!(r.id, i as i32);
        assert!(!r.hidden);
        assert!(r.first_polyline + r.polyline_count <= polylines.len());
        for pl in &polylines[r.first_polyline..r.first_polyline + r.polyline_count] {
            assert!(pl.point_count >= 3 && pl.first_point + pl.point_count <= points.len());
        }
        if r.polyline_count > 0 {
            let b = r.bounds;
            assert!(b.x >= -1.0 && b.y >= -1.0 && b.x + b.width <= w as f64 + 1.0 && b.y + b.height <= h as f64 + 1.0, "{b:?}");
            if r.color[3] > 10 {
                visible_with_outline += 1;
            }
        }
    }
    assert!(visible_with_outline > 0);
    let some_visible = regions.iter().find(|r| r.color[3] > 10 && r.polyline_count > 0).unwrap().id;
    unsafe { vz_region_list_free(list) };

    // Segmentation preview and rendering.
    let mut img = ptr::null_mut();
    ok(unsafe { vz_pipeline_segmentation_preview(p, &mut img) });
    let i = unsafe { &*img };
    assert_eq!((i.width, i.height, i.len), (w, h, (4 * w * h) as usize));
    unsafe { vz_image_free(img) };
    let mut img = ptr::null_mut();
    ok(unsafe { vz_pipeline_render(p, 0.5, ptr::null(), &mut img) });
    let i = unsafe { &*img };
    assert_eq!(i.len, 4 * i.width as usize * i.height as usize);
    assert!(i.width > 0 && i.width <= w);
    unsafe { vz_image_free(img) };

    // Exports.
    let svg = String::from_utf8(export(p, VZExportFormat::Svg, 1.0)).unwrap();
    assert!(svg.contains("<svg"));
    assert!(export(p, VZExportFormat::Pdf, 1.0).starts_with(b"%PDF"));
    assert!(export(p, VZExportFormat::Png, 1.0).starts_with(b"\x89PNG"));

    let cli = cli_svg(cli_args);
    assert_eq!(count_paths(&svg), count_paths(&cli), "FFI and CLI path counts differ");
    assert_eq!(svg, cli, "FFI and CLI SVGs differ");
    eprintln!("paths: ffi {} cli {}", count_paths(&svg), count_paths(&cli));

    // Hiding a region removes its path from the export; showing it restores the SVG.
    ok(unsafe { vz_pipeline_set_region_hidden(p, some_visible, true) });
    let hidden_svg = String::from_utf8(export(p, VZExportFormat::Svg, 1.0)).unwrap();
    assert_eq!(count_paths(&hidden_svg), count_paths(&svg) - 1);
    let mut list = ptr::null_mut();
    ok(unsafe { vz_pipeline_regions(p, &mut list) });
    let l = unsafe { &*list };
    assert!(unsafe { std::slice::from_raw_parts(l.regions, l.region_count) }[some_visible as usize].hidden);
    unsafe { vz_region_list_free(list) };
    ok(unsafe { vz_pipeline_set_region_hidden(p, some_visible, false) });

    unsafe { vz_cancel_token_free(token) };
    unsafe { vz_pipeline_free(p) };
}

#[test]
fn sailboat_crisp_matches_cli() {
    end_to_end(
        settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::FixedCount, 4),
        &["--type", "crisp", "--quality", "high", "--colors", "4"],
    );
}

/// The anti-aliased path (14 paths); ~16 s per conversion in debug builds.
#[test]
#[ignore = "slow in debug builds; run with --ignored (or --release)"]
fn sailboat_blended_matches_cli() {
    end_to_end(
        settings(VZImageType::Blended, VZQuality::High, VZPaletteMode::FixedCount, 4),
        &["--type", "blended", "--quality", "high", "--colors", "4"],
    );
}

#[test]
fn errors_are_codes_plus_message() {
    let mut p = ptr::null_mut();
    assert_eq!(unsafe { vz_pipeline_new_from_bytes(ptr::null(), 0, ptr::null(), &mut p) }, VZStatus::NullArgument);
    assert!(last_error().contains("data"));
    let junk = b"definitely not an image";
    assert_eq!(unsafe { vz_pipeline_new_from_bytes(junk.as_ptr(), junk.len(), ptr::null(), &mut p) }, VZStatus::Image);
    assert!(p.is_null() && !last_error().is_empty());
    assert_eq!(unsafe { vz_pipeline_new_from_bytes(junk.as_ptr(), junk.len(), ptr::null(), ptr::null_mut()) }, VZStatus::NullArgument);

    let p = new_pipeline(&sailboat_bytes());
    assert!(last_error().is_empty(), "success clears the message");
    let mut bad = settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::FixedCount, 4);
    bad.image_type = 42;
    assert_eq!(unsafe { vz_pipeline_set_settings(p, &bad, ptr::null_mut()) }, VZStatus::InvalidArgument);
    assert!(last_error().contains("image_type"));
    let bad = settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::FixedCount, 99);
    assert_eq!(unsafe { vz_pipeline_set_settings(p, &bad, ptr::null_mut()) }, VZStatus::InvalidArgument);
    let bad = settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::Custom, 0);
    assert_eq!(unsafe { vz_pipeline_set_settings(p, &bad, ptr::null_mut()) }, VZStatus::InvalidArgument);
    // Settings unchanged by the failures.
    let mut s: VZSettings = unsafe { std::mem::zeroed() };
    ok(unsafe { vz_pipeline_get_settings(p, &mut s) });
    assert_eq!(s.image_type, VZImageType::Auto as i32);

    assert_eq!(unsafe { vz_pipeline_set_region_hidden(p, 0, true) }, VZStatus::InvalidArgument);
    assert_eq!(unsafe { vz_pipeline_set_region_hidden(p, -1, true) }, VZStatus::InvalidArgument);
    let mut img = ptr::null_mut();
    assert_eq!(unsafe { vz_pipeline_segmentation_preview(p, &mut img) }, VZStatus::NotReady);
    assert_eq!(unsafe { vz_pipeline_render(p, 1.0, ptr::null(), &mut img) }, VZStatus::NotReady);
    let mut buf = ptr::null_mut();
    assert_eq!(unsafe { vz_pipeline_export(p, 7, 1.0, ptr::null(), &mut buf) }, VZStatus::InvalidArgument);
    let opts = VZExportOptions { stack_mode: 9, stroke_shapes: false };
    assert_eq!(unsafe { vz_pipeline_export(p, 0, 1.0, &opts, &mut buf) }, VZStatus::InvalidArgument);
    assert!(last_error().contains("stack_mode"));

    // Regions before tracing: an empty list, not an error.
    let mut list = ptr::null_mut();
    ok(unsafe { vz_pipeline_regions(p, &mut list) });
    assert_eq!(unsafe { &*list }.region_count, 0);
    unsafe { vz_region_list_free(list) };

    assert_eq!(unsafe { vz_pipeline_run(ptr::null_mut(), None, ptr::null_mut(), ptr::null()) }, VZStatus::NullArgument);
    unsafe {
        vz_pipeline_free(p);
        vz_pipeline_free(ptr::null_mut());
        vz_buffer_free(ptr::null_mut());
        vz_image_free(ptr::null_mut());
        vz_region_list_free(ptr::null_mut());
        vz_cancel_token_free(ptr::null_mut());
    }
    assert!(!unsafe { CStr::from_ptr(vz_version()) }.to_bytes().is_empty());
}

#[test]
fn cancellation_and_resume() {
    let p = new_pipeline(&sailboat_bytes());
    let s = settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::FixedCount, 4);
    ok(unsafe { vz_pipeline_set_settings(p, &s, ptr::null_mut()) });

    // A pre-cancelled token stops the run before anything happens.
    let token = vz_cancel_token_new();
    unsafe { vz_cancel_token_cancel(token) };
    assert!(unsafe { vz_cancel_token_is_cancelled(token) });
    assert_eq!(unsafe { vz_pipeline_run(p, None, ptr::null_mut(), token) }, VZStatus::Cancelled);
    assert!(!last_error().is_empty());
    unsafe { vz_cancel_token_reset(token) };

    // The callback returning false at the smoothing stage cancels; earlier stages stay cached.
    let log = Log { cancel_at: Some(VZStage::Smooth), ..Log::default() };
    assert_eq!(unsafe { vz_pipeline_run(p, Some(on_progress), &log as *const Log as *mut c_void, token) }, VZStatus::Cancelled);
    let mut stale = 0;
    ok(unsafe { vz_pipeline_stale_stages(p, &mut stale) });
    assert_eq!(stale, (1 << VZStage::Smooth as u32) | (1 << VZStage::Fit as u32), "stale mask {stale:#b}");

    // Cancel from another thread while the callback is running.
    let token_addr = token as usize;
    struct Remote {
        token: usize,
    }
    unsafe extern "C" fn cancel_remotely(user_data: *mut c_void, _: VZStage, _: f32) -> bool {
        let r = unsafe { &*(user_data as *const Remote) };
        let t = r.token;
        std::thread::spawn(move || unsafe { vz_cancel_token_cancel(t as *const VZCancelToken) }).join().unwrap();
        true
    }
    let remote = Remote { token: token_addr };
    assert_eq!(
        unsafe { vz_pipeline_run(p, Some(cancel_remotely), &remote as *const Remote as *mut c_void, token) },
        VZStatus::Cancelled
    );
    unsafe { vz_cancel_token_reset(token) };

    // Resume: only smooth and fit run.
    let log = Log::default();
    ok(unsafe { vz_pipeline_run(p, Some(on_progress), &log as *const Log as *mut c_void, token) });
    let stages = log.stages.lock().unwrap().clone();
    assert!(!stages.contains(&VZStage::Segment), "{stages:?}");
    assert!(stages.contains(&VZStage::Fit), "{stages:?}");

    // A smoothing-only settings change is not expressible here; a quality change re-runs
    // from segmentation.
    let s2 = settings(VZImageType::Crisp, VZQuality::Low, VZPaletteMode::FixedCount, 4);
    ok(unsafe { vz_pipeline_set_settings(p, &s2, &mut stale) });
    assert_eq!(stale & (1 << VZStage::Segment as u32), 1 << VZStage::Segment as u32);
    assert_eq!(stale & (1 << VZStage::Preprocess as u32), 0);

    unsafe { vz_cancel_token_free(token) };
    unsafe { vz_pipeline_free(p) };
}

/// The SwiftPM package's copy of the header must match the one cbindgen just generated
/// (refresh it with `apps/VectorizerMac/Packages/VectorizerKit/Scripts/build-rust.sh`).
#[test]
fn swift_package_header_is_current() {
    let generated = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("include/vectorizer.h")).unwrap();
    let copy = repo_root().join("apps/VectorizerMac/Packages/VectorizerKit/Sources/CVectorizer/vectorizer.h");
    let copy = std::fs::read_to_string(&copy).unwrap_or_default();
    assert!(generated == copy, "{} is stale; run Scripts/build-rust.sh", "Sources/CVectorizer/vectorizer.h");
}

// ---------------------------------------------------------------- palettes

const FOUR_FILLS: [VZColor; 4] = [
    VZColor { r: 0x00, g: 0x00, b: 0x00, a: 255 },
    VZColor { r: 0x4f, g: 0x86, b: 0xb5, a: 255 },
    VZColor { r: 0xfd, g: 0xf3, b: 0xc4, a: 255 },
    VZColor { r: 0xcf, g: 0xe6, b: 0xf2, a: 255 },
];

/// (first_k, recommended_k, best_score_k, candidates as (colours, score, distortion)).
type Candidates = (u32, u32, u32, Vec<(Vec<VZColor>, f64, f64)>);

fn candidates(p: *mut VZPipeline, k_max: u32) -> Candidates {
    let mut list = ptr::null_mut();
    ok(unsafe { vz_pipeline_palette_candidates(p, k_max, None, ptr::null_mut(), ptr::null(), &mut list) });
    let l = unsafe { &*list };
    let cands = unsafe { std::slice::from_raw_parts(l.candidates, l.candidate_count) };
    let colors = unsafe { std::slice::from_raw_parts(l.colors, l.color_count) };
    let out = cands
        .iter()
        .map(|c| (colors[c.first_color..c.first_color + c.color_count].to_vec(), c.score, c.distortion))
        .collect();
    let r = (l.first_k, l.recommended_k, l.best_score_k, out);
    unsafe { vz_palette_candidates_free(list) };
    r
}

#[test]
fn palette_candidates_extend_like_one_longer_run() {
    let bytes = sailboat_bytes();
    let p = new_pipeline(&bytes);
    let s = settings(VZImageType::Crisp, VZQuality::High, VZPaletteMode::FixedCount, 4);
    ok(unsafe { vz_pipeline_set_settings(p, &s, ptr::null_mut()) });

    let (first_k, rec_k, best_k, c12) = candidates(p, 12);
    assert_eq!(first_k, 2);
    assert_eq!(c12.len(), 11);
    for (i, (cs, score, _)) in c12.iter().enumerate() {
        assert_eq!(cs.len(), i + 2);
        assert!(score.is_finite());
    }
    assert!(rec_k == 0 || (2..=12).contains(&rec_k), "recommended k {rec_k}");
    let argmin = c12.iter().enumerate().min_by(|a, b| a.1.1.total_cmp(&b.1.1)).unwrap().0 as u32 + 2;
    assert_eq!(best_k, argmin);
    // sailboat has a transparent background: some candidate carries an alpha-0 colour.
    assert!(c12.iter().any(|(cs, ..)| cs.iter().any(|c| c.a == 0)));

    // "Add Additional Palette" twice: 13 and 14 appended, earlier candidates unchanged.
    let (_, _, _, c14) = candidates(p, 14);
    assert_eq!(c14.len(), 13);
    assert_eq!(&c14[..11], &c12[..]);
    assert_eq!((c14[11].0.len(), c14[12].0.len()), (13, 14));
    // Out-of-range requests clamp to 12..=24; a smaller request returns the cached set.
    assert_eq!(candidates(p, 99).3.len(), 23);

    // Identical to a fresh pipeline computing 2..=14 in one run.
    let q = new_pipeline(&bytes);
    ok(unsafe { vz_pipeline_set_settings(q, &s, ptr::null_mut()) });
    assert_eq!(candidates(q, 14).3, c14);
    unsafe { vz_pipeline_free(q) };

    // The extended set still serves the palette stage: nothing to recompute there.
    let mut stale = 0;
    ok(unsafe { vz_pipeline_stale_stages(p, &mut stale) });
    assert_eq!(stale & (1 << VZStage::Palette as u32), 0, "stale {stale:#b}");
    assert_eq!(stale & (1 << VZStage::Classify as u32), 0, "stale {stale:#b}");

    // Nearest-colour preview contains only palette colours.
    let pal = &c12[2].0; // k = 4
    let mut img = ptr::null_mut();
    ok(unsafe { vz_pipeline_nearest_color_preview(p, pal.as_ptr(), pal.len(), &mut img) });
    let i = unsafe { &*img };
    let px = unsafe { std::slice::from_raw_parts(i.pixels, i.len) };
    let (mut w, mut h) = (0, 0);
    ok(unsafe { vz_pipeline_image_size(p, &mut w, &mut h) });
    assert_eq!((i.width, i.height), (w, h));
    assert!(px.chunks(4).all(|q| pal.iter().any(|c| [c.r, c.g, c.b, c.a] == q)));
    unsafe { vz_image_free(img) };
    assert_eq!(unsafe { vz_pipeline_nearest_color_preview(p, ptr::null(), 0, &mut img) }, VZStatus::InvalidArgument);
    unsafe { vz_pipeline_free(p) };
}

fn custom_end_to_end(image_type: VZImageType, cli_args: &[&str]) -> usize {
    let p = new_pipeline(&sailboat_bytes());
    let s = settings(image_type, VZQuality::High, VZPaletteMode::Custom, 0);
    // Without colours CUSTOM is rejected; with them it round-trips.
    assert_eq!(unsafe { vz_pipeline_set_settings_with_colors(p, &s, ptr::null(), 0, ptr::null_mut()) }, VZStatus::InvalidArgument);
    let mut stale = 0;
    ok(unsafe { vz_pipeline_set_settings_with_colors(p, &s, FOUR_FILLS.as_ptr(), 4, &mut stale) });
    assert_eq!(stale & (1 << VZStage::Palette as u32), 0, "a custom palette needs no palette run");
    let mut back: VZSettings = unsafe { std::mem::zeroed() };
    ok(unsafe { vz_pipeline_get_settings(p, &mut back) });
    assert_eq!((back.palette_mode, back.color_count), (VZPaletteMode::Custom as i32, 4));
    let mut colors = [VZColor { r: 0, g: 0, b: 0, a: 0 }; 8];
    let mut n = 0;
    ok(unsafe { vz_pipeline_get_custom_palette(p, colors.as_mut_ptr(), colors.len(), &mut n) });
    assert_eq!(&colors[..n], &FOUR_FILLS);
    // Plain set_settings with CUSTOM keeps the colours.
    ok(unsafe { vz_pipeline_set_settings(p, &s, ptr::null_mut()) });

    ok(unsafe { vz_pipeline_run(p, None, ptr::null_mut(), ptr::null()) });
    let svg = String::from_utf8(export(p, VZExportFormat::Svg, 1.0)).unwrap();
    unsafe { vz_pipeline_free(p) };
    let cli = cli_svg(cli_args);
    assert_eq!(count_paths(&svg), count_paths(&cli));
    count_paths(&svg)
}

#[test]
fn custom_palette_crisp_matches_cli() {
    custom_end_to_end(VZImageType::Crisp, &["--type", "crisp", "--quality", "high", "--palette", "#000000,#4f86b5,#fdf3c4,#cfe6f2"]);
}

/// The four fills of the `--colors 4` result as a custom palette reproduce it (14 paths).
#[test]
#[ignore = "slow in debug builds; run with --ignored (or --release)"]
fn custom_palette_blended_matches_colors_4() {
    let n = custom_end_to_end(VZImageType::Blended, &["--type", "blended", "--quality", "high", "--colors", "4"]);
    assert_eq!(n, 14);
}
