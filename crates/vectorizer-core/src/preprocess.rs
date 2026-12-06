//! Stage 0: premultiply, size cap / box downscale, alpha flattening, classifier downsample,
//! and the 5×5 Gaussian.
//!
//! Order: load → cap → flatten → classifier downsample.
//! 1. Premultiply colour by alpha with truncation ([`premultiply`]).
//! 2. Integer-factor box filter when the image exceeds the size cap ([`rescale`]). The default
//!    cap is [`CAP_MAX_PIXELS`]; [`SHRINK_MAX_PIXELS`] is the optional "shrink" choice the UI
//!    offers ([`PreprocessOptions`]).
//! 3. Composite over a background colour ([`flatten`]).
//! 4. Nearest-neighbour copy of ≈150 000 pixels for palette finding / classification when the
//!    working image has more than 200 000 pixels ([`downsample_for_palette`]).
//!
//! `filter_type` and `reduce_noise_order` have no effect: no filter is applied, so
//! they do not change the image. The only smoothing kernel is the fixed 5×5 Gaussian,
//! exposed as [`gaussian5x5`] for the stages that call it.
//!
//! Arithmetic is f32 with the constant `0.003921569` for 1/255 and `(int)(v*255 + 0.5)`
//! rounding, so results are reproducible across platforms.
use rayon::prelude::*;

use crate::params::EngineParams;
use crate::types::{Rgba8, RgbaImage};
use crate::{Error, Progress, Result, Stage};

/// Hard size cap applied after load: saturates at 20 Mpx on any machine with
/// more than 2 GB of RAM (`min(20_000_000, 1000·max(avail/200, total/100))`).
pub const CAP_MAX_PIXELS: u64 = 20_000_000;
/// Target of the UI's "shrink large images" choice.
pub const SHRINK_MAX_PIXELS: u64 = 1_600_000;
/// The classifier downsample copies the image unchanged up to this many pixels (`< 0x30d41`).
pub const DOWNSAMPLE_MAX_UNCHANGED: u64 = 200_000;
/// Pixel count the classifier downsample aims for when it does resample.
pub const DOWNSAMPLE_TARGET_PIXELS: f64 = 150_000.0;
/// Any alpha byte below this means "transparent".
pub const TRANSPARENT_ALPHA_BELOW: u8 = 250;

/// Float form of 1/255.
const INV255: f32 = 0.003_921_569;

#[derive(Clone, Debug, PartialEq)]
pub struct Preprocessed {
    /// The working image every later stage reads (flattened, possibly downsampled, filtered).
    pub working: RgbaImage,
    /// Downsampled copy used by the classifier, if the size rule produced one.
    pub downsampled: Option<RgbaImage>,
    /// working-pixels per input-pixel (1.0 when not downsampled).
    pub scale: f64,
}

/// Knobs of the preprocessing stage that are not engine parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreprocessOptions {
    /// Box-downscale the input when it has more than this many pixels.
    pub max_pixels: u64,
}

impl Default for PreprocessOptions {
    fn default() -> Self {
        Self { max_pixels: CAP_MAX_PIXELS }
    }
}

/// Memory-based size cap, in pixels, from available and total memory in bytes.
/// Provided for callers that want to derive the cap from system memory.
pub fn max_image_size(avail_bytes: u64, total_bytes: u64) -> u64 {
    CAP_MAX_PIXELS.min((avail_bytes / 200).max(total_bytes / 100).saturating_mul(1000))
}

/// Run the stage with the default options (20 Mpx cap). `flatten_over = None` keeps alpha
/// (the working image is then the premultiplied input, in the no-flatten path).
pub fn run(input: &RgbaImage, params: &EngineParams, flatten_over: Option<Rgba8>, progress: &dyn Progress) -> Result<Preprocessed> {
    run_with(input, params, flatten_over, &PreprocessOptions::default(), progress)
}

/// Run the stage with explicit options.
///
/// `scale` is `1/f` for the box factor `f` chosen by [`rescale`] (the exact coordinate mapping of
/// the box filter; the output size is `ceil(w/f) × ceil(h/f)`).
pub fn run_with(
    input: &RgbaImage,
    params: &EngineParams,
    flatten_over: Option<Rgba8>,
    options: &PreprocessOptions,
    progress: &dyn Progress,
) -> Result<Preprocessed> {
    // filter_type / reduce_noise_order are accepted but have no effect.
    let _ = (params.filter_type, params.reduce_noise_order);
    if input.is_empty() {
        return Err(Error::InvalidParameter("empty input image".into()));
    }
    if input.pixels.len() != input.width as usize * input.height as usize {
        return Err(Error::InvalidParameter("pixel buffer does not match image size".into()));
    }
    check(progress, 0.0)?;
    let mut image = premultiply(input);
    let mut scale = 1.0;
    if let Some((scaled, factor)) = rescale(&image, options.max_pixels) {
        image = scaled;
        scale = 1.0 / factor as f64;
    }
    check(progress, 0.4)?;
    let working = match flatten_over {
        Some(bg) => flatten(&image, bg),
        None => image,
    };
    check(progress, 0.7)?;
    let downsampled = downsample_for_palette(&working);
    check(progress, 1.0)?;
    Ok(Preprocessed { working, downsampled, scale })
}

fn check(progress: &dyn Progress, frac: f32) -> Result<()> {
    if progress.report(Stage::Preprocess, frac) { Ok(()) } else { Err(Error::Cancelled) }
}

/// Premultiply: `c = (u8)(int)(c · (a/255))` in f64 for the three colour
/// channels; alpha unchanged.
pub fn premultiply(img: &RgbaImage) -> RgbaImage {
    let pixels = img
        .pixels
        .iter()
        .map(|&[r, g, b, a]| {
            let s = a as f64 / 255.0;
            let m = |c: u8| (c as f64 * s) as u8;
            [m(r), m(g), m(b), a]
        })
        .collect();
    RgbaImage { width: img.width, height: img.height, pixels }
}

/// Whether any alpha byte is below 250.
pub fn is_transparent(img: &RgbaImage) -> bool {
    img.pixels.iter().any(|p| p[3] < TRANSPARENT_ALPHA_BELOW)
}

/// Box factor `f = ceil(sqrt(w·h / max_pixels))` and output size
/// `ceil(w·(1/f)) × ceil(h·(1/f))`, in f64 arithmetic.
pub fn compute_new_size(width: u32, height: u32, max_pixels: u64) -> (u32, u32, u32) {
    let f = ((width as f64 * height as f64) / max_pixels as f64).sqrt().ceil().max(1.0);
    let nw = (width as f64 * (1.0 / f)).ceil() as u32;
    let nh = (height as f64 * (1.0 / f)).ceil() as u32;
    (f as u32, nw, nh)
}

/// When `w·h > max_pixels`, replace each `f×f` block
/// (smaller at the right/bottom edge) by its plain mean, all four channels, in f32.
/// Returns the image and `f`, or `None` when no rescale is needed.
pub fn rescale(img: &RgbaImage, max_pixels: u64) -> Option<(RgbaImage, u32)> {
    let (w, h) = (img.width as usize, img.height as usize);
    if (w * h) as u64 <= max_pixels.max(1) {
        return None;
    }
    let (f, nw, nh) = compute_new_size(img.width, img.height, max_pixels.max(1));
    let (f, nwu, nhu) = (f as usize, nw as usize, nh as usize);
    let mut out = RgbaImage::new(nw, nh);
    let mut acc = vec![[0f32; 4]; nwu];
    for by in 0..nhu {
        acc.fill([0.0; 4]);
        let y0 = by * f;
        let rows = f.min(h.saturating_sub(y0));
        for y in y0..y0 + rows {
            for (bx, a) in acc.iter_mut().enumerate() {
                let x0 = bx * f;
                let cols = f.min(w.saturating_sub(x0));
                if cols == 0 {
                    continue;
                }
                let wgt = (1.0 / cols as f32) * (1.0 / rows as f32);
                for x in x0..x0 + cols {
                    let p = img.pixels[y * w + x];
                    for c in 0..4 {
                        a[c] += p[c] as f32 * INV255 * wgt;
                    }
                }
            }
        }
        for (bx, a) in acc.iter().enumerate() {
            out.pixels[by * nwu + bx] = a.map(|v| (v * 255.0 + 0.5) as i32 as u8);
        }
    }
    Some((out, f as u32))
}

/// Composite the premultiplied image over `bg`
/// (byte order equal to the pixel order):
/// `out_c = (int)(((1−a)·bg_c/255 + p_c/255)·255 + 0.5)`, alpha `(1−a)·bg_a/255 + a`, in f32.
/// With an opaque background the result is opaque.
pub fn flatten(img: &RgbaImage, bg: Rgba8) -> RgbaImage {
    let to_byte = |v: f32| (v * 255.0 + 0.5) as i32 as u8;
    let pixels = img
        .pixels
        .iter()
        .map(|p| {
            let a = p[3] as f32 * INV255;
            let ia = 1.0 - a;
            // Multiplication order per channel is fixed (f32 is not associative).
            [
                to_byte(ia * bg[0] as f32 * INV255 + p[0] as f32 * INV255),
                to_byte(bg[1] as f32 * INV255 * ia + p[1] as f32 * INV255),
                to_byte(bg[2] as f32 * INV255 * ia + p[2] as f32 * INV255),
                to_byte(bg[3] as f32 * INV255 * ia + a),
            ]
        })
        .collect();
    RgbaImage { width: img.width, height: img.height, pixels }
}

/// Classifier downsample size rule: `None` when the image has at most 200 000
/// pixels (the working image is then used as is), else
/// `s = sqrt(150000 / (w·h))`, `nw = (int)(w·s + 0.5)`, `nh = (int)(h·s + 0.5)`.
pub fn downsampled_size(width: u32, height: u32) -> Option<(u32, u32)> {
    let n = width as u64 * height as u64;
    if n <= DOWNSAMPLE_MAX_UNCHANGED {
        return None;
    }
    let s = (DOWNSAMPLE_TARGET_PIXELS / n as f64).sqrt();
    let nw = ((width as f64 * s + 0.5) as u32).max(1);
    let nh = ((height as f64 * s + 0.5) as u32).max(1);
    Some((nw, nh))
}

/// Nearest-neighbour point sampling,
/// `sx = (int)((ox + 0.5) · (w / nw))` in f64 (same rule for y); the index is clamped to
/// `w − 1` for safety. Aliased and anti-aliased inputs use the same routine.
pub fn downsample_for_palette(img: &RgbaImage) -> Option<RgbaImage> {
    let (nw, nh) = downsampled_size(img.width, img.height)?;
    let (w, h) = (img.width, img.height);
    let (rx, ry) = (w as f64 / nw as f64, h as f64 / nh as f64);
    let xs: Vec<u32> = (0..nw).map(|ox| (((ox as f64 + 0.5) * rx) as u32).min(w - 1)).collect();
    let mut out = RgbaImage::new(nw, nh);
    for oy in 0..nh {
        let sy = (((oy as f64 + 0.5) * ry) as u32).min(h - 1);
        for (ox, &sx) in xs.iter().enumerate() {
            out.pixels[oy as usize * nw as usize + ox] = img.get(sx, sy);
        }
    }
    Some(out)
}

/// The normalised 5×5 Gaussian used for blurring: `K[dy][dx] ∝ exp(−(8/9)(dx² + dy²))`
/// (σ = 0.75), rows indexed by `dy + 2`.
pub fn gaussian_kernel() -> [[f64; 5]; 5] {
    let mut k = [[0.0; 5]; 5];
    for (j, row) in k.iter_mut().enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            let (dx, dy) = (i as f64 - 2.0, j as f64 - 2.0);
            *v = (-(8.0 / 9.0) * (dx * dx + dy * dy)).exp();
        }
    }
    let sum: f64 = k.iter().flatten().sum();
    k.iter_mut().flatten().for_each(|v| *v *= 1.0 / sum);
    k
}

/// 5×5 Gaussian over all four channels. At the border the
/// kernel is renormalised over the in-bounds taps (`wsum` in f64). Accumulation in f32:
/// `acc += (f32)K · byte · (1/255)`, output `(int)(acc · (f32)(1/wsum) · 255 + 0.5)`.
pub fn gaussian5x5(img: &RgbaImage) -> RgbaImage {
    let k = gaussian_kernel();
    let (w, h) = (img.width as i64, img.height as i64);
    let mut out = RgbaImage::new(img.width, img.height);
    if w == 0 {
        return out;
    }
    // Rows are independent: each output pixel depends only on the input (parallel, identical).
    out.pixels.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        let y = y as i64;
        for x in 0..w {
            let mut acc = [0f32; 4];
            let mut wsum = 0f64;
            for dy in -2..=2i64 {
                let yy = y + dy;
                if yy < 0 || yy >= h {
                    continue;
                }
                for dx in -2..=2i64 {
                    let xx = x + dx;
                    if xx < 0 || xx >= w {
                        continue;
                    }
                    let kv = k[(dy + 2) as usize][(dx + 2) as usize];
                    wsum += kv;
                    let kf = kv as f32;
                    let p = img.pixels[(yy * w + xx) as usize];
                    for c in 0..4 {
                        acc[c] += kf * p[c] as f32 * INV255;
                    }
                }
            }
            let inv = (1.0 / wsum) as f32;
            row[x as usize] = acc.map(|v| (v * inv * 255.0 + 0.5) as i32 as u8);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Preset;
    use crate::NoProgress;

    fn params() -> EngineParams {
        EngineParams::preset(Preset::ArtworkCrispHigh).unwrap()
    }

    #[test]
    fn premultiply_truncates() {
        let img = RgbaImage { width: 2, height: 1, pixels: vec![[200, 255, 1, 128], [10, 20, 30, 255]] };
        let p = premultiply(&img);
        // 200·128/255 = 100.39 → 100; 255·128/255 = 128; 1·128/255 = 0.50 → 0.
        assert_eq!(p.pixels, vec![[100, 128, 0, 128], [10, 20, 30, 255]]);
    }

    #[test]
    fn flatten_over_white_and_black() {
        let img = RgbaImage {
            width: 3,
            height: 1,
            pixels: vec![[0, 0, 0, 0], [255, 0, 0, 255], [200, 255, 1, 128]],
        };
        let pre = premultiply(&img);
        let white = flatten(&pre, [255; 4]);
        assert_eq!(white.pixels[0], [255, 255, 255, 255]);
        assert_eq!(white.pixels[1], [255, 0, 0, 255]);
        // premultiplied (100,128,0,128): 127·(255/255)+100 = 227, 255, 127, alpha 255.
        assert_eq!(white.pixels[2], [227, 255, 127, 255]);
        let black = flatten(&pre, [0, 0, 0, 255]);
        assert_eq!(black.pixels[0], [0, 0, 0, 255]);
        assert_eq!(black.pixels[2], [100, 128, 0, 255]);
    }

    #[test]
    fn opaque_input_passes_through_unchanged() {
        let img = RgbaImage { width: 4, height: 3, pixels: (0..12u8).map(|i| [i * 20, 255 - i, i, 255]).collect() };
        let out = run(&img, &params(), Some([255; 4]), &NoProgress).unwrap();
        assert_eq!(out.working, img);
        assert_eq!(out.downsampled, None);
        assert_eq!(out.scale, 1.0);
    }

    #[test]
    fn keep_alpha_yields_premultiplied() {
        let img = RgbaImage { width: 1, height: 1, pixels: vec![[200, 100, 50, 51]] };
        let out = run(&img, &params(), None, &NoProgress).unwrap();
        assert_eq!(out.working, premultiply(&img));
        assert!(is_transparent(&out.working));
    }

    #[test]
    fn transparency_threshold() {
        assert!(!is_transparent(&RgbaImage::filled(2, 2, [0, 0, 0, 250])));
        assert!(is_transparent(&RgbaImage::filled(2, 2, [0, 0, 0, 249])));
    }

    #[test]
    fn new_size_rule() {
        // 10×10 = 100 px, cap 30 → f = ceil(sqrt(3.33)) = 2 → 5×5.
        assert_eq!(compute_new_size(10, 10, 30), (2, 5, 5));
        // 7×5 = 35, cap 10 → f = ceil(1.87) = 2 → 4×3 (edge blocks smaller).
        assert_eq!(compute_new_size(7, 5, 10), (2, 4, 3));
        // 6000×4000 at 20 Mpx: f = ceil(sqrt(1.2)) = 2.
        assert_eq!(compute_new_size(6000, 4000, CAP_MAX_PIXELS), (2, 3000, 2000));
        assert_eq!(compute_new_size(3000, 2000, SHRINK_MAX_PIXELS), (2, 1500, 1000));
    }

    #[test]
    fn box_filter_means_blocks() {
        // 3×1 image, cap 2 → f = 2 → 2×1: block 0 = mean of px 0,1; block 1 = px 2 alone.
        let img = RgbaImage { width: 3, height: 1, pixels: vec![[0, 10, 255, 255], [255, 11, 0, 255], [7, 8, 9, 10]] };
        let (out, f) = rescale(&img, 2).unwrap();
        assert_eq!(f, 2);
        assert_eq!((out.width, out.height), (2, 1));
        // (0+255)/2 = 127.5 → 128 (f32 rounding), (10+11)/2 = 10.5 → 11.
        assert_eq!(out.pixels, vec![[128, 11, 128, 255], [7, 8, 9, 10]]);
        assert!(rescale(&img, 3).is_none());
    }

    #[test]
    fn run_applies_cap_and_reports_scale() {
        let img = RgbaImage::filled(10, 10, [9, 8, 7, 255]);
        let opts = PreprocessOptions { max_pixels: 30 };
        let out = run_with(&img, &params(), Some([255; 4]), &opts, &NoProgress).unwrap();
        assert_eq!((out.working.width, out.working.height), (5, 5));
        assert_eq!(out.scale, 0.5);
        assert!(out.working.pixels.iter().all(|&p| p == [9, 8, 7, 255]));
    }

    #[test]
    fn downsample_rule() {
        assert_eq!(downsampled_size(400, 500), None); // exactly 200 000
        // 800×800 = 640 000 → s = sqrt(150000/640000) = 0.4841 → 387×387.
        assert_eq!(downsampled_size(800, 800), Some((387, 387)));
        assert_eq!(downsampled_size(1000, 201), Some((864, 174)));
    }

    #[test]
    fn downsample_is_nearest_neighbour() {
        let (w, h) = (800u32, 800u32);
        let pixels = (0..w * h).map(|i| [(i % w % 256) as u8, (i / w % 256) as u8, 0, 255]).collect();
        let img = RgbaImage { width: w, height: h, pixels };
        let d = downsample_for_palette(&img).unwrap();
        assert_eq!((d.width, d.height), (387, 387));
        let r = 800.0 / 387.0;
        for (ox, oy) in [(0u32, 0u32), (1, 2), (386, 386), (200, 100)] {
            let sx = ((ox as f64 + 0.5) * r) as u32;
            let sy = ((oy as f64 + 0.5) * r) as u32;
            assert_eq!(d.get(ox, oy), img.get(sx, sy));
        }
        let out = run(&img, &params(), Some([255; 4]), &NoProgress).unwrap();
        assert_eq!(out.downsampled, Some(d));
    }

    #[test]
    fn gaussian_kernel_shape() {
        let k = gaussian_kernel();
        let sum: f64 = k.iter().flatten().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        let c = k[2][2];
        assert!((k[2][3] / c - (-8.0f64 / 9.0).exp()).abs() < 1e-12);
        assert!((k[0][0] / c - (-64.0f64 / 9.0).exp()).abs() < 1e-12);
        assert_eq!(k[1][2], k[2][1]);
    }

    #[test]
    fn gaussian_preserves_constant_and_blurs_impulse() {
        let flat = RgbaImage::filled(6, 4, [10, 200, 33, 255]);
        assert_eq!(gaussian5x5(&flat), flat);
        let mut img = RgbaImage::filled(9, 9, [0, 0, 0, 255]);
        img.set(4, 4, [255, 255, 255, 255]);
        let b = gaussian5x5(&img);
        let k = gaussian_kernel();
        let expect = |v: f64| (v * 255.0 + 0.5) as u8;
        assert_eq!(b.get(4, 4)[0], expect(k[2][2]));
        assert_eq!(b.get(5, 4)[0], expect(k[2][3]));
        assert_eq!(b.get(4, 4)[3], 255);
        assert_eq!(b.get(0, 0)[0], 0);
    }

    #[test]
    fn cancellation() {
        struct Stop;
        impl Progress for Stop {
            fn report(&self, _: Stage, _: f32) -> bool {
                false
            }
        }
        let img = RgbaImage::filled(2, 2, [0, 0, 0, 255]);
        assert!(matches!(run(&img, &params(), None, &Stop), Err(Error::Cancelled)));
    }

    #[test]
    fn empty_input_is_an_error() {
        let img = RgbaImage::new(0, 0);
        assert!(run(&img, &params(), None, &NoProgress).is_err());
    }
}
