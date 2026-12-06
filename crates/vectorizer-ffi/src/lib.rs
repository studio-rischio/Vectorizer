//! C ABI over `vectorizer-core`. The header `include/vectorizer.h` is generated from
//! this file by cbindgen (`build.rs`).
//!
//! # Conventions
//! * Every function returns a [`VZStatus`] (or a value that cannot fail). On failure a
//!   human-readable message is available from [`vz_last_error`] on the same thread until the
//!   next call into the library on that thread.
//! * No panic crosses the boundary: every entry point runs under `catch_unwind`; a panic is
//!   reported as [`VZStatus::Internal`]. After an internal error the pipeline object may hold
//!   partially updated caches; it stays memory-safe and can be freed or re-run.
//! * Objects returned through out-pointers ([`VZPipeline`], [`VZBuffer`], [`VZImage`],
//!   [`VZRegionList`], [`VZCancelToken`]) are owned by the caller and released with the
//!   matching `*_free` function. `*_free(NULL)` is a no-op.
//! * A `VZPipeline` is not thread-safe: calls on one pipeline must be serialised (the Swift
//!   actor does this). A `VZCancelToken` may be used from any thread at any time.
//! * Enumerated inputs are passed as `int32_t` holding a `VZ...` enumerator; out-of-range
//!   values are rejected with [`VZStatus::InvalidArgument`].
//! * Coordinates are image pixels, origin top-left, y down. Pixel buffers are straight
//!   (un-premultiplied) RGBA8, row-major, tightly packed (`stride = 4 * width`).
#![allow(clippy::missing_safety_doc)] // Safety requirements are stated once per function in prose below.

mod regions;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use vectorizer_core::export::{ExportOptions, StackMode};
use vectorizer_core::pipeline::{CancelToken, Cancellable, Pipeline, Recommendation};
use vectorizer_core::settings::{FlattenMode, ImageCategory, PaletteMode, Quality, Settings};
use vectorizer_core::types::{Color4, RgbaImage};
use vectorizer_core::{Error, Progress, Stage};

pub use regions::{VZPoint, VZPolyline, VZRect, VZRegion, VZRegionList};

// ---------------------------------------------------------------- status and errors

/// Result code of every fallible call. `VZ_STATUS_OK` is zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZStatus {
    Ok = 0,
    /// A required pointer argument was NULL.
    NullArgument = 1,
    /// A setting, enumerator, id or size is out of range.
    InvalidArgument = 2,
    /// The image bytes could not be decoded.
    Image = 3,
    /// An I/O error inside the engine.
    Io = 4,
    /// A pipeline stage failed.
    Stage = 5,
    /// The run was cancelled (cancel token, progress callback returning false).
    Cancelled = 6,
    /// The requested result does not exist yet (e.g. export before run).
    NotReady = 7,
    /// A bug in the engine (a caught panic).
    Internal = 8,
    /// A built-in preset failed to parse.
    Preset = 9,
}

struct Failure(VZStatus, String);

type FfiResult<T = ()> = Result<T, Failure>;

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        let status = match &e {
            Error::Image(_) => VZStatus::Image,
            Error::PresetParse { .. } => VZStatus::Preset,
            Error::NotReady(_) => VZStatus::NotReady,
            Error::InvalidParameter(_) => VZStatus::InvalidArgument,
            Error::Stage { .. } => VZStatus::Stage,
            Error::Cancelled => VZStatus::Cancelled,
            Error::Io(_) => VZStatus::Io,
        };
        Failure(status, e.to_string())
    }
}

fn invalid(msg: impl Into<String>) -> Failure {
    Failure(VZStatus::InvalidArgument, msg.into())
}

fn null(name: &str) -> Failure {
    Failure(VZStatus::NullArgument, format!("argument `{name}` is NULL"))
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: &str) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Run `f` with panics caught, record the error message, return the status.
fn guard(f: impl FnOnce() -> FfiResult) -> VZStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set_last_error("");
            VZStatus::Ok
        }
        Ok(Err(Failure(status, msg))) => {
            set_last_error(&msg);
            status
        }
        Err(payload) => {
            set_last_error(&format!("internal error (panic): {}", panic_message(&*payload)));
            VZStatus::Internal
        }
    }
}

/// Message of the last failed call on this thread (UTF-8, NUL-terminated; empty after a
/// successful call). The pointer stays valid until the next call into this library on the
/// same thread; copy it if you need to keep it. Never NULL.
#[unsafe(no_mangle)]
pub extern "C" fn vz_last_error() -> *const c_char {
    catch_unwind(|| LAST_ERROR.with(|e| e.borrow().as_ptr())).unwrap_or(c"internal error".as_ptr())
}

/// Library version, e.g. `"0.1.0"` (static string).
#[unsafe(no_mangle)]
pub extern "C" fn vz_version() -> *const c_char {
    static VERSION: &CStr = match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(v) => v,
        Err(_) => c"unknown",
    };
    VERSION.as_ptr()
}

// ---------------------------------------------------------------- enums

/// Pipeline stages, in run order (progress callback, stale-stage bit masks: bit `1 << stage`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZStage {
    Preprocess = 0,
    Classify = 1,
    Palette = 2,
    Segment = 3,
    Trace = 4,
    Smooth = 5,
    Fit = 6,
    Export = 7,
}

impl From<Stage> for VZStage {
    fn from(s: Stage) -> Self {
        match s {
            Stage::Preprocess => VZStage::Preprocess,
            Stage::Classify => VZStage::Classify,
            Stage::Palette => VZStage::Palette,
            Stage::Segment => VZStage::Segment,
            Stage::Trace => VZStage::Trace,
            Stage::Smooth => VZStage::Smooth,
            Stage::Fit => VZStage::Fit,
            Stage::Export => VZStage::Export,
        }
    }
}

fn stage_mask(stages: &[Stage]) -> u32 {
    stages.iter().fold(0, |m, &s| m | 1 << VZStage::from(s) as u32)
}

/// Image type (`VZSettings::image_type`, `VZRecommendation::image_type`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZImageType {
    /// Let the classifier decide (settings only).
    Auto = 0,
    Photo = 1,
    /// Artwork with blended (anti-aliased) edges.
    Blended = 2,
    /// Artwork without blending (crisp, aliased).
    Crisp = 3,
}

/// Input quality (`VZSettings::quality`, `VZRecommendation::quality`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZQuality {
    /// Let the classifier decide (settings only).
    Auto = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    /// The most detailed level.
    VeryHigh = 4,
}

/// Palette mode (`VZSettings::palette_mode`, `VZRecommendation::palette_mode`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZPaletteMode {
    /// Let the classifier decide (settings only).
    Auto = 0,
    TwoColors = 1,
    /// `color_count` colours (2..=24) chosen by the engine.
    FixedCount = 2,
    /// Unlimited colours.
    Flexible = 3,
    /// User-supplied colours: set them with `vz_pipeline_set_settings_with_colors`, read them
    /// with `vz_pipeline_get_custom_palette`. Plain `vz_pipeline_set_settings` accepts CUSTOM
    /// only to keep the current custom palette.
    Custom = 4,
}

/// Export format (`vz_pipeline_export`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZExportFormat {
    Svg = 0,
    Pdf = 1,
    /// PNG file bytes rendered at `png_scale` output pixels per image pixel.
    Png = 2,
}

/// Shape stacking (`VZExportOptions::stack_mode`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VZStackMode {
    Stack = 0,
    CutOuts = 1,
    /// Cut-outs grouped by colour (the default).
    CutOutsGrouped = 2,
}

// ---------------------------------------------------------------- plain structs

/// The basic settings (automatic mode). A zeroed struct means fully automatic,
/// alpha kept, seed 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VZSettings {
    /// A `VZImageType`.
    pub image_type: i32,
    /// A `VZQuality`.
    pub quality: i32,
    /// A `VZPaletteMode`.
    pub palette_mode: i32,
    /// Colour count for `VZ_PALETTE_MODE_FIXED_COUNT` (2..=24); ignored otherwise (get
    /// reports 2 for two colours and the colour count of a custom palette).
    pub color_count: u32,
    /// `true` = composite the image over `flatten_color` before processing; `false` = keep alpha.
    pub flatten: bool,
    /// Straight RGBA8 flatten colour.
    pub flatten_color: [u8; 4],
    /// RNG seed for k-means initialisation and the AA perturbation.
    pub seed: u64,
}

/// What the classifier recommends.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VZRecommendation {
    /// A `VZImageType` (never AUTO).
    pub image_type: i32,
    /// A `VZQuality` (never AUTO).
    pub quality: i32,
    /// `VZ_PALETTE_MODE_TWO_COLORS`, `_FIXED_COUNT` or `_FLEXIBLE`.
    pub palette_mode: i32,
    /// 2..=12 (12 for flexible).
    pub color_count: u32,
}

/// Export options. Pass NULL to `vz_pipeline_export` for the defaults (grouped cut-outs,
/// no stroke). Plain stacking is switched to cut-outs automatically when the image has
/// transparency or a region is hidden.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VZExportOptions {
    /// A `VZStackMode`.
    pub stack_mode: i32,
    /// Stroke each shape in its own colour (seam defence).
    pub stroke_shapes: bool,
}

/// An owned byte buffer (export output). Free with `vz_buffer_free`.
#[repr(C)]
pub struct VZBuffer {
    pub data: *mut u8,
    pub len: usize,
}

/// An owned straight-RGBA8 image, `4 * width * height` bytes. Free with `vz_image_free`.
#[repr(C)]
pub struct VZImage {
    pub width: u32,
    pub height: u32,
    pub pixels: *mut u8,
    pub len: usize,
}

/// Progress callback: `stage` and its completed `fraction` (0..=1). Return `false` to
/// request cancellation. It may be called from engine worker threads (one at a time is not
/// guaranteed), so it must be thread-safe; it must not call back into the same pipeline.
pub type VZProgressCallback = Option<unsafe extern "C" fn(user_data: *mut c_void, stage: VZStage, fraction: f32) -> bool>;

// ---------------------------------------------------------------- opaque handles

/// The incremental pipeline: an image, its settings and the cached stage results.
pub struct VZPipeline {
    inner: Pipeline,
}

/// A thread-safe cancellation flag shared between the caller and a running call.
pub struct VZCancelToken {
    token: CancelToken,
}

struct CallbackProgress {
    cb: VZProgressCallback,
    user_data: *mut c_void,
}

// SAFETY: the caller of `vz_pipeline_run` / `vz_pipeline_classify` promises that the
// callback and its `user_data` may be used from any thread (documented on VZProgressCallback).
unsafe impl Sync for CallbackProgress {}

impl Progress for CallbackProgress {
    fn report(&self, stage: Stage, fraction: f32) -> bool {
        match self.cb {
            // SAFETY: see the Sync impl; the callback is a valid function pointer by contract.
            Some(f) => unsafe { f(self.user_data, stage.into(), fraction) },
            None => true,
        }
    }
}

/// Run `f` with the caller's progress callback and cancel token combined.
fn with_progress<T>(
    cb: VZProgressCallback,
    user_data: *mut c_void,
    cancel: *const VZCancelToken,
    f: impl FnOnce(&dyn Progress) -> vectorizer_core::Result<T>,
) -> FfiResult<T> {
    let progress = CallbackProgress { cb, user_data };
    let local = CancelToken::new();
    // SAFETY: a non-NULL cancel token is a live handle from vz_cancel_token_new.
    let token = unsafe { cancel.as_ref() }.map_or(&local, |t| &t.token);
    if token.is_cancelled() {
        return Err(Failure(VZStatus::Cancelled, Error::Cancelled.to_string()));
    }
    let wrapped = Cancellable { inner: &progress, token };
    f(&wrapped).map_err(Failure::from)
}

unsafe fn pipeline_mut<'a>(p: *mut VZPipeline) -> FfiResult<&'a mut Pipeline> {
    // SAFETY: a non-NULL pipeline is a live handle from vz_pipeline_new_from_bytes, used by
    // one thread at a time.
    unsafe { p.as_mut() }.map(|p| &mut p.inner).ok_or_else(|| null("pipeline"))
}

unsafe fn pipeline_ref<'a>(p: *const VZPipeline) -> FfiResult<&'a Pipeline> {
    // SAFETY: as pipeline_mut.
    unsafe { p.as_ref() }.map(|p| &p.inner).ok_or_else(|| null("pipeline"))
}

unsafe fn out_ptr<'a, T>(p: *mut T, name: &str) -> FfiResult<&'a mut T> {
    // SAFETY: a non-NULL out pointer points to writable storage for one T.
    unsafe { p.as_mut() }.ok_or_else(|| null(name))
}

// ---------------------------------------------------------------- pipeline lifetime

/// Decode an image file held in memory (PNG, JPEG, GIF, BMP, TIFF, WebP) and create a
/// pipeline with default (automatic) settings.
///
/// `file_extension` (e.g. `".png"`, may be NULL) feeds the classifier, which tests it
/// case-sensitively. On success `*out` receives a new pipeline.
///
/// Safety: `data` points to `len` readable bytes; `file_extension` is NULL or a
/// NUL-terminated string; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_new_from_bytes(
    data: *const u8,
    len: usize,
    file_extension: *const c_char,
    out: *mut *mut VZPipeline,
) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        if data.is_null() {
            return Err(null("data"));
        }
        // SAFETY: caller contract.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        let ext = if file_extension.is_null() {
            String::new()
        } else {
            // SAFETY: caller contract.
            unsafe { CStr::from_ptr(file_extension) }.to_str().map_err(|_| invalid("file_extension is not UTF-8"))?.to_owned()
        };
        let img = vectorizer_core::io::load_image_from_memory(bytes)?;
        if img.width == 0 || img.height == 0 {
            return Err(Failure(VZStatus::Image, "the image is empty".into()));
        }
        let ext = normalise_extension(&ext);
        let pipeline = Pipeline::new(img, Settings::default()).with_file_extension(ext);
        *out = Box::into_raw(Box::new(VZPipeline { inner: pipeline }));
        Ok(())
    })
}

/// The CLI passes `".png"`-style extensions; accept `"png"` too.
fn normalise_extension(ext: &str) -> String {
    if ext.is_empty() || ext.starts_with('.') { ext.to_owned() } else { format!(".{ext}") }
}

/// Free a pipeline. NULL is ignored.
///
/// Safety: `p` is NULL or a pipeline from `vz_pipeline_new_from_bytes` not yet freed, and no
/// other call on it is in progress.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_free(p: *mut VZPipeline) {
    if !p.is_null() {
        // SAFETY: caller contract; drop cannot panic in practice, but stay defensive.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(p) })));
    }
}

/// Input image size in pixels.
///
/// Safety: `p` is a live pipeline; `width` and `height` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_image_size(p: *const VZPipeline, width: *mut u32, height: *mut u32) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_ref(p)? };
        let (w, h) = unsafe { (out_ptr(width, "width")?, out_ptr(height, "height")?) };
        *w = p.input().width;
        *h = p.input().height;
        Ok(())
    })
}

// ---------------------------------------------------------------- settings

fn category_to_c(c: Option<ImageCategory>) -> i32 {
    (match c {
        None => VZImageType::Auto,
        Some(ImageCategory::Photograph) => VZImageType::Photo,
        Some(ImageCategory::ArtworkBlended) => VZImageType::Blended,
        Some(ImageCategory::ArtworkCrisp) => VZImageType::Crisp,
    }) as i32
}

fn category_from_c(v: i32) -> FfiResult<Option<ImageCategory>> {
    Ok(match v {
        x if x == VZImageType::Auto as i32 => None,
        x if x == VZImageType::Photo as i32 => Some(ImageCategory::Photograph),
        x if x == VZImageType::Blended as i32 => Some(ImageCategory::ArtworkBlended),
        x if x == VZImageType::Crisp as i32 => Some(ImageCategory::ArtworkCrisp),
        _ => return Err(invalid(format!("image_type {v} is not a VZImageType"))),
    })
}

fn quality_to_c(q: Option<Quality>) -> i32 {
    (match q {
        None => VZQuality::Auto,
        Some(Quality::Low) => VZQuality::Low,
        Some(Quality::Medium) => VZQuality::Medium,
        Some(Quality::High) => VZQuality::High,
        Some(Quality::VeryHigh) => VZQuality::VeryHigh,
    }) as i32
}

fn quality_from_c(v: i32) -> FfiResult<Option<Quality>> {
    Ok(match v {
        x if x == VZQuality::Auto as i32 => None,
        x if x == VZQuality::Low as i32 => Some(Quality::Low),
        x if x == VZQuality::Medium as i32 => Some(Quality::Medium),
        x if x == VZQuality::High as i32 => Some(Quality::High),
        x if x == VZQuality::VeryHigh as i32 => Some(Quality::VeryHigh),
        _ => return Err(invalid(format!("quality {v} is not a VZQuality"))),
    })
}

fn palette_to_c(p: &PaletteMode) -> (i32, u32) {
    match p {
        PaletteMode::Auto => (VZPaletteMode::Auto as i32, 0),
        PaletteMode::TwoColors => (VZPaletteMode::TwoColors as i32, 2),
        PaletteMode::FixedCount(n) => (VZPaletteMode::FixedCount as i32, u32::from(*n)),
        PaletteMode::Flexible => (VZPaletteMode::Flexible as i32, 0),
        PaletteMode::Fixed(cs) => (VZPaletteMode::Custom as i32, cs.len() as u32),
    }
}

fn settings_to_c(s: &Settings) -> VZSettings {
    let (palette_mode, color_count) = palette_to_c(&s.palette);
    let (flatten, flatten_color) = match s.flatten {
        FlattenMode::Color(c) => (true, c),
        FlattenMode::Keep => (false, [0; 4]),
    };
    VZSettings {
        image_type: category_to_c(s.category),
        quality: quality_to_c(s.quality),
        palette_mode,
        color_count,
        flatten,
        flatten_color,
        seed: s.seed,
    }
}

/// `c` applied over `current` (advanced settings and a custom palette are kept).
fn settings_from_c(c: &VZSettings, current: &Settings) -> FfiResult<Settings> {
    let mut s = current.clone();
    s.category = category_from_c(c.image_type)?;
    s.quality = quality_from_c(c.quality)?;
    s.palette = match c.palette_mode {
        x if x == VZPaletteMode::Auto as i32 => PaletteMode::Auto,
        x if x == VZPaletteMode::TwoColors as i32 => PaletteMode::TwoColors,
        x if x == VZPaletteMode::FixedCount as i32 => {
            let max = vectorizer_core::pipeline::MAX_PALETTE_COLORS as u32;
            if !(2..=max).contains(&c.color_count) {
                return Err(invalid(format!("color_count must be 2..={max}, got {}", c.color_count)));
            }
            PaletteMode::FixedCount(c.color_count as u8)
        }
        x if x == VZPaletteMode::Flexible as i32 => PaletteMode::Flexible,
        x if x == VZPaletteMode::Custom as i32 => match &current.palette {
            PaletteMode::Fixed(_) => current.palette.clone(),
            _ => return Err(invalid("VZ_PALETTE_MODE_CUSTOM can only keep an existing custom palette")),
        },
        v => return Err(invalid(format!("palette_mode {v} is not a VZPaletteMode"))),
    };
    s.flatten = if c.flatten { FlattenMode::Color(c.flatten_color) } else { FlattenMode::Keep };
    s.seed = c.seed;
    Ok(s)
}

/// Read the current settings.
///
/// Safety: `p` is a live pipeline; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_get_settings(p: *const VZPipeline, out: *mut VZSettings) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_ref(p)? };
        *unsafe { out_ptr(out, "out")? } = settings_to_c(p.settings());
        Ok(())
    })
}

/// Replace the settings. Nothing runs. `stale_stages` (may be NULL) receives a bit mask
/// (`1 << VZStage`) of the stages the next `vz_pipeline_run` will execute. On error the
/// settings are unchanged.
///
/// Safety: `p` is a live pipeline; `settings` is readable; `stale_stages` is NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_set_settings(
    p: *mut VZPipeline,
    settings: *const VZSettings,
    stale_stages: *mut u32,
) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_mut(p)? };
        // SAFETY: caller contract.
        let c = unsafe { settings.as_ref() }.ok_or_else(|| null("settings"))?;
        set_settings_impl(p, c, None, stale_stages)
    })
}

/// Apply `c` (with `palette` overriding its palette when given) and report the stale stages.
fn set_settings_impl(p: &mut Pipeline, c: &VZSettings, palette: Option<PaletteMode>, stale_stages: *mut u32) -> FfiResult {
    let mut base = p.settings().clone();
    if let Some(pal) = palette {
        base.palette = pal;
    }
    let new = settings_from_c(c, &base)?;
    // Validate up front (explicit choices only; automatic ones resolve at run time).
    vectorizer_core::pipeline::resolve(&new, Some(&placeholder_recommendation()))?;
    let old = p.settings().clone();
    let stale = match p.set_settings(new) {
        Ok(s) => s,
        Err(e) => {
            let _ = p.set_settings(old);
            return Err(e.into());
        }
    };
    // SAFETY: caller contract: `stale_stages` is NULL or writable.
    if let Some(out) = unsafe { stale_stages.as_mut() } {
        *out = stage_mask(&stale);
    }
    Ok(())
}

/// A recommendation used only to validate settings whose automatic fields have no
/// recommendation yet.
fn placeholder_recommendation() -> Recommendation {
    Recommendation {
        category: ImageCategory::ArtworkBlended,
        quality: Quality::High,
        palette_mode: PaletteMode::Flexible,
        num_colors: 12,
    }
}

/// Bit mask (`1 << VZStage`) of the stages the next `vz_pipeline_run` would execute.
///
/// Safety: `p` is a live pipeline; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_stale_stages(p: *mut VZPipeline, out: *mut u32) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_mut(p)? };
        let out = unsafe { out_ptr(out, "out")? };
        *out = stage_mask(&p.stale_stages()?);
        Ok(())
    })
}

// ---------------------------------------------------------------- running

fn recommendation_to_c(r: &Recommendation) -> VZRecommendation {
    let (palette_mode, _) = palette_to_c(&r.palette_mode);
    VZRecommendation {
        image_type: category_to_c(Some(r.category)),
        quality: quality_to_c(Some(r.quality)),
        palette_mode,
        color_count: u32::from(r.num_colors),
    }
}

/// Run (or reuse) the classifier and return its recommendation. Blocking.
///
/// `progress` and `cancel` may be NULL. Returns `VZ_STATUS_CANCELLED` when cancelled.
///
/// Safety: `p` is a live pipeline; `out` is writable; `cancel` is NULL or a live token;
/// `progress` follows the `VZProgressCallback` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_classify(
    p: *mut VZPipeline,
    progress: VZProgressCallback,
    user_data: *mut c_void,
    cancel: *const VZCancelToken,
    out: *mut VZRecommendation,
) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_mut(p)? };
        let out = unsafe { out_ptr(out, "out")? };
        let rec = with_progress(progress, user_data, cancel, |pr| p.classify(pr))?;
        *out = recommendation_to_c(&rec);
        Ok(())
    })
}

/// Run every stale stage up to and including the Bézier fit. Blocking; call it off the
/// main thread. Cancellation (the token, or the callback returning false) makes it return
/// `VZ_STATUS_CANCELLED`; completed stages stay cached, so the next run resumes.
///
/// Safety: as `vz_pipeline_classify`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_run(
    p: *mut VZPipeline,
    progress: VZProgressCallback,
    user_data: *mut c_void,
    cancel: *const VZCancelToken,
) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_mut(p)? };
        with_progress(progress, user_data, cancel, |pr| p.run(pr).map(drop))
    })
}

// ---------------------------------------------------------------- palettes

/// A straight RGBA8 colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VZColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

fn color_from_c(c: &VZColor) -> [f32; 4] {
    [c.r, c.g, c.b, c.a].map(|v| f32::from(v) / 255.0)
}

fn color_to_c(c: Color4) -> VZColor {
    let [r, g, b, a] = c.to_rgba8();
    VZColor { r, g, b, a }
}

/// Read `n` colours from `colors` (NULL allowed only when `n == 0`).
unsafe fn colors_from_c<'a>(colors: *const VZColor, n: usize) -> FfiResult<&'a [VZColor]> {
    if n == 0 {
        return Ok(&[]);
    }
    if colors.is_null() {
        return Err(null("colors"));
    }
    // SAFETY: caller contract: `colors` points to `n` readable colours.
    Ok(unsafe { std::slice::from_raw_parts(colors, n) })
}

/// One palette candidate: `colors[first_color .. first_color + color_count]` of the list.
/// Colours with alpha 0 are the transparent area of an image with alpha (draw them as a
/// checkerboard); dead k-means clusters are also (0,0,0,0).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VZPaletteCandidate {
    pub first_color: usize,
    pub color_count: usize,
    /// `distortion + colour cost`; lower is better.
    pub score: f64,
    /// `log10(sum of squared errors + 1)`.
    pub distortion: f64,
}

/// The Palette Selection page's candidates. `candidates[i]` has `k = first_k + i` colours.
/// Free with `vz_palette_candidates_free`.
#[repr(C)]
pub struct VZPaletteCandidates {
    pub first_k: u32,
    /// The classifier's fixed-count recommendation (double arrow); 0 = none (flexible).
    pub recommended_k: u32,
    /// k with the lowest score (single arrow when the recommendation is flexible).
    pub best_score_k: u32,
    pub candidates: *const VZPaletteCandidate,
    pub candidate_count: usize,
    pub colors: *const VZColor,
    pub color_count: usize,
}

fn leak_slice<T>(v: Vec<T>) -> (*const T, usize) {
    let b = v.into_boxed_slice();
    let n = b.len();
    (Box::into_raw(b).cast::<T>().cast_const(), n)
}

/// Palette candidates for k = 2..=`k_max` (clamped to 12..=24) with the current settings'
/// palette parameters. Runs preprocessing and classification when needed (blocking); the
/// cached set is reused and extended for larger `k_max` ("Add Additional Palette") without
/// changing the existing candidates.
///
/// Safety: as `vz_pipeline_classify`; `out` is writable. Free with `vz_palette_candidates_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_palette_candidates(
    p: *mut VZPipeline,
    k_max: u32,
    progress: VZProgressCallback,
    user_data: *mut c_void,
    cancel: *const VZCancelToken,
    out: *mut *mut VZPaletteCandidates,
) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_mut(p)? };
        let set = with_progress(progress, user_data, cancel, |pr| p.palette_candidates_up_to(k_max as usize, pr).cloned())?;
        let mut cands = Vec::with_capacity(set.candidates.len());
        let mut colors = Vec::new();
        for c in &set.candidates {
            cands.push(VZPaletteCandidate {
                first_color: colors.len(),
                color_count: c.palette.colors.len(),
                score: c.score,
                distortion: c.distortion,
            });
            colors.extend(c.palette.colors.iter().map(|&c| color_to_c(c)));
        }
        let (candidates, candidate_count) = leak_slice(cands);
        let (colors, color_count) = leak_slice(colors);
        *out = Box::into_raw(Box::new(VZPaletteCandidates {
            first_k: set.first_k as u32,
            recommended_k: p.recommended_palette_k().map_or(0, |k| k as u32),
            best_score_k: set.best_score_k() as u32,
            candidates,
            candidate_count,
            colors,
            color_count,
        }));
        Ok(())
    })
}

/// Free a candidate list. NULL is ignored.
///
/// Safety: `list` is NULL or a list from `vz_pipeline_palette_candidates` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_palette_candidates_free(list: *mut VZPaletteCandidates) {
    if list.is_null() {
        return;
    }
    // SAFETY: caller contract; the arrays are leaked boxed slices of exactly these lengths.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let l = Box::from_raw(list);
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(l.candidates.cast_mut(), l.candidate_count)));
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(l.colors.cast_mut(), l.color_count)));
    }));
}

/// Like `vz_pipeline_set_settings`, but when `settings->palette_mode` is
/// `VZ_PALETTE_MODE_CUSTOM` the palette becomes `colors[0..color_count]` (1..=24 straight RGBA8
/// colours; alpha-0 entries allowed). For other modes `colors` is ignored and may be NULL.
///
/// Safety: as `vz_pipeline_set_settings`; `colors` points to `color_count` readable colours.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_set_settings_with_colors(
    p: *mut VZPipeline,
    settings: *const VZSettings,
    colors: *const VZColor,
    color_count: usize,
    stale_stages: *mut u32,
) -> VZStatus {
    guard(|| {
        let pl = unsafe { pipeline_mut(p)? };
        // SAFETY: caller contract.
        let c = unsafe { settings.as_ref() }.ok_or_else(|| null("settings"))?;
        if c.palette_mode != VZPaletteMode::Custom as i32 {
            return set_settings_impl(pl, c, None, stale_stages);
        }
        let cs = unsafe { colors_from_c(colors, color_count)? };
        let max = vectorizer_core::pipeline::MAX_PALETTE_COLORS;
        if cs.is_empty() || cs.len() > max {
            return Err(invalid(format!("a custom palette needs 1..={max} colours, got {}", cs.len())));
        }
        set_settings_impl(pl, c, Some(PaletteMode::Fixed(cs.iter().map(color_from_c).collect())), stale_stages)
    })
}

/// The current custom palette (straight RGBA8). `*count` receives the number of colours (0
/// when the palette mode is not CUSTOM); at most `capacity` are written to `out` (which may be
/// NULL when `capacity` is 0).
///
/// Safety: `p` is a live pipeline; `out` has room for `capacity` colours; `count` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_get_custom_palette(
    p: *const VZPipeline,
    out: *mut VZColor,
    capacity: usize,
    count: *mut usize,
) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_ref(p)? };
        let count = unsafe { out_ptr(count, "count")? };
        let colors: Vec<VZColor> = match &p.settings().palette {
            PaletteMode::Fixed(cs) => cs.iter().map(|c| color_to_c(Color4::new(c[0], c[1], c[2], c[3]))).collect(),
            _ => Vec::new(),
        };
        *count = colors.len();
        let n = colors.len().min(capacity);
        if n > 0 {
            if out.is_null() {
                return Err(null("out"));
            }
            // SAFETY: caller contract.
            unsafe { std::slice::from_raw_parts_mut(out, n) }.copy_from_slice(&colors[..n]);
        }
        Ok(())
    })
}

/// The preprocessed image with every pixel replaced by its nearest colour of
/// `colors[0..color_count]` (the Palette Selection page's "Compare"). Runs preprocessing if
/// needed.
///
/// Safety: `p` is a live pipeline; `colors` points to `color_count` readable colours; `out`
/// is writable. Free with `vz_image_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_nearest_color_preview(
    p: *mut VZPipeline,
    colors: *const VZColor,
    color_count: usize,
    out: *mut *mut VZImage,
) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_mut(p)? };
        let cs = unsafe { colors_from_c(colors, color_count)? };
        if cs.is_empty() {
            return Err(invalid("the preview palette is empty"));
        }
        let cs: Vec<Color4> = cs.iter().map(|c| {
            let [r, g, b, a] = color_from_c(c);
            Color4::new(r, g, b, a)
        }).collect();
        p.run_to(Stage::Preprocess, &vectorizer_core::NoProgress)?;
        *out = image_to_c(p.nearest_color_preview(&cs)?);
        Ok(())
    })
}

// ---------------------------------------------------------------- regions

/// Regions of the current segmentation, with their compound outlines flattened to
/// polylines for hit testing. Empty (not an error) before the trace stage has run.
///
/// Safety: `p` is a live pipeline; `out` is writable. Free the list with `vz_region_list_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_regions(p: *mut VZPipeline, out: *mut *mut VZRegionList) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_mut(p)? };
        *out = Box::into_raw(Box::new(regions::build(p)));
        Ok(())
    })
}

/// Free a region list. NULL is ignored.
///
/// Safety: `list` is NULL or a list from `vz_pipeline_regions` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_region_list_free(list: *mut VZRegionList) {
    if !list.is_null() {
        // SAFETY: caller contract.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { regions::free(list) }));
    }
}

/// Mark a region as background (omitted from exports) or show it again. Export-time only:
/// no stage becomes stale. Hidden flags are cleared when the segmentation re-runs.
///
/// Safety: `p` is a live pipeline.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_set_region_hidden(p: *mut VZPipeline, region_id: i32, hidden: bool) -> VZStatus {
    guard(|| {
        let p = unsafe { pipeline_mut(p)? };
        let id = u32::try_from(region_id).map_err(|_| invalid(format!("region {region_id} does not exist")))?;
        p.set_region_hidden(id, hidden)?;
        Ok(())
    })
}

// ---------------------------------------------------------------- images and export

fn image_to_c(img: RgbaImage) -> *mut VZImage {
    let (width, height) = (img.width, img.height);
    let bytes: Box<[u8]> = img.pixels.into_iter().flatten().collect();
    let len = bytes.len();
    let pixels = Box::into_raw(bytes).cast::<u8>();
    Box::into_raw(Box::new(VZImage { width, height, pixels, len }))
}

fn buffer_to_c(bytes: Vec<u8>) -> *mut VZBuffer {
    let bytes = bytes.into_boxed_slice();
    let len = bytes.len();
    let data = Box::into_raw(bytes).cast::<u8>();
    Box::into_raw(Box::new(VZBuffer { data, len }))
}

/// The segmentation painted with each segment's mean colour (unassigned pixels
/// transparent). Returns `VZ_STATUS_NOT_READY` before the segmentation stage has run.
///
/// Safety: `p` is a live pipeline; `out` is writable. Free with `vz_image_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_segmentation_preview(p: *const VZPipeline, out: *mut *mut VZImage) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_ref(p)? };
        let img = p
            .segmentation_preview()
            .ok_or_else(|| Failure(VZStatus::NotReady, "the segmentation has not run yet".into()))?;
        *out = image_to_c(img);
        Ok(())
    })
}

fn export_options_from_c(opts: *const VZExportOptions) -> FfiResult<ExportOptions> {
    // SAFETY: a non-NULL options pointer is readable (caller contract of the export calls).
    let Some(o) = (unsafe { opts.as_ref() }) else { return Ok(ExportOptions::default()) };
    let stack_mode = match o.stack_mode {
        x if x == VZStackMode::Stack as i32 => StackMode::Stack,
        x if x == VZStackMode::CutOuts as i32 => StackMode::CutOuts,
        x if x == VZStackMode::CutOutsGrouped as i32 => StackMode::CutOutsGrouped,
        v => return Err(invalid(format!("stack_mode {v} is not a VZStackMode"))),
    };
    Ok(ExportOptions { stack_mode, stroke_shapes: o.stroke_shapes })
}

fn check_scale(scale: f64) -> FfiResult<f64> {
    if scale.is_finite() && scale > 0.0 && scale <= 64.0 {
        Ok(scale)
    } else {
        Err(invalid(format!("png scale must be in (0, 64], got {scale}")))
    }
}

/// Render the vector result to straight RGBA8 at `scale` output pixels per image pixel
/// (what a PNG export contains; use it for an on-screen preview). Returns
/// `VZ_STATUS_NOT_READY` before a run has completed.
///
/// Safety: `p` is a live pipeline; `options` is NULL or readable; `out` is writable. Free
/// with `vz_image_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_render(
    p: *const VZPipeline,
    scale: f64,
    options: *const VZExportOptions,
    out: *mut *mut VZImage,
) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_ref(p)? };
        let opts = export_options_from_c(options)?;
        let img = p.export_png(&opts, check_scale(scale)?)?;
        *out = image_to_c(img);
        Ok(())
    })
}

/// Export the vector result as an SVG document, a PDF file or a PNG file (rendered at
/// `png_scale`, ignored for the other formats). `format` is a `VZExportFormat`. Returns
/// `VZ_STATUS_NOT_READY` before a run has completed.
///
/// Safety: `p` is a live pipeline; `options` is NULL or readable; `out` is writable. Free
/// with `vz_buffer_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_pipeline_export(
    p: *const VZPipeline,
    format: i32,
    png_scale: f64,
    options: *const VZExportOptions,
    out: *mut *mut VZBuffer,
) -> VZStatus {
    guard(|| {
        let out = unsafe { out_ptr(out, "out")? };
        *out = std::ptr::null_mut();
        let p = unsafe { pipeline_ref(p)? };
        let opts = export_options_from_c(options)?;
        let bytes = match format {
            x if x == VZExportFormat::Svg as i32 => p.export_svg(&opts)?.into_bytes(),
            x if x == VZExportFormat::Pdf as i32 => p.export_pdf(&opts)?,
            x if x == VZExportFormat::Png as i32 => {
                let img = p.export_png(&opts, check_scale(png_scale)?)?;
                vectorizer_core::io::encode_png(&img)?
            }
            v => return Err(invalid(format!("format {v} is not a VZExportFormat"))),
        };
        *out = buffer_to_c(bytes);
        Ok(())
    })
}

/// Free a buffer. NULL is ignored.
///
/// Safety: `buf` is NULL or a buffer from this library not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_buffer_free(buf: *mut VZBuffer) {
    if buf.is_null() {
        return;
    }
    // SAFETY: caller contract; `data`/`len` come from a leaked Box<[u8]>.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let b = Box::from_raw(buf);
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(b.data, b.len)));
    }));
}

/// Free an image. NULL is ignored.
///
/// Safety: `img` is NULL or an image from this library not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_image_free(img: *mut VZImage) {
    if img.is_null() {
        return;
    }
    // SAFETY: caller contract; `pixels`/`len` come from a leaked Box<[u8]>.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let i = Box::from_raw(img);
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(i.pixels, i.len)));
    }));
}

// ---------------------------------------------------------------- cancellation

/// Create a cancel token (not cancelled). Never NULL.
#[unsafe(no_mangle)]
pub extern "C" fn vz_cancel_token_new() -> *mut VZCancelToken {
    Box::into_raw(Box::new(VZCancelToken { token: CancelToken::new() }))
}

/// Request cancellation of any call using this token. Thread-safe, may be called at any
/// time from any thread. The token stays cancelled until `vz_cancel_token_reset`.
///
/// Safety: `t` is NULL (ignored) or a live token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_cancel_token_cancel(t: *const VZCancelToken) {
    // SAFETY: caller contract.
    if let Some(t) = unsafe { t.as_ref() } {
        t.token.cancel();
    }
}

/// Clear the cancelled state so the token can be reused.
///
/// Safety: `t` is NULL (ignored) or a live token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_cancel_token_reset(t: *const VZCancelToken) {
    // SAFETY: caller contract.
    if let Some(t) = unsafe { t.as_ref() } {
        t.token.reset();
    }
}

/// Whether the token has been cancelled (false for NULL).
///
/// Safety: `t` is NULL or a live token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_cancel_token_is_cancelled(t: *const VZCancelToken) -> bool {
    // SAFETY: caller contract.
    unsafe { t.as_ref() }.is_some_and(|t| t.token.is_cancelled())
}

/// Free a token. NULL is ignored. No call may be using it.
///
/// Safety: `t` is NULL or a live token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vz_cancel_token_free(t: *mut VZCancelToken) {
    if !t.is_null() {
        // SAFETY: caller contract.
        drop(unsafe { Box::from_raw(t) });
    }
}
