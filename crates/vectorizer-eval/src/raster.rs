//! Deterministic SVG rasterization (resvg) and PNG loading.
//!
//! # Rendering options (fixed; every metric depends on them)
//! * `usvg::Options::default()`: 96 dpi, empty font database (fixtures contain no text),
//!   no resources directory, no injected stylesheet.
//! * `shape_rendering = GeometricPrecision` (anti-aliased) by default, or `CrispEdges`
//!   when [`RenderOptions::anti_alias`] is `false`. Only affects elements whose
//!   `shape-rendering` is `auto`, which is every element our exporter writes.
//! * Output size = the `viewBox` width × height rounded to integers (falls back to the
//!   document size when there is no `viewBox`). `width="800pt"` is therefore ignored:
//!   one user unit is one pixel, matching the source PNG grid.
//! * Transform: `scale(out_w / tree_w, out_h / tree_h)` composed onto usvg's root
//!   transform (which already maps the viewBox to the document size).
//! * The pixmap is pre-filled with the opaque `over` colour, then rendered with
//!   source-over blending; result is un-premultiplied into [`RgbaImage`].
//!
//! resvg/tiny-skia render single-threaded on the CPU in fixed iteration order with no
//! randomness or time dependence, so identical input gives bit-identical output across
//! runs (asserted by a unit test). Different resvg versions or CPU SIMD paths could in
//! principle differ in the last bit of AA coverage; pin `resvg = 0.45` for baselines.

use std::path::Path;

/// 8-bit RGBA, in that byte order (same as `vectorizer_core::types::Rgba8`).
pub type Rgba8 = [u8; 4];

/// Straight-alpha RGBA8 raster, row-major, origin top-left.
///
/// Field-for-field identical to `vectorizer_core::types::RgbaImage`; this crate does not
/// depend on `vectorizer-core` so that core can use it as a dev-dependency for golden
/// tests without a dependency cycle. Convert with
/// `RgbaImage { width: i.width, height: i.height, pixels: i.pixels }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// `width * height` pixels, row-major.
    pub pixels: Vec<Rgba8>,
}

impl RgbaImage {
    /// Whether any pixel has alpha < 255.
    pub fn has_alpha(&self) -> bool {
        self.pixels.iter().any(|p| p[3] != 255)
    }
}

/// Errors from rasterization and image loading.
#[derive(Debug, thiserror::Error)]
pub enum RasterError {
    #[error("SVG parse error: {0}")]
    Svg(#[from] usvg::Error),
    #[error("invalid raster size {0}x{1}")]
    Size(u32, u32),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
}

/// Knobs for [`rasterize_svg_with`]. The default is what all metrics use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderOptions {
    /// Anti-aliased (`GeometricPrecision`, default) or aliased (`CrispEdges`) edges.
    pub anti_alias: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { anti_alias: true }
    }
}

/// Opaque white, the background every metric composites onto.
pub const WHITE: Rgba8 = [255, 255, 255, 255];

/// Fully transparent, for coverage-preserving renders.
pub const TRANSPARENT: Rgba8 = [0, 0, 0, 0];

/// Rasterizes `svg_text` at its viewBox size over the colour `over` with default options.
pub fn rasterize_svg(svg_text: &str, over: Rgba8) -> Result<RgbaImage, RasterError> {
    rasterize_svg_with(svg_text, over, RenderOptions::default())
}

/// Rasterizes with explicit [`RenderOptions`]. See the module docs for the exact setup.
pub fn rasterize_svg_with(
    svg_text: &str,
    over: Rgba8,
    opts: RenderOptions,
) -> Result<RgbaImage, RasterError> {
    let shape_rendering = if opts.anti_alias {
        usvg::ShapeRendering::GeometricPrecision
    } else {
        usvg::ShapeRendering::CrispEdges
    };
    let uopt = usvg::Options {
        shape_rendering,
        ..Default::default()
    };
    let tree = usvg::Tree::from_str(svg_text, &uopt)?;
    let size = tree.size();
    let (w, h) = match crate::svg_stats::svg_stats(svg_text)
        .ok()
        .and_then(|s| s.view_box)
    {
        Some(vb) => (vb[2].round() as u32, vb[3].round() as u32),
        None => (size.width().round() as u32, size.height().round() as u32),
    };
    let mut pixmap = tiny_skia::Pixmap::new(w, h).ok_or(RasterError::Size(w, h))?;
    pixmap.fill(tiny_skia::Color::from_rgba8(
        over[0], over[1], over[2], over[3],
    ));
    let transform =
        tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let pixels = pixmap
        .pixels()
        .iter()
        .map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    Ok(RgbaImage {
        width: w,
        height: h,
        pixels,
    })
}

/// Composites every pixel of `img` over the opaque colour `over` (straight alpha).
pub fn composite_over(img: &RgbaImage, over: Rgba8) -> RgbaImage {
    let pixels = img
        .pixels
        .iter()
        .map(|p| {
            let a = p[3] as u32;
            let mix = |c: u8, b: u8| ((c as u32 * a + b as u32 * (255 - a) + 127) / 255) as u8;
            [
                mix(p[0], over[0]),
                mix(p[1], over[1]),
                mix(p[2], over[2]),
                255,
            ]
        })
        .collect();
    RgbaImage {
        width: img.width,
        height: img.height,
        pixels,
    }
}

/// Loads any image the `image` crate can decode as straight-alpha RGBA8.
pub fn load_image(path: &Path) -> Result<RgbaImage, RasterError> {
    let img = image::open(path)?.to_rgba8();
    let (width, height) = img.dimensions();
    let pixels = img.pixels().map(|p| p.0).collect();
    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// Saves an [`RgbaImage`] as PNG.
pub fn save_png(img: &RgbaImage, path: &Path) -> Result<(), RasterError> {
    let flat: Vec<u8> = img.pixels.iter().flatten().copied().collect();
    let buf = image::RgbaImage::from_raw(img.width, img.height, flat)
        .ok_or(RasterError::Size(img.width, img.height))?;
    buf.save(path)?;
    Ok(())
}
