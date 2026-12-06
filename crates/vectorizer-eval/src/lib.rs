//! `vectorizer_eval` — regression harness: rasterize SVGs and compute fidelity metrics.
//!
//! * [`svg_stats()`] parses the group/path structure of an SVG (exported for golden tests
//!   in other crates).
//! * [`rasterize_svg`] renders an SVG with resvg at its viewBox size, deterministically
//!   (options documented in [`raster`]).
//! * [`compare_rasters`] computes mean / p99 RGB L2, mismatch area and per-colour IoU.
//! * [`compare_svgs`] and [`compare_svg_to_png`] combine both into a [`Report`].
//! * [`fixtures`] runs the whole thing over `tests/fixtures/`.

pub mod fixtures;
pub mod metrics;
pub mod raster;
pub mod svg_stats;

use std::fmt::Write as _;
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub use metrics::{
    COVERAGE_THRESHOLD, ColorIou, DimMismatch, MISMATCH_THRESHOLD, Metrics, Palettes,
    compare_rasters,
};
pub use raster::{
    RasterError, RenderOptions, Rgba8, RgbaImage, TRANSPARENT, WHITE, composite_over, load_image,
    rasterize_svg, rasterize_svg_with,
};
pub use svg_stats::{
    BBox, CUBIC_FLATTEN_SEGMENTS, CommandCounts, GroupStats, PathGeometry, StatsError, SvgStats,
    parse_path_data, svg_stats,
};

/// Any failure of the comparison entry points.
#[derive(Debug, thiserror::Error)]
pub enum EvalError {
    #[error(transparent)]
    Stats(#[from] StatsError),
    #[error(transparent)]
    Raster(#[from] RasterError),
    #[error(transparent)]
    Dims(#[from] DimMismatch),
    #[error("{path}: {source}")]
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
}

/// Wall-clock milliseconds spent rasterizing (parse + render) each side.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Timings {
    pub rasterize_a_ms: f64,
    /// `None` when side B is a PNG (decoding is not timed).
    pub rasterize_b_ms: Option<f64>,
}

/// Result of [`compare_svgs`] / [`compare_svg_to_png`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Structure of SVG A (the reference).
    pub a: SvgStats,
    /// Structure of SVG B; `None` when B is a raster.
    pub b: Option<SvgStats>,
    /// A's raster vs B's raster, both over white.
    pub metrics: Metrics,
    pub timings: Timings,
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64() * 1e3)
}

/// Compares two SVGs: A is the reference, B the candidate. Both are rendered over white;
/// per-colour IoU maps B's fills to their nearest A fill; unpainted canvas is a separate
/// background label. Rendering is done over transparent and composited over white for
/// the distance metrics.
pub fn compare_svgs(a_text: &str, b_text: &str) -> Result<Report, EvalError> {
    let a = svg_stats(a_text)?;
    let b = svg_stats(b_text)?;
    let (ra, ta) = timed(|| rasterize_svg(a_text, TRANSPARENT));
    let (rb, tb) = timed(|| rasterize_svg(b_text, TRANSPARENT));
    let (pa, pb) = (a.fill_palette(), b.fill_palette());
    let metrics = compare_rasters(
        &ra?,
        &rb?,
        Some(Palettes {
            reference: &pa,
            candidate: &pb,
        }),
    )?;
    Ok(Report {
        a,
        b: Some(b),
        metrics,
        timings: Timings {
            rasterize_a_ms: ta,
            rasterize_b_ms: Some(tb),
        },
    })
}

/// Compares an SVG against a source raster (e.g. the PNG it was traced from). The raster
/// keeps its alpha (transparent pixels are background, distances are taken over white);
/// its pixels are labelled with the SVG's own fill palette, so IoU measures how well the
/// SVG's colour regions match the source's nearest-colour map.
pub fn compare_svg_to_png(svg_text: &str, png: &RgbaImage) -> Result<Report, EvalError> {
    let a = svg_stats(svg_text)?;
    let (ra, ta) = timed(|| rasterize_svg(svg_text, TRANSPARENT));
    let pa = a.fill_palette();
    let metrics = compare_rasters(
        &ra?,
        png,
        Some(Palettes {
            reference: &pa,
            candidate: &pa,
        }),
    )?;
    Ok(Report {
        a,
        b: None,
        metrics,
        timings: Timings {
            rasterize_a_ms: ta,
            rasterize_b_ms: None,
        },
    })
}

fn fmt_opt(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "–".to_owned(), |x| format!("{x:.prec$}"))
}

impl Report {
    /// Human-readable Markdown: structure side by side, metrics, per-colour IoU table.
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let m = &self.metrics;
        let _ = writeln!(s, "| | A | B |\n|---|---|---|");
        let row = |st: &SvgStats| {
            let c = st.command_counts;
            (
                st.groups.len().to_string(),
                st.path_count.to_string(),
                format!("{}/{}/{}/{}", c.m, c.l, c.c, c.z),
                format!("{:.1}", st.total_path_length),
            )
        };
        let ra = row(&self.a);
        let rb = self
            .b
            .as_ref()
            .map(row)
            .unwrap_or_else(|| ("(raster)".into(), "".into(), "".into(), "".into()));
        let _ = writeln!(s, "| groups | {} | {} |", ra.0, rb.0);
        let _ = writeln!(s, "| paths | {} | {} |", ra.1, rb.1);
        let _ = writeln!(s, "| M/L/C/Z | {} | {} |", ra.2, rb.2);
        let _ = writeln!(s, "| path length | {} | {} |", ra.3, rb.3);
        let _ = writeln!(
            s,
            "\n| dims | mean L2 | p99 L2 | max L2 | mismatch (L2>{MISMATCH_THRESHOLD}) | mean IoU |\n|---|---|---|---|---|---|"
        );
        let _ = writeln!(
            s,
            "| {}×{} | {:.3} | {:.2} | {:.2} | {:.4} % | {} |",
            m.dims[0],
            m.dims[1],
            m.mean_l2,
            m.p99_l2,
            m.max_l2,
            m.mismatch_area * 100.0,
            fmt_opt(m.mean_iou, 4)
        );
        if !m.per_color_iou.is_empty() {
            let _ = writeln!(
                s,
                "\n| ref colour | B colour | IoU | ref px | B px |\n|---|---|---|---|---|"
            );
            for c in &m.per_color_iou {
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} |",
                    if c.background {
                        "background".to_owned()
                    } else {
                        c.ref_color.clone()
                    },
                    c.our_color.as_deref().unwrap_or("–"),
                    fmt_opt(c.iou, 4),
                    c.ref_pixels,
                    c.our_pixels
                );
            }
        }
        s
    }
}
