//! The fixture run: every `X.png` + `X_<settings>.svg` pair in a directory.
//!
//! For each pair the reference SVG is compared against itself (must be all zeros — this
//! also checks rendering determinism) and against the source PNG (the "ceiling": how
//! closely the reference itself matches the source).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{
    EvalError, Metrics, SvgStats, WHITE, compare_svg_to_png, compare_svgs, load_image,
    rasterize_svg,
};

/// Bumped whenever the JSON layout of [`FixturesRun`] changes.
pub const SCHEMA_VERSION: u32 = 1;

/// Number of timed rasterizations per fixture; the minimum is reported.
pub const TIMING_RUNS: usize = 5;

/// A source PNG and one reference SVG traced from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixturePair {
    /// SVG file stem, e.g. `sailboat_4colors`.
    pub name: String,
    pub png: PathBuf,
    pub svg: PathBuf,
    /// The SVG stem minus the PNG stem and `_`, e.g. `4colors`, `detail_high`.
    pub settings: String,
}

/// Finds pairs: each `*.svg` is paired with the PNG whose stem is the longest prefix
/// `stem_` of the SVG stem (or equal to it). Sorted by name.
pub fn discover(dir: &Path) -> Result<Vec<FixturePair>, EvalError> {
    let io = |e| EvalError::Io {
        path: dir.to_owned(),
        source: e,
    };
    let mut pngs = Vec::new();
    let mut svgs = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_owned();
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("png") => pngs.push((stem, path)),
            Some("svg") => svgs.push((stem, path)),
            _ => {}
        }
    }
    let mut out: Vec<FixturePair> = svgs
        .into_iter()
        .filter_map(|(stem, svg)| {
            pngs.iter()
                .filter_map(|(p, png)| {
                    let settings = if &stem == p {
                        Some("")
                    } else {
                        stem.strip_prefix(p.as_str())?.strip_prefix('_')
                    }?;
                    Some((p.len(), png, settings.to_owned()))
                })
                .max_by_key(|t| t.0)
                .map(|(_, png, settings)| FixturePair {
                    name: stem.clone(),
                    png: png.clone(),
                    svg,
                    settings,
                })
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Results for one pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixtureResult {
    pub name: String,
    pub svg: String,
    pub png: String,
    pub settings: String,
    /// `[width, height]` of the source PNG.
    pub png_dims: [u32; 2],
    /// Whether any source pixel has alpha < 255.
    pub png_has_alpha: bool,
    pub stats: SvgStats,
    /// Reference vs itself (expected: all zero, IoU 1).
    pub self_metrics: Metrics,
    /// Reference vs source PNG.
    pub png_metrics: Metrics,
    /// Minimum over [`TIMING_RUNS`] of parse + render time, release build matters.
    pub rasterize_ms: f64,
}

/// A whole fixture run (the JSON written by `vectorizer-eval fixtures`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FixturesRun {
    pub schema_version: u32,
    /// Free-form description of the render setup (resvg version, options).
    pub renderer: String,
    pub fixtures: Vec<FixtureResult>,
}

/// Runs every pair in `dir`.
pub fn run_fixtures(dir: &Path) -> Result<FixturesRun, EvalError> {
    let mut fixtures = Vec::new();
    for pair in discover(dir)? {
        let read = |p: &Path| {
            std::fs::read_to_string(p).map_err(|e| EvalError::Io {
                path: p.to_owned(),
                source: e,
            })
        };
        let svg = read(&pair.svg)?;
        let png = load_image(&pair.png)?;
        let self_report = compare_svgs(&svg, &svg)?;
        let png_report = compare_svg_to_png(&svg, &png)?;
        let mut best = f64::INFINITY;
        for _ in 0..TIMING_RUNS {
            let t = std::time::Instant::now();
            rasterize_svg(&svg, WHITE)?;
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        fixtures.push(FixtureResult {
            name: pair.name,
            svg: file_name(&pair.svg),
            png: file_name(&pair.png),
            settings: pair.settings,
            png_dims: [png.width, png.height],
            png_has_alpha: png.has_alpha(),
            stats: png_report.a,
            self_metrics: self_report.metrics,
            png_metrics: png_report.metrics,
            rasterize_ms: best,
        });
    }
    Ok(FixturesRun {
        schema_version: SCHEMA_VERSION,
        renderer: "resvg 0.45 / usvg 0.45 / tiny-skia 0.11; usvg::Options::default(), \
                   shape-rendering geometricPrecision (AA), viewBox-sized; rendered over transparent, L2 over #ffffff, alpha<128 = background label"
            .to_owned(),
        fixtures,
    })
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl FixturesRun {
    /// One Markdown row per fixture.
    pub fn to_markdown(&self) -> String {
        let mut s = String::from(
            "| fixture | dims | groups | paths | M/L/C/Z | length | self mean/p99/mism | vs PNG mean L2 | p99 L2 | mismatch | mean IoU | raster ms |\n\
             |---|---|---|---|---|---|---|---|---|---|---|---|\n",
        );
        for f in &self.fixtures {
            let (st, sm, pm) = (&f.stats, &f.self_metrics, &f.png_metrics);
            let c = st.command_counts;
            let _ = writeln!(
                s,
                "| {} | {}×{}{} | {} | {} | {}/{}/{}/{} | {:.0} | {:.0}/{:.0}/{:.0} | {:.2} | {:.1} | {:.2} % | {} | {:.1} |",
                f.name,
                f.png_dims[0],
                f.png_dims[1],
                if f.png_has_alpha { " α" } else { "" },
                st.groups.len(),
                st.path_count,
                c.m,
                c.l,
                c.c,
                c.z,
                st.total_path_length,
                sm.mean_l2,
                sm.p99_l2,
                sm.mismatch_area * 100.0,
                pm.mean_l2,
                pm.p99_l2,
                pm.mismatch_area * 100.0,
                pm.mean_iou.map_or("–".to_owned(), |v| format!("{v:.3}")),
                f.rasterize_ms
            );
        }
        s
    }

    /// Markdown table of `self − baseline` for fixtures present in both.
    pub fn delta_markdown(&self, baseline: &FixturesRun) -> String {
        let mut s = String::from(
            "| fixture | Δ groups | Δ paths | Δ mean L2 | Δ p99 L2 | Δ mismatch | Δ mean IoU | Δ raster ms |\n\
             |---|---|---|---|---|---|---|---|\n",
        );
        for f in &self.fixtures {
            let Some(b) = baseline.fixtures.iter().find(|b| b.name == f.name) else {
                let _ = writeln!(s, "| {} | (new) | | | | | | |", f.name);
                continue;
            };
            let (p, q) = (&f.png_metrics, &b.png_metrics);
            let iou = match (p.mean_iou, q.mean_iou) {
                (Some(x), Some(y)) => format!("{:+.4}", x - y),
                _ => "–".to_owned(),
            };
            let _ = writeln!(
                s,
                "| {} | {:+} | {:+} | {:+.3} | {:+.2} | {:+.3} pp | {} | {:+.1} |",
                f.name,
                f.stats.groups.len() as i64 - b.stats.groups.len() as i64,
                f.stats.path_count as i64 - b.stats.path_count as i64,
                p.mean_l2 - q.mean_l2,
                p.p99_l2 - q.p99_l2,
                (p.mismatch_area - q.mismatch_area) * 100.0,
                iou,
                f.rasterize_ms - b.rasterize_ms
            );
        }
        for b in &baseline.fixtures {
            if !self.fixtures.iter().any(|f| f.name == b.name) {
                let _ = writeln!(s, "| {} | (removed) | | | | | | |", b.name);
            }
        }
        s
    }
}
