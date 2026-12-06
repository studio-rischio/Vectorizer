//! `vectorizer-eval` command-line front end. Run with `--help` for usage.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use vectorizer_eval::fixtures::{FixturesRun, run_fixtures};
use vectorizer_eval::{
    Report, WHITE, compare_svg_to_png, compare_svgs, load_image, rasterize_svg, svg_stats,
};

#[derive(Parser)]
#[command(
    name = "vectorizer-eval",
    about = "Rasterize SVGs and compute fidelity metrics",
    version
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct Output {
    /// Write the full report as JSON to this file.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Print Markdown tables instead of the one-line summary.
    #[arg(long)]
    md: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compare two SVGs (A = reference, B = candidate).
    Compare {
        a: PathBuf,
        b: PathBuf,
        #[command(flatten)]
        out: Output,
    },
    /// Compare an SVG against a source raster (PNG etc.).
    Png {
        svg: PathBuf,
        png: PathBuf,
        #[command(flatten)]
        out: Output,
    },
    /// Print structural statistics of an SVG as JSON.
    Stats { svg: PathBuf },
    /// Rasterize an SVG over white to a PNG (for inspection).
    Render { svg: PathBuf, out: PathBuf },
    /// Run every fixture pair: reference vs itself and vs its source PNG.
    Fixtures {
        /// Fixture directory (default: <workspace>/tests/fixtures).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// JSON output path (default: <workspace>/target/vectorizer-eval/fixtures.json).
        #[arg(long)]
        json: Option<PathBuf>,
        /// Baseline directory; if it contains fixtures.json, deltas are printed.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Overwrite <baseline>/fixtures.json with this run.
        #[arg(long, requires = "baseline")]
        update_baseline: bool,
    },
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(p: &Path) -> Result<String> {
    std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))
}

fn write_json<T: serde::Serialize>(path: &Path, v: &T) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(path, serde_json::to_string_pretty(v)? + "\n")
        .with_context(|| format!("writing {}", path.display()))
}

fn emit(report: &Report, out: &Output) -> Result<()> {
    if out.md {
        print!("{}", report.to_markdown());
    } else {
        let m = &report.metrics;
        println!(
            "mean_l2 {:.3}  p99_l2 {:.2}  mismatch {:.4} %  mean_iou {}",
            m.mean_l2,
            m.p99_l2,
            m.mismatch_area * 100.0,
            m.mean_iou.map_or("-".to_owned(), |v| format!("{v:.4}"))
        );
    }
    if let Some(p) = &out.json {
        write_json(p, report)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Compare { a, b, out } => emit(&compare_svgs(&read(&a)?, &read(&b)?)?, &out),
        Cmd::Png { svg, png, out } => {
            let img = load_image(&png).with_context(|| format!("loading {}", png.display()))?;
            emit(&compare_svg_to_png(&read(&svg)?, &img)?, &out)
        }
        Cmd::Stats { svg } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&svg_stats(&read(&svg)?)?)?
            );
            Ok(())
        }
        Cmd::Render { svg, out } => {
            let img = rasterize_svg(&read(&svg)?, WHITE)?;
            vectorizer_eval::raster::save_png(&img, &out)?;
            Ok(())
        }
        Cmd::Fixtures {
            dir,
            json,
            baseline,
            update_baseline,
        } => {
            let dir = dir.unwrap_or_else(|| workspace_root().join("tests/fixtures"));
            let run = run_fixtures(&dir)?;
            if run.fixtures.is_empty() {
                bail!("no PNG/SVG pairs found in {}", dir.display());
            }
            print!("{}", run.to_markdown());
            let json = json
                .unwrap_or_else(|| workspace_root().join("target/vectorizer-eval/fixtures.json"));
            write_json(&json, &run)?;
            eprintln!("wrote {}", json.display());
            if let Some(bdir) = baseline {
                let bfile = bdir.join("fixtures.json");
                if bfile.exists() {
                    let base: FixturesRun = serde_json::from_str(&read(&bfile)?)
                        .with_context(|| format!("parsing baseline {}", bfile.display()))?;
                    println!("\nDelta vs baseline ({}):\n", bfile.display());
                    print!("{}", run.delta_markdown(&base));
                } else if !update_baseline {
                    eprintln!(
                        "no baseline at {} (use --update-baseline to create it)",
                        bfile.display()
                    );
                }
                if update_baseline {
                    write_json(&bfile, &run)?;
                    eprintln!("updated baseline {}", bfile.display());
                }
            }
            Ok(())
        }
    }
}
