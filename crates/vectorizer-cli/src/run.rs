//! `convert`, `batch` and `eval`: one image through the pipeline, many in parallel, and the
//! fixture comparison.
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use serde_json::json;
use vectorizer_core::export::{self, ExportOptions};
use vectorizer_core::io::{load_image, save_png};
use vectorizer_core::pipeline::{Pipeline, Recommendation};
use vectorizer_core::settings::Settings;
use vectorizer_core::{NoProgress, Stage};

use crate::args::{FormatArg, SettingsArgs};
use clap::Parser;

/// What one conversion did.
#[derive(Clone, Debug)]
pub struct ConvertReport {
    pub output: PathBuf,
    pub load: Duration,
    pub stages: Vec<(Stage, Duration)>,
    pub export: Duration,
    pub total: Duration,
    pub recommendation: Option<Recommendation>,
    pub regions: usize,
}

impl ConvertReport {
    /// Per-stage wall time table.
    pub fn timings_text(&self) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let mut s = String::from("timings (ms):\n");
        let _ = writeln!(s, "  {:<11}{:>9.1}", "load", ms(self.load));
        for (stage, d) in &self.stages {
            let _ = writeln!(s, "  {:<11}{:>9.1}", format!("{stage:?}").to_lowercase(), ms(*d));
        }
        let _ = writeln!(s, "  {:<11}{:>9.1}", "export", ms(self.export));
        let _ = writeln!(s, "  {:<11}{:>9.1}", "total", ms(self.total));
        s
    }
}

/// Run `f`, turning a panic into an error so that a
/// batch keeps going and reports the file as failed.
pub fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            Err(anyhow!("internal error (panic): {msg}"))
        }
    }
}

/// Write the export of `p` in `format` to `path`.
fn write_output(p: &Pipeline, format: FormatArg, path: &Path, opts: &ExportOptions, png_scale: f64) -> Result<()> {
    let ctx = || format!("writing {}", path.display());
    match format {
        FormatArg::Svg => std::fs::write(path, p.export_svg(opts)?).with_context(ctx),
        FormatArg::Pdf => std::fs::write(path, p.export_pdf(opts)?).with_context(ctx),
        FormatArg::Png => save_png(path, &p.export_png(opts, png_scale)?).with_context(ctx),
    }
}

/// Write `segmentation.png`, `traced.svg`, `smoothed.svg`, `fitted.svg` and `info.json`.
fn dump_stages(p: &Pipeline, dir: &Path, opts: &ExportOptions) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let opts = p.effective_export_options(opts);
    if let Some(img) = p.segmentation_preview() {
        save_png(dir.join("segmentation.png"), &img)?;
    }
    for (name, graph) in [("traced.svg", p.traced_graph()), ("smoothed.svg", p.smoothed_graph())] {
        if let Some(g) = graph {
            std::fs::write(dir.join(name), export::svg(g, &opts)?)?;
        }
    }
    std::fs::write(dir.join("fitted.svg"), p.export_svg(&opts)?)?;
    let palette: Vec<String> = p
        .segmentation()
        .map(|s| s.palette.colors.iter().map(|c| hex(c.to_rgba8())).collect())
        .unwrap_or_default();
    let info = json!({
        "recommendation": p.recommendation().map(|r| format!("{r:?}")),
        "resolved_settings": p.resolved_settings().ok().map(|r| format!("{r:?}")),
        "segments": p.segmentation().map(|s| s.segments.len()),
        "segment_palette": palette,
        "regions": p.regions().len(),
        "timings_ms": p.last_timings().iter().map(|t| json!({"stage": format!("{:?}", t.stage), "ms": t.elapsed.as_secs_f64() * 1e3})).collect::<Vec<_>>(),
    });
    std::fs::write(dir.join("info.json"), serde_json::to_string_pretty(&info)?)?;
    Ok(())
}

fn hex(c: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}{:02x}", c[0], c[1], c[2], c[3])
}

/// Convert one file. `dump` writes the intermediate stages to that directory; `hide_regions`
/// are marked as background before export.
#[allow(clippy::too_many_arguments)]
pub fn convert_file(
    input: &Path,
    output: &Path,
    format: FormatArg,
    settings: &Settings,
    opts: &ExportOptions,
    png_scale: f64,
    dump: Option<&Path>,
    hide_regions: &[u32],
) -> Result<ConvertReport> {
    let t0 = Instant::now();
    let img = load_image(input).with_context(|| format!("loading {}", input.display()))?;
    let load = t0.elapsed();
    // The classifier's extension tables are case-sensitive.
    let ext = input.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    let mut p = Pipeline::new(img, settings.clone()).with_file_extension(ext);
    p.run(&NoProgress).with_context(|| format!("vectorizing {}", input.display()))?;
    for &id in hide_regions {
        p.set_region_hidden(id, true).with_context(|| format!("--hide-region {id}"))?;
    }
    let stages = p.last_timings().iter().map(|t| (t.stage, t.elapsed)).collect();
    let t1 = Instant::now();
    write_output(&p, format, output, opts, png_scale)?;
    let export = t1.elapsed();
    if let Some(dir) = dump {
        dump_stages(&p, dir, opts)?;
    }
    Ok(ConvertReport {
        output: output.to_owned(),
        load,
        stages,
        export,
        total: t0.elapsed(),
        recommendation: p.recommendation().cloned(),
        regions: p.regions().len(),
    })
}

/// `vectorizer convert`.
pub fn convert(
    input: &Path,
    output: Option<&Path>,
    format: Option<FormatArg>,
    args: &SettingsArgs,
    timings: bool,
    dump: Option<&Path>,
    hide_regions: &[u32],
) -> Result<()> {
    let format = match (format, output) {
        (Some(f), _) => f,
        (None, Some(o)) => o
            .extension()
            .and_then(|e| FormatArg::from_extension(&e.to_string_lossy()))
            .ok_or_else(|| anyhow!("cannot infer the format of {}; use --format svg|pdf|png", o.display()))?,
        (None, None) => FormatArg::Svg,
    };
    let output = output.map_or_else(|| input.with_extension(format.extension()), Path::to_owned);
    if output == input {
        bail!("output {} would overwrite the input", output.display());
    }
    let settings = args.to_settings()?;
    let report = guarded(|| convert_file(input, &output, format, &settings, &args.export_options(), args.png_scale, dump, hide_regions))?;
    if let Some(r) = &report.recommendation {
        println!(
            "classified: {:?} / {:?}, palette {:?} ({} colours)",
            r.category, r.quality, r.palette_mode, r.num_colors
        );
    }
    println!("wrote {} ({} regions)", report.output.display(), report.regions);
    if timings {
        print!("{}", report.timings_text());
    }
    Ok(())
}

const IMAGE_EXTENSIONS: [&str; 8] = ["png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp"];

/// Expand directories to their image files (sorted, non-recursive); files pass through.
pub fn expand_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for i in inputs {
        if i.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(i)
                .with_context(|| format!("reading {}", i.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension().is_some_and(|e| IMAGE_EXTENSIONS.iter().any(|x| x.eq_ignore_ascii_case(&e.to_string_lossy())))
                })
                .collect();
            files.sort();
            out.extend(files);
        } else {
            out.push(i.clone());
        }
    }
    Ok(out)
}

/// `vectorizer batch`: every input in parallel on a pool of `jobs` threads (which also bounds
/// how many images are in memory at once). Results are printed in input order; the outputs
/// do not depend on the scheduling. Fails if any file fails.
pub fn batch(inputs: &[PathBuf], out_dir: &Path, format: FormatArg, jobs: Option<usize>, args: &SettingsArgs, timings: bool) -> Result<()> {
    let inputs = expand_inputs(inputs)?;
    if inputs.is_empty() {
        bail!("no input images");
    }
    let settings = args.to_settings()?;
    let opts = args.export_options();
    let outputs: Vec<PathBuf> = inputs
        .iter()
        .map(|i| {
            let stem = i.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "out".into());
            out_dir.join(format!("{stem}.{}", format.extension()))
        })
        .collect();
    for (k, o) in outputs.iter().enumerate() {
        if let Some(j) = outputs[..k].iter().position(|p| p == o) {
            bail!("{} and {} would both write {}", inputs[j].display(), inputs[k].display(), o.display());
        }
    }
    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    let jobs = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())).max(1);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let t0 = Instant::now();
    let results: Vec<Result<ConvertReport>> = pool.install(|| {
        inputs
            .par_iter()
            .zip(outputs.par_iter())
            .with_max_len(1)
            .map(|(i, o)| guarded(|| convert_file(i, o, format, &settings, &opts, args.png_scale, None, &[])))
            .collect()
    });
    let mut failed = 0;
    for (i, r) in inputs.iter().zip(&results) {
        match r {
            Ok(r) => {
                println!("ok    {} -> {} ({:.0} ms)", i.display(), r.output.display(), r.total.as_secs_f64() * 1e3);
                if timings {
                    print!("{}", r.timings_text());
                }
            }
            Err(e) => {
                failed += 1;
                println!("FAIL  {}: {e:#}", i.display());
            }
        }
    }
    println!("{} of {} converted in {:.0} ms with {jobs} jobs", inputs.len() - failed, inputs.len(), t0.elapsed().as_secs_f64() * 1e3);
    if failed > 0 {
        bail!("{failed} of {} files failed", inputs.len());
    }
    Ok(())
}

/// Where `eval` takes each fixture's settings from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalSettings {
    /// The command-line settings for every fixture (automatic mode unless flags say otherwise).
    CommandLine,
    /// Per-fixture settings from a manifest (default: `<fixtures>/manifest.toml`).
    Manifest(Option<PathBuf>),
}

/// The file name of the fixture manifest inside the fixtures directory.
pub const MANIFEST_FILE: &str = "manifest.toml";

/// Parses the fixture manifest: `[name]` tables of `key = value` lines, where each key is a
/// settings flag without `--`. Strings and integers become `--key value`, `true` a bare
/// `--key` (`false` omits it). Returns `(name, flags)` in file order.
///
/// Only this TOML subset is accepted (no dependency on a TOML crate): `[name]`,
/// `key = "string"`, `key = 123`, `key = true|false`, and `#` comments.
pub fn parse_manifest(text: &str) -> Result<Vec<(String, Vec<String>)>> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = match raw.find('#') {
            // A `#` inside a quoted value (e.g. a colour) is not a comment.
            Some(p) if raw[..p].matches('"').count() % 2 == 0 => &raw[..p],
            _ => raw,
        }
        .trim();
        if line.is_empty() {
            continue;
        }
        let at = || format!("manifest line {}: {raw:?}", i + 1);
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let name = name.trim().trim_matches('"').to_owned();
            if name.is_empty() || out.iter().any(|(n, _)| *n == name) {
                bail!("{}: empty or duplicate table name", at());
            }
            out.push((name, Vec::new()));
            continue;
        }
        let (key, value) = line.split_once('=').ok_or_else(|| anyhow!("{}: expected `key = value`", at()))?;
        let (key, value) = (key.trim(), value.trim());
        let flags = &mut out.last_mut().ok_or_else(|| anyhow!("{}: key outside a [fixture] table", at()))?.1;
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            bail!("{}: invalid key", at());
        }
        let flag = format!("--{}", key.replace('_', "-"));
        match value {
            "true" => flags.push(flag),
            "false" => {}
            v if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') => flags.extend([flag, v[1..v.len() - 1].to_owned()]),
            v if v.parse::<i64>().is_ok() => flags.extend([flag, v.to_owned()]),
            _ => bail!("{}: value must be a quoted string, an integer or true/false", at()),
        }
    }
    Ok(out)
}

/// Settings flags parsed on their own (for manifest entries and the "no flags given" check).
#[derive(Parser)]
#[command(no_binary_name = true)]
struct SettingsOnly {
    #[command(flatten)]
    settings: SettingsArgs,
}

fn settings_from_flags(flags: &[String]) -> Result<Settings> {
    let parsed = SettingsOnly::try_parse_from(flags).map_err(|e| anyhow!("{}", e.render().to_string().trim()))?;
    parsed.settings.to_settings()
}

/// One fixture of the `eval` run.
struct EvalRow {
    name: String,
    /// The settings flags used (manifest entry) or `None` for the command-line settings.
    flags: Option<Vec<String>>,
    result: Result<(vectorizer_eval::Report, vectorizer_eval::Report, ConvertReport)>,
}

/// `vectorizer eval`: convert every fixture PNG to `<out>/<name>.svg`, compare ours vs the
/// reference SVG and ours vs the source PNG, and print the Markdown tables. Each fixture's
/// settings come from the manifest ([`EvalSettings::Manifest`], the default: the settings the
/// reference was made with) or from the command line ([`EvalSettings::CommandLine`], `--auto`).
/// The ceiling (mismatch of the reference SVG against the source PNG) comes from `vectorizer_eval::fixtures::run_fixtures`. Pass
/// rule: mismatch vs reference ≤ 2 × the ceiling and equal group count.
pub fn eval(fixtures: &Path, out: &Path, json_path: Option<&Path>, baseline: Option<&Path>, strict: bool, source: &EvalSettings, args: &SettingsArgs) -> Result<()> {
    let settings = args.to_settings()?;
    let opts = args.export_options();
    let manifest = match source {
        EvalSettings::CommandLine => None,
        EvalSettings::Manifest(path) => {
            if settings != settings_from_flags(&[])? {
                bail!("settings flags apply to `eval --auto` only; without it every fixture uses its manifest entry");
            }
            let path = path.clone().unwrap_or_else(|| fixtures.join(MANIFEST_FILE));
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading the fixture manifest {} (use --auto to run without one)", path.display()))?;
            Some(parse_manifest(&text).with_context(|| format!("parsing {}", path.display()))?)
        }
    };
    let ceilings = vectorizer_eval::fixtures::run_fixtures(fixtures).with_context(|| format!("reading fixtures in {}", fixtures.display()))?;
    let pairs = vectorizer_eval::fixtures::discover(fixtures)?;
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let rows: Vec<EvalRow> = pairs
        .par_iter()
        .with_max_len(1)
        .map(|pair| {
            let ours = out.join(format!("{}.svg", pair.name));
            let flags = manifest.as_ref().map(|m| m.iter().find(|(n, _)| *n == pair.name).map(|(_, f)| f.clone()));
            let result = guarded(|| {
                let fixture_settings = match &flags {
                    None => settings.clone(),
                    Some(None) => bail!("no manifest entry for this fixture (add a [{}] table or use --auto)", pair.name),
                    Some(Some(f)) => settings_from_flags(f).context("manifest entry")?,
                };
                let report = convert_file(&pair.png, &ours, FormatArg::Svg, &fixture_settings, &opts, 1.0, None, &[])?;
                let ours_text = std::fs::read_to_string(&ours)?;
                let reference = std::fs::read_to_string(&pair.svg)?;
                let vs_ref = vectorizer_eval::compare_svgs(&reference, &ours_text)?;
                let src = vectorizer_eval::load_image(&pair.png)?;
                let vs_src = vectorizer_eval::compare_svg_to_png(&ours_text, &src)?;
                Ok((vs_ref, vs_src, report))
            });
            EvalRow { name: pair.name.clone(), flags: flags.flatten(), result }
        })
        .collect();

    println!("## Reference SVG vs source (ceiling)\n\n{}", ceilings.to_markdown());
    let mut md = format!(
        "## Ours ({})\n\n| fixture | settings | status | groups ours/ref | paths ours/ref | vs ref mean L2 | p99 L2 | mismatch | mean IoU | vs src mismatch | ceiling | ratio | pass | ms |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
        if manifest.is_some() { "manifest settings" } else { "command-line settings" }
    );
    let mut json_rows = Vec::new();
    let (mut errors, mut fails) = (0, 0);
    for row in &rows {
        let ceiling = ceilings.fixtures.iter().find(|f| f.name == row.name).map(|f| f.png_metrics.mismatch_area);
        let flags_text = row.flags.as_ref().map_or_else(|| "(command line)".to_owned(), |f| f.join(" "));
        match &row.result {
            Ok((vs_ref, vs_src, conv)) => {
                let (a, b) = (&vs_ref.a, vs_ref.b.as_ref().expect("svg vs svg"));
                let m = &vs_ref.metrics;
                let ratio = ceiling.filter(|c| *c > 0.0).map(|c| m.mismatch_area / c);
                let pass = ratio.is_some_and(|r| r <= 2.0) && a.groups.len() == b.groups.len();
                fails += usize::from(!pass);
                let _ = writeln!(
                    md,
                    "| {} | {} | ok | {}/{} | {}/{} | {:.2} | {:.1} | {:.2} % | {} | {:.2} % | {} | {} | {} | {:.0} |",
                    row.name,
                    flags_text,
                    b.groups.len(),
                    a.groups.len(),
                    b.path_count,
                    a.path_count,
                    m.mean_l2,
                    m.p99_l2,
                    m.mismatch_area * 100.0,
                    m.mean_iou.map_or("–".into(), |v| format!("{v:.3}")),
                    vs_src.metrics.mismatch_area * 100.0,
                    ceiling.map_or("–".into(), |c| format!("{:.2} %", c * 100.0)),
                    ratio.map_or("–".into(), |r| format!("{r:.2}×")),
                    if pass { "yes" } else { "no" },
                    conv.total.as_secs_f64() * 1e3
                );
                json_rows.push(json!({
                    "name": row.name, "status": "ok", "pass": pass, "flags": row.flags,
                    "groups": [b.groups.len(), a.groups.len()], "paths": [b.path_count, a.path_count],
                    "vs_reference": serde_json::to_value(m)?, "vs_source": serde_json::to_value(&vs_src.metrics)?,
                    "ceiling_mismatch": ceiling, "total_ms": conv.total.as_secs_f64() * 1e3,
                    "stages_ms": conv.stages.iter().map(|(s, d)| json!({"stage": format!("{s:?}"), "ms": d.as_secs_f64() * 1e3})).collect::<Vec<_>>(),
                }));
            }
            Err(e) => {
                errors += 1;
                let msg = format!("{e:#}").replace('|', "/");
                let _ = writeln!(md, "| {} | {} | error: {msg} | | | | | | | | | | | |", row.name, flags_text);
                json_rows.push(json!({"name": row.name, "status": "error", "flags": row.flags, "error": msg}));
            }
        }
    }
    println!("{md}");
    let doc = json!({
        "mode": if manifest.is_some() { "manifest" } else { "command-line" },
        "settings": if manifest.is_some() { "per fixture (see flags)".to_owned() } else { format!("{settings:?}") },
        "fixtures": json_rows,
    });
    for path in [json_path, baseline].into_iter().flatten() {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&doc)?).with_context(|| format!("writing {}", path.display()))?;
    }
    if errors > 0 {
        bail!("{errors} of {} fixtures failed to convert", rows.len());
    }
    if strict && fails > 0 {
        bail!("{fails} of {} fixtures miss the pass thresholds", rows.len());
    }
    Ok(())
}

#[cfg(test)]
mod manifest_tests {
    use super::*;

    #[test]
    fn manifest_entries_become_flags() {
        let m = parse_manifest(
            "# comment\n[a_4colors]\ntype = \"blended\" # trailing\nquality = \"high\"\ncolors = 4\n\n[b]\nflexible = true\nno_sharp_corners = false\npalette = \"#ff0000,#00ff00\"\n",
        )
        .unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0], ("a_4colors".to_owned(), ["--type", "blended", "--quality", "high", "--colors", "4"].map(String::from).to_vec()));
        assert_eq!(m[1].1, ["--flexible", "--palette", "#ff0000,#00ff00"].map(String::from).to_vec());
        assert!(settings_from_flags(&m[0].1).is_ok());
    }

    #[test]
    fn manifest_rejects_bad_lines() {
        assert!(parse_manifest("type = \"x\"\n").is_err(), "key outside a table");
        assert!(parse_manifest("[a]\n[a]\n").is_err(), "duplicate table");
        assert!(parse_manifest("[a]\ncolors = four\n").is_err(), "bare word");
        assert!(settings_from_flags(&["--colours".into(), "4".into()]).is_err(), "unknown flag");
    }

    #[test]
    fn checked_in_manifest_covers_the_fixtures() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let m = parse_manifest(&std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
        for pair in vectorizer_eval::fixtures::discover(&dir).unwrap() {
            let (_, flags) = m.iter().find(|(n, _)| *n == pair.name).unwrap_or_else(|| panic!("{} missing from the manifest", pair.name));
            settings_from_flags(flags).unwrap();
        }
    }
}
