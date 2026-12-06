//! End-to-end tests of the `vectorizer` binary (spawned with `std::process::Command`).
//! Everything runs on the crisp path (`--type crisp`), which needs no anti-aliased stage.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vectorizer"))
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

/// A fresh scratch directory under the target dir.
fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(cmd: &mut Command) -> Output {
    let out = cmd.output().expect("spawn vectorizer");
    if !out.status.success() {
        panic!(
            "{cmd:?} failed ({})\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    out
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// Basic mode, crisp artwork, four colours from the palette finder: the crisp path on sailboat.
const CRISP_4: [&str; 6] = ["--mode", "basic", "--type", "crisp", "--colors", "4"];

#[test]
fn info_reports_size_and_preset() {
    let o = run(bin().args(["info"]).arg(fixtures().join("sailboat.png")).args(["--type", "crisp", "--quality", "high"]));
    let s = stdout(&o);
    assert!(s.contains("800 x 800"), "{s}");
    assert!(s.contains("artwork_crisp_high"), "{s}");
}

#[test]
fn convert_to_all_three_formats() {
    let dir = scratch("convert");
    let input = fixtures().join("sailboat.png");
    for ext in ["svg", "pdf", "png"] {
        let out = dir.join(format!("sailboat.{ext}"));
        let o = run(bin().arg("convert").arg(&input).arg("-o").arg(&out).args(CRISP_4).arg("--timings"));
        let s = stdout(&o);
        assert!(s.contains("wrote"), "{s}");
        assert!(s.contains("timings (ms)") && s.contains("smooth") && s.contains("fit"), "{s}");
        let bytes = std::fs::read(&out).unwrap();
        match ext {
            "svg" => {
                let text = String::from_utf8(bytes).unwrap();
                let stats = vectorizer_eval::svg_stats(&text).unwrap();
                assert_eq!(stats.groups.iter().filter(|g| g.path_count > 0).count(), 4, "four visible colours");
            }
            "pdf" => assert!(bytes.starts_with(b"%PDF-1.4")),
            _ => {
                assert!(bytes.starts_with(b"\x89PNG"));
                let img = vectorizer_eval::load_image(&out).unwrap();
                assert_eq!((img.width, img.height), (800, 800));
            }
        }
    }
    // --png-scale and --dump-stages.
    let out = dir.join("half.png");
    let dump = dir.join("stages");
    run(bin().arg("convert").arg(&input).arg("-o").arg(&out).args(CRISP_4).args(["--png-scale", "0.5", "--dump-stages"]).arg(&dump));
    assert_eq!(vectorizer_eval::load_image(&out).unwrap().width, 400);
    for f in ["segmentation.png", "traced.svg", "smoothed.svg", "fitted.svg", "info.json"] {
        assert!(dump.join(f).is_file(), "missing {f}");
    }
}

#[test]
fn convert_usage_errors_exit_non_zero() {
    let input = fixtures().join("sailboat.png");
    let o = bin().arg("convert").arg(&input).args(["--colors", "4", "--flexible"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "clap usage error");
    let o = bin().arg("convert").arg(&input).args(["--mode", "basic"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--type"));
    let o = bin().arg("convert").arg("/nonexistent/x.png").output().unwrap();
    assert_eq!(o.status.code(), Some(1));
}

fn read_all(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let p = e.unwrap().path();
            (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).unwrap())
        })
        .collect();
    v.sort();
    v
}

#[test]
fn batch_over_fixtures_is_parallel_and_deterministic() {
    let a = scratch("batch_a");
    let b = scratch("batch_b");
    let args = ["--type", "crisp", "--quality", "high", "--colors", "4"];
    let o = run(bin().arg("batch").arg(fixtures()).arg("--out").arg(&a).args(["--jobs", "4"]).args(args));
    let s = stdout(&o);
    assert_eq!(s.lines().filter(|l| l.starts_with("ok ")).count(), 4, "{s}");
    run(bin().arg("batch").arg(fixtures()).arg("--out").arg(&b).args(["--jobs", "1"]).args(args));
    let (ra, rb) = (read_all(&a), read_all(&b));
    assert_eq!(ra.len(), 4);
    assert!(ra.iter().map(|(n, _)| n.as_str()).eq(["dial.svg", "landscape.svg", "mug_small.svg", "sailboat.svg"]));
    assert!(ra == rb, "outputs differ between --jobs 4 and --jobs 1");
}

#[test]
fn batch_reports_failures() {
    let dir = scratch("batch_fail");
    let missing = dir.join("missing.png");
    let o = bin().arg("batch").arg(fixtures().join("mug_small.png")).arg(&missing).arg("--out").arg(&dir).args(["--type", "crisp", "--colors", "3"]).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    let s = stdout(&o);
    assert!(s.contains("ok    ") && s.contains("FAIL  "), "{s}");
}
