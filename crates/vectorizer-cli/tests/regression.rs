//! Fidelity regression test: `vectorizer eval` with the fixture manifest settings,
//! compared against the checked-in baseline `tests/fixtures/baseline/manifest.json`.
//!
//! Fails when, for any fixture of the baseline,
//! * the conversion errors,
//! * the group or path count (ours) differs from the baseline, or
//! * the mismatch area vs the reference grows by more than 10 % relative
//!   (with an absolute floor of 0.001 % of the pixels for near-zero baselines).
//!
//! Improvements pass; refresh the baseline after an intended change with
//! `cargo run --release -p vectorizer-cli -- eval --baseline tests/fixtures/baseline/manifest.json`
//! (and `eval --auto --baseline tests/fixtures/baseline/auto.json` for the informational
//! automatic-mode baseline). Debug and release builds give identical SVGs, so the
//! baseline holds for both; the debug run takes about 30 s.
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// Allowed relative growth of the mismatch area.
const MISMATCH_REL_TOLERANCE: f64 = 0.10;
/// Absolute slack (fraction of pixels) so a zero or near-zero baseline does not fail on noise.
const MISMATCH_ABS_FLOOR: f64 = 1e-5;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read_json(p: &Path) -> Value {
    let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("reading {}: {e}", p.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parsing {}: {e}", p.display()))
}

/// Runs `vectorizer eval <extra>` over the fixtures and returns the JSON report.
fn run_eval(dir: &Path, extra: &[&str]) -> Value {
    let json = dir.join("report.json");
    let out = Command::new(env!("CARGO_BIN_EXE_vectorizer"))
        .arg("eval")
        .arg("--fixtures")
        .arg(root().join("tests/fixtures"))
        .arg("--out")
        .arg(dir.join("svg"))
        .arg("--json")
        .arg(&json)
        .args(extra)
        .output()
        .expect("spawn vectorizer");
    assert!(
        out.status.success(),
        "eval failed ({})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    read_json(&json)
}

fn fixture<'a>(doc: &'a Value, name: &str) -> Option<&'a Value> {
    doc["fixtures"].as_array()?.iter().find(|f| f["name"] == name)
}

fn mismatch(f: &Value) -> f64 {
    f["vs_reference"]["mismatch_area"].as_f64().expect("vs_reference.mismatch_area")
}

/// `[ours, reference]` count pair as written by `eval`.
fn counts(f: &Value, key: &str) -> (u64, u64) {
    let v = &f[key];
    (v[0].as_u64().expect("count"), v[1].as_u64().expect("count"))
}

/// Compares `now` against `base`; returns one line per regression.
fn regressions(base: &Value, now: &Value) -> Vec<String> {
    let mut bad = Vec::new();
    for b in base["fixtures"].as_array().expect("baseline fixtures") {
        let name = b["name"].as_str().expect("name");
        let Some(n) = fixture(now, name) else {
            bad.push(format!("{name}: missing from the eval report"));
            continue;
        };
        if n["status"] != "ok" {
            bad.push(format!("{name}: {}", n["error"]));
            continue;
        }
        if n["flags"] != b["flags"] {
            bad.push(format!("{name}: settings changed from {} to {} (refresh the baseline)", b["flags"], n["flags"]));
        }
        for key in ["groups", "paths"] {
            if counts(n, key) != counts(b, key) {
                bad.push(format!("{name}: {key} ours/ref {:?}, baseline {:?}", counts(n, key), counts(b, key)));
            }
        }
        let (m, mb) = (mismatch(n), mismatch(b));
        let limit = (mb * (1.0 + MISMATCH_REL_TOLERANCE)).max(mb + MISMATCH_ABS_FLOOR);
        if m > limit {
            bad.push(format!("{name}: mismatch vs reference {:.4} % > {:.4} % (baseline {:.4} % + 10 %)", m * 100.0, limit * 100.0, mb * 100.0));
        }
    }
    bad
}

#[test]
fn manifest_eval_does_not_regress() {
    let base = read_json(&root().join("tests/fixtures/baseline/manifest.json"));
    assert_eq!(base["mode"], "manifest", "the regression baseline must come from a manifest run");
    let now = run_eval(&scratch("regression_manifest"), &[]);
    let bad = regressions(&base, &now);
    assert!(bad.is_empty(), "fidelity regressions against tests/fixtures/baseline/manifest.json:\n{}", bad.join("\n"));
}

/// Automatic mode (classifier decides type, quality and palette): informational only, the
/// fixtures were made with hand-chosen colour counts. Prints the comparison, never fails on it.
#[test]
#[ignore = "informational: automatic mode is not under test (run with --ignored)"]
fn auto_eval_against_informational_baseline() {
    let base = read_json(&root().join("tests/fixtures/baseline/auto.json"));
    let now = run_eval(&scratch("regression_auto"), &["--auto"]);
    let bad = regressions(&base, &now);
    println!("automatic mode vs tests/fixtures/baseline/auto.json: {}", if bad.is_empty() { "no change".to_owned() } else { bad.join("\n") });
}

#[test]
fn regression_rule_flags_worse_results() {
    let base: Value = serde_json::from_str(
        r#"{"mode":"manifest","fixtures":[{"name":"a","status":"ok","flags":["--colors","4"],"groups":[4,4],"paths":[23,23],"vs_reference":{"mismatch_area":0.01}}]}"#,
    )
    .unwrap();
    let with = |groups: u64, paths: u64, m: f64| -> Value {
        serde_json::from_str(&format!(
            r#"{{"fixtures":[{{"name":"a","status":"ok","flags":["--colors","4"],"groups":[{groups},4],"paths":[{paths},23],"vs_reference":{{"mismatch_area":{m}}}}}]}}"#
        ))
        .unwrap()
    };
    assert!(regressions(&base, &with(4, 23, 0.0109)).is_empty(), "+9 % is tolerated");
    assert!(regressions(&base, &with(4, 23, 0.005)).is_empty(), "improvements pass");
    assert_eq!(regressions(&base, &with(4, 23, 0.0111)).len(), 1, "+11 % fails");
    assert_eq!(regressions(&base, &with(5, 23, 0.01)).len(), 1, "group count change fails");
    assert_eq!(regressions(&base, &with(4, 22, 0.01)).len(), 1, "path count change fails");
    assert_eq!(regressions(&base, &serde_json::json!({"fixtures": []})).len(), 1, "missing fixture fails");
}
