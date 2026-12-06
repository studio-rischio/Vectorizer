//! Generates `include/vectorizer.h` with cbindgen. The header is only rewritten when its
//! contents change, so downstream builds (SwiftPM) do not see spurious mtime updates.
use std::path::PathBuf;

fn main() {
    let crate_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    let config = match cbindgen::Config::from_file(crate_dir.join("cbindgen.toml")) {
        Ok(c) => c,
        Err(e) => {
            println!("cargo:warning=cbindgen.toml: {e}");
            return;
        }
    };
    let out = crate_dir.join("include").join("vectorizer.h");
    match cbindgen::Builder::new().with_crate(&crate_dir).with_config(config).generate() {
        Ok(bindings) => {
            let mut buf = Vec::new();
            bindings.write(&mut buf);
            if std::fs::read(&out).ok().as_deref() != Some(&buf[..]) {
                let _ = std::fs::create_dir_all(out.parent().expect("include dir"));
                if let Err(e) = std::fs::write(&out, &buf) {
                    println!("cargo:warning=writing {}: {e}", out.display());
                }
            }
        }
        // A parse failure here must not break the Rust build; rustc reports the real error.
        Err(e) => println!("cargo:warning=cbindgen failed, vectorizer.h not updated: {e}"),
    }
}
