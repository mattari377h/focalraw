use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    // ort-sys 2.0.0-rc.15 bundles macOS CoreML objects referencing ___isPlatformVersionAtLeast
    // without explicitly linking clang's compiler-rt runtime on macOS.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".to_string());
        if let Ok(output) = Command::new(cc).arg("--print-search-dirs").output() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(base) = stdout.lines().find_map(|l| l.strip_prefix("libraries: =")) {
                let mut found = false;
                for entry in base.trim().split(':') {
                    let darwin_dir = Path::new(entry.trim()).join("lib").join("darwin");
                    if darwin_dir.join("libclang_rt.osx.a").exists() {
                        println!("cargo:rustc-link-search=native={}", darwin_dir.display());
                        println!("cargo:rustc-link-lib=static=clang_rt.osx");
                        found = true;
                        break;
                    }
                }
                if !found {
                    println!(
                        "cargo:warning=libclang_rt.osx.a not found under clang search dirs: {}",
                        base.trim()
                    );
                }
            }
        }
    }
}
