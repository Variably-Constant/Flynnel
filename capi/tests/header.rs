//! The committed header is the one cbindgen generates from this crate. The
//! test regenerates it and fails on any difference, naming the first line
//! that differs; with `FLYNNEL_REGENERATE_HEADER=1` it writes the generated
//! text over the committed file instead, which is how the header is
//! updated.

use std::path::{Path, PathBuf};

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn generate() -> String {
    let config = cbindgen::Config::from_file(crate_dir().join("cbindgen.toml")).expect("cbindgen.toml parses");
    let bindings = cbindgen::Builder::new()
        .with_crate(crate_dir())
        .with_config(config)
        .generate()
        .expect("cbindgen generates the header");
    let mut out = Vec::new();
    bindings.write(&mut out);
    String::from_utf8(out).expect("the header is UTF-8")
}

fn normalize(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// The 1-based number of the first line where `committed` and `generated`
/// differ, or the line after the shorter one when one is a prefix of the
/// other.
fn first_difference(committed: &str, generated: &str) -> usize {
    match committed.lines().zip(generated.lines()).position(|(a, b)| a != b) {
        Some(index) => index + 1,
        None => committed.lines().count().min(generated.lines().count()) + 1,
    }
}

fn check_or_write(path: &Path, generated: &str) {
    if std::env::var_os("FLYNNEL_REGENERATE_HEADER").is_some() {
        std::fs::create_dir_all(path.parent().expect("the header has a parent directory"))
            .expect("the include directory can be made");
        std::fs::write(path, generated).expect("the header can be written");
        return;
    }
    let committed = match std::fs::read_to_string(path) {
        Ok(text) => normalize(&text),
        Err(e) => panic!(
            "{} cannot be read ({e}); run with FLYNNEL_REGENERATE_HEADER=1 to write it",
            path.display()
        ),
    };
    if committed != generated {
        panic!(
            "{} differs from what cbindgen generates from the crate; first difference at line {}. \
             Run with FLYNNEL_REGENERATE_HEADER=1 to rewrite it and commit the result.",
            path.display(),
            first_difference(&committed, generated)
        );
    }
}

#[test]
fn the_committed_header_is_the_generated_one() {
    let generated = normalize(&generate());
    check_or_write(&crate_dir().join("include").join("flynnel.h"), &generated);
}
