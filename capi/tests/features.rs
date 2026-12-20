//! capi builds the crate with every default feature but link-markers, so its
//! library exports only the entries its header declares. This checks that
//! list against the crate's own defaults, so a default the crate gains is
//! not left out of the C library.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn manifest(path: &Path) -> toml::Table {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => panic!("{} cannot be read: {e}", path.display()),
    };
    match text.parse::<toml::Table>() {
        Ok(table) => table,
        Err(e) => panic!("{} is not TOML: {e}", path.display()),
    }
}

fn names(value: Option<&toml::Value>, what: &str) -> BTreeSet<String> {
    let Some(toml::Value::Array(items)) = value else {
        panic!("{what} is not a list");
    };
    items
        .iter()
        .map(|item| match item {
            toml::Value::String(name) => name.clone(),
            other => panic!("{what} has {other}, which is not a feature name"),
        })
        .collect()
}

#[test]
fn capi_takes_every_default_feature_of_the_crate_but_link_markers() {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let crate_manifest = manifest(&here.join("..").join("Cargo.toml"));
    let capi_manifest = manifest(&here.join("Cargo.toml"));

    let features = crate_manifest.get("features");
    let mut defaults = names(features.and_then(|f| f.get("default")), "the crate's default features");
    assert!(defaults.remove("link-markers"), "the crate's defaults do not include link-markers");

    let dependency = capi_manifest
        .get("dependencies")
        .and_then(|d| d.get("flynnel"))
        .expect("capi depends on flynnel");
    assert_eq!(
        dependency.get("default-features").and_then(toml::Value::as_bool),
        Some(false),
        "capi takes flynnel with default-features = false"
    );
    let taken = names(dependency.get("features"), "capi's flynnel features");
    assert_eq!(taken, defaults, "capi's flynnel features are not the crate's defaults without link-markers");
}
