//! The built library exports exactly the C entries `capi/src/binds.rs` lists,
//! which `tests/binds.rs` checks are the functions the header declares: no
//! link marker of the crate, and nothing else beside them.

use std::collections::BTreeSet;
use std::path::PathBuf;

use flynnel_capi::binds::{BINDS, BOUNDARY};
use object::Object;

/// The shared library cargo builds beside this test binary.
fn library() -> PathBuf {
    let exe = std::env::current_exe().expect("the test binary has a path");
    let deps = exe.parent().expect("the test binary is in a directory");
    let name = if cfg!(windows) {
        "flynnel_capi.dll"
    } else if cfg!(target_os = "macos") {
        "libflynnel_capi.dylib"
    } else {
        "libflynnel_capi.so"
    };
    deps.join(name)
}

#[test]
fn the_library_exports_exactly_the_entries_its_header_declares() {
    let path = library();
    let data = match std::fs::read(&path) {
        Ok(data) => data,
        Err(e) => panic!("{} cannot be read ({e}); cargo test builds it beside this test", path.display()),
    };
    let file = match object::File::parse(&*data) {
        Ok(file) => file,
        Err(e) => panic!("{} is not an object file: {e}", path.display()),
    };
    let exports = match file.exports() {
        Ok(exports) => exports,
        Err(e) => panic!("{} has no readable export table: {e}", path.display()),
    };
    let mut exported = BTreeSet::new();
    for export in exports {
        let export = match export {
            Ok(export) => export,
            Err(e) => panic!("{} has an export entry that cannot be read: {e}", path.display()),
        };
        // An export with an ordinal and no name is named by its ordinal, so
        // the comparison below reports it as an export the header lacks.
        let name = match export.name() {
            object::NameOrOrdinal::Name(bytes) => String::from_utf8_lossy(bytes).into_owned(),
            object::NameOrOrdinal::Ordinal(ordinal) => format!("#{ordinal}"),
        };
        // Mach-O writes every C name with a leading underscore.
        let bare = if cfg!(target_os = "macos") { name.strip_prefix('_').map(str::to_string) } else { None };
        exported.insert(match bare {
            Some(bare) => bare,
            None => name,
        });
    }
    let entries: BTreeSet<String> = BINDS
        .iter()
        .map(|(name, _)| *name)
        .chain(BOUNDARY.iter().copied())
        .map(str::to_string)
        .collect();
    let extra: Vec<&String> = exported.difference(&entries).collect();
    let missing: Vec<&String> = entries.difference(&exported).collect();
    assert!(
        extra.is_empty() && missing.is_empty(),
        "{} exports {} name(s) the header does not declare, {extra:?}, and lacks {} it does, {missing:?}",
        path.display(),
        extra.len(),
        missing.len()
    );
}
