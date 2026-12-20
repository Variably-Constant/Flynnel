//! The census's table of what each C entry exposes, against the committed
//! header: every function `include/flynnel.h` declares is in exactly one of
//! `BINDS` and `BOUNDARY`, neither list names a function the header does
//! not declare, and every bound path is written as the census writes it.

use std::collections::BTreeSet;
use std::path::PathBuf;

use flynnel_capi::binds::{BINDS, BOUNDARY, bind_list};

/// The `flynnel_` names the header declares as functions: each one written
/// directly before `(` on a line that is not part of a comment.
fn declared() -> BTreeSet<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include").join("flynnel.h");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => panic!("{} cannot be read: {e}", path.display()),
    };
    let mut names = BTreeSet::new();
    for line in text.lines() {
        let code = line.trim_start();
        if code.starts_with("/*") || code.starts_with('*') || code.starts_with("//") {
            continue;
        }
        let mut rest = code;
        while let Some(at) = rest.find("flynnel_") {
            let tail = &rest[at..];
            let mut end = tail.len();
            for (index, c) in tail.char_indices() {
                if !(c.is_ascii_alphanumeric() || c == '_') {
                    end = index;
                    break;
                }
            }
            if tail[end..].starts_with('(') {
                names.insert(tail[..end].to_string());
            }
            rest = &tail[end..];
        }
    }
    names
}

fn listed() -> impl Iterator<Item = &'static str> {
    BINDS.iter().map(|(name, _)| *name).chain(BOUNDARY.iter().copied())
}

#[test]
fn the_header_parse_finds_the_declared_entries() {
    let names = declared();
    for known in ["flynnel_strerror", "flynnel_stop_flag_is_raised", "flynnel_background_scope_leave"] {
        assert!(names.contains(known), "the header parse did not find {known}; it found {names:?}");
    }
    assert!(!names.contains("flynnel_handle"), "the parse took the handle type for a function");
}

#[test]
fn every_declared_entry_is_in_exactly_one_list() {
    let bound: BTreeSet<&str> = BINDS.iter().map(|(name, _)| *name).collect();
    let boundary: BTreeSet<&str> = BOUNDARY.iter().copied().collect();
    for name in &declared() {
        let in_binds = bound.contains(name.as_str());
        let in_boundary = boundary.contains(name.as_str());
        assert!(
            in_binds != in_boundary,
            "{name} is in {} of BINDS and BOUNDARY, and it belongs in exactly one",
            if in_binds { "both" } else { "neither" }
        );
    }
}

#[test]
fn neither_list_names_an_entry_the_header_lacks() {
    let declared = declared();
    for name in listed() {
        assert!(declared.contains(name), "{name} is listed, and include/flynnel.h declares no such function");
    }
}

#[test]
fn no_entry_is_listed_twice() {
    let mut seen = BTreeSet::new();
    for name in listed() {
        assert!(seen.insert(name), "{name} is listed twice");
    }
}

#[test]
fn every_bound_path_is_written_as_the_census_writes_it() {
    for (name, paths) in BINDS {
        assert!(
            !paths.is_empty(),
            "{name} is in BINDS with no crate path; an entry that exposes none belongs in BOUNDARY"
        );
        for path in *paths {
            let mut segments = path.split("::");
            assert_eq!(segments.next(), Some("crate"), "{name} binds {path}, which does not start at crate::");
            let mut count = 0usize;
            for segment in segments {
                count += 1;
                let mut chars = segment.chars();
                let starts = matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_');
                assert!(
                    starts && chars.all(|c| c.is_ascii_alphanumeric() || c == '_'),
                    "{name} binds {path}, whose segment {segment:?} is not a Rust name"
                );
            }
            assert!(count > 0, "{name} binds {path}, which names nothing beneath crate");
        }
    }
}

#[test]
fn the_list_has_one_line_for_each_bound_path() {
    let text = bind_list();
    let expected: usize = BINDS.iter().map(|(_, paths)| paths.len()).sum();
    assert_eq!(text.lines().count(), expected);
    for line in text.lines() {
        assert_eq!(line.split('\t').count(), 2, "{line:?} is not one name<TAB>crate::path pair");
    }
}
