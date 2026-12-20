//! What each C entry exposes of the crate: the table the census reads to
//! check the C surface (`census --surface c`).
//!
//! Every entry the header declares is in exactly one of the two lists.
//! [`BINDS`] names the crate items an entry exposes, as `crate::` paths the
//! way the census writes them. [`BOUNDARY`] names the entries that expose
//! no crate item: the boundary's own error reporting, handle bookkeeping
//! and version numbers, and the background scope's half kept on the C side
//! until an entry that dispatches into the crate reads it. `tests/binds.rs`
//! checks both lists against `include/flynnel.h`.

/// Every C entry that exposes crate items, with the crate paths it exposes.
pub const BINDS: &[(&str, &[&str])] = &[];

/// Every C entry that exposes no crate item.
pub const BOUNDARY: &[&str] = &[
    "flynnel_abi_version",
    "flynnel_background_scope_depth",
    "flynnel_background_scope_enter",
    "flynnel_background_scope_leave",
    "flynnel_handle_destroy",
    "flynnel_last_error_detail",
    "flynnel_live_handles",
    "flynnel_stop_flag_is_raised",
    "flynnel_stop_flag_lower",
    "flynnel_stop_flag_new",
    "flynnel_stop_flag_raise",
    "flynnel_strerror",
    "flynnel_version",
];

/// [`BINDS`] as the census reads it: one `name<TAB>crate::path` line for
/// each crate path an entry exposes, in the table's order.
pub fn bind_list() -> String {
    let mut out = String::new();
    for (name, paths) in BINDS {
        for path in *paths {
            out.push_str(name);
            out.push('\t');
            out.push_str(path);
            out.push('\n');
        }
    }
    out
}
