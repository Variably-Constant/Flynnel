//! Proves a binding covers the scheduler, by reading the scheduler.
//!
//! A binding is missing a function and nothing says so: the module
//! imports, every suite passes, and the gap is invisible until someone
//! needs the thing. A test written against the module can never find
//! that, because the module is what is incomplete. So this reads the
//! crate's own source and asks, of every public item, whether the
//! binding exposes it or the census says why not.
//!
//! One tool covers every binding surface, picked with `--surface`:
//! `pwrs`, the PowerShell module, which is the default; `python`, the
//! `flynnel` package; and `c`, the C ABI in `capi/`. Each surface has a
//! census table of its own with the same six reasons.
//!
//! # What it reads
//!
//! `../src/**/*.rs`, parsed with syn. Every `pub` item, with the module
//! path that reaches it and the cfg gating it.
//!
//! An item declared `pub` inside a module nobody re-exports is not
//! reachable, so the module tree is walked first and an item counts
//! only when every module above it is `pub mod`. Counting unreachable
//! items would make the census a list of work nobody can do.
//!
//! An item that a reachable module re-exports with `pub use` out of a
//! private module is reachable by the re-export's path:
//! `crate::kernels::map` for the `map` that `kernels` takes from its
//! private `arrays`, with the methods of a re-exported type beneath it.
//! Every surface checks these items like any other.
//!
//! The surface's census table, `census.toml` beside this crate for pwrs,
//! `../py/census.toml` for python and `../capi/census.toml` for c, which
//! names every public item deliberately not bound and why.
//!
//! The surface's built list of what is bound, given as the one positional
//! argument. For pwrs it is the built module's own manifest,
//! `target/pwrs/Flynnel/Flynnel.psd1`, whose CmdletsToExport and
//! AliasesToExport are matched to items by name. For python it is the
//! list the py gate writes from `flynnel.__binds__` after building the
//! package, one `name<TAB>crate::path` line for each item a name binds,
//! matched to items exactly by path. For c it is the list capi's `binds`
//! example prints from that crate's table, in the same form and matched
//! the same way. There is no separate descriptor
//! file: the list is what the build makes, and it is checked rather than
//! assumed because a tool reading a file that does not exist would report
//! every item uncovered and look like a finding.
//!
//! # What it fails on
//!
//! A public item in neither. A census entry for an item that no longer
//! exists. A reason that is not one of the six. A
//! `takes-a-rust-closure` entry that names nothing reaching the
//! primitive. A `pending-on-main` entry whose commit is already an
//! ancestor of `HEAD`, so the reminder cannot be forgotten. On the python
//! and c surfaces, a bound path that is not a public item.
//!
//! # It stops rather than skipping
//!
//! A file it cannot read or parse, a module file that is not where the
//! declaration says, a type it cannot name: every one of these exits
//! non-zero naming the thing. None of them is skipped. A completeness
//! tool that quietly drops what it could not read reports a smaller
//! surface and calls it covered, which is the defect it exists to
//! catch, wearing its own uniform. A `pub use` leaf naming something this
//! tool does not collect, an item of another crate or a macro, is listed.
//!
//! Exit 0 is the only quiet answer, and it prints the counts anyway,
//! because a gate that prints nothing when it passes cannot be told
//! from one that did not run.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The reasons a public item may be absent from the binding. Fixed:
/// an entry carrying anything else fails, because a free-text reason
/// is a place for "not yet" to hide.
const REASONS: [&str; 6] = [
    "generic-over-caller-type",
    "takes-a-rust-closure",
    "unsafe-or-structural",
    "internal-to-another-surface",
    "not-in-the-shipped-feature-set",
    "pending-on-main",
];

/// How many re-exports one `pub use` chain may pass through. Rust refuses
/// a cycle of re-exports, so a chain this long is a defect in this tool's
/// reading of the tree, and it stops rather than looping.
const MAX_HOPS: usize = 8;

/// A binding surface the census checks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Surface {
    /// The PowerShell module, whose bound names come from its manifest and
    /// match items by name.
    Pwrs,
    /// The Python package, whose bound items come from `__binds__` and
    /// match items exactly by path.
    Python,
    /// The C ABI in `capi/`, whose bound items come from its table of what
    /// each entry exposes and match items exactly by path.
    C,
}

impl Surface {
    fn name(self) -> &'static str {
        match self {
            Self::Pwrs => "pwrs",
            Self::Python => "python",
            Self::C => "c",
        }
    }

    /// What to pass as the built list, for the line that says none was.
    fn list_hint(self) -> &'static str {
        match self {
            Self::Pwrs => "target/pwrs/Flynnel/Flynnel.psd1",
            Self::Python => "the name<TAB>path list the py gate writes from flynnel.__binds__",
            Self::C => "the name<TAB>path list capi's binds example prints",
        }
    }
}

/// What a surface binds, as its built list gives it.
enum Bound {
    /// Names, matched to items loosely by their last segment.
    Names(BTreeSet<String>),
    /// Crate paths, each with the names that bind it, matched exactly.
    Paths(BTreeMap<String, Vec<String>>),
}

impl Bound {
    fn binds(&self, path: &str) -> bool {
        match self {
            Self::Names(names) => names.iter().any(|b| binds(b, path)),
            Self::Paths(paths) => paths.contains_key(path),
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Names(names) => format!("{} bound name(s)", names.len()),
            Self::Paths(paths) => format!("{} bound path(s)", paths.len()),
        }
    }
}

/// Stop, naming what could not be done. Exit 2 is distinct from the
/// exit 1 a census gap gives, so a broken tool and a real finding are
/// never the same answer to a caller.
fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("census: FAIL {what}");
    std::process::exit(2)
}

/// One public item found in the crate.
#[derive(Debug, Clone)]
struct Item {
    /// The path a caller would write, as `crate::a::b::Name`.
    path: String,
    /// The module the item is defined in, as `a::b`.
    module: String,
    /// fn, struct, enum, trait, method, const, static, type.
    kind: &'static str,
    /// The feature or target this item is gated behind, joined where
    /// there is more than one. Empty for an ungated item.
    cfg: String,
    /// Whether every module above the definition, and the one it sits
    /// in, is `pub mod`.
    reachable: bool,
}

/// One leaf of a `pub use`: what it names, and by which name it is
/// reachable in the module the `use` sits in.
#[derive(Debug, Clone)]
struct Reexport {
    /// The module the `use` sits in.
    module: String,
    /// The module the leaf names something in, resolved from its path.
    from: String,
    /// The name taken from `from`, or None for a glob.
    name: Option<String>,
    /// The name it is reachable by in `module`. Empty for a glob.
    alias: String,
    /// The cfg gating the `use`.
    cfg: String,
}

/// One leaf of a `use` tree.
enum Leaf {
    /// A name, and the name it is reachable by, which `as` changes.
    Name { name: String, alias: String },
    /// `*`.
    Glob,
}

/// Everything read from the crate's modules.
#[derive(Default)]
struct Collected {
    /// Every public item, in reachable modules and private ones.
    items: Vec<Item>,
    /// Every `pub use` leaf naming a module of this crate.
    uses: Vec<Reexport>,
    /// Every module walked, file and inline, with whether it is reachable.
    modules: BTreeMap<String, bool>,
    /// The `pub use` leaves naming no module of this crate, as written.
    foreign: Vec<String>,
}

/// What following one `pub use` leaf found.
enum Resolved<'a> {
    /// Items defined in a private module under the name, with the cfg of
    /// every re-export the chain passed through.
    Items(Vec<&'a Item>, String),
    /// An item a reachable module defines or re-exports, which is
    /// collected at that module's path.
    Reachable,
    /// Nothing this tool collects.
    Missing,
}

/// One entry of census.toml.
#[derive(Debug, Clone, Default)]
struct Entry {
    item: String,
    reason: String,
    reaches: String,
    commit: String,
    line: usize,
}

/// The entry covering `path`: the one naming it exactly, or the
/// longest one naming something it sits inside.
///
/// Longest, so a specific entry beats the family entry above it. That
/// is what lets a reader carve one item out of a subtree and give it
/// its own reason without splitting the family into three hundred
/// lines to do it.
///
/// A prefix only counts on a path boundary. Without that check
/// `crate::sched::plan` would cover `crate::sched::planner`, which
/// shares its text and none of its meaning.
fn covering_entry<'a>(entries: &'a [Entry], path: &str) -> Option<&'a str> {
    let mut best: Option<&'a str> = None;
    for entry in entries {
        let item = entry.item.as_str();
        let covers = path == item
            || (path.len() > item.len()
                && path.starts_with(item)
                && path[item.len()..].starts_with("::"));
        if covers && best.is_none_or(|held| item.len() > held.len()) {
            best = Some(item);
        }
    }
    best
}

/// How many items the entry naming `item` covers. Every entry is counted
/// from zero before the pass, so an absent one is a defect in this tool.
fn covered_count(covered: &BTreeMap<&str, usize>, item: &str) -> usize {
    match covered.get(item) {
        Some(count) => *count,
        None => fail(format!("{item} was never counted, which is a defect in this tool")),
    }
}

/// The surface and the built list, from the command line. An option this
/// tool does not take stops it, since a misspelt `--surface` that fell
/// through to the default would check the wrong binding.
fn arguments() -> (Surface, Option<String>) {
    let mut surface = Surface::Pwrs;
    let mut list = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--surface" {
            surface = match args.next().as_deref() {
                Some("pwrs") => Surface::Pwrs,
                Some("python") => Surface::Python,
                Some("c") => Surface::C,
                other => fail(format!(
                    "--surface takes pwrs, python or c, and was given {other:?}"
                )),
            };
        } else if arg.starts_with('-') {
            fail(format!("{arg} is not an option this tool takes; it takes --surface"));
        } else if list.is_some() {
            fail(format!("{arg} is a second built list, and the tool takes one"));
        } else {
            list = Some(arg);
        }
    }
    (surface, list)
}

fn main() {
    let (surface, list) = arguments();
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let Some(parent) = manifest_dir.parent() else {
        fail(format!(
            "{} has no parent, so the scheduler's src cannot be found",
            manifest_dir.display()
        ))
    };
    let crate_src = parent.join("src");
    if !crate_src.is_dir() {
        fail(format!("{} is not a directory", crate_src.display()));
    }
    let census_path = match surface {
        Surface::Pwrs => manifest_dir.join("census.toml"),
        Surface::Python => parent.join("py").join("census.toml"),
        Surface::C => parent.join("capi").join("census.toml"),
    };
    let table = census_path.display().to_string();

    let tree = module_tree(&crate_src);
    let mut found = Collected::default();
    let mut files = 0usize;
    let mut unnamed = 0usize;
    walk(&crate_src, &crate_src, &tree, &mut found, &mut files, &mut unnamed);
    let (reexported, unresolved) = reexported_items(&found);
    let mut items: Vec<Item> = found.items.iter().filter(|i| i.reachable).cloned().collect();
    let own = items.len();
    items.extend(reexported.iter().cloned());
    items.sort_by(|a, b| a.path.cmp(&b.path));

    println!("census: surface {}", surface.name());
    println!(
        "census: read {files} module file(s) under {}, and {unnamed} file(s) no `mod` names",
        crate_src.display()
    );
    println!(
        "census: {} module(s) reachable from the crate root",
        tree.values().filter(|reachable| **reachable).count()
    );
    println!("census: {own} public item(s) in them");
    println!(
        "census: {} item(s) reachable only through a `pub use` out of a private module",
        reexported.len()
    );
    if !unresolved.is_empty() {
        println!(
            "census: {} `pub use` leaf(s) name nothing this tool collects, an item of another \
             crate or a macro:",
            unresolved.len()
        );
        for leaf in &unresolved {
            println!("  {leaf}");
        }
    }

    let (entries, mut failures) = read_census(&census_path);
    println!("census: {} entry(ies) in {table}", entries.len());

    // The built list. Optional because the tool is useful before the
    // binding has been built, but its absence is stated rather than
    // treated as an empty binding: an empty binding would make every
    // item look uncensused and bury the real gaps in noise.
    let bound = match &list {
        Some(path) => {
            let bound = match surface {
                Surface::Pwrs => Bound::Names(read_descriptor(Path::new(path))),
                Surface::Python | Surface::C => Bound::Paths(read_binds(Path::new(path))),
            };
            println!("census: {} from {path}", bound.describe());
            Some(bound)
        }
        None => {
            println!(
                "census: no built list given, so what is bound was not checked. Pass {} to \
                 check it.",
                surface.list_hint()
            );
            None
        }
    };

    // Whether an entry names something real is asked by the
    // covers-nothing pass further down, and only there. A module is not
    // among the items this tool collects, so an entry naming a module
    // covers its contents while naming no item itself, and asking whether
    // each entry is an item would fail every module-level entry. The
    // covers-nothing pass asks the question that matters: a misspelt leaf
    // path covers nothing, a path whose item was deleted covers nothing,
    // and a module prefix covers what is in the module.
    for entry in &entries {
        if !REASONS.contains(&entry.reason.as_str()) {
            failures.push(format!(
                "{table}:{} gives {} the reason {:?}, which is not one of: {}",
                entry.line,
                entry.item,
                entry.reason,
                REASONS.join(", ")
            ));
        }
        if entry.reason == "takes-a-rust-closure" && entry.reaches.is_empty() {
            failures.push(format!(
                "{table}:{} says {} takes a Rust closure but names nothing that reaches it. \
                 A closure-taking primitive is reachable by running a declared kernel, and \
                 the entry has to say which.",
                entry.line, entry.item
            ));
        }
        if entry.reason == "pending-on-main" {
            if entry.commit.is_empty() {
                failures.push(format!(
                    "{table}:{} is pending-on-main and names no commit, so nothing can tell \
                     when it stops being pending.",
                    entry.line
                ));
            } else if is_ancestor(&entry.commit) {
                failures.push(format!(
                    "{table}:{} holds {} as pending-on-main behind {}, which is already an \
                     ancestor of HEAD. Bind it and delete the entry.",
                    entry.line, entry.item, entry.commit
                ));
            }
        }
    }

    // Every public item is bound or censused.
    //
    // An entry covers the item it names and everything beneath it, so
    // a type's entry covers its methods and a module's entry covers
    // its contents. Exact paths alone cannot express the fact that
    // actually holds here - a whole family is behind a feature this
    // binding does not ship - and spelling that as three hundred
    // identical entries would be a worse record of it, not a better
    // one: nobody reads three hundred lines to learn one thing, and
    // the next person to add a function to that family has to
    // remember to add a line saying what every neighboring line
    // already says.
    //
    // How many items each entry covers is printed below, because a
    // prefix that quietly swallows more than its author meant is the
    // way this could go wrong.
    let mut covered: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in &entries {
        covered.insert(entry.item.as_str(), 0);
    }
    if let Some(bound) = &bound {
        for item in &items {
            if let Some(entry) = covering_entry(&entries, &item.path) {
                *covered.entry(entry).or_insert(0) += 1;
                continue;
            }
            if bound.binds(&item.path) {
                continue;
            }
            failures.push(format!(
                "{} ({}) is neither bound nor censused{}",
                item.path,
                item.kind,
                if item.cfg.is_empty() {
                    String::new()
                } else {
                    format!(", cfg {}", item.cfg)
                }
            ));
        }
        // An entry that covers nothing names an item that no longer
        // exists, or a prefix that never matched. Either way it is a
        // record of something that is not there, which is the failure
        // this tool exists to prevent, pointed at its own input.
        for entry in &entries {
            if covered_count(&covered, &entry.item) == 0 {
                failures.push(format!(
                    "{table}:{} covers nothing: {} matches no public item and no subtree",
                    entry.line, entry.item
                ));
            }
        }
        // A bound path that is no public item binds something that is not
        // there, or names an item by a path no caller can write.
        if let Bound::Paths(paths) = bound {
            let known: BTreeSet<&str> = items.iter().map(|i| i.path.as_str()).collect();
            for (path, names) in paths {
                if !known.contains(path.as_str()) {
                    failures.push(format!(
                        "{} bind(s) {path}, which is not a public item of the crate",
                        names.join(", ")
                    ));
                }
            }
        }
    }

    // The summary the release notes are built from, printed whether or
    // not the gate passes.
    if bound.is_some() {
        println!("census: what each entry covers");
        for entry in &entries {
            println!(
                "  {}: {} item(s)",
                entry.item,
                covered_count(&covered, &entry.item)
            );
        }
    }
    println!("census: entries by reason");
    for reason in REASONS {
        let count = entries.iter().filter(|e| e.reason == reason).count();
        println!("  {reason}: {count}");
    }
    let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
    for item in &items {
        *by_kind.entry(item.kind).or_insert(0) += 1;
    }
    println!("census: public items by kind");
    for (kind, count) in &by_kind {
        println!("  {kind}: {count}");
    }

    if failures.is_empty() {
        // Printing `census: PASS` here with no built list would be this
        // tool reporting success for the one question it exists to answer
        // and did not ask. Everything above still ran, so the counts are
        // real and worth printing; what is missing is the comparison
        // against what the binding actually binds, and a caller reading
        // an exit code cannot see the line that says so. Exit 2 for the
        // same reason `fail` uses it: the tool was not given what it
        // needs, which is not the same answer as a census gap.
        if bound.is_none() {
            eprintln!(
                "census: NOT CHECKED, no built list was given, so nothing above says whether \
                 the binding is complete"
            );
            std::process::exit(2);
        }
        println!("census: PASS");
        return;
    }
    eprintln!("census: FAIL, {} problem(s)", failures.len());
    for failure in &failures {
        eprintln!("  {failure}");
    }
    std::process::exit(1);
}

/// Whether a bound name covers an item path.
///
/// The descriptor carries PowerShell names and the crate carries Rust
/// paths, so the match is on the last segment. Loose on purpose: a
/// false match here hides a gap, so the census entry is the strict
/// record and this is only the shortcut that keeps the obvious cases
/// out of it.
fn binds(bound: &str, path: &str) -> bool {
    let tail = last_segment(path);
    let squashed: String = bound.chars().filter(|c| *c != '-' && *c != '.').collect();
    let pascal = to_pascal(tail);
    squashed.eq_ignore_ascii_case(&pascal) || squashed.ends_with(&pascal)
}

/// A path's last segment. A path with no separator is its own last
/// segment, which is the answer rather than a fallback for one.
fn last_segment(path: &str) -> &str {
    match path.rfind("::") {
        Some(at) => &path[at + 2..],
        None => path,
    }
}

/// A snake_case name as PascalCase, which is how the binding spells it.
fn to_pascal(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut upper = true;
    for c in name.chars() {
        if c == '_' {
            upper = true;
            continue;
        }
        if upper {
            out.extend(c.to_uppercase());
            upper = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// Parse one source file, stopping if it cannot be read or parsed.
fn parse(path: &Path) -> syn::File {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => fail(format!("could not read {}: {e}", path.display())),
    };
    match syn::parse_file(&text) {
        Ok(parsed) => parsed,
        Err(e) => fail(format!("could not parse {}: {e}", path.display())),
    }
}

/// Every module of the crate's tree that lives in a file of its own,
/// reached from the root through `mod` declarations, each with whether
/// it is reachable: it and every module above it declared `pub mod`.
///
/// A `pub fn` inside a private module is not public surface, and
/// listing it would make the census a list of work nobody can do; the
/// private modules are still walked, because a reachable module's
/// `pub use` can make their items public. Each module's file is read
/// once.
fn module_tree(src: &Path) -> BTreeMap<String, bool> {
    let mut out = BTreeMap::new();
    out.insert(String::new(), true);
    let mut frontier = vec![(String::new(), true)];
    while let Some((parent, reachable)) = frontier.pop() {
        for (child, public) in file_mods_of(src, &parent) {
            let path = if parent.is_empty() {
                child
            } else {
                format!("{parent}::{child}")
            };
            if !out.contains_key(&path) {
                let child_reachable = reachable && public;
                out.insert(path.clone(), child_reachable);
                frontier.push((path, child_reachable));
            }
        }
    }
    out
}

/// The `mod` names a module's own file declares that live in files of
/// their own, each with whether it is declared `pub`.
///
/// An inline `mod name { ... }` has no file and is not returned: its
/// items are collected by the recursion in `collect`, at the deeper
/// path, when the enclosing file is read. Returning it here would send
/// the walk looking for a file that was never meant to exist.
fn file_mods_of(src: &Path, module: &str) -> Vec<(String, bool)> {
    let file = module_file(src, module);
    parse(&file)
        .items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Mod(m) if m.content.is_none() => {
                Some((m.ident.to_string(), is_public(&m.vis)))
            }
            _ => None,
        })
        .collect()
}

/// Where a module's source lives, as either `a/b.rs` or `a/b/mod.rs`.
///
/// A declared module with neither file is a broken tree rather than an
/// empty module, so it stops here instead of contributing nothing.
fn module_file(src: &Path, module: &str) -> PathBuf {
    if module.is_empty() {
        let lib = src.join("lib.rs");
        if !lib.exists() {
            fail(format!("{} does not exist", lib.display()));
        }
        return lib;
    }
    let rel: PathBuf = module.split("::").collect();
    let flat = src.join(&rel).with_extension("rs");
    if flat.exists() {
        return flat;
    }
    let nested = src.join(&rel).join("mod.rs");
    if nested.exists() {
        return nested;
    }
    fail(format!(
        "module {module} is declared but neither {} nor {} exists",
        flat.display(),
        nested.display()
    ))
}

/// Walk the source tree, collecting the public items and `pub use`
/// leaves of every module in it. A file no `mod` declaration names is
/// not part of the crate; it is counted in `unnamed` and not read.
fn walk(
    src: &Path,
    dir: &Path,
    tree: &BTreeMap<String, bool>,
    found: &mut Collected,
    files: &mut usize,
    unnamed: &mut usize,
) {
    let listing = match std::fs::read_dir(dir) {
        Ok(listing) => listing,
        Err(e) => fail(format!("could not read {}: {e}", dir.display())),
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in listing {
        match entry {
            Ok(entry) => paths.push(entry.path()),
            Err(e) => fail(format!("could not read an entry of {}: {e}", dir.display())),
        }
    }
    paths.sort();
    for path in paths {
        if path.is_dir() {
            walk(src, &path, tree, found, files, unnamed);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let module = module_of(src, &path);
        let Some(&reachable) = tree.get(&module) else {
            *unnamed += 1;
            continue;
        };
        *files += 1;
        collect(&parse(&path).items, &module, String::new(), reachable, found);
    }
}

/// The module path a source file provides.
fn module_of(src: &Path, file: &Path) -> String {
    let rel = match file.strip_prefix(src) {
        Ok(rel) => rel,
        Err(e) => fail(format!(
            "{} is not under {}: {e}",
            file.display(),
            src.display()
        )),
    };
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let Some(last) = parts.pop() else {
        fail(format!("{} has no file name", file.display()))
    };
    let stem = last.trim_end_matches(".rs");
    if stem != "mod" && stem != "lib" {
        parts.push(stem.to_string());
    }
    parts.join("::")
}

/// The cfg attributes on an item, as one string.
fn cfg_of(attrs: &[syn::Attribute], where_: &str) -> String {
    let mut out = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("cfg") {
            continue;
        }
        match attr.meta.require_list() {
            Ok(list) => out.push(list.tokens.to_string()),
            Err(e) => fail(format!(
                "a cfg attribute in {where_} has no parenthesized list, so what gates the \
                 item cannot be read: {e}"
            )),
        }
    }
    out.join(" and ")
}

/// Whether an item is `pub` outright, as opposed to `pub(crate)` or
/// private. Only the first is surface a binding could expose.
fn is_public(vis: &syn::Visibility) -> bool {
    matches!(vis, syn::Visibility::Public(_))
}

/// Join an inherited cfg with an item's own, writing a condition the
/// inherited one already carries once.
fn join_cfg(outer: &str, own: String) -> String {
    if outer.is_empty() {
        return own;
    }
    if own.is_empty() || outer == own || outer.split(" and ").any(|part| part == own) {
        return outer.to_string();
    }
    format!("{outer} and {own}")
}

/// The path of item `name` in `module`.
fn item_path(module: &str, name: &str) -> String {
    if module.is_empty() {
        format!("crate::{name}")
    } else {
        format!("crate::{module}::{name}")
    }
}

/// A module as the messages name it.
fn module_label(module: &str) -> String {
    if module.is_empty() {
        "the crate root".to_string()
    } else {
        format!("module {module}")
    }
}

/// Collect the public items, `pub use` leaves and modules of one module's
/// item list, inline modules included at their deeper paths.
fn collect(
    items: &[syn::Item],
    module: &str,
    outer_cfg: String,
    reachable: bool,
    found: &mut Collected,
) {
    found.modules.insert(module.to_string(), reachable);
    let where_ = module_label(module);
    // The modules this list declares, so a `use` path's first segment
    // naming one of them can be told from another crate's name.
    let children: BTreeSet<String> = items
        .iter()
        .filter_map(|item| match item {
            syn::Item::Mod(m) => Some(m.ident.to_string()),
            _ => None,
        })
        .collect();
    let item = |path: String, kind: &'static str, attrs: &[syn::Attribute]| Item {
        path,
        module: module.to_string(),
        kind,
        cfg: join_cfg(&outer_cfg, cfg_of(attrs, &where_)),
        reachable,
    };
    for entry in items {
        match entry {
            syn::Item::Fn(f) if is_public(&f.vis) => {
                let found_item = item(item_path(module, &f.sig.ident.to_string()), "fn", &f.attrs);
                found.items.push(found_item);
            }
            syn::Item::Struct(s) if is_public(&s.vis) => {
                let found_item = item(item_path(module, &s.ident.to_string()), "struct", &s.attrs);
                found.items.push(found_item);
            }
            syn::Item::Enum(e) if is_public(&e.vis) => {
                let found_item = item(item_path(module, &e.ident.to_string()), "enum", &e.attrs);
                found.items.push(found_item);
            }
            syn::Item::Trait(t) if is_public(&t.vis) => {
                let found_item = item(item_path(module, &t.ident.to_string()), "trait", &t.attrs);
                found.items.push(found_item);
            }
            syn::Item::Const(c) if is_public(&c.vis) => {
                let found_item = item(item_path(module, &c.ident.to_string()), "const", &c.attrs);
                found.items.push(found_item);
            }
            syn::Item::Type(t) if is_public(&t.vis) => {
                let found_item = item(item_path(module, &t.ident.to_string()), "type", &t.attrs);
                found.items.push(found_item);
            }
            syn::Item::Static(s) if is_public(&s.vis) => {
                let found_item = item(item_path(module, &s.ident.to_string()), "static", &s.attrs);
                found.items.push(found_item);
            }
            // Inherent methods, which are most of the surface a script
            // reaches. Trait impls are skipped: a trait method is
            // bound through its trait, not once per implementation.
            syn::Item::Impl(i) if i.trait_.is_none() => {
                let owner = type_name(&i.self_ty, &where_);
                let impl_cfg = join_cfg(&outer_cfg, cfg_of(&i.attrs, &where_));
                let base = item_path(module, &owner);
                for sub in &i.items {
                    if let syn::ImplItem::Fn(f) = sub
                        && is_public(&f.vis)
                    {
                        found.items.push(Item {
                            path: format!("{base}::{}", f.sig.ident),
                            module: module.to_string(),
                            kind: "method",
                            cfg: join_cfg(&impl_cfg, cfg_of(&f.attrs, &where_)),
                            reachable,
                        });
                    }
                }
            }
            // An inline module inside a file, whose items belong to a
            // deeper path than the file's own. A private one is walked as
            // well, since a `pub use` can make its items public.
            syn::Item::Mod(m) => {
                if let Some((_brace, inner)) = &m.content {
                    let deeper = if module.is_empty() {
                        m.ident.to_string()
                    } else {
                        format!("{module}::{}", m.ident)
                    };
                    let cfg = join_cfg(&outer_cfg, cfg_of(&m.attrs, &where_));
                    collect(inner, &deeper, cfg, reachable && is_public(&m.vis), found);
                }
            }
            syn::Item::Use(u) if is_public(&u.vis) => {
                let cfg = join_cfg(&outer_cfg, cfg_of(&u.attrs, &where_));
                let mut leaves = Vec::new();
                use_leaves(&u.tree, &mut Vec::new(), &mut leaves);
                for (prefix, leaf) in leaves {
                    let (name, alias, shown) = match leaf {
                        Leaf::Name { name, alias } => {
                            let shown = format!("{}::{name}", prefix.join("::"));
                            (Some(name), alias, shown)
                        }
                        Leaf::Glob => (None, String::new(), format!("{}::*", prefix.join("::"))),
                    };
                    match resolve_module(module, &prefix, &children) {
                        Some(from) => found.uses.push(Reexport {
                            module: module.to_string(),
                            from,
                            name,
                            alias,
                            cfg: cfg.clone(),
                        }),
                        None => found.foreign.push(format!("{where_}: pub use {shown}")),
                    }
                }
            }
            _ => {}
        }
    }
}

/// A `use` tree's leaves, each with the path segments above it.
fn use_leaves(tree: &syn::UseTree, prefix: &mut Vec<String>, out: &mut Vec<(Vec<String>, Leaf)>) {
    match tree {
        syn::UseTree::Path(p) => {
            prefix.push(p.ident.to_string());
            use_leaves(&p.tree, prefix, out);
            prefix.pop();
        }
        syn::UseTree::Name(n) => out.push((
            prefix.clone(),
            Leaf::Name {
                name: n.ident.to_string(),
                alias: n.ident.to_string(),
            },
        )),
        syn::UseTree::Rename(r) => out.push((
            prefix.clone(),
            Leaf::Name {
                name: r.ident.to_string(),
                alias: r.rename.to_string(),
            },
        )),
        syn::UseTree::Glob(_star) => out.push((prefix.clone(), Leaf::Glob)),
        syn::UseTree::Group(g) => {
            for tree in &g.items {
                use_leaves(tree, prefix, out);
            }
        }
    }
}

/// A module path as its segments, the root as none.
fn segments(module: &str) -> Vec<String> {
    if module.is_empty() {
        Vec::new()
    } else {
        module.split("::").map(str::to_string).collect()
    }
}

/// The module a `use` path's segments name, read from the module the `use`
/// sits in: `crate`, `self` and `super` as Rust reads them, and a first
/// segment naming a module the same list declares. None for any other
/// first segment, which names another crate.
fn resolve_module(current: &str, prefix: &[String], children: &BTreeSet<String>) -> Option<String> {
    let (first, rest) = prefix.split_first()?;
    let mut base = match first.as_str() {
        "crate" => Vec::new(),
        "self" => segments(current),
        "super" => {
            let mut above = segments(current);
            above.pop()?;
            above
        }
        child if children.contains(child) => {
            let mut below = segments(current);
            below.push(child.to_string());
            below
        }
        _other_crate => return None,
    };
    for segment in rest {
        match segment.as_str() {
            "super" => {
                base.pop()?;
            }
            "self" => {}
            named => base.push(named.to_string()),
        }
    }
    Some(base.join("::"))
}

/// The items reachable only through a `pub use` in a reachable module out
/// of a private one, each at the re-export's path with a re-exported
/// type's methods beneath it, and the leaves that name nothing collected.
///
/// A chain is followed through private modules only. One that leads into
/// a reachable module names an item collected at that module's own path,
/// or a re-export that module makes itself, so it adds nothing here.
fn reexported_items(found: &Collected) -> (Vec<Item>, Vec<String>) {
    let mut out = Vec::new();
    let mut missing = found.foreign.clone();
    for r in &found.uses {
        if found.modules.get(&r.module).copied() != Some(true) {
            continue;
        }
        match &r.name {
            Some(name) => match resolve(found, &r.from, name, 0) {
                Resolved::Items(defs, cfg) => {
                    let path = item_path(&r.module, &r.alias);
                    let cfg = join_cfg(&r.cfg, cfg);
                    for def in defs {
                        out.extend(repath(found, def, &path, &cfg));
                    }
                }
                Resolved::Reachable => {}
                Resolved::Missing => missing.push(format!(
                    "{}: pub use of {}",
                    module_label(&r.module),
                    item_path(&r.from, name)
                )),
            },
            None => {
                if found.modules.get(&r.from).copied() == Some(false) {
                    glob(found, &r.from, &r.module, &r.cfg, 0, &mut out, &mut missing);
                }
            }
        }
    }
    (out, missing)
}

/// Every item a glob `pub use` of private module `from` brings into
/// `module`: what `from` defines, and what `from` re-exports itself.
fn glob(
    found: &Collected,
    from: &str,
    module: &str,
    cfg: &str,
    hops: usize,
    out: &mut Vec<Item>,
    missing: &mut Vec<String>,
) {
    if hops > MAX_HOPS {
        fail(format!(
            "a glob `pub use` chain through module {from} runs past {MAX_HOPS} hops"
        ));
    }
    for def in found
        .items
        .iter()
        .filter(|i| i.module == from && i.kind != "method")
    {
        let path = item_path(module, last_segment(&def.path));
        out.extend(repath(found, def, &path, cfg));
    }
    for inner in found.uses.iter().filter(|u| u.module == from) {
        let cfg = join_cfg(cfg, inner.cfg.clone());
        match &inner.name {
            Some(name) => match resolve(found, &inner.from, name, hops + 1) {
                Resolved::Items(defs, more) => {
                    let path = item_path(module, &inner.alias);
                    let cfg = join_cfg(&cfg, more);
                    for def in defs {
                        out.extend(repath(found, def, &path, &cfg));
                    }
                }
                Resolved::Reachable => {}
                Resolved::Missing => missing.push(format!(
                    "{}: pub use of {}",
                    module_label(from),
                    item_path(&inner.from, name)
                )),
            },
            None => {
                if found.modules.get(&inner.from).copied() == Some(false) {
                    glob(found, &inner.from, module, &cfg, hops + 1, out, missing);
                }
            }
        }
    }
}

/// What `name` names in module `from`, followed through the re-exports
/// of private modules only.
fn resolve<'a>(found: &'a Collected, from: &str, name: &str, hops: usize) -> Resolved<'a> {
    if hops > MAX_HOPS {
        fail(format!(
            "a `pub use` chain through {} runs past {MAX_HOPS} hops",
            item_path(from, name)
        ));
    }
    match found.modules.get(from).copied() {
        Some(true) => return Resolved::Reachable,
        Some(false) => {}
        None => return Resolved::Missing,
    }
    let path = item_path(from, name);
    let defs: Vec<&Item> = found
        .items
        .iter()
        .filter(|i| i.path == path && i.kind != "method")
        .collect();
    if !defs.is_empty() {
        return Resolved::Items(defs, String::new());
    }
    for r in found.uses.iter().filter(|r| r.module == from) {
        let next = match &r.name {
            Some(taken) if r.alias == name => resolve(found, &r.from, taken, hops + 1),
            Some(_other_name) => continue,
            None => resolve(found, &r.from, name, hops + 1),
        };
        match next {
            Resolved::Items(defs, cfg) => return Resolved::Items(defs, join_cfg(&r.cfg, cfg)),
            Resolved::Reachable => return Resolved::Reachable,
            Resolved::Missing => {
                if r.name.is_some() {
                    return Resolved::Missing;
                }
            }
        }
    }
    Resolved::Missing
}

/// `def` at `path` instead of its own, with every method defined under it
/// moved beneath the new path, all under `cfg` as well as their own.
fn repath(found: &Collected, def: &Item, path: &str, cfg: &str) -> Vec<Item> {
    let mut out = vec![Item {
        path: path.to_string(),
        module: def.module.clone(),
        kind: def.kind,
        cfg: join_cfg(cfg, def.cfg.clone()),
        reachable: true,
    }];
    let below = format!("{}::", def.path);
    for method in found
        .items
        .iter()
        .filter(|i| i.kind == "method" && i.path.starts_with(&below))
    {
        out.push(Item {
            path: format!("{path}::{}", &method.path[below.len()..]),
            module: method.module.clone(),
            kind: "method",
            cfg: join_cfg(cfg, method.cfg.clone()),
            reachable: true,
        });
    }
    out
}

/// The bare name of a type in an inherent impl header.
///
/// A self type this cannot name would give every method under it a
/// path no census entry could match, so it stops rather than inventing
/// one.
fn type_name(ty: &syn::Type, where_: &str) -> String {
    let syn::Type::Path(path) = ty else {
        fail(format!(
            "an inherent impl in {where_} is on a type this tool cannot name, so its methods \
             would be censused under a path nobody could write"
        ))
    };
    match path.path.segments.last() {
        Some(segment) => segment.ident.to_string(),
        None => fail(format!("an inherent impl in {where_} has an empty type path")),
    }
}

/// Read a census table.
///
/// Hand-parsed rather than through a toml crate, on the same reasoning
/// the crate's own target test uses: the shape is a repeated block of
/// `key = "value"` lines, and a dependency to read it would be carried
/// by everything that builds this tool.
fn read_census(path: &Path) -> (Vec<Entry>, Vec<String>) {
    let mut problems = Vec::new();
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // Absent is a state to report, not to treat as empty: an
            // empty census makes every unbound item a failure and
            // buries the real ones.
            problems.push(format!(
                "{} does not exist, so nothing is censused and every unbound public item \
                 below is reported",
                path.display()
            ));
            return (Vec::new(), problems);
        }
        Err(e) => fail(format!("could not read {}: {e}", path.display())),
    };
    let mut entries: Vec<Entry> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let number = index + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[entry]]" {
            entries.push(Entry {
                line: number,
                ..Entry::default()
            });
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            problems.push(format!(
                "{}:{number} is neither a comment, an [[entry]] header nor a key = \"value\" \
                 line: {line}",
                path.display()
            ));
            continue;
        };
        let value = value.trim().trim_matches('"').to_string();
        let Some(current) = entries.last_mut() else {
            problems.push(format!(
                "{}:{number} sets {} before any [[entry]] header",
                path.display(),
                key.trim()
            ));
            continue;
        };
        match key.trim() {
            "item" => current.item = value,
            "reason" => current.reason = value,
            "reaches" => current.reaches = value,
            "commit" => current.commit = value,
            "note" => {}
            other => problems.push(format!(
                "{}:{number} sets {other}, which is not one of item, reason, reaches, commit \
                 or note",
                path.display()
            )),
        }
    }
    for entry in &entries {
        if entry.item.is_empty() {
            problems.push(format!(
                "{}:{} is an entry with no item",
                path.display(),
                entry.line
            ));
        }
    }
    (entries, problems)
}

/// The names the built module exports.
///
/// The build writes a PowerShell module manifest, `Flynnel.psd1`,
/// whose CmdletsToExport and AliasesToExport carry every bound name.
/// Pass that file, or the format file beside it for the type names.
///
/// Every quoted string, in either quote style, because the question
/// asked of the file is only whether a name appears in it. A manifest
/// quotes its names with apostrophes and an XML format file with
/// double quotes, and reading only one style would find nothing in the
/// other and report a module that binds nothing.
///
/// A file carrying no names at all stops the run rather than reading
/// as an empty binding, which would make every public item look
/// uncensused at once and bury whatever the real gaps are.
fn read_descriptor(path: &Path) -> BTreeSet<String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => fail(format!(
            "could not read the module manifest {}: {e}",
            path.display()
        )),
    };
    let mut out = BTreeSet::new();
    let mut rest = text.as_str();
    while let Some(open) = rest.find(['"', '\'']) {
        let Some(quote) = rest[open..].chars().next() else { break };
        rest = &rest[open + 1..];
        let Some(close) = rest.find(quote) else { break };
        let name = &rest[..close];
        if !name.is_empty() {
            out.insert(name.to_string());
        }
        rest = &rest[close + 1..];
    }
    if out.is_empty() {
        fail(format!("{} carried no names", path.display()));
    }
    out
}

/// The python or c surface's bound paths, from the list the py gate writes
/// or capi's `binds` example prints: one `name<TAB>crate::path` line for
/// each item a name binds, read into each path with the names binding it.
///
/// A line of any other shape stops the run rather than being skipped, and
/// so does a list with no lines, which would read as a surface that binds
/// nothing.
fn read_binds(path: &Path) -> BTreeMap<String, Vec<String>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => fail(format!(
            "could not read the bound list {}: {e}",
            path.display()
        )),
    };
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((name, item)) = line.split_once('\t') else {
            fail(format!(
                "{}:{} is not a name<TAB>crate::path line: {line}",
                path.display(),
                index + 1
            ))
        };
        match out.get_mut(item) {
            Some(names) => names.push(name.to_string()),
            None => {
                out.insert(item.to_string(), vec![name.to_string()]);
            }
        }
    }
    if out.is_empty() {
        fail(format!("{} carried no bound paths", path.display()));
    }
    out
}

/// Whether a commit is already an ancestor of `HEAD`.
///
/// A pending-on-main entry whose commit has landed is a reminder that
/// has expired, and the whole point of the mechanism is that it cannot
/// be forgotten. A git that cannot be run at all stops the tool rather
/// than answering no, because answering no would retire every pending
/// entry's check silently.
fn is_ancestor(commit: &str) -> bool {
    match std::process::Command::new("git")
        .args(["merge-base", "--is-ancestor", commit, "HEAD"])
        .status()
    {
        Ok(status) => status.success(),
        Err(e) => fail(format!(
            "could not run git to ask whether {commit} is an ancestor of HEAD: {e}. Without \
             it a pending-on-main entry cannot be checked, and passing it unchecked is what \
             this entry exists to prevent."
        )),
    }
}
