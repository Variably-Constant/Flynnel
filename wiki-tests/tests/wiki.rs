//! Every program Flynnel's wiki shows, run as a reader would run it, and
//! every other block it shows checked for what it is.
//!
//! A block in Rust, Python, PowerShell or C that names a file
//! (```` ```rust {filename="src/main.rs"} ````) is a program. This test
//! runs the Rust and C ones, each as a process of its own: a page's
//! programs for one surface run in page order from one fresh folder, which
//! their temporary directory is pointed at as well, with a calibration
//! table of their own in a folder under it and none of the test's
//! `FLYNNEL_` variables, each to its end before
//! the next starts unless it is marked `alongside="true"`, and none for
//! longer than [`DEADLINE`]. A program marked for one operating system
//! (`os="linux"`) runs there only. A program passes when it exits
//! successfully and prints what the Output block after it shows. The
//! Python and PowerShell programs run in the Python package's and the
//! PowerShell module's own suites. A Rust block marked `library="true"`
//! has no `main` and is only compiled.
//!
//! Every other block is an Output block; a Rust listing
//! (`listing="true"`), on a reference page only, every line of which is a
//! line of the source; a command, in a `sh`, `bash`, `console` or `toml`
//! block or a `powershell` block of `PS> ` lines, whose Flynnel package
//! names and versions must be this tree's; or a block in some other
//! language, which is shown only. A Rust, Python, PowerShell or C block
//! that is none of these fails, and so does a fence that names no
//! language, except on a page in [`UNCONVERTED`].
//!
//! Each binding's reference page gives a row to every name the binding
//! exports, and to nothing else: a row is a line of a table whose first
//! column is headed `Python name`, `Entry` or `Command`, with the name as
//! code in its first cell. A Python name's row shows the crate items it
//! binds in its second cell, and a command's row its alias. The PowerShell
//! page names every class the module declares on an `Objects:` line and
//! every enumeration on an `Enumerations:` line, and nothing else there.
//! The names come from `py/src/binds.rs`, the C library's binds tables,
//! and the `#[cmdlet]`, `#[psclass]` and `#[psenum]` attributes under
//! `pwrs/src`.
//!
//! `FLYNNEL_WIKI_PAGE=<text>` limits a run to the pages whose path
//! contains the text.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use flynnel_wiki_tests::page::{self, Block, Program, Surface};

/// How long one program may run.
const DEADLINE: Duration = Duration::from_secs(60);

/// The environment variable that makes this binary play one program, named
/// as `<page>:<line>`.
const PLAY: &str = "FLYNNEL_WIKI_PROGRAM";

/// Pages whose blocks are not yet written to these conventions. A block on
/// one of them that is none of the kinds above is counted rather than
/// failed. The list only shrinks: a page on it with no such block fails
/// until it is taken off.
const UNCONVERTED: &[&str] = &[];

fn main() -> ExitCode {
    if let Some(which) = std::env::var_os(PLAY) {
        return play(&which.to_string_lossy());
    }
    let filter = match std::env::var("FLYNNEL_WIKI_PAGE") {
        Ok(filter) => Some(filter),
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => {
            eprintln!("FLYNNEL_WIKI_PAGE: {e}");
            return ExitCode::FAILURE;
        }
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    match check(&root, filter.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failures) => {
            eprintln!("\n{} failure(s):\n", failures.len());
            for failure in &failures {
                eprintln!("{failure}\n");
            }
            ExitCode::FAILURE
        }
    }
}

/// Run the program at `which` in this process, as the child a run starts.
fn play(which: &str) -> ExitCode {
    let Some((page, line)) = which.rsplit_once(':') else {
        eprintln!("{PLAY}={which} is not <page>:<line>");
        return ExitCode::FAILURE;
    };
    let line: usize = match line.parse() {
        Ok(line) => line,
        Err(e) => {
            eprintln!("{PLAY}={which}: the line is not a number: {e}");
            return ExitCode::FAILURE;
        }
    };
    match flynnel_wiki_tests::run(page, line) {
        Some(code) => code,
        None => {
            eprintln!("this build has no program at {which}");
            ExitCode::FAILURE
        }
    }
}

/// What a block is, by the conventions in this file's header.
#[derive(Debug, PartialEq, Eq)]
enum Kind {
    Program,
    Library,
    Output,
    Listing,
    Command,
    Shown,
    Unconverted,
}

fn kind_of(rel: &str, block: &Block) -> Kind {
    if block.is_output() {
        return Kind::Output;
    }
    if block.is_library() {
        return Kind::Library;
    }
    match block.lang.as_str() {
        "" => Kind::Unconverted,
        "sh" | "bash" | "console" | "toml" => Kind::Command,
        lang if Surface::of_lang(lang).is_some() => {
            if block.attr("filename").is_some() {
                Kind::Program
            } else if lang == "rust" && block.attr("listing") == Some("true") && rel.starts_with("docs/reference/") {
                Kind::Listing
            } else if lang == "powershell" && first_line(&block.body).is_some_and(|l| l.starts_with("PS> ")) {
                Kind::Command
            } else {
                Kind::Unconverted
            }
        }
        _other => Kind::Shown,
    }
}

fn first_line(body: &str) -> Option<&str> {
    body.lines().find(|l| !l.trim().is_empty())
}

/// Read every page, check every block, run every Rust and C program, and
/// print what was done; the failures, when there are any.
fn check(root: &Path, filter: Option<&str>) -> Result<(), Vec<String>> {
    let content = root.join("wiki").join("content");
    let mut failures = Vec::new();
    let pages = page::pages(&content).map_err(|e| vec![e])?;
    let tree = Tree::read(root).map_err(|e| vec![e])?;
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut unconverted_blocks = 0usize;
    let mut programs: Vec<Program> = Vec::new();
    let mut listings = 0usize;
    let mut claims = 0usize;
    let mut seen = 0usize;
    for (rel, path) in &pages {
        if filter.is_some_and(|f| !rel.contains(f)) {
            continue;
        }
        seen += 1;
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) => {
                failures.push(format!("{rel}: {e}"));
                continue;
            }
        };
        let blocks = match page::blocks(&text) {
            Ok(blocks) => blocks,
            Err(e) => {
                failures.push(format!("{rel}: {e}"));
                continue;
            }
        };
        match page::programs(rel, &blocks) {
            Ok(found) => programs.extend(found),
            Err(e) => failures.push(e),
        }
        let listed = UNCONVERTED.contains(&rel.as_str());
        let mut unwritten = 0usize;
        for block in &blocks {
            let kind = kind_of(rel, block);
            *kinds.entry(format!("{kind:?}")).or_default() += 1;
            match kind {
                Kind::Unconverted if listed => unwritten += 1,
                Kind::Unconverted => failures.push(format!(
                    "{rel}:{}: a `{}` block that is not a program, a listing or a command{}",
                    block.line,
                    block.lang,
                    if block.lang == "rust" && block.attr("listing").is_some() {
                        " (a listing belongs on a reference page)"
                    } else {
                        ""
                    }
                )),
                Kind::Listing => {
                    listings += 1;
                    failures.extend(tree.check_listing(rel, block));
                }
                Kind::Command => {
                    let (count, bad) = tree.check_command(rel, block);
                    claims += count;
                    failures.extend(bad);
                }
                Kind::Program | Kind::Library | Kind::Output | Kind::Shown => {}
            }
        }
        if listed && unwritten == 0 {
            failures.push(format!("{rel}: every block is written to the conventions; take it off UNCONVERTED"));
        }
        unconverted_blocks += unwritten;
    }
    for listed in UNCONVERTED {
        if !pages.iter().any(|(rel, _)| rel == listed) {
            failures.push(format!("{listed}: on UNCONVERTED, and no such page"));
        }
    }
    let mut rows = 0usize;
    let mut listed = 0usize;
    match references(root) {
        Ok(references) => {
            for reference in &references {
                if filter.is_some_and(|f| !reference.page.contains(f)) {
                    continue;
                }
                let (row_count, listed_count, bad) = check_rows(&content, reference);
                rows += row_count;
                listed += listed_count;
                failures.extend(bad);
            }
        }
        Err(e) => failures.push(e),
    }
    let scope = match filter {
        Some(f) => format!(" whose path contains {f:?}"),
        None => String::new(),
    };
    println!(
        "{seen} pages{scope}; blocks by kind: {}",
        kinds.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
    );
    println!(
        "{} pages not yet converted, with {unconverted_blocks} blocks; {listings} listings checked; \
         {claims} package names and versions checked; {rows} reference page rows and {listed} listed type \
         names checked",
        UNCONVERTED.len()
    );
    failures.extend(run_programs(&programs));
    if failures.is_empty() { Ok(()) } else { Err(failures) }
}

/// One program's process, started.
struct Started {
    child: Child,
    began: Instant,
    stdout: JoinHandle<Result<Vec<u8>, String>>,
    stderr: JoinHandle<Result<Vec<u8>, String>>,
}

/// Run every Rust and C program, a page's programs for one surface in page
/// order from a folder of their own, and return what failed.
fn run_programs(programs: &[Program]) -> Vec<String> {
    let mut failures = Vec::new();
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return vec![format!("this test binary's own path: {e}")],
    };
    let base = std::env::temp_dir().join(format!("flynnel-wiki-{}", std::process::id()));
    let mut groups: Vec<((String, Surface), Vec<&Program>)> = Vec::new();
    for program in programs.iter().filter(|p| matches!(p.surface, Surface::Rust | Surface::C)) {
        let key = (program.page.clone(), program.surface);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, list)) => list.push(program),
            None => groups.push((key, vec![program])),
        }
    }
    let mut ran = 0usize;
    let mut passed = 0usize;
    let mut other_os: BTreeMap<String, usize> = BTreeMap::new();
    for (n, ((page, surface), list)) in groups.iter().enumerate() {
        let dir = base.join(format!("{n:03}-{}", surface.tab_name()));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            failures.push(format!("{page}: the folder {}: {e}", dir.display()));
            continue;
        }
        let mut alongside: Vec<(&Program, Started)> = Vec::new();
        for program in list {
            if let Some(os) = &program.os
                && os != std::env::consts::OS
            {
                *other_os.entry(os.clone()).or_default() += 1;
                continue;
            }
            ran += 1;
            let started = match start(&exe, program, &dir) {
                Ok(started) => started,
                Err(e) => {
                    failures.push(format!("{}:{}: {e}", program.page, program.line));
                    continue;
                }
            };
            if program.alongside {
                alongside.push((program, started));
                continue;
            }
            match judge(program, started) {
                Ok(()) => passed += 1,
                Err(e) => failures.push(e),
            }
        }
        for (program, started) in alongside {
            match judge(program, started) {
                Ok(()) => passed += 1,
                Err(e) => failures.push(e),
            }
        }
    }
    if base.exists()
        && let Err(e) = std::fs::remove_dir_all(&base)
    {
        failures.push(format!("the programs' folders under {} were not removed: {e}", base.display()));
    }
    let skipped: usize = other_os.values().sum();
    let by_os = if other_os.is_empty() {
        String::new()
    } else {
        format!(" ({})", other_os.iter().map(|(os, n)| format!("{os} {n}")).collect::<Vec<_>>().join(", "))
    };
    println!(
        "ran {ran} Rust and C programs: {passed} passed, {} failed; {skipped} for another operating system{by_os}",
        ran - passed
    );
    failures
}

/// Start `program` as a process of its own, in `dir`, with its temporary
/// directory pointed at `dir`, its calibration table in a folder under it,
/// so no program reads what another process on this host measured, and
/// none of the `FLYNNEL_` variables this process has.
fn start(exe: &Path, program: &Program, dir: &Path) -> Result<Started, String> {
    let mut command = Command::new(exe);
    for (name, _value) in std::env::vars_os() {
        if name.to_string_lossy().to_ascii_uppercase().starts_with("FLYNNEL_") {
            command.env_remove(name);
        }
    }
    command
        .env(PLAY, format!("{}:{}", program.page, program.line))
        .env("TEMP", dir)
        .env("TMP", dir)
        .env("TMPDIR", dir)
        .env("FLYNNEL_CALIBRATION_DIR", dir.join("calibration"))
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if cfg!(unix) {
        command.env("XDG_RUNTIME_DIR", dir);
    }
    let mut child = command.spawn().map_err(|e| format!("starting the program: {e}"))?;
    let stdout = drain(child.stdout.take().ok_or("the program's standard output is not piped")?);
    let stderr = drain(child.stderr.take().ok_or("the program's standard error is not piped")?);
    Ok(Started { child, began: Instant::now(), stdout, stderr })
}

/// Everything `from` yields, read on a thread of its own so a program that
/// prints more than a pipe can buffer is never stopped by a full pipe.
fn drain(mut from: impl Read + Send + 'static) -> JoinHandle<Result<Vec<u8>, String>> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        from.read_to_end(&mut bytes).map_err(|e| format!("reading the program's output: {e}"))?;
        Ok(bytes)
    })
}

/// Wait for `started` to end, stopping it at the deadline, and compare
/// what it did with what its page shows.
fn judge(program: &Program, mut started: Started) -> Result<(), String> {
    let at = format!("{}:{} ({})", program.page, program.line, program.filename);
    let status = loop {
        match started.child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.began.elapsed() >= DEADLINE => {
                started.child.kill().map_err(|e| format!("{at}: stopping it at the deadline: {e}"))?;
                started.child.wait().map_err(|e| format!("{at}: waiting for it after stopping it: {e}"))?;
                break None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(format!("{at}: waiting for it: {e}")),
        }
    };
    let stdout = joined(started.stdout, &at)?;
    let stderr = joined(started.stderr, &at)?;
    let printed = page::normalized(&String::from_utf8_lossy(&stdout));
    let report = |why: String| {
        format!(
            "{at}: {why}\n--- printed\n{printed}\n--- standard error\n{}",
            String::from_utf8_lossy(&stderr).trim_end()
        )
    };
    let Some(status) = status else {
        return Err(report(format!("still running after {} s, so stopped", DEADLINE.as_secs())));
    };
    if !status.success() {
        return Err(report(format!("exited with {status}")));
    }
    if let Some((line, shown)) = &program.output {
        let shown = page::normalized(shown);
        if printed != shown {
            return Err(report(format!("printed other than the Output block at line {line} shows:\n--- shown\n{shown}")));
        }
    }
    Ok(())
}

fn joined(handle: JoinHandle<Result<Vec<u8>, String>>, at: &str) -> Result<Vec<u8>, String> {
    match handle.join() {
        Ok(bytes) => bytes.map_err(|e| format!("{at}: {e}")),
        Err(payload) => {
            let why = match (payload.downcast_ref::<&str>(), payload.downcast_ref::<String>()) {
                (Some(s), _) => (*s).to_string(),
                (None, Some(s)) => s.clone(),
                (None, None) => "a panic with no message".to_string(),
            };
            Err(format!("{at}: the thread reading its output panicked: {why}"))
        }
    }
}

/// What the commands and listings are compared with: the crate's name and
/// version, the Python package's and the PowerShell module's names, the
/// cargo-pwrs release the module is built by, and every line of the
/// source of the crate and its three bindings.
struct Tree {
    name: String,
    version: String,
    python: String,
    module: String,
    cargo_pwrs: String,
    source_lines: HashSet<String>,
}

impl Tree {
    fn read(root: &Path) -> Result<Tree, String> {
        let manifest = read(&root.join("Cargo.toml"))?;
        let name =
            value_in_section(&manifest, "[package]", "name").ok_or("the root manifest names no [package] name")?;
        let version =
            value_in_section(&manifest, "[package]", "version").ok_or("the root manifest names no [package] version")?;
        let mut source_lines = HashSet::new();
        for src in [root.join("src"), root.join("capi").join("src"), root.join("py").join("src"), root.join("pwrs").join("src")]
        {
            for file in rust_files(&src)? {
                for line in read(&file)?.lines() {
                    source_lines.insert(collapsed(line));
                }
            }
        }
        let pyproject = read(&root.join("py").join("pyproject.toml"))?;
        let python = value_in_section(&pyproject, "[project]", "name").ok_or("py/pyproject.toml names no project")?;
        let pwrs_lib = read(&root.join("pwrs").join("src").join("lib.rs"))?;
        let module = pwrs_lib
            .split_once("export_module!")
            .and_then(|(_, rest)| rest.split_once("name: \""))
            .and_then(|(_, rest)| rest.split_once('"'))
            .map(|(name, _)| name.to_string())
            .ok_or("pwrs/src/lib.rs's export_module! names no module")?;
        let pwrs_toml = read(&root.join("pwrs").join("Cargo.toml"))?;
        let cargo_pwrs = pwrs_toml
            .lines()
            .find(|l| l.contains("package = \"PoWerRuSt\""))
            .and_then(|l| l.split_once("version = \""))
            .and_then(|(_, rest)| rest.split_once('"'))
            .map(|(v, _)| v.trim_start_matches(['=', '^', '~']).to_string())
            .ok_or("pwrs/Cargo.toml names no PoWerRuSt version")?;
        Ok(Tree { name, version, python, module, cargo_pwrs, source_lines })
    }

    /// Every line of a listing that is in no source file.
    fn check_listing(&self, rel: &str, block: &Block) -> Vec<String> {
        let mut bad = Vec::new();
        for (k, line) in block.body.lines().enumerate() {
            let line = collapsed(line);
            if matches!(line.as_str(), "" | "{" | "}" | "};" | "...") {
                continue;
            }
            if !self.source_lines.contains(&line) {
                bad.push(format!("{rel}:{}: a listing line no source file contains: {line}", block.line + 1 + k));
            }
        }
        bad
    }

    /// How many Flynnel package names and versions a command block states,
    /// and each one that is not this tree's.
    fn check_command(&self, rel: &str, block: &Block) -> (usize, Vec<String>) {
        let mut count = 0usize;
        let mut bad = Vec::new();
        for (k, raw) in block.body.lines().enumerate() {
            let at = format!("{rel}:{}", block.line + 1 + k);
            let line = raw.trim().trim_start_matches("PS> ").trim_start_matches("$ ");
            let words: Vec<&str> = line.split_whitespace().collect();
            if block.lang == "toml" {
                if let Some((name, rest)) = line.split_once('=')
                    && name.trim().starts_with("flynnel")
                {
                    count += 1;
                    let name = name.trim();
                    if name != self.name {
                        bad.push(format!("{at}: `{name}` is not the published crate, {}", self.name));
                    }
                    match requirement(rest) {
                        Some(req) if self.allows(&req) => {}
                        Some(req) => bad.push(format!("{at}: `{name}` at {req:?}, which {} does not meet", self.version)),
                        None => bad.push(format!("{at}: `{name}` with no version")),
                    }
                }
                continue;
            }
            if words.len() >= 2 && words[0] == "cargo" && words[1] == "add" {
                for word in words[2..].iter().filter(|w| w.starts_with("flynnel")) {
                    count += 1;
                    let (name, version) = match word.split_once('@') {
                        Some((name, version)) => (name, Some(version)),
                        None => (*word, None),
                    };
                    if name != self.name {
                        bad.push(format!("{at}: `{name}` is not the published crate, {}", self.name));
                    }
                    if let Some(version) = version
                        && !self.allows(version)
                    {
                        bad.push(format!("{at}: `{name}@{version}`, which {} does not meet", self.version));
                    }
                }
            }
            if let Some(pip) = words.iter().position(|w| *w == "pip")
                && words.get(pip + 1) == Some(&"install")
            {
                for word in words[pip + 2..].iter().filter(|w| w.starts_with("flynnel")) {
                    count += 1;
                    let (spec, version) = match word.split_once("==") {
                        Some((spec, version)) => (spec, Some(version)),
                        None => (*word, None),
                    };
                    let name = match spec.split_once('[') {
                        Some((name, _extras)) => name,
                        None => spec,
                    };
                    if name != self.python {
                        bad.push(format!("{at}: `{name}` is not the Python package, {}", self.python));
                    }
                    if let Some(version) = version
                        && version != self.version
                    {
                        bad.push(format!("{at}: `{name}=={version}` where this tree is {}", self.version));
                    }
                }
            }
            let gallery = ["Install-Module", "Install-PSResource", "Save-PSResource", "Update-Module", "Find-Module"];
            if words.first().is_some_and(|w| gallery.contains(w)) {
                for (i, word) in words.iter().enumerate().skip(1) {
                    let value = match words.get(i + 1) {
                        Some(value) => *value,
                        None => "",
                    };
                    let named = if word.eq_ignore_ascii_case("-Name") {
                        Some(value)
                    } else if i == 1 && !word.starts_with('-') {
                        Some(*word)
                    } else {
                        None
                    };
                    if let Some(name) = named {
                        count += 1;
                        if name != self.module {
                            bad.push(format!("{at}: `{name}` is not the module, {}", self.module));
                        }
                    }
                    if ["-RequiredVersion", "-Version", "-MinimumVersion"].iter().any(|f| word.eq_ignore_ascii_case(f)) {
                        count += 1;
                        if value != self.version {
                            bad.push(format!("{at}: version `{value}` where this tree is {}", self.version));
                        }
                    }
                }
            }
            if words.len() >= 3 && words[0] == "cargo" && words[1] == "install" && words[2] == "cargo-pwrs" {
                count += 1;
                match words.iter().position(|w| *w == "--version").and_then(|i| words.get(i + 1)) {
                    Some(v) if *v == self.cargo_pwrs => {}
                    Some(v) => bad.push(format!("{at}: cargo-pwrs {v} where the module pins {}", self.cargo_pwrs)),
                    None => bad.push(format!("{at}: cargo-pwrs with no --version, where the module pins {}", self.cargo_pwrs)),
                }
            }
        }
        (count, bad)
    }

    /// Whether a version requirement written `0.7`, `0.7.1`, `=0.7.1` or
    /// `^0.7` accepts this tree's version.
    fn allows(&self, req: &str) -> bool {
        let req = req.trim_start_matches(['=', '^', '~']);
        let mut have = self.version.split('.');
        req.split('.').all(|part| have.next() == Some(part))
    }
}

/// A dependency line's version: `"0.7"` or `{ version = "0.7", ... }`.
fn requirement(rest: &str) -> Option<String> {
    let rest = rest.trim();
    let quoted = if let Some(inner) = rest.strip_prefix('{') {
        inner.split_once("version")?.1.split_once('=')?.1.trim_start()
    } else {
        rest
    };
    let quoted = quoted.strip_prefix('"')?;
    Some(quoted.split_once('"')?.0.to_string())
}

/// The value of `key = "..."` in the `section` of a TOML file.
fn value_in_section(text: &str, section: &str, key: &str) -> Option<String> {
    let mut inside = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == section;
            continue;
        }
        if inside
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            return Some(v.trim().trim_matches('"').to_string());
        }
    }
    None
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}

/// Every `.rs` file under `dir`.
fn rust_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("an entry under {}: {e}", dir.display()))?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                found.push(path);
            }
        }
    }
    Ok(found)
}

/// `line` with its runs of whitespace made one space and its ends trimmed.
fn collapsed(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A binding's reference page and what the binding exports.
struct Reference {
    /// The page, under the content folder.
    page: &'static str,
    /// The binding as a failure names it.
    binding: &'static str,
    /// The heading of the first column of the tables that list the names.
    column: &'static str,
    /// Every name the binding exports.
    names: Vec<String>,
    /// The second cell of a name's row, for each name whose second cell
    /// the binding determines.
    beside: BTreeMap<String, String>,
    /// The names the page lists on labelled lines.
    lists: Vec<Listed>,
}

/// One kind of name a page lists on lines that start with a label rather
/// than in rows.
struct Listed {
    /// The labels such a line starts with.
    labels: [&'static str; 2],
    /// The line as a failure names it.
    line: &'static str,
    /// The kind, with its article, as a failure names it.
    kind: &'static str,
    /// Every name of the kind the binding declares.
    names: Vec<String>,
}

/// What the PowerShell module declares: each command as `<verb>-<noun>`
/// with its aliases as its row shows them, and the names of its classes
/// and enumerations.
struct Module {
    commands: Vec<(String, String)>,
    classes: Vec<String>,
    enums: Vec<String>,
}

/// The Python package's, the C library's and the PowerShell module's
/// reference pages, each with the names its binding exports.
fn references(root: &Path) -> Result<Vec<Reference>, String> {
    let python = python_binds(&read(&root.join("py").join("src").join("binds.rs"))?)?;
    let c = flynnel_capi::binds::BINDS
        .iter()
        .map(|(name, _)| (*name).to_string())
        .chain(flynnel_capi::binds::BOUNDARY.iter().map(|name| (*name).to_string()))
        .collect();
    let module = module_names(&root.join("pwrs").join("src"))?;
    Ok(vec![
        Reference {
            page: "docs/reference/Python-Package-Reference.md",
            binding: "the Python package",
            column: "Python name",
            names: python.iter().map(|(name, _)| name.clone()).collect(),
            beside: python
                .into_iter()
                .map(|(name, paths)| {
                    let cell = paths
                        .iter()
                        .map(|path| format!("`{}`", path.replacen("crate::", "flynnel::", 1)))
                        .collect::<Vec<_>>()
                        .join("<br>");
                    (name, cell)
                })
                .collect(),
            lists: Vec::new(),
        },
        Reference {
            page: "docs/reference/C-Library-Reference.md",
            binding: "the C library",
            column: "Entry",
            names: c,
            beside: BTreeMap::new(),
            lists: Vec::new(),
        },
        Reference {
            page: "docs/reference/PowerShell-Module-Reference.md",
            binding: "the PowerShell module",
            column: "Command",
            names: module.commands.iter().map(|(name, _)| name.clone()).collect(),
            beside: module.commands.into_iter().collect(),
            lists: vec![
                Listed {
                    labels: ["Objects: ", "Object: "],
                    line: "Objects",
                    kind: "an object type",
                    names: module.classes,
                },
                Listed {
                    labels: ["Enumerations: ", "Enumeration: "],
                    line: "Enumerations",
                    kind: "an enumeration",
                    names: module.enums,
                },
            ],
        },
    ])
}

/// How many rows the page's tables headed `reference.column` have and how
/// many names its labelled lines list, with each disagreement with the
/// binding: a name no row gives, a row naming nothing the binding exports,
/// a name a second row gives, a second cell other than the one the binding
/// determines, and a labelled line missing a name, or naming one of
/// another kind or one the binding does not declare. A row names what its
/// first cell shows as code.
fn check_rows(content: &Path, reference: &Reference) -> (usize, usize, Vec<String>) {
    let Reference { page, binding, column, names, beside, lists } = reference;
    let text = match read(&content.join(page)) {
        Ok(text) => text,
        Err(e) => return (0, 0, vec![e]),
    };
    let mut rows: Vec<(&str, &str)> = Vec::new();
    let mut listed: Vec<Vec<&str>> = vec![Vec::new(); lists.len()];
    let mut listing: Option<bool> = None;
    for line in text.lines() {
        if let Some(k) = lists.iter().position(|list| list.labels.iter().any(|label| line.starts_with(*label))) {
            listed[k].extend(line.split('`').skip(1).step_by(2));
        }
        let Some(cells) = line.strip_prefix('|') else {
            listing = None;
            continue;
        };
        let (first, rest) = match cells.split_once('|') {
            Some((first, rest)) => (first.trim(), rest),
            None => (cells.trim(), ""),
        };
        match listing {
            None => listing = Some(first == *column),
            Some(true) => {
                if let Some(name) = first.strip_prefix('`').and_then(|f| f.strip_suffix('`')) {
                    let second = match rest.split_once('|') {
                        Some((second, _)) => second.trim(),
                        None => rest.trim(),
                    };
                    rows.push((name, second));
                }
            }
            Some(false) => {}
        }
    }
    let mut bad = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (name, second) in &rows {
        if !seen.insert(*name) {
            bad.push(format!("{page}: a second row names `{name}`"));
        }
        if !names.iter().any(|n| n.as_str() == *name) {
            bad.push(format!("{page}: a row names `{name}`, which {binding} does not export"));
        } else if let Some(want) = beside.get(*name)
            && want.as_str() != *second
        {
            bad.push(format!("{page}: the row for `{name}` shows {second} where {binding} gives {want}"));
        }
    }
    for name in names {
        if !seen.contains(name.as_str()) {
            bad.push(format!("{page}: no row names `{name}`, which {binding} exports"));
        }
    }
    for (list, found) in lists.iter().zip(&listed) {
        for name in &list.names {
            if !found.contains(&name.as_str()) {
                bad.push(format!("{page}: no {} line names `{name}`, {} {binding} declares", list.line, list.kind));
            }
        }
        for name in found {
            if list.names.iter().any(|n| n.as_str() == *name) {
                continue;
            }
            match lists.iter().find(|other| other.names.iter().any(|n| n.as_str() == *name)) {
                Some(other) => bad.push(format!("{page}: an {} line names `{name}`, {}", list.line, other.kind)),
                None => bad.push(format!("{page}: an {} line names `{name}`, which {binding} does not declare", list.line)),
            }
        }
    }
    (rows.len(), listed.iter().map(Vec::len).sum(), bad)
}

/// Each entry of `py/src/binds.rs`'s `BINDS` table: the name, the first
/// string of the entry, and the crate paths in its list.
fn python_binds(binds: &str) -> Result<Vec<(String, Vec<String>)>, String> {
    let table = binds
        .split_once("pub const BINDS")
        .and_then(|(_, rest)| rest.split_once("\n];"))
        .map(|(table, _)| table)
        .ok_or("py/src/binds.rs has no BINDS table")?;
    let mut entries = Vec::new();
    let mut rest = table;
    while let Some((_, after)) = rest.split_once('(') {
        rest = after.trim_start();
        let Some(quoted) = rest.strip_prefix('"') else {
            continue;
        };
        let (name, tail) = quoted.split_once('"').ok_or("py/src/binds.rs's BINDS table has an unclosed string")?;
        let (list, tail) = tail
            .split_once('[')
            .and_then(|(_, after)| after.split_once(']'))
            .ok_or_else(|| format!("py/src/binds.rs's BINDS entry {name} has no list of crate paths"))?;
        let paths: Vec<String> = list.split('"').skip(1).step_by(2).map(str::to_string).collect();
        if paths.is_empty() {
            return Err(format!("py/src/binds.rs's BINDS entry {name} binds no crate path"));
        }
        entries.push((name.to_string(), paths));
        rest = tail;
    }
    if entries.is_empty() {
        return Err("py/src/binds.rs's BINDS table names nothing".to_string());
    }
    Ok(entries)
}

/// What the `#[cmdlet]`, `#[psclass]` and `#[psenum]` attributes under
/// `src` declare.
fn module_names(src: &Path) -> Result<Module, String> {
    let mut module = Module { commands: Vec::new(), classes: Vec::new(), enums: Vec::new() };
    for file in rust_files(src)? {
        let text = read(&file)?;
        let at = file.display();
        let named = |args: &str, key: &str, attr: &str| match attr_strings(args, key).as_deref() {
            Some([value]) => Ok((*value).to_string()),
            Some(_) | None => Err(format!("{at}: a #[{attr}] attribute without one {key}")),
        };
        for args in attribute_args(&text, "cmdlet").map_err(|e| format!("{at}: {e}"))? {
            let name = format!("{}-{}", named(args, "verb", "cmdlet")?, named(args, "noun", "cmdlet")?);
            let aliases = match attr_strings(args, "alias") {
                Some(aliases) if !aliases.is_empty() => {
                    aliases.iter().map(|alias| format!("`{alias}`")).collect::<Vec<_>>().join(", ")
                }
                Some(_) | None => return Err(format!("{at}: the #[cmdlet] attribute of {name} names no alias")),
            };
            module.commands.push((name, aliases));
        }
        for args in attribute_args(&text, "psclass").map_err(|e| format!("{at}: {e}"))? {
            module.classes.push(named(args, "name", "psclass")?);
        }
        for args in attribute_args(&text, "psenum").map_err(|e| format!("{at}: {e}"))? {
            module.enums.push(named(args, "name", "psenum")?);
        }
    }
    if module.commands.is_empty() {
        return Err(format!("no #[cmdlet] attribute under {}", src.display()));
    }
    Ok(module)
}

/// The arguments of every `#[<attr>(...)]` attribute in `text`.
fn attribute_args<'a>(text: &'a str, attr: &str) -> Result<Vec<&'a str>, String> {
    let open = format!("#[{attr}(");
    let mut found = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(open.as_str()) {
        let (args, tail) = after.split_once(")]").ok_or_else(|| format!("a #[{attr}] attribute with no end"))?;
        found.push(args);
        rest = tail;
    }
    Ok(found)
}

/// The strings `key = "..."` or `key = ["...", ...]` sets among an
/// attribute's arguments.
fn attr_strings<'a>(args: &'a str, key: &str) -> Option<Vec<&'a str>> {
    attr_args(args).into_iter().find_map(|arg| {
        let (k, v) = arg.split_once('=')?;
        let v = v.trim();
        if k.trim() == key && (v.starts_with('"') || v.starts_with('[')) {
            Some(v.split('"').skip(1).step_by(2).collect())
        } else {
            None
        }
    })
}

/// An attribute's arguments, split at each comma outside a string and
/// outside brackets.
fn attr_args(args: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut quoted = false;
    let mut start = 0usize;
    for (i, ch) in args.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            '[' | '(' if !quoted => depth += 1,
            ']' | ')' if !quoted => depth = depth.saturating_sub(1),
            ',' if !quoted && depth == 0 => {
                parts.push(&args[start..i]);
                start = i + 1;
            }
            _other => {}
        }
    }
    parts.push(&args[start..]);
    parts
}
