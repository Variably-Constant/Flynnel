//! The file kernels: hashing with BLAKE3, the manifest check, the literal
//! search, and line and byte counts. A block reads one file. A long file that
//! is hashed is cut into parts, with a block for each.
//!
//! A file that cannot be read is a row of the result with its
//! refusal, in the path's own position, so a run over a thousand files
//! reports the nine it could not open rather than stopping at the first
//! or returning 991 rows with nothing to say which are missing.

use super::{BlockError, Job, OneCopy, Refusal, Slots, Tracker};

/// A line of a file that matched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileMatch {
    /// The file the line came from.
    pub path: String,
    /// The line's position, counting from one.
    pub line_number: u64,
    /// The line, without its terminator.
    pub line: String,
}

/// What one file measured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileMeasure {
    /// The file this describes.
    pub path: String,
    /// How many lines it holds. A final line with no terminator counts.
    /// Zero from [`file_byte`], which counts no lines.
    pub lines: u64,
    /// How many bytes it holds.
    pub bytes: u64,
}

/// A file read whole, or the failure text when it cannot be.
fn slurp(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| e.to_string())
}

/// A line with its terminating carriage return removed, when it has one.
pub(crate) fn without_cr(line: &[u8]) -> &[u8] {
    match line.strip_suffix(b"\r") {
        Some(trimmed) => trimmed,
        None => line,
    }
}

/// One when a buffer's last byte leaves a line open, which makes that
/// final unterminated line one more line; zero otherwise.
pub(crate) fn unterminated_tail(bytes: &[u8]) -> u64 {
    match bytes.last() {
        None => 0,
        Some(&b'\n') => 0,
        Some(_last) => 1,
    }
}

/// The number of newlines in `bytes`.
///
/// It counts in parts whose count fits into one byte, so the compiler can
/// compare and add a whole register of bytes at a time.
fn newlines(bytes: &[u8]) -> u64 {
    const PART: usize = 192;
    let of_part = |part: &[u8]| part.iter().map(|&b| u8::from(b == b'\n')).sum::<u8>();
    bytes.chunks(PART).map(|part| u64::from(of_part(part))).sum()
}

/// Whether `hay` holds `needle`.
fn contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > hay.len() {
        return false;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

/// Every line of a buffer holding `needle`, with its one-based line
/// number. `-IgnoreCase` folds the ASCII range and nothing else.
fn matching_lines(hay: &[u8], needle: &[u8], ignore_case: bool) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    if needle.is_empty() {
        return out;
    }
    let folded_needle = if ignore_case {
        needle.to_ascii_lowercase()
    } else {
        needle.to_vec()
    };
    for (idx, raw) in hay.split(|&b| b == b'\n').enumerate() {
        let line = without_cr(raw);
        let hit = if ignore_case {
            contains(&line.to_ascii_lowercase(), &folded_needle)
        } else {
            contains(line, &folded_needle)
        };
        if hit {
            out.push((idx as u64 + 1, String::from_utf8_lossy(line).into_owned()));
        }
    }
    out
}

/// A job of one phase with one block per path, each block giving one
/// row: what the file gave, or the refusal naming it.
struct PerFile<'a, R> {
    paths: &'a [String],
    rows: Slots<Result<R, Refusal>>,
    done: Vec<Result<R, Refusal>>,
    tracker: Tracker,
}

impl<'a, R: Send + Sync> PerFile<'a, R> {
    fn new(paths: &'a [String]) -> Self {
        let n = paths.len();
        Self {
            paths,
            rows: Slots::new(n),
            done: Vec::new(),
            tracker: Tracker::new((n > 0).then_some(n)),
        }
    }

    /// Run block `block` of `phase`: `work` over its file, as one copy at
    /// every level, since a file's time goes to reading it.
    fn run(
        &self,
        phase: usize,
        block: usize,
        work: impl Fn(&str) -> Result<R, String>,
    ) -> Result<(), BlockError> {
        self.tracker.run(
            phase,
            block,
            &OneCopy(|_phase, block| {
                let path = &self.paths[block];
                let row = work(path).map_err(|detail| Refusal::unreadable(path, detail));
                self.rows.put(block, row);
            }),
        )
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
        self.tracker.check_ended(phase)?;
        self.done = self.rows.take_all()?;
        self.tracker.advance(None);
        Ok(())
    }

    fn finish(self) -> Result<Vec<Result<R, Refusal>>, Refusal> {
        self.tracker.check_finished()?;
        Ok(self.done)
    }
}

/// [`search_file`]'s job: one block per file.
pub struct SearchFileJob<'a> {
    inner: PerFile<'a, Vec<FileMatch>>,
    needle: Vec<u8>,
    ignore_case: bool,
}

/// Search each file in `paths` for the literal `pattern`, matching bytes
/// ordinally, with `ignore_case` folding the ASCII range and nothing
/// else. Each file's row is its matching lines, or its refusal.
pub fn search_file<'a>(
    pattern: &str,
    paths: &'a [String],
    ignore_case: bool,
) -> Result<SearchFileJob<'a>, Refusal> {
    if pattern.is_empty() {
        return Err(Refusal::argument("Pattern must not be empty"));
    }
    Ok(SearchFileJob {
        inner: PerFile::new(paths),
        needle: pattern.as_bytes().to_vec(),
        ignore_case,
    })
}

impl Job for SearchFileJob<'_> {
    type Answer = Vec<Result<Vec<FileMatch>, Refusal>>;

    fn blocks(&self, phase: usize) -> Option<usize> {
        self.inner.tracker.blocks(phase)
    }

    fn state(&self, phase: usize, block: usize) -> Option<super::BlockState> {
        self.inner.tracker.state(phase, block)
    }

    fn run(&self, phase: usize, block: usize) -> Result<(), BlockError> {
        self.inner.run(phase, block, |path| {
            slurp(path).map(|bytes| {
                matching_lines(&bytes, &self.needle, self.ignore_case)
                    .into_iter()
                    .map(|(line_number, line)| FileMatch {
                        path: path.to_string(),
                        line_number,
                        line,
                    })
                    .collect()
            })
        })
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
        self.inner.end_phase(phase)
    }

    fn finish(self) -> Result<Self::Answer, Refusal> {
        self.inner.finish()
    }
}

/// [`file_line`]'s job: one block per file.
pub struct FileLineJob<'a> {
    inner: PerFile<'a, FileMeasure>,
}

/// Count the lines and bytes of each file in `paths`. A final line with
/// no terminator counts, so a one-line file with no newline has one line.
pub fn file_line(paths: &[String]) -> FileLineJob<'_> {
    FileLineJob {
        inner: PerFile::new(paths),
    }
}

impl Job for FileLineJob<'_> {
    type Answer = Vec<Result<FileMeasure, Refusal>>;

    fn blocks(&self, phase: usize) -> Option<usize> {
        self.inner.tracker.blocks(phase)
    }

    fn state(&self, phase: usize, block: usize) -> Option<super::BlockState> {
        self.inner.tracker.state(phase, block)
    }

    fn run(&self, phase: usize, block: usize) -> Result<(), BlockError> {
        self.inner.run(phase, block, |path| {
            slurp(path).map(|bytes| {
                FileMeasure {
                    path: path.to_string(),
                    lines: newlines(&bytes) + unterminated_tail(&bytes),
                    bytes: bytes.len() as u64,
                }
            })
        })
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
        self.inner.end_phase(phase)
    }

    fn finish(self) -> Result<Self::Answer, Refusal> {
        self.inner.finish()
    }
}

/// [`file_byte`]'s job: one block per file.
pub struct FileByteJob<'a> {
    inner: PerFile<'a, FileMeasure>,
}

/// The byte length of each file in `paths`, from its metadata rather
/// than its contents, so it works for a file too large to hold. The
/// line count is zero because no line was counted.
pub fn file_byte(paths: &[String]) -> FileByteJob<'_> {
    FileByteJob {
        inner: PerFile::new(paths),
    }
}

impl Job for FileByteJob<'_> {
    type Answer = Vec<Result<FileMeasure, Refusal>>;

    fn blocks(&self, phase: usize) -> Option<usize> {
        self.inner.tracker.blocks(phase)
    }

    fn state(&self, phase: usize, block: usize) -> Option<super::BlockState> {
        self.inner.tracker.state(phase, block)
    }

    fn run(&self, phase: usize, block: usize) -> Result<(), BlockError> {
        self.inner.run(phase, block, |path| {
            std::fs::metadata(path)
                .map(|m| FileMeasure {
                    path: path.to_string(),
                    lines: 0,
                    bytes: m.len(),
                })
                .map_err(|e| e.to_string())
        })
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
        self.inner.end_phase(phase)
    }

    fn finish(self) -> Result<Self::Answer, Refusal> {
        self.inner.finish()
    }
}

#[cfg(feature = "verify-chain")]
pub use hashing::{
    FileHash, FileHashCheckJob, FileHashJob, HashCheck, HashChecked, file_hash, file_hash_check,
    file_hash_streamed,
};

#[cfg(feature = "verify-chain")]
mod hashing {
    use std::fs::File;
    use std::io::{ErrorKind, Read, Seek, SeekFrom};

    use blake3::Hasher;
    use blake3::hazmat::{
        ChainingValue, HasherExt, Mode, left_subtree_len, merge_subtrees_non_root,
        merge_subtrees_root,
    };

    use super::super::{BlockError, BlockState, Job, OneCopy, Refusal, Slots, Tracker};

    /// A file's BLAKE3 root.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct FileHash {
        /// The file this describes.
        pub path: String,
        /// The BLAKE3 root, lower-case hex.
        pub hash: String,
        /// How many bytes were read.
        pub bytes: u64,
    }

    /// One file checked against a manifest.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct HashCheck {
        /// The file this describes.
        pub path: String,
        /// What the manifest said it should be, lower-case hex.
        pub expected: String,
        /// What it hashed to. `None` when the file could not be read.
        pub actual: Option<String>,
        /// Whether the two agree. False for a file that could not be
        /// read, so a filter on it cannot pass an unreadable file.
        pub is_match: bool,
    }

    /// A [`HashCheck`] row with the refusal behind it when the file
    /// could not be read. A manifest check whose failure mode is silence
    /// cannot be used to decide anything, so an unreadable file is a row
    /// and a refusal, never an absent row.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct HashChecked {
        /// The row.
        pub check: HashCheck,
        /// Why the file could not be read, when it could not.
        pub refusal: Option<Refusal>,
    }

    /// The most bytes one read takes.
    const READ: u64 = 256 << 10;

    /// The smallest part of a file that a block of its own hashes. Below it
    /// one hasher runs the part, which is where BLAKE3's own SIMD
    /// parallelism does the work.
    const PART_MIN: u64 = 1 << 20;

    /// The parts of a call's large files, together, that the size of a part
    /// is chosen for.
    const PARTS: u64 = 256;

    /// The longest file that the first phase hashes when it has other files
    /// beside it. A longer one is opened again to hash its parts, which is
    /// about a hundredth of the time that hashing this many bytes takes.
    const WHOLE_MAX: u64 = 8 << 20;

    /// Lower-case hex for a 32-byte root.
    fn hex32(bytes: &[u8; 32]) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in bytes {
            s.push(DIGITS[(b >> 4) as usize] as char);
            s.push(DIGITS[(b & 0x0F) as usize] as char);
        }
        s
    }

    /// Opens a file and reads its length from the system.
    fn open(path: &str) -> Result<(File, u64), String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        Ok((file, len))
    }

    /// Adds the next bytes of `file` to `hasher`, up to `most` of them, in
    /// reads of at most `read` bytes. Returns how many there were.
    fn add(hasher: &mut Hasher, file: &mut File, most: u64, read: u64) -> Result<u64, String> {
        let mut buffer = vec![0u8; read as usize];
        let mut total = 0u64;
        while total < most {
            let want = (most - total).min(read) as usize;
            match file.read(&mut buffer[..want]) {
                Ok(0) => break,
                Ok(got) => {
                    hasher.update(&buffer[..got]);
                    total += got as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(total)
    }

    /// The root and the length of an open file of about `len` bytes, read
    /// from start to end.
    fn hash_whole((mut file, len): (File, u64)) -> Result<(String, u64), String> {
        let mut hasher = Hasher::new();
        // One byte more than the file has, so that its last read is full.
        let read = (len + 1).clamp(8 << 10, READ);
        let total = add(&mut hasher, &mut file, u64::MAX, read)?;
        Ok((hex32(hasher.finalize().as_bytes()), total))
    }

    /// The chaining value of `len` bytes of a file from `start`, which are a
    /// subtree of the file's BLAKE3 tree.
    fn hash_subtree(path: &str, start: u64, len: u64) -> Result<ChainingValue, String> {
        let (mut file, _whole) = open(path)?;
        file.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
        let mut hasher = Hasher::new();
        hasher.set_input_offset(start);
        if add(&mut hasher, &mut file, len, len.min(READ))? < len {
            return Err("it became shorter while it was read".to_string());
        }
        Ok(hasher.finalize_non_root())
    }

    /// The size of the parts that long files of `total` bytes together are
    /// cut into. It is a power of two, as BLAKE3's subtrees are.
    fn part_len(total: u64) -> u64 {
        total.div_ceil(PARTS).next_power_of_two().max(PART_MIN)
    }

    /// Cuts the `len` bytes of a file from `start` into subtrees of at most
    /// `part` bytes, from first to last, by BLAKE3's own split rule, which is
    /// the only one that gives valid subtrees. It depends on the lengths
    /// alone.
    fn cut(file: usize, start: u64, len: u64, part: u64, out: &mut Vec<Part>) {
        if len <= part {
            out.push(Part::Subtree { file, start, len });
            return;
        }
        let left = left_subtree_len(len);
        cut(file, start, left, part, out);
        cut(file, start + left, len - left, part, out);
    }

    /// The chaining value of `len` bytes from the values of their subtrees,
    /// which `values` gives in the order in which [`cut`] made them.
    fn fold(len: u64, part: u64, values: &mut std::slice::Iter<'_, ChainingValue>) -> ChainingValue {
        if len <= part {
            return *values.next().expect("cut made one subtree for each value taken here");
        }
        let left = left_subtree_len(len);
        let l = fold(left, part, values);
        let r = fold(len - left, part, values);
        merge_subtrees_non_root(&l, &r, Mode::Hash)
    }

    /// The BLAKE3 root of one file streamed through one hasher, as a
    /// [`file_hash`] row, for a caller that runs its own reads, such as on
    /// an IO pool. The root is the one [`file_hash`] returns for the same
    /// file.
    pub fn file_hash_streamed(path: &str) -> Result<FileHash, Refusal> {
        match open(path).and_then(hash_whole) {
            Ok((hash, bytes)) => Ok(FileHash {
                path: path.to_string(),
                hash,
                bytes,
            }),
            Err(detail) => Err(Refusal::unreadable(path, detail)),
        }
    }

    /// What the first phase found in a file.
    enum First {
        /// The root and the length of a file that it hashed.
        Root(String, u64),
        /// The length of a file whose parts the second phase hashes.
        Long(u64),
    }

    /// What one block of the second phase hashes.
    enum Part {
        /// A whole file, from start to end.
        File(usize),
        /// A subtree of a longer file.
        Subtree { file: usize, start: u64, len: u64 },
    }

    /// What one block of the second phase found.
    enum Found {
        /// The root and the length of a whole file.
        Root(String, u64),
        /// The chaining value of a subtree.
        Subtree(ChainingValue),
    }

    /// A file that the second phase hashes.
    struct LongFile {
        /// Its place in the paths.
        file: usize,
        len: u64,
        /// How many parts it is cut into, and how many of them are in the
        /// left half of its tree.
        parts: usize,
        left_parts: usize,
    }

    impl LongFile {
        /// Cuts the file into parts of at most `part` bytes. The root's own
        /// split is the one merge that is marked as the root's, so its two
        /// halves are cut apart from each other.
        fn cut(file: usize, len: u64, part: u64, out: &mut Vec<Part>) -> Self {
            let before = out.len();
            if len <= part {
                out.push(Part::File(file));
                return LongFile { file, len, parts: 1, left_parts: 1 };
            }
            let left = left_subtree_len(len);
            cut(file, 0, left, part, out);
            let left_parts = out.len() - before;
            cut(file, left, len - left, part, out);
            LongFile { file, len, parts: out.len() - before, left_parts }
        }

        /// The file's root and length from what its parts gave, or the first
        /// reason why one of them could not be read.
        fn root(
            &self,
            part: u64,
            found: Vec<Result<Found, String>>,
        ) -> Result<(String, u64), String> {
            let mut values = Vec::with_capacity(self.parts);
            for found in found {
                match found? {
                    Found::Root(root, len) => return Ok((root, len)),
                    Found::Subtree(value) => values.push(value),
                }
            }
            let left = left_subtree_len(self.len);
            let (of_left, of_right) = values.split_at(self.left_parts);
            let l = fold(left, part, &mut of_left.iter());
            let r = fold(self.len - left, part, &mut of_right.iter());
            Ok((hex32(merge_subtrees_root(&l, &r, Mode::Hash).as_bytes()), self.len))
        }
    }

    /// [`file_hash`]'s job.
    ///
    /// The first phase has a block per file, which hashes the file, or reads
    /// the length of a long one. The second has a block per part of the long
    /// files. A part is a subtree of its file's own BLAKE3 tree, so the
    /// merged parts give the standard root.
    pub struct FileHashJob<'a> {
        paths: &'a [String],
        first: Slots<Result<First, String>>,
        long: Vec<LongFile>,
        /// The most bytes one of `parts` has.
        part: u64,
        parts: Vec<Part>,
        found: Slots<Result<Found, String>>,
        /// The root and the length of each file, or why it has none; `None`
        /// until its phase has ended.
        answer: Vec<Option<Result<(String, u64), String>>>,
        tracker: Tracker,
    }

    /// Hash each file in `paths` with BLAKE3. Each row is the file's root,
    /// or its refusal.
    ///
    /// Several blocks hash the parts of one long file, so a file that is much
    /// longer than the others does not keep one worker busy after the rest
    /// have finished.
    pub fn file_hash(paths: &[String]) -> FileHashJob<'_> {
        let n = paths.len();
        FileHashJob {
            paths,
            first: Slots::new(n),
            long: Vec::new(),
            part: 0,
            parts: Vec::new(),
            found: Slots::new(0),
            answer: Vec::new(),
            tracker: Tracker::new((n > 0).then_some(n)),
        }
    }

    impl FileHashJob<'_> {
        /// The longest file that the first phase hashes.
        fn whole_max(&self) -> u64 {
            if self.paths.len() == 1 { PART_MIN } else { WHOLE_MAX }
        }

        fn run_first(&self, path: &str) -> Result<First, String> {
            let (file, len) = open(path)?;
            if len > self.whole_max() {
                return Ok(First::Long(len));
            }
            hash_whole((file, len)).map(|(root, len)| First::Root(root, len))
        }

        fn run_part(&self, part: &Part) -> Result<Found, String> {
            match *part {
                Part::File(file) => {
                    open(&self.paths[file]).and_then(hash_whole).map(|(root, len)| Found::Root(root, len))
                }
                Part::Subtree { file, start, len } => {
                    hash_subtree(&self.paths[file], start, len).map(Found::Subtree)
                }
            }
        }

        /// The rows, each refusal naming its path.
        fn rows(self) -> Vec<Result<FileHash, Refusal>> {
            self.answer
                .into_iter()
                .zip(self.paths)
                .map(|(row, path)| match row {
                    Some(Ok((hash, bytes))) => Ok(FileHash { path: path.clone(), hash, bytes }),
                    Some(Err(detail)) => Err(Refusal::unreadable(path, detail)),
                    None => Err(Refusal::internal(format!("{path} has no hash"))),
                })
                .collect()
        }
    }

    impl Job for FileHashJob<'_> {
        type Answer = Vec<Result<FileHash, Refusal>>;

        fn blocks(&self, phase: usize) -> Option<usize> {
            self.tracker.blocks(phase)
        }

        fn state(&self, phase: usize, block: usize) -> Option<BlockState> {
            self.tracker.state(phase, block)
        }

        fn run(&self, phase: usize, block: usize) -> Result<(), BlockError> {
            // One copy at every level: BLAKE3 detects the CPU's instructions itself.
            self.tracker.run(
                phase,
                block,
                &OneCopy(|phase, block| {
                    if phase == 0 {
                        self.first.put(block, self.run_first(&self.paths[block]));
                    } else {
                        self.found.put(block, self.run_part(&self.parts[block]));
                    }
                }),
            )
        }

        fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
            self.tracker.check_ended(phase)?;
            if phase == 0 {
                let mut long = Vec::new();
                for (file, first) in self.first.take_all()?.into_iter().enumerate() {
                    self.answer.push(match first {
                        Ok(First::Root(root, len)) => Some(Ok((root, len))),
                        Ok(First::Long(len)) => {
                            long.push((file, len));
                            None
                        }
                        Err(reason) => Some(Err(reason)),
                    });
                }
                self.part = part_len(long.iter().map(|&(_, len)| len).sum());
                for (file, len) in long {
                    self.long.push(LongFile::cut(file, len, self.part, &mut self.parts));
                }
                let parts = self.parts.len();
                self.found = Slots::new(parts);
                self.tracker.advance((parts > 0).then_some(parts));
                return Ok(());
            }
            let mut found = self.found.take_all()?.into_iter();
            for file in &self.long {
                let row = file.root(self.part, found.by_ref().take(file.parts).collect());
                self.answer[file.file] = Some(row);
            }
            self.tracker.advance(None);
            Ok(())
        }

        fn finish(self) -> Result<Self::Answer, Refusal> {
            self.tracker.check_finished()?;
            Ok(self.rows())
        }
    }

    /// [`file_hash_check`]'s job: [`file_hash`] over the paths, each root
    /// compared with the manifest's.
    pub struct FileHashCheckJob<'a> {
        hashing: FileHashJob<'a>,
        manifest: &'a [String],
    }

    /// Check each file in `paths` against the root `manifest` gives for
    /// it, in the same order. Case in the manifest does not matter.
    pub fn file_hash_check<'a>(
        paths: &'a [String],
        manifest: &'a [String],
    ) -> Result<FileHashCheckJob<'a>, Refusal> {
        if paths.len() != manifest.len() {
            return Err(Refusal::argument(format!(
                "Path has {} entr(ies) and Manifest has {}; each file needs exactly one expected \
                 root",
                paths.len(),
                manifest.len()
            )));
        }
        Ok(FileHashCheckJob {
            hashing: file_hash(paths),
            manifest,
        })
    }

    impl Job for FileHashCheckJob<'_> {
        type Answer = Vec<HashChecked>;

        fn blocks(&self, phase: usize) -> Option<usize> {
            self.hashing.blocks(phase)
        }

        fn state(&self, phase: usize, block: usize) -> Option<BlockState> {
            self.hashing.state(phase, block)
        }

        fn run(&self, phase: usize, block: usize) -> Result<(), BlockError> {
            self.hashing.run(phase, block)
        }

        fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
            self.hashing.end_phase(phase)
        }

        fn finish(self) -> Result<Self::Answer, Refusal> {
            let manifest = self.manifest;
            let paths = self.hashing.paths;
            let rows = self.hashing.finish()?;
            Ok(rows
                .into_iter()
                .zip(manifest)
                .zip(paths)
                .map(|((row, expected), path)| {
                    let expected = expected.to_ascii_lowercase();
                    match row {
                        Ok(found) => {
                            let is_match = found.hash == expected;
                            HashChecked {
                                check: HashCheck {
                                    path: path.clone(),
                                    expected,
                                    actual: Some(found.hash),
                                    is_match,
                                },
                                refusal: None,
                            }
                        }
                        Err(refusal) => HashChecked {
                            check: HashCheck {
                                path: path.clone(),
                                expected,
                                actual: None,
                                is_match: false,
                            },
                            refusal: Some(refusal),
                        },
                    }
                })
                .collect())
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::super::{drive_serial, simd};
        use super::*;

        fn scratch(name: &str, bytes: &[u8]) -> String {
            let dir = std::env::temp_dir().join(format!(
                "flynnel-kernels-hash-{}-{name}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("a scratch directory");
            let path = dir.join("input.bin");
            std::fs::write(&path, bytes).expect("the scratch file is written");
            path.to_string_lossy().into_owned()
        }

        #[test]
        fn one_large_file_hashes_to_the_standard_root_through_its_subtrees() {
            let bytes: Vec<u8> = (0..5_000_000u32).map(|i| (i * 31 % 251) as u8).collect();
            let path = scratch("large", &bytes);
            let paths = vec![path];
            let rows = drive_serial(file_hash(&paths)).expect("finishes");
            let row = rows[0].as_ref().expect("the file reads");
            assert_eq!(row.hash, blake3::hash(&bytes).to_hex().to_string());
            assert_eq!(row.bytes, 5_000_000);
        }

        fn pattern(len: usize) -> Vec<u8> {
            (0..len as u32).map(|i| (i.wrapping_mul(31) % 251) as u8).collect()
        }

        /// Runs every block of the open phase.
        fn run_phase(job: &mut FileHashJob<'_>, phase: usize) -> usize {
            let blocks = job.blocks(phase).expect("the phase is open");
            for block in 0..blocks {
                job.run(phase, block).expect("each block runs once");
            }
            job.end_phase(phase).expect("every block ran");
            blocks
        }

        #[test]
        fn a_long_file_is_hashed_in_parts_beside_files_hashed_whole() {
            let mib = PART_MIN as usize;
            let sizes = [3, WHOLE_MAX as usize + 7, 0, WHOLE_MAX as usize, 2 * mib, 9 * mib];
            let contents: Vec<Vec<u8>> = sizes.iter().map(|&len| pattern(len)).collect();
            let paths: Vec<String> = contents
                .iter()
                .enumerate()
                .map(|(i, bytes)| scratch(&format!("mixed-{i}"), bytes))
                .collect();
            let mut job = file_hash(&paths);
            assert_eq!(run_phase(&mut job, 0), sizes.len(), "one block for each file");
            assert_eq!(run_phase(&mut job, 1), 9 + 9, "a block for each part of the two long files");
            let rows = job.finish().expect("both phases ended");
            for (row, bytes) in rows.iter().zip(&contents) {
                let row = row.as_ref().expect("the file reads");
                assert_eq!(row.hash, blake3::hash(bytes).to_hex().to_string(), "{} bytes", bytes.len());
                assert_eq!(row.bytes, bytes.len() as u64);
            }
        }

        #[test]
        fn one_file_at_each_edge_of_its_parts_hashes_to_the_standard_root() {
            let mib = PART_MIN as usize;
            for len in [0, 1, mib - 1, mib, mib + 1, 2 * mib, 2 * mib + 1, 3 * mib - 1, 4 * mib + 1] {
                let bytes = pattern(len);
                let paths = vec![scratch("edge", &bytes)];
                let rows = drive_serial(file_hash(&paths)).expect("finishes");
                let row = rows[0].as_ref().expect("the file reads");
                assert_eq!(row.hash, blake3::hash(&bytes).to_hex().to_string(), "{len} bytes");
            }
        }

        #[test]
        fn the_size_of_a_part_grows_with_the_total_so_the_parts_stay_few() {
            let gib = 1u64 << 30;
            assert_eq!(part_len(5_000_000), PART_MIN);
            assert_eq!(part_len(PARTS * PART_MIN), PART_MIN);
            assert_eq!(part_len(PARTS * PART_MIN + 1), 2 * PART_MIN);
            assert_eq!(part_len(100 * gib), gib / 2);
            // A thousand files of ten million bytes: each is one part.
            let part = part_len(1_000 * 10_000_000);
            let mut parts = Vec::new();
            let file = LongFile::cut(4, 10_000_000, part, &mut parts);
            assert_eq!((file.parts, parts.len()), (1, 1));
            assert!(matches!(parts[0], Part::File(4)));
        }

        #[test]
        fn a_file_that_becomes_shorter_between_the_phases_is_refused() {
            let paths = vec![scratch("shorter", &pattern(3 * PART_MIN as usize))];
            let mut job = file_hash(&paths);
            run_phase(&mut job, 0);
            std::fs::write(&paths[0], b"short").expect("the file is replaced");
            run_phase(&mut job, 1);
            let rows = job.finish().expect("both phases ended");
            let refused = rows[0].as_ref().expect_err("its parts are gone");
            assert!(refused.message.ends_with("it became shorter while it was read"), "{refused}");
        }

        #[test]
        fn an_unreadable_file_is_a_row_naming_it() {
            let good = scratch("good", b"abc");
            let paths = vec![good, "no-such-file-for-flynnel-kernels".to_string()];
            let rows = drive_serial(file_hash(&paths)).expect("finishes");
            assert_eq!(
                rows[0].as_ref().expect("the good file reads").hash,
                blake3::hash(b"abc").to_hex().to_string()
            );
            let refused = rows[1].as_ref().expect_err("the missing file is refused");
            assert!(
                refused
                    .message
                    .starts_with("no-such-file-for-flynnel-kernels could not be read: ")
            );
            let manifest = vec![
                blake3::hash(b"abc").to_hex().to_uppercase(),
                "00".to_string(),
            ];
            let checked = drive_serial(file_hash_check(&paths, &manifest).expect("lengths"))
                .expect("finishes");
            assert!(checked[0].check.is_match);
            assert!(!checked[1].check.is_match);
            assert_eq!(checked[1].check.actual, None);
            assert!(checked[1].refusal.is_some());
        }

        #[test]
        fn a_hash_returns_the_same_at_every_level() {
            let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i * 31 % 251) as u8).collect();
            let paths = vec![scratch("levels", &bytes)];
            simd::assert_every_level_agrees("hash", || {
                drive_serial(file_hash(&paths)).expect("finishes")
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{drive_serial, simd};
    use super::*;

    fn scratch(name: &str, bytes: &[u8]) -> String {
        let dir = std::env::temp_dir().join(format!(
            "flynnel-kernels-files-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("input.txt");
        std::fs::write(&path, bytes).expect("the scratch file is written");
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn newlines_are_counted_at_every_length() {
        for n in [0usize, 1, 191, 192, 193, 255, 256, 257, 1_000] {
            assert_eq!(newlines(&vec![b'\n'; n]), n as u64, "{n} newlines");
            let every_third: Vec<u8> =
                (0..n).map(|i| if i % 3 == 0 { b'\n' } else { b'x' }).collect();
            assert_eq!(newlines(&every_third), n.div_ceil(3) as u64, "{n} bytes");
        }
    }

    #[test]
    fn lines_bytes_and_matches_are_returned_per_file_in_path_order() {
        let a = scratch("a", b"one\r\nTwo panic\nthree");
        let b = scratch("b", b"panic\n");
        let paths = vec![a.clone(), "missing-file-for-flynnel".to_string(), b.clone()];

        let lines = drive_serial(file_line(&paths)).expect("finishes");
        assert_eq!(lines[0].as_ref().expect("a reads").lines, 3);
        assert_eq!(lines[2].as_ref().expect("b reads").lines, 1);
        assert!(lines[1].is_err());

        let bytes = drive_serial(file_byte(&paths)).expect("finishes");
        assert_eq!(bytes[0].as_ref().expect("a reads").bytes, 20);
        assert_eq!(bytes[0].as_ref().expect("a reads").lines, 0);

        let found =
            drive_serial(search_file("PANIC", &paths, true).expect("a pattern")).expect("finishes");
        let in_a = found[0].as_ref().expect("a reads");
        assert_eq!(in_a.len(), 1);
        assert_eq!(in_a[0].line_number, 2);
        assert_eq!(in_a[0].line, "Two panic");
        assert_eq!(found[2].as_ref().expect("b reads").len(), 1);
        let exact = drive_serial(search_file("PANIC", &paths, false).expect("a pattern"))
            .expect("finishes");
        assert!(exact[0].as_ref().expect("a reads").is_empty());
        assert_eq!(
            search_file("", &paths, false)
                .err()
                .map(|r| r.message)
                .as_deref(),
            Some("Pattern must not be empty")
        );
    }

    #[test]
    fn every_kernel_returns_the_baseline_s_bits_at_every_level() {
        let mut text = String::new();
        let mut i = 0u64;
        while text.len() < 400_000 {
            text.push_str(&format!("line {i} with panic and PANIC in it\r\n"));
            i += 1;
        }
        let a = scratch("levels-a", text.as_bytes());
        let b = scratch("levels-b", b"panic\n");
        let paths = vec![a, "missing-file-for-flynnel".to_string(), b];
        simd::assert_every_level_agrees("lines", || {
            drive_serial(file_line(&paths)).expect("finishes")
        });
        simd::assert_every_level_agrees("bytes", || {
            drive_serial(file_byte(&paths)).expect("finishes")
        });
        for ignore_case in [true, false] {
            simd::assert_every_level_agrees(&format!("search ignore_case={ignore_case}"), || {
                drive_serial(search_file("PANIC", &paths, ignore_case).expect("a pattern"))
                    .expect("finishes")
            });
        }
    }
}
