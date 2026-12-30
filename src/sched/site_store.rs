//! Call sites' measured placement, per host, in a file of its own beside
//! the calibration table.
//!
//! An entry is one site's CPU and backend averages for one size bucket on
//! one device, with how many of the bucket's seed races they cover. The file
//! is named by the table's host stamp and this format's version, so another
//! host or another format is another file. A bucket's first placement
//! in a process reads it once. A write rewrites it whole under the table's
//! writer lease, through a temporary file renamed into place, so a reader
//! sees the old file or the new one.
//!
//! A seed race writes on its own thread, so a process that races once and
//! ends leaves its race for the next process, which races once more and
//! finishes the bucket's estimate. A reprobe race leaves its bucket to the
//! writer thread, which writes at most once per [`WRITE_INTERVAL`].

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::time::Duration;

use crate::sched::calibration_store::{CalibrationStore, HostStamp, StoreError, calibration_dir};
use crate::sched::call_site::{PLACEMENT_BUCKETS, SiteKind};

/// ASCII "FLST" then a format byte.
pub(crate) const SITE_FILE_MAGIC: u64 = 0x464C_5354_0000_0001;

/// Raised whenever an entry's encoding changes. It is part of the file's
/// name, so each format has a file of its own.
pub(crate) const SITE_FILE_VERSION: u32 = 2;

/// Magic, version, entry count and stamp hash.
const HEADER_BYTES: usize = 8 + 4 + 4 + 8;

/// Kind, bucket, key, device, the two averages and the seed races they cover.
const ENTRY_BYTES: usize = 4 + 4 + 8 + 8 + 8 + 8 + 8;

/// The least time between two passes of the writer thread.
pub(crate) const WRITE_INTERVAL: Duration = Duration::from_secs(1);

/// Wait between two tries of a rename another process's open handle
/// refused.
const RENAME_RETRY: Duration = Duration::from_millis(1);

/// Windows' `ERROR_SHARING_VIOLATION`.
const ERROR_SHARING_VIOLATION: i32 = 32;

/// One site's measured placement for one size bucket on one device.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SiteEntry {
    /// The table the site's key comes from.
    pub(crate) kind: SiteKind,
    /// The site's key in that table.
    pub(crate) key: u64,
    /// The device the backend side ran on, as the call resolved it.
    pub(crate) device: u64,
    /// The size bucket, log2 of the batch.
    pub(crate) bucket: u32,
    /// The CPU side's average in nanoseconds.
    pub(crate) cpu_ns: u64,
    /// The backend side's average in nanoseconds.
    pub(crate) backend_ns: u64,
    /// The seed races the averages cover: one where the process that wrote
    /// the entry raced once, two once the bucket's estimate is finished.
    pub(crate) races: u64,
}

impl SiteEntry {
    fn names(&self, kind: SiteKind, key: u64, device: u64, bucket: u32) -> bool {
        self.kind == kind && self.key == key && self.device == device && self.bucket == bucket
    }
}

const _: () = assert!(PLACEMENT_BUCKETS <= 64, "a bucket is one bit of a u64");

/// A call site's part in the site file: its name there, the buckets whose
/// first placement has read the file, the buckets a reprobe left for the
/// writer thread, and the device each of those raced on.
pub(crate) struct SiteSlots {
    name: Option<(SiteKind, u64)>,
    consulted: AtomicU64,
    waiting: AtomicU64,
    device: [AtomicU64; PLACEMENT_BUCKETS],
}

impl SiteSlots {
    /// The slots of a site the file does not name.
    pub(crate) const fn unnamed() -> Self {
        Self::with_name(None)
    }

    /// The slots of the site named `key` in `kind`'s table.
    pub(crate) const fn named(kind: SiteKind, key: u64) -> Self {
        Self::with_name(Some((kind, key)))
    }

    const fn with_name(name: Option<(SiteKind, u64)>) -> Self {
        Self {
            name,
            consulted: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            device: [const { AtomicU64::new(0) }; PLACEMENT_BUCKETS],
        }
    }

    /// The site's name in the file, when it has one.
    pub(crate) fn name(&self) -> Option<(SiteKind, u64)> {
        self.name
    }

    /// Whether this is bucket `b`'s first lookup, marking it looked up.
    pub(crate) fn first_ask(&self, b: usize) -> bool {
        let bit = 1u64 << b;
        self.consulted.load(Ordering::Relaxed) & bit == 0
            && self.consulted.fetch_or(bit, Ordering::Relaxed) & bit == 0
    }

    /// Leave bucket `b`, raced on `device`, for the writer thread.
    pub(crate) fn leave_for_writer(&self, b: usize, device: u64) {
        self.device[b].store(device, Ordering::Relaxed);
        self.leave_again(b);
        wake_writer();
    }

    /// Leave bucket `b` for the writer thread's next pass without waking it.
    pub(crate) fn leave_again(&self, b: usize) {
        self.waiting.fetch_or(1u64 << b, Ordering::SeqCst);
    }

    /// Mark every bucket looked up and leave none for the writer, so a reset
    /// site never seeds from the file again and records measurements only
    /// from its own runs.
    pub(crate) fn reset(&self) {
        self.consulted.store(u64::MAX, Ordering::Relaxed);
        self.waiting.store(0, Ordering::SeqCst);
        for device in &self.device {
            device.store(0, Ordering::Relaxed);
        }
    }

    /// The buckets left for the writer, each with the device it raced on,
    /// taken so a later reprobe leaves them again.
    pub(crate) fn take_waiting(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        let bits = self.waiting.swap(0, Ordering::SeqCst);
        (0..PLACEMENT_BUCKETS)
            .filter(move |b| bits & (1u64 << b) != 0)
            .map(move |b| (b, self.device[b].load(Ordering::Relaxed)))
    }
}

/// The site file for the host stamp whose hash is `stamp_hash`.
pub(crate) fn site_path(dir: &Path, stamp_hash: u64) -> PathBuf {
    dir.join(format!("flynnel-{stamp_hash:016x}-v{SITE_FILE_VERSION}.sites"))
}

/// The entry among `entries` for `kind`'s `key`, `device` and `bucket`.
pub(crate) fn find(
    entries: &[SiteEntry],
    kind: SiteKind,
    key: u64,
    device: u64,
    bucket: u32,
) -> Option<SiteEntry> {
    entries.iter().copied().find(|e| e.names(kind, key, device, bucket))
}

/// `entries` with `entry` in place of the one for its site, device and
/// bucket, or appended when there is none.
pub(crate) fn with_entry(mut entries: Vec<SiteEntry>, entry: SiteEntry) -> Vec<SiteEntry> {
    match entries
        .iter_mut()
        .find(|e| e.names(entry.kind, entry.key, entry.device, entry.bucket))
    {
        Some(held) => *held = entry,
        None => entries.push(entry),
    }
    entries
}

/// Why a file's bytes are not a site file this build wrote for a stamp.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Undecodable {
    /// Shorter than a header.
    Short,
    /// Its first eight bytes are not [`SITE_FILE_MAGIC`].
    Magic,
    /// Written in another format.
    Version,
    /// Written for another host stamp.
    Stamp,
    /// Its length disagrees with its entry count.
    Length,
    /// An entry names no table a site's key comes from.
    Kind,
}

impl std::fmt::Display for Undecodable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Undecodable::Short => "is shorter than its header",
            Undecodable::Magic => "is not a site file",
            Undecodable::Version => "is in another format",
            Undecodable::Stamp => "was written for another host stamp",
            Undecodable::Length => "is not as long as its entry count says",
            Undecodable::Kind => "names a site table that does not exist",
        })
    }
}

/// Every entry in the file at `path` written for `stamp_hash`. A missing
/// file holds none; a file that cannot be read or decoded holds none and
/// says why, and the next write replaces it.
pub(crate) fn read_sites(path: &Path, stamp_hash: u64) -> Vec<SiteEntry> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            notice!(
                "flynnel: the site file {} could not be read ({e}), so no site seeds from it",
                path.display()
            );
            return Vec::new();
        }
    };
    match decode(&bytes, stamp_hash) {
        Ok(entries) => entries,
        Err(why) => {
            notice!(
                "flynnel: the site file {} {why}, so no site seeds from it until a write replaces it",
                path.display()
            );
            Vec::new()
        }
    }
}

/// Write `entries` to `path` whole: to a temporary file beside it, then
/// renamed over it. A rename another process's open handle refuses is
/// tried again for as long as that handle stays open, with `beat` called
/// before each try, so the writer lease's holder is seen to be alive.
pub(crate) fn write_sites(
    path: &Path,
    stamp_hash: u64,
    entries: &[SiteEntry],
    beat: impl Fn(),
) -> io::Result<()> {
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(".{}.{:x}.tmp", std::process::id(), writer_token()));
    let temp = PathBuf::from(temp);
    std::fs::write(&temp, encode(stamp_hash, entries))?;
    loop {
        match std::fs::rename(&temp, path) {
            Ok(()) => return Ok(()),
            Err(e) if cfg!(windows) && e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => {
                std::thread::sleep(RENAME_RETRY);
                beat();
            }
            Err(e) => {
                if let Err(removing) = std::fs::remove_file(&temp) {
                    notice!(
                        "flynnel: the temporary site file {} could not be removed ({removing})",
                        temp.display()
                    );
                }
                return Err(e);
            }
        }
    }
}

/// Distinct for each linked copy of this crate, so two copies in one
/// process never write the same temporary file.
fn writer_token() -> usize {
    &WRITING as *const AtomicBool as usize
}

fn encode(stamp_hash: u64, entries: &[SiteEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_BYTES + entries.len() * ENTRY_BYTES);
    out.extend_from_slice(&SITE_FILE_MAGIC.to_le_bytes());
    out.extend_from_slice(&SITE_FILE_VERSION.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&stamp_hash.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&(e.kind as u32).to_le_bytes());
        out.extend_from_slice(&e.bucket.to_le_bytes());
        out.extend_from_slice(&e.key.to_le_bytes());
        out.extend_from_slice(&e.device.to_le_bytes());
        out.extend_from_slice(&e.cpu_ns.to_le_bytes());
        out.extend_from_slice(&e.backend_ns.to_le_bytes());
        out.extend_from_slice(&e.races.to_le_bytes());
    }
    out
}

/// The little-endian word at `at`; the caller has checked the length.
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

/// The little-endian double word at `at`; the caller has checked the
/// length.
fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

fn decode(bytes: &[u8], stamp_hash: u64) -> Result<Vec<SiteEntry>, Undecodable> {
    if bytes.len() < HEADER_BYTES {
        return Err(Undecodable::Short);
    }
    if u64_at(bytes, 0) != SITE_FILE_MAGIC {
        return Err(Undecodable::Magic);
    }
    if u32_at(bytes, 8) != SITE_FILE_VERSION {
        return Err(Undecodable::Version);
    }
    if u64_at(bytes, 16) != stamp_hash {
        return Err(Undecodable::Stamp);
    }
    let count = u32_at(bytes, 12) as usize;
    let expected = count.checked_mul(ENTRY_BYTES).and_then(|n| n.checked_add(HEADER_BYTES));
    if expected != Some(bytes.len()) {
        return Err(Undecodable::Length);
    }
    (0..count)
        .map(|i| {
            let at = HEADER_BYTES + i * ENTRY_BYTES;
            let kind = match u32_at(bytes, at) {
                k if k == SiteKind::Location as u32 => SiteKind::Location,
                k if k == SiteKind::Caller as u32 => SiteKind::Caller,
                _ => return Err(Undecodable::Kind),
            };
            Ok(SiteEntry {
                kind,
                bucket: u32_at(bytes, at + 4),
                key: u64_at(bytes, at + 8),
                device: u64_at(bytes, at + 16),
                cpu_ns: u64_at(bytes, at + 24),
                backend_ns: u64_at(bytes, at + 32),
                races: u64_at(bytes, at + 40),
            })
        })
        .collect()
}

/// The stored `(cpu_ns, backend_ns, races)` for `kind`'s `key` at `bucket` on
/// `device`, from this host's site file.
pub(crate) fn stored_times(kind: SiteKind, key: u64, device: u64, bucket: u32) -> Option<(u64, u64, u64)> {
    stored_times_in(&calibration_dir()?, kind, key, device, bucket)
}

fn stored_times_in(
    dir: &Path,
    kind: SiteKind,
    key: u64,
    device: u64,
    bucket: u32,
) -> Option<(u64, u64, u64)> {
    let stamp_hash = HostStamp::detect().hash();
    let entries = read_sites(&site_path(dir, stamp_hash), stamp_hash);
    find(&entries, kind, key, device, bucket).map(|e| (e.cpu_ns, e.backend_ns, e.races))
}

/// What a write of the site file did.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Stored {
    /// The entries are in the file.
    Written,
    /// Another holder has the table's writer lease, or another thread of
    /// this copy is writing; nothing was written.
    Held,
    /// The write failed and the failure was reported; nothing was written.
    Failed,
}

/// Set while a thread of this copy of the crate writes the site file.
static WRITING: AtomicBool = AtomicBool::new(false);

/// Clears [`WRITING`] when the write it guards ends, unwinding included.
struct Writing;

impl Drop for Writing {
    fn drop(&mut self) {
        WRITING.store(false, Ordering::Release);
    }
}

/// Merge `entries` into this host's site file under the table's writer
/// lease. The lease is taken only when no holder in this process has it,
/// since the first of a process's holders to drop releases it for all.
pub(crate) fn store_entries(entries: &[SiteEntry]) -> Stored {
    let Some(dir) = calibration_dir() else {
        notice!("flynnel: no calibration directory is configured, so measured placement is not stored");
        return Stored::Failed;
    };
    if WRITING.swap(true, Ordering::Acquire) {
        return Stored::Held;
    }
    let _writing = Writing;
    store_in(&dir, entries)
}

fn store_in(dir: &Path, entries: &[SiteEntry]) -> Stored {
    let store = match CalibrationStore::open_or_create(dir, &HostStamp::detect()) {
        Ok(store) => store,
        Err(err) => {
            notice!(
                "flynnel: the calibration table under {} is unusable ({err:?}), so measured placement \
                 is not stored",
                dir.display()
            );
            return Stored::Failed;
        }
    };
    let writer = match store.try_acquire_writer() {
        Ok(writer) => writer,
        Err(StoreError::WriterActive) => return Stored::Held,
        Err(err) => {
            notice!("flynnel: the calibration lease failed ({err:?}), so measured placement is not stored");
            return Stored::Failed;
        }
    };
    writer.beat();
    let stamp_hash = store.stamp_hash();
    let path = site_path(dir, stamp_hash);
    let merged = entries
        .iter()
        .fold(read_sites(&path, stamp_hash), |all, entry| with_entry(all, *entry));
    match write_sites(&path, stamp_hash, &merged, || writer.beat()) {
        Ok(()) => Stored::Written,
        Err(err) => {
            notice!(
                "flynnel: the site file {} could not be written ({err}), so measured placement is not \
                 stored",
                path.display()
            );
            Stored::Failed
        }
    }
}

/// The writer thread, stored by the thread itself before its first pass.
static WRITER: AtomicPtr<std::thread::Thread> = AtomicPtr::new(core::ptr::null_mut());

/// Set once a thread has begun starting the writer.
static WRITER_STARTED: AtomicBool = AtomicBool::new(false);

/// Set from a bucket left for the writer until the writer's next pass
/// begins; only the bucket that sets it wakes the writer.
static PENDING: AtomicBool = AtomicBool::new(false);

/// Wake the writer thread for a bucket just left for it, starting the
/// thread the first time.
fn wake_writer() {
    if PENDING.load(Ordering::SeqCst) || PENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let writer = WRITER.load(Ordering::SeqCst);
    if !writer.is_null() {
        // SAFETY: the writer stores a leaked `Thread` once and never frees
        // it.
        unsafe { &*writer }.unpark();
        return;
    }
    if !WRITER_STARTED.swap(true, Ordering::SeqCst) {
        let spawned = std::thread::Builder::new()
            .name("flynnel-site-writer".to_string())
            .spawn(writer_loop);
        if let Err(e) = spawned {
            notice!(
                "flynnel: the site writer thread could not start ({e}), so reprobe races in this \
                 process are not stored"
            );
        }
    }
}

/// Write every bucket left for the writer, at most once per
/// [`WRITE_INTERVAL`], parking while none is left.
fn writer_loop() {
    WRITER.store(Box::into_raw(Box::new(std::thread::current())), Ordering::SeqCst);
    loop {
        PENDING.store(false, Ordering::SeqCst);
        if crate::sched::call_site::store_waiting_sites() == Stored::Held {
            PENDING.store(true, Ordering::SeqCst);
        }
        std::thread::sleep(WRITE_INTERVAL);
        if !PENDING.load(Ordering::SeqCst) {
            std::thread::park();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(kind: SiteKind, key: u64, device: u64, bucket: u32, cpu_ns: u64) -> SiteEntry {
        SiteEntry { kind, key, device, bucket, cpu_ns, backend_ns: 1_000_000, races: 2 }
    }

    fn fresh_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("flynnel-site-store-{name}-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("a leftover test directory can be cleared");
        }
        std::fs::create_dir_all(&dir).expect("a test directory can be made");
        dir
    }

    #[test]
    fn entries_round_trip_and_one_site_device_and_bucket_is_replaced_in_place() {
        let dir = fresh_dir("round-trip");
        let path = site_path(&dir, 0xFEED);
        assert!(read_sites(&path, 0xFEED).is_empty(), "no file holds no sites");
        let entries = with_entry(Vec::new(), entry(SiteKind::Caller, 1, 7, 20, 500_000));
        let entries = with_entry(entries, entry(SiteKind::Caller, 2, 7, 20, 600_000));
        let entries = with_entry(entries, entry(SiteKind::Caller, 1, 7, 20, 450_000));
        assert_eq!(entries.len(), 2, "the same site, device and bucket is replaced");
        write_sites(&path, 0xFEED, &entries, || {}).expect("the file is written");
        let back = read_sites(&path, 0xFEED);
        assert_eq!(back, entries);
        assert_eq!(find(&back, SiteKind::Caller, 1, 7, 20).map(|e| e.cpu_ns), Some(450_000));
        assert_eq!(find(&back, SiteKind::Caller, 1, 8, 20), None, "another device's entry is not this one");
        assert_eq!(find(&back, SiteKind::Caller, 1, 7, 21), None, "nor another bucket's");
        assert_eq!(find(&back, SiteKind::Location, 1, 7, 20), None, "nor a location with the same key");
        assert!(read_sites(&path, 0xBEEF).is_empty(), "a file read for another stamp holds nothing");
        std::fs::remove_dir_all(&dir).expect("the test directory can be removed");
    }

    #[test]
    fn bytes_that_are_not_this_builds_site_file_say_why() {
        let good = encode(9, &[entry(SiteKind::Location, 1, 2, 3, 4)]);
        assert_eq!(decode(&good, 9).map(|e| e.len()), Ok(1));
        assert_eq!(decode(&good[..HEADER_BYTES - 1], 9), Err(Undecodable::Short));
        assert_eq!(decode(&good[..good.len() - 1], 9), Err(Undecodable::Length));
        assert_eq!(decode(&good, 10), Err(Undecodable::Stamp));
        let mut other_format = good.clone();
        other_format[8] = other_format[8].wrapping_add(1);
        assert_eq!(decode(&other_format, 9), Err(Undecodable::Version));
        let mut no_kind = good.clone();
        no_kind[HEADER_BYTES] = 0;
        assert_eq!(decode(&no_kind, 9), Err(Undecodable::Kind));
        assert_eq!(decode(b"not a site file, not even close", 9), Err(Undecodable::Magic));
    }

    #[test]
    fn a_store_merges_into_the_file_the_next_read_seeds_from() {
        let dir = fresh_dir("merge");
        let first = entry(SiteKind::Caller, 0x5157, 3, 12, 400_000);
        let second = entry(SiteKind::Location, 0x5157, 3, 12, 900_000);
        assert_eq!(store_in(&dir, &[first]), Stored::Written);
        assert_eq!(store_in(&dir, &[second]), Stored::Written);
        assert_eq!(
            stored_times_in(&dir, SiteKind::Caller, 0x5157, 3, 12),
            Some((400_000, 1_000_000, 2)),
            "the second store kept the first's entry"
        );
        assert_eq!(stored_times_in(&dir, SiteKind::Location, 0x5157, 3, 12), Some((900_000, 1_000_000, 2)));
        assert_eq!(stored_times_in(&dir, SiteKind::Caller, 0x5157, 4, 12), None);
        std::fs::remove_dir_all(&dir).expect("the test directory can be removed");
    }

    #[test]
    fn a_store_refuses_a_lease_its_own_process_holds() {
        let dir = fresh_dir("lease");
        let table = CalibrationStore::open_or_create(&dir, &HostStamp::detect()).expect("the table opens");
        let held = table.try_acquire_writer().expect("the lease is free in a fresh directory");
        assert_eq!(
            store_in(&dir, &[entry(SiteKind::Caller, 1, 0, 5, 100)]),
            Stored::Held,
            "a store that took the lease beside this holder would release it when it ended"
        );
        drop(held);
        assert_eq!(store_in(&dir, &[entry(SiteKind::Caller, 1, 0, 5, 100)]), Stored::Written);
        drop(table);
        std::fs::remove_dir_all(&dir).expect("the test directory can be removed");
    }

    #[test]
    fn a_bucket_is_looked_up_once_and_a_left_bucket_is_taken_with_its_device() {
        let slots = SiteSlots::named(SiteKind::Caller, 9);
        assert_eq!(slots.name(), Some((SiteKind::Caller, 9)));
        assert!(slots.first_ask(12));
        assert!(!slots.first_ask(12), "a bucket reads the file once");
        assert!(slots.first_ask(13), "another bucket has its own first lookup");
        slots.device[3].store(77, Ordering::Relaxed);
        slots.leave_again(3);
        slots.device[39].store(78, Ordering::Relaxed);
        slots.leave_again(39);
        assert_eq!(slots.take_waiting().collect::<Vec<_>>(), vec![(3, 77), (39, 78)]);
        assert_eq!(slots.take_waiting().count(), 0, "taken buckets wait no longer");
        assert_eq!(SiteSlots::unnamed().name(), None);
    }
}
