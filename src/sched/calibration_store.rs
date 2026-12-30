//! Per-host persistence of measured dispatch costs and device
//! capabilities, in a memory-mapped file shared by every process on the
//! host.
//!
//! Calibration is measured, and a measurement costs time and is only as
//! good as the host was quiet. A process that finds a table for its own
//! host reads it and measures nothing; one that does not takes the
//! writer lease beside it, measures, and publishes. The table is keyed
//! by a [`HostStamp`], so a different CPU, a different core count or a
//! different probe set is a different table rather than a stale one.
//!
//! The directory is `FLYNNEL_CALIBRATION_DIR` when set, otherwise
//! `%LOCALAPPDATA%\flynnel\calibration` on Windows and
//! `$XDG_CACHE_HOME/flynnel/calibration` or `~/.cache/flynnel/calibration`
//! elsewhere. A run that measures while the host is busy sets it to a
//! throwaway path; see [`calibration_dir`].
//!
//! # Layout
//!
//! ```text
//! +-------------------------------+
//! | Header  (64 bytes, aligned)   |  magic, versions, SeqLock,
//! |                               |  writer pid, last beat, stamp
//! +-------------------------------+
//! | CpuCalibration (64 bytes)     |  the three dispatch thresholds
//! +-------------------------------+
//! | AccelCalibration * MAX_ACCEL  |  one per device, 64 bytes each
//! +-------------------------------+
//! | CpuCalibration (64 bytes)     |  the challenger: the latest draw
//! |                               |  an unconfirmed record refused
//! +-------------------------------+
//! ```
//!
//! # What makes a read safe
//!
//! The magic is written last, after every other field is in place, so a
//! process attaching to a region another process is still laying out
//! sees a zero magic and waits rather than reading an unwritten record
//! as real.
//!
//! Readers take the record under a SeqLock: the writer raises
//! `seq_version` to an odd value before touching the payload and to the
//! next even value after, and a reader that observes an odd version, or
//! a different version either side of its copy, retries. So a record is
//! never half old and half new.
//!
//! The writer lease admits one holder at a time, a second thread or a
//! second linked copy of the crate in the holder's own process included.
//! A writer that dies holding it leaves its pid in the header and stops
//! beating, and a later writer takes the lease from a holder whose last
//! beat is more than [`LEASE_STALE_NS`] old. That is longer than any
//! hold, so a live holder is never taken over, and one killed process
//! does not stop every later start on the host from storing what it
//! measures.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use memmap2::{MmapMut, MmapOptions};

use crate::sched::k_gating::KGating;

/// ASCII "FLCB" then a layout byte. A file whose first eight bytes are
/// anything else is not this table.
pub const CALIBRATION_MAGIC: u64 = 0x464C_4342_0000_0001;

/// Raising this changes every host stamp, so the next start on any host
/// measures again. Raise it whenever a stored field changes meaning.
///
/// It is also the only way to replace a confirmed record when no later
/// draw is cheaper. An unconfirmed record is replaced by a costlier draw
/// taken with more core time, and by a pair of later draws that agree
/// with each other, but a confirmed record is the cheapest dispatch cost
/// seen for its stamp, so a spuriously fast reading that a second one
/// agreed with is kept for the life of the stamp: nothing later can be
/// cheaper than a wrong floor.
pub const LAYOUT_VERSION: u32 = 13;

/// Devices a table records. A host with more reports the first
/// [`MAX_ACCEL`] and the rest go unrecorded rather than overflowing.
pub const MAX_ACCEL: usize = 8;

/// How old a holder's last beat may be before another
/// writer takes the lease. A hold is a record's publish or a site-file
/// rewrite, microseconds to milliseconds, so a live holder is never this
/// stale. A beat later than now was taken before the host's monotonic
/// clock restarted at a boot, and counts as stale.
pub const LEASE_STALE_NS: u64 = 30_000_000_000;

/// No process holds the writer lease.
pub const NO_WRITER: u32 = 0;

/// Disagreement between two draws of one host, in parts per thousand of
/// their mean dispatch median, above which they have not confirmed each
/// other and the stored record stays provisional.
///
/// On a quiet 12-core host, twenty pairs: dispatch medians 0 to 206
/// apart, median 74. The within-draw spread over those same forty draws
/// ran 273 to 7429, median 1136.
pub const PROVISIONAL_SPREAD_PER_MILLE: u32 = 250;

/// Most one launch median may be times another of the same device and
/// still agree. Idle probes read up to 12.4x; contended re-measures 63x.
pub const ACCEL_LAUNCH_AGREEMENT_RATIO: u64 = 27;

/// Most two round-trip medians may differ, per mille of their mean, and
/// still agree. Idle drift is up to 451.
pub const ACCEL_RTT_AGREEMENT_PER_MILLE: u64 = 500;

/// FNV-1a over bytes. The stamp hashes a short canonical string, so the
/// only property needed is that different strings differ.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// What makes two starts the same host for calibration purposes.
///
/// Every field changes the numbers a probe would produce. The core
/// counts are in because the dispatch cost is a property of the pool,
/// and the pool is sized from them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostStamp {
    /// CPUID leaf 0 vendor string, or `unknown` off x86_64.
    pub vendor: String,
    /// CPUID leaf 1 EAX: stepping, model, family and their extensions.
    pub cpuid_signature: u32,
    /// Architecture the binary was built for.
    pub arch: &'static str,
    /// Operating system the binary was built for.
    pub os: &'static str,
    /// Always-active workers: one per physical core under the default
    /// sizing.
    pub primary_workers: u32,
    /// Every worker thread, SMT siblings among them.
    pub total_workers: u32,
    /// Layout and probe-set version.
    pub layout_version: u32,
}

impl HostStamp {
    /// The stamp of the running host. The worker counts are the running
    /// pool's, or, where this copy of the crate has not started one, the
    /// counts the pool's sizing rule gives; reading the stamp starts
    /// nothing.
    pub fn detect() -> Self {
        let (primary_workers, total_workers) = crate::sched::arena::worker_counts();
        let (vendor, cpuid_signature) = cpuid_identity();
        Self {
            vendor,
            cpuid_signature,
            arch: std::env::consts::ARCH,
            os: std::env::consts::OS,
            primary_workers: primary_workers as u32,
            total_workers: total_workers as u32,
            layout_version: LAYOUT_VERSION,
        }
    }

    /// The string the file name hashes.
    pub fn canonical(&self) -> String {
        format!(
            "vendor={};sig={:#010x};arch={};os={};primary={};total={};v={}",
            self.vendor,
            self.cpuid_signature,
            self.arch,
            self.os,
            self.primary_workers,
            self.total_workers,
            self.layout_version,
        )
    }

    /// FNV-1a of [`canonical`](Self::canonical).
    pub fn hash(&self) -> u64 {
        fnv1a_64(self.canonical().as_bytes())
    }
}

#[cfg(target_arch = "x86_64")]
fn cpuid_identity() -> (String, u32) {
    use std::arch::x86_64::__cpuid_count;
    // Miri runs no CPUID.
    if cfg!(miri) {
        return (String::from("miri"), 0);
    }
    // Leaves 0 and 1 are architectural on every x86_64 part, so both
    // reads are defined on any host this branch compiles for.
    let (leaf0, leaf1) = (__cpuid_count(0, 0), __cpuid_count(1, 0));
    let mut bytes = [0u8; 12];
    bytes[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    bytes[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    bytes[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor = String::from_utf8_lossy(&bytes)
        .trim_end_matches('\0')
        .to_string();
    (vendor, leaf1.eax)
}

#[cfg(not(target_arch = "x86_64"))]
fn cpuid_identity() -> (String, u32) {
    ("unknown".to_string(), 0)
}

/// The three measured dispatch thresholds, with what the measurement
/// was worth.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct CpuCalibration {
    /// The pool's cost of one dispatch.
    pub dispatch_cost_ns: u64,
    /// Total work below which a dispatch collapses to the caller.
    pub collapse_threshold_ns: u64,
    /// Total work below which the wake path costs more than polling.
    pub jec_wake_threshold_ns: u64,
    /// Seconds since the Unix epoch at which this was measured.
    pub measured_unix_s: u64,
    /// Spread of the calibration's own samples in parts per thousand of
    /// their median. A record above [`PROVISIONAL_SPREAD_PER_MILLE`]
    /// was taken on a busy host.
    pub spread_per_mille: u32,
    /// Samples the spread was computed from.
    pub samples: u32,
    /// Share of the measuring thread's interval spent on a core, in
    /// parts per mille, or [`OCCUPANCY_UNRECORDED`] where the platform
    /// reports no thread clock.
    ///
    /// The spread says whether the samples agreed with each other. It
    /// cannot say whether they agreed on the wrong number, which is what
    /// a draw taken while a neighbor was using half the machine produces:
    /// every sample slow, and slow by about the same amount. This is the
    /// figure that separates those. It is compared, never checked against a
    /// cutoff: an unconfirmed record refuses a dearer draw only when its
    /// own draw got at least as much core time.
    pub occupancy_per_mille: u32,
    /// Independent draws of this host whose dispatch median agreed with
    /// this record's, to within [`PROVISIONAL_SPREAD_PER_MILLE`].
    ///
    /// Zero makes the record provisional: stored, so the next draw has
    /// something to agree with, and not served, because one draw cannot
    /// say whether its own median reproduces.
    pub confirmations: u32,
    /// The K_gating calibration's winner on this host, or
    /// [`GATING_UNRECORDED`].
    pub gating: u32,
    _pad: [u8; 12],
}

/// No K_gating winner was stored with this record.
pub const GATING_UNRECORDED: u32 = 0;
const GATING_PER_SLOT: u32 = 1;
const GATING_COUNTER_ONLY: u32 = 2;

/// No thread clock on this platform, so nothing was recorded.
///
/// Distinct from zero, which is the share a thread that never got to a
/// core genuinely reports. A record that could not be measured must not
/// sort as the worst-drawn one.
pub const OCCUPANCY_UNRECORDED: u32 = u32::MAX;

impl CpuCalibration {
    /// A record stamped with the current time.
    ///
    /// `spread_per_mille` comes from
    /// [`crate::sched::par_iter::sample_spread_per_mille`] over the
    /// samples the median was taken from, and sets whether this
    /// is used as the host's calibration or as one loaded reading of it.
    ///
    /// `occupancy_per_mille` is `None` where the platform reports no
    /// thread clock, which is stored as [`OCCUPANCY_UNRECORDED`] rather
    /// than as a share, so a record nobody could measure does not sort
    /// beneath one measured on a saturated host.
    pub fn new(
        dispatch_cost_ns: u64,
        collapse_threshold_ns: u64,
        jec_wake_threshold_ns: u64,
        spread_per_mille: u32,
        samples: u32,
        occupancy_per_mille: Option<u32>,
    ) -> Self {
        Self {
            dispatch_cost_ns,
            collapse_threshold_ns,
            jec_wake_threshold_ns,
            measured_unix_s: now_unix_s(),
            spread_per_mille,
            samples,
            occupancy_per_mille: occupancy_per_mille.unwrap_or(OCCUPANCY_UNRECORDED),
            // Raised only where two records are present.
            confirmations: 0,
            gating: GATING_UNRECORDED,
            _pad: [0; 12],
        }
    }

    /// This record with `gating` as the host's K_gating winner. An
    /// `Auto` has no winner to store and records none.
    pub fn with_gating(mut self, gating: KGating) -> Self {
        self.gating = match gating {
            KGating::PerSlot => GATING_PER_SLOT,
            KGating::CounterOnly => GATING_COUNTER_ONLY,
            KGating::Auto => GATING_UNRECORDED,
        };
        self
    }

    /// The K_gating winner stored with this record, if one was.
    pub fn stored_gating(&self) -> Option<KGating> {
        match self.gating {
            GATING_PER_SLOT => Some(KGating::PerSlot),
            GATING_COUNTER_ONLY => Some(KGating::CounterOnly),
            _ => None,
        }
    }

    /// The share of the machine this record's draw actually got, or
    /// `None` where the platform could not measure it.
    pub fn occupancy(&self) -> Option<u32> {
        match self.occupancy_per_mille {
            OCCUPANCY_UNRECORDED => None,
            share => Some(share),
        }
    }

    /// Whether this record reproduces well enough to be used as the
    /// host's calibration rather than as one reading of it.
    ///
    /// Reproducibility is a property of two draws. No statistic over a
    /// single draw's samples substitutes: `spread_per_mille` is the
    /// range of nine, which one scheduling hiccup sets, and it falls
    /// under load as every sample slows together.
    pub fn is_trustworthy(&self) -> bool {
        self.samples > 0 && self.confirmations > 0
    }
}

/// What kind of device an [`AccelCalibration`] describes.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccelKind {
    /// The slot holds no device.
    None = 0,
    /// A CUDA device.
    Cuda = 1,
    /// A device accessed through the GPU-peer shared region.
    GpuPeer = 2,
}

/// The doorbell handshake completed and was measured.
pub const ACCEL_DOORBELL_OK: u32 = 1 << 0;
// Bits 1 and 2 of the flags word are unassigned.

/// The segmented-wave costs measured on one device at one team size.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WaveCostRecord {
    /// Team size the costs were measured at.
    pub width: u32,
    /// Cost of one cross-block generation barrier, ns.
    pub barrier_ns: u64,
    /// Host round trip of a wave slice apart from its segments, ns.
    pub fixed_ns: u64,
    /// Substrate cost of one segment, ps.
    pub segment_ps: u64,
    /// Fixed cost of one rebalance apart from the ids it moves, ns.
    pub rebalance_fixed_ns: u64,
    /// Rebalance cost of moving one pending id, ps.
    pub copy_ps_per_id: u64,
    /// First-barrier wait of a coupled slice, ns.
    pub skew_ns: u32,
    /// Longest generation of the calibration waves, ns.
    pub generation_ns: u64,
}

/// One device's capabilities and the timings measured against it.
///
/// The capability fields are read from the driver and do not vary with
/// what else is running. The timing fields are measured and do.
///
/// The fields mirror what the GPU peer already measures at every init:
/// a doorbell round trip at three points of its distribution, the
/// cross-device clock error, the visibility bound derived from them,
/// and a launch-and-synchronize baseline the doorbell path is competing
/// against.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AccelCalibration {
    /// [`AccelKind`] as its discriminant; `None` marks an unused slot.
    pub kind: u32,
    /// Device ordinal as the driver enumerates it.
    pub ordinal: u32,
    /// Compute capability, major times ten plus minor.
    pub capability: u32,
    /// Multiprocessor count.
    pub multiprocessors: u32,
    /// Peak clock in kHz.
    pub clock_khz: u32,
    /// Device memory in mebibytes.
    pub memory_mib: u32,
    /// `ACCEL_*` capability bits.
    pub flags: u32,
    /// Spread of the round-trip distribution in parts per thousand of
    /// its median, on the same scale as
    /// [`CpuCalibration::spread_per_mille`]. It gates nothing.
    pub spread_per_mille: u32,
    /// Doorbell round trip, minimum observed.
    pub rtt_min_ns: u64,
    /// Doorbell round trip, median.
    pub rtt_median_ns: u64,
    /// Doorbell round trip, 99th percentile.
    pub rtt_p99_ns: u64,
    /// One-way visibility bound.
    pub one_way_ns: u64,
    /// Cross-device clock alignment error.
    pub clock_err_ns: u64,
    /// Unassigned, written as zero; it is there so the stored layout's
    /// offsets do not move.
    _unassigned: u64,
    /// Kernel launch and synchronize baseline.
    pub launch_ns: u64,
    /// Team size the wave costs below were measured at; 0 when none have
    /// been recorded.
    pub wave_width: u32,
    /// First-barrier wait of a coupled slice at `wave_width`, ns.
    pub wave_skew_ns: u32,
    /// Cost of one cross-block generation barrier at `wave_width`, ns.
    pub wave_barrier_ns: u64,
    /// Host round trip of a wave slice apart from its segments, ns.
    pub wave_fixed_ns: u64,
    /// Substrate cost of one segment, ps.
    pub wave_segment_ps: u64,
    /// Rebalance cost of moving one pending id, ps.
    pub wave_copy_ps_per_id: u64,
    /// Longest generation of the calibration waves, ns.
    pub wave_generation_ns: u64,
    /// Fixed cost of one rebalance at `wave_width` apart from the ids it
    /// moves, ns.
    pub wave_rebalance_fixed_ns: u64,
    /// Later inits on this device that agreed with this record.
    pub confirmations: u32,
    _pad: [u8; 44],
}

impl Default for AccelCalibration {
    fn default() -> Self {
        Self {
            kind: AccelKind::None as u32,
            ordinal: 0,
            capability: 0,
            multiprocessors: 0,
            clock_khz: 0,
            memory_mib: 0,
            flags: 0,
            spread_per_mille: 0,
            rtt_min_ns: 0,
            rtt_median_ns: 0,
            rtt_p99_ns: 0,
            one_way_ns: 0,
            clock_err_ns: 0,
            _unassigned: 0,
            launch_ns: 0,
            wave_width: 0,
            wave_skew_ns: 0,
            wave_barrier_ns: 0,
            wave_fixed_ns: 0,
            wave_segment_ps: 0,
            wave_copy_ps_per_id: 0,
            wave_generation_ns: 0,
            wave_rebalance_fixed_ns: 0,
            confirmations: 0,
            _pad: [0; 44],
        }
    }
}

impl AccelCalibration {
    /// A device record nothing has agreed with yet.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: AccelKind,
        ordinal: u32,
        capability: u32,
        multiprocessors: u32,
        clock_khz: u32,
        memory_mib: u32,
        flags: u32,
        rtt_min_ns: u64,
        rtt_median_ns: u64,
        rtt_p99_ns: u64,
        one_way_ns: u64,
        clock_err_ns: u64,
        launch_ns: u64,
    ) -> Self {
        let spread_per_mille = crate::sched::par_iter::sample_spread_per_mille(&[
            rtt_min_ns,
            rtt_median_ns,
            rtt_p99_ns,
        ]);
        Self {
            kind: kind as u32,
            ordinal,
            capability,
            multiprocessors,
            clock_khz,
            memory_mib,
            flags,
            spread_per_mille,
            rtt_min_ns,
            rtt_median_ns,
            rtt_p99_ns,
            one_way_ns,
            clock_err_ns,
            _unassigned: 0,
            launch_ns,
            wave_width: 0,
            wave_skew_ns: 0,
            wave_barrier_ns: 0,
            wave_fixed_ns: 0,
            wave_segment_ps: 0,
            wave_copy_ps_per_id: 0,
            wave_generation_ns: 0,
            wave_rebalance_fixed_ns: 0,
            confirmations: 0,
            _pad: [0; 44],
        }
    }

    /// Whether this slot describes a device.
    pub fn is_present(&self) -> bool {
        self.kind != AccelKind::None as u32
    }

    /// Whether a later init has agreed with this record.
    pub fn is_trustworthy(&self) -> bool {
        self.is_present() && self.confirmations > 0
    }

    /// Whether a capability bit is set.
    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    /// This record with `wave` as its wave costs.
    pub fn with_wave(mut self, wave: WaveCostRecord) -> Self {
        self.wave_width = wave.width;
        self.wave_barrier_ns = wave.barrier_ns;
        self.wave_fixed_ns = wave.fixed_ns;
        self.wave_segment_ps = wave.segment_ps;
        self.wave_copy_ps_per_id = wave.copy_ps_per_id;
        self.wave_skew_ns = wave.skew_ns;
        self.wave_rebalance_fixed_ns = wave.rebalance_fixed_ns;
        self.wave_generation_ns = wave.generation_ns;
        self
    }

    /// The wave costs this record has, when any have been recorded.
    pub fn wave(&self) -> Option<WaveCostRecord> {
        if self.wave_width == 0 {
            return None;
        }
        Some(WaveCostRecord {
            width: self.wave_width,
            barrier_ns: self.wave_barrier_ns,
            fixed_ns: self.wave_fixed_ns,
            segment_ps: self.wave_segment_ps,
            copy_ps_per_id: self.wave_copy_ps_per_id,
            skew_ns: self.wave_skew_ns,
            rebalance_fixed_ns: self.wave_rebalance_fixed_ns,
            generation_ns: self.wave_generation_ns,
        })
    }
}

/// The mapped file's header. Every multi-process field is atomic; the
/// rest are written once while the magic is still zero.
#[repr(C, align(64))]
struct Header {
    /// [`CALIBRATION_MAGIC`] once the region is complete, zero while it
    /// is being laid out.
    magic: u64,
    /// [`LAYOUT_VERSION`] of the writer.
    layout_version: u32,
    /// `size_of::<CpuCalibration>()`, so a reader refuses a region laid
    /// out by a build whose record is a different size.
    record_bytes: u32,
    /// SeqLock: odd while a writer is in the payload, even otherwise.
    seq_version: AtomicU32,
    /// Pid of the process holding the writer lease, or [`NO_WRITER`].
    writer_pid: AtomicU32,
    /// When the holder last beat, in nanoseconds of [`host_clock_ns`]. A
    /// holder whose beat is more than [`LEASE_STALE_NS`] old is taken over.
    beat_ns: AtomicU64,
    /// [`HostStamp::hash`] this table was measured for.
    stamp_hash: u64,
    /// Devices described in the accelerator array.
    accel_count: AtomicU32,
    _pad: [u8; 20],
}

/// Bytes the mapped region occupies.
const FILE_SIZE: usize = size_of::<Header>()
    + size_of::<CpuCalibration>()
    + MAX_ACCEL * size_of::<AccelCalibration>()
    + size_of::<CpuCalibration>();

/// Where the challenger record starts, after the device array.
const CHALLENGER_OFFSET: usize =
    size_of::<Header>() + size_of::<CpuCalibration>() + MAX_ACCEL * size_of::<AccelCalibration>();

/// What went wrong getting to the table. Every variant leaves the caller
/// able to measure for itself, which is what it would have done without
/// a table at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    /// The file exists but was not laid out by this build.
    LayoutMismatch,
    /// The table belongs to a different host stamp.
    StampMismatch,
    /// Another process holds the writer lease and is beating.
    WriterActive,
    /// The filesystem refused.
    Io(io::ErrorKind),
}

impl From<io::Error> for StoreError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.kind())
    }
}

/// The calibration directory, from `FLYNNEL_CALIBRATION_DIR` or the
/// per-user cache location. Not created here. In this crate's own unit
/// tests the default is a temporary directory per test process, so no run
/// reads a table or a site another run stored.
///
/// A test suite, a gate or anything else running while the host is busy
/// should point this at a throwaway path of its own. Such a run
/// measures under its own load, and the trust check passes more readily
/// for a contended draw, whose samples agree because they were all
/// slowed together, so the draw likeliest to be published is the one
/// least worth publishing. A directory per run keeps it out of the
/// shared table, and the record it leaves behind is what that run
/// routed on.
pub fn calibration_dir() -> Option<PathBuf> {
    // Miri creates no folders and maps no files.
    if cfg!(miri) {
        return None;
    }
    if let Some(dir) = std::env::var_os("FLYNNEL_CALIBRATION_DIR") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(test) {
        return Some(std::env::temp_dir().join(format!(
            "flynnel-test-calibration-{}-{:x}",
            std::process::id(),
            process_nonce()
        )));
    }
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("flynnel").join("calibration"))
    }
    #[cfg(not(windows))]
    {
        if let Some(x) = std::env::var_os("XDG_CACHE_HOME") {
            return Some(PathBuf::from(x).join("flynnel").join("calibration"));
        }
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".cache").join("flynnel").join("calibration"))
    }
}

/// The K_gating winner this host's table holds, read without measuring
/// anything, or `None` where no table or no record holds one.
pub(crate) fn stored_gating() -> Option<KGating> {
    let dir = calibration_dir()?;
    match CalibrationStore::open_or_create(&dir, &HostStamp::detect()) {
        Ok(store) => store.read()?.0.stored_gating(),
        Err(e) => {
            notice!(
                "flynnel: the calibration table under {} is unusable ({e:?}); this process \
                 measures its own K_gating winner",
                dir.display()
            );
            None
        }
    }
}

/// A number fixed for the life of this process and unlikely to repeat in
/// a later process given the same pid: the clock in nanoseconds at its
/// first call.
fn process_nonce() -> u64 {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    let seen = NONCE.load(Ordering::Acquire);
    if seen != 0 {
        return seen;
    }
    let since_epoch = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => since,
        Err(before) => before.duration(),
    };
    let fresh = (since_epoch.as_nanos() as u64).max(1);
    match NONCE.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => fresh,
        Err(first) => first,
    }
}

/// The table's path for a stamp.
pub fn table_path(dir: &Path, stamp: &HostStamp) -> PathBuf {
    dir.join(format!("flynnel-{:016x}.cal", stamp.hash()))
}

/// A mapped calibration table for one host stamp.
pub struct CalibrationStore {
    _file: File,
    mmap: MmapMut,
    stamp_hash: u64,
}

// SAFETY: every cross-process field in the header is atomic, and the
// payload is only read or written under the header's SeqLock. The mmap
// handle is Send + Sync per memmap2.
unsafe impl Send for CalibrationStore {}
unsafe impl Sync for CalibrationStore {}

impl CalibrationStore {
    /// Open the table for `stamp`, creating and laying it out when the
    /// path does not yet exist.
    ///
    /// A file laid out by a build with a different record size, or
    /// with another host's stamp, is refused rather than reused:
    /// the numbers in it describe something else.
    pub fn open_or_create(dir: &Path, stamp: &HostStamp) -> Result<Self, StoreError> {
        std::fs::create_dir_all(dir)?;
        let path = table_path(dir, stamp);
        let stamp_hash = stamp.hash();

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        let fresh = file.metadata()?.len() < FILE_SIZE as u64;
        if fresh {
            file.set_len(FILE_SIZE as u64)?;
        }
        // SAFETY: the file is at least FILE_SIZE bytes; the mapping is
        // owned by this struct and outlives every accessor below, none
        // of which forms a reference over a word another process
        // writes except through an atomic.
        let mut mmap = unsafe { MmapOptions::new().len(FILE_SIZE).map_mut(&file)? };

        if fresh {
            // SAFETY: the mapping is FILE_SIZE bytes and this process
            // just created the file, so no other process can be mid-
            // layout in it.
            unsafe { lay_out(mmap.as_mut_ptr(), stamp_hash) };
        } else {
            // SAFETY: the mapping is FILE_SIZE bytes and the header is
            // at offset zero.
            let hdr = unsafe { &*(mmap.as_ptr() as *const Header) };
            if hdr.magic != CALIBRATION_MAGIC
                || hdr.layout_version != LAYOUT_VERSION
                || hdr.record_bytes as usize != size_of::<CpuCalibration>()
            {
                return Err(StoreError::LayoutMismatch);
            }
            if hdr.stamp_hash != stamp_hash {
                return Err(StoreError::StampMismatch);
            }
        }
        Ok(Self { _file: file, mmap, stamp_hash })
    }

    /// The stamp hash this table was laid out for.
    pub fn stamp_hash(&self) -> u64 {
        self.stamp_hash
    }

    /// Discard what this host has measured: publish a zeroed record
    /// with no accelerators, under the writer lease.
    ///
    /// Deliberately not an unlink. Other processes hold this file
    /// mapped; on Windows an open mapping cannot be removed at all,
    /// and on Linux removing it would leave every existing mapping
    /// pointed at a nameless file still serving the very numbers the
    /// call meant to discard. Publishing goes through the same lease
    /// and the same SeqLock every reader already uses, so a reader
    /// racing this sees either the old table or the cleared one and
    /// never a torn mix of both.
    ///
    /// A cleared record reads back with `samples` and `confirmations`
    /// at zero, which is exactly what [`CpuCalibration::is_trustworthy`]
    /// tests, so nothing serves from it and the next draw has a clean
    /// slate to be confirmed against.
    ///
    /// Fails rather than waits when another process holds the lease:
    /// clearing a table someone is mid-way through publishing into is
    /// a race whichever order it resolves in, and the caller is better
    /// told to try again.
    pub fn clear(&self) -> Result<(), StoreError> {
        let guard = self.try_acquire_writer()?;
        guard.publish_with_challenger(&CpuCalibration::default(), &CpuCalibration::default(), &[]);
        Ok(())
    }

    fn header(&self) -> &Header {
        // SAFETY: the mapping is FILE_SIZE bytes and the header is at
        // offset zero, laid out by `lay_out` before the magic was
        // published.
        unsafe { &*(self.mmap.as_ptr() as *const Header) }
    }

    fn cpu_ptr(&self) -> *const CpuCalibration {
        // SAFETY: the CPU record follows the header within the mapping.
        unsafe { self.mmap.as_ptr().add(size_of::<Header>()) as *const CpuCalibration }
    }

    fn accel_ptr(&self, i: usize) -> *const AccelCalibration {
        let off = size_of::<Header>()
            + size_of::<CpuCalibration>()
            + i * size_of::<AccelCalibration>();
        // SAFETY: `i` is below MAX_ACCEL at every call site, so the
        // offset stays inside the mapping.
        unsafe { self.mmap.as_ptr().add(off) as *const AccelCalibration }
    }

    fn challenger_ptr(&self) -> *const CpuCalibration {
        // SAFETY: the challenger is the last record within the mapping.
        unsafe { self.mmap.as_ptr().add(CHALLENGER_OFFSET) as *const CpuCalibration }
    }

    /// Read the CPU record and the devices, retrying while a writer is
    /// in the payload.
    ///
    /// `None` means the read never caught the payload between writers,
    /// not that the table is empty: a fresh table reads back as a
    /// zeroed record, which `is_trustworthy` refuses.
    pub fn read(&self) -> Option<(CpuCalibration, Vec<AccelCalibration>)> {
        self.read_all().map(|(cpu, _, accel)| (cpu, accel))
    }

    /// [`Self::read`] with the challenger, the latest draw an unconfirmed
    /// record refused, taken from the same snapshot. A table holding none
    /// reads back an empty one.
    fn read_all(&self) -> Option<(CpuCalibration, CpuCalibration, Vec<AccelCalibration>)> {
        let hdr = self.header();
        // A writer holds the payload for the length of one memcpy, so a
        // bounded retry is enough; a reader that loses this many races
        // measures for itself rather than spinning.
        for _ in 0..1024 {
            let before = hdr.seq_version.load(Ordering::Acquire);
            if before & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let n = (hdr.accel_count.load(Ordering::Acquire) as usize).min(MAX_ACCEL);
            // SAFETY: both records are inside the mapping and are plain
            // data; the SeqLock check below tells whether what was
            // read is a consistent snapshot.
            let cpu = unsafe { std::ptr::read_volatile(self.cpu_ptr()) };
            let challenger = unsafe { std::ptr::read_volatile(self.challenger_ptr()) };
            let mut accel = Vec::with_capacity(n);
            for i in 0..n {
                accel.push(unsafe { std::ptr::read_volatile(self.accel_ptr(i)) });
            }
            fence(Ordering::Acquire);
            if hdr.seq_version.load(Ordering::Acquire) == before {
                // An empty CPU record is returned rather than hidden: a
                // table may hold devices and no host profile, and
                // reporting nothing would lose them. Whether either
                // half is worth using is for `is_trustworthy` to say,
                // not this function.
                return Some((cpu, challenger, accel));
            }
        }
        None
    }

    /// Take the writer lease, or report [`StoreError::WriterActive`] while
    /// another holder has it: another process, or another thread or linked
    /// copy of the crate in this one, since a process's pid is all the
    /// header records.
    ///
    /// A holder whose last beat is more than [`LEASE_STALE_NS`] old is
    /// taken over: it died holding the lease, and without the takeover no
    /// later start on this host would ever store what it measured.
    pub fn try_acquire_writer(&self) -> Result<WriterGuard<'_>, StoreError> {
        let hdr = self.header();
        let me = std::process::id();
        loop {
            let holder = hdr.writer_pid.load(Ordering::Acquire);
            if holder != NO_WRITER && !beat_is_stale(hdr.beat_ns.load(Ordering::Acquire), host_clock_ns()) {
                return Err(StoreError::WriterActive);
            }
            // The beat goes in before the claim, so a process that sees the
            // new pid sees a fresh beat beside it. Should the claim lose,
            // the beat lands on whoever won it, who is live.
            hdr.beat_ns.store(host_clock_ns(), Ordering::Release);
            if hdr
                .writer_pid
                .compare_exchange(holder, me, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(WriterGuard { store: self });
            }
        }
    }
}

/// Holds the writer lease for as long as it lives. Dropping it releases
/// the lease, including while a panic unwinds, so a failed measurement
/// does not strand the next process.
pub struct WriterGuard<'a> {
    store: &'a CalibrationStore,
}

/// Per-mille disagreement between two draws of the same host, on each
/// of the three dispatch figures, in the order dispatch, collapse,
/// wake.
///
/// Taken against the pair's mean rather than against either record, so
/// the figure does not depend on which of the two is called the
/// incumbent. A figure both draws report as zero disagrees by zero.
///
/// [`draws_agree`] applies one bound to all three, and the publish site
/// reports all three, so a pair that agrees on dispatch and parts
/// company on the thresholds derived from it stays visible.
fn two_draw_disagreement_per_mille(a: &CpuCalibration, b: &CpuCalibration) -> [u64; 3] {
    [
        disagreement_per_mille(a.dispatch_cost_ns, b.dispatch_cost_ns),
        disagreement_per_mille(a.collapse_threshold_ns, b.collapse_threshold_ns),
        disagreement_per_mille(a.jec_wake_threshold_ns, b.jec_wake_threshold_ns),
    ]
}

/// How far apart two readings are, per mille of their mean.
pub(crate) fn disagreement_per_mille(x: u64, y: u64) -> u64 {
    let sum = x.saturating_add(y);
    if sum == 0 {
        return 0;
    }
    x.abs_diff(y).saturating_mul(2_000) / sum
}

/// Whether two launch medians agree: the larger within
/// [`ACCEL_LAUNCH_AGREEMENT_RATIO`] times the smaller.
pub fn launch_agrees(a_ns: u64, b_ns: u64) -> bool {
    a_ns.max(b_ns) <= a_ns.min(b_ns).saturating_mul(ACCEL_LAUNCH_AGREEMENT_RATIO)
}

/// Whether two doorbell round-trip medians of one device agree.
pub fn round_trip_agrees(a_ns: u64, b_ns: u64) -> bool {
    disagreement_per_mille(a_ns, b_ns) <= ACCEL_RTT_AGREEMENT_PER_MILLE
}

impl AccelCalibration {
    /// The record to keep once `offered`, a later init's figures, is set
    /// beside this one. Agreeing figures confirm it and keep the cheaper
    /// launch; otherwise the cheaper record stays, an offered one starting
    /// unconfirmed. Wave costs are kept either way.
    pub fn settled_with(self, offered: AccelCalibration) -> AccelCalibration {
        let launch_ok = launch_agrees(self.launch_ns, offered.launch_ns);
        let rtt_ok = round_trip_agrees(self.rtt_median_ns, offered.rtt_median_ns);
        let (mut kept, confirmations) = if launch_ok && rtt_ok {
            let kept = if offered.launch_ns < self.launch_ns { offered } else { self };
            (kept, self.confirmations.saturating_add(1))
        } else {
            let offered_cheaper = if launch_ok {
                offered.rtt_median_ns < self.rtt_median_ns
            } else {
                offered.launch_ns < self.launch_ns
            };
            if offered_cheaper { (offered, 0) } else { (self, self.confirmations) }
        };
        kept.confirmations = confirmations;
        match self.wave() {
            Some(wave) => kept.with_wave(wave),
            None => kept,
        }
    }
}

/// Whether two draws reproduce each other: all three figures within
/// [`PROVISIONAL_SPREAD_PER_MILLE`], because all three are served.
///
/// On one quiet 12-core host, 42 consecutive pairs agreed on dispatch 40
/// times, on collapse 38 and on wake 37, so requiring the three costs
/// few confirmations; a pair agreeing on dispatch alone published a
/// collapse of 29183 against a 10733 median of the same 43 draws.
fn draws_agree(a: &CpuCalibration, b: &CpuCalibration) -> bool {
    two_draw_disagreement_per_mille(a, b)
        .iter()
        .all(|gap| *gap <= PROVISIONAL_SPREAD_PER_MILLE as u64)
}

/// Agreements the record that ends up stored should have.
///
/// Agreement raises the count whichever record is kept. Otherwise a
/// dearer offer leaves it alone, since load only adds time, and a
/// cheaper one resets it. A zeroed table is not a draw to agree with.
fn confirmations_after(incumbent: &CpuCalibration, offered: &CpuCalibration) -> u32 {
    if incumbent.samples == 0 {
        return 0;
    }
    if draws_agree(incumbent, offered) {
        incumbent.confirmations.saturating_add(1)
    } else if incumbent.dispatch_cost_ns < offered.dispatch_cost_ns {
        incumbent.confirmations
    } else {
        0
    }
}

/// `record` with `confirmations` agreements.
fn with_confirmations(mut record: CpuCalibration, confirmations: u32) -> CpuCalibration {
    record.confirmations = confirmations;
    record
}

/// What the table holds once a draw has been offered against it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Settled {
    /// The record that is kept.
    record: CpuCalibration,
    /// The latest draw an unconfirmed record refused, or an empty record.
    challenger: CpuCalibration,
    /// What happened, for the publish site to say.
    outcome: PublishOutcome,
}

/// The table's next state once `offered`, a fresh draw, meets the stored
/// record `held` and `challenger`, the latest draw an unconfirmed `held`
/// refused.
///
/// A confirmed record is kept while it is the cheaper of the two, with
/// its agreements, and clears the challenger. Load only ever adds time,
/// so the cheapest cost seen for a stamp is the quietest observation of
/// that host: measured on a 12-core host, 16 draws at each level, the
/// dispatch cost read 1300 to 1500 ns idle against 3.2 to 7.0 million
/// saturated, so the ordering needs no threshold. A tie goes to the
/// offer, since the fresher draw describes the host now.
///
/// An unconfirmed record has not reproduced, so it is not taken on cost
/// alone. A draw that agrees with it confirms it. A draw that agrees
/// with the challenger instead replaces it with the cheaper of that
/// pair, confirmed, since a reading that reproduced outranks one that
/// never did. Otherwise it refuses a dearer draw only when its own draw
/// got at least as much core time, never when either draw's core time
/// went unrecorded, and the draw it refuses becomes the challenger.
///
/// Separate from the write so the comparison can be exercised without a
/// mapped file, a writer lease, or the process-wide switch that gates
/// it: a switch read once per process cannot be moved between tests, so
/// a test that needed it on would fix the value for every test after it.
fn settle(held: &CpuCalibration, challenger: &CpuCalibration, offered: &CpuCalibration) -> Settled {
    let empty = CpuCalibration::default();
    let published = |record: CpuCalibration, challenger: CpuCalibration| Settled {
        record,
        challenger,
        outcome: PublishOutcome::Published { confirmations: record.confirmations },
    };
    let kept = |confirmations: u32, challenger: CpuCalibration| Settled {
        record: with_confirmations(*held, confirmations),
        challenger,
        outcome: PublishOutcome::KeptIncumbent {
            incumbent: held.dispatch_cost_ns,
            offered: offered.dispatch_cost_ns,
            confirmations,
        },
    };
    // A table nobody has published reads back zeroed, and a zero
    // dispatch cost would win every comparison forever.
    if held.samples == 0 {
        return published(with_confirmations(*offered, 0), empty);
    }
    let held_cheaper = held.dispatch_cost_ns < offered.dispatch_cost_ns;
    if held.is_trustworthy() || draws_agree(held, offered) {
        let confirmations = confirmations_after(held, offered);
        return if held_cheaper {
            kept(confirmations, empty)
        } else {
            published(with_confirmations(*offered, confirmations), empty)
        };
    }
    if challenger.samples > 0 && draws_agree(challenger, offered) {
        let cheaper = if offered.dispatch_cost_ns <= challenger.dispatch_cost_ns {
            offered
        } else {
            challenger
        };
        let confirmations = challenger.confirmations.saturating_add(1);
        return Settled {
            record: with_confirmations(*cheaper, confirmations),
            challenger: empty,
            outcome: PublishOutcome::Reproduced {
                displaced: held.dispatch_cost_ns,
                kept: cheaper.dispatch_cost_ns,
                confirmations,
            },
        };
    }
    let defends = held_cheaper
        && matches!((held.occupancy(), offered.occupancy()), (Some(h), Some(o)) if h >= o);
    if defends {
        kept(held.confirmations, with_confirmations(*offered, 0))
    } else {
        published(with_confirmations(*offered, 0), *challenger)
    }
}

/// What [`WriterGuard::publish_if_better`] did with the record it was
/// offered.
///
/// A refusal is reported rather than silent. A writer that measured,
/// found the table already better served and wrote nothing has done
/// something worth saying; returning unit would make that identical to
/// having published.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PublishOutcome {
    /// The record was written.
    Published {
        /// Agreements it has. Zero is a provisional record: stored
        /// for the next draw to agree with, and not served.
        confirmations: u32,
    },
    /// The table had a cheaper dispatch cost, and it is kept. Both
    /// figures are nanoseconds. A record with no agreements is kept only
    /// when its draw got at least as much core time, and this draw is
    /// then kept as the challenger.
    KeptIncumbent {
        /// The stored record's dispatch cost.
        incumbent: u64,
        /// This draw's dispatch cost.
        offered: u64,
        /// Agreements the stored record has once this draw is
        /// counted. A draw that is refused on cost can still confirm.
        confirmations: u32,
    },
    /// This draw agreed with the challenger, so the cheaper of the two
    /// replaced a record nothing had agreed with. Costs are nanoseconds.
    Reproduced {
        /// The replaced record's dispatch cost.
        displaced: u64,
        /// The dispatch cost now stored.
        kept: u64,
        /// Agreements the stored record has.
        confirmations: u32,
    },
}

impl WriterGuard<'_> {
    /// Record that the holder is alive now. Taking the lease beats once; a
    /// holder whose hold could near [`LEASE_STALE_NS`] beats as it goes,
    /// so another process can tell a slow holder from a dead one.
    pub fn beat(&self) {
        self.store.header().beat_ns.store(host_clock_ns(), Ordering::Release);
    }

    /// Publish unless the table's record is kept against this draw, by
    /// the rules in [`settle`].
    ///
    /// Orderings between records, never a threshold on one. No cost is
    /// called good or bad and no cutoff separates a contended draw from
    /// a clean one, because the share of free cores is a continuous
    /// property of a host rather than a state it is in. Two records can
    /// still be compared without any of that being settled.
    ///
    /// The spread enters none of it: measured across three load levels,
    /// it moves 1.3x between an idle host and a saturated one and the
    /// interquartile range 1.1x, while the dispatch cost moves by a
    /// factor of thousands. Every dispersion figure tried divides by the
    /// median, and the difference between the conditions is in the
    /// median. Occupancy enters only as one record's figure against
    /// another's, when the cheaper record has not reproduced.
    ///
    /// The table's device records stay unchanged whatever is settled:
    /// this is a CPU draw, and has none of its own.
    pub fn publish_if_better(&self, cpu: &CpuCalibration) -> PublishOutcome {
        // Reported whether or not the refusal is on, because this is the
        // only point in a running process where two draws of one host
        // are both available. Reporting only when the refusal fires would
        // sample the half where the incumbent already won.
        // `samples > 0` because a table that has never been published
        // reads back zeroed, and a zeroed incumbent is not a draw. The
        // gap against it is the formula's maximum on every figure, so a
        // run against fresh directories reported 2000 per mille
        // forty-eight times and looked like a host that agrees with
        // itself about nothing.
        let stored = self.store.read_all();
        if std::env::var_os("FLYNNEL_OCCUPANCY").is_some()
            && let Some((incumbent, _, _)) = &stored
            && incumbent.samples > 0
        {
            let [dispatch, collapse, wake] = two_draw_disagreement_per_mille(incumbent, cpu);
            // The incumbent is the stored record, the host's floor once
            // a draw agrees with it, and what this run cost against it is
            // the load reading the campaign spent its length looking
            // for. It needs no bound: on a 12-core host a saturated draw
            // reads some thousands of times its own floor.
            //
            // The symmetric figure stays beside it because that is what
            // profile_draws_report computes over arbitrary pairs, and a
            // production line that cannot be read against the sweep is
            // two numbers rather than one measurement.
            let floor = incumbent.dispatch_cost_ns.max(1);
            let times_floor = cpu.dispatch_cost_ns as f64 / floor as f64;
            notice!(
                "flynnel: this draw costs {times_floor:.1}x the cheapest seen for this stamp \
                 ({} against {} ns); two draws disagree by {dispatch},{collapse},{wake} per \
                 mille on dispatch,collapse,wake; incumbent spread {} occupancy {:?}, \
                 offered spread {} occupancy {:?}",
                cpu.dispatch_cost_ns,
                incumbent.dispatch_cost_ns,
                incumbent.spread_per_mille,
                incumbent.occupancy(),
                cpu.spread_per_mille,
                cpu.occupancy(),
            );
        }
        if crate::sched::levers::calibration_refusal()
            && let Some((held, challenger, held_accel)) = &stored
        {
            let settled = settle(held, challenger, cpu);
            // A draw refused on cost can still confirm or become the
            // challenger, so what moved is written back. Every write
            // includes the stored devices: `write_payload` takes the device
            // count from what it is passed.
            let moved = match settled.outcome {
                PublishOutcome::KeptIncumbent { .. } => {
                    settled.record != *held || settled.challenger != *challenger
                }
                _ => true,
            };
            if moved {
                self.publish_with_challenger(&settled.record, &settled.challenger, held_accel);
            }
            return settled.outcome;
        }
        // Computed whether or not the refusal is on: that lever sets
        // which record is kept, and this count shows whether it has been
        // seen to reproduce.
        let mut record = *cpu;
        let devices: &[AccelCalibration] = match &stored {
            Some((held, _, held_accel)) => {
                record.confirmations = confirmations_after(held, cpu);
                held_accel
            }
            None => {
                record.confirmations = 0;
                &[]
            }
        };
        self.publish(&record, devices);
        PublishOutcome::Published { confirmations: record.confirmations }
    }

    /// Publish a measurement under the SeqLock, leaving the challenger
    /// unchanged.
    ///
    /// The version goes odd, the payload is written, then it goes to
    /// the next even value, so a concurrent reader either takes the
    /// whole previous record or the whole new one.
    pub fn publish(&self, cpu: &CpuCalibration, accel: &[AccelCalibration]) {
        self.write_payload(cpu, None, accel);
    }

    /// [`Self::publish`], writing the challenger in the same window.
    fn publish_with_challenger(
        &self,
        cpu: &CpuCalibration,
        challenger: &CpuCalibration,
        accel: &[AccelCalibration],
    ) {
        self.write_payload(cpu, Some(challenger), accel);
    }

    fn write_payload(
        &self,
        cpu: &CpuCalibration,
        challenger: Option<&CpuCalibration>,
        accel: &[AccelCalibration],
    ) {
        let hdr = self.store.header();
        let n = accel.len().min(MAX_ACCEL);
        hdr.seq_version.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::Release);
        // SAFETY: the lease makes this the only writer, and every
        // record is inside the mapping. Readers are excluded by the
        // odd SeqLock version rather than by exclusion of the mapping.
        unsafe {
            let cpu_dst = self.store.cpu_ptr() as *mut CpuCalibration;
            std::ptr::write_volatile(cpu_dst, *cpu);
            if let Some(challenger) = challenger {
                let dst = self.store.challenger_ptr() as *mut CpuCalibration;
                std::ptr::write_volatile(dst, *challenger);
            }
            for (i, a) in accel.iter().take(n).enumerate() {
                let dst = self.store.accel_ptr(i) as *mut AccelCalibration;
                std::ptr::write_volatile(dst, *a);
            }
        }
        hdr.accel_count.store(n as u32, Ordering::Release);
        fence(Ordering::Release);
        hdr.seq_version.fetch_add(1, Ordering::AcqRel);
    }
}

impl Drop for WriterGuard<'_> {
    fn drop(&mut self) {
        let hdr = self.store.header();
        let me = std::process::id();
        // Release only this process's own claim. A lease taken from us
        // as stale belongs to whoever took it, and clearing that would
        // let a third process write the same table at the same
        // time.
        if let Err(holder) =
            hdr.writer_pid
                .compare_exchange(me, NO_WRITER, Ordering::AcqRel, Ordering::Acquire)
        {
            notice!(
                "flynnel: the calibration lease held by pid {me} was taken by pid {holder} \
                 mid-measurement; leaving it with the new holder"
            );
        }
    }
}

/// Whether a holder that last beat at `beat` is past [`LEASE_STALE_NS`] at
/// `now`, or beat later than `now`, before the clock restarted.
fn beat_is_stale(beat: u64, now: u64) -> bool {
    beat > now || now - beat > LEASE_STALE_NS
}

/// Nanoseconds on the host's monotonic clock, which every process on the
/// host reads alike and wall-clock changes do not move: milliseconds since
/// boot on Windows, `CLOCK_MONOTONIC` on Linux and FreeBSD. It restarts
/// when the host boots.
#[cfg(windows)]
fn host_clock_ns() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetTickCount64() -> u64;
    }
    // SAFETY: no arguments and no failure; it reads the system's tick count.
    let ms = unsafe { GetTickCount64() };
    ms.saturating_mul(1_000_000)
}

/// Nanoseconds on the host's monotonic clock, which every process on the
/// host reads alike and wall-clock changes do not move: milliseconds since
/// boot on Windows, `CLOCK_MONOTONIC` on Linux and FreeBSD. It restarts
/// when the host boots. Where the clock cannot be read, the wall clock
/// is used instead.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
fn host_clock_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    #[link(name = "c")]
    unsafe extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }
    // CLOCK_MONOTONIC's id, which each kernel numbers for itself.
    #[cfg(target_os = "linux")]
    const CLOCK_MONOTONIC: i32 = 1;
    #[cfg(target_os = "freebsd")]
    const CLOCK_MONOTONIC: i32 = 4;
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: an out parameter this stack frame owns and a clock id every
    // target this arm covers defines.
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) } != 0 {
        return wall_clock_ns();
    }
    (ts.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(ts.tv_nsec as u64)
}

/// The wall clock, on a platform whose monotonic clock this does not read.
#[cfg(not(any(windows, target_os = "linux", target_os = "freebsd")))]
fn host_clock_ns() -> u64 {
    wall_clock_ns()
}

/// Nanoseconds since the Unix epoch, or zero for a clock set before it.
#[cfg(not(windows))]
fn wall_clock_ns() -> u64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => u64::try_from(since.as_nanos()).unwrap_or(u64::MAX),
        Err(_before_the_epoch) => 0,
    }
}

/// Write the header and a zeroed payload, then publish the magic.
///
/// The magic goes last because it is what an attacher checks: a region
/// with the magic and an unwritten payload is one another process
/// would read as real.
///
/// # Safety
/// `ptr` addresses at least [`FILE_SIZE`] writable bytes that no other
/// process is laying out.
unsafe fn lay_out(ptr: *mut u8, stamp_hash: u64) {
    unsafe {
        let hdr = ptr as *mut Header;
        std::ptr::write(
            hdr,
            Header {
                magic: 0,
                layout_version: LAYOUT_VERSION,
                record_bytes: size_of::<CpuCalibration>() as u32,
                seq_version: AtomicU32::new(0),
                writer_pid: AtomicU32::new(NO_WRITER),
                beat_ns: AtomicU64::new(0),
                stamp_hash,
                accel_count: AtomicU32::new(0),
                _pad: [0; 20],
            },
        );
        let cpu = ptr.add(size_of::<Header>()) as *mut CpuCalibration;
        std::ptr::write(cpu, CpuCalibration::default());
        for i in 0..MAX_ACCEL {
            let off = size_of::<Header>()
                + size_of::<CpuCalibration>()
                + i * size_of::<AccelCalibration>();
            std::ptr::write(ptr.add(off) as *mut AccelCalibration, AccelCalibration::default());
        }
        std::ptr::write(ptr.add(CHALLENGER_OFFSET) as *mut CpuCalibration, CpuCalibration::default());
        fence(Ordering::Release);
        std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).magic), CALIBRATION_MAGIC);
    }
}

/// Seconds since the Unix epoch, or zero when the clock is before it.
pub fn now_unix_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Remove a test's directory, reporting it when something other than
    /// its absence stopped it: a table left behind is one the next run
    /// of this test would attach to instead of creating.
    fn cleanup(dir: &Path) {
        match std::fs::remove_dir_all(dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("calibration test left {} behind: {e}", dir.display()),
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("flynnel-cal-test-{name}-{}", std::process::id()));
        cleanup(&d);
        d
    }

    fn stamp(primary: u32, total: u32) -> HostStamp {
        HostStamp {
            vendor: "TestVendor".to_string(),
            cpuid_signature: 0x000A_0671,
            arch: "test-arch",
            os: "test-os",
            primary_workers: primary,
            total_workers: total,
            layout_version: LAYOUT_VERSION,
        }
    }

    fn sample_cpu() -> CpuCalibration {
        CpuCalibration {
            dispatch_cost_ns: 1_000,
            collapse_threshold_ns: 70_000,
            jec_wake_threshold_ns: 40_000,
            measured_unix_s: now_unix_s(),
            spread_per_mille: 41,
            samples: 9,
            occupancy_per_mille: 970,
            confirmations: 1,
            gating: GATING_UNRECORDED,
            _pad: [0; 12],
        }
    }

    /// A draw another draw has already agreed with.
    fn confirmed(mut cpu: CpuCalibration) -> CpuCalibration {
        cpu.confirmations = 1;
        cpu
    }

    #[test]
    fn a_record_returns_the_gating_winner_it_stored_and_none_otherwise() {
        assert_eq!(sample_cpu().stored_gating(), None);
        assert_eq!(sample_cpu().with_gating(KGating::Auto).stored_gating(), None);
        for winner in [KGating::PerSlot, KGating::CounterOnly] {
            assert_eq!(sample_cpu().with_gating(winner).stored_gating(), Some(winner));
        }
    }

    #[test]
    fn a_record_from_a_platform_with_no_thread_clock_reports_no_occupancy() {
        // Zero is the share a thread that never got to a core reports,
        // so an unmeasured record storing zero would sort beneath one
        // drawn on a saturated host.
        let unmeasured =
            CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, None);
        assert_eq!(unmeasured.occupancy(), None);
        assert_eq!(unmeasured.occupancy_per_mille, OCCUPANCY_UNRECORDED);

        let starved = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(0));
        assert_eq!(starved.occupancy(), Some(0));
    }

    /// The settled state for a table with `held` and no challenger.
    fn outcome(held: &CpuCalibration, offered: &CpuCalibration) -> PublishOutcome {
        settle(held, &CpuCalibration::default(), offered).outcome
    }

    const STORED_UNCONFIRMED: PublishOutcome = PublishOutcome::Published { confirmations: 0 };

    #[test]
    fn trust_does_not_depend_on_occupancy() {
        // The share of free cores is a continuous property of the host
        // rather than a state it is in, so no cutoff separates a
        // contended draw from a clean one. Trust is agreement between
        // draws; occupancy only orders two disagreeing draws whose
        // cheaper one has not reproduced.
        let quiet = confirmed(CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990)));
        let loaded = confirmed(CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(210)));
        assert!(quiet.is_trustworthy());
        assert!(loaded.is_trustworthy());
        assert!(quiet.occupancy() > loaded.occupancy());
    }

    /// Publish `first`, then offer `second`, and report what happened
    /// along with what the table holds afterward.
    fn offer_after(
        tag: &str,
        first: CpuCalibration,
        second: CpuCalibration,
    ) -> (PublishOutcome, CpuCalibration, PathBuf) {
        let dir = temp_dir(tag);
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        {
            let w = store.try_acquire_writer().expect("no other writer");
            w.publish(&first, &[]);
        }
        let outcome = {
            let w = store.try_acquire_writer().expect("still the only writer");
            w.publish_if_better(&second)
        };
        let (held, _) = store.read().expect("a record is present either way");
        (outcome, held, dir)
    }

    /// The comparison alone, with no file, no lease and no process-wide
    /// switch: those are the write, and this is what to write.
    #[test]
    fn a_cheaper_draw_displaces_a_more_expensive_one() {
        let loaded = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        let quiet = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        assert_eq!(outcome(&loaded, &quiet), STORED_UNCONFIRMED, "the cheaper draw wins");
    }

    #[test]
    fn a_more_expensive_draw_does_not_displace_a_cheaper_one() {
        // An ordering between two records, not a cutoff on either: 9000
        // is not called bad, it is called dearer than 1000.
        let quiet = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        let loaded = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        assert_eq!(
            outcome(&quiet, &loaded),
            PublishOutcome::KeptIncumbent {
                incumbent: 1_000,
                offered: 9_000,
                confirmations: 0,
            },
            "the refusal names both costs so a caller can say why"
        );
    }

    #[test]
    fn a_scattered_incumbent_is_kept_while_it_is_the_cheapest_seen() {
        // The spread does not participate. Measured across three load
        // levels it moves 1.3x between an idle host and a saturated one,
        // so it cannot order two records; the cost moves by thousands. A
        // record whose samples disagreed, drawn with more core time than
        // the dearer offer, is kept until something cheaper arrives.
        let scattered = CpuCalibration::new(
            1_000,
            70_000,
            40_000,
            PROVISIONAL_SPREAD_PER_MILLE + 1,
            9,
            Some(990),
        );
        assert!(!scattered.is_trustworthy(), "nothing has agreed with it");
        let dearer = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        assert_eq!(
            outcome(&scattered, &dearer),
            PublishOutcome::KeptIncumbent {
                incumbent: 1_000,
                offered: 9_000,
                confirmations: 0,
            },
            "cost orders them, and the incumbent's spread does not enter it"
        );
    }

    #[test]
    fn an_unconfirmed_record_with_no_occupancy_refuses_nothing() {
        // A platform with no thread clock cannot say which draw got more
        // of the machine, so an unconfirmed record there defends nothing
        // and a stuck one cannot freeze the table. Both directions are
        // asserted, because a rule that read the absent field would fail
        // in exactly one of them.
        let dear = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(990));
        let cheap_unmeasured = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, None);
        assert_eq!(
            outcome(&cheap_unmeasured, &dear),
            STORED_UNCONFIRMED,
            "a cheaper incumbent with no occupancy of its own yields"
        );
        assert_eq!(
            outcome(&dear, &cheap_unmeasured),
            STORED_UNCONFIRMED,
            "and a cheaper offer displaces without one either"
        );
        let dear_unmeasured = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, None);
        let cheap = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        assert_eq!(
            outcome(&cheap, &dear_unmeasured),
            STORED_UNCONFIRMED,
            "nor does one whose offer recorded none"
        );
    }

    #[test]
    fn an_equal_cost_publishes_so_a_fresher_measurement_wins_a_tie() {
        // Equal costs order nothing, and the newer measurement has the
        // better claim to describe the host now.
        let first = CpuCalibration::new(4_000, 70_000, 40_000, 41, 9, Some(700));
        let second = CpuCalibration::new(4_000, 12_000, 9_000, 41, 9, Some(700));
        assert_eq!(outcome(&first, &second), STORED_UNCONFIRMED);
    }

    #[test]
    fn a_table_nobody_published_never_wins_on_its_zero() {
        // A zeroed record reads back from a fresh table, and zero is
        // cheaper than any measurement, so without this guard the first
        // comparison against a new table would keep the empty record
        // permanently.
        let empty = CpuCalibration::new(0, 0, 0, 0, 0, None);
        let measured = CpuCalibration::new(4_000, 70_000, 40_000, 41, 9, Some(990));
        assert_eq!(
            outcome(&empty, &measured),
            STORED_UNCONFIRMED,
            "an unpublished table has no draw to defend"
        );
    }

    #[test]
    fn a_trustworthy_record_is_served_rather_than_offered_against() {
        // The caller in par_iter returns the stored record whenever it
        // serves and measures only when it does not, so a confirmed record
        // gets to `settle` only once an age bound has aged it out, which
        // `an_aged_incumbent_is_ordered_rather_than_dismissed` covers.
        let passes = confirmed(CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990)));
        assert!(
            passes.is_trustworthy(),
            "a record like this is returned by the caller and never offered"
        );
    }

    #[test]
    fn two_draws_disagree_by_one_figure_whichever_is_called_the_incumbent() {
        // Symmetry is the property that makes this reportable at the
        // publish site: the pair there is ordered by which draw happened
        // to be stored first, and a figure that changed with that order
        // would describe the order rather than the host.
        let quiet = CpuCalibration::new(1_000, 4_000, 4_200, 41, 9, Some(990));
        let loaded = CpuCalibration::new(2_000, 20_000, 6_500, 41, 9, Some(660));

        let forward = two_draw_disagreement_per_mille(&quiet, &loaded);
        let backward = two_draw_disagreement_per_mille(&loaded, &quiet);
        assert_eq!(forward, backward, "the figure must not depend on the argument order");

        // Against the pair's mean: 1000 apart on a mean of 1500 is 666,
        // 16000 on 12000 is 1333, 2300 on 5350 is 429.
        assert_eq!(forward, [666, 1333, 429]);

        let same = two_draw_disagreement_per_mille(&quiet, &quiet);
        assert_eq!(same, [0, 0, 0], "a draw against itself disagrees by nothing");

        // Both figures zero is agreement, not a division this cannot do.
        let empty = CpuCalibration::new(0, 0, 0, 41, 9, Some(990));
        assert_eq!(two_draw_disagreement_per_mille(&empty, &empty), [0, 0, 0]);
    }

    #[test]
    fn an_aged_incumbent_is_ordered_rather_than_dismissed() {
        // With `FLYNNEL_CALIBRATION_MAX_AGE_S` set, a record that clears
        // `is_trustworthy` but is older than the bound falls past the
        // caller's early return, so the incumbent getting to the guard is
        // trustworthy. The guard's first line stops discarding it and
        // the ordering it implements sets which record is kept.
        //
        // Asserted against the same pair as the default case, so the
        // difference between the two tests is the incumbent's trust and
        // nothing else.
        let aged = confirmed(CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990)));
        assert!(aged.is_trustworthy(), "an aged record is drawn again, not distrusted");

        let offered = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        assert_eq!(
            outcome(&aged, &offered),
            PublishOutcome::KeptIncumbent {
                incumbent: 1_000,
                offered: 9_000,
                confirmations: 1,
            },
            "the cheaper of the two is kept, with its agreement, against a dearer offer"
        );
    }

    /// A cheap record whose measuring thread was on a core under a
    /// twentieth of its draw, and well-drawn draws that disagree with it.
    fn starved_cheap() -> CpuCalibration {
        CpuCalibration::new(300, 3_100, 4_420, 1_764, 9, Some(49))
    }

    fn well_drawn(dispatch_ns: u64) -> CpuCalibration {
        CpuCalibration::new(dispatch_ns, 9_000, 5_000, 552, 9, Some(864))
    }

    #[test]
    fn an_unconfirmed_record_drawn_with_less_core_time_yields_to_a_dearer_draw() {
        // Cheaper and starved of the machine at once is not the quiet
        // draw load-only-adds-time assumes, and nothing ever agreed with
        // it, so a draw that ran replaces it.
        let settled = settle(&starved_cheap(), &CpuCalibration::default(), &well_drawn(1_200));
        assert_eq!(settled.outcome, STORED_UNCONFIRMED);
        assert_eq!(settled.record, well_drawn(1_200));
        assert_eq!(settled.challenger, CpuCalibration::default(), "nothing was refused");
    }

    #[test]
    fn an_unconfirmed_record_keeps_the_dearer_draw_it_refuses_as_the_challenger() {
        let quiet = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        let loaded = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        let settled = settle(&quiet, &CpuCalibration::default(), &loaded);
        assert_eq!(settled.record, quiet, "drawn with more core time, it is kept");
        assert_eq!(settled.challenger, loaded, "and what it refused waits beside it");
    }

    #[test]
    fn a_draw_that_agrees_with_the_challenger_replaces_an_unconfirmed_record() {
        // The incumbent refused the challenger on core time, and nothing
        // has agreed with the incumbent; the pair reproduced, so it
        // outranks it whatever either drew.
        let incumbent = CpuCalibration::new(300, 3_100, 4_420, 1_764, 9, Some(990));
        let challenger = well_drawn(1_200);
        let offered = CpuCalibration::new(1_100, 8_800, 4_900, 620, 9, Some(848));
        let settled = settle(&incumbent, &challenger, &offered);
        assert_eq!(
            settled.outcome,
            PublishOutcome::Reproduced { displaced: 300, kept: 1_100, confirmations: 1 }
        );
        assert_eq!(settled.record, with_confirmations(offered, 1), "the cheaper of the pair");
        assert!(settled.record.is_trustworthy(), "so the next start is served");
        assert_eq!(settled.challenger, CpuCalibration::default());
    }

    #[test]
    fn a_confirmed_record_is_ordered_by_cost_whatever_its_core_time() {
        let settled = settle(&confirmed(starved_cheap()), &well_drawn(1_250), &well_drawn(1_200));
        assert_eq!(
            settled.outcome,
            PublishOutcome::KeptIncumbent { incumbent: 300, offered: 1_200, confirmations: 1 },
            "a record that reproduced follows the cheaper-wins rule"
        );
        assert_eq!(settled.challenger, CpuCalibration::default(), "and needs no challenger");
    }

    #[test]
    fn the_challenger_round_trips_through_the_table() {
        // The comparison above, through a mapped table and the switch that
        // gates it: a refused draw is stored beside the record, and the
        // next draw that agrees with it replaces the record.
        let incumbent = CpuCalibration::new(300, 3_100, 4_420, 1_764, 9, Some(990));
        let refused = well_drawn(1_200);
        let (first, _, dir) = offer_after("challenger", incumbent, refused);
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("reopen");
        let after = {
            let w = store.try_acquire_writer().expect("the only writer");
            w.publish_if_better(&CpuCalibration::new(1_100, 8_800, 4_900, 620, 9, Some(848)))
        };
        let (held, challenger, _) = store.read_all().expect("a record is present");
        if crate::sched::levers::calibration_refusal() {
            assert_eq!(
                first,
                PublishOutcome::KeptIncumbent { incumbent: 300, offered: 1_200, confirmations: 0 }
            );
            assert_eq!(
                after,
                PublishOutcome::Reproduced { displaced: 300, kept: 1_100, confirmations: 1 }
            );
            assert_eq!(held.dispatch_cost_ns, 1_100);
            assert!(held.is_trustworthy());
            assert_eq!(challenger.samples, 0, "the pair took its place");
        } else {
            assert_eq!(first, STORED_UNCONFIRMED, "off publishes every draw");
            assert_eq!(after, PublishOutcome::Published { confirmations: 1 });
            assert_eq!(held.dispatch_cost_ns, 1_100);
        }
        cleanup(&dir);
    }

    #[test]
    fn the_write_path_publishes_while_the_switch_is_off() {
        // The shipped default. The comparison above is exercised directly;
        // this checks the path that gates it, so a switch left on by a
        // careless edit fails a test rather than a release.
        let quiet = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        let loaded = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        let (outcome, held, dir) = offer_after("switch-off", quiet, loaded);
        if crate::sched::levers::calibration_refusal() {
            assert_eq!(
                outcome,
                PublishOutcome::KeptIncumbent {
                    incumbent: 1_000,
                    offered: 9_000,
                    confirmations: 0,
                },
                "the switch is on in this process, so the refusal must fire"
            );
            assert_eq!(held.dispatch_cost_ns, 1_000);
        } else {
            assert_eq!(
                outcome,
                PublishOutcome::Published { confirmations: 0 },
                "off publishes unconditionally, and the two costs did not agree"
            );
            assert_eq!(held.dispatch_cost_ns, 9_000, "the offer is the record kept");
        }
        cleanup(&dir);
    }

    #[test]
    fn a_fresh_table_offers_a_record_nothing_will_use() {
        let dir = temp_dir("fresh");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let (cpu, accel) = store.read().expect("a fresh table reads back");
        assert_eq!(cpu.samples, 0, "nothing has been measured into it");
        assert!(
            !cpu.is_trustworthy(),
            "so a caller must measure rather than take this"
        );
        assert!(accel.is_empty(), "and it describes no devices");
        cleanup(&dir);
    }

    #[test]
    fn a_published_record_reads_back_whole() {
        let dir = temp_dir("roundtrip");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let cpu = sample_cpu();
        let mut device = AccelCalibration::new(
            AccelKind::GpuPeer,
            0,
            89,
            46,
            2_505_000,
            12_282,
            ACCEL_DOORBELL_OK,
            3_000,
            3_400,
            3_700,
            1_970,
            120,
            41_000,
        );
        device.confirmations = 2;
        let accel = [device];
        {
            let w = store.try_acquire_writer().expect("no other writer");
            w.beat();
            w.publish(&cpu, &accel);
        }
        let (got_cpu, got_accel) = store.read().expect("a published record reads back");
        assert_eq!(got_cpu, cpu, "the CPU record survives the round trip");
        assert_eq!(got_accel.len(), 1, "one device was published");
        assert_eq!(got_accel[0], accel[0], "the device record survives too");
        assert!(got_cpu.is_trustworthy(), "41 per mille is a quiet host");
        assert_eq!(got_accel[0].confirmations, 2, "its confirmations survive too");
        assert!(got_accel[0].is_trustworthy(), "two later inits agreed with it");
        assert!(
            got_accel[0].has(ACCEL_DOORBELL_OK),
            "the capability bit survives the round trip"
        );
        assert!(
            !got_accel[0].has(1 << 1),
            "a bit that was not set does not read as set"
        );
        cleanup(&dir);
    }

    /// Trust follows confirmations, not the spread.
    #[test]
    fn a_device_record_is_trusted_once_a_later_init_agrees_with_it() {
        let tight = AccelCalibration::new(
            AccelKind::GpuPeer, 0, 89, 46, 2_505_000, 12_282,
            ACCEL_DOORBELL_OK, 3_000, 3_400, 3_700, 1_970, 120, 41_000,
        );
        assert!(!tight.is_trustworthy(), "nothing has agreed with it yet");
        let mut stretched = AccelCalibration::new(
            AccelKind::GpuPeer, 0, 120, 48, 2_505_000, 12_227,
            ACCEL_DOORBELL_OK, 1_100, 1_200, 1_700, 970, 120, 7_100,
        );
        stretched.confirmations = 1;
        assert!(stretched.spread_per_mille > PROVISIONAL_SPREAD_PER_MILLE);
        assert!(stretched.is_trustworthy(), "a later init agreed with it");
        assert!(
            !AccelCalibration::default().is_trustworthy(),
            "an empty slot describes no device at all"
        );
    }

    /// A device record with the given launch and round-trip medians.
    fn device_at(launch_ns: u64, rtt_median_ns: u64) -> AccelCalibration {
        AccelCalibration::new(
            AccelKind::GpuPeer, 0, 120, 48, 2_505_000, 12_227,
            ACCEL_DOORBELL_OK, 1_100, rtt_median_ns, 1_700, 970, 120, launch_ns,
        )
    }

    /// Measured probe medians against their stored ones: idle, and with
    /// another process delaying most launches.
    #[test]
    fn a_probe_whose_typical_launch_waited_out_a_time_slice_does_not_agree() {
        assert!(launch_agrees(7_200, 10_300), "an idle probe");
        assert!(!launch_agrees(7_200, 1_586_900), "most launches waited out a time slice");
        assert!(launch_agrees(1_000, 27_000) && !launch_agrees(1_000, 27_001));
        assert!(launch_agrees(0, 0) && !launch_agrees(0, 1));
        assert!(round_trip_agrees(1_200, 1_900), "draw-to-draw drift, 451 per mille");
        assert!(!round_trip_agrees(1_200, 2_100), "545 per mille");
    }

    /// Each way a later init settles against a stored record.
    #[test]
    fn a_later_init_confirms_replaces_or_leaves_the_stored_record() {
        let mut idle = device_at(7_200, 1_200);
        idle.confirmations = 3;

        let served = idle.settled_with(device_at(7_200, 1_200));
        assert_eq!(served.confirmations, 4, "a served init's figures are the record's own");
        assert_eq!(served.launch_ns, 7_200);

        let redrawn = device_at(8_100, 1_200).settled_with(device_at(7_100, 1_300));
        assert_eq!(redrawn.confirmations, 1, "an agreeing draw confirms");
        assert_eq!(redrawn.launch_ns, 7_100, "and the cheaper of the two is kept");

        let contended = idle.settled_with(device_at(1_843_600, 1_200));
        assert_eq!(contended, idle, "a dearer draw leaves the record and its count");

        let wave = WaveCostRecord {
            width: 48,
            barrier_ns: 3_100,
            fixed_ns: 41_000,
            segment_ps: 1_200,
            copy_ps_per_id: 900,
            skew_ns: 1_500,
            rebalance_fixed_ns: 2_000,
            generation_ns: 1_800,
        };
        let held = device_at(1_843_600, 1_200).with_wave(wave);
        let replaced = held.settled_with(device_at(7_100, 1_200));
        assert_eq!(replaced.launch_ns, 7_100, "a cheaper draw replaces a contended one");
        assert_eq!(replaced.confirmations, 0, "and starts unconfirmed");
        assert_eq!(replaced.wave(), Some(wave), "the wave costs stay");
    }

    #[test]
    fn wave_costs_ride_the_device_record_through_a_round_trip() {
        let dir = temp_dir("wave");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let wave = WaveCostRecord {
            width: 32,
            barrier_ns: 2_100,
            fixed_ns: 180_000,
            segment_ps: 450,
            copy_ps_per_id: 1_900,
            skew_ns: 490_000,
            rebalance_fixed_ns: 5_200,
            generation_ns: 1_800,
        };
        let device = AccelCalibration::new(
            AccelKind::GpuPeer, 0, 120, 48, 2_505_000, 12_227,
            ACCEL_DOORBELL_OK, 3_000, 3_400, 3_700, 1_970, 120, 41_000,
        );
        assert_eq!(device.wave(), None, "a device record starts with no wave costs");
        let carried = device.with_wave(wave);
        {
            let w = store.try_acquire_writer().expect("no other writer");
            w.publish(&sample_cpu(), &[carried]);
        }
        let (_cpu, accel) = store.read().expect("a published record reads back");
        assert_eq!(accel[0].wave(), Some(wave), "the wave costs survive the round trip");
        assert_eq!(accel[0].rtt_median_ns, 3_400, "and leave the device timings as they were");
        cleanup(&dir);
    }

    /// A GPU peer's device record with wave costs, as the peer's
    /// calibration and its wave costs leave it in the table.
    fn device_with_wave() -> AccelCalibration {
        AccelCalibration::new(
            AccelKind::GpuPeer, 0, 120, 48, 2_505_000, 12_227,
            ACCEL_DOORBELL_OK, 3_000, 3_400, 3_700, 1_970, 120, 41_000,
        )
        .with_wave(WaveCostRecord {
            width: 32,
            barrier_ns: 2_100,
            fixed_ns: 180_000,
            segment_ps: 450,
            copy_ps_per_id: 1_900,
            skew_ns: 490_000,
            rebalance_fixed_ns: 5_200,
            generation_ns: 1_800,
        })
    }

    /// A table in `dir` holding `held` beside [`device_with_wave`].
    fn table_with_device(dir: &Path, held: &CpuCalibration) -> CalibrationStore {
        let store = CalibrationStore::open_or_create(dir, &stamp(12, 24)).expect("create");
        {
            let w = store.try_acquire_writer().expect("no other writer");
            w.publish(held, &[device_with_wave()]);
        }
        store
    }

    /// What offering `draw` settles, and the devices the table holds after.
    fn devices_after(store: &CalibrationStore, draw: &CpuCalibration) -> (PublishOutcome, Vec<AccelCalibration>) {
        let outcome = {
            let w = store.try_acquire_writer().expect("the only writer");
            w.publish_if_better(draw)
        };
        let (_, accel) = store.read().expect("a record reads back");
        (outcome, accel)
    }

    #[test]
    fn a_cpu_draw_keeps_the_stored_device_records_whatever_it_settles() {
        let dir = temp_dir("devices-kept");
        let store = table_with_device(&dir, &CpuCalibration::new(300, 3_100, 4_420, 1_764, 9, Some(990)));
        let refused = devices_after(&store, &well_drawn(1_200));
        let reproduced = devices_after(&store, &CpuCalibration::new(1_100, 8_800, 4_900, 620, 9, Some(848)));
        if crate::sched::levers::calibration_refusal() {
            assert!(matches!(refused.0, PublishOutcome::KeptIncumbent { .. }), "{:?}", refused.0);
            assert!(matches!(reproduced.0, PublishOutcome::Reproduced { .. }), "{:?}", reproduced.0);
        }
        for (what, (outcome, accel)) in [("a refused draw", refused), ("a reproduced pair", reproduced)] {
            assert_eq!(accel, vec![device_with_wave()], "{what} ({outcome:?}) keeps the device record and its wave costs");
        }
        cleanup(&dir);

        let dir = temp_dir("devices-kept-published");
        let store = table_with_device(&dir, &CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210)));
        let (outcome, accel) = devices_after(&store, &CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990)));
        assert!(matches!(outcome, PublishOutcome::Published { .. }), "{outcome:?}");
        assert_eq!(accel, vec![device_with_wave()], "a draw that displaces the record keeps the device record");
        cleanup(&dir);
    }

    /// Set to `child` in the environment of the process
    /// [`a_cpu_draw_keeps_the_stored_device_records_with_the_refusal_off`]
    /// starts, the one process in which
    /// [`a_cpu_draw_keeps_the_stored_device_records_with_the_refusal_off_child`]
    /// runs its body.
    const REFUSAL_OFF_ROLE: &str = "FLYNNEL_REFUSAL_OFF_ROLE";

    /// The refusal lever is read once per process, so its off branch runs
    /// in a child of this binary started with the lever off.
    #[test]
    fn a_cpu_draw_keeps_the_stored_device_records_with_the_refusal_off() {
        let output = std::process::Command::new(std::env::current_exe().expect("this test binary's path"))
            .args([
                "sched::calibration_store::tests::a_cpu_draw_keeps_the_stored_device_records_with_the_refusal_off_child",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(REFUSAL_OFF_ROLE, "child")
            .env("FLYNNEL_LEVER_CALIBRATION_REFUSAL", "0")
            .output()
            .expect("the child starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "the child failed:\n{stdout}\n{stderr}");
        assert!(stdout.contains("1 passed"), "the child ran its one test:\n{stdout}");
    }

    /// The body the test above runs in its child; anywhere else it returns
    /// at once.
    #[test]
    fn a_cpu_draw_keeps_the_stored_device_records_with_the_refusal_off_child() {
        if std::env::var_os(REFUSAL_OFF_ROLE).is_none() {
            return;
        }
        assert!(!crate::sched::levers::calibration_refusal(), "the lever reads off in this child");
        let dir = temp_dir("devices-kept-refusal-off");
        let store = table_with_device(&dir, &CpuCalibration::new(300, 3_100, 4_420, 1_764, 9, Some(990)));
        let (outcome, accel) = devices_after(&store, &well_drawn(1_200));
        assert!(matches!(outcome, PublishOutcome::Published { .. }), "{outcome:?}");
        assert_eq!(accel, vec![device_with_wave()], "a draw published with the refusal off keeps the device record");
        cleanup(&dir);
    }

    #[test]
    fn a_second_process_reads_what_the_first_published() {
        let dir = temp_dir("reattach");
        let s = stamp(12, 24);
        let cpu = sample_cpu();
        {
            let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
            let w = store.try_acquire_writer().expect("no other writer");
            w.publish(&cpu, &[]);
        }
        let reopened = CalibrationStore::open_or_create(&dir, &s).expect("attach");
        let (got, accel) = reopened.read().expect("the record persists across handles");
        assert_eq!(got, cpu, "a later attach reads the published record");
        assert!(accel.is_empty(), "no devices were published");
        cleanup(&dir);
    }

    #[test]
    fn a_different_stamp_is_a_different_table() {
        let dir = temp_dir("stamp");
        let a = stamp(12, 24);
        let b = stamp(8, 16);
        assert_ne!(a.hash(), b.hash(), "core counts change the stamp");
        assert_ne!(
            table_path(&dir, &a),
            table_path(&dir, &b),
            "a different stamp names a different file, so neither reads the other's numbers"
        );
        cleanup(&dir);
    }

    #[test]
    fn the_lease_releases_on_drop_and_is_retakeable() {
        let dir = temp_dir("lease");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        {
            let _w = store.try_acquire_writer().expect("free lease");
        }
        let _again = store
            .try_acquire_writer()
            .expect("a dropped guard leaves the lease free");
        cleanup(&dir);
    }

    #[test]
    fn a_second_holder_in_the_holders_process_is_refused() {
        let dir = temp_dir("lease-exclusive");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let held = store.try_acquire_writer().expect("free lease");
        let other_thread = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    // A mapping of its own, as a linked copy of the crate has.
                    let mine = CalibrationStore::open_or_create(&dir, &s).expect("open the same table");
                    mine.try_acquire_writer().map(drop)
                })
                .join()
                .expect("the thread runs")
        });
        assert_eq!(other_thread, Err(StoreError::WriterActive), "another thread of the holder's process is refused");
        assert_eq!(store.try_acquire_writer().map(drop), Err(StoreError::WriterActive), "and so is the holder's own");
        drop(held);
        let _again = store.try_acquire_writer().expect("the lease is free once its holder lets go");
        cleanup(&dir);
    }

    /// The lease as a holder that died would leave it: pid `pid`, last
    /// beat at `beat_ns`.
    fn leave_lease(store: &CalibrationStore, pid: u32, beat_ns: u64) {
        let hdr = store.header();
        hdr.beat_ns.store(beat_ns, Ordering::Release);
        hdr.writer_pid.store(pid, Ordering::Release);
    }

    #[test]
    fn a_holder_silent_past_the_bound_is_taken_over() {
        let dir = temp_dir("lease-stale");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let now = host_clock_ns();
        let gone = u32::MAX;
        leave_lease(&store, gone, now.saturating_sub(1_000_000));
        assert_eq!(store.try_acquire_writer().map(drop), Err(StoreError::WriterActive), "a holder that beat a millisecond ago is live");
        let old = now
            .checked_sub(LEASE_STALE_NS + 1_000_000_000)
            .expect("the host has been up longer than the bound");
        leave_lease(&store, gone, old);
        let taken = store.try_acquire_writer().expect("a holder silent past the bound is taken over");
        assert_eq!(store.header().writer_pid.load(Ordering::Acquire), std::process::id());
        drop(taken);
        leave_lease(&store, std::process::id(), old);
        let reused = store
            .try_acquire_writer()
            .expect("a dead holder whose pid this process now has is taken over as well");
        drop(reused);
        leave_lease(&store, gone, now + LEASE_STALE_NS);
        let restarted = store
            .try_acquire_writer()
            .expect("a beat later than now was taken before the clock restarted, and is stale");
        drop(restarted);
        assert_eq!(store.header().writer_pid.load(Ordering::Acquire), NO_WRITER, "each guard released the lease");
        cleanup(&dir);
    }

    /// The table directory of the parent in
    /// [`another_process_is_refused_while_this_one_holds`], set only in its
    /// child, which is the one process where
    /// [`another_process_is_refused_child`] runs its body.
    const LEASE_CHILD_DIR: &str = "FLYNNEL_LEASE_CHILD_DIR";

    #[test]
    fn another_process_is_refused_while_this_one_holds() {
        let dir = temp_dir("lease-child");
        let s = stamp(12, 24);
        let store = CalibrationStore::open_or_create(&dir, &s).expect("create");
        let held = store.try_acquire_writer().expect("free lease");
        let output = std::process::Command::new(std::env::current_exe().expect("this test binary's path"))
            .args([
                "sched::calibration_store::tests::another_process_is_refused_child",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(LEASE_CHILD_DIR, &dir)
            .output()
            .expect("the child starts");
        drop(held);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "the child failed:\n{stdout}\n{stderr}");
        assert!(stdout.contains("1 passed"), "the child ran its one test:\n{stdout}");
        cleanup(&dir);
    }

    /// The body [`another_process_is_refused_while_this_one_holds`] runs
    /// in its child; anywhere else it returns at once.
    #[test]
    fn another_process_is_refused_child() {
        let Some(dir) = std::env::var_os(LEASE_CHILD_DIR) else {
            return;
        };
        let store =
            CalibrationStore::open_or_create(Path::new(&dir), &stamp(12, 24)).expect("open the parent's table");
        assert_eq!(
            store.try_acquire_writer().map(drop),
            Err(StoreError::WriterActive),
            "the parent holds the lease and beat as it took it"
        );
    }

    #[test]
    fn the_provisional_threshold_separates_a_quiet_host_from_a_loaded_one() {
        use crate::sched::par_iter::sample_spread_per_mille;
        // A calibration sweep on an idle host: 68200 to 71000 around a
        // median of 69600.
        assert!(
            sample_spread_per_mille(&[68_200, 69_600, 71_000]) < PROVISIONAL_SPREAD_PER_MILLE,
            "a four percent spread is a host whose numbers describe the machine"
        );
        // The same sweep on a host running other work: 42400 to 68600.
        assert!(
            sample_spread_per_mille(&[42_400, 55_000, 68_600]) > PROVISIONAL_SPREAD_PER_MILLE,
            "a forty-eight percent spread is a host describing its load"
        );
    }

    #[test]
    fn trust_follows_agreement_between_draws_not_the_spread_within_one() {
        // Both directions, because a rule reading the spread would pass
        // one of them on its own.
        let mut scattered = sample_cpu();
        scattered.spread_per_mille = PROVISIONAL_SPREAD_PER_MILLE * 20;
        assert!(
            scattered.is_trustworthy(),
            "a confirmed record is kept however far its own nine samples scattered"
        );

        let mut tight = sample_cpu();
        tight.spread_per_mille = 0;
        tight.confirmations = 0;
        assert!(
            !tight.is_trustworthy(),
            "and one nothing has agreed with does not, however tightly it sampled"
        );
    }

    #[test]
    fn a_draw_confirms_the_stored_record_when_their_medians_agree() {
        let held = CpuCalibration::new(1_300, 70_000, 40_000, 41, 9, Some(990));
        // 1300 against 1400 is 74 per mille apart, the median of twenty
        // pairs measured on a quiet 12-core host.
        let near = CpuCalibration::new(1_400, 70_000, 40_000, 41, 9, Some(990));
        assert_eq!(confirmations_after(&held, &near), 1);

        let far = CpuCalibration::new(9_000, 70_000, 40_000, 41, 9, Some(210));
        assert_eq!(
            confirmations_after(&held, &far),
            0,
            "a dearer draw that disagrees leaves the count where it was"
        );

        // Agreement on dispatch alone is not agreement. All three are
        // served, so a pair that matches on the cost and parts company
        // on a threshold derived from it confirms nothing.
        let same_cost_far_collapse =
            CpuCalibration::new(1_400, 29_000, 40_000, 41, 9, Some(990));
        assert_eq!(
            confirmations_after(&held, &same_cost_far_collapse),
            0,
            "dispatch within the bound does not confirm a collapse outside it"
        );

        let cheaper_and_apart = CpuCalibration::new(200, 70_000, 40_000, 41, 9, Some(990));
        assert_eq!(
            confirmations_after(&confirmed(held), &cheaper_and_apart),
            0,
            "a cheaper draw that disagrees replaces and starts over"
        );
        assert_eq!(
            confirmations_after(&confirmed(held), &far),
            1,
            "while a dearer one keeps the agreement already earned"
        );
    }
}
