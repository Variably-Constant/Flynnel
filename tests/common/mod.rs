//! One device at a time, across test binaries as well as within one.
//!
//! Each GPU test file declares its own `static GPU: Mutex<()>`, which
//! serializes the tests inside that binary and nothing else. Cargo runs
//! the test binaries concurrently, so gpu_peer_team,
//! gpu_peer_failure_paths, real_gpu_consumer_shapes and the parity
//! suites all drive the device at once.
//!
//! That is visible in the numbers. The 64-block barrier wait in
//! gpu_peer_team printed 51264, 53440 and 412416 ns across three runs
//! on one host, an eight times swing set by which other binary was
//! resident. A test asserting a bound on that measures the neighbor.
//!
//! The lock here is a file, because the binaries are separate processes
//! and a `Mutex` cannot work across them. It is advisory: a process
//! that does not take the lock still gets the device.

use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Whether a foreign process was on the device while a timed region
/// ran, so a reading taken across it is about the neighbor.
///
/// The lock above excludes Flynnel's own test binaries and nothing
/// else. A process from another project holds the device regardless,
/// and a wall-clock assertion then measures it. Two signals report it.
///
/// Another CUDA process that used the device across the region: on
/// Windows a process with `nvcuda64.dll` loaded whose per-process
/// `GPU Engine` utilization was above zero between the end of setup
/// and the reading, which sees a neighbor resident before setup; on
/// Linux a pid in the driver's compute-process list at either end. A
/// process whose modules cannot be read counts as not CUDA. Read only
/// at the end of setup and after the region, never inside it. On
/// Windows the two readings are at least 50 ms apart, the rest waited
/// out after the region, because the engine counters refresh too seldom
/// to show a neighbor across a shorter span.
///
/// Device memory beyond the run's own footprint. Sample before the
/// device work is set up and again once its buffers exist, and the
/// difference is this run's own footprint on this host; a rise during
/// the region larger than that is somebody else. Sampled across the
/// region, so a neighbor that arrives and leaves between its ends is
/// still seen.
///
/// This module is compiled into every test binary that declares it, and
/// each uses a different part, so what one binary does not call is dead
/// code there under `-D warnings`.
#[allow(dead_code)]
pub struct DeviceMemoryWatch {
    before_setup: Option<u64>,
    after_setup: Option<u64>,
    peak: Option<u64>,
    /// The per-process engine reading begun at the end of setup.
    engines: Option<neighbors::Reading>,
    /// What that reading found, taken once: `None` where the counters
    /// gave no reading.
    found: std::cell::OnceCell<Option<Vec<neighbors::Neighbor>>>,
    /// Processes the test started to share the device, which the reading
    /// does not name.
    excluded: Vec<u32>,
}

#[allow(dead_code)]
impl DeviceMemoryWatch {
    /// Sample before any device buffers exist.
    pub fn before_setup() -> Self {
        Self {
            before_setup: flynnel::gpu_peer::device_memory_in_use().map(|(used, _)| used),
            after_setup: None,
            peak: None,
            engines: None,
            found: std::cell::OnceCell::new(),
            excluded: Vec::new(),
        }
    }

    /// Leaves process `pid` out of the neighbors the reading names: one
    /// the test itself started to share the device. Called before the
    /// region is read.
    pub fn exclude(&mut self, pid: u32) {
        self.excluded.push(pid);
    }

    /// Sample once the run's own buffers exist and before the timed
    /// region starts, and begin the per-process engine reading. Memory
    /// above this is another process.
    pub fn setup_done(&mut self) {
        self.after_setup = flynnel::gpu_peer::device_memory_in_use().map(|(used, _)| used);
        self.peak = self.after_setup;
        self.engines = neighbors::Reading::begin();
    }

    /// Other CUDA processes that used the device since the end of
    /// setup, or `None` where the counters gave no reading. Read on the
    /// first call, which is after the region.
    fn neighbors(&self) -> Option<&[neighbors::Neighbor]> {
        self.found
            .get_or_init(|| {
                self.engines
                    .as_ref()
                    .and_then(neighbors::Reading::finish)
                    .map(|found| found.into_iter().filter(|n| !self.excluded.contains(&n.pid)).collect())
            })
            .as_deref()
    }

    /// Take a reading inside the timed region.
    pub fn sample(&mut self) {
        if let Some((used, _)) = flynnel::gpu_peer::device_memory_in_use() {
            self.peak = Some(self.peak.map_or(used, |p| p.max(used)));
        }
    }

    /// This run's own device footprint, in bytes.
    fn own_footprint(&self) -> Option<u64> {
        match (self.before_setup, self.after_setup) {
            (Some(before), Some(after)) => Some(after.saturating_sub(before)),
            _ => None,
        }
    }

    /// Bytes that appeared after this run finished allocating.
    fn arrived(&self) -> Option<u64> {
        match (self.after_setup, self.peak) {
            (Some(after), Some(peak)) => Some(peak.saturating_sub(after)),
            _ => None,
        }
    }

    /// Whether a wall-clock reading taken across this region is about
    /// this crate rather than about a neighbor: no other CUDA process
    /// used the device, and no memory arrived beyond the run's own.
    ///
    /// A signal that gave no reading is treated as measurable: refusing
    /// to assert whenever a query fails would turn a driver quirk into a
    /// suite that never checks anything.
    pub fn measurable(&self) -> bool {
        if self.neighbors().is_some_and(|found| !found.is_empty()) {
            return false;
        }
        match (self.arrived(), self.own_footprint()) {
            (Some(arrived), Some(own)) => arrived <= own,
            _ => true,
        }
    }

    /// Whether an outcome another process on the device can produce is
    /// this crate's to assert: true when [`Self::measurable`]. Otherwise
    /// prints `what` and [`Self::describe`], so a skipped assertion never
    /// passes silently.
    pub fn measured_or_say_why(&self, what: &str) -> bool {
        if self.measurable() {
            return true;
        }
        println!("{what}: UNMEASURED, not asserted. {}.", self.describe());
        false
    }

    /// What the device did across the region, for a message that has to
    /// explain why a reading was not used.
    pub fn describe(&self) -> String {
        let memory = match (self.before_setup, self.after_setup, self.peak) {
            (Some(before), Some(after), Some(peak)) => format!(
                "device memory {before} bytes before setup, {after} after this run's own \
                 buffers ({} of its own), peaking at {peak} during the region, so {} arrived \
                 from elsewhere",
                after.saturating_sub(before),
                peak.saturating_sub(after)
            ),
            _ => "device memory unavailable from the driver".to_string(),
        };
        let engines = match self.neighbors() {
            None => "per-process GPU counters unavailable".to_string(),
            Some([]) => "no other CUDA process used the device".to_string(),
            Some(found) => format!(
                "other CUDA processes used the device: {}",
                found.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
            ),
        };
        format!("{memory}; {engines}")
    }
}

/// Other CUDA processes that used the device across a region.
#[allow(dead_code)]
mod neighbors {
    /// A process found using the device.
    pub struct Neighbor {
        pub pid: u32,
        pub name: String,
        /// Its busiest engine's utilization across the region, in
        /// percent, where the platform reports one.
        pub utilization: Option<f64>,
    }

    impl std::fmt::Display for Neighbor {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self.utilization {
                Some(u) => write!(f, "pid {} {} at {u:.1}% of an engine", self.pid, self.name),
                None => write!(f, "pid {} {}", self.pid, self.name),
            }
        }
    }

    #[cfg(windows)]
    pub use windows::Reading;

    #[cfg(target_os = "linux")]
    pub use linux::Reading;

    #[cfg(not(any(windows, target_os = "linux")))]
    pub use other::Reading;

    /// The per-process `GPU Engine` counters through PDH, and each busy
    /// process's module list through Toolhelp32.
    #[cfg(windows)]
    mod windows {
        use super::Neighbor;
        use core::ffi::c_void;
        use std::collections::HashMap;

        const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
        const PDH_MORE_DATA: u32 = 0x8000_07D2;
        /// `PDH_CSTATUS_VALID_DATA` and `PDH_CSTATUS_NEW_DATA`.
        const PDH_STATUS_GOOD: u32 = 1;
        const TH32CS_SNAPMODULE: u32 = 0x8;
        const TH32CS_SNAPMODULE32: u32 = 0x10;
        const INVALID_HANDLE_VALUE: *mut c_void = core::ptr::without_provenance_mut(usize::MAX);

        /// `PDH_FMT_COUNTERVALUE` read as a double.
        #[repr(C)]
        struct CounterValue {
            status: u32,
            double: f64,
        }

        /// `PDH_FMT_COUNTERVALUE_ITEM_W`.
        #[repr(C)]
        struct CounterItem {
            name: *const u16,
            value: CounterValue,
        }

        /// `MODULEENTRY32W`.
        #[repr(C)]
        struct ModuleEntry {
            size: u32,
            module_id: u32,
            process_id: u32,
            global_usage: u32,
            process_usage: u32,
            base: *mut u8,
            base_size: u32,
            handle: *mut c_void,
            module: [u16; 256],
            exe_path: [u16; 260],
        }

        #[link(name = "pdh")]
        unsafe extern "system" {
            fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut c_void) -> u32;
            fn PdhAddEnglishCounterW(
                query: *mut c_void,
                path: *const u16,
                user: usize,
                counter: *mut *mut c_void,
            ) -> u32;
            fn PdhCollectQueryData(query: *mut c_void) -> u32;
            fn PdhGetFormattedCounterArrayW(
                counter: *mut c_void,
                format: u32,
                bytes: *mut u32,
                count: *mut u32,
                items: *mut CounterItem,
            ) -> u32;
            fn PdhCloseQuery(query: *mut c_void) -> u32;
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
            fn Module32FirstW(snapshot: *mut c_void, entry: *mut ModuleEntry) -> i32;
            fn Module32NextW(snapshot: *mut c_void, entry: *mut ModuleEntry) -> i32;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }

        /// The shortest span between the two samples. The engine
        /// counters refresh every few tens of milliseconds, and across
        /// shorter spans they missed a neighbor busy at 100% of an
        /// engine: 0 of 5 at 2 ms, 16 of 20 at 20 ms and 60 of 60 at
        /// 50 ms on an RTX 5070 under Windows 11.
        const SHORTEST_SPAN: std::time::Duration = std::time::Duration::from_millis(50);

        /// A PDH query over every `GPU Engine` instance's utilization,
        /// collected once at its start and once at its finish, at least
        /// [`SHORTEST_SPAN`] apart.
        pub struct Reading {
            query: *mut c_void,
            counter: *mut c_void,
            opened: std::time::Instant,
        }

        impl Reading {
            /// Opens the query and takes its first sample, or `None`
            /// where PDH refuses.
            pub fn begin() -> Option<Self> {
                let path: Vec<u16> = "\\GPU Engine(*)\\Utilization Percentage"
                    .encode_utf16()
                    .chain(Some(0))
                    .collect();
                let mut query = core::ptr::null_mut();
                // SAFETY: a null source requests live data; `query` is a
                // live local the call writes.
                if unsafe { PdhOpenQueryW(core::ptr::null(), 0, &raw mut query) } != 0 {
                    return None;
                }
                // Owned from here, so an early return closes the query.
                let mut reading = Self {
                    query,
                    counter: core::ptr::null_mut(),
                    opened: std::time::Instant::now(),
                };
                // SAFETY: `query` came from PdhOpenQueryW, `path` is
                // nul-terminated, and the counter field is writable.
                if unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &raw mut reading.counter) }
                    != 0
                {
                    return None;
                }
                // SAFETY: `query` is open.
                if unsafe { PdhCollectQueryData(query) } != 0 {
                    return None;
                }
                reading.opened = std::time::Instant::now();
                Some(reading)
            }

            /// Takes the second sample, no sooner than [`SHORTEST_SPAN`]
            /// after the first, and returns the CUDA processes other than
            /// this one whose engines were busy between the two, or `None`
            /// where PDH gave no reading.
            pub fn finish(&self) -> Option<Vec<Neighbor>> {
                if let Some(rest) = SHORTEST_SPAN.checked_sub(self.opened.elapsed()) {
                    std::thread::sleep(rest);
                }
                // SAFETY: `query` is open for the life of `self`.
                if unsafe { PdhCollectQueryData(self.query) } != 0 {
                    return None;
                }
                let mut bytes = 0u32;
                let mut count = 0u32;
                // SAFETY: a null buffer requests the size the array needs.
                let sized = unsafe {
                    PdhGetFormattedCounterArrayW(
                        self.counter,
                        PDH_FMT_DOUBLE,
                        &raw mut bytes,
                        &raw mut count,
                        core::ptr::null_mut(),
                    )
                };
                if sized != PDH_MORE_DATA {
                    return None;
                }
                let mut buffer = vec![0u64; (bytes as usize).div_ceil(8)];
                // SAFETY: `buffer` holds `bytes` bytes, aligned for the
                // items PDH writes at its start and the names after them.
                let filled = unsafe {
                    PdhGetFormattedCounterArrayW(
                        self.counter,
                        PDH_FMT_DOUBLE,
                        &raw mut bytes,
                        &raw mut count,
                        buffer.as_mut_ptr().cast(),
                    )
                };
                if filled != 0 {
                    return None;
                }
                // SAFETY: PDH wrote `count` items at the start of `buffer`.
                let items = unsafe {
                    core::slice::from_raw_parts(buffer.as_ptr().cast::<CounterItem>(), count as usize)
                };
                let own = std::process::id();
                let mut busy: HashMap<u32, f64> = HashMap::new();
                for item in items {
                    if item.value.status > PDH_STATUS_GOOD || item.value.double <= 0.0 {
                        continue;
                    }
                    // SAFETY: each name is a nul-terminated string inside
                    // `buffer`, which outlives this loop.
                    let name = unsafe { wide_until_nul(item.name) };
                    let Some(pid) = pid_of(&name) else { continue };
                    if pid == own {
                        continue;
                    }
                    let most = busy.entry(pid).or_insert(0.0);
                    *most = most.max(item.value.double);
                }
                let mut found: Vec<Neighbor> = busy
                    .into_iter()
                    .filter_map(|(pid, utilization)| {
                        cuda_process_name(pid).map(|name| Neighbor {
                            pid,
                            name,
                            utilization: Some(utilization),
                        })
                    })
                    .collect();
                found.sort_by_key(|n| n.pid);
                Some(found)
            }
        }

        impl Drop for Reading {
            fn drop(&mut self) {
                // SAFETY: `query` came from PdhOpenQueryW and is closed
                // once; closing it removes its counter too.
                unsafe { PdhCloseQuery(self.query) };
            }
        }

        /// The pid in a `GPU Engine` instance name, `pid_<n>_luid_...`.
        fn pid_of(instance: &str) -> Option<u32> {
            instance.strip_prefix("pid_")?.split('_').next()?.parse().ok()
        }

        /// A nul-terminated UTF-16 string.
        ///
        /// # Safety
        ///
        /// `p` points at a nul-terminated string.
        unsafe fn wide_until_nul(p: *const u16) -> String {
            let mut len = 0;
            // SAFETY: the caller's contract bounds the walk at the nul.
            while unsafe { *p.add(len) } != 0 {
                len += 1;
            }
            // SAFETY: `len` units precede the nul.
            String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(p, len) })
        }

        /// The executable's name if `pid` has the CUDA driver loaded,
        /// and `None` if it has not or its modules cannot be read.
        fn cuda_process_name(pid: u32) -> Option<String> {
            // SAFETY: a snapshot of one process's modules; the handle is
            // closed below on every path.
            let snapshot =
                unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid) };
            if snapshot == INVALID_HANDLE_VALUE {
                return None;
            }
            // SAFETY: an all-zero MODULEENTRY32W is valid; `size` is set
            // before the first call, as the API requires.
            let mut entry: ModuleEntry = unsafe { core::mem::zeroed() };
            entry.size = core::mem::size_of::<ModuleEntry>() as u32;
            let mut exe = None;
            let mut cuda = false;
            // SAFETY: `snapshot` is open and `entry` is a live local.
            let mut more = unsafe { Module32FirstW(snapshot, &raw mut entry) } != 0;
            while more {
                let len = entry.module.iter().position(|&c| c == 0).unwrap_or(entry.module.len());
                let module = String::from_utf16_lossy(&entry.module[..len]);
                if module.eq_ignore_ascii_case("nvcuda64.dll") {
                    cuda = true;
                }
                exe.get_or_insert(module);
                // SAFETY: as above.
                more = unsafe { Module32NextW(snapshot, &raw mut entry) } != 0;
            }
            // SAFETY: `snapshot` came from CreateToolhelp32Snapshot.
            unsafe { CloseHandle(snapshot) };
            cuda.then(|| exe.unwrap_or_default())
        }

        const _: () = assert!(core::mem::size_of::<ModuleEntry>() == 1080);
    }

    /// The driver's compute-process list, from `nvidia-smi`.
    #[cfg(target_os = "linux")]
    mod linux {
        use super::Neighbor;
        use std::collections::BTreeMap;

        /// The compute processes listed at the start.
        pub struct Reading {
            at_start: Vec<(u32, String)>,
        }

        impl Reading {
            /// Lists the compute processes, or `None` where `nvidia-smi`
            /// gives no output.
            pub fn begin() -> Option<Self> {
                Some(Self { at_start: compute_processes()? })
            }

            /// The processes other than this one listed at the start or
            /// now, or `None` where `nvidia-smi` gives no output.
            pub fn finish(&self) -> Option<Vec<Neighbor>> {
                let own = std::process::id();
                let mut all: BTreeMap<u32, String> = BTreeMap::new();
                for (pid, name) in self.at_start.iter().cloned().chain(compute_processes()?) {
                    if pid != own {
                        all.insert(pid, name);
                    }
                }
                Some(
                    all.into_iter()
                        .map(|(pid, name)| Neighbor { pid, name, utilization: None })
                        .collect(),
                )
            }
        }

        fn compute_processes() -> Option<Vec<(u32, String)>> {
            let out = std::process::Command::new("nvidia-smi")
                .args(["--query-compute-apps=pid,process_name", "--format=csv,noheader"])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            Some(
                String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .filter_map(|line| {
                        let (pid, name) = line.split_once(',')?;
                        Some((pid.trim().parse().ok()?, name.trim().to_string()))
                    })
                    .collect(),
            )
        }
    }

    /// No per-process reading on other targets.
    #[cfg(not(any(windows, target_os = "linux")))]
    mod other {
        use super::Neighbor;

        pub struct Reading;

        impl Reading {
            pub fn begin() -> Option<Self> {
                None
            }

            pub fn finish(&self) -> Option<Vec<Neighbor>> {
                None
            }
        }
    }
}

/// Held for as long as one test needs the device. Dropping it releases
/// the device to the next waiter, in any test binary.
pub struct DeviceLock {
    path: PathBuf,
}

impl Drop for DeviceLock {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.path) {
            // The file should be exactly the one this guard created, so
            // its absence means another process judged it abandoned and
            // took the device while this test still held it. That is the
            // one way this lock fails to do its job, and it is worth
            // saying rather than dropping.
            eprintln!(
                "flynnel gpu test lock: releasing {} failed ({e}); another \
                 process took it as abandoned, so two held the device",
                self.path.display()
            );
        }
    }
}

/// How long a lock file may exist before a waiter treats it as abandoned
/// and takes the device anyway.
///
/// A process killed between creating the file and dropping its guard
/// leaves the file behind, and with no steal every later run on that
/// host waits forever. The window is longer than any GPU test here:
/// the slowest holds a rank past a 400 ms barrier deadline on top of an
/// NVRTC compile, and the whole gpu_peer_team binary runs in about
/// three seconds.
const STALE_AFTER: Duration = Duration::from_secs(120);

/// The longest a caller waits before concluding the holder is stuck
/// rather than slow. Above every GPU binary's runtime put together.
const GIVE_UP_AFTER: Duration = Duration::from_secs(600);

/// Whether the lock file has existed long enough to be treated as left
/// behind by a process that died holding it.
fn abandoned(path: &Path) -> bool {
    let created = match std::fs::metadata(path).and_then(|m| m.modified()) {
        Ok(t) => t,
        // Released between the failed create and this check, so there is
        // nothing to steal and the next create attempt will win it.
        Err(e) if e.kind() == ErrorKind::NotFound => return false,
        // On Windows a file another holder is still deleting refuses its
        // metadata with access denied; it is being released, not abandoned.
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return false,
        Err(e) => panic!("gpu test lock: cannot read {}: {e}", path.display()),
    };
    match created.elapsed() {
        Ok(age) => age > STALE_AFTER,
        // A timestamp in the future means the clock moved under us. The
        // file is not old, and guessing an age from a bad clock would
        // steal a lock somebody holds.
        Err(skew) => {
            eprintln!(
                "flynnel gpu test lock: {} is stamped {} in the future; \
                 waiting rather than treating it as abandoned",
                path.display(),
                skew.duration().as_secs()
            );
            false
        }
    }
}

/// Wait for exclusive use of the device, then take it.
///
/// The returned guard holds the device until it drops, including while
/// a panic unwinds, so a failing test does not strand the next one.
pub fn device() -> DeviceLock {
    let path = std::env::temp_dir().join("flynnel-gpu-test.lock");
    let waiting_since = Instant::now();
    loop {
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => return DeviceLock { path },
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            // On Windows, creating a file that another holder is still
            // deleting fails with access denied until the delete completes,
            // which is the same contention as a file that still exists.
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {}
            // A path that cannot be created at all is not contention.
            // Spinning on it would wait the full ten minutes and then
            // report a stuck holder that never existed.
            Err(e) => panic!("gpu test lock: cannot create {}: {e}", path.display()),
        }
        // A failed removal means another waiter cleared it first, which
        // gets to the same state; retry either way.
        if abandoned(&path) && std::fs::remove_file(&path).is_ok() {
            continue;
        }
        assert!(
            waiting_since.elapsed() < GIVE_UP_AFTER,
            "waited {} seconds for {}, longer than every GPU test in this \
             suite put together. Something holds the device and is not \
             releasing it.",
            GIVE_UP_AFTER.as_secs(),
            path.display()
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}
