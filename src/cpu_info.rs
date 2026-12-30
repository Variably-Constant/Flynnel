//! The processor: how many cores and threads it has, who made it, and which
//! instructions for waiting it runs.
//!
//! The pool takes the number of its workers from the counts here. The
//! number of logical processors is [`std::thread::available_parallelism`].
//! The operating system counts the cores, so a processor whose cores have
//! one thread, or whose cores do not all have the same number of threads,
//! is counted correctly.

#[cfg(target_arch = "x86_64")]
use crate::sched::set_once::FlagOnce;
use crate::sched::set_once::SetOnce;

/// CPU manufacturer identified by the CPUID leaf 0 vendor string.
/// Used by [`crate::sched::adaptive_variant_routing`] to gate the
/// per-vendor bisect-variant routing table.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// Intel CPUs: vendor string "GenuineIntel".
    Intel,
    /// AMD CPUs: vendor string "AuthenticAMD".
    Amd,
    /// Any other vendor (Centaur / Hygon / Zhaoxin / etc.) or
    /// non-x86_64 targets.
    Other,
}

/// Per-host snapshot used by [`crate::sched::arena_numa`] and
/// [`crate::sched::io_pool`].
#[derive(Copy, Clone, Debug)]
pub struct CpuInfo {
    /// How many logical processors this process can use.
    pub logical_threads: u32,
    /// How many threads a core runs at the same time. On a processor whose
    /// cores differ, it is the number for the cores that run the most.
    pub smt_threads_per_core: u8,
    /// The base-2 logarithm of `smt_threads_per_core`: 0 for one thread, 1
    /// for two.
    pub smt_threads_log2: u8,
    /// How many cores this process can use. When it can use only some of
    /// the logical processors, this is their share of the cores.
    pub physical_cores: u32,
    /// CPU vendor decoded from CPUID leaf 0. [`Vendor::Other`] on
    /// non-x86_64 targets.
    pub vendor: Vendor,
    /// CPU family from CPUID leaf 1 EAX (combined base + extended
    /// family). 0 on non-x86_64.
    pub family: u32,
    /// CPU model from CPUID leaf 1 EAX (combined base + extended
    /// model). 0 on non-x86_64.
    pub model: u32,
    /// CPU stepping from CPUID leaf 1 EAX bits 0-3. 0 on non-x86_64.
    pub stepping: u8,
}

impl CpuInfo {
    fn detect() -> Self {
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1) as u32;

        let (physical, smt) = match crate::numa_topology::processor_cores() {
            Some(found) => (found.cores_of(logical), found.most_on_one.min(128) as u8),
            None => {
                let smt = threads_per_core_from_cpuid();
                ((logical / u32::from(smt)).max(1), smt)
            }
        };
        let smt_log2 = smt.next_power_of_two().trailing_zeros() as u8;

        let (vendor, family, model, stepping) = detect_vendor_family_model();

        Self {
            logical_threads: logical,
            smt_threads_per_core: smt,
            smt_threads_log2: smt_log2,
            physical_cores: physical,
            vendor,
            family,
            model,
            stepping,
        }
    }

    /// How many cores `logical` of this process's logical processors have,
    /// rounded up. All of them have `physical_cores`.
    pub(crate) fn cores_of(&self, logical: usize) -> usize {
        let share = logical.saturating_mul(self.physical_cores as usize);
        share.div_ceil(self.logical_threads.max(1) as usize).max(1)
    }
}

/// Decode the CPU vendor and family/model/stepping via CPUID leaf 0
/// plus leaf 1. Per Intel SDM Vol. 2A and AMD APM Vol. 3: the
/// displayed family equals `base_family + extended_family` when
/// `base_family == 0xF`, otherwise just `base_family`. The displayed
/// model equals `(extended_model << 4) | base_model` when
/// `base_family` is exactly `0x6` (Intel Core) or `0xF` (NetBurst /
/// AMD Zen), otherwise just `base_model`. Both vendors follow the
/// same encoding; the bit positions are stable across generations.
#[cfg(target_arch = "x86_64")]
fn detect_vendor_family_model() -> (Vendor, u32, u32, u8) {
    use std::arch::x86_64::__cpuid;
    // Miri runs no CPUID.
    if cfg!(miri) {
        return (Vendor::Other, 0, 0, 0);
    }
    let leaf0 = __cpuid(0);
    let mut vendor_bytes = [0u8; 12];
    vendor_bytes[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor_bytes[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor_bytes[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor = match &vendor_bytes {
        b"GenuineIntel" => Vendor::Intel,
        b"AuthenticAMD" => Vendor::Amd,
        _ => Vendor::Other,
    };

    if leaf0.eax < 1 {
        return (vendor, 0, 0, 0);
    }
    let leaf1 = __cpuid(1);
    let eax = leaf1.eax;
    let base_family = (eax >> 8) & 0xF;
    let ext_family = (eax >> 20) & 0xFF;
    let base_model = (eax >> 4) & 0xF;
    let ext_model = (eax >> 16) & 0xF;
    let stepping = (eax & 0xF) as u8;

    // Per Intel SDM Vol. 2A and AMD APM Vol. 3: extended family
    // bits add to base_family only when base_family == 0xF;
    // extended model bits add to base_model when base_family is
    // 0x6 (Intel) or 0xF (both vendors). Modern silicon (Intel
    // Core, AMD Zen) all fall into family >= 0x6, so the
    // extended_model addition is the common case.
    let family = if base_family == 0xF {
        base_family + ext_family
    } else {
        base_family
    };
    let model = if base_family == 0xF || base_family == 0x6 {
        (ext_model << 4) | base_model
    } else {
        base_model
    };

    (vendor, family, model, stepping)
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_vendor_family_model() -> (Vendor, u32, u32, u8) {
    (Vendor::Other, 0, 0, 0)
}

/// Returns the cached CPU info snapshot. Probed once per process.
pub fn cpu_info() -> &'static CpuInfo {
    static CACHE: SetOnce<CpuInfo> = SetOnce::new();
    CACHE.get_or_build(CpuInfo::detect)
}

/// Dispatch-floor multiplier for small hosts. Work-stealing's
/// coordination cost has nothing to amortize against on machines
/// with fewer than 4 physical cores, so every inline-collapse /
/// heavy-override floor is scaled by this factor there: parallel
/// dispatch fires only when the workload is 4x past the normal
/// breakeven. 1 (no scaling) on 4+ physical-core hosts.
#[inline]
pub fn small_host_dispatch_factor() -> u64 {
    dispatch_factor_for_cores(cpu_info().physical_cores)
}

/// Pure mapping behind [`small_host_dispatch_factor`], separated so
/// the policy is testable on any host.
#[inline]
pub(crate) fn dispatch_factor_for_cores(physical_cores: u32) -> u64 {
    if physical_cores < 4 { 4 } else { 1 }
}

/// An estimate of the threads on a core, for a system that does not count its
/// cores. Bit 28 of EDX in CPUID leaf 1 is set when the package has more
/// than one logical processor, which is also true for several cores of one
/// thread each. The estimate is 2 when the bit is set and 1 when it is not.
#[cfg(target_arch = "x86_64")]
fn threads_per_core_from_cpuid() -> u8 {
    // Miri runs no CPUID.
    let several_processors =
        !cfg!(miri) && (std::arch::x86_64::__cpuid(1).edx >> 28) & 1 == 1;
    if several_processors { 2 } else { 1 }
}

/// An estimate of the threads on a core, for a system that does not count its
/// cores. Processors without CPUID are taken to run one thread on a core.
#[cfg(not(target_arch = "x86_64"))]
fn threads_per_core_from_cpuid() -> u8 {
    1
}

/// True when this host supports `MONITORX` / `MWAITX`, AMD's
/// user-mode monitor-wait. Detected via CPUID `Fn8000_0001`, ECX bit
/// 29.
///
/// AMD shipped this with Excavator in 2015, and no AMD part implements
/// WAITPKG, so it is what lets an AMD host wait without parking through
/// the kernel. Like `UMONITOR` / `UMWAIT` and unlike the ring-0
/// `MONITOR` / `MWAIT`, it is usable from user mode.
///
/// # This is a feature bit, never a family range
///
/// Every Zen part has the instruction in silicon and that says
/// nothing about whether a given machine will run it. Measured on
/// Ubuntu 24.04 in a virtual machine on a Ryzen 7 5700G: family `0x19`, model
/// `0x50`, and both `MONITORX` and `MONITOR` read false, because the
/// hypervisor masks them. A family-and-model table would have
/// concluded the opposite and emitted an instruction that host
/// cannot execute, on the scheduler's park path.
///
/// # The timeout is not the same quantity WAITPKG uses
///
/// `MWAITX` takes a relative timeout in TSC cycles in `EBX`, enabled
/// by `ECX` bit 1. `UMWAIT` takes an absolute TSC deadline in
/// `EDX:EAX`. Passing one where the other belongs returns at once or
/// overshoots, and neither faults, so a park built on the wrong one
/// looks like it works and simply is not fast.
///
/// Cached on first call via [`monitorx_available`].
#[cfg(target_arch = "x86_64")]
pub fn has_monitorx() -> bool {
    // Miri runs no CPUID.
    !cfg!(miri) && monitorx_available()
}

/// False: off x86-64 there is no `MONITORX` / `MWAITX`.
#[cfg(not(target_arch = "x86_64"))]
pub fn has_monitorx() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn monitorx_available() -> bool {
    static CACHE: FlagOnce = FlagOnce::new();
    CACHE.get_or_find(|| {
        use std::arch::x86_64::__cpuid;
        // The extended leaves are a separate space with their own
        // maximum, and on a host that does not implement them at all
        // this read returns whatever the basic leaves return.
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0001 {
            return false;
        }
        (__cpuid(0x8000_0001).ecx >> 29) & 1 == 1
    })
}

/// True when CPUID reports the WAITPKG instruction set extension,
/// `UMONITOR` / `UMWAIT` / `TPAUSE`: leaf 7 sub-leaf 0, ECX bit 5.
///
/// Reported by Tremont-based Atoms such as Elkhart Lake and Jasper
/// Lake, by Alder Lake and later client parts including their E-cores,
/// and by Sapphire Rapids and later Xeons. Ice Lake, Tiger Lake and
/// Lakefield do not report it, and no AMD part does: AMD's user-mode
/// monitor wait is [`has_monitorx`].
///
/// A report does not prove the instructions run. A hypervisor can
/// report the bit without enabling them for its guest, and each then
/// raises `#UD`. [`waitpkg_runs`] checks that, and it is what the
/// scheduler reads before issuing any of them.
///
/// Cached on first call via [`waitpkg_available`].
#[cfg(target_arch = "x86_64")]
pub fn has_waitpkg() -> bool {
    waitpkg_available()
}

/// False: off x86-64 there is no WAITPKG.
#[cfg(not(target_arch = "x86_64"))]
pub fn has_waitpkg() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
fn waitpkg_available() -> bool {
    static CACHE: FlagOnce = FlagOnce::new();
    CACHE.get_or_find(|| {
        // CPUID is a safe call in the current toolchain; both
        // __cpuid and __cpuid_count have stable safe surfaces.
        // We first check that leaf 7 is supported by reading the
        // max-leaf id from CPUID leaf 0.
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        let max_leaf = __cpuid(0).eax;
        if max_leaf < 7 {
            return false;
        }
        // CPUID leaf 7, sub-leaf 0, ECX bit 5 = WAITPKG.
        let r = __cpuid_count(7, 0);
        (r.ecx >> 5) & 1 == 1
    })
}

/// True when CPUID reports WAITPKG and `UMONITOR`, `UMWAIT` and
/// `TPAUSE` each ran once in this process without a fault.
///
/// The first call on a host where [`has_waitpkg`] is true tries the
/// three where a fault cannot end the process: in a forked child on
/// Linux and FreeBSD, under a vectored exception handler on Windows.
/// Linux first calls `prctl(PR_GET_TSC)`, because `UMWAIT` and `TPAUSE`
/// raise `#GP` on a thread whose time-stamp counter reads fault. A
/// fault, a trial that could not run, and every other target return
/// false, and the process then waits without WAITPKG. Later calls read
/// the cached result, and a host without the bit tries nothing. Callers
/// whose first calls meet each try the three, the first result stored
/// is kept, and each trial's state is its own thread's or child's.
///
/// A fork costs more the more memory the process has mapped.
#[cfg(target_arch = "x86_64")]
pub fn waitpkg_runs() -> bool {
    static RUNS: FlagOnce = FlagOnce::new();
    RUNS.get_or_find(|| {
        // Miri runs no CPUID.
        if cfg!(miri) || !has_waitpkg() || !trial::time_stamp_counter_readable() {
            return false;
        }
        #[cfg(test)]
        WAITPKG_TRIALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        trial::runs(trial::Trial::Waitpkg)
    })
}

/// False: off x86-64 there is no WAITPKG.
#[cfg(not(target_arch = "x86_64"))]
pub fn waitpkg_runs() -> bool {
    false
}

/// WAITPKG trials this process has run.
#[cfg(all(test, target_arch = "x86_64"))]
static WAITPKG_TRIALS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Instructions a fault may refuse, tried once where the fault cannot
/// end the process.
#[cfg(target_arch = "x86_64")]
mod trial {
    /// The instructions a trial runs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Trial {
        /// `UMONITOR`, `UMWAIT` and `TPAUSE`, the two waits given a
        /// deadline already passed, so each returns at once where it
        /// runs.
        Waitpkg,
        /// `UD2`, which raises `#UD` on every processor.
        #[cfg(test)]
        Undefined,
        /// `NOP`, which runs on every processor.
        #[cfg(test)]
        Nop,
    }

    /// Runs `trial`, first writing to `resume` the address just past
    /// its last instruction, where a fault in it resumes.
    ///
    /// # Safety
    ///
    /// `resume` must be valid for a write, and a trial that may fault
    /// must run where the fault does not end the process.
    #[cfg(any(windows, target_os = "linux", target_os = "freebsd"))]
    unsafe fn run(trial: Trial, resume: *mut u64) {
        match trial {
            Trial::Waitpkg => {
                let line = 0u64;
                // SAFETY: `_rdtsc` reads the time-stamp counter and has
                // no other effect.
                let deadline = unsafe { core::arch::x86_64::_rdtsc() };
                // SAFETY: the caller's contract. UMONITOR applies the
                // checks of a one-byte read to a live local, and the two
                // waits write only flags.
                unsafe {
                    core::arch::asm!(
                        "lea {scratch}, [rip + 2f]",
                        "mov qword ptr [{resume}], {scratch}",
                        "umonitor {line}",
                        "umwait {control:e}",
                        "tpause {control:e}",
                        "2:",
                        scratch = out(reg) _,
                        resume = in(reg) resume,
                        line = in(reg) core::ptr::from_ref(&line),
                        control = in(reg) 1u32,
                        in("eax") deadline as u32,
                        in("edx") (deadline >> 32) as u32,
                        options(nostack),
                    );
                }
            }
            #[cfg(test)]
            // SAFETY: the caller's contract.
            Trial::Undefined => unsafe {
                core::arch::asm!(
                    "lea {scratch}, [rip + 2f]",
                    "mov qword ptr [{resume}], {scratch}",
                    "ud2",
                    "2:",
                    scratch = out(reg) _,
                    resume = in(reg) resume,
                    options(nostack),
                );
            },
            #[cfg(test)]
            // SAFETY: the caller's contract.
            Trial::Nop => unsafe {
                core::arch::asm!(
                    "lea {scratch}, [rip + 2f]",
                    "mov qword ptr [{resume}], {scratch}",
                    "nop",
                    "2:",
                    scratch = out(reg) _,
                    resume = in(reg) resume,
                    options(nostack),
                );
            },
        }
    }

    /// Whether this thread may read the time-stamp counter, which
    /// `UMWAIT` and `TPAUSE` need: they raise `#GP` where reads fault.
    #[cfg(target_os = "linux")]
    pub(super) fn time_stamp_counter_readable() -> bool {
        let mut state: core::ffi::c_int = 0;
        // SAFETY: PR_GET_TSC writes one int through the pointer, which
        // is a live local.
        let rc = unsafe { ffi::prctl(ffi::PR_GET_TSC, &raw mut state) };
        rc != 0 || state != ffi::PR_TSC_SIGSEGV
    }

    /// True: off Linux nothing is queried, and the trial meets such a
    /// fault itself.
    #[cfg(not(target_os = "linux"))]
    pub(super) fn time_stamp_counter_readable() -> bool {
        true
    }

    /// Whether `trial` runs without a fault, tried in a forked child
    /// that exits 0 once the trial has run; a fault ends it with its
    /// signal, and it writes no core.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(super) fn runs(trial: Trial) -> bool {
        // SAFETY: the child makes only system calls around the trial,
        // none taking a lock a thread of the parent could have held at
        // the fork.
        let child = unsafe { ffi::fork() };
        if child == 0 {
            let mut resume = 0u64;
            // SAFETY: as above. The defaults make a fault end the child
            // with its signal whatever handler the parent installed, and
            // `resume` is the child's own local.
            unsafe {
                ffi::no_core_dump();
                ffi::signal(ffi::SIGILL, ffi::SIG_DFL);
                ffi::signal(ffi::SIGSEGV, ffi::SIG_DFL);
                ffi::signal(ffi::SIGBUS, ffi::SIG_DFL);
                run(trial, &raw mut resume);
                ffi::_exit(0)
            }
        }
        if child < 0 {
            untried(&std::io::Error::last_os_error());
            return false;
        }
        let mut status: core::ffi::c_int = 0;
        loop {
            // SAFETY: `child` is this process's child and `status` is a
            // live local.
            if unsafe { ffi::waitpid(child, &raw mut status, 0) } == child {
                // Zero is a normal exit with status 0.
                return status == 0;
            }
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                untried(&e);
                return false;
            }
        }
    }

    #[cfg(windows)]
    thread_local! {
        /// Where a fault in this thread's trial resumes, and 0 outside
        /// one.
        static RESUME: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
        /// Whether this thread's trial faulted.
        static FAULTED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    /// Resumes a trial that raised `#UD`, or `#GP` on an instruction its
    /// level may not run, past its instructions, and passes every other
    /// exception on.
    #[cfg(windows)]
    unsafe extern "system" fn on_fault(pointers: *mut ffi::ExceptionPointers) -> i32 {
        // Neither cell has a destructor, so reading one on any thread
        // never meets a destroyed key.
        let resume = RESUME.with(core::cell::Cell::get);
        if resume == 0 {
            return ffi::EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: the system passes the records of the exception it is
        // dispatching, valid for this call.
        let (record, context) = unsafe { (&*(*pointers).record, &mut *(*pointers).context) };
        if record.code != ffi::EXCEPTION_ILLEGAL_INSTRUCTION
            && record.code != ffi::EXCEPTION_PRIV_INSTRUCTION
        {
            return ffi::EXCEPTION_CONTINUE_SEARCH;
        }
        FAULTED.with(|faulted| faulted.set(true));
        context.rip = resume;
        ffi::EXCEPTION_CONTINUE_EXECUTION
    }

    /// Whether `trial` runs without a fault, tried on this thread under
    /// a vectored exception handler that resumes a faulting trial past
    /// it.
    #[cfg(windows)]
    pub(super) fn runs(trial: Trial) -> bool {
        // SAFETY: the handler reads only this module's thread-local cells
        // and changes only the context of a fault inside a trial.
        let handler = unsafe { ffi::AddVectoredExceptionHandler(1, on_fault) };
        if handler.is_null() {
            untried(&"the system refused the exception handler");
            return false;
        }
        FAULTED.with(|faulted| faulted.set(false));
        let resume = RESUME.with(core::cell::Cell::as_ptr);
        // SAFETY: `resume` is this thread's cell, valid for the call, and
        // the handler resumes a fault in the trial at the address
        // written there.
        unsafe { run(trial, resume) };
        RESUME.with(|cell| cell.set(0));
        // SAFETY: `handler` came from AddVectoredExceptionHandler above
        // and is removed once.
        if unsafe { ffi::RemoveVectoredExceptionHandler(handler) } == 0 {
            notice!(
                "flynnel waitpkg: a trial's exception handler stayed installed: {}",
                std::io::Error::last_os_error()
            );
        }
        !FAULTED.with(core::cell::Cell::get)
    }

    /// False: no other target runs a trial.
    #[cfg(not(any(windows, target_os = "linux", target_os = "freebsd")))]
    pub(super) fn runs(_trial: Trial) -> bool {
        false
    }

    /// Says that WAITPKG went untried, and why. The trial runs at most
    /// once per process, so this says it at most once.
    #[cfg(any(windows, target_os = "linux", target_os = "freebsd"))]
    fn untried(why: &dyn core::fmt::Display) {
        notice!("flynnel waitpkg: not tried ({why}), so this process waits without it");
    }

    /// The system calls a Unix trial makes, declared here rather than
    /// taken from a crate.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    mod ffi {
        use core::ffi::c_int;

        pub(super) const SIGILL: c_int = 4;
        pub(super) const SIGSEGV: c_int = 11;
        #[cfg(target_os = "linux")]
        pub(super) const SIGBUS: c_int = 7;
        #[cfg(target_os = "freebsd")]
        pub(super) const SIGBUS: c_int = 10;
        /// `SIG_DFL`, as `signal` takes it.
        pub(super) const SIG_DFL: usize = 0;

        #[link(name = "c")]
        unsafe extern "C" {
            pub(super) fn fork() -> c_int;
            pub(super) fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
            pub(super) fn signal(signum: c_int, handler: usize) -> usize;
            pub(super) fn _exit(status: c_int) -> !;
        }

        #[cfg(target_os = "linux")]
        pub(super) const PR_SET_DUMPABLE: c_int = 4;
        #[cfg(target_os = "linux")]
        pub(super) const PR_GET_TSC: c_int = 25;
        #[cfg(target_os = "linux")]
        pub(super) const PR_TSC_SIGSEGV: c_int = 2;

        #[cfg(target_os = "linux")]
        #[link(name = "c")]
        unsafe extern "C" {
            pub(super) fn prctl(option: c_int, ...) -> c_int;
        }

        #[cfg(target_os = "freebsd")]
        const RLIMIT_CORE: c_int = 4;

        /// `struct rlimit`.
        #[cfg(target_os = "freebsd")]
        #[repr(C)]
        struct Rlimit {
            cur: i64,
            max: i64,
        }

        #[cfg(target_os = "freebsd")]
        #[link(name = "c")]
        unsafe extern "C" {
            fn setrlimit(resource: c_int, rlim: *const Rlimit) -> c_int;
        }

        /// Keeps a fault in the calling process from writing a core.
        ///
        /// # Safety
        ///
        /// Called only in a forked child that is about to run a trial.
        pub(super) unsafe fn no_core_dump() {
            // SAFETY: PR_SET_DUMPABLE takes its value as the second
            // argument and reads no memory of the caller's.
            #[cfg(target_os = "linux")]
            unsafe {
                let not_dumpable: core::ffi::c_ulong = 0;
                prctl(PR_SET_DUMPABLE, not_dumpable);
            }
            // SAFETY: the limit is a live local the call only reads.
            #[cfg(target_os = "freebsd")]
            unsafe {
                setrlimit(RLIMIT_CORE, &Rlimit { cur: 0, max: 0 });
            }
        }
    }

    /// What a Windows trial reads and calls, declared here rather than
    /// taken from a crate.
    #[cfg(windows)]
    mod ffi {
        /// The leading field of `EXCEPTION_RECORD`.
        #[repr(C)]
        pub(super) struct ExceptionRecord {
            pub(super) code: u32,
        }

        /// The x64 `CONTEXT` as far as `Rip`, the one field read or
        /// written here.
        #[repr(C)]
        pub(super) struct Context {
            _homes: [u64; 6],
            _flags_and_mxcsr: [u32; 2],
            _segments: [u16; 6],
            _eflags: u32,
            _debug: [u64; 6],
            _integer: [u64; 16],
            pub(super) rip: u64,
        }

        const _: () = assert!(core::mem::offset_of!(Context, rip) == 0xF8);

        #[repr(C)]
        pub(super) struct ExceptionPointers {
            pub(super) record: *mut ExceptionRecord,
            pub(super) context: *mut Context,
        }

        pub(super) const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
        pub(super) const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
        pub(super) const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
        pub(super) const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            pub(super) fn AddVectoredExceptionHandler(
                first: u32,
                handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
            ) -> *mut core::ffi::c_void;
            pub(super) fn RemoveVectoredExceptionHandler(handle: *mut core::ffi::c_void) -> u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_info_is_cached() {
        let a = cpu_info() as *const _;
        let b = cpu_info() as *const _;
        assert_eq!(a, b);
    }

    #[test]
    fn the_monitor_wait_detections_are_cached_and_agree_with_themselves() {
        // Neither bit can be asserted to a value: this runs on hosts
        // that have one, the other or neither, and a test pinning a
        // value would be pinning the machine. What can be asserted
        // is that each returns the same thing twice, which is what a
        // set-once flag is for and what a caller branching on it needs.
        assert_eq!(has_monitorx(), has_monitorx());
        assert_eq!(has_waitpkg(), has_waitpkg());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn monitorx_is_never_claimed_without_the_extended_leaf_that_has_it() {
        // The one relationship that is true on every x86-64 host: the
        // bit is in Fn8000_0001, so claiming it while the extended
        // leaves stop short of that would mean the detection read a
        // leaf the host does not implement and believed the result.
        use std::arch::x86_64::__cpuid;
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0001 {
            assert!(
                !has_monitorx(),
                "claimed MONITORX while the extended leaves stop at {max_ext:#x}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn monitorx_matches_a_second_independent_read_of_the_bit() {
        // Reads the bit again here rather than trusting the cached
        // value, so a detection that looked at the wrong leaf or
        // shifted by the wrong amount fails rather than agreeing with
        // itself. Measured in a virtual machine on a Ryzen 7 5700G this catches nothing
        // because both are false; on a host that has the bit it is
        // the only check that the right bit was read.
        use std::arch::x86_64::__cpuid;
        let expected = __cpuid(0x8000_0000).eax >= 0x8000_0001
            && (__cpuid(0x8000_0001).ecx >> 29) & 1 == 1;
        assert_eq!(has_monitorx(), expected);
    }

    #[test]
    fn detected_values_are_sane() {
        let info = cpu_info();
        assert!(info.logical_threads >= 1);
        assert!(info.physical_cores >= 1);
        assert!(info.physical_cores <= info.logical_threads);
        assert!(info.smt_threads_per_core >= 1);
        assert!(
            info.physical_cores * u32::from(info.smt_threads_per_core) >= info.logical_threads,
            "no core has more threads than smt_threads_per_core"
        );
        assert_eq!(
            1u32 << info.smt_threads_log2,
            u32::from(info.smt_threads_per_core).next_power_of_two()
        );
    }

    /// A processor with eight cores of two threads and four cores of one.
    #[test]
    fn a_node_has_its_share_of_the_cores() {
        let info = CpuInfo {
            logical_threads: 20,
            smt_threads_per_core: 2,
            smt_threads_log2: 1,
            physical_cores: 12,
            ..*cpu_info()
        };
        assert_eq!(info.cores_of(20), 12);
        assert_eq!(info.cores_of(10), 6);
        assert_eq!(info.cores_of(1), 1);
        assert_eq!(info.cores_of(0), 1, "a node always gets one worker");
    }

    /// A trial that faults returns false and the process goes on; one
    /// that does not returns true. Twice, so a trial leaves nothing
    /// behind that changes the next: a handler still installed, or a
    /// cell still set.
    #[cfg(all(
        target_arch = "x86_64",
        any(windows, target_os = "linux", target_os = "freebsd")
    ))]
    #[test]
    fn a_trial_returns_whether_its_instructions_ran() {
        for _ in 0..2 {
            assert!(
                !trial::runs(trial::Trial::Undefined),
                "UD2 raises #UD on every processor"
            );
            assert!(trial::runs(trial::Trial::Nop), "NOP runs on every processor");
        }
    }

    /// The WAITPKG result is cached, comes from a trial on a host whose
    /// CPUID reports WAITPKG and whose threads may read the time-stamp
    /// counter, and no trial runs on a host whose CPUID does not.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn waitpkg_is_tried_only_where_cpuid_reports_it() {
        let runs = waitpkg_runs();
        assert_eq!(waitpkg_runs(), runs, "the result is cached");
        let trials = WAITPKG_TRIALS.load(core::sync::atomic::Ordering::Relaxed);
        if has_waitpkg() {
            if trial::time_stamp_counter_readable() {
                assert!(trials >= 1, "a result for a host reporting WAITPKG came from no trial");
            }
        } else {
            assert!(!runs, "WAITPKG runs on a host whose CPUID does not report it");
            assert_eq!(trials, 0, "a trial ran on a host whose CPUID does not report WAITPKG");
        }
    }
}
