//! `Parker`: per-worker park / unpark primitive with a yield-N-then-
//! park spin floor.
//!
//! Built on `std::thread::{park, current().unpark()}`. The std
//! primitive provides the permit-based race resolution: if `unpark`
//! is called before `park`, the permit is stored and the next
//! `park` returns immediately. That eliminates the lost-wakeup
//! window the rayon JEC protocol exists to solve, in exchange for
//! the (cheap) cost of always calling `unpark` even when no one is
//! parked.
//!
//!
//! ## Spin floor policy
//!
//! - Local tier: 8 rounds of `thread::yield_now()` before parking
//!   (per [`crate::sched::SchedTier::spin_rounds`]). Sub-microsecond
//!   work avoids the syscall.
//! - Hierarchical tier: 32 rounds. Multi-microsecond work amortizes
//!   the park / unpark pair.
//! - Federated tier: 0 rounds (direct park). Federated jobs are
//!   millisecond-scale; throughput beats latency.
//!
//! `Parker` accepts the spin-round count at construction so it
//! works across tiers without conditional plumbing.

use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, Thread};

/// Selects how the [`Parker`] waits after the spin floor is exhausted.
///
/// A park starts on [`WaitStrategy::StdPark`] on every host, and
/// [`wait_controller`] races the host's monitor wait against it, moving
/// the parkers that follow it to whichever wakes faster here:
/// [`WaitStrategy::Waitpkg`] where [`crate::cpu_info::waitpkg_runs`],
/// otherwise [`WaitStrategy::Monitorx`] where CPUID reports MONITORX,
/// as every AMD part from Excavator on does unless a hypervisor masks
/// it. [`WaitStrategy::pick`] answers which applies now.
///
/// The strategy is observable via [`Parker::wait_strategy`] for
/// diagnostics + per-host bench gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitStrategy {
    /// `std::thread::park()`. Permits-based; cross-platform; always
    /// works. A kernel transition on the wait path.
    StdPark,
    /// `UMONITOR` + `UMWAIT`: halts the logical CPU until a store to
    /// the monitored cache line, an interrupt or a deadline, without a
    /// syscall. Available where [`crate::cpu_info::waitpkg_runs`] is
    /// true. No WAITPKG part has been measured here.
    Waitpkg,
    /// `MONITORX` + `MWAITX`. AMD's user-mode monitor-wait, the same
    /// wake-on-store behavior as the WAITPKG pair. Available if and
    /// only if [`crate::cpu_info::has_monitorx`] is true.
    ///
    /// MWAITX takes a relative count of cycles in EBX where UMWAIT
    /// takes an absolute TSC deadline in EDX:EAX. The two are not the
    /// same quantity, and how far one EBX unit reaches is a property
    /// of the part rather than a constant: on a Ryzen 9 7900X one unit
    /// measures half an RDTSC cycle. Nothing in CPUID reports that
    /// ratio, and a busy host also returns from MWAITX early by an
    /// amount that varies between runs.
    /// [`Parker::wait_via_monitor`] therefore re-arms toward its own
    /// deadline rather than trusting one instruction to reach it,
    /// which is what makes the arm indifferent to both.
    Monitorx,
}

/// Waits that found the monitor not holding, since process start.
///
/// Each such wait ended in its own fallback: the kernel park for a
/// parker, and `TPAUSE` slices for a WAITPKG wait that stands in for a
/// spin. None changes how a later wait starts.
static MONITOR_DOUBTS: AtomicU32 = AtomicU32::new(0);

/// How long the judged arms took in the most recent wait that found
/// the monitor not holding, in RDTSC cycles.
static LAST_DOUBT_CYCLES: AtomicU64 = AtomicU64::new(0);

/// Arms a wait issues, each coming back with its line unchanged,
/// before it judges whether the monitor holds.
#[cfg(target_arch = "x86_64")]
const ARMS_BEFORE_JUDGING: u32 = 4;

/// Below this many RDTSC cycles across the judged arms, the monitor did
/// not hold. Measured on AMD: four arms on a monitor that never armed
/// took 9,476 cycles on a Ryzen 9 7900X and 6,424 on a Ryzen 7 2700,
/// and four that armed and were cut short under load took 420,791 on
/// the 7900X. No WAITPKG part has been measured.
#[cfg(target_arch = "x86_64")]
const ARMS_TOO_FAST_CYCLES: u64 = 50_000;

/// Record one wait that found the monitor not holding.
#[cfg(target_arch = "x86_64")]
fn note_monitor_does_not_hold(span_cycles: u64) {
    LAST_DOUBT_CYCLES.store(span_cycles, Ordering::Relaxed);
    MONITOR_DOUBTS.fetch_add(1, Ordering::Relaxed);
}

/// Waits that have found the monitor not holding, and how long the
/// judged arms took in the most recent of them, in RDTSC cycles.
///
/// For benches and diagnostics. A span near four times the instruction
/// pair is a monitor that never armed; hundreds of thousands is one
/// that armed and was ended by something else. A count that rises
/// across a bench group says some of its waits ended in their
/// fallback.
pub fn monitor_doubts() -> (u32, u64) {
    (
        MONITOR_DOUBTS.load(Ordering::Relaxed),
        LAST_DOUBT_CYCLES.load(Ordering::Relaxed),
    )
}

/// Always true: no wait gives the monitor up for the process.
///
/// A wait whose monitor does not hold ends in its own fallback and is
/// counted by [`monitor_doubts`], which is what to read instead.
#[deprecated(
    note = "no wait gives the monitor up for the process; read monitor_doubts(), \
            which counts the waits that found it not holding"
)]
pub fn monitor_wait_held() -> bool {
    true
}

/// The cycle counter, for a caller sizing one wait against another on
/// this host and this moment rather than against a constant.
#[inline]
pub(crate) fn cycles_now() -> u64 {
    tsc_now()
}

/// Waits that took the host's monitor for part of a latch spin, since
/// process start. Zero unless [`crate::sched::levers::latch_monitor`]
/// is on and the host has a monitor that holds, which is what a
/// harness reads to tell an arm that engaged from one that did not.
pub fn total_latch_monitor_waits() -> u64 {
    LATCH_MONITOR_WAITS.load(Ordering::Relaxed)
}

static LATCH_MONITOR_WAITS: AtomicU64 = AtomicU64::new(0);

/// Monitor armings issued inside those waits, since process start.
///
/// A wait that reached the monitor rung is one thing and the number of
/// times it armed the monitor is another: the rung is a loop, so a
/// single wait can arm once or thousands of times depending on how its
/// per-wait budget divides into the span it stands in for. Each arming
/// is a MONITORX and an MWAITX and the two reads of the clock around
/// them, so this over [`total_latch_monitor_waits`] is what the rung
/// costs per wait, and it is not visible from the wait count alone.
pub fn total_latch_monitor_arms() -> u64 {
    LATCH_MONITOR_ARMS.load(Ordering::Relaxed)
}

static LATCH_MONITOR_ARMS: AtomicU64 = AtomicU64::new(0);

/// Record one arming of the monitor inside a latch wait's monitor
/// rung. Untraced: a rung can issue thousands of these and a trace
/// event each would cost more than the thing being measured.
#[inline]
pub(crate) fn note_latch_monitor_arm() {
    LATCH_MONITOR_ARMS.fetch_add(1, Ordering::Relaxed);
}

/// Waits on a shared-memory backend's result cell that reached the
/// monitor rung of their spin phase, since process start. Zero unless
/// [`crate::sched::levers::backend_spin_monitor`] is on and the host has
/// a monitor that holds, which is what a harness reads to tell an arm
/// that engaged from one that did not.
pub fn total_backend_monitor_waits() -> u64 {
    BACKEND_MONITOR_WAITS.load(Ordering::Relaxed)
}

static BACKEND_MONITOR_WAITS: AtomicU64 = AtomicU64::new(0);

/// Monitor armings issued inside those waits, since process start; over
/// [`total_backend_monitor_waits`] it is what the rung costs per wait,
/// as [`total_latch_monitor_arms`] is for a latch.
pub fn total_backend_monitor_arms() -> u64 {
    BACKEND_MONITOR_ARMS.load(Ordering::Relaxed)
}

static BACKEND_MONITOR_ARMS: AtomicU64 = AtomicU64::new(0);

/// Record that one backend wait reached its monitor rung.
#[cfg(feature = "shared-memory-worker-reference")]
#[inline]
pub(crate) fn note_backend_monitor_wait() {
    BACKEND_MONITOR_WAITS.fetch_add(1, Ordering::Relaxed);
}

/// Record one arming of the monitor inside a backend wait's rung.
/// Untraced, for the reason [`note_latch_monitor_arm`] is.
#[cfg(feature = "shared-memory-worker-reference")]
#[inline]
pub(crate) fn note_backend_monitor_arm() {
    BACKEND_MONITOR_ARMS.fetch_add(1, Ordering::Relaxed);
}

/// Record that one latch wait reached its monitor rung, and trace it
/// where tracing is on. `slot` distinguishes the slot path's wait from
/// a `LockLatch`'s, which take the same rung at different call sites.
#[inline]
pub(crate) fn note_latch_monitor_wait(slot: bool) {
    LATCH_MONITOR_WAITS.fetch_add(1, Ordering::Relaxed);
    if crate::sched::trace::is_enabled() {
        crate::sched::trace::emit(
            crate::sched::trace::TraceEvent::LatchMonitor,
            monitor_trace_code() | (u32::from(slot) * 32),
        );
    }
}

/// The user-mode monitor-wait pair a host has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Monitor {
    /// `UMONITOR` and `UMWAIT`, with `TPAUSE` beside them.
    Waitpkg,
    /// `MONITORX` and `MWAITX`.
    Monitorx,
}

/// The pair this host's monitor waits use: WAITPKG where
/// [`crate::cpu_info::waitpkg_runs`], otherwise MONITORX where CPUID
/// reports it, otherwise none. One cached load after the first call.
fn monitor_pair() -> Option<Monitor> {
    // 1 for WAITPKG, 2 for MONITORX, 0 for neither.
    static PAIR: crate::sched::set_once::WordOnce = crate::sched::set_once::WordOnce::new();
    let pair = PAIR.get_or_find(|| {
        if crate::cpu_info::waitpkg_runs() {
            1
        } else if crate::cpu_info::has_monitorx() {
            2
        } else {
            0
        }
    });
    match pair {
        1 => Some(Monitor::Waitpkg),
        2 => Some(Monitor::Monitorx),
        _ => None,
    }
}

/// The trace payload naming this host's pair: 1 for WAITPKG, 2 for
/// MONITORX.
pub(crate) fn monitor_trace_code() -> u32 {
    if monitor_pair() == Some(Monitor::Waitpkg) {
        1
    } else {
        2
    }
}

/// Arms `pair`'s monitor on the line holding `line`.
///
/// # Safety
///
/// `line` points into a live object, and this host runs `pair`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn arm(pair: Monitor, line: *const u8) {
    match pair {
        // SAFETY: the caller's contract.
        Monitor::Waitpkg => unsafe {
            core::arch::asm!(
                "umonitor rax",
                in("rax") line,
                options(nostack, preserves_flags),
            );
        },
        // SAFETY: the caller's contract. ECX and EDX carry the only
        // defined values, zero and zero, as operands rather than
        // through `xor`, which would write the flags this block keeps.
        // Encoded as bytes because the mnemonic needs a target feature
        // this crate does not set.
        Monitor::Monitorx => unsafe {
            core::arch::asm!(
                ".byte 0x0f, 0x01, 0xfa",
                in("rax") line,
                in("ecx") 0u32,
                in("edx") 0u32,
                options(nostack, preserves_flags),
            );
        },
    }
}

/// Waits on the monitor [`arm`] set until a store to its line, an
/// interrupt, or `deadline` on the TSC, in the lightest state each pair
/// offers: C0.1 for `UMWAIT`, C0 for `MWAITX`. Answers whether the
/// operating system's limit ended the wait, which only `UMWAIT`
/// reports. `MWAITX`'s count is taken from `now`, a TSC reading from
/// before the call.
///
/// # Safety
///
/// This host runs `pair`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn wait_armed(pair: Monitor, now: u64, deadline: u64) -> bool {
    match pair {
        Monitor::Waitpkg => {
            let capped: u8;
            // SAFETY: the caller's contract. UMWAIT writes CF, which is
            // read here.
            unsafe {
                core::arch::asm!(
                    "umwait {control:e}",
                    "setc {capped}",
                    control = in(reg) 1u32,
                    capped = out(reg_byte) capped,
                    in("eax") deadline as u32,
                    in("edx") (deadline >> 32) as u32,
                    options(nostack),
                );
            }
            capped != 0
        }
        Monitor::Monitorx => {
            // The remaining TSC cycles, unscaled: an EBX unit is never
            // longer than a cycle, half of one on a Ryzen 9 7900X, so
            // the wait ends at or before the deadline. EBX is 32 bits,
            // so a longer span asks for the most it can hold. Never
            // zero: a zero count with the timer bit set is an unbounded
            // wait on Zen 1 and Zen+.
            let ask = u32::try_from(deadline.saturating_sub(now))
                .unwrap_or(u32::MAX)
                .max(1);
            // SAFETY: the caller's contract. EAX[7:4] is the requested
            // C-state minus one, so 0xF0 asks for C0; ECX bit 1 enables
            // the EBX timer. rbx is reserved by LLVM and cannot be an
            // operand, so it is saved and restored inside the block,
            // which therefore does not claim `nostack`.
            unsafe {
                core::arch::asm!(
                    "push rbx",
                    "mov ebx, {ask:e}",
                    ".byte 0x0f, 0x01, 0xfb",
                    "pop rbx",
                    ask = in(reg) ask,
                    inout("eax") 0xF0u32 => _,
                    inout("ecx") 2u32 => _,
                );
            }
            false
        }
    }
}

/// Pauses until `deadline` on the TSC or an interrupt, in C0.1.
///
/// # Safety
///
/// This host runs WAITPKG.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pause_until(deadline: u64) {
    // SAFETY: the caller's contract. TPAUSE writes CF.
    unsafe {
        core::arch::asm!(
            "tpause {control:e}",
            control = in(reg) 1u32,
            in("eax") deadline as u32,
            in("edx") (deadline >> 32) as u32,
            options(nostack),
        );
    }
}

/// One wait that stands in for a spin on one line.
///
/// On a WAITPKG host the wait judges its first arms. An arm that
/// reached its deadline, or that `UMWAIT` reports the operating
/// system's limit ended, held; [`ARMS_BEFORE_JUDGING`] arms that came
/// back early with the line unchanged, taking fewer than
/// [`ARMS_TOO_FAST_CYCLES`] between them, mean `UMONITOR` did not arm,
/// and the rest of the wait sleeps in `TPAUSE` slices, each as long as
/// the wait has already run and cut at the step's deadline.
///
/// A MONITORX wait is not judged and re-arms through its span. `MWAITX`
/// counts units no CPUID leaf sizes, half a TSC cycle on a Ryzen 9
/// 7900X, so a short arm that held ends at its own timer and cannot be
/// told from one that never armed.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct LineWait {
    pair: Monitor,
    /// TSC when the wait began, which a slice's length is read from.
    start: u64,
    /// Arms counted toward the judgment.
    judged: u32,
    /// Cycles those arms took.
    judged_cycles: u64,
    stage: LineStage,
}

/// Where a [`LineWait`] stands.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineStage {
    /// Its arms are being judged.
    Judging,
    /// The monitor held, or is not judged.
    Holding,
    /// `UMONITOR` did not arm, and `TPAUSE` covers the rest.
    Pausing,
}

/// What one [`LineWait::step`] did.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LineStep {
    /// It armed the monitor, and waited unless the line had changed.
    Armed,
    /// It slept one `TPAUSE` slice.
    Paused,
    /// The deadline had passed, so it did nothing.
    Over,
}

impl LineWait {
    /// A wait on this host's monitor, or `None` where it has none.
    pub(crate) fn begin() -> Option<Self> {
        monitor_pair().map(Self::on)
    }

    /// A wait on `pair`, which the caller has checked this host runs.
    pub(crate) fn on(pair: Monitor) -> Self {
        Self {
            pair,
            start: tsc_now(),
            judged: 0,
            judged_cycles: 0,
            stage: if pair == Monitor::Waitpkg {
                LineStage::Judging
            } else {
                LineStage::Holding
            },
        }
    }

    /// One step of the wait on the line holding `line`, ending by
    /// `deadline` on the TSC.
    ///
    /// `changed` answers whether the awaited store has landed. It runs
    /// between arming and waiting, so a store that landed before the
    /// arm is not waited past, and again after an arm still being
    /// judged, so a wake is not counted as an arm that did not hold.
    ///
    /// # Safety
    ///
    /// `line` points into a live object for the whole call.
    #[cfg(target_arch = "x86_64")]
    pub(crate) unsafe fn step(
        &mut self,
        line: *const u8,
        deadline: u64,
        changed: impl Fn() -> bool,
    ) -> LineStep {
        let now = tsc_now();
        if now >= deadline {
            return LineStep::Over;
        }
        if self.stage == LineStage::Pausing {
            let slice = now.wrapping_sub(self.start).max(1);
            // SAFETY: only a WAITPKG wait is judged, so only one reaches
            // Pausing, and this host runs WAITPKG by the contract of
            // `on`.
            unsafe { pause_until(now.saturating_add(slice).min(deadline)) };
            return LineStep::Paused;
        }
        // SAFETY: `line` by the caller's contract, and this host runs
        // the pair by the contract of `on`.
        unsafe { arm(self.pair, line) };
        if changed() {
            return LineStep::Armed;
        }
        // SAFETY: as above.
        let capped = unsafe { wait_armed(self.pair, now, deadline) };
        if self.stage == LineStage::Judging {
            let after = tsc_now();
            self.judge(capped || after >= deadline, changed(), after.wrapping_sub(now));
        }
        LineStep::Armed
    }

    /// Off x86-64 no host has a monitor, so no `LineWait` is begun.
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) unsafe fn step(
        &mut self,
        _line: *const u8,
        _deadline: u64,
        _changed: impl Fn() -> bool,
    ) -> LineStep {
        LineStep::Over
    }

    /// Counts one arm of a WAITPKG wait toward the judgment: `held`
    /// when it reached its deadline or the operating system's limit,
    /// `changed` when the awaited store landed, and otherwise an early
    /// return taking `arm_cycles`. Settles the judgment once enough
    /// early returns are in.
    #[cfg(target_arch = "x86_64")]
    fn judge(&mut self, held: bool, changed: bool, arm_cycles: u64) {
        if held {
            self.stage = LineStage::Holding;
            return;
        }
        if changed {
            return;
        }
        self.judged += 1;
        self.judged_cycles = self.judged_cycles.saturating_add(arm_cycles);
        if self.judged < ARMS_BEFORE_JUDGING {
            return;
        }
        if self.judged_cycles >= ARMS_TOO_FAST_CYCLES {
            self.stage = LineStage::Holding;
            return;
        }
        note_monitor_does_not_hold(self.judged_cycles);
        self.stage = LineStage::Pausing;
    }
}

thread_local! {
    /// The wait an idle episode's rounds share, so the episode is
    /// judged as one wait.
    static IDLE_WAIT: core::cell::Cell<Option<LineWait>> = const { core::cell::Cell::new(None) };
}

/// One idle round's wait on the line holding `line`, for at most
/// `budget_cycles`, judged across the rounds of the episode that
/// `fresh` starts. `None` where the host has no monitor wait.
///
/// # Safety
///
/// `line` points into a live object for the whole call.
pub(crate) unsafe fn idle_round_wait(
    fresh: bool,
    line: *const u8,
    budget_cycles: u64,
    changed: impl Fn() -> bool,
) -> Option<LineStep> {
    IDLE_WAIT.with(|cell| {
        let mut wait = match cell.get() {
            Some(wait) if !fresh => wait,
            _ => LineWait::begin()?,
        };
        let deadline = tsc_now().saturating_add(budget_cycles);
        // SAFETY: the caller's contract.
        let step = unsafe { wait.step(line, deadline, changed) };
        cell.set(Some(wait));
        Some(step)
    })
}

impl WaitStrategy {
    /// The strategy a parker built by [`Parker::new`] starts on, and
    /// the one it returns to whenever the controller has no verdict:
    /// the kernel park on every host, which is what shipped before any
    /// monitor wait and is therefore the floor a measurement has to
    /// beat.
    ///
    /// A monitor wait is reached only by [`wait_controller`] measuring
    /// it cheaper here, because whether it is cheaper depends on the
    /// load and not only on the part. Wake latency, unpark to
    /// observable return, in microseconds, with MWAITX asking for C1:
    ///
    /// ```text
    ///                 7900X                  2700
    ///            StdPark  MONITORX      StdPark  MONITORX
    ///   idle  50   6.0       1.4          19.6      3.4
    ///   idle 500   4.8       1.0          25.1      2.8
    ///   load  50   6.6       1.1          14.1    319.2
    ///   load 500   6.5       0.5          16.5    319.2
    /// ```
    ///
    /// Better on the 7900X everywhere, better on an idle 2700 by five
    /// to nine times, and twenty times worse on a loaded one. No
    /// property of the host settles that, which is why the choice is
    /// measured per process and revisited rather than decided here.
    /// No WAITPKG part has been measured.
    pub fn baseline() -> Self {
        Self::StdPark
    }

    /// The strategy to use for the next park on this host.
    ///
    /// [`Self::baseline`] until the controller has measured something
    /// cheaper. Kept as the name the rest of the crate calls, so a
    /// caller that just wants "the right one" is unaffected by where
    /// the answer comes from.
    pub fn pick() -> Self {
        wait_controller().choose()
    }

    /// This strategy as a trace payload.
    ///
    /// A number rather than the `Debug` name because a trace row
    /// carries one `u32` and is read by a script.
    fn trace_code(self) -> u32 {
        match self {
            Self::StdPark => 0,
            Self::Waitpkg => 1,
            Self::Monitorx => 2,
        }
    }
}

/// Which wait is cheapest on this host right now, learned by timing
/// the waits the scheduler was going to do anyway.
///
/// # Why this is measured rather than decided
///
/// A monitor wait beats a kernel park on some parts and loses on
/// others, and on at least one part it does both depending on how
/// busy the host is. Nothing readable at construction separates
/// those: CPUID reports the instruction, not what it costs, and the
/// cost moves with the load. So the strategies are raced against each
/// other in the parks the pool performs anyway, and the cheaper one
/// is used until it stops being cheaper.
///
/// # Shape
///
/// The evidence gate the spin controller uses before it moves its
/// window, over a paired comparison rather than a running one.
///
/// A probe is two consecutive timed parks, one per arm, so every
/// baseline reading has a challenger reading beside it in time. That
/// pairing is the control: on this project's hosts a quiet draw and a
/// loaded draw of one quantity differ by hundreds to thousands of
/// times, which is far more than the two arms differ from each other,
/// so readings gathered over different stretches would compare the
/// machine's mood and not the waits.
///
/// **The pair is also what decides.** Each one credits a point to
/// whichever arm was cheaper in it, and the running count is the
/// verdict. Comparing the two means instead answers to their largest
/// draws, and a wake latency has a long tail: on a 7900X this
/// controller read its challenger at 17939 ns over 100 samples while
/// a pinned arm measured the same wait at 888 ns under the same
/// conditions, because a handful of draws near 340 us carried the
/// average, and it declined a wait nearly seven times cheaper. The
/// means are still kept, and reported, because the tail is worth
/// seeing; they are not what moves the process.
///
/// Probing never stops, so there is no verdict that outlives its
/// evidence. A host that gets busy is noticed because the pairs stop
/// falling the same way and the count walks back.
///
/// What does change is how often. Each probe spends one park on the
/// arm not in use, which on a host that settled against the monitor
/// wait is a park costing twenty times what the chosen one costs, so
/// a fixed rate is a standing tax for the life of the process. The
/// interval doubles toward [`PROBE_EVERY_MAX`] while the answer keeps
/// coming back the same and collapses to [`PROBE_EVERY_MIN`] the
/// moment the two means fall within the margin of each other, which
/// happens before the order flips rather than after.
///
/// # Cost on the path that does not use it
///
/// [`Self::choose`] is one relaxed load. Timing happens on sampled
/// parks only, and the sample flag is read by `unpark` out of a cache
/// line it is already writing, so an unsampled wake pays nothing it
/// was not already paying. A park is the slow path by construction:
/// the cheapest outcome measured here is about half a microsecond and
/// the timing costs two clock reads, so a timed park pays a few
/// percent and one park in [`PROBE_EVERY_MIN`] is timed at the closest
/// the controller ever looks.
pub struct WaitController {
    /// Mean observed wake cost in nanoseconds, indexed by
    /// [`Self::slot`]. Zero means unmeasured.
    mean_ns: [AtomicU64; 2],
    /// Samples folded into each mean.
    samples: [AtomicU32; 2],
    /// Samples taken, which paces the re-probe. Counted here rather
    /// than counting parks, because this is touched only on a park
    /// that is already being timed.
    parks: AtomicU64,
    /// The strategy [`Self::choose`] currently returns, as a slot.
    current: AtomicU32,
    /// Times a verdict changed which strategy is in use.
    switches: AtomicU64,
    /// Parks a thread takes between probes, between
    /// [`PROBE_EVERY_MIN`] and [`PROBE_EVERY_MAX`].
    probe_every: AtomicU32,
    /// Completed pairs the challenger has won less those the
    /// baseline has won, saturating at [`SCORE_CAP`] either way.
    score: AtomicI32,
}

/// How far the running score can run in either direction.
///
/// It is what bounds recovery: a host that changes character has to
/// win this many pairs back before the count even reaches zero, so a
/// cap far above [`SWITCH_AT`] would buy confidence with a verdict
/// that takes too long to leave.
const SCORE_CAP: i32 = 64;

/// Net pairs one arm must be ahead by before the process moves to it.
///
/// A margin already keeps a pair from being scored at all unless the
/// two readings separate, so every point here is a pair where one
/// arm was clearly cheaper. Wanting this many of them is what stops
/// a short run of luck moving the process.
const SWITCH_AT: i32 = 24;

/// Parks between probes while a verdict is forming or contested.
///
/// Low enough that a verdict arrives inside a second of ordinary
/// scheduling and high enough that the two clock reads it costs are
/// spread thin.
const PROBE_EVERY_MIN: u32 = 64;

/// Parks between probes once the same answer has come back several
/// times running.
///
/// A probe spends one park on the arm not in use, and on a host where
/// that arm is far worse the difference lands on the pool's park
/// latency. The measured spread here reaches twenty times, so at the
/// close rate that is a sixth of every park, forever, on a host that
/// settled against the monitor wait in the first place. Widening to
/// this leaves a fortieth of that, which is under the run-to-run
/// spread of the thing being protected, while still bringing eight
/// probes inside a few tens of thousands of parks so a host that
/// changes character is noticed.
const PROBE_EVERY_MAX: u32 = 4096;

/// A thread's place in the probe cycle.
#[derive(Clone, Copy)]
struct ProbeCursor {
    /// Parks since this thread last completed a pair.
    since: u32,
    /// Interval it is counting to, refreshed when a pair starts.
    every: u32,
    /// Slots the open pair still owes a reading, as a bitmask. Zero
    /// when no pair is open.
    pending: u32,
    /// Slot of the pair's first reading, or [`NO_SLOT`].
    held_slot: u32,
    /// That reading, nanoseconds, waiting for its partner.
    held_ns: u64,
}

/// Both halves of a pair are owed.
const BOTH_SLOTS: u32 = (1 << SLOT_BASELINE) | (1 << SLOT_CHALLENGER);

/// No half of a pair is being held.
const NO_SLOT: u32 = u32::MAX;

thread_local! {
    /// Where this thread is in the probe cycle.
    ///
    /// Thread-local so the cadence costs no shared line. A worker
    /// that parks rarely probes rarely, which is correct: the
    /// controller wants samples in proportion to how much a thread
    /// actually parks. The interval is copied in when a pair starts
    /// rather than read per park, so an unsampled park reads nothing
    /// another worker writes.
    static PROBE: core::cell::Cell<ProbeCursor> = const {
        core::cell::Cell::new(ProbeCursor {
            since: 0,
            every: PROBE_EVERY_MIN,
            pending: 0,
            held_slot: NO_SLOT,
            held_ns: 0,
        })
    };
}

/// Samples after which an arm's mean stops accumulating and starts
/// following an exponential weight.
///
/// The mean is reported rather than obeyed, so this sets how quickly
/// the reported figure tracks a change in load and nothing about the
/// verdict, which comes from [`WaitController::score_pair`].
const SAMPLES_BEFORE_EWMA: u32 = 32;

/// How much cheaper the challenger must be before the process moves.
///
/// A switch costs nothing directly, but a strategy that flaps spends
/// its life exploring, and two means within noise of each other carry
/// no information worth acting on. A fifth is well outside the spread
/// seen between repeat runs on both hosts and well inside the four to
/// fourteen times the arms actually differ by when they differ.
const MARGIN_PER_CENT: u64 = 20;

static WAIT_CONTROLLER: WaitController = WaitController {
    mean_ns: [AtomicU64::new(0), AtomicU64::new(0)],
    samples: [AtomicU32::new(0), AtomicU32::new(0)],
    parks: AtomicU64::new(0),
    current: AtomicU32::new(SLOT_BASELINE),
    switches: AtomicU64::new(0),
    probe_every: AtomicU32::new(PROBE_EVERY_MIN),
    score: AtomicI32::new(0),
};

/// Slot of [`WaitStrategy::baseline`], whatever that resolves to.
const SLOT_BASELINE: u32 = 0;
/// Slot of the monitor wait being raced against it.
const SLOT_CHALLENGER: u32 = 1;

/// The process-wide wait controller.
pub fn wait_controller() -> &'static WaitController {
    &WAIT_CONTROLLER
}

impl WaitController {
    /// The strategy the next park should use.
    fn choose(&self) -> WaitStrategy {
        if self.current.load(Ordering::Relaxed) == SLOT_CHALLENGER
            && let Some(c) = challenger()
        {
            return c;
        }
        WaitStrategy::baseline()
    }

    /// Whether this park should be timed, and which slot it will
    /// report against. Called once per park, before the wait.
    ///
    /// This is also what drives exploration: the park it asks for is
    /// the arm being measured, not the arm the verdict prefers, so a
    /// probe is the only thing that ever runs the losing wait.
    ///
    /// # What a park between probes pays
    ///
    /// Nothing shared. The challenger check comes first, so a host
    /// with no second strategy leaves without touching the controller
    /// at all, and the cursor is thread-local, so the parks between
    /// probes neither read nor write a line another worker touches.
    /// The interval is copied into the cursor when a pair opens, so
    /// even the one relaxed load that sets it is paid per probe
    /// rather than per park.
    fn sample_plan(&self) -> Option<(WaitStrategy, u32)> {
        let challenger = challenger()?;

        // A probe is two consecutive timed parks, one per arm, and
        // the pair is the controller's control. It is not optional.
        // A quiet draw and a loaded draw of the same quantity differ
        // here by hundreds to thousands of times, far more than the
        // arms differ from each other, so two means gathered over
        // different stretches compare the load and not the waits.
        // Taking the two halves back to back keeps them inside the
        // same conditions however far apart the probes themselves
        // are, which is what lets the interval widen.
        let slot = PROBE.with(|p| {
            let mut c = p.get();
            if c.pending == 0 {
                c.since += 1;
                if c.since < c.every {
                    p.set(c);
                    return None;
                }
                c.pending = BOTH_SLOTS;
                c.every = self.probe_every.load(Ordering::Relaxed);
            }
            // A slot stays owed until it has produced a reading. A
            // park can end with nothing to report, because the wake
            // it was armed for never came, and only the kernel park
            // does that often: the monitor arms re-enter their wait
            // until the counter actually moves, while `thread::park`
            // is documented to return spuriously and the caller
            // re-enters. Dropping the slot there would sample the
            // baseline less often than the challenger, and the pair
            // is the whole control.
            let slot = if c.pending == BOTH_SLOTS {
                // Which arm leads alternates across probes, so
                // neither is always measured first out of a cold
                // cache.
                (self.parks.fetch_add(1, Ordering::Relaxed) % 2) as u32
            } else {
                u32::from(c.pending == (1 << SLOT_CHALLENGER))
            };
            p.set(c);
            Some(slot)
        })?;

        Some((
            if slot == SLOT_CHALLENGER {
                challenger
            } else {
                WaitStrategy::baseline()
            },
            slot,
        ))
    }

    /// Open a probe pair on this thread, so a test can drive
    /// [`Self::record`] down the path a probe takes.
    #[cfg(test)]
    fn open_pair() {
        PROBE.with(|p| {
            let mut c = p.get();
            c.pending = BOTH_SLOTS;
            c.held_slot = NO_SLOT;
            p.set(c);
        });
    }

    /// Note that a slot of the open pair has produced its reading,
    /// and hand back the partner reading once both are in.
    ///
    /// The pair closes only when both have reported, and the interval
    /// to the next one is counted from there.
    fn probe_served(slot: u32, wake_ns: u64) -> Option<u64> {
        PROBE.with(|p| {
            let mut c = p.get();
            c.pending &= !(1u32 << slot);
            if c.pending != 0 {
                // First half. Hold it for its partner rather than
                // comparing against a mean, so the two readings
                // being compared are the two this thread took next
                // to each other.
                c.held_slot = slot;
                c.held_ns = wake_ns;
                p.set(c);
                return None;
            }
            c.since = 0;
            let partner = (c.held_slot != NO_SLOT && c.held_slot != slot).then_some(c.held_ns);
            c.held_slot = NO_SLOT;
            c.held_ns = 0;
            p.set(c);
            partner
        })
    }

    /// Fold one timed wake into a slot's mean, score the pair it
    /// completes, and re-decide.
    fn record(&self, slot: u32, wake_ns: u64) {
        if let Some(partner_ns) = Self::probe_served(slot, wake_ns) {
            let (base, chal) = if slot == SLOT_CHALLENGER {
                (partner_ns, wake_ns)
            } else {
                (wake_ns, partner_ns)
            };
            self.score_pair(base, chal);
        }
        let i = slot as usize;
        let n = self.samples[i].fetch_add(1, Ordering::Relaxed) + 1;
        let prev = self.mean_ns[i].load(Ordering::Relaxed);
        // Cumulative mean while the sample count is small, then an
        // exponential one, so early samples are not swamped and a
        // later shift in load still moves the figure.
        //
        // The delta is signed. A sample under the mean has to pull it
        // down, and the cumulative phase is the one that establishes
        // the verdict, so a mean that can only rise ranks the arms by
        // the worst draw each happened to take.
        let next = if prev == 0 {
            wake_ns
        } else if n <= SAMPLES_BEFORE_EWMA {
            let prev_i = prev as i64;
            (prev_i + (wake_ns as i64 - prev_i) / i64::from(n)).max(0) as u64
        } else {
            (prev * 7 + wake_ns) / 8
        };
        self.mean_ns[i].store(next, Ordering::Relaxed);
        self.decide();
    }

    /// Credit one completed pair to whichever arm was cheaper in it.
    ///
    /// A pair is one comparison, not two measurements: both readings
    /// were taken by one thread moments apart, so the slower of them
    /// is the slower wait under the conditions that applied to both.
    /// Counting those outcomes is what keeps a tail from deciding.
    /// A wake latency has a long one, and a mean over it answers to
    /// its largest draws: on a 7900X the controller read its
    /// challenger at 17939 ns over 100 samples while a pinned arm
    /// measured the same wait at 888 ns under the same conditions,
    /// because a handful of draws near 340 us carried the average.
    /// It declined a wait almost seven times cheaper on that.
    fn score_pair(&self, base_ns: u64, chal_ns: u64) {
        let step = if chal_ns * 100 < base_ns * (100 - MARGIN_PER_CENT) {
            1
        } else if base_ns * 100 < chal_ns * (100 - MARGIN_PER_CENT) {
            -1
        } else {
            // Inside the margin this pair separates nothing, and
            // scoring it either way would be scoring noise.
            return;
        };
        self.score
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |s| {
                Some((s + step).clamp(-SCORE_CAP, SCORE_CAP))
            })
            .expect("the update closure returns Some on every call");
    }

    /// Adopt whichever side has won enough pairs to be worth moving
    /// to, and set how soon to look again.
    fn decide(&self) {
        let score = self.score.load(Ordering::Relaxed);

        if score >= SWITCH_AT || score <= -SWITCH_AT {
            let want = if score > 0 {
                SLOT_CHALLENGER
            } else {
                SLOT_BASELINE
            };
            if self.current.swap(want, Ordering::Relaxed) != want {
                self.switches.fetch_add(1, Ordering::Relaxed);
                // Timestamped, because the count alone cannot say
                // whether a reading taken early in a run came from
                // before the move or after it.
                crate::sched::trace::emit(
                    crate::sched::trace::TraceEvent::WaitSwitch,
                    self.choose().trace_code(),
                );
            }
        }

        // How soon to look again follows how settled the answer is,
        // because a probe spends one park on the arm not in use and
        // that park costs what it costs. A saturated score is an arm
        // that has won every recent pair, and a score back inside
        // the switching threshold is the order coming apart, which
        // is the moment to watch closely rather than after it flips.
        if score.abs() >= SCORE_CAP {
            let e = self.probe_every.load(Ordering::Relaxed);
            if e < PROBE_EVERY_MAX {
                self.probe_every
                    .store((e * 2).min(PROBE_EVERY_MAX), Ordering::Relaxed);
            }
        } else if score.abs() < SWITCH_AT {
            self.probe_every.store(PROBE_EVERY_MIN, Ordering::Relaxed);
        }
    }

    /// What the controller has measured: the two mean wake costs in
    /// nanoseconds, their sample counts, which slot is in use, and
    /// how many times that has changed.
    ///
    /// Zero samples on a side means it has never been tried, which is
    /// a different state from having been tried and found slow.
    pub fn report(&self) -> WaitControllerReport {
        WaitControllerReport {
            baseline_ns: self.mean_ns[SLOT_BASELINE as usize].load(Ordering::Relaxed),
            challenger_ns: self.mean_ns[SLOT_CHALLENGER as usize].load(Ordering::Relaxed),
            baseline_samples: self.samples[SLOT_BASELINE as usize].load(Ordering::Relaxed),
            challenger_samples: self.samples[SLOT_CHALLENGER as usize].load(Ordering::Relaxed),
            in_use: self.choose(),
            switches: self.switches.load(Ordering::Relaxed),
            probe_every: self.probe_every.load(Ordering::Relaxed),
            score: self.score.load(Ordering::Relaxed),
        }
    }
}

/// What [`WaitController::report`] answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitControllerReport {
    /// Mean wake cost of the baseline wait, nanoseconds, 0 if untried.
    pub baseline_ns: u64,
    /// Mean wake cost of the monitor wait, nanoseconds, 0 if untried.
    pub challenger_ns: u64,
    /// Timed wakes folded into `baseline_ns`.
    pub baseline_samples: u32,
    /// Timed wakes folded into `challenger_ns`.
    pub challenger_samples: u32,
    /// The strategy a park would use now.
    pub in_use: WaitStrategy,
    /// Times the verdict changed which strategy is in use.
    pub switches: u64,
    /// Parks a thread currently takes between probes. Sits at
    /// [`PROBE_EVERY_MIN`] while the answer is unsettled and reaches
    /// [`PROBE_EVERY_MAX`] once it stops changing.
    pub probe_every: u32,
    /// Pairs the monitor wait has won less those the baseline has
    /// won, saturating at [`SCORE_CAP`]. This is what decides; the
    /// two means above are what it cost, and they can disagree
    /// because a mean answers to its largest draws and this does
    /// not.
    pub score: i32,
}

/// A cycle counter reading, or 0 where the target has none.
///
/// Never the wall clock: this times a span of microseconds between
/// two threads on one host, which is what a cycle counter is for, and
/// the crate already assumes an invariant TSC elsewhere.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tsc_now() -> u64 {
    // SAFETY: `_rdtsc` is a no-side-effect read of the TSC counter,
    // available on every x86_64 CPU produced this century.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn tsc_now() -> u64 {
    0
}

/// Cycles as nanoseconds, against the rate this host measured for
/// itself rather than any figure derived from its model.
///
/// The controller compares two of its own readings, so a wrong rate
/// scales both and changes no verdict. It is converted anyway because
/// the report is read by people and a cycle count means nothing
/// without the part it was counted on.
fn cycles_to_ns(cycles: u64) -> u64 {
    let per_ns_16 = crate::sched::par_iter::tsc_per_ns_16();
    if per_ns_16 == 0 {
        return cycles;
    }
    cycles.saturating_mul(16) / per_ns_16
}

/// Nanoseconds from an unparker's stamp to `now`, or `None` when the
/// stamp is later than `now`, which no wake of this park can produce.
fn timed_wake_ns(stamp: u64, now: u64) -> Option<u64> {
    now.checked_sub(stamp).map(cycles_to_ns)
}

/// The monitor wait this host could race against the baseline, or
/// `None` where it has none.
///
/// Runs on every unpinned park, so it is one cached load of a line no
/// thread writes after the first call.
fn challenger() -> Option<WaitStrategy> {
    monitor_pair().map(|pair| match pair {
        Monitor::Waitpkg => WaitStrategy::Waitpkg,
        Monitor::Monitorx => WaitStrategy::Monitorx,
    })
}

/// Per-worker park primitive. One `Parker` per worker thread; the
/// thread that owns it parks via [`Self::park_until`], and any
/// other thread wakes it via [`Self::unpark`].
///
/// Under a monitor wait the producer's `unpark` increments
/// `wake_counter`, one store to the parker's line, and the parked
/// thread's `UMWAIT` or `MWAITX` returns when the monitor sees it,
/// without a syscall on either side of the wake. Under
/// [`WaitStrategy::StdPark`] the increment is still issued, one atomic
/// add, and the wait is `std::thread::park()`.
///
/// One cache line per parker, because a monitor wait watches the line
/// `wake_counter` sits in and wakes on any store to it. Without this
/// two parkers share a line and each one's unpark fires the other's
/// monitor, and an `Arc`'s refcounts sit immediately before the data
/// so every clone and drop fires it too. Both read as the monitor
/// failing to hold.
#[derive(Debug)]
#[repr(align(64))]
pub struct Parker {
    /// Cached `Thread` handle for cross-thread unpark.
    thread: Thread,
    /// Shutdown signal: set by the arena's drop / explicit
    /// shutdown path. When `true`, [`Self::park_until`] returns
    /// `false` to break the worker loop.
    shutdown: AtomicBool,
    /// How many `thread::yield_now()` rounds to spin before
    /// actually calling `thread::park()`. Picked per tier per
    /// [`crate::sched::SchedTier::spin_rounds`].
    spin_rounds: u32,
    /// Monotonic wake counter. Producers increment on `unpark`;
    /// the WAITPKG path snapshots before park + UMONITOR-watches
    /// the counter's cache line.
    wake_counter: AtomicU64,
    /// Strategy this parker is pinned to, or `None` to take whatever
    /// [`wait_controller`] currently measures cheapest.
    ///
    /// Pinned only by [`Self::with_strategy`], which exists so a
    /// bench can hold one arm still. A worker built by [`Self::new`]
    /// follows the controller, so a verdict reached while it is
    /// parked applies to its next park.
    pinned: Option<WaitStrategy>,
    /// When a park is being timed, the unparker stamps its TSC here
    /// and the waking thread differences it. [`SAMPLE_ARMED`] means a
    /// stamp is wanted, 0 means this park is not timed.
    ///
    /// The unparker reads this out of the cache line it is already
    /// writing `wake_counter` into, so an untimed wake pays one
    /// relaxed load and no clock read.
    wake_stamp: AtomicU64,
}

/// `wake_stamp` value meaning a timed park wants a stamp. Not a
/// plausible TSC, so it cannot be mistaken for one.
const SAMPLE_ARMED: u64 = 1;

impl Parker {
    /// Construct a Parker owned by the calling thread. Captures
    /// the current `Thread` handle for later cross-thread unpark.
    ///
    /// Follows [`wait_controller`] rather than fixing a strategy, so
    /// a verdict reached after this worker started applies to it.
    pub fn new(spin_rounds: u32) -> Self {
        Self {
            thread: thread::current(),
            shutdown: AtomicBool::new(false),
            spin_rounds,
            wake_counter: AtomicU64::new(0),
            pinned: None,
            wake_stamp: AtomicU64::new(0),
        }
    }

    /// Construct a Parker pinned to one wait strategy, which the
    /// controller will not move. Used by benches and tests that need
    /// one arm held still, and pinned to [`WaitStrategy::StdPark`] by
    /// every park whose wait must leave the core rather than hold it:
    /// each worker's join parker and its own park, and every notify
    /// hub consumer.
    ///
    /// Callers must not pass a strategy this host cannot execute:
    /// [`WaitStrategy::Waitpkg`] without
    /// [`crate::cpu_info::waitpkg_runs`], or
    /// [`WaitStrategy::Monitorx`] without
    /// [`crate::cpu_info::has_monitorx`], raise `#UD`.
    pub fn with_strategy(spin_rounds: u32, wait_strategy: WaitStrategy) -> Self {
        Self {
            thread: thread::current(),
            shutdown: AtomicBool::new(false),
            spin_rounds,
            wake_counter: AtomicU64::new(0),
            pinned: Some(wait_strategy),
            wake_stamp: AtomicU64::new(0),
        }
    }

    /// The strategy this parker would use for a park starting now.
    ///
    /// Its pinned one, or the controller's current verdict. Not fixed
    /// for an unpinned parker, so two calls either side of a verdict
    /// legitimately differ.
    pub fn wait_strategy(&self) -> WaitStrategy {
        self.pinned.unwrap_or_else(WaitStrategy::pick)
    }

    /// Block the calling thread until `is_ready` returns `true`,
    /// shutdown is signaled, or the thread is unparked.
    ///
    /// Returns `true` when `is_ready()` was observed or the thread
    /// was unparked; returns `false` on shutdown.
    ///
    /// Polling sequence:
    /// 1. Loop `spin_rounds` times calling `thread::yield_now()`
    ///    between polls. Cheapest path: a worker about to receive
    ///    work via unpark stays out of the parker.
    /// 2. After the spin floor, `thread::park()` ONCE. If we wake
    ///    via unpark (regardless of predicate state) we return
    ///    `true` and let the caller re-attempt the work search.
    ///    This is important when the caller has out-of-band signals
    ///    (e.g., wake-on-push from a peer) that don't update the
    ///    predicate's observed state - the peer's deque might have
    ///    work but the predicate doesn't see it. Returning on
    ///    unpark hands control back to the caller, which then walks
    ///    the peer stealers in its main loop.
    pub fn park_until<F: FnMut() -> bool>(&self, mut is_ready: F) -> bool {
        // Snapshot wake_counter ahead of the spin floor so the waitpkg
        // path can detect any unpark that fires after this snapshot
        // (whether during the spin floor or during the UMWAIT itself).
        let initial_wake = self.wake_counter.load(Ordering::Acquire);

        for _ in 0..self.spin_rounds {
            if self.shutdown.load(Ordering::Acquire) {
                return false;
            }
            if is_ready() {
                return true;
            }
            thread::yield_now();
        }
        if self.shutdown.load(Ordering::Acquire) {
            return false;
        }
        if is_ready() {
            return true;
        }

        // The strategy for this park, and whether it is one of the
        // sampled ones. A pinned parker is never sampled: it exists
        // so a bench can hold an arm still, and feeding its timings
        // to the controller would let the bench move the default it
        // is measuring.
        let (strategy, sampling) = match self.pinned {
            Some(p) => (p, None),
            None => match wait_controller().sample_plan() {
                Some((s, slot)) => {
                    self.wake_stamp.store(SAMPLE_ARMED, Ordering::Relaxed);
                    (s, Some(slot))
                }
                None => (WaitStrategy::pick(), None),
            },
        };

        // What this park actually did, for a run that has to be read
        // rather than reasoned about.
        //
        // The switch is read before the payload is built. Rust
        // evaluates arguments before the call, so handing the payload
        // to `emit` directly computes it on every park and discards it
        // when tracing is off, which is unconditional cost on the
        // shipped path and is the thing the switch exists to gate.
        // Behind the switch what a park pays is one relaxed load, timed
        // by `examples/trace_predicate_cost`, whose payload and guard
        // cells separate the two.
        if crate::sched::trace::is_enabled() {
            crate::sched::trace::emit(
                crate::sched::trace::TraceEvent::ParkEnter,
                strategy.trace_code() | if sampling.is_some() { 16 } else { 0 },
            );
        }

        // Dispatch on wait strategy. Either path returns to the
        // caller on wake (real or spurious); the caller's loop
        // re-attempts the work search and re-enters park_until
        // when still empty.
        match strategy {
            WaitStrategy::StdPark => {
                thread::park();
            }
            // A monitor wait returns on its deadline as well as on a
            // wake, so the deadline re-reads state and the wait is
            // re-entered. Only a wake, a shutdown or a ready
            // predicate returns to the caller.
            WaitStrategy::Waitpkg | WaitStrategy::Monitorx => {
                let pair = if strategy == WaitStrategy::Waitpkg {
                    Monitor::Waitpkg
                } else {
                    Monitor::Monitorx
                };
                loop {
                    self.wait_via_monitor(initial_wake, pair);
                    if self.wake_counter.load(Ordering::Acquire) != initial_wake {
                        break;
                    }
                    if self.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if is_ready() {
                        break;
                    }
                }
            }
        }

        // A sampled park reports what its wake cost, measured from
        // the unparker's stamp rather than from entering the wait, so
        // the figure is the wake and not how long there was nothing
        // to do. A park that ended without an unpark leaves the stamp
        // armed and reports nothing, because there is no wake to time.
        // Neither does a stamp later than this thread's clock: the
        // unpark it records did not end this park.
        if let Some(slot) = sampling {
            let stamp = self.wake_stamp.swap(0, Ordering::Relaxed);
            if stamp > SAMPLE_ARMED
                && let Some(wake_ns) = timed_wake_ns(stamp, tsc_now())
            {
                // The cost of this one wake, before any mean folds it
                // away. A report gives two averages; this gives the
                // draws they were made from, which is what separates
                // a long tail from a slow arm.
                crate::sched::trace::emit(
                    crate::sched::trace::TraceEvent::WorkerWake,
                    u32::try_from(wake_ns).unwrap_or(u32::MAX),
                );
                wait_controller().record(slot, wake_ns);
            }
        }

        // Final shutdown check before returning so a shutdown
        // unpark surfaces cleanly.
        if self.shutdown.load(Ordering::Acquire) {
            return false;
        }
        true
    }

    /// Wake the parked thread if any. Unconditional: if no thread
    /// is parked, the permit is stored for the next park. This
    /// trades a no-op syscall on the empty case for not having to
    /// track an explicit "is this worker parked" flag.
    ///
    /// Increments [`Self::wake_counter`] before anything else, so the
    /// WAITPKG observer's monitor fires; then calls
    /// `thread::unpark()` so
    /// the [`WaitStrategy::StdPark`] path also wakes. Both are
    /// needed because the Parker is constructed knowing its
    /// strategy but the caller does not need to: this method works
    /// for both strategies uniformly.
    pub fn unpark(&self) {
        // Release-store on wake_counter happens-before the parked
        // observer's Acquire-load post-UMWAIT, so the observer sees
        // any state the producer published prior to unpark.
        // Stamped before the counter moves, so the figure covers the
        // whole wake rather than starting after the store the waiter
        // is watching for. The load is of a field in the line this is
        // about to write anyway, so an untimed unpark pays no clock
        // read and no extra line.
        if self.wake_stamp.load(Ordering::Relaxed) == SAMPLE_ARMED {
            self.wake_stamp.store(tsc_now(), Ordering::Relaxed);
        }
        self.wake_counter.fetch_add(1, Ordering::Release);
        self.thread.unpark();
    }

    /// Signal shutdown. The parked thread observes this on its
    /// next park return and exits its loop.
    ///
    /// Routes through [`Self::unpark`] so the wake_counter increments
    /// and the std::thread permit fires - the waitpkg observer
    /// returns from UMWAIT on the cache-line transition and then
    /// observes `shutdown == true` on its post-park check.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.unpark();
    }

    /// The monitor wait behind [`WaitStrategy::Waitpkg`] and
    /// [`WaitStrategy::Monitorx`]: arms `pair`'s monitor on the line
    /// holding `wake_counter`, and re-arms toward its own deadline of
    /// about 10 ms rather than trusting one instruction to reach it.
    /// `MWAITX` counts EBX units, whose length no CPUID leaf reports,
    /// `UMWAIT` returns at the operating system's limit, 100,000 TSC
    /// cycles by default on Linux, and a busy host ends either early.
    ///
    /// [`ARMS_BEFORE_JUDGING`] arms inside [`ARMS_TOO_FAST_CYCLES`] mean
    /// the monitor did not hold, and the wait ends in `thread::park`; an
    /// arm `UMWAIT` reports the operating system's limit ended held. Each
    /// arm asks for the rest of the deadline, so an arm that held is long
    /// whatever the pair. Nothing carries over to the next wait.
    ///
    /// Returning does not mean `wake_counter` changed: the deadline can
    /// pass and the monitor can fire on an unrelated store to the line.
    /// `park_until` re-checks `is_ready` and `shutdown`.
    #[cfg(target_arch = "x86_64")]
    fn wait_via_monitor(&self, initial_wake: u64, pair: Monitor) {
        // A missed wake must not block forever. The rate is an
        // estimate, and a factor off costs a re-park or is cut short by
        // the wake and shutdown checks.
        const WAIT_DEADLINE_NS: u64 = 10_000_000;
        const TSC_HZ_ESTIMATE: u64 = 2_500_000_000;
        // Bounds a monitor that keeps firing on traffic to a
        // neighboring address, without assuming any arm waits.
        const MAX_ARMS: u32 = 256;

        let start = tsc_now();
        let deadline = start
            .saturating_add(WAIT_DEADLINE_NS.saturating_mul(TSC_HZ_ESTIMATE / 1_000_000_000));
        let addr = (&raw const self.wake_counter).cast::<u8>();
        let mut judged = false;
        for arms in 1..=MAX_ARMS {
            // SAFETY: `addr` points at a live field of `self`, and a
            // strategy naming `pair` is installed only where this host
            // runs it.
            unsafe { arm(pair, addr) };
            // An unpark between the caller's snapshot and this arming
            // would not end the wait, because the monitor was not yet
            // armed. Checked after every arm, since each re-opens the
            // window.
            if self.wake_counter.load(Ordering::Acquire) != initial_wake {
                return;
            }
            let now = tsc_now();
            if now >= deadline {
                return;
            }
            // SAFETY: as above.
            let capped = unsafe { wait_armed(pair, now, deadline) };
            if self.wake_counter.load(Ordering::Acquire) != initial_wake {
                return;
            }
            if self.shutdown.load(Ordering::Acquire) {
                return;
            }
            // Arms and clock together rather than any one return,
            // because an interrupt lengthens some returns. An arm the
            // operating system's limit ended held.
            if !judged && (capped || arms >= ARMS_BEFORE_JUDGING) {
                judged = true;
                let span = tsc_now().wrapping_sub(start);
                if !capped && span < ARMS_TOO_FAST_CYCLES {
                    note_monitor_does_not_hold(span);
                    thread::park();
                    return;
                }
            }
        }
    }

    /// Off x86-64 neither pair exists, so neither strategy is
    /// installed; a defensive kernel park.
    #[cfg(not(target_arch = "x86_64"))]
    fn wait_via_monitor(&self, _initial_wake: u64, _pair: Monitor) {
        thread::park();
    }

    /// Test whether shutdown has been signaled. Workers can poll
    /// this between job executions to exit promptly.
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long a test waits for a parking thread before calling it a
    /// lost wakeup.
    const PARK_DEADLINE: Duration = Duration::from_secs(10);

    /// The result a parking thread published, waited for under
    /// [`PARK_DEADLINE`].
    ///
    /// `recv_timeout` fails two ways and only one of them is the
    /// failure these tests look for. A thread that panics drops its
    /// sender, so the wait ends at once with `Disconnected` rather
    /// than after the deadline with `Timeout`. Reporting that as a
    /// lost wakeup would name a failure that did not happen and bury
    /// the panic that did, so the two are separated and the panic is
    /// re-raised by the join with its own message.
    ///
    /// The join is done here rather than left to the caller, so a call
    /// site cannot report a result while the thread that produced it
    /// is still running, and cannot forget the panic path.
    fn parked_result<T: Send + 'static>(
        rx: &std::sync::mpsc::Receiver<T>,
        owner: thread::JoinHandle<T>,
        what: &str,
    ) -> T {
        match rx.recv_timeout(PARK_DEADLINE) {
            Ok(value) => {
                // The thread published before this, so it is returning
                // and the join cannot be what blocks.
                owner.join().expect("the thread reported before this join");
                value
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!(
                "{what} did not reach the parked thread within {PARK_DEADLINE:?}, \
                 which is the lost wakeup this test exists to catch"
            ),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                owner.join().expect("the parking thread panicked without reporting");
                unreachable!("a join over a dropped sender re-raises the panic that dropped it")
            }
        }
    }

    #[test]
    fn park_until_returns_immediately_when_ready() {
        let p = Parker::new(8);
        let t0 = Instant::now();
        let ok = p.park_until(|| true);
        let elapsed = t0.elapsed();
        assert!(ok);
        assert!(elapsed < Duration::from_millis(10),
            "park_until with ready=true must be fast; took {elapsed:?}");
    }

    #[test]
    fn park_until_returns_false_on_shutdown() {
        // The park runs on a worker and this thread does the waiting,
        // so the wait can be bounded. A park on the test's own thread
        // cannot be bounded from anywhere, because the thread that
        // would time it out is the one that is stuck, and the failure
        // this test looks for is precisely a shutdown that does not
        // wake the park. The parker is built inside that worker
        // because `Parker::new` captures `thread::current()` as the
        // unpark target.
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<bool>();
        let owner = thread::spawn(move || {
            let p = Arc::new(Parker::new(8));
            tx.send(Arc::clone(&p)).expect("send parker");
            let ok = p.park_until(|| false);
            if done_tx.send(ok).is_err() {
                eprintln!("park_until returned after the test stopped waiting for it");
            }
            ok
        });
        let p = rx.recv().expect("owner must send its parker");
        thread::sleep(Duration::from_millis(50));
        p.shutdown();
        let ok = parked_result(&done_rx, owner, "the shutdown");
        assert!(!ok, "park_until must return false after shutdown");
    }

    #[test]
    fn park_until_wakes_on_unpark_from_other_thread() {
        // Owner thread parks. Helper thread unparks after 50 ms.
        // The owner observes `is_ready` becoming true and returns.
        let ready = Arc::new(AtomicU32::new(0));
        let ready_clone = Arc::clone(&ready);

        let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();

        // Bounded through a channel rather than a join, for the reason
        // given on shutdown_unparks_so_blocked_thread_exits: an unpark
        // that never arrives is the failure this test looks for, and a
        // join against it blocks until the suite is stopped by hand.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<(bool, Duration)>();
        let owner = thread::spawn(move || {
            let p = Arc::new(Parker::new(8));
            tx.send(Arc::clone(&p)).unwrap();
            let t0 = Instant::now();
            let ok = p.park_until(|| ready.load(Ordering::Acquire) == 1);
            let result = (ok, t0.elapsed());
            if done_tx.send(result).is_err() {
                eprintln!("park_until returned after the test stopped waiting for it");
            }
            result
        });

        let p_owner = rx.recv().expect("owner must send its parker");
        thread::sleep(Duration::from_millis(50));
        ready_clone.store(1, Ordering::Release);
        p_owner.unpark();

        let (ok, elapsed) = parked_result(&done_rx, owner, "the unpark");
        assert!(ok, "park_until must return true after ready becomes true");
        // Should wake within ~100 ms.
        assert!(elapsed < Duration::from_millis(500),
            "park_until took too long: {elapsed:?}");
    }

    #[test]
    fn park_until_spin_floor_eight_rounds_no_park() {
        // With spin_rounds=8 and is_ready becoming true on round 3,
        // park_until should return without ever calling park().
        // We can't observe park directly, but we can verify the
        // sequence completes quickly.
        let p = Parker::new(8);
        let mut polls = 0u32;
        let ok = p.park_until(|| {
            polls += 1;
            polls >= 3
        });
        assert!(ok);
        assert_eq!(polls, 3);
    }

    #[test]
    fn park_until_zero_spin_floor_goes_straight_to_park() {
        // With spin_rounds=0, park_until skips the yield loop. We
        // verify by setting ready=true synchronously - the call
        // returns at the loop's first iteration.
        let p = Parker::new(0);
        let ok = p.park_until(|| true);
        assert!(ok);
    }

    #[test]
    fn unpark_before_park_is_observable_via_permit() {
        // std::thread::park's permit semantics: unpark before park
        // stores a permit; next park returns immediately. We test
        // this through park_until: helper unparks before owner
        // calls park_until. The owner's first park sees the
        // permit and returns; the subsequent re-check observes
        // ready=true.
        let p = Arc::new(Parker::new(0)); // 0 spin so we go to park fast
        let ready = Arc::new(AtomicU32::new(0));
        let p_clone = Arc::clone(&p);
        let ready_clone = Arc::clone(&ready);

        // Pre-store an unpark permit on the owner thread before
        // it calls park_until. We do this by having the owner be
        // the main thread, and a helper that unparks then sets
        // ready.
        // (Easier: just stage the unpark via a delayed thread
        //  before the owner's park_until call.)

        let signal = thread::spawn(move || {
            // Caller's thread::current() is captured inside p_clone
            // when the main thread instantiates Parker. The unpark
            // targets the main thread (the parker's owner).
            ready_clone.store(1, Ordering::Release);
            p_clone.unpark();
        });
        signal.join().unwrap();

        let ok = p.park_until(|| ready.load(Ordering::Acquire) == 1);
        assert!(ok);
    }

    #[test]
    fn is_shutdown_reflects_shutdown_call() {
        let p = Parker::new(8);
        assert!(!p.is_shutdown());
        p.shutdown();
        assert!(p.is_shutdown());
    }

    #[test]
    fn a_stamp_later_than_the_clock_times_no_wake() {
        assert_eq!(timed_wake_ns(1_000_000, 999_999), None);
        assert_eq!(timed_wake_ns(u64::MAX, 0), None);
        let ns = timed_wake_ns(1_000_000, 1_000_500).expect("a stamp before the clock is a wake");
        assert!(ns <= 500, "500 cycles read as {ns} ns");
    }

    #[test]
    fn the_baseline_is_the_kernel_park_on_every_host() {
        // baseline() is the floor a measurement has to beat, whatever
        // the silicon. pick() may differ from it once the controller
        // has evidence, and is asserted separately.
        assert_eq!(WaitStrategy::baseline(), WaitStrategy::StdPark);
    }

    /// A controller of its own, so a test can drive the decision
    /// without moving the one the process parks on.
    fn fresh_controller() -> WaitController {
        WaitController {
            mean_ns: [AtomicU64::new(0), AtomicU64::new(0)],
            samples: [AtomicU32::new(0), AtomicU32::new(0)],
            parks: AtomicU64::new(0),
            current: AtomicU32::new(SLOT_BASELINE),
            switches: AtomicU64::new(0),
            probe_every: AtomicU32::new(PROBE_EVERY_MIN),
            score: AtomicI32::new(0),
        }
    }

    #[test]
    fn evidence_short_of_the_gate_decides_nothing() {
        // One arm looking wonderful over three samples must not move
        // a process off the wait it shipped with. A wake latency has
        // a long tail and a handful of samples is mostly tail.
        let c = fresh_controller();
        for _ in 0..3 {
            WaitController::open_pair();
            c.record(SLOT_CHALLENGER, 100);
            c.record(SLOT_BASELINE, 100_000);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_BASELINE);
        assert_eq!(c.switches.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_clear_win_moves_the_verdict_and_a_clear_loss_moves_it_back() {
        // The whole point: the choice follows the measurement in both
        // directions. A controller that could only adopt would be the
        // permanent verdict again, wearing a mean.
        let c = fresh_controller();
        for _ in 0..SWITCH_AT {
            WaitController::open_pair();
            c.record(SLOT_BASELINE, 6_000);
            c.record(SLOT_CHALLENGER, 1_000);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_CHALLENGER);

        // The host gets busy and the monitor wait stops paying. The
        // score has to be won back from wherever it saturated before
        // the process moves, which is the intent: one contrary pair
        // is not a change of character.
        for _ in 0..SCORE_CAP + SWITCH_AT {
            WaitController::open_pair();
            c.record(SLOT_CHALLENGER, 300_000);
            c.record(SLOT_BASELINE, 6_000);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_BASELINE);
        assert!(c.switches.load(Ordering::Relaxed) >= 2);
    }

    #[test]
    fn two_arms_within_the_margin_leave_the_verdict_alone() {
        // Switching on noise costs a process its exploitation and
        // buys nothing. Ten percent apart is inside the twenty the
        // controller demands.
        let c = fresh_controller();
        for _ in 0..SCORE_CAP * 2 {
            WaitController::open_pair();
            c.record(SLOT_BASELINE, 5_000);
            c.record(SLOT_CHALLENGER, 4_600);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_BASELINE);
        assert_eq!(c.switches.load(Ordering::Relaxed), 0);
        assert_eq!(c.score.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_mean_follows_its_samples_down_as_well_as_up() {
        // Every other gate here feeds an arm one number, which a mean
        // that only rose would also satisfy, because a constant never
        // asks it to fall. An arm whose first timed park is slow and
        // whose next thirty-one are fast has to read as mostly fast.
        let c = fresh_controller();
        c.record(SLOT_CHALLENGER, 300_000);
        assert_eq!(
            c.mean_ns[SLOT_CHALLENGER as usize].load(Ordering::Relaxed),
            300_000
        );
        for _ in 0..SAMPLES_BEFORE_EWMA - 1 {
            c.record(SLOT_CHALLENGER, 1_000);
        }
        // One 300us draw among thirty-one of 1us averages near 10us.
        let m = c.mean_ns[SLOT_CHALLENGER as usize].load(Ordering::Relaxed);
        assert!(m < 20_000, "mean stayed high at {m}");
        assert!(m > 1_000, "mean dropped the slow draw at {m}");
    }

    #[test]
    fn a_win_survives_the_spread_a_real_wake_has() {
        // A wake latency arrives with a tail on both arms. The verdict
        // has to come from where the two sit against each other over
        // their samples, not from whichever drew the worst park.
        let c = fresh_controller();
        let base = [5_000u64, 6_500, 5_200, 40_000, 5_800, 6_100];
        let chal = [1_100u64, 1_400, 1_200, 30_000, 1_300, 1_250];
        for i in 0..(SWITCH_AT as usize) {
            WaitController::open_pair();
            c.record(SLOT_BASELINE, base[i % base.len()]);
            c.record(SLOT_CHALLENGER, chal[i % chal.len()]);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_CHALLENGER);
    }

    #[test]
    fn a_rare_enormous_draw_does_not_decide_against_an_arm() {
        // Measured on a 7900X: the controller read its challenger at
        // 17939 ns over 100 samples while a pinned arm measured the
        // same wait at 888 ns under the same conditions, and it
        // declined a wait nearly seven times cheaper. A handful of
        // draws near 340 us carried that average, which is what a
        // mean does with a long tail.
        //
        // The pair is what answers it: the challenger loses the rare
        // pair it stalls in and wins every other, and the count of
        // those outcomes does not care how large the loss was.
        let c = fresh_controller();
        for i in 0..SWITCH_AT * 2 {
            WaitController::open_pair();
            c.record(SLOT_BASELINE, 6_000);
            // One draw in twenty stalls, far above anything the
            // baseline does.
            let chal = if i % 20 == 19 { 340_000 } else { 900 };
            c.record(SLOT_CHALLENGER, chal);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_CHALLENGER);
        // The mean it reports still carries the tail, which is why
        // it is reported and not obeyed.
        assert!(
            c.mean_ns[SLOT_CHALLENGER as usize].load(Ordering::Relaxed)
                > c.mean_ns[SLOT_BASELINE as usize].load(Ordering::Relaxed),
            "the tail should still show in the reported mean"
        );
    }

    #[test]
    fn a_settled_verdict_probes_less_often_and_a_closing_gap_probes_more() {
        // A probe spends one park on the arm not in use. Where that
        // arm is twenty times worse, probing at the close rate is a
        // sixth of every park for the life of the process, which is
        // the cost this widening exists to remove.
        let c = fresh_controller();
        for _ in 0..SCORE_CAP * 2 {
            WaitController::open_pair();
            c.record(SLOT_BASELINE, 6_000);
            c.record(SLOT_CHALLENGER, 1_000);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_CHALLENGER);
        assert_eq!(c.score.load(Ordering::Relaxed), SCORE_CAP);
        assert_eq!(c.probe_every.load(Ordering::Relaxed), PROBE_EVERY_MAX);

        // The arms converge, so the pairs stop separating and the
        // score walks back toward zero. Crossing inside the
        // switching threshold is the order coming apart, and that is
        // the point to look often again rather than after it flips.
        for _ in 0..(SCORE_CAP - SWITCH_AT) + 1 {
            WaitController::open_pair();
            c.record(SLOT_CHALLENGER, 6_000);
            c.record(SLOT_BASELINE, 4_000);
        }
        assert_eq!(c.current.load(Ordering::Relaxed), SLOT_CHALLENGER);
        assert_eq!(c.probe_every.load(Ordering::Relaxed), PROBE_EVERY_MIN);
    }

    #[test]
    fn a_cold_controller_starts_on_the_baseline() {
        // Before anything is measured the process must behave as it
        // did before the controller existed, whatever the host can
        // execute. A monitor wait is reached by evidence or not at
        // all.
        let r = wait_controller().report();
        if r.switches == 0 {
            assert_eq!(r.in_use, WaitStrategy::baseline());
        }
    }

    #[test]
    fn the_controller_never_offers_a_wait_this_host_cannot_execute() {
        // Its verdict names an instruction, so a wrong one is a `#UD`
        // on the idle path. Read from the answer toward the probe,
        // which is the direction that catches a challenger chosen for
        // a host that does not have it.
        match WaitStrategy::pick() {
            WaitStrategy::Waitpkg => assert!(crate::cpu_info::waitpkg_runs()),
            WaitStrategy::Monitorx => assert!(crate::cpu_info::has_monitorx()),
            WaitStrategy::StdPark => {}
        }
    }

    #[test]
    fn the_challenger_is_the_hosts_monitor_wait_and_nothing_else() {
        // WAITPKG where it runs, MONITORX where it does not and CPUID
        // reports MONITORX, and nothing to race on a host with neither,
        // where the controller must not spend sampled parks exploring.
        let want = if crate::cpu_info::waitpkg_runs() {
            Some(WaitStrategy::Waitpkg)
        } else if crate::cpu_info::has_monitorx() {
            Some(WaitStrategy::Monitorx)
        } else {
            None
        };
        assert_eq!(challenger(), want);
    }

    #[test]
    fn a_pinned_parker_ignores_the_controller() {
        // The benches hold one arm still to measure it. A pinned
        // parker that drifted onto the controller's verdict would
        // measure whatever the controller had decided, which is the
        // thing the bench is trying to inform.
        let p = Parker::with_strategy(0, WaitStrategy::StdPark);
        assert_eq!(p.wait_strategy(), WaitStrategy::StdPark);

        if crate::cpu_info::has_monitorx() {
            let m = Parker::with_strategy(0, WaitStrategy::Monitorx);
            assert_eq!(m.wait_strategy(), WaitStrategy::Monitorx);
        }
    }

    #[test]
    fn no_two_parkers_can_share_a_cache_line() {
        // A monitor wait watches the line wake_counter sits in, so a
        // neighbor sharing it turns that neighbor's every unpark
        // into a wake here. Pinned by alignment rather than by size,
        // because adding a field must not be able to undo it.
        assert_eq!(std::mem::align_of::<Parker>(), 64);
        assert_eq!(std::mem::size_of::<Parker>() % 64, 0);
    }

    #[test]
    fn the_parker_never_picks_a_wait_its_host_cannot_execute() {
        // Asserted through a Parker as well as through pick(),
        // because the parker is what actually executes the
        // instruction and it has its own pinned path.
        match Parker::new(0).wait_strategy() {
            WaitStrategy::Waitpkg => assert!(crate::cpu_info::waitpkg_runs()),
            WaitStrategy::Monitorx => assert!(crate::cpu_info::has_monitorx()),
            WaitStrategy::StdPark => {}
        }
    }

    #[test]
    fn the_hosts_own_strategy_wakes_on_unpark() {
        // The other wake tests name a strategy, so on a host whose
        // pick() differs from all of them the arm that actually runs
        // in production goes unexercised. This one parks on whatever
        // this host chose, which is the only test here that executes
        // the MONITORX path on a MONITORX host.
        // Constructed on the thread that parks, and handed back over
        // a channel. A Parker captures `thread::current()` at
        // construction and unparks that handle, so one built here and
        // parked over there sends the permit to this thread and the
        // parked one never wakes. The StdPark arm is where that
        // shows: a monitor wait returns on the cache-line store and
        // never reads the handle at all.
        let ready = Arc::new(AtomicU32::new(0));
        let woke = Arc::new(AtomicU32::new(0));
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();

        let ready_thread = Arc::clone(&ready);
        let woke_thread = Arc::clone(&woke);
        // Bounded through a channel rather than a join. A permit sent
        // to the wrong thread is exactly what this test looks for, and
        // it leaves the owner parked forever, against which a join
        // waits for as long as the suite is allowed to run.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<bool>();
        let owner = thread::spawn(move || {
            let p = Arc::new(Parker::new(0));
            tx.send(Arc::clone(&p)).expect("send parker");
            let ok = p.park_until(|| ready_thread.load(Ordering::Acquire) == 1);
            woke_thread.store(1, Ordering::Release);
            if done_tx.send(ok).is_err() {
                eprintln!("park_until returned after the test stopped waiting for it");
            }
            ok
        });

        let p = rx.recv().expect("recv parker");
        thread::sleep(Duration::from_millis(20));
        ready.store(1, Ordering::Release);
        p.unpark();

        let ok = parked_result(&done_rx, owner, "the unpark");
        assert!(ok, "park_until must report a wake rather than a shutdown");
        assert_eq!(woke.load(Ordering::Acquire), 1);
    }

    #[test]
    fn with_strategy_stdpark_round_trips_like_default() {
        // Explicitly construct a StdPark Parker; same semantics as
        // the original implementation.
        let p = Parker::with_strategy(8, WaitStrategy::StdPark);
        assert_eq!(p.wait_strategy(), WaitStrategy::StdPark);
        let ok = p.park_until(|| true);
        assert!(ok, "StdPark park_until must return true on ready=true");
    }

    #[test]
    fn unpark_increments_wake_counter() {
        // Verify the WAITPKG observer mechanism is wired: every
        // unpark MUST bump wake_counter so the WAITPKG path's
        // double-check after UMONITOR catches the wake.
        let p = Parker::new(8);
        let before = p.wake_counter.load(Ordering::Acquire);
        p.unpark();
        let after = p.wake_counter.load(Ordering::Acquire);
        assert_eq!(after, before + 1, "unpark must increment wake_counter");
    }

    #[test]
    fn shutdown_increments_wake_counter() {
        // shutdown routes through unpark so the WAITPKG observer
        // also wakes on shutdown (not just the std::thread permit).
        let p = Parker::new(8);
        let before = p.wake_counter.load(Ordering::Acquire);
        p.shutdown();
        let after = p.wake_counter.load(Ordering::Acquire);
        assert_eq!(after, before + 1, "shutdown must increment wake_counter via unpark");
        assert!(p.is_shutdown());
    }

    #[test]
    fn waitpkg_strategy_wakes_on_unpark_when_available() {
        // Skipped where WAITPKG does not run: no CPUID report, or a
        // trial that faulted. The opcodes would raise #UD there.
        if !crate::cpu_info::waitpkg_runs() {
            eprintln!(
                "skip waitpkg_strategy_wakes_on_unpark_when_available: \
                 WAITPKG does not run on this host"
            );
            return;
        }
        // WAITPKG-capable host: park with Waitpkg strategy + unpark
        // from helper thread. Owner thread must observe the wake
        // within the 10ms deadline.
        let ready = Arc::new(AtomicU32::new(0));
        let ready_clone = Arc::clone(&ready);
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();
        // Bounded through a channel rather than a join. A monitor wait
        // that misses its wake leaves the owner parked, and this arm
        // has no kernel permit behind it to fall back on, so a join
        // here waits for as long as the suite is allowed to run.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<(bool, Duration)>();
        let owner = thread::spawn(move || {
            let p = Arc::new(Parker::with_strategy(8, WaitStrategy::Waitpkg));
            tx.send(Arc::clone(&p)).unwrap();
            let t0 = Instant::now();
            let ok = p.park_until(|| ready.load(Ordering::Acquire) == 1);
            let result = (ok, t0.elapsed());
            if done_tx.send(result).is_err() {
                eprintln!("park_until returned after the test stopped waiting for it");
            }
            result
        });
        let p_owner = rx.recv().expect("owner must send its parker");
        thread::sleep(Duration::from_millis(20));
        ready_clone.store(1, Ordering::Release);
        p_owner.unpark();
        let (ok, elapsed) = parked_result(&done_rx, owner, "the unpark under WAITPKG");
        assert!(ok, "Waitpkg park_until must return true on unpark");
        // Cap should be well under 100ms; the 10ms UMWAIT deadline
        // bounds the worst case to ~10ms even if UMWAIT misses the
        // wake.
        assert!(elapsed < Duration::from_millis(100),
            "Waitpkg park_until took {elapsed:?}, expected < 100ms");
    }

    #[test]
    fn shutdown_unparks_so_blocked_thread_exits() {
        // Parker MUST be constructed inside the thread that will
        // park on it, because `Parker::new` captures
        // `thread::current()` for the unpark target. A Parker
        // built in main and parked-on by a spawned thread would
        // unpark main, not the spawned thread, and deadlock.
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();
        // The result comes back over a channel rather than from the
        // join, so the wait for it can be bounded. A join cannot: the
        // one failure this test exists to catch is a shutdown that does
        // not wake the parked thread, and against that a join blocks
        // for as long as the suite is allowed to run. Observed in a
        // virtual machine, where the whole suite sat in futex_wait_queue for over
        // four hours and reported nothing, so the defect presented as a
        // hung build rather than as a failure naming itself.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<bool>();
        let owner = thread::spawn(move || {
            let p = Arc::new(Parker::new(8));
            tx.send(Arc::clone(&p)).unwrap();
            let woke = p.park_until(|| false);
            if done_tx.send(woke).is_err() {
                // The receiver is gone, which means the wait below
                // timed out and the test is already failing. The park
                // did return, late, and that is a different fact from
                // never returning at all.
                eprintln!("park_until returned after the test stopped waiting for it");
            }
            woke
        });
        let p_owner = rx.recv().expect("owner must send its parker");
        thread::sleep(Duration::from_millis(50));
        p_owner.shutdown();
        let ok = parked_result(&done_rx, owner, "the shutdown");
        assert!(!ok, "shutdown must surface as park_until -> false");
    }

    /// UMWAIT arms that came back early with the line unchanged move
    /// that wait alone to `TPAUSE`. Judged from given arm lengths, so no
    /// instruction runs and any host can check it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn early_umwait_arms_move_that_wait_alone_to_tpause() {
        let mut wait = LineWait::on(Monitor::Waitpkg);
        let (doubts_before, _) = monitor_doubts();
        for _ in 0..ARMS_BEFORE_JUDGING {
            assert_eq!(wait.stage, LineStage::Judging);
            wait.judge(false, false, 600);
        }
        assert_eq!(wait.stage, LineStage::Pausing);
        assert!(monitor_doubts().0 > doubts_before, "the wait was not counted");
        assert_eq!(
            LineWait::on(Monitor::Waitpkg).stage,
            LineStage::Judging,
            "a later wait starts unjudged"
        );
    }

    /// An arm cut short by an interrupt is a monitor that held, a woken
    /// one is no evidence either way, and one that reached its deadline
    /// or the operating system's limit held.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn arms_that_held_or_were_woken_keep_the_monitor() {
        // 420,791 cycles across four arms, a 7900X under load.
        let mut interrupted = LineWait::on(Monitor::Waitpkg);
        for _ in 0..ARMS_BEFORE_JUDGING {
            interrupted.judge(false, false, 105_000);
        }
        assert_eq!(interrupted.stage, LineStage::Holding);

        let mut woken = LineWait::on(Monitor::Waitpkg);
        for _ in 0..ARMS_BEFORE_JUDGING * 4 {
            woken.judge(false, true, 100);
        }
        assert_eq!(woken.stage, LineStage::Judging);

        let mut held = LineWait::on(Monitor::Waitpkg);
        held.judge(true, false, 100);
        assert_eq!(held.stage, LineStage::Holding);
    }

    /// A MONITORX wait is never judged: a short arm that held ends at
    /// its own timer, and cannot be told from one that never armed.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_monitorx_wait_is_never_judged() {
        assert_eq!(LineWait::on(Monitor::Monitorx).stage, LineStage::Holding);
    }

    /// A line of its own, so nothing but the test's store lands on it.
    #[cfg(target_arch = "x86_64")]
    #[repr(align(64))]
    struct OwnLine(AtomicU64);

    /// A store from another thread ends a wait on this host's monitor.
    /// Each step is bounded, so a store the monitor missed costs a step
    /// rather than hanging the test.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_line_wait_ends_on_a_store_from_another_thread() {
        let Some(mut wait) = LineWait::begin() else {
            eprintln!("skip a_line_wait_ends_on_a_store_from_another_thread: no monitor wait");
            return;
        };
        let flag = Arc::new(OwnLine(AtomicU64::new(0)));
        let storer = {
            let flag = Arc::clone(&flag);
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(20));
                flag.0.store(1, Ordering::Release);
            })
        };
        let line = core::ptr::from_ref(&flag.0).cast::<u8>();
        let give_up = Instant::now() + PARK_DEADLINE;
        let mut armed = 0u32;
        while flag.0.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < give_up, "the store never ended the wait");
            // SAFETY: `flag` outlives the loop.
            let step = unsafe {
                wait.step(line, tsc_now().saturating_add(2_000_000), || {
                    flag.0.load(Ordering::Acquire) != 0
                })
            };
            match step {
                LineStep::Armed => armed += 1,
                LineStep::Paused | LineStep::Over => {}
            }
        }
        storer.join().expect("the storing thread panicked");
        assert!(armed > 0, "the wait never armed the monitor, so it tested nothing");
    }

    /// Where the monitor did not hold on a WAITPKG host, the rest of the
    /// wait sleeps in `TPAUSE` slices until its deadline. Runs only
    /// where WAITPKG runs.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_wait_whose_monitor_did_not_hold_pauses_until_its_deadline() {
        if !crate::cpu_info::waitpkg_runs() {
            eprintln!(
                "skip a_wait_whose_monitor_did_not_hold_pauses_until_its_deadline: \
                 WAITPKG does not run on this host"
            );
            return;
        }
        let mut wait = LineWait::on(Monitor::Waitpkg);
        for _ in 0..ARMS_BEFORE_JUDGING {
            wait.judge(false, false, 1);
        }
        assert_eq!(wait.stage, LineStage::Pausing);
        let flag = OwnLine(AtomicU64::new(0));
        let line = core::ptr::from_ref(&flag.0).cast::<u8>();
        let deadline = tsc_now().saturating_add(1_000_000);
        let mut slices = 0u32;
        loop {
            // SAFETY: `flag` outlives the loop.
            match unsafe { wait.step(line, deadline, || false) } {
                LineStep::Paused => slices += 1,
                LineStep::Over => break,
                other => panic!("a pausing wait stepped {other:?}"),
            }
        }
        assert!(slices > 0, "no slice ran");
        assert!(tsc_now() >= deadline);
    }
}
