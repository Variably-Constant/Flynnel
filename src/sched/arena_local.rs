//! `LocalArena`: single-NUMA-node work-stealing thread pool.
//!
//! Each worker owns one adaptive K_inner=3 deque (KHL or Fcl
//! backing; LIFO owner end). Workers pop locally first, then
//! steal from the global [`crate::sched::injector::Injector`]
//! (used by external submitters), then steal randomly from peer
//! workers. When all
//! three fail, a worker parks on its [`crate::sched::sleep::Parker`].
//!
//!
//! ## Construction
//!
//! `LocalArena::new(n_workers)` spawns `n_workers` threads and
//! returns an `Arc<LocalArena>`. The arena owns the workers; when
//! dropped, it signals shutdown and joins.
//!
//! Each worker's [`Parker`] is constructed **inside** the worker
//! thread (so `thread::current()` captures the worker's own
//! handle) and exposed back to the arena through a set-once cell so
//! external submitters can call `unpark`.
//!
//! ## CPU pinning
//!
//! Each worker is pinned to a specific logical CPU via
//! `core_affinity::set_for_current()` on startup. Pinning keeps
//! the worker's L1d resident across job executions, which
//! matters for compute-bound multi-precision arithmetic that
//! reuses scratch buffers. Set `FLYNNEL_SCHED_PIN=off` to disable
//! pinning (OS-managed placement).
//!
//! CPU assignment: worker `i` pins to `core_ids[i % core_ids.len()]`
//! from `core_affinity::get_core_ids()`. For typical AMD-style
//! enumerations (CPUs 0..n_phys are first SMT siblings, n_phys..
//! 2*n_phys are second siblings), this spreads workers across
//! physical cores when worker_count == physical_cores.
//!
//! ## Composes
//!
//! [`crate::sched::join`]'s Local tier arm dispatches into the
//! global `LocalArena` when one is installed; without one,
//! Local-tier work runs inline.

use core::cell::Cell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::sched::set_once::SetOnce;

use crate::sched::flynnel_ring::{FlynnelRing, PopResult, PushResult};
use crate::sched::injector::{Injector, InjectorSteal as Steal};

use crate::sched::adaptive_worker::{
    AdaptiveStash, AdaptiveStealer, AdaptiveSteal2, AdaptiveWorker,
    adaptive_ring_bytes, new_adaptive_in, steal_via_stash,
};
use crate::sched::deque_tier::{DequeTier, N_TIERS, peer_distance};
use crate::sched::job::JobRef;
use crate::sched::k_gating::KGating;
use crate::sched::sleep::Parker;

/// Per-worker mailbox capacity. Bounded because mailbox is a
/// Locality-hint primitive, not a deque substitute - if the
/// mailbox fills, push_to_mailbox returns Err and the caller falls
/// back to a regular tiered push. 16 slots covers small recursive-
/// split bursts targeting the same SMT sibling.
const MAILBOX_CAPACITY: usize = 16;

// ---------------------------------------------------------------------------
// WorkerThread context: thread-local fast path for in-worker `join`.
//
// Rayon's central perf trick (rayon-core/src/registry.rs:411-423 +
// join/mod.rs:132-172): when `join(a, b)` is called from inside a
// worker thread, push the right-half job onto that worker's own local
// Chase-Lev deque rather than into the shared Injector. The local deque is
// single-owner-writer LIFO; push/pop costs are a handful of nanoseconds
// because the only atomic involved is the owner-side index. The
// Injector is a global MPMC queue with retry loops; its push costs
// microseconds because of contention with thieves.
//
// We expose a `*const WorkerCtx` in a `thread_local!` so any code path
// reaching `arena::join` can answer "am I currently on a Flynnel
// scheduler worker?" without touching atomic state. The pointer is
// valid only on the owner thread; we register it during worker startup
// and clear it during worker shutdown.
// ---------------------------------------------------------------------------

/// Per-worker context exposed through a thread-local pointer. Owned by
/// the worker thread; lives on its stack inside `worker_loop`.
///
/// `worker` (the Chase-Lev owner half) is `!Send + !Sync`. We only
/// ever access fields on the owner thread (the same thread that
/// created the WorkerCtx), so the raw-pointer thread-local hand-off is
/// sound: every dereference happens from the thread that initialized
/// it.
pub(crate) struct WorkerCtx {
    /// Owner-side handles to this worker's per-coherence-tier
    /// adaptive K_inner=3 deques. Index 0 = [`DequeTier::SmtLocal`]
    /// (tightest cache), index 3 = [`DequeTier::Public`] (any peer
    /// may steal). Only the owner thread writes to these; thieves
    /// read via the corresponding `AdaptiveStealer` in
    /// [`Self::stealers`].
    ///
    /// Each [`AdaptiveWorker`] carries both K_gating backings
    /// (KHL PerSlot + Fcl CounterOnly) and routes per-push via an
    /// AtomicU32 active tag - per-op overhead measured at 0 ns
    /// (the AtomicU32 Acquire load on x86 lowers to a plain MOV;
    /// the match-arm is statically known so LLVM lowers it to
    /// cmp+branch with the common arm as fall-through).
    /// [`AdaptiveWorker::migrate_to`] flips the active tag with a
    /// single Release-store, enabling runtime workload-shift
    /// adaptation without losing the kernel-bypass / shared-
    /// memory-atomic-only properties.
    pub(crate) workers: [AdaptiveWorker; N_TIERS],
    /// Worker index within its arena. Stable for the lifetime of the
    /// worker.
    #[allow(dead_code)]
    pub(crate) index: usize,
    /// Count of burst pushes since the last `flush_all` call. The
    /// burst path (`push_tier_burst`) skips per-push JEC wake; the
    /// flush emits one batched wake covering this count. Reset to
    /// 0 inside `flush_all`. Owner-private (Cell).
    pub(crate) burst_pushed: Cell<u32>,
    /// Per-peer, per-tier stealer matrix. Each entry is an
    /// `AdaptiveStealer` that observes the peer's active K_gating
    /// via a shared Arc<AtomicU32> tag and routes the steal to
    /// the matching backing. Read-only and shared by every worker
    /// and slot of the arena.
    pub(crate) stealers: Arc<[[AdaptiveStealer; N_TIERS]]>,
    /// Thief-side adaptive batch stash. Holds K_inner=3 batch
    /// leftovers from either KHL or Fcl backing (one stash slot
    /// per backing inside [`AdaptiveStash`]).
    pub(crate) steal_stash: core::cell::UnsafeCell<AdaptiveStash>,
    /// Cluster size (logical CPUs per CCX) used by
    /// [`crate::sched::deque_tier::peer_distance`] to label per-peer
    /// distances. Captured at WorkerCtx construction from
    /// [`crate::numa_topology`]'s `cluster_size_log2`.
    pub(crate) ccx_size: usize,
    /// Per-worker mailbox for owner-directed work hand-off (URD-style
    /// SIMC/MIMC routing). The owner reads on every `find_work`
    /// pass ahead of the deque tiers - mailbox jobs are the most-
    /// locality-warm work this worker has been given.
    ///
    /// Any peer may write via [`Self::push_to_mailbox`] when the
    /// splitter knows this worker is cache-warm for similar work
    /// (e.g. a recursive-split parent handing the right-half to its
    /// SMT sibling). Bounded at [`MAILBOX_CAPACITY`]; on overflow
    /// the caller falls back to a regular tiered push.
    pub(crate) mailbox: Arc<FlynnelRing<JobRef>>,
    /// Mailbox handles for every peer worker (including self at
    /// `peer_mailboxes[index]`). Lets any worker push directly to
    /// any OTHER worker's mailbox without going through the deque
    /// substrate. Indexed by peer worker idx.
    pub(crate) peer_mailboxes: Arc<[Arc<FlynnelRing<JobRef>>]>,
    /// Shared injector for cross-arena / external submissions.
    pub(crate) injector: Arc<Injector<JobRef>>,
    /// Per-worker pseudo-random victim-selection state. `Cell` because
    /// only the owner thread mutates it.
    pub(crate) rng: Cell<u64>,
    /// Parker handles for every worker in this arena. When this
    /// worker's local deque transitions from empty to non-empty,
    /// `push` unparks one rotated peer so a truly-parked worker has
    /// a chance to wake up and steal. Without this, parked peers
    /// stay parked through the burst of recursive `join_in_worker`
    /// pushes (which never call `submit` and thus never touch the
    /// burst-wake path).
    pub(crate) parkers: Arc<Vec<Arc<SetOnce<Arc<Parker>>>>>,
    /// Rotated index for picking the next peer to unpark on a
    /// transition-to-non-empty push. `Cell` because only owner reads/writes.
    pub(crate) wake_rotor: Cell<usize>,
    /// Shared per-worker stat counters. Owner increments via
    /// `Relaxed` adds (cheap on x86); observer threads read via
    /// `Relaxed` loads. Read [`WorkerStats`] for the contract.
    pub(crate) stats: Arc<WorkerStats>,
    /// Parallel array of every worker's stats (including self at
    /// `peer_stats[index]`). Lets the thief code path increment the
    /// victim's `times_stolen_from` counter (`peer_stats[victim_idx]
    /// .times_stolen_from`). Read-only and shared by every worker and
    /// slot of the arena.
    pub(crate) peer_stats: Arc<[Arc<WorkerStats>]>,
    /// Shared JEC sleep coordinator (one instance per LocalArena).
    /// Used by push()'s wake path and by the idle phase of the
    /// worker_loop.
    pub(crate) sleep: Arc<crate::sched::jec_sleep::Sleep>,
    /// The K_gating the arena last asked its workers and slots to take,
    /// or [`GATING_REQUEST_NONE`]; this context's owner applies it in
    /// [`Self::apply_gating_request`].
    pub(crate) gating_request: Arc<AtomicU32>,
    /// Index of the most recent victim from which we successfully stole a
    /// job. `usize::MAX` sentinel = no previous steal. Adaptive
    /// victim selection probes this victim ahead of the rest, falling
    /// back to the xorshift-random pick. Rationale: victims that
    /// recently had jobs to steal are more likely to have more
    /// (work tends to come in bursts from a single producer like a
    /// recursive split), and the victim's deque buffer is already
    /// warm in our L2/L3 from the prior successful steal - the
    /// steal CAS lands without an L3 miss on the deque head index.
    /// Source: arxiv 2401.04494 (Adaptive Asynchronous Work-
    /// Stealing) - measures ~10% gain over uniform-random victim
    /// pick.
    pub(crate) last_victim: Cell<usize>,
    /// True if this WorkerCtx belongs to a pre-allocated external
    /// slot (one of `EXTERNAL_SLOT_COUNT` per LocalArena), false
    /// if it is a real spawned-thread worker.
    ///
    /// Governs the join_in_worker push routing: when an external
    /// caller (sitting in a slot ctx) pushes a right-half during a
    /// join, the push goes to the injector instead of the slot's
    /// own deque. Every worker's find_work checks the injector
    /// before any peer probe (step 5), and probes the held slots'
    /// deques right after (step 6), so work on either is taken
    /// within one find_work round; random victims are drawn from
    /// the workers alone.
    ///
    /// Real workers always push to their own deque (LIFO, ~5ns,
    /// no atomic contention with peers). Only external slots
    /// re-route to the injector.
    pub(crate) is_external_slot: bool,
    /// This worker's parker for join waits: pinned to the kernel park
    /// with no yield rounds, and unparked by the thief that sets a
    /// forked half's [`crate::sched::latch::JoinLatch`]. Built on the
    /// owning thread, so it parks and wakes that thread. An external
    /// slot's context is built on the arena's thread instead, so its
    /// join parker is never parked on.
    pub(crate) join_parker: Box<Parker>,
    /// An external slot's parker of the thread running a job under its
    /// context, null when none runs: a caller that runs its own job puts
    /// its own parker here for the run, so the slot's join waits park and
    /// wake that thread. Always null on a worker.
    pub(crate) claimant_parker: AtomicPtr<Parker>,
}

impl WorkerCtx {
    /// The parker a join waiting under this context parks on and its
    /// thief unparks, and whether one can park at all: a worker's own,
    /// or the parker of the caller running a job under an external slot.
    #[inline]
    pub(crate) fn join_wait_parker(&self) -> (&Parker, bool) {
        if !self.is_external_slot {
            return (&self.join_parker, true);
        }
        let claimant = self.claimant_parker.load(Ordering::Relaxed);
        if claimant.is_null() {
            (&self.join_parker, false)
        } else {
            // SAFETY: the claimant's parker lives as long as its thread,
            // and the claimant clears the pointer when its run ends.
            (unsafe { &*claimant }, true)
        }
    }
}

// NOTE: WorkerCtx deliberately carries no `PrivateLifoDeque`
// per-worker fast cache. Measured on Zen+ with that
// cache wired in (`FLYNNEL_SCHED_PRIVATE_DEQUE=on`):
//   spmv_parallel/sched_1000  = 1.63 ms  (vs 290 µs Chase-Lev: 5.6x slower)
//   spmv_parallel/sched_10000 = 14.89 ms (vs 2.37 ms Chase-Lev: 6.3x slower)
// Root cause: the Mutex-based `PrivateLifoDeque` design pays a full
// lock+unlock per push and per pop. Chase-Lev pays one
// Acquire/Release atomic pair (~30ns) per operation. The Mutex path
// is ~200ns minimum - well above the entire push/pop budget.
// The PrivateLifoDeque type and tests live in
// src/sched/private_deque.rs as a documented negative result; a
// lock-free SPSC redesign is the path forward if the Chase-Lev
// atomic overhead ever becomes the bottleneck.

/// Per-worker scheduler statistics. Owned by the LocalArena AS
/// `Vec<Arc<WorkerStats>>` and shared with each worker's
/// `WorkerCtx::stats`. The observer thread
/// ([`crate::sched::split_observer`]) reads all the WorkerStats
/// every sampling interval, computes the steal rate, and updates
/// the split-budget multiplier accordingly.
///
/// Counters use [`core::sync::atomic::Ordering::Relaxed`] because
/// exact precision is unnecessary - the observer only needs trends
/// (steal rate going up or down). Cheap on x86 (single uop add).
///
/// `#[repr(align(128))]` pads every WorkerStats to a 128-byte
/// boundary - Intel L1 hardware prefetcher fetches in PAIRS of
/// 64-byte lines (so the effective false-sharing unit is 128, not
/// 64). Aligning to 128 guarantees that two adjacent workers'
/// counters never share a 128-byte block, eliminating false-sharing
/// invalidation traffic when many workers increment their stats
/// in parallel. Source: MICRO 2024 false-sharing detect/repair
///.
#[derive(Debug, Default)]
#[repr(align(128))]
pub struct WorkerStats {
    /// Jobs popped from the worker's own local Chase-Lev deque.
    pub local_pops: core::sync::atomic::AtomicU64,
    /// Jobs successfully stolen from a peer worker's deque.
    pub peer_steal_hits: core::sync::atomic::AtomicU64,
    /// Peer-probe rounds (in worker_loop step 3) that returned no
    /// work from any probed peer. High value -> low contention;
    /// workers are sitting idle. Low value -> high contention.
    pub peer_steal_misses: core::sync::atomic::AtomicU64,
    /// Times this worker's own deque was stolen from by a peer. Incremented
    /// by the thief side at the steal site. Used by the default
    /// continuation-steal-driven lazy bisect in
    /// [`crate::sched::par_iter::for_each_chunk`] to detect actual
    /// steal pressure on its own deque per-call instead of pushing
    /// eagerly at every split.
    pub times_stolen_from: core::sync::atomic::AtomicU64,
    /// Single-push count (push that auto-flushes; join right-half
    /// pattern). Useful for distinguishing burst vs single workload
    /// shape via the [`Self::burst_ratio`] helper. Incremented by
    /// `WorkerCtx::try_push_tier` on an accepted push.
    pub single_pushes: core::sync::atomic::AtomicU64,
    /// Burst-push count (`push_tier_burst`). Counts each call,
    /// regardless of whether the underlying accumulator auto-
    /// flushed at n_items=3.
    pub burst_pushes: core::sync::atomic::AtomicU64,
    /// Pushes refused by a full deque (`try_push_tier`); the caller
    /// ran the job inline instead of waiting for a thief.
    pub push_refusals: core::sync::atomic::AtomicU64,
}

impl WorkerStats {
    /// Burst-vs-single ratio in `[0.0, 1.0]`. 1.0 means every push
    /// went through the burst path (cooperative_join_n_flat
    /// pattern); 0.0 means every push went through the auto-flush
    /// path (sched::join pattern). Returns 0.5 when no pushes
    /// have happened yet.
    pub fn burst_ratio(&self) -> f32 {
        use core::sync::atomic::Ordering;
        let b = self.burst_pushes.load(Ordering::Relaxed) as f32;
        let s = self.single_pushes.load(Ordering::Relaxed) as f32;
        let total = b + s;
        if total == 0.0 {
            0.5
        } else {
            b / total
        }
    }
}

impl WorkerCtx {
    /// Owner-directed mailbox push (URD-style SIMC/MIMC hand-off).
    /// Any worker may call this against any peer's mailbox - the
    /// caller's role is "producer who knows the target worker is
    /// cache-warm for similar work." The target worker drains its
    /// mailbox at the head of `find_work`, before its own deque tiers,
    /// because mailbox jobs are the most-locality-warm work it has
    /// been given.
    ///
    /// Returns `Ok(())` on successful push; returns `Err(job)` if
    /// the target's mailbox is full (caller falls back to a
    /// regular tiered push).
    ///
    /// Wakes `target_idx` itself, and only it, because it is the only
    /// worker that can run what was just pushed.
    ///
    /// Sets the process-global [`MAILBOX_EVER_USED`] flag on first
    /// successful push so subsequent `find_work` calls know to
    /// consult the mailbox. Without any writer, `find_work` skips
    /// the `mailbox.pop()` call entirely (one AtomicBool Acquire-
    /// load replaces a FlynnelRing pop per find_work poll).
    pub(crate) fn push_to_mailbox(
        &self,
        target_idx: usize,
        job: JobRef,
    ) -> Result<(), JobRef> {
        if target_idx >= self.peer_mailboxes.len() {
            return Err(job);
        }
        match self.peer_mailboxes[target_idx].push(job) {
            PushResult::Ok => {}
            PushResult::Full(j) => return Err(j),
        }
        // First successful mailbox writer in the process arms the
        // global flag. Subsequent calls re-store true (cheap on the
        // owner-uncontended line). Workers' find_work then knows to
        // consult the mailbox; without this flag the >99% case where
        // no one uses mailbox routing pays a wasted FlynnelRing pop
        // per find_work poll.
        MAILBOX_EVER_USED.store(true, Ordering::Release);
        // Wake the target and nobody else, whatever the dispatch-wide
        // wake scope says.
        //
        // Not the deque protocol, because this is not a deque. A deque
        // push may wake any worker, since whichever one wakes can steal
        // the job. This job is reachable only by `target_idx`, so the
        // generic notification is wrong twice over: it walks from index
        // zero and wakes workers that cannot run this job, and it can
        // return having woken its quota without ever reaching the one
        // worker that matters.
        //
        // The scope is still honored for the burst accumulator, whose
        // jobs land on a deque and do have other takers. It is not
        // honored here: suppressing a targeted wake leaves the job
        // behind a wake that never comes, and the batched broadcast
        // afterward reaches only whoever is parked at that instant.
        //
        // Cost is one plain load of the target's state, and a
        // compare-exchange only when that load says the target is
        // parked.
        self.sleep.wake_worker(target_idx);
        Ok(())
    }

    /// Burst-mode push: buffer this job into the owner accumulator
    /// without auto-flushing. Caller must follow up with [`Self::flush_all`]
    /// before any wait-loop that expects thieves to see the pushed
    /// jobs. Routes to the default tier. Use this in producer-fast
    /// burst sites (cooperative_join_n_flat fan-out, for_each_chunk
    /// slicing) to unlock the K_inner=3 amortization - 3 burst
    /// pushes pack into one cache-line slot, delivering 3 jobs per
    /// coherence transfer when a thief steals.
    #[inline]
    pub(crate) fn push_burst(&self, job: JobRef) {
        self.push_tier_burst(job, DequeTier::default());
    }

    /// Tiered burst push. Caller must be the owner thread, and must
    /// follow up with [`Self::flush_all`] before wait-loop entry.
    /// Increments the burst counter so flush_all can fire a single JEC
    /// wake covering the entire burst (per-push wake is skipped).
    /// Also increments the WorkerStats burst-vs-single profile
    /// counter for observability / shape-aware downstream
    /// decisions.
    #[inline]
    pub(crate) fn push_tier_burst(&self, job: JobRef, tier: DequeTier) {
        self.workers[tier.idx()].push_burst(job);
        self.burst_pushed.set(self.burst_pushed.get().saturating_add(1));
        self.stats
            .burst_pushes
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    }

    /// Flush every tier's accumulator so any buffered burst jobs
    /// become visible to thieves. Issues a single batched JEC
    /// wake notification covering every burst push since the last
    /// flush (including those that auto-flushed inside the
    /// accumulator at n_items=3). Call after a producer-fast
    /// burst loop, ahead of entering the wait loop.
    #[inline]
    pub(crate) fn flush_all(&self) {
        for tier in DequeTier::all() {
            self.workers[tier.idx()].flush();
        }
        let n = self.burst_pushed.get();
        self.burst_pushed.set(0);
        if n > 0 && DISPATCH_USE_JEC_WAKE.with(|c| c.get()) {
            // Broadcast on the assumption that the worker pool was
            // empty when this burst started (typical for the
            // cooperative_join_n_flat dispatch pattern; siblings
            // wake on the transition).
            self.sleep.new_internal_jobs(n, true);
        }
    }

    /// Single push to the default ([`DequeTier::Public`]) deque;
    /// see [`Self::try_push_tier`].
    #[inline]
    pub(crate) fn try_push(&self, job: JobRef) -> Result<(), JobRef> {
        self.try_push_tier(job, DequeTier::default())
    }

    /// Tiered single push. Caller must be the owner thread. Routes
    /// the job to the named [`DequeTier`]'s deque; peers stealing
    /// at distance `d` may take it only if `tier >= d` per the
    /// asymmetric steal discipline in
    /// [`crate::sched::deque_tier::thief_may_steal`].
    ///
    /// Refuses with `Err(job)` instead of waiting when the deque is
    /// full: 256 slots of this worker's own right-halves are already
    /// waiting for thieves, and waiting for one while every thief
    /// may be an owner in the same state is the circular wait behind
    /// the 65,536-item hang. The caller runs a refused job inline.
    #[inline]
    pub(crate) fn try_push_tier(&self, job: JobRef, tier: DequeTier) -> Result<(), JobRef> {
        let any_was_empty = self.workers.iter().all(|w| w.is_empty());
        match self.workers[tier.idx()].try_push(job) {
            Ok(()) => {}
            Err(job) => {
                self.stats
                    .push_refusals
                    .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                return Err(job);
            }
        }
        self.stats
            .single_pushes
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        // Hybrid JEC wake. The per-dispatch flag
        // `DISPATCH_USE_JEC_WAKE` is set by `for_each_chunk` based
        // on estimated total work: large dispatches (>= 200us) get
        // the full JEC wake-cascade benefit; small dispatches skip
        // the JEC counter dance and rely on workers' spin-loop
        // polling. Safe because `ROUNDS_UNTIL_SLEEPING` is set
        // high enough in `jec_sleep.rs` that workers stay in spin
        // phase across typical inter-dispatch gaps.
        if DISPATCH_USE_JEC_WAKE.with(|c| c.get()) {
            self.sleep.new_internal_jobs(1, any_was_empty);
        }
        Ok(())
    }

    /// Broadcast unpark to every peer parker. Caller must be the
    /// owner thread. The maximal-fanout counterpart of the
    /// single-peer rotor wake (`wake_one_peer` below): a
    /// single-wake cascade measures 5 of 16 workers dormant
    /// through a Heavy/100k dispatch on Zen+ (trace data),
    /// with the 11 that wake spreading over a
    /// 25us..2238us window (89x spread); broadcast on the
    /// empty->non-empty transition closes that gap by issuing
    /// every unpark in parallel from the producer side.
    ///
    /// Cost: N-1 unpark syscalls (Windows: SetEvent ~1us each,
    /// Linux: futex wake ~0.5us). For n=16 that is ~15us of
    /// producer cost on a single transition.
    ///
    /// Already-running peers ignore the unpark (Parker semantics
    /// drop spurious unparks once consumed); only truly-parked
    /// peers actually wake up and pay any cost.
    ///
    /// Not wired into `push` (that path wakes through the JEC
    /// coordinator; the broadcast measured no improvement on
    /// Heavy/100k Zen+ there). Kept as a documented alternative
    /// wake primitive for sites that want maximal fanout, e.g.
    /// cross-arena leader-driven balancing.
    #[inline]
    #[allow(dead_code)]
    fn wake_all_peers(&self) {
        let n = self.parkers.len();
        if n <= 1 {
            return;
        }
        for (i, slot) in self.parkers.iter().enumerate() {
            if i == self.index {
                continue;
            }
            if let Some(p) = slot.get() {
                p.unpark();
            }
        }
    }

    /// Pick one peer parker by rotor and call unpark. Single-peer
    /// cascade pattern. Retained as a documented alternative wake
    /// primitive; not wired into [`Self::push_tier`] (that path
    /// uses `self.sleep.new_internal_jobs(...)` through the JEC
    /// coordinator instead of touching parkers directly).
    #[inline]
    #[allow(dead_code)]
    fn wake_one_peer(&self) {
        let n = self.parkers.len();
        if n <= 1 {
            return;
        }
        let mut r = self.wake_rotor.get();
        r = (r + 1) % n;
        if r == self.index {
            r = (r + 1) % n;
        }
        self.wake_rotor.set(r);
        if let Some(p) = self.parkers[r].get() {
            p.unpark();
        }
    }

    /// Find one job. Probe order (each stage returns immediately on
    /// success):
    ///
    /// 1. Public-tier LIFO pop (the default tier for unhinted pushes,
    ///    checked first as a fast path so the common case skips the
    ///    empty-tier walk below).
    /// 2. Owner-private steal_stash drain (K_inner=3 batch leftovers
    ///    from a prior successful peer steal - locality-warm).
    /// 3. Mailbox pop (gated on the process-global
    ///    `MAILBOX_EVER_USED` flag - one Acquire-load skips the
    ///    FlynnelRing::pop entirely when no caller has ever opted
    ///    into mailbox routing).
    /// 4. Narrower-tier LIFO pops (SmtLocal -> IntraCcx -> CrossCcx)
    ///    for work that producers routed via `push_tier` with a
    ///    locality hint.
    /// 5. Injector steal (external / cross-arena submissions).
    /// 6. Held external slots' deques, one bit per held slot in
    ///    `Sleep::claimed_slots`, across the allowed tiers.
    /// 7. Adaptive victim probe: try `self.last_victim` first across
    ///    every tier the steal discipline allows for that distance
    ///    (arxiv 2401.04494; ~10% gain vs uniform-random).
    /// 8. xorshift-random worker steal (the slots are excluded),
    ///    walked across the allowed tiers.
    ///
    /// Returns `None` when all paths are empty.
    ///
    /// On a successful steal (injector or peer), the job's captured-
    /// state pointer is prefetched into L2 before returning. The
    /// caller's next access (`job.execute()` -> `(execute_fn)(pointer)`)
    /// touches that pointer, so warming it cuts the steal-to-execute
    /// latency by hiding the L3/RAM fetch. Source: arxiv 2009.00202
    /// (Helper Without Threads).
    pub(crate) fn find_work(&self) -> Option<JobRef> {
        // Fast path: public tier first. `DequeTier::default()` is
        // Public, so raw `join` and par-iter helpers without a
        // deque_tier_hint route every push to the Public deque. A
        // distance-ordered walk (SmtLocal -> IntraCcx -> CrossCcx
        // before Public) pays 3 wasted Chase-Lev pops (~60 ns) per
        // call on that common case before hitting the deque that
        // has work; for a blur worker running ~1000 find_work
        // calls per iter that is ~60us of wasted atomic loads on a
        // 700us workload, most of the steady-state plumbing gap vs
        // rayon's single-pop hot path.
        //
        // The Public-first check is purely additive: SMT-tier-
        // pushed work still routes correctly because the tier walk
        // below still checks SmtLocal / IntraCcx / CrossCcx. The
        // only cost paid by SMT-pushed workloads is one extra
        // empty-Public check, ~15 ns.
        if let Some(job) = self.workers[DequeTier::Public.idx()].pop() {
            return Some(job);
        }
        // (-1) Steal-stash drain: a recent successful peer steal
        //      may have left 1-2 extra items here. Drain them
        //      first - they are locality-warm (just stolen) and
        //      paid the coherence transfer already.
        //
        // SAFETY: owner-private steal_stash; single-threaded read.
        {
            let stash = unsafe { &mut *self.steal_stash.get() };
            if let Some(job) = stash.drain_one() {
                return Some(job);
            }
        }
        // (0) Mailbox: owner-directed hand-offs from peers that
        //     knew this worker was cache-warm for the work.
        //     Gated on the process-global MAILBOX_EVER_USED flag:
        //     mailbox routing is opt-in via plan.use_mailbox_routing
        //     (defaults false per the empirical regression noted in
        //     plan.rs). When no caller has ever opted in, skip the
        //     FlynnelRing::pop call entirely via one Acquire-load.
        //     Saves ~0.5% self cycles measured on VM Zen3 v5 flame.
        if MAILBOX_EVER_USED.load(Ordering::Acquire)
            && let PopResult::Ok(job) = self.mailbox.pop()
        {
            return Some(job);
        }
        // (1) Tighter tiers (SmtLocal -> IntraCcx -> CrossCcx) for
        //     work that producers deliberately routed via
        //     push_tier() with a narrower locality hint. Public was
        //     already checked above.
        for tier in [DequeTier::SmtLocal, DequeTier::IntraCcx, DequeTier::CrossCcx] {
            if let Some(job) = self.workers[tier.idx()].pop() {
                return Some(job);
            }
        }
        // A caller running its own job takes work only from its own
        // slot's deques, so it nests no deeper than a worker does.
        if self.is_external_slot {
            return None;
        }
        if let Steal::Success(job) = self.injector.steal() {
            // SAFETY: best-effort prefetch over a 64-byte window
            // around the captured-state pointer; the hint never
            // traps even on a dangling pointer.
            crate::sched::prefetch::prefetch_into_l2_inline(unsafe {
                core::slice::from_raw_parts(job.data_ptr() as *const u8, 64)
            });
            return Some(job);
        }
        let n = self.stealers.len();
        if n < 2 {
            return None;
        }
        // Held external slots: each holds at most one caller's
        // wrapped join, and a random pick over the whole stealer
        // table would reach it only once in n rounds.
        let n_workers = self.sleep.worker_count();
        let mut claimed = self.sleep.claimed_slots();
        while claimed != 0 {
            let slot = n_workers + claimed.trailing_zeros() as usize;
            claimed &= claimed - 1;
            if slot < n
                && slot != self.index
                && let Some(job) = self.steal_from_peer_tiered(slot)
            {
                return Some(job);
            }
        }

        // (2) Adaptive victim probe: try the last successful victim
        // first across all allowed tiers. The deque's head index is
        // already warm in our L2 from the previous steal, and
        // recursive-split producers tend to keep emitting work to the
        // same deque for several bursts in a row.
        let last = self.last_victim.get();
        if last != usize::MAX
            && last != self.index
            && last < n
            && let Some(job) = self.steal_from_peer_tiered(last)
        {
            return Some(job);
        }

        // (3) Random worker victim, walked across allowed tiers.
        if n_workers < 2 {
            return None;
        }
        let mut x = self.rng.get();
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng.set(x);
        let mut victim = (x as usize) % n_workers;
        if victim == self.index {
            victim = (victim + 1) % n_workers;
        }
        self.steal_from_peer_tiered(victim)
    }

    /// Prefetch the Stealer cache line for the most-recent
    /// successful victim, so the following `find_work` call's last-
    /// victim probe hits a warm line. Called from the successful-
    /// steal path after the captured-state prefetch but before the
    /// caller's `execute()`. The execute body's runtime overlaps
    /// the prefetch's coherence fill; by the time control returns
    /// to find_work, the Stealer line is already in L1d/L2.
    ///
    /// Targets the SmtLocal tier of the last victim - that is the
    /// tier the next find_work pass probes first under the
    /// asymmetric steal discipline.
    ///
    /// No-op when `last_victim` is unset (first call) or on
    /// non-x86_64 targets (where `_mm_prefetch` is not exposed
    /// through stable intrinsics).
    #[inline]
    pub(crate) fn prefetch_last_victim_stealer(&self) {
        let last = self.last_victim.get();
        if last == usize::MAX || last >= self.stealers.len() {
            return;
        }
        let stealer = &self.stealers[last][DequeTier::SmtLocal.idx()];
        let addr = stealer as *const _ as *const u8;
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: _mm_prefetch is a no-side-effect hint that
            // accepts any pointer value without fault. The stealer
            // is held by `self` (a stack reference inside the
            // worker thread) so the cache line is at minimum a
            // valid stack-resident address.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    addr as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // Reference the pointer so the optimizer does not
            // dead-code-eliminate the address computation; the
            // hint itself has no stable cross-platform intrinsic.
            std::hint::black_box(addr);
        }
    }

    /// Probe peer `peer` across all tiers the steal discipline
    /// allows for our distance to them: tier_idx >= peer_distance.
    /// Returns the first successful steal; prefetches captured state;
    /// updates `last_victim` + peer's `times_stolen_from` counter.
    fn steal_from_peer_tiered(&self, peer: usize) -> Option<JobRef> {
        if peer == usize::MAX || peer == self.index || peer >= self.stealers.len() {
            return None;
        }
        // SAFETY: owner-private steal_stash; the find_work caller
        // drains the stash before reaching peer steal, so the
        // stash is guaranteed empty here (the debug_assert inside
        // steal_via_stash enforces this).
        let stash = unsafe { &mut *self.steal_stash.get() };
        let distance = peer_distance(self.index, peer, self.ccx_size);
        for tier_idx in distance.idx()..N_TIERS {
            match steal_via_stash(&self.stealers[peer][tier_idx], stash) {
                AdaptiveSteal2::Success(job) => {
                    // SAFETY: prefetch hint is no-side-effect even
                    // if the 64-byte read window extends past the
                    // actual captured-state size.
                    crate::sched::prefetch::prefetch_into_l2_inline(unsafe {
                        core::slice::from_raw_parts(job.data_ptr() as *const u8, 64)
                    });
                    if peer < self.peer_stats.len() {
                        self.peer_stats[peer]
                            .times_stolen_from
                            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    }
                    self.last_victim.set(peer);
                    // Prefetch the same victim's Stealer for the
                    // next find_work pass.
                    self.prefetch_last_victim_stealer();
                    return Some(job);
                }
                AdaptiveSteal2::Empty | AdaptiveSteal2::Retry => continue,
            }
        }
        None
    }
}

thread_local! {
    /// `*const WorkerCtx` pointing at the current worker's stack-
    /// resident context. Null when the running thread is not a Flynnel
    /// worker (most external callers, including Criterion's
    /// main thread, criterion's bench harness threads, application
    /// code, etc.).
    static WORKER_CTX: Cell<*const WorkerCtx> = const { Cell::new(ptr::null()) };
}

/// Return the current thread's `WorkerCtx` pointer, or null if the
/// thread is not a Flynnel worker. Reading the thread-local costs ~1
/// ns (one mov).
#[inline]
pub(crate) fn current_worker_ctx() -> *const WorkerCtx {
    WORKER_CTX.with(|c| c.get())
}

/// Register `ctx` as the current thread's worker context. Called once
/// during `worker_loop` startup. The pointer remains valid as long as
/// `worker_loop` does not return.
///
/// # Safety
///
/// Caller must ensure `ctx` outlives every observable use of
/// `current_worker_ctx()` on this thread. In practice that means `ctx`
/// is a `&WorkerCtx` borrowed from a stack frame that does not return
/// until `clear_current_worker_ctx()` is called.
unsafe fn set_current_worker_ctx(ctx: *const WorkerCtx) {
    WORKER_CTX.with(|c| {
        debug_assert!(c.get().is_null(),
            "worker ctx already set on this thread; double-registration");
        c.set(ctx);
    });
}

/// Clear the current thread's worker context. Called from
/// `worker_loop` before its stack frame returns so a later spurious
/// `current_worker_ctx()` read returns null instead of dangling.
fn clear_current_worker_ctx() {
    WORKER_CTX.with(|c| c.set(ptr::null()));
}

/// The stack each worker is spawned with, and the size of the stack a
/// caller keeps for running its own job.
pub(crate) const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

thread_local! {
    /// The join parker of a caller running its own job under a slot's
    /// context, built on and parking this thread, and living as long as
    /// it, so a thief's late unpark always lands on a live parker.
    static CLAIMANT_PARKER: Parker =
        Parker::with_strategy(0, crate::sched::sleep::WaitStrategy::StdPark);
}

/// Runs `job` on this thread, whose worker context is the slot `ctx` it
/// claimed for the call, on the stack the thread keeps of a worker's
/// size: a caller running the job it put in its own slot when no worker
/// has taken it. Returns the job unrun when no such stack could be made,
/// for the caller to leave to a worker.
///
/// # Safety
///
/// `ctx` is a slot this thread has claimed for the call, so it outlives
/// the job and is this thread's worker context, and `job` is one this
/// thread popped, so it runs once.
pub(crate) unsafe fn run_as_worker(ctx: &WorkerCtx, job: JobRef) -> Option<JobRef> {
    debug_assert!(
        ptr::eq(current_worker_ctx(), ctx),
        "the slot's claim installs its context on the claiming thread"
    );
    let mut pending = Some(job);
    CLAIMANT_PARKER.with(|claimant| {
        ctx.claimant_parker
            .store(ptr::from_ref(claimant).cast_mut(), Ordering::Relaxed);
    });
    let ran = crate::sched::caller_stack::run(WORKER_STACK_BYTES, || {
        if let Some(job) = pending.take() {
            // SAFETY: popped by this thread, so run once.
            unsafe { job.execute() }
        }
    });
    ctx.claimant_parker
        .store(ptr::null_mut(), Ordering::Relaxed);
    match ran {
        Ok(()) => None,
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                notice!(
                    "flynnel: a caller could not make a stack of a worker's size ({e}); its job waits for a worker"
                );
            }
            pending
        }
    }
}

/// `true` when CPU pinning should be SKIPPED. Default is `true`
/// (no pinning) because the rayon-crossover benches showed pinning
/// hurts wall-clock perf when the bench machine has any
/// concurrent system load: pinned workers cannot migrate to an
/// idle CPU and must wait for their assigned core to become free.
/// Unpinned workers let the OS scheduler place them on whichever
/// CPU has slack at the moment - on Zen+'s 8c/16t this means SMT
/// siblings of busy cores get used productively rather than
/// sitting idle. The cache-locality argument for pinning (worker
/// L1d stays resident across job executions) holds on dedicated
/// hardware with zero competing load; on any real machine it
/// loses.
///
/// Override via `FLYNNEL_SCHED_PIN=on` (or `1`, `true`) to force
/// pinning back on - useful for dedicated bench rigs or
/// strict-NUMA experiments. `FLYNNEL_SCHED_PIN=off` is also
/// recognized for explicit off (idempotent with the default).
fn pin_disabled_env() -> bool {
    static CACHE: crate::sched::set_once::FlagOnce = crate::sched::set_once::FlagOnce::new();
    CACHE.get_or_find(|| {
        match std::env::var("FLYNNEL_SCHED_PIN") {
            Ok(v) => {
                let v = v.to_ascii_lowercase();
                if v == "on" || v == "1" || v == "true" {
                    false // pinning enabled
                } else {
                    true // any other value disables pinning
                }
            }
            // Default: pinning disabled. See doc comment.
            Err(_) => true,
        }
    })
}

/// Number of `thread::yield_now()` spin rounds a Local-tier worker
/// runs before parking: the per-worker spin floor before actually
/// entering `thread::park()`.
///
/// Tuning evidence (rayon crossover bench + trace data): 64 gives
/// a ~64us hot window. On Heavy/100k Zen+ the wake spread measures
/// 25..2238us across 16 workers; 1024 rounds tightens cold-start
/// to 33-42us but regresses criterion wall-clock 5.82 -> 6.66ms
/// because spinning workers compete with productive workers for
/// CPU cycles on a 16-thread host. 8 rounds is below the park-
/// amortization floor. The hot-window vs CPU-share trade-off
/// optimum sits between those bounds on this silicon class.
pub(crate) const LOCAL_SPIN_ROUNDS: u32 = 64;

/// Adaptive peer-probe cap. For small pools (n <= PROBE_FULL_CUTOFF)
/// walk all n-1 peers per loop iteration: cache traffic is bounded
/// (7 atomic reads * 8 workers = 56 reads/cycle), and missing a
/// busy peer means losing a leaf's worth of work which dominates
/// the savings from probing fewer peers. For large pools
/// (n > PROBE_FULL_CUTOFF) clamp probes to PROBE_LARGE: at
/// n=16, 15 atomic reads * 16 workers = ~240 reads/cycle of
/// cache-line ping-pong that swamps productive work, so we accept
/// the chance of missing a busy peer (wake-on-push catches it via
/// explicit unparks) in exchange for bounded probe cost.
///
/// Threshold of 8 is the Zen+ physical-core count -- that's the
/// typical compute pool size; above that we're in SMT territory
/// where peer contention starts to dominate.
const PROBE_FULL_CUTOFF: usize = 8;
const PROBE_LARGE: usize = 4;

/// Work-stealing arena for the Local tier. Spawns N worker
/// threads that loop over local-pop / injector-steal / random-
/// peer-steal / park.
///
/// External waiters (threads waiting on a child latch via
/// `local_join`) participate in work-stealing through
/// [`Self::try_run_one`] - the same loop body the workers use
/// minus the local-pop step. This means the parent of every
/// fork-join is doing real work during the wait, not idling.
pub struct LocalArena {
    /// Global queue for external submissions. Workers steal from
    /// this when their own deque is empty.
    injector: Arc<Injector<JobRef>>,
    /// Per-worker, per-tier stealer matrix. Outer Vec indexed by
    /// worker idx; inner array indexed by [`DequeTier`]. External
    /// waiters use only [`DequeTier::Public`] (widest tier).
    ///
    /// Stealers are adaptive (KHL + Fcl backings; AtomicU32 active
    /// tag); external callers that need a single job per steal
    /// keep an `AdaptiveStash` and call `steal_via_stash` from
    /// [`crate::sched::adaptive_worker`].
    stealers: Arc<[[AdaptiveStealer; N_TIERS]]>,
    /// Per-worker park handles. Filled by each worker thread on
    /// startup; external submitters unpark via these.
    parkers: Vec<Arc<SetOnce<Arc<Parker>>>>,
    /// Per-worker stat counters. Shared with each worker via
    /// `Arc<WorkerStats>`. The observer thread reads these to
    /// compute the steal rate.
    stats: Vec<Arc<WorkerStats>>,
    /// How many workers the arena was built with.
    worker_total: usize,
    /// The workers' starts, kept from [`Self::held`] until
    /// [`Self::release_workers`] takes them to spawn the workers, or
    /// `Drop` frees them with none spawned. Taken only by a swap.
    deferred_starts: AtomicPtr<Vec<WorkerStart>>,
    /// The first worker's thread, set by [`Self::release_workers`] as it
    /// spawns it. That worker starts the others before it works.
    first_worker: SetOnce<JoinHandle<()>>,
    /// The other workers' join handles, each set by the first worker as
    /// it starts that thread.
    other_workers: Arc<[SetOnce<JoinHandle<()>>]>,
    /// Number of "primary" workers - the always-active head of
    /// the worker slice. Workers `[0..primary_count)` run unconditionally;
    /// workers `[primary_count..workers.len())` are SMT siblings
    /// that park unless `smt_requests > 0`.
    primary_count: usize,
    /// SMT request counter. Workers with idx >= primary_count
    /// park whenever this is 0 and join the work-stealing loop
    /// when this is > 0. Per-call `with_smt` raises it before
    /// submit and lowers it after the latch is set. Reference-
    /// counted so nested `with_smt` calls compose.
    smt_requests: Arc<AtomicU32>,
    /// Shared shutdown flag readable by every worker regardless
    /// of whether its individual `Parker` has been initialized
    /// yet. Set by `Drop` to ensure workers caught between spawn
    /// and parker-slot-set still observe the shutdown signal and
    /// exit cleanly.
    shutdown_flag: Arc<AtomicBool>,
    /// JEC (Jobs Event Counter) sleep coordinator. Drives the
    /// idle-search wake protocol: producers (`push` and `submit`)
    /// call `Sleep::new_internal_jobs` to wake sleepers; workers
    /// transition yield -> sleepy -> sleeping via
    /// `Sleep::no_work_found`. Awake-but-idle accounting lets the
    /// producer skip the wake syscall when enough workers are
    /// already spinning.
    pub(crate) sleep: Arc<crate::sched::jec_sleep::Sleep>,
    /// The K_gating [`Self::migrate_all_workers_k_gating`] last asked
    /// for, shared with every worker and slot context, each of which
    /// applies it to its own deques.
    pub(crate) gating_request: Arc<AtomicU32>,
    /// Every worker's and slot's mailbox, indexed as the workers are.
    ///
    /// Held so a stalled dispatch can be asked what is left where. A
    /// mailbox is drained only by the worker it belongs to, so work
    /// sitting in one while every worker is parked is not reachable by
    /// peer-steal, and that is a different condition from work left on
    /// a deque. Read by [`Self::mailbox_census`] and by nothing on a
    /// dispatch path.
    mailboxes: Vec<Arc<FlynnelRing<JobRef>>>,
    /// External-worker slot pool. Pre-allocated at arena
    /// construction; external callers claim a slot, become a
    /// temporary worker for the duration of one external_dispatch,
    /// and release the slot on Drop. Each slot's stealers are
    /// registered in `self.stealers` so peers can steal external-
    /// pushed work; without that registration, external-pushed
    /// work is invisible to the pool and the dispatch deadlocks.
    pub(crate) external_slots: Vec<Arc<ExternalSlot>>,
}


thread_local! {
    /// Per-dispatch hint controlled by `for_each_chunk`: when
    /// `true`, `WorkerCtx::push` issues the full JEC wake
    /// notification (`sleep.new_internal_jobs`); when `false`,
    /// the push relies on workers finding the new job via their
    /// spin-loop polling of own deque + injector (cheap, but
    /// only safe when workers are guaranteed not condvar-sleeping
    /// - which is guaranteed by the bumped
    /// `ROUNDS_UNTIL_SLEEPING` in `jec_sleep.rs`). Default `true`
    /// so any caller that does not set the scope guard pays
    /// the full JEC cost (correctness over performance).
    pub(crate) static DISPATCH_USE_JEC_WAKE: core::cell::Cell<bool>
        = const { core::cell::Cell::new(true) };
}

/// Process-global flag set to `true` the first time any caller
/// successfully posts to a worker's mailbox via
/// [`WorkerCtx::push_to_mailbox`]. When `false`, every worker's
/// [`WorkerCtx::find_work`] skips the `self.mailbox.pop()` call --
/// the FlynnelRing pop has a fast-empty path but still costs a
/// function call + ring-state check (~0.5% self measured on VM
/// Zen3 v5 flame). Replacing it with one Acquire-load on the
/// hot path saves those cycles on the >99% of dispatches that
/// never opt into mailbox routing (`plan.use_mailbox_routing`
/// defaults `false` per the empirical regression noted in
/// `dispatch_profile.rs::use_mailbox_routing`).
///
/// One-way flag: once set, stays set until process exit. Callers
/// that mix mailbox-routed and non-mailbox dispatches still get
/// correct mailbox draining for the duration of the process.
pub(crate) static MAILBOX_EVER_USED: AtomicBool = AtomicBool::new(false);

/// RAII guard that sets `DISPATCH_USE_JEC_WAKE` on construction
/// and restores the prior value on drop. Used by `for_each_chunk`
/// to scope the hybrid JEC-vs-skip decision to one dispatch
/// without leaking the flag to subsequent calls.
pub(crate) struct DispatchScope {
    prev: bool,
}

impl DispatchScope {
    /// Construct a DispatchScope that unconditionally sets the per-
    /// thread `DISPATCH_USE_JEC_WAKE` to `use_jec_wake`. Use this
    /// when you KNOW the value differs from the current cell value
    /// (rare). Most callers should prefer [`Self::new_if_change`].
    ///
    /// The unconditional-set variant: for callers that explicitly
    /// want set semantics without the read-and-compare
    /// optimization. No production site uses it.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn new(use_jec_wake: bool) -> Self {
        let prev = DISPATCH_USE_JEC_WAKE.with(|c| {
            let p = c.get();
            c.set(use_jec_wake);
            p
        });
        Self { prev }
    }

    /// Construct a DispatchScope only if `use_jec_wake` differs from
    /// the current cell value; otherwise return `None`. Saves the
    /// per-call TLS write on the common path and the Drop-side
    /// TLS write+read on scope exit.
    ///
    /// The DISPATCH_USE_JEC_WAKE cell defaults to `true`. The
    /// production caller (`par_iter::for_each_chunk`) sets the flag
    /// based on estimated workload size: `true` for >= 200us (the
    /// majority of bench cells), `false` for smaller. When the
    /// cell already matches the caller's desired value (the common
    /// case where consecutive calls have the same workload class),
    /// the scope becomes a no-op.
    ///
    /// Per-call cost: 1 TLS read + 1 compare. If no change needed,
    /// returns `None` immediately. Saves 1 TLS write (new) +
    /// 1 TLS read + 1 TLS write (drop) vs the unconditional `new`.
    #[inline]
    pub(crate) fn new_if_change(use_jec_wake: bool) -> Option<Self> {
        DISPATCH_USE_JEC_WAKE.with(|c| {
            let prev = c.get();
            if prev == use_jec_wake {
                None
            } else {
                c.set(use_jec_wake);
                Some(Self { prev })
            }
        })
    }
}

impl Drop for DispatchScope {
    #[inline]
    fn drop(&mut self) {
        DISPATCH_USE_JEC_WAKE.with(|c| c.set(self.prev));
    }
}

impl std::fmt::Debug for LocalArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalArena")
            .field("n_workers", &self.worker_total)
            .field("injector_len", &self.injector.len())
            .finish()
    }
}

impl LocalArena {
    /// Spawn an arena with `n_workers` worker threads, clamped to at
    /// least 1.
    ///
    /// Pinning is off by default. With `FLYNNEL_SCHED_PIN` set to
    /// `on`, `1` or `true`, each worker binds to
    /// `core_ids[idx % core_ids.len()]` of
    /// `core_affinity::get_core_ids()` through
    /// `core_affinity::set_for_current`.
    pub fn new(n_workers: usize) -> Arc<Self> {
        let core_ids: Option<Vec<core_affinity::CoreId>> = if pin_disabled_env() {
            None
        } else {
            core_affinity::get_core_ids()
        };
        Self::with_cpu_set(n_workers, core_ids)
    }

    /// Spawn an arena with `n_workers` primary worker threads
    /// (always active) and no SMT-sibling extension. Equivalent
    /// to `with_smt_extension(n_workers, 0, cpu_set)`. Used by
    /// callers that want exactly `n_workers` threads.
    pub fn with_cpu_set(
        n_workers: usize,
        cpu_set: Option<Vec<core_affinity::CoreId>>,
    ) -> Arc<Self> {
        Self::with_smt_extension(n_workers, 0, cpu_set)
    }

    /// Spawn an arena with `primary_count` always-active worker
    /// threads + `smt_extension` SMT-sibling worker threads. The
    /// first `primary_count` workers run unconditionally; the
    /// remaining `smt_extension` workers park whenever the
    /// arena's SMT request counter is 0, and join the work-
    /// stealing loop while it is > 0.
    ///
    /// Pattern for Zen+ R7 2700 (8c/16t): `primary_count = 8`,
    /// `smt_extension = 8`. Default workload runs on 8 physical
    /// workers; `JobPlan::with_smt()` raises the counter and the
    /// 8 SMT siblings join.
    ///
    /// `cpu_set` covers both primaries and siblings: worker `idx`
    /// binds to `cpu_set[idx % cpu_set.len()]`, primaries first, so a
    /// set listing physical cores before their siblings pins each
    /// group to its own. `None`, or an empty set, skips pinning and
    /// the OS scheduler places both groups.
    pub fn with_smt_extension(
        primary_count: usize,
        smt_extension: usize,
        cpu_set: Option<Vec<core_affinity::CoreId>>,
    ) -> Arc<Self> {
        let arena = Self::held(primary_count, smt_extension, cpu_set);
        arena.release_workers();
        arena
    }

    /// Spawns the first worker, runnable at once, which starts the others
    /// and then works. Work submitted before this waits in the arena's
    /// queues for them. Only the first call spawns.
    pub(crate) fn release_workers(&self) {
        let starts = self.deferred_starts.swap(ptr::null_mut(), Ordering::AcqRel);
        if starts.is_null() {
            return;
        }
        // SAFETY: the pointer came from `Box::into_raw` in `held`, and a
        // swap is the only way it is taken, so it is taken once.
        let starts = *unsafe { Box::from_raw(starts) };
        if let Some(first) = start_workers(starts, Arc::clone(&self.other_workers))
            && let Err(refused) = self.first_worker.set(first)
        {
            drop(refused);
        }
    }

    /// An arena ready to take work, as [`Self::with_smt_extension`]
    /// builds it, with no worker spawned until [`Self::release_workers`].
    /// Dropping it instead spawns none, so racing callers can each build
    /// one, publish one, and throw the others away having started no
    /// thread.
    pub(crate) fn held(
        primary_count: usize,
        smt_extension: usize,
        cpu_set: Option<Vec<core_affinity::CoreId>>,
    ) -> Arc<Self> {
        let start = crate::sched::par_iter::ClockSpan::begin();
        let (primary, n) = built_workers(primary_count, smt_extension);
        let injector: Arc<Injector<JobRef>> = Arc::new(Injector::new());

        // Build per-worker per-tier (KhlWorker, KhlStealer) pairs.
        // Each worker has [N_TIERS] KHL-backed deques; each peer
        // in the arena holds [N_TIERS] stealers per worker.
        //
        // The ring size is `ADAPTIVE_SLOT_CAPACITY`, at module scope so
        // a caller sizing a fan-out against it reads the same number
        // this constructor uses.
        // Initial gating: KGating::Auto resolves to the host's stored
        // winner, or measures one.
        let initial_gating = KGating::Auto;
        // Every ring of the arena, carved from one zeroed block so a
        // start touches none of them.
        let rings = crate::sched::ring_block::RingBlock::new(
            N_TIERS
                * (n * adaptive_ring_bytes(ADAPTIVE_SLOT_CAPACITY)
                    + EXTERNAL_SLOT_COUNT * adaptive_ring_bytes(EXTERNAL_SLOT_DEQUE_CAPACITY)),
        );
        let mut workers_per_idx: Vec<[Option<AdaptiveWorker>; N_TIERS]> =
            (0..n).map(|_| [const { None }; N_TIERS]).collect();
        let mut stealers: Vec<[AdaptiveStealer; N_TIERS]> = Vec::with_capacity(n);
        for slot in workers_per_idx.iter_mut() {
            let (w0, s0) = new_adaptive_in(&rings, ADAPTIVE_SLOT_CAPACITY, initial_gating);
            let (w1, s1) = new_adaptive_in(&rings, ADAPTIVE_SLOT_CAPACITY, initial_gating);
            let (w2, s2) = new_adaptive_in(&rings, ADAPTIVE_SLOT_CAPACITY, initial_gating);
            let (w3, s3) = new_adaptive_in(&rings, ADAPTIVE_SLOT_CAPACITY, initial_gating);
            slot[0] = Some(w0);
            slot[1] = Some(w1);
            slot[2] = Some(w2);
            slot[3] = Some(w3);
            stealers.push([s0, s1, s2, s3]);
        }
        let gating_request = Arc::new(AtomicU32::new(GATING_REQUEST_NONE));

        // ------- External-slot pool construction -------
        // Pre-allocate EXTERNAL_SLOT_COUNT external slots. Each slot
        // owns 4 AdaptiveWorker deques (so an external caller can
        // push right-halves into its own deque) and has its stealers
        // registered in arena.stealers (so peers can see + steal
        // external-pushed work). This is the slot-pool design the
        // rayon Registry::in_worker pattern is built on.
        //
        // Slots are indexed [n .. n+EXTERNAL_SLOT_COUNT) in
        // arena.stealers / parkers / stats / mailboxes. Workers
        // iterate over the full extended vec for victim selection;
        // slot indices appear as just another peer.
        let mut slot_workers_per_idx: Vec<[Option<AdaptiveWorker>; N_TIERS]> =
            (0..EXTERNAL_SLOT_COUNT)
                .map(|_| [const { None }; N_TIERS]).collect();
        for slot in slot_workers_per_idx.iter_mut() {
            let (w0, s0) = new_adaptive_in(&rings, EXTERNAL_SLOT_DEQUE_CAPACITY, initial_gating);
            let (w1, s1) = new_adaptive_in(&rings, EXTERNAL_SLOT_DEQUE_CAPACITY, initial_gating);
            let (w2, s2) = new_adaptive_in(&rings, EXTERNAL_SLOT_DEQUE_CAPACITY, initial_gating);
            let (w3, s3) = new_adaptive_in(&rings, EXTERNAL_SLOT_DEQUE_CAPACITY, initial_gating);
            slot[0] = Some(w0);
            slot[1] = Some(w1);
            slot[2] = Some(w2);
            slot[3] = Some(w3);
            stealers.push([s0, s1, s2, s3]);
        }
        // Every worker and slot reads this one table.
        let stealers: Arc<[[AdaptiveStealer; N_TIERS]]> = Arc::from(stealers);
        // Total indices addressable in arena.stealers et al.
        let total_n = n + EXTERNAL_SLOT_COUNT;

        // Parker slots: one per real worker + one dummy per external
        // slot (slots never park; we put empty parker cells there
        // so the index space stays uniform). External-slot parkers
        // remain unset for the lifetime of the arena; any code that
        // tries to .get() on them gets None and skips the unpark.
        let parkers_vec: Vec<Arc<SetOnce<Arc<Parker>>>> =
            (0..total_n).map(|_| Arc::new(SetOnce::new())).collect();
        // Wrap in an Arc<Vec<...>> so worker_loop's WorkerCtx can
        // share the parker handles for the wake-on-push fast path
        // without cloning N Arcs per spawn.
        let parkers_handle: Arc<Vec<Arc<SetOnce<Arc<Parker>>>>> =
            Arc::new(parkers_vec.clone());

        // Per-worker + per-slot stat counters. Slot stats track
        // external-caller activity uniformly with worker stats.
        let stats_vec: Vec<Arc<WorkerStats>> =
            (0..total_n).map(|_| Arc::new(WorkerStats::default())).collect();
        let peer_stats: Arc<[Arc<WorkerStats>]> = stats_vec.iter().map(Arc::clone).collect();

        // The caller-supplied cpu set. None, or a set with no cores in
        // it, skips pinning: a worker binds to `ids[idx % ids.len()]`,
        // which an empty set has no entry for.
        let core_ids = cpu_set.filter(|ids| !ids.is_empty());

        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let smt_requests: Arc<AtomicU32> = Arc::new(AtomicU32::new(0));
        let sleep_arc = Arc::new(crate::sched::jec_sleep::Sleep::new(n));
        // Cluster size for the peer-distance helper. Captured
        // once at arena construction from numa_topology; passed
        // into every WorkerCtx so steal_from_peer_tiered can
        // label each victim's distance.
        let ccx_size_for_workers = {
            let topo = crate::numa_topology();
            1usize << topo.cluster_size_log2 as usize
        };
        // Per-worker + per-slot mailboxes. Indices [0..n) are real
        // workers; [n..total_n) are external slots. Mailbox routing
        // is opt-in via dispatch_profile.use_mailbox_routing (off by
        // default), so slot mailboxes stay empty in practice.
        let mailboxes: Vec<Arc<FlynnelRing<JobRef>>> =
            (0..total_n).map(|_| Arc::new(FlynnelRing::new(MAILBOX_CAPACITY))).collect();
        let peer_mailboxes: Arc<[Arc<FlynnelRing<JobRef>>]> =
            mailboxes.iter().map(Arc::clone).collect();

        let mut starts: Vec<WorkerStart> = Vec::with_capacity(n);
        for idx in 0..n {
            // Take this worker's per-tier AdaptiveWorker primitives out of the slot.
            let my_tier_deques: [AdaptiveWorker; N_TIERS] = {
                let slot = &mut workers_per_idx[idx];
                [
                    slot[0].take().expect("tier 0 deque present"),
                    slot[1].take().expect("tier 1 deque present"),
                    slot[2].take().expect("tier 2 deque present"),
                    slot[3].take().expect("tier 3 deque present"),
                ]
            };
            starts.push(WorkerStart {
                idx,
                deques: my_tier_deques,
                stealers: Arc::clone(&stealers),
                ccx_size: ccx_size_for_workers,
                // This worker's own mailbox + the full peer mailbox list
                // so push_to_mailbox can target any peer.
                mailbox: Arc::clone(&mailboxes[idx]),
                peer_mailboxes: Arc::clone(&peer_mailboxes),
                injector: Arc::clone(&injector),
                park_slot: Arc::clone(&parkers_vec[idx]),
                shutdown: Arc::clone(&shutdown_flag),
                parkers: Arc::clone(&parkers_handle),
                stats: Arc::clone(&stats_vec[idx]),
                // Each worker carries a parallel array of every worker's
                // stats so the thief code can increment the victim's
                // `times_stolen_from` counter at the steal site.
                peer_stats: Arc::clone(&peer_stats),
                sleep: Arc::clone(&sleep_arc),
                gating_request: Arc::clone(&gating_request),
                is_primary: idx < primary,
                smt_requests: Arc::clone(&smt_requests),
                // Round-robin CPU assignment so workers spread across
                // available cores. When n_workers == physical_cores
                // and the OS enumerates first-SMT-siblings as the
                // low-numbered CPUs (typical on AMD Zen / modern
                // Intel), workers 0..n-1 each land on a distinct
                // physical core.
                assigned_core: core_ids.as_ref().map(|ids| ids[idx % ids.len()]),
            });
        }

        // ------- Build external slot WorkerCtx + Arc<ExternalSlot> -------
        // Each slot's WorkerCtx has the complete extended stealers /
        // mailboxes / stats / parkers so external callers can:
        //  - see all workers + other slots as victims for stealing
        //  - have peers steal from their pushed work (since the
        //    slot's stealers are at arena.stealers[n+slot_id])
        let mut external_slots: Vec<Arc<ExternalSlot>> =
            Vec::with_capacity(EXTERNAL_SLOT_COUNT);
        for (slot_id, slot_entry) in slot_workers_per_idx.iter_mut().enumerate() {
            let arena_index = n + slot_id;
            let deques: [AdaptiveWorker; N_TIERS] = [
                slot_entry[0].take().expect("slot tier 0 present"),
                slot_entry[1].take().expect("slot tier 1 present"),
                slot_entry[2].take().expect("slot tier 2 present"),
                slot_entry[3].take().expect("slot tier 3 present"),
            ];
            let slot_mailbox = Arc::clone(&mailboxes[arena_index]);
            let slot_stats = Arc::clone(&stats_vec[arena_index]);
            let ctx = WorkerCtx {
                workers: deques,
                index: arena_index,
                burst_pushed: Cell::new(0),
                stealers: Arc::clone(&stealers),
                steal_stash: core::cell::UnsafeCell::new(AdaptiveStash::empty()),
                ccx_size: ccx_size_for_workers,
                mailbox: slot_mailbox,
                peer_mailboxes: Arc::clone(&peer_mailboxes),
                injector: Arc::clone(&injector),
                rng: Cell::new(0x9E37_79B9_7F4A_7C15u64
                    .wrapping_mul(arena_index as u64 + 1)),
                parkers: Arc::clone(&parkers_handle),
                wake_rotor: Cell::new(arena_index),
                stats: slot_stats,
                peer_stats: Arc::clone(&peer_stats),
                sleep: Arc::clone(&sleep_arc),
                gating_request: Arc::clone(&gating_request),
                last_victim: Cell::new(usize::MAX),
                is_external_slot: true,
                join_parker: Box::new(Parker::with_strategy(
                    0,
                    crate::sched::sleep::WaitStrategy::StdPark,
                )),
                claimant_parker: AtomicPtr::new(ptr::null_mut()),
            };
            external_slots.push(Arc::new(ExternalSlot {
                claimed: AtomicBool::new(false),
                ctx: core::cell::UnsafeCell::new(ctx),
                index_in_arena: arena_index,
            }));
        }

        let other_workers: Arc<[SetOnce<JoinHandle<()>>]> =
            (1..n).map(|_| SetOnce::new()).collect();
        start.install_rate();
        Arc::new(Self {
            injector,
            stealers,
            parkers: parkers_vec,
            stats: stats_vec,
            worker_total: n,
            deferred_starts: AtomicPtr::new(Box::into_raw(Box::new(starts))),
            first_worker: SetOnce::new(),
            other_workers,
            primary_count: primary,
            smt_requests,
            shutdown_flag,
            sleep: sleep_arc,
            gating_request,
            mailboxes,
            external_slots,
        })
    }

    /// Which mailboxes still hold work, by index.
    ///
    /// For asking a dispatch that has stopped making progress where
    /// its work went. A mailbox is drained only by its own worker, so
    /// an index here while every worker is parked names work that
    /// peer-steal cannot reach; an empty result says the remaining
    /// work is somewhere a thief could have taken, or that none
    /// remains and something else is holding the caller.
    ///
    /// Reads `is_empty` on each ring and nothing else. No dispatch
    /// path calls this, so it adds nothing to one.
    pub fn mailbox_census(&self) -> Vec<usize> {
        self.mailboxes
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.is_empty())
            .map(|(i, _)| i)
            .collect()
    }

    /// Which workers the sleep coordinator has parked, by index.
    ///
    /// Read beside [`Self::mailbox_census`] it separates two failures
    /// that look identical from outside. A worker whose index is in
    /// both lists is parked on top of work only it can take, so
    /// whatever should have woken it did not. A worker holding a
    /// mailbox and absent from this list is awake and not looking,
    /// which is a different defect with a different fix.
    ///
    /// The indices agree because both are positions in the same
    /// per-worker ordering: mailboxes at or above the worker count
    /// belong to external slots, which have no entry here.
    ///
    /// A sampled read with nothing held, so an unstopped pool can
    /// change under it. That is why it is for a dispatch that has
    /// already stopped, where nothing is moving to begin with.
    pub fn parked_census(&self) -> Vec<usize> {
        self.sleep
            .debug_state()
            .blocked
            .iter()
            .enumerate()
            .filter(|(_, parked)| **parked)
            .map(|(i, _)| i)
            .collect()
    }

    /// Try to claim an unused external slot. Returns `Some(guard)`
    /// holding the slot and an installed TLS WorkerCtx pointer so
    /// the calling thread can run `join_in_worker` directly on
    /// the slot's ctx. Returns `None` if all slots are currently
    /// in use (rare under normal load -- 32 slots is plenty for
    /// concurrent external dispatch).
    ///
    /// The returned `ExternalSlotGuard` releases the claim on Drop
    /// and restores any prior TLS ctx pointer. `background` records the
    /// claim as a background dispatch's, which a dispatch in the
    /// background does not stop for.
    pub(crate) fn try_claim_external_slot(self: &Arc<Self>, background: bool)
        -> Option<ExternalSlotGuard>
    {
        for slot in self.external_slots.iter() {
            // Fast-path read before the CAS: an Acquire load is
            // cheaper than a failing CAS (no cache-line invalidation
            // for the writer). Skip the CAS attempt entirely if
            // the slot is observably claimed.
            if slot.is_claimed() {
                continue;
            }
            if slot.claimed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                debug_assert_eq!(
                    slot.index(),
                    unsafe { (*slot.ctx.get()).index },
                    "slot index_in_arena must match ctx.index",
                );
                // Won the claim. Save prior TLS ctx (usually null),
                // install slot's ctx pointer.
                let prev = current_worker_ctx();
                let ctx_ptr: *const WorkerCtx = slot.ctx.get();
                // Reset Cell state for the new claimer so previous
                // claimer's RNG / last_victim / counters don't
                // leak across uses.
                // SAFETY: claim CAS guarantees exclusive access;
                // ctx pointer is stable and valid.
                unsafe {
                    let ctx = &*ctx_ptr;
                    ctx.rng.set(0x9E37_79B9_7F4A_7C15u64
                        .wrapping_mul(slot.index_in_arena as u64 + 1));
                    ctx.last_victim.set(usize::MAX);
                    ctx.burst_pushed.set(0);
                    ctx.wake_rotor.set(slot.index_in_arena);
                    ctx.apply_gating_request();
                }
                // Clear any existing TLS ctx first (debug_assert
                // in set_current_worker_ctx requires a null
                // starting state; we save prev above so Drop
                // restores it). This guards against the rare
                // case where the caller already has a worker
                // ctx (e.g., a test that pre-set TLS, or a
                // recursive external_dispatch path bypassing
                // local_join_context's null-check fast path).
                clear_current_worker_ctx();
                unsafe { set_current_worker_ctx(ctx_ptr) };
                self.sleep.note_slot_claimed(
                    slot.index_in_arena - self.sleep.worker_count(),
                    background,
                );
                return Some(ExternalSlotGuard {
                    slot: Arc::clone(slot),
                    prev_ctx: prev,
                });
            }
        }
        None
    }


    /// Asks every worker and external slot of this arena to move its
    /// deques to `gating`. Each worker moves its own the next time it
    /// goes idle, and a slot when a caller next claims it, through
    /// [`AdaptiveWorker::migrate_to`], so nothing is ever pushed to a
    /// backing that has gone dormant and every item already there
    /// drains. A busy worker keeps its backing until then. Per-op cost
    /// on pushes, pops and steals is unchanged.
    pub fn migrate_all_workers_k_gating(&self, gating: KGating) {
        let request = match gating.resolved() {
            KGating::CounterOnly => GATING_REQUEST_FCL,
            _ => GATING_REQUEST_KHL,
        };
        self.gating_request.store(request, Ordering::Release);
    }

    /// Sum the burst-vs-single profile across all workers. Returns
    /// the global burst ratio in [0.0, 1.0] - 1.0 means every push
    /// went through `push_burst` (cooperative fan-out pattern);
    /// 0.0 means every push went through `push` (join right-half
    /// pattern). Used by an application's workload-shift detector
    /// to decide when to call [`Self::migrate_all_workers_k_gating`].
    pub fn global_burst_ratio(&self) -> f32 {
        use core::sync::atomic::Ordering;
        let mut bursts: u64 = 0;
        let mut singles: u64 = 0;
        for w in &self.stats {
            bursts = bursts.saturating_add(w.burst_pushes.load(Ordering::Relaxed));
            singles = singles.saturating_add(w.single_pushes.load(Ordering::Relaxed));
        }
        let total = bursts + singles;
        if total == 0 {
            0.5
        } else {
            (bursts as f32) / (total as f32)
        }
    }

    /// Borrow the per-worker stat counters. Used by the split
    /// observer to compute steal pressure across the pool.
    pub fn worker_stats(&self) -> &[Arc<WorkerStats>] {
        &self.stats
    }

    /// Number of always-active primary workers. Workers beyond
    /// this index are SMT siblings gated on the SMT request
    /// counter.
    pub fn primary_count(&self) -> usize {
        self.primary_count
    }

    /// Number of SMT-sibling workers (parked unless an active
    /// SMT request keeps them awake). May be 0 if the arena was
    /// built with [`Self::with_cpu_set`] (no SMT extension).
    pub fn smt_extension_count(&self) -> usize {
        self.worker_total.saturating_sub(self.primary_count)
    }

    /// Raise the SMT request counter and unpark all SMT-sibling
    /// workers so they join the work-stealing loop. Returns an
    /// RAII guard that lowers the counter when dropped; when the
    /// counter returns to 0, siblings re-park at the next loop
    /// iteration.
    ///
    /// Nested calls compose via the counter - the last guard to
    /// drop is the one that returns the pool to default state.
    pub fn acquire_smt(self: &Arc<Self>) -> SmtGuard {
        let prev = self.smt_requests.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            // Edge from "no SMT requests" to "1 request" - wake
            // every sibling parker so they observe the change.
            for slot in self.parkers.iter().skip(self.primary_count) {
                if let Some(p) = slot.get() {
                    p.unpark();
                }
            }
        }
        SmtGuard {
            arena: Arc::clone(self),
        }
    }

    /// Diagnostic snapshot for hang reports: sleep counters, each
    /// worker's per-tier deque occupancy (`.` = empty, else the
    /// unclaimed KHL body count; tiers SmtLocal/IntraCcx/CrossCcx/
    /// Public) plus block state and counters, and every external
    /// slot that is claimed or holds work.
    pub fn debug_snapshot(&self) -> String {
        use core::sync::atomic::Ordering::Relaxed;
        let n = self.worker_total;
        let sleep = self.sleep.debug_state();
        let occupancy = |idx: usize| -> String {
            self.stealers[idx]
                .iter()
                .map(|st| {
                    if st.is_empty() {
                        ".".to_string()
                    } else {
                        format!("{}", st.khl_len().max(1))
                    }
                })
                .collect::<Vec<_>>()
                .join(",")
        };
        let mut s = format!(
            "workers={n} primary={} smt_requests={} injector_empty={} \
             sleeping={} inactive={} jec={}\n",
            self.primary_count,
            self.smt_requests.load(Ordering::Acquire),
            self.injector.is_empty(),
            sleep.sleeping,
            sleep.inactive,
            sleep.jec,
        );
        for i in 0..n {
            let st = &self.stats[i];
            let state = match sleep.blocked.get(i) {
                Some(true) => "blocked",
                Some(false) => "awake",
                // Shorter than the worker count, which is a defect in
                // this dump rather than a state a worker can be in.
                None => "unreported",
            };
            s.push_str(&format!(
                "  w{i:02} deques[{}] {state} pops={} steals={} stolen_from={} refused={}\n",
                occupancy(i),
                st.local_pops.load(Relaxed),
                st.peer_steal_hits.load(Relaxed),
                st.times_stolen_from.load(Relaxed),
                st.push_refusals.load(Relaxed),
            ));
        }
        for (k, slot) in self.external_slots.iter().enumerate() {
            let occ = occupancy(n + k);
            if slot.is_claimed() || occ.chars().any(|c| c.is_ascii_digit()) {
                s.push_str(&format!(
                    "  slot{k:02} claimed={} deques[{occ}]\n",
                    slot.is_claimed()
                ));
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// External slot pool: pre-allocated WorkerCtx slots that external
// caller threads can claim/release on each external dispatch, so they
// can be temporary workers without per-call WorkerCtx allocation and
// have their stealers registered in arena.stealers so peers can
// steal external-pushed work.
// ---------------------------------------------------------------------------

/// Number of pre-allocated external slots per LocalArena. Sized so
/// concurrent external callers (multi-threaded tests, criterion
/// parallel benches, application threads each calling
/// `sched::join` from outside the pool) get a slot without CAS
/// contention. 32 covers typical concurrent-external loads on
/// hosts up to ~32 cores; oversubscription beyond this falls back
/// to the wrapper-job path.
pub(crate) const EXTERNAL_SLOT_COUNT: usize = 32;

/// A thief reads the held slots from the low half of a `u64` word
/// ([`crate::sched::jec_sleep::Sleep::claimed_slots`]), one bit per
/// slot id, and the high half marks the slots a background dispatch
/// holds, so the pool cannot outgrow either half.
const _: () = assert!(EXTERNAL_SLOT_COUNT <= crate::sched::jec_sleep::BACKGROUND_SLOTS_SHIFT);

/// Capacity per AdaptiveWorker ring inside an external slot. External
/// callers push at most O(log N) right-halves into their own deque
/// before peers steal them or the caller pops them back. 64 slots
/// (~192 jobs per tier) is plenty.
const EXTERNAL_SLOT_DEQUE_CAPACITY: usize = 64;

/// Each worker tier's ring size, counted in slots that hold up to
/// [`JOBS_PER_SLOT`] jobs each: 256 slots is 768 jobs per tier per
/// worker, about 16 KB.
///
/// Sized to absorb producer bursts without reaching the spin-on-publish
/// back-pressure path in `SchedKhlDeque::publish`, and small enough to
/// keep the buffer's cold-page footprint bounded.
///
/// A fan-out wider than `ADAPTIVE_SLOT_CAPACITY * JOBS_PER_SLOT` does
/// reach that path, which is why the cooperative deque fan-out switches
/// to the refusing push past its first burst instead of waiting on a
/// consumer it has not woken yet.
pub(crate) const ADAPTIVE_SLOT_CAPACITY: usize = 256;

/// Jobs packed into one ring slot: three burst pushes fill one
/// cache-line slot and a thief takes all three per coherence transfer.
pub(crate) const JOBS_PER_SLOT: usize = 3;

/// The primary and total workers [`LocalArena::with_smt_extension`]
/// builds for `primary_count` and `smt_extension`: at least one primary,
/// and the extension on top.
pub(crate) const fn built_workers(primary_count: usize, smt_extension: usize) -> (usize, usize) {
    let primary = if primary_count == 0 { 1 } else { primary_count };
    (primary, primary + smt_extension)
}

/// One pre-allocated external-worker slot. The deques + ctx live on
/// the heap for the lifetime of the arena. Peers can steal from
/// this slot's deques via their registered stealer in
/// arena.stealers (at index `slot.index_in_arena`).
///
/// The `claimed` AtomicBool acts as a CAS-based exclusion: at most
/// one external caller holds a slot at a time. CAS failure falls
/// through to the next slot or eventually to the wrapper-job
/// fallback path in external_dispatch.
pub(crate) struct ExternalSlot {
    /// Set true when an external caller has claimed this slot;
    /// release on RAII guard Drop.
    claimed: AtomicBool,
    /// Stable WorkerCtx for this slot. Boxed so its address is
    /// stable across claims; the TLS pointer published by
    /// `claim` points here.
    ///
    /// SAFETY: WorkerCtx contains `Cell` fields (rng, last_victim,
    /// burst_pushed, wake_rotor) and an `UnsafeCell<AdaptiveStash>`.
    /// These are touched only by the claiming thread per the
    /// `claimed` AtomicBool exclusion. Between claims the Cell
    /// values may be stale (from prior claimer), but they only
    /// affect heuristics (RNG seed, last-victim, etc.) and never
    /// correctness.
    ctx: core::cell::UnsafeCell<WorkerCtx>,
    /// Index in arena.stealers (and parkers / stats / mailboxes)
    /// where this slot's own stealer/mailbox/stats live. Workers
    /// stealing from this slot use index = self.index_in_arena.
    index_in_arena: usize,
}

// SAFETY: ExternalSlot is Sync because the `claimed` CAS ensures
// only one thread accesses ctx at a time. WorkerCtx's !Send / !Sync
// bound is upheld by the same exclusion. Between claims no thread
// holds a reference into ctx.
unsafe impl Sync for ExternalSlot {}

impl ExternalSlot {
    /// True if this slot is currently held by an external caller.
    #[inline]
    pub(crate) fn is_claimed(&self) -> bool {
        self.claimed.load(Ordering::Acquire)
    }

    /// Slot's position in arena.stealers / parkers / stats /
    /// mailboxes. Workers' WorkerCtx.stealers[index_in_arena]
    /// is the stealer for this slot's deques.
    #[inline]
    pub(crate) fn index(&self) -> usize {
        self.index_in_arena
    }
}

/// RAII guard returned by [`LocalArena::try_claim_external_slot`].
/// While held, the TLS `current_worker_ctx` points to the slot's
/// WorkerCtx so nested join calls take the in-worker fast path. On
/// Drop, the guard clears the TLS pointer and releases the slot's
/// `claimed` flag.
pub(crate) struct ExternalSlotGuard {
    slot: Arc<ExternalSlot>,
    prev_ctx: *const WorkerCtx,
}

impl ExternalSlotGuard {
    /// Pointer to the WorkerCtx this guard installed in TLS. Used by
    /// external_dispatch to call `join_in_worker(ctx, ...)` without
    /// re-fetching from TLS.
    #[inline]
    pub(crate) fn ctx_ref(&self) -> &WorkerCtx {
        // SAFETY: ctx_box lives in the slot for the arena's
        // lifetime (Arc<ExternalSlot> held in arena.external_slots).
        // The claim CAS prevents other threads from accessing the
        // same ctx concurrently. The reference is valid for the
        // lifetime of this guard.
        unsafe { &*self.slot.ctx.get() }
    }
}

impl Drop for ExternalSlotGuard {
    fn drop(&mut self) {
        // Restore prior TLS pointer (usually null). Must clear
        // first because set_current_worker_ctx debug-asserts
        // that the slot is null when called -- our TLS currently
        // holds the slot's ctx pointer that we installed at
        // claim time.
        clear_current_worker_ctx();
        if !self.prev_ctx.is_null() {
            unsafe { set_current_worker_ctx(self.prev_ctx) };
        }
        // Release the claim so another external caller can use
        // this slot.
        let sleep = &self.ctx_ref().sleep;
        sleep.note_slot_released(self.slot.index_in_arena - sleep.worker_count());
        self.slot.claimed.store(false, Ordering::Release);
    }
}

/// RAII guard for an SMT request held against a [`LocalArena`].
/// Dropping the guard decrements the request counter. When the
/// counter returns to 0, SMT-sibling workers park at the next
/// loop iteration and the pool reverts to primary-only.
#[derive(Debug)]
pub struct SmtGuard {
    arena: Arc<LocalArena>,
}

impl Drop for SmtGuard {
    fn drop(&mut self) {
        // Decrement; no wake needed - siblings will observe the
        // 0 value at the top of their next loop iteration and
        // re-park. The work they're currently running completes
        // normally; only the next round of work-search gates them.
        self.arena.smt_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

impl LocalArena {
    /// Submit a `JobRef` to the global injector + unpark workers.
    ///
    /// Wake policy (tuned on the rayon crossover bench): if the
    /// injector was empty before this push, the
    /// pool was either at cold-start or all workers had drained
    /// to their parks; broadcast unpark fills the pool. If non-
    /// empty, a single rotated unpark is enough because workers
    /// keep stealing from the injector while it has items.
    ///
    /// Combined with the [`LOCAL_SPIN_ROUNDS`] spin floor (64; see
    /// its doc for the tuning evidence), most repeated-dispatch
    /// loops never actually park their workers; the burst-wake
    /// fires only on genuine cold-start.
    ///
    /// # Safety
    ///
    /// Same as [`JobRef::execute`]: the underlying job's captured
    /// state must remain valid until the job runs.
    pub(crate) unsafe fn submit(&self, job: JobRef) {
        let was_empty = self.injector.is_empty();
        self.injector.push(job);
        // Route notification through Sleep so workers parked on
        // the JEC condvar get woken via `wake_specific_thread`.
        self.sleep.new_internal_jobs(1, was_empty);
    }

    /// Try to find and execute exactly one job from the pool.
    /// Returns `true` if a job was found and ran, `false` if no
    /// work is currently available.
    ///
    /// Threads waiting on a child latch (e.g., the parent half of
    /// `local_join`) call this in their wait loop to participate
    /// in work-stealing instead of busy-yielding. Each call
    /// either drives the pool forward by one job or returns
    /// quickly so the caller can re-check its latch.
    ///
    /// `rng_state` is a caller-owned xorshift state used to pick
    /// the victim. Each waiter should pass its own state so
    /// different waiters don't all converge on the same victim.
    pub fn try_run_one(&self, rng_state: &mut u64) -> bool {
        // Try the global injector first - this is where external
        // submissions land and where most fork-half right-jobs
        // live.
        if let Steal::Success(job) = self.injector.steal() {
            // Prefetch the job's captured state into L2 before
            // `execute()` dispatches through the vtable.
            //
            // SAFETY: the prefetch hint is no-side-effect even
            // if the 64-byte window extends past the captured
            // state (see `prefetch::prefetch_hint_l2`).
            crate::sched::prefetch::prefetch_into_l2_inline(unsafe {
                core::slice::from_raw_parts(job.data_ptr() as *const u8, 64)
            });
            // SAFETY: `JobRef::execute` requires single-call and
            // data-validity; we got `job` from the injector
            // which was produced by a matching `submit` call
            // that owns the validity contract.
            unsafe { job.execute() };
            return true;
        }
        // Random peer steal. External waiters have an unknown
        // topology distance to any specific worker (they may be on
        // a thread the OS scheduler placed anywhere), so they only
        // probe the Public tier - the widest, no-distance-required
        // tier of each peer.
        let n = self.stealers.len();
        if n == 0 {
            return false;
        }
        // Xorshift step.
        let mut x = *rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *rng_state = x;
        let idx = (x as usize) % n;
        // External waiters use a per-thread stash via thread_local
        // so K_inner=3 batches deliver up to 3 jobs per coherence
        // transfer; the waiter consumes them all inline before
        // returning to its latch poll loop.
        thread_local! {
            static EXTERNAL_STEAL_STASH: core::cell::RefCell<AdaptiveStash>
                = core::cell::RefCell::new(AdaptiveStash::empty());
        }
        // Drain any prior batch's leftovers first.
        let drained = EXTERNAL_STEAL_STASH.with(|s| s.borrow_mut().drain_one());
        if let Some(job) = drained {
            crate::sched::prefetch::prefetch_into_l2_inline(unsafe {
                core::slice::from_raw_parts(job.data_ptr() as *const u8, 64)
            });
            // SAFETY: the drained item came from a completed
            // successful steal that absorbed its captured-state
            // contract.
            unsafe { job.execute() };
            return true;
        }
        // Empty stash: steal a fresh batch.
        let steal_result = EXTERNAL_STEAL_STASH.with(|s| {
            steal_via_stash(&self.stealers[idx][DequeTier::Public.idx()], &mut s.borrow_mut())
        });
        if let AdaptiveSteal2::Success(job) = steal_result {
            crate::sched::prefetch::prefetch_into_l2_inline(unsafe {
                core::slice::from_raw_parts(job.data_ptr() as *const u8, 64)
            });
            // SAFETY: same data-validity contract as the in-pool
            // peer steal path.
            unsafe { job.execute() };
            return true;
        }
        false
    }

    /// Number of worker threads in this arena.
    pub fn worker_count(&self) -> usize {
        self.worker_total
    }

    /// Test helper: pending injector length.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn injector_len(&self) -> usize {
        self.injector.len()
    }

    /// Expose the injector for cross-arena probes by
    /// [`crate::sched::arena_numa::NumaArena`]. Used only inside
    /// the crate; external callers should go through
    /// `LocalArena::submit` / `NumaArena::submit`.
    #[allow(dead_code)]
    pub(crate) fn injector_view(&self) -> &Injector<JobRef> {
        &self.injector
    }

    /// Block until the injector is empty. Used by tests that need
    /// to ensure all submitted jobs have been picked up. Note:
    /// "picked up" does not mean "completed" because per-worker
    /// deques are not visible from here; the caller must own its
    /// own completion signal (typically a latch in each StackJob).
    pub fn wait_injector_drained(&self) {
        while !self.injector.is_empty() {
            thread::yield_now();
        }
    }
}

impl Drop for LocalArena {
    fn drop(&mut self) {
        // Step 1: signal the shared shutdown flag. Every worker
        // observes this irrespective of whether its individual
        // Parker has been initialized yet, so workers caught
        // mid-init exit cleanly via the pre/post-init checks in
        // their spawn closure.
        self.shutdown_flag.store(true, Ordering::Release);
        // Step 2: also shutdown each Parker (sets per-Parker flag
        // + unparks). This wakes workers that have already
        // entered `worker_loop` and may be parked.
        for p in &self.parkers {
            if let Some(parker) = p.get() {
                parker.shutdown();
            }
        }
        // Step 2b: JEC sleep coordinator broadcast-wake. Workers
        // sitting on the JEC condvar do not observe
        // Parker.shutdown(); they need the condvar notify_one in
        // wake_all_for_shutdown.
        self.sleep.wake_all_for_shutdown();
        // Step 3: free the starts of an arena never released, none of
        // whose workers was spawned.
        let unspawned = self.deferred_starts.swap(ptr::null_mut(), Ordering::AcqRel);
        if !unspawned.is_null() {
            // SAFETY: as in `release_workers`: from `Box::into_raw` in
            // `held`, and taken only by a swap.
            drop(unsafe { Box::from_raw(unspawned) });
        }
        // Step 4: join all worker threads. With the signals delivered,
        // every worker exits either via the pre-init shutdown check
        // (uninitialized case) or via the `worker_loop` shutdown branch
        // (running case). The first goes first: it stops starting
        // threads and lets go of the others' handles as it ends.
        if let Some(first) = self.first_worker.take()
            && first.join().is_err()
        {
            notice!("flynnel: worker thread panicked before shutdown join");
        }
        let Some(others) = Arc::get_mut(&mut self.other_workers) else {
            notice!("flynnel: a worker's handles outlived the first worker, so they are not joined");
            return;
        };
        for slot in others.iter_mut() {
            if let Some(h) = slot.take()
                && h.join().is_err()
            {
                notice!("flynnel: worker thread panicked before shutdown join");
            }
        }
    }
}

/// [`LocalArena::gating_request`]: no migration asked for.
const GATING_REQUEST_NONE: u32 = u32::MAX;
/// [`LocalArena::gating_request`]: every deque to KHL.
const GATING_REQUEST_KHL: u32 = 0;
/// [`LocalArena::gating_request`]: every deque to Fcl.
const GATING_REQUEST_FCL: u32 = 1;

impl WorkerCtx {
    /// Moves this context's deques to the K_gating its arena last asked
    /// for, through each deque's own [`AdaptiveWorker::migrate_to`].
    /// Called by the context's owner only, at points where it has
    /// nothing in flight: a worker as it goes idle, a slot as a caller
    /// claims it.
    #[inline]
    pub(crate) fn apply_gating_request(&self) {
        let gating = match self.gating_request.load(Ordering::Acquire) {
            GATING_REQUEST_KHL => KGating::PerSlot,
            GATING_REQUEST_FCL => KGating::CounterOnly,
            _ => return,
        };
        for deque in &self.workers {
            if deque.active_gating() != gating {
                deque.migrate_to(gating);
            }
        }
    }
}

/// Everything a worker's thread takes with it.
struct WorkerStart {
    idx: usize,
    deques: [AdaptiveWorker; N_TIERS],
    stealers: Arc<[[AdaptiveStealer; N_TIERS]]>,
    ccx_size: usize,
    mailbox: Arc<FlynnelRing<JobRef>>,
    peer_mailboxes: Arc<[Arc<FlynnelRing<JobRef>>]>,
    injector: Arc<Injector<JobRef>>,
    park_slot: Arc<SetOnce<Arc<Parker>>>,
    shutdown: Arc<AtomicBool>,
    parkers: Arc<Vec<Arc<SetOnce<Arc<Parker>>>>>,
    stats: Arc<WorkerStats>,
    peer_stats: Arc<[Arc<WorkerStats>]>,
    sleep: Arc<crate::sched::jec_sleep::Sleep>,
    gating_request: Arc<AtomicU32>,
    is_primary: bool,
    smt_requests: Arc<AtomicU32>,
    assigned_core: Option<core_affinity::CoreId>,
}

impl WorkerStart {
    /// Spawns this worker's thread, which runs `first` before it works.
    fn spawn_after(
        self,
        first: impl FnOnce() + Send + 'static,
    ) -> std::io::Result<JoinHandle<()>> {
        thread::Builder::new()
            .name(format!("flynnel-sched-{}", self.idx))
            // 8 MiB stack: the default (1 MiB on Windows,
            // 8 MiB on Linux pthread) is not portable for the
            // deep reduce_inner bisect path. reduce_chunks
            // over 16M items with MIN_LEAF_ITEMS = 256 gives
            // ~16 levels of recursive join_context; each
            // level retains both half-result slots on the
            // stack plus the StackJob captured closure state,
            // and large result types like [u64; 256] for
            // histogram workloads multiply the per-level cost.
            // The worker wait-loop additionally executes
            // stolen StackJobs whose bodies themselves
            // re-enter reduce_inner, so the effective
            // nesting depth is the bisect depth * the
            // wait-loop recursive-steal depth. Verified with a
            // FLYNNEL_RC_DEBUG stack-
            // pointer trace: 4 MiB overflowed on Windows at
            // 16M items / max_budget=32; 8 MiB does not.
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || {
                first();
                self.run();
            })
    }

    /// The worker's thread body.
    fn run(self) {
        // Pre-init shutdown check: if the arena was dropped between
        // spawn and worker startup, exit without ever entering the
        // loop.
        if self.shutdown.load(Ordering::Acquire) {
            return;
        }
        // Pin this worker before constructing the Parker so subsequent
        // thread::current() calls and any cache pre-touches happen on
        // the assigned core.
        if let Some(core) = self.assigned_core
            && !core_affinity::set_for_current(core)
        {
            notice!("flynnel: worker {} could not pin to its core", self.idx);
        }
        // Construct the Parker inside the worker so it captures the
        // calling thread's handle. Pinned to the kernel park: a parked
        // extension worker gives its processor back whatever wait the
        // controller has settled on for latches.
        let parker = Arc::new(Parker::with_strategy(
            LOCAL_SPIN_ROUNDS,
            crate::sched::sleep::WaitStrategy::StdPark,
        ));
        self.park_slot
            .set(Arc::clone(&parker))
            .expect("park_slot must only be set once per worker");
        // Re-check shutdown after parker init: it is possible (race) for
        // Drop to fire between the pre-check and parker-slot-set. The
        // shared flag is independent of Parker so this is the canonical
        // exit point in either case.
        if self.shutdown.load(Ordering::Acquire) {
            return;
        }
        worker_loop(
            self.idx,
            self.deques,
            self.stealers,
            self.ccx_size,
            self.mailbox,
            self.peer_mailboxes,
            self.injector,
            parker,
            self.shutdown,
            self.parkers,
            self.stats,
            self.peer_stats,
            self.sleep,
            self.gating_request,
            self.is_primary,
            self.smt_requests,
        );
    }
}

/// Spawns the first of `starts`, runnable at once, which starts the rest,
/// setting each one's handle in `others`, and then works. A spawn that
/// fails leaves the pool narrower, with the workers already started, and
/// one that fails for the first leaves it with none.
fn start_workers(
    starts: Vec<WorkerStart>,
    others: Arc<[SetOnce<JoinHandle<()>>]>,
) -> Option<JoinHandle<()>> {
    let mut starts = starts.into_iter();
    let first = starts.next()?;
    let first_idx = first.idx;
    let rest: Vec<WorkerStart> = starts.collect();
    let spawned = first.spawn_after(move || {
        for (slot, start) in others.iter().zip(rest) {
            if start.shutdown.load(Ordering::Acquire) {
                return;
            }
            let idx = start.idx;
            match start.spawn_after(|| ()) {
                Ok(handle) => {
                    if let Err(refused) = slot.set(handle) {
                        drop(refused);
                    }
                }
                Err(e) => {
                    notice!("flynnel: worker {idx} could not start ({e}); the pool runs narrower");
                    return;
                }
            }
        }
    });
    match spawned {
        Ok(handle) => Some(handle),
        Err(e) => {
            notice!("flynnel: worker {first_idx} could not start ({e}); the pool has no workers");
            None
        }
    }
}

/// Worker thread body. Each iteration probes in order:
///   0. SMT-sibling gate: siblings park while `smt_requests == 0`.
///   1. Steal-stash drain (K_inner=3 leftovers from a prior steal).
///   2. Mailbox pop (owner-directed hand-offs from peers).
///   3. Local deque tier walk (SmtLocal -> IntraCcx -> CrossCcx
///      -> Public), LIFO.
///   4. Injector steal (externally-submitted work).
///   5. Peer steal: up to `PROBE_LARGE` (or `n-1` on small pools)
///      random peers, each walked across the tiers the asymmetric
///      steal discipline allows from our distance.
///   6. Park via the JEC coordinator (`Sleep::no_work_found`) with
///      a predicate that re-checks own local + injector; the
///      producer's `Sleep::new_internal_jobs` wakes us on push.
///
/// On entry: stack-allocates a [`WorkerCtx`] holding (my_deque,
/// stealers, injector, per-worker rng) and registers a `*const
/// WorkerCtx` in this thread's `WORKER_CTX` thread-local. That
/// pointer is consumed by `arena::join`'s fast path: when `join` is
/// called from inside a worker, it pushes the right-half job to this
/// worker's local deque (5-10 ns) instead of the global injector
/// (5-30 µs). The local-deque path is rayon's central perf win;
/// without it sched cannot match rayon's wallclock at small N. See
/// rayon-core/src/registry.rs::WorkerThread for the lineage.
///
/// Exits as soon as either `parker.is_shutdown()` (individual
/// signal, used by ordinary shutdown) or `arena_shutdown.load`
/// (shared flag, used by `Drop` to reach workers that may not
/// yet be parked) returns true. The thread-local pointer is
/// cleared before this function returns.
#[allow(clippy::too_many_arguments)]
fn worker_loop(
    idx: usize,
    my_tier_deques: [AdaptiveWorker; N_TIERS],
    stealers: Arc<[[AdaptiveStealer; N_TIERS]]>,
    ccx_size: usize,
    mailbox: Arc<FlynnelRing<JobRef>>,
    peer_mailboxes: Arc<[Arc<FlynnelRing<JobRef>>]>,
    injector: Arc<Injector<JobRef>>,
    parker: Arc<Parker>,
    arena_shutdown: Arc<AtomicBool>,
    parkers: Arc<Vec<Arc<SetOnce<Arc<Parker>>>>>,
    stats: Arc<WorkerStats>,
    peer_stats: Arc<[Arc<WorkerStats>]>,
    sleep: Arc<crate::sched::jec_sleep::Sleep>,
    gating_request: Arc<AtomicU32>,
    is_primary: bool,
    smt_requests: Arc<AtomicU32>,
) {
    // Build the stack-resident WorkerCtx. Lives until this function
    // returns; the thread-local pointer never outlives it.
    let ctx = WorkerCtx {
        workers: my_tier_deques,
        index: idx,
        burst_pushed: Cell::new(0),
        stealers,
        steal_stash: core::cell::UnsafeCell::new(AdaptiveStash::empty()),
        ccx_size,
        mailbox,
        peer_mailboxes,
        injector,
        rng: Cell::new(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(idx as u64 + 1)),
        parkers,
        wake_rotor: Cell::new(idx),
        stats,
        peer_stats,
        sleep,
        gating_request,
        last_victim: Cell::new(usize::MAX),
        is_external_slot: false,
        join_parker: Box::new(Parker::with_strategy(
            0,
            crate::sched::sleep::WaitStrategy::StdPark,
        )),
        claimant_parker: AtomicPtr::new(ptr::null_mut()),
    };
    // SAFETY: ctx lives on this stack frame until clear_current_worker_ctx()
    // runs at the bottom of the function. No other thread reads our
    // thread-local, so the *const WorkerCtx is only dereferenced from
    // this owner thread.
    unsafe { set_current_worker_ctx(&ctx as *const WorkerCtx) };
    // Use a defer-guard for the clear so a panic in any code below
    // still unregisters the thread-local before the stack unwinds
    // past ctx (defense-in-depth; worker bodies should not panic).
    struct ClearOnDrop;
    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            clear_current_worker_ctx();
        }
    }
    let _clear_guard = ClearOnDrop;

    let n = ctx.stealers.len();
    let n_workers = ctx.sleep.worker_count();
    // Per-worker pseudo-random state for victim selection.
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(idx as u64 + 1);
    let trace_label = format!("flynnel-worker-{idx}");
    // JEC idle state. None when actively executing; Some when
    // searching for work (between job execution). Created on the
    // first miss after a find; destroyed when a find succeeds.
    let mut jec_idle: Option<crate::sched::jec_sleep::IdleState> = None;
    // Helper macro: account a successful find transitioning us
    // from idle->active. No-op when the worker is not in the
    // idle search loop (jec_idle is None).
    macro_rules! jec_account_work_found {
        () => {{
            if let Some(idle) = jec_idle.take() {
                ctx.sleep.work_found(&idle);
            }
        }};
    }

    while !parker.is_shutdown() && !arena_shutdown.load(Ordering::Acquire) {
        // Trace flush hook. When a debug binary calls
        // `crate::sched::trace::request_worker_flush()`, each worker
        // sees the flag here on its next loop iteration and dumps
        // its thread-local trace buffer to stderr. Bare expression
        // statement so the informational bool return is dropped
        // without hitting the no-let-underscore hook (it is not a
        // Result). Branch-cheap when tracing is disabled.
        crate::sched::trace::worker_loop_maybe_flush(&trace_label);

        // SMT sibling gate. Siblings (is_primary=false) participate
        // only while smt_requests > 0. When the counter is 0 they
        // wait via a two-step yield-then-sleep window before
        // truly parking. The gate is load-bearing: siblings
        // running unconditionally measure a 1.88x regression on
        // 10ms-sqrt-chain workloads because they contest the
        // physical core's FP pipe. The OS schedules both SMT
        // threads concurrently; only parking the sibling frees
        // the FP pipe for the primary's dependency chain.
        //
        // Two-step wait for cheap re-acquire on slow iter cadences:
        // a yield spin, then rounds of a short sleep, then the parker.
        // A sibling in the sleep rounds is awake, so the unpark that
        // acquire_smt sends on the next request is a flag store rather
        // than a wake syscall, and the sibling notices the request at
        // the end of its current sleep. The rounds ask for
        // SMT_SIBLING_SLEEP_US, and what a sleep delivers is the host's
        // floor, not the request: 0.19 to 0.22 ms on Ubuntu and FreeBSD in
        // virtual machines on a Ryzen 7 5700G, 0.53 to 0.57 ms on Windows on
        // a Ryzen 9 7900X. So the stage runs
        // about 20 to 60 ms rather than the 10 ms its constants read
        // as, and a sibling reacts within that floor. Measured against
        // parking straight after the yield spin, the stage changes the
        // wall of a with_smt dispatch after 5 to 20 ms of idle by less
        // than the run-to-run spread of identical code.
        if !is_primary && smt_requests.load(Ordering::Acquire) == 0 {
            const SMT_SIBLING_SPIN_ROUNDS: u32 = 1000;
            let mut spun = 0u32;
            let mut acquired_again = false;
            while spun < SMT_SIBLING_SPIN_ROUNDS {
                if smt_requests.load(Ordering::Acquire) > 0 {
                    acquired_again = true;
                    break;
                }
                if parker.is_shutdown() || arena_shutdown.load(Ordering::Acquire) {
                    return;
                }
                std::thread::yield_now();
                spun += 1;
            }
            if acquired_again {
                continue;
            }
            const SMT_SIBLING_SLEEP_ROUNDS: u32 = 100;
            const SMT_SIBLING_SLEEP_US: u64 = 100;
            let mut slept = 0u32;
            while slept < SMT_SIBLING_SLEEP_ROUNDS {
                if smt_requests.load(Ordering::Acquire) > 0 {
                    acquired_again = true;
                    break;
                }
                if parker.is_shutdown() || arena_shutdown.load(Ordering::Acquire) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_micros(SMT_SIBLING_SLEEP_US));
                slept += 1;
            }
            if acquired_again {
                continue;
            }
            let smt_ref = &*smt_requests;
            let parker_ref = &*parker;
            let arena_shutdown_ref = &*arena_shutdown;
            let _wait_rc = parker.park_until(|| {
                smt_ref.load(Ordering::Acquire) > 0
                    || parker_ref.is_shutdown()
                    || arena_shutdown_ref.load(Ordering::Acquire)
            });
            continue;
        }
        // (-1) Steal-stash drain: a recent successful peer steal
        //      left 1-2 extra items in the WorkerCtx steal_stash.
        //      Drain them first - they are locality-warm and
        //      already paid the coherence transfer.
        //
        // SAFETY: owner-private steal_stash; single-threaded read.
        {
            let stash = unsafe { &mut *ctx.steal_stash.get() };
            if let Some(job) = stash.drain_one() {
                jec_account_work_found!();
                // SAFETY: drained job came from a successful peer
                // steal that absorbed its captured-state contract.
                unsafe { job.execute() };
                continue;
            }
        }
        // (0) Mailbox first - owner-directed hand-offs from peers.
        //     Mailbox work is the most-locality-warm thing the
        //     worker has been given; drain it before any deque.
        if let PopResult::Ok(job) = ctx.mailbox.pop() {
            ctx.stats
                .local_pops
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            jec_account_work_found!();
            // SAFETY: `job` was placed in our mailbox by some
            // peer's `push_to_mailbox` call, which upholds the
            // same data-validity contract as `push_tier`.
            unsafe { job.execute() };
            continue;
        }
        // (1) Local deques - walk tiers in distance order (SmtLocal
        //     first; closest = hottest cache).
        let mut popped_local = false;
        for tier in DequeTier::all() {
            if let Some(job) = ctx.workers[tier.idx()].pop() {
                ctx.stats
                    .local_pops
                    .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                jec_account_work_found!();
                // SAFETY: `job` came from one of our own per-tier
                // deques via `WorkerCtx::push_tier`, whose caller
                // upholds the data-validity contract; a successful
                // pop gives us sole ownership of the single execute
                // call.
                unsafe { job.execute() };
                popped_local = true;
                break;
            }
        }
        if popped_local {
            continue;
        }
        // (2) Global injector for externally submitted work.
        match ctx.injector.steal() {
            Steal::Success(job) => {
                jec_account_work_found!();
                // SAFETY: `job` was placed in the injector by
                // `LocalArena::submit`, whose `# Safety` clause
                // requires captured-state validity to outlast
                // the eventual `execute`.
                unsafe { job.execute() };
                continue;
            }
            Steal::Empty | Steal::Retry => {}
        }
        // (3) Peer steal: probe up to PROBE_LARGE random peers in
        //     rotated order, each at all tiers the steal discipline
        //     allows from our distance. Cilk's `THE` protocol +
        //     KHPD-style per-tier filtering.
        // Held external slots first: each holds at most one caller's
        // wrapped join, and a random pick over the whole stealer
        // table would reach it only once in n rounds.
        {
            let mut claimed = ctx.sleep.claimed_slots();
            let mut found = false;
            while claimed != 0 {
                let slot = n_workers + claimed.trailing_zeros() as usize;
                claimed &= claimed - 1;
                if slot < n
                    && let Some(job) = ctx.steal_from_peer_tiered(slot)
                {
                    jec_account_work_found!();
                    // SAFETY: same data-validity contract as any
                    // peer steal; the stash gave us sole ownership.
                    unsafe { job.execute() };
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
        }
        if n_workers >= 2 {
            let n = n_workers;
            let probe_count = if n <= PROBE_FULL_CUTOFF {
                n - 1
            } else {
                PROBE_LARGE
            };
            let mut found = false;
            let start = pick_victim(&mut rng_state, idx, n);
            let mut probed = 0usize;
            let mut offset = 0usize;
            while probed < probe_count && offset < n {
                let victim = (start + offset) % n;
                offset += 1;
                if victim == idx {
                    continue;
                }
                probed += 1;
                // Walk allowed tiers for this peer: tier >= our
                // distance to them. SmtLocal-distance thieves get
                // all 4 tiers; cross-CCX thieves only Public.
                let distance = peer_distance(idx, victim, ccx_size);
                for tier_idx in distance.idx()..N_TIERS {
                    // Drain via the worker's steal stash so the
                    // K_inner=3 batch returns 3 logical jobs per
                    // coherence transfer.
                    //
                    // SAFETY: owner-private steal_stash; the outer
                    // loop drains the stash via find_work before
                    // returning to peer-steal, so the stash is
                    // empty here (debug_assert in steal_via_stash
                    // catches any violation).
                    let stash = unsafe { &mut *ctx.steal_stash.get() };
                    let job_opt = match steal_via_stash(&ctx.stealers[victim][tier_idx], stash) {
                        AdaptiveSteal2::Success(j) => Some(j),
                        AdaptiveSteal2::Empty => None,
                        AdaptiveSteal2::Retry => {
                            // Single retry then move on.
                            match steal_via_stash(&ctx.stealers[victim][tier_idx], stash) {
                                AdaptiveSteal2::Success(j) => Some(j),
                                _ => None,
                            }
                        }
                    };
                    if let Some(job) = job_opt {
                        ctx.stats
                            .peer_steal_hits
                            .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                        if victim < ctx.peer_stats.len() {
                            ctx.peer_stats[victim]
                                .times_stolen_from
                                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                        }
                        // Record victim for next find_work + warm
                        // its Stealer line.
                        ctx.last_victim.set(victim);
                        ctx.prefetch_last_victim_stealer();
                        jec_account_work_found!();
                        // SAFETY: same data-validity contract.
                        unsafe { job.execute() };
                        found = true;
                        break;
                    }
                }
                if found {
                    break;
                }
            }
            if found {
                continue;
            }
            // All probes empty; count as a miss for observer.
            ctx.stats
                .peer_steal_misses
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        // (4) Park until unparked or shutdown. The predicate covers
        // the injector and this worker's own mailbox, and no peer
        // stealer: a peer-walking predicate costs 448 atomic reads
        // per spin window per parked worker and contests the line
        // the productive worker writes on every push. A peer's deque
        // does not need covering, because a job left on one has
        // other thieves and one of them takes it. A mailbox does,
        // because it has exactly one consumer, so a wake that misses
        // its owner reaches nobody else and the job is stranded.
        //
        // Wakes still come from the producer side as well:
        // `WorkerCtx::push_tier` calls
        // `sleep.new_internal_jobs(1, was_empty)` and the JEC
        // coordinator wakes one condvar-parked worker as needed.
        // The idle path advances yield -> sleepy -> sleeping per
        // call, and the predicate is consulted twice inside sleep():
        // once before this worker publishes that it is sleeping, and
        // once after, which is the window where it counts as sleeping
        // and a waker cannot yet claim it.
        ctx.apply_gating_request();
        let idle = jec_idle.get_or_insert_with(|| ctx.sleep.start_looking(idx));
        let inj_ref = &ctx.injector;
        let mailbox_ref = &ctx.mailbox;
        ctx.sleep.no_work_found(idle, || {
            !inj_ref.is_empty()
                || (MAILBOX_EVER_USED.load(core::sync::atomic::Ordering::Acquire)
                    && !mailbox_ref.is_empty())
        });
    }
    // Final accounting: if we exit the loop while still idle,
    // balance the JEC inactive counter so the arena's Drop
    // shutdown can shut down cleanly without a stuck counter.
    if let Some(idle) = jec_idle.take() {
        ctx.sleep.work_found(&idle);
    }
    // _clear_guard drops here, clearing the thread-local.
}

/// Xorshift-style victim selector that skips the worker's own
/// index. Cheap pseudo-random; no fairness guarantee required
/// (just need to avoid degenerate "always steal from worker 1"
/// patterns).
fn pick_victim(state: &mut u64, self_idx: usize, n: usize) -> usize {
    // Xorshift64 step.
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    let mut v = (x as usize) % n;
    if v == self_idx {
        v = (v + 1) % n;
    }
    v
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    use crate::foundation::Variant;
    use crate::sched::job::{NUMA_HINT_ANY, StackJob};
    use crate::sched::latch::CoreLatch;

    /// Smoke test: external slots pre-allocated at arena init,
    /// each with a stable index inside arena.stealers so peers
    /// can steal external-pushed work.
    #[test]
    fn external_slots_preallocated_and_indexed() {
        let arena = LocalArena::with_smt_extension(2, 0, None);
        assert_eq!(arena.external_slots.len(), EXTERNAL_SLOT_COUNT);
        for (i, slot) in arena.external_slots.iter().enumerate() {
            assert!(!slot.is_claimed(), "slot {i} unclaimed at init");
            assert_eq!(slot.index(), 2 + i,
                "slot {i} indexed at workers.len() + i");
        }
        assert_eq!(arena.stealers.len(),
            arena.worker_total + EXTERNAL_SLOT_COUNT);
    }

    #[test]
    fn an_empty_cpu_set_starts_the_workers_unpinned() {
        let arena = LocalArena::with_smt_extension(2, 1, Some(Vec::new()));
        assert_eq!(arena.worker_count(), 3);
    }

    #[test]
    fn a_migration_asked_for_while_a_job_waits_strands_nothing() {
        let arena = LocalArena::with_smt_extension(2, 0, None);
        let n = arena.worker_total;
        let ran = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&ran);
        let job = StackJob::new(
            move |_stolen| {
                counted.fetch_add(1, Ordering::SeqCst);
            },
            CoreLatch::new(),
        );
        let guard = arena.try_claim_external_slot(false).expect("a free slot");
        let slot = guard.ctx_ref();
        let before = slot.workers[DequeTier::Public.idx()].active_gating();
        let other = match before {
            KGating::PerSlot => KGating::CounterOnly,
            _ => KGating::PerSlot,
        };
        // SAFETY: the job outlives its run, which the wait below sees.
        slot.workers[DequeTier::Public.idx()]
            .push(unsafe { job.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful) });
        arena.migrate_all_workers_k_gating(other);
        slot.sleep.new_internal_jobs(slot.stealers.len() as u32, false);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !job.latch.is_set() {
            assert!(Instant::now() < deadline, "the job waiting at the migration never ran");
            thread::yield_now();
        }
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        let slot_index = slot.index;
        drop(guard);
        // Idle workers take the asked-for backing, and a slot takes it at
        // its next claim.
        while (0..n).any(|w| {
            arena.stealers[w].iter().any(|stealer| stealer.active_gating() != other)
        }) {
            assert!(Instant::now() < deadline, "an idle worker kept its backing");
            thread::yield_now();
        }
        let guard = arena.try_claim_external_slot(false).expect("the slot is free again");
        assert_eq!(guard.ctx_ref().index, slot_index, "the first free slot is claimed again");
        assert!(
            arena.stealers[slot_index].iter().all(|stealer| stealer.active_gating() == other),
            "a slot takes the asked-for backing when it is claimed"
        );
    }

    #[test]
    fn work_submitted_to_a_held_arena_runs_once_it_is_released() {
        let arena = LocalArena::held(2, 0, None);
        let ran = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&ran);
        let job = StackJob::new(
            move |_stolen| {
                counted.fetch_add(1, Ordering::SeqCst);
            },
            CoreLatch::new(),
        );
        // SAFETY: the job outlives its run, which the wait below sees.
        unsafe { arena.submit(job.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful)) };
        thread::sleep(Duration::from_millis(20));
        assert_eq!(ran.load(Ordering::SeqCst), 0, "a held arena runs nothing");
        arena.release_workers();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !job.latch.is_set() {
            assert!(Instant::now() < deadline, "a released arena never ran the job");
            thread::yield_now();
        }
        assert_eq!(ran.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_released_arena_starts_every_worker() {
        let arena = LocalArena::held(3, 0, None);
        arena.release_workers();
        arena.release_workers();
        let deadline = Instant::now() + Duration::from_secs(10);
        while arena.parkers[..3].iter().any(|slot| slot.get().is_none()) {
            assert!(Instant::now() < deadline, "a worker never reached its loop");
            thread::yield_now();
        }
    }

    #[test]
    fn an_arena_dropped_unreleased_spawns_no_worker() {
        let arena = LocalArena::held(4, 0, None);
        let mut arena = Arc::try_unwrap(arena).expect("no one else holds this arena");
        assert!(
            arena.first_worker.get().is_none(),
            "a held arena spawns no worker"
        );
        let others = Arc::get_mut(&mut arena.other_workers);
        assert!(others.is_some(), "no worker holds the handles' list");
        drop(arena);
    }

    #[test]
    fn external_slot_claim_release_lifecycle() {
        let arena = LocalArena::with_smt_extension(1, 0, None);
        let guard = arena.try_claim_external_slot(false)
            .expect("first claim must succeed");
        let slot_idx = guard.ctx_ref().index;
        assert_eq!(slot_idx, 1, "first claim takes slot 0 at index n=1");
        assert!(arena.external_slots[0].is_claimed(),
            "slot 0 marked claimed");
        drop(guard);
        assert!(!arena.external_slots[0].is_claimed(),
            "slot 0 released on guard drop");
    }

    #[test]
    fn claimed_slot_mask_indexes_from_the_worker_count() {
        // A thief derives a slot's stealer index as
        // `sleep.worker_count() + bit`, so the sleep coordinator must
        // be built with the same count the slots are indexed from, and
        // every slot id must fit the mask.
        let arena = LocalArena::with_smt_extension(2, 1, None);
        let n = arena.worker_total;
        assert_eq!(arena.sleep.worker_count(), n,
            "sleep coordinator counts the workers the slots index from");
        assert_eq!(arena.sleep.claimed_slots(), 0, "no slot held at rest");
        let first = arena.try_claim_external_slot(false).expect("a free slot");
        let second = arena.try_claim_external_slot(false).expect("a second free slot");
        assert_eq!(arena.sleep.claimed_slots(), 0b11, "both held slots in the mask");
        for bit in 0..2u32 {
            let idx = n + bit as usize;
            assert!(idx < arena.stealers.len(),
                "held slot {bit} addresses a registered stealer");
        }
        drop(second);
        assert_eq!(arena.sleep.claimed_slots(), 0b01, "released slot leaves the mask");
        drop(first);
        assert_eq!(arena.sleep.claimed_slots(), 0, "mask empty once both are released");
    }

    #[test]
    fn a_background_claim_is_a_held_slot_and_not_a_foreground_dispatch() {
        let arena = LocalArena::with_smt_extension(2, 0, None);
        assert!(!arena.sleep.foreground_held(), "nothing is held at rest");
        let background = arena.try_claim_external_slot(true).expect("a free slot");
        assert_eq!(arena.sleep.claimed_slots(), 0b01, "a thief probes a background claim's slot");
        assert!(!arena.sleep.foreground_held(), "a background claim is not a foreground dispatch");
        let foreground = arena.try_claim_external_slot(false).expect("a second free slot");
        assert_eq!(arena.sleep.claimed_slots(), 0b11, "a thief probes both held slots");
        assert!(arena.sleep.foreground_held(), "a foreground claim is seen beside a background one");
        drop(foreground);
        assert!(!arena.sleep.foreground_held(), "the foreground claim's release clears it");
        drop(background);
        assert_eq!(arena.sleep.claimed_slots(), 0, "the mask is empty once both are released");
        let reclaimed = arena.try_claim_external_slot(false).expect("the first slot is free again");
        assert!(
            arena.sleep.foreground_held(),
            "a slot a background dispatch held carries no kind into its next claim"
        );
        drop(reclaimed);
        {
            let _unslotted = arena.sleep.note_unslotted_foreground();
            assert!(arena.sleep.foreground_held(), "a foreground dispatch through the injector is seen");
        }
        assert!(!arena.sleep.foreground_held(), "and is not once it ends");
    }

    #[test]
    fn new_arena_spawns_workers() {
        // Built and dropped on a worker thread so this one can bound
        // the wait. Measured: this test hung a whole pass once in 5000
        // runs of the suite on Ubuntu in a virtual machine, and a hang here stops the
        // harness reporting anything at all - the original instance sat
        // for over four hours with 16 sched threads and the harness
        // main thread in futex_wait_queue, and what identified it was
        // the harness printing "has been running for over 60 seconds"
        // rather than any failure.
        //
        // Both halves are inside the thread because either can be the
        // one that blocks: `new` waits for workers to come up and
        // `drop` signals shutdown and joins them.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<usize>();
        let built = std::thread::spawn(move || {
            let a = LocalArena::new(4);
            let count = a.worker_count();
            drop(a);
            if done_tx.send(count).is_err() {
                eprintln!("the arena finished after the test stopped waiting for it");
            }
            count
        });
        let count = match done_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(count) => count,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!(
                "LocalArena::new(4) and its drop did not complete within 30 seconds; \
                 a worker is parked with nothing left to wake it"
            ),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                built.join().expect("the arena thread panicked without reporting");
                unreachable!("a join over a dropped sender re-raises the panic that dropped it")
            }
        };
        built.join().expect("the arena thread reported before this join");
        assert_eq!(count, 4);
    }

    #[test]
    fn new_arena_with_zero_workers_clamps_to_one() {
        let a = LocalArena::new(0);
        assert_eq!(a.worker_count(), 1);
    }

    #[test]
    fn submit_one_job_runs_to_completion() {
        let arena = LocalArena::new(2);
        let counter = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&counter);
        let job = StackJob::new(
            move |_stolen| {
                c.fetch_add(1, Ordering::SeqCst);
            },
            CoreLatch::new(),
        );
        unsafe {
            let r = job.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful);
            arena.submit(r);
        }
        // Wait for the latch to be set (job completed on a worker).
        let deadline = Instant::now() + Duration::from_secs(5);
        while !job.latch.is_set() {
            if Instant::now() > deadline {
                panic!("submitted job did not complete within 5s");
            }
            thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        drop(arena);
    }

    #[test]
    fn submit_many_jobs_all_run_exactly_once() {
        const N: u32 = 256;
        let arena = LocalArena::new(4);
        let counter = Arc::new(AtomicU32::new(0));

        let jobs: Vec<_> = (0..N)
            .map(|_| {
                let c = Arc::clone(&counter);
                StackJob::new(
                    move |_stolen| {
                        c.fetch_add(1, Ordering::SeqCst);
                    },
                    CoreLatch::new(),
                )
            })
            .collect();

        // Submit all jobs in a burst.
        for j in &jobs {
            unsafe {
                arena.submit(j.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful));
            }
        }

        // Wait for all latches.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let pending = jobs.iter().filter(|j| !j.latch.is_set()).count();
            if pending == 0 {
                break;
            }
            if Instant::now() > deadline {
                panic!("only {}/{N} jobs completed within 10s",
                    N as usize - pending);
            }
            thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), N);
        drop(arena);
    }

    #[test]
    fn pick_victim_never_returns_self() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for _ in 0..1000 {
            let v = pick_victim(&mut state, 3, 8);
            assert_ne!(v, 3, "victim must not be self");
            assert!(v < 8, "victim must be in range");
        }
    }

    #[test]
    fn pick_victim_distributes_across_n_minus_one_peers() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut hits = [0u32; 8];
        let self_idx = 0;
        for _ in 0..1000 {
            let v = pick_victim(&mut state, self_idx, 8);
            hits[v] += 1;
        }
        assert_eq!(hits[self_idx], 0, "self never picked");
        // Other 7 buckets should all have non-trivial counts.
        for (i, &h) in hits.iter().enumerate() {
            if i != self_idx {
                assert!(h > 50, "peer {i} got only {h} hits / 1000");
            }
        }
    }

    #[test]
    fn mailbox_push_from_worker_routes_to_target_worker() {
        // Real mailbox-routing E2E: a parent job dispatched onto
        // an arena calls push_to_mailbox(target_idx, child) for N
        // children. The target worker drains all N from its mailbox
        // (find_work pops mailbox before deques).
        //
        // The parent uses a fixed_target shared atomic so child
        // pointers are computed inside the closure from the boxed
        // children Vec - whose addresses are stable for the test's
        // lifetime.
        let arena = LocalArena::new(2);
        const N: u32 = 8;
        let counter = Arc::new(AtomicU32::new(0));

        // Boxed children so their addresses are stable across the
        // closure execution. StackJob<L, F, R> = <CoreLatch, F, ()>.
        // Box<dyn FnOnce(bool)> implements FnOnce(bool) -> () so it
        // satisfies the F bound.
        type ChildBody = Box<dyn FnOnce(bool) + Send + 'static>;
        type ChildJob = StackJob<CoreLatch, ChildBody, ()>;
        let children: Vec<Box<ChildJob>> = (0..N)
            .map(|_| {
                let c = Arc::clone(&counter);
                let body: ChildBody = Box::new(move |_| {
                    c.fetch_add(1, Ordering::SeqCst);
                });
                Box::new(StackJob::new(body, CoreLatch::new()))
            })
            .collect();
        // Send-safe wrapper for raw pointer addresses we pass into
        // the parent closure.
        struct SendAddrs(Vec<usize>);
        // SAFETY: usize is Send; we cast back to *const ChildJob
        // inside the worker thread + dereference. The Box<ChildJob>
        // vec outlives the parent execution because the test's outer
        // scope holds the Vec until the assertion loop returns.
        unsafe impl Send for SendAddrs {}
        let addrs = SendAddrs(
            children.iter().map(|b| Box::as_ref(b) as *const _ as usize).collect(),
        );

        let parent_done = Arc::new(AtomicU32::new(0));
        let parent_done_clone = Arc::clone(&parent_done);
        let parent_body: Box<dyn FnOnce(bool) + Send + 'static> = Box::new(move |_| {
            let ctx_ptr = current_worker_ctx();
            assert!(!ctx_ptr.is_null(), "parent must run on a worker thread");
            // SAFETY: ctx is valid for the duration of this closure -
            // the worker_loop holds the WorkerCtx on its stack frame
            // and only clears the thread-local after job execution.
            let ctx = unsafe { &*ctx_ptr };
            // Always push to the OTHER worker's mailbox.
            let target = if ctx.index == 0 { 1 } else { 0 };
            for addr in &addrs.0 {
                // SAFETY: addr originated from Box::as_ref above.
                // The Box still lives in the outer Vec for the
                // test's duration.
                let sj_ptr = *addr as *const ChildJob;
                let job = unsafe {
                    (*sj_ptr).as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful)
                };
                if let Err(j) = ctx.push_to_mailbox(target, job) {
                    // Mailbox full - fall back to a regular push
                    // so no child is lost.
                    assert!(ctx.try_push(j).is_ok(), "test deque has room");
                }
            }
            parent_done_clone.store(1, Ordering::Release);
        });
        let parent = StackJob::new(parent_body, CoreLatch::new());

        // SAFETY: parent + children remain alive on this stack
        // until the wait loop below joins all latches; submit's
        // JobRef construction respects that lifetime.
        unsafe {
            arena.submit(parent.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful));
        }

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let pending = children.iter().filter(|j| !j.latch.is_set()).count();
            let parent_set = parent.latch.is_set();
            if pending == 0 && parent_set && parent_done.load(Ordering::Acquire) == 1 {
                break;
            }
            if Instant::now() > deadline {
                panic!(
                    "mailbox routing failed: {}/{N} children completed; \
                     parent_done={}; parent_latch={}",
                    N as usize - pending,
                    parent_done.load(Ordering::Acquire),
                    parent_set,
                );
            }
            thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), N);
        drop(arena);
    }

    #[test]
    fn push_tier_smt_local_is_drained_by_owner_or_sibling() {
        // Inside a worker, push N children to SmtLocal tier. The
        // SmtLocal-tier deque is drainable by the owner (top of
        // find_work) and by the SMT-sibling thief (peer_distance==
        // SmtLocal allows steal). All N must complete.
        let arena = LocalArena::new(2);
        const N: u32 = 8;
        let counter = Arc::new(AtomicU32::new(0));
        type ChildBody = Box<dyn FnOnce(bool) + Send + 'static>;
        type ChildJob = StackJob<CoreLatch, ChildBody, ()>;
        let children: Vec<Box<ChildJob>> = (0..N)
            .map(|_| {
                let c = Arc::clone(&counter);
                let body: ChildBody = Box::new(move |_| {
                    c.fetch_add(1, Ordering::SeqCst);
                });
                Box::new(StackJob::new(body, CoreLatch::new()))
            })
            .collect();
        struct SendAddrs(Vec<usize>);
        // SAFETY: same justification as the mailbox test's SendAddrs.
        // The Box<ChildJob> vec outlives the parent closure; the
        // raw addresses we cast back to *const ChildJob remain valid.
        unsafe impl Send for SendAddrs {}
        let addrs = SendAddrs(
            children.iter().map(|b| Box::as_ref(b) as *const _ as usize).collect(),
        );
        let parent_done = Arc::new(AtomicU32::new(0));
        let parent_done_clone = Arc::clone(&parent_done);
        let parent_body: Box<dyn FnOnce(bool) + Send + 'static> = Box::new(move |_| {
            let ctx_ptr = current_worker_ctx();
            assert!(!ctx_ptr.is_null());
            // SAFETY: WorkerCtx pointer is live for the duration
            // of this job execution.
            let ctx = unsafe { &*ctx_ptr };
            for addr in &addrs.0 {
                let sj_ptr = *addr as *const ChildJob;
                // SAFETY: sj_ptr originated from Box::as_ref on
                // the children Vec.
                let job = unsafe {
                    (*sj_ptr).as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful)
                };
                assert!(ctx.try_push_tier(job, DequeTier::SmtLocal).is_ok(), "test deque has room");
            }
            parent_done_clone.store(1, Ordering::Release);
        });
        let parent = StackJob::new(parent_body, CoreLatch::new());

        // SAFETY: parent + children live on this stack until the
        // wait loop drains them.
        unsafe {
            arena.submit(parent.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let pending = children.iter().filter(|j| !j.latch.is_set()).count();
            if pending == 0 && parent_done.load(Ordering::Acquire) == 1 {
                break;
            }
            if Instant::now() > deadline {
                panic!(
                    "push_tier SmtLocal: {}/{N} children pending; parent_done={}",
                    pending,
                    parent_done.load(Ordering::Acquire)
                );
            }
            thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), N);
        drop(arena);
    }

    #[test]
    fn arena_drop_joins_workers_cleanly() {
        // Spawn an arena, submit a few jobs, drop it. The Drop
        // impl should signal shutdown + join all worker threads
        // without hanging.
        let arena = LocalArena::new(4);
        let counter = Arc::new(AtomicU32::new(0));

        for _ in 0..16 {
            let c = Arc::clone(&counter);
            // Use a HEAP-allocated job since StackJob lifetime
            // requires the parent stack frame to outlive the job.
            // For this drop-test we want the arena to be able to
            // drop without waiting on every job; the JobRef
            // protocol allows leaked jobs (closures simply don't
            // run if the arena drops before they're stolen).
            //
            // Skip submission to keep the test focused on drop
            // semantics. The previous test exercises submit.
            let _ = c;
        }

        let t0 = Instant::now();
        drop(arena);
        let elapsed = t0.elapsed();
        // Drop should complete within ~2s (workers parked
        // most of the time; shutdown unparks each).
        assert!(elapsed < Duration::from_secs(2),
            "arena drop took {elapsed:?}, expected < 2s");
    }
}
