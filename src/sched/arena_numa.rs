//! `NumaArena`: per-NUMA-node composition of [`LocalArena`].
//!
//! On a host with one NUMA node this is a single `LocalArena`, and
//! [`NumaArena::try_run_one`] skips its cross-node walk.
//!
//! On a multi-NUMA host it creates one sub-arena per NUMA node and
//! sends work to the plan's node, or to the calling thread's. The
//! per-node composition follows ARCAS (arXiv:2503.11460, March 2025)
//! and Olivier-Prins (ROSS '11). Workers steal only within their own
//! node; the one cross-node work path is `try_run_one`'s walk of the
//! other nodes' injectors.
//!
//! ## Per-node sizing
//!
//! Each node's primaries are `workers_per_node`, or one for each core
//! of the node when that is `None`. A node with fewer primaries than
//! logical processors also gets parked siblings: one per primary for
//! each further thread of a core, and at most one for each logical
//! processor without a primary. With pinning on (`FLYNNEL_SCHED_PIN`),
//! each sub-arena's CPU set is its node's own CPUs; otherwise it has
//! none.
//!
//! ## Submit + try_run_one routing
//!
//! - `submit(job, hint)`: pushes to the injector of the hinted node,
//!   or of the calling thread's node when the hint is `None`,
//!   `NUMA_NODE_LOCAL` or past the last node.
//! - `try_run_one(rng)`: tries the calling thread's node first
//!   (injector + peer-steal); if empty, walks other nodes'
//!   injectors as fallback. Single-NUMA: just the local node.

use core::sync::atomic::AtomicU64;
use std::sync::Arc;

use crate::sched::injector::InjectorSteal as Steal;

use crate::numa_topology::numa_topology;
use crate::sched::arena_local::LocalArena;
use crate::sched::job::JobRef;
use crate::sched::numa_alloc::{NUMA_NODE_LOCAL, current_thread_cpu};

/// Per-NUMA arena composition. On single-NUMA hosts collapses
/// to one sub-arena.
pub struct NumaArena {
    /// One sub-arena per NUMA node.
    nodes: Vec<Arc<LocalArena>>,
    /// CPU-to-node lookup, indexed by OS logical-CPU id. Empty
    /// on platforms where the probe failed; defaults to node 0.
    cpu_to_node: Vec<u32>,
    /// Counter for cross-node fallback rotation (so an external
    /// waiter doesn't always probe the same other node).
    cross_node_rotor: AtomicU64,
}

impl std::fmt::Debug for NumaArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NumaArena")
            .field("n_nodes", &self.nodes.len())
            .field("workers_per_node",
                &self.nodes.iter().map(|a| a.worker_count()).collect::<Vec<_>>())
            .finish()
    }
}

/// The workers [`NumaArena::new`] builds each node's sub-arena with, in
/// node order: the primary count and the SMT extension it passes to
/// [`LocalArena::with_smt_extension`], from the cached topology, without
/// building anything.
///
/// The primaries are `workers_per_node`, or one for each core of the node
/// when that is `None`. The extension is one parked sibling per primary for
/// each further thread of a core, and at most as many as the node has logical
/// processors without a primary. Siblings wake for a plan with `use_smt`.
pub(crate) fn planned_node_workers(workers_per_node: Option<usize>) -> Vec<(usize, usize)> {
    let topo = numa_topology();
    let info = crate::cpu_info::cpu_info();
    (0..topo.num_nodes.max(1))
        .map(|node_id| node_workers(info, topo.cpus_in_node(node_id).len(), workers_per_node))
        .collect()
}

/// The primaries and the siblings of a node with `cpus` logical processors.
fn node_workers(
    info: &crate::cpu_info::CpuInfo,
    cpus: usize,
    workers_per_node: Option<usize>,
) -> (usize, usize) {
    let primaries = workers_per_node.unwrap_or_else(|| info.cores_of(cpus));
    let further_threads = usize::from(info.smt_threads_per_core).saturating_sub(1);
    let without_a_primary = cpus.saturating_sub(primaries);
    (
        primaries,
        primaries.saturating_mul(further_threads).min(without_a_primary),
    )
}

impl NumaArena {
    /// Diagnostic snapshot of every node's pool state; see
    /// [`LocalArena::debug_snapshot`].
    pub fn debug_snapshot(&self) -> String {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, a)| format!("node {i}:\n{}", a.debug_snapshot()))
            .collect()
    }
}

impl NumaArena {
    /// Build a NumaArena sized for the current host. Reads
    /// `NumaTopology` + `CpuTopology`, builds one `LocalArena`
    /// per visible NUMA node, pinning its workers to that node's
    /// CPUs only when `FLYNNEL_SCHED_PIN` turns pinning on.
    ///
    /// `workers_per_node` overrides the per-node worker count;
    /// pass `None` for the default (physical cores in the node).
    pub fn new(workers_per_node: Option<usize>) -> Arc<Self> {
        let arena = Self::held(workers_per_node);
        arena.release_workers();
        arena
    }

    /// Spawns each sub-arena's first worker, which starts the others.
    pub(crate) fn release_workers(&self) {
        for node in &self.nodes {
            node.release_workers();
        }
    }

    /// [`Self::new`] with no worker spawned until
    /// [`Self::release_workers`]; see [`LocalArena::held`].
    pub(crate) fn held(workers_per_node: Option<usize>) -> Arc<Self> {
        let topo = numa_topology();
        let cpu_to_node = topo.node_of_cpu.clone();

        // Materialize all core_ids once; partition into per-node
        // sub-sets by the topology's node_of_cpu map.
        let pinning_enabled = !pin_disabled_env_local();
        let all_core_ids = if pinning_enabled {
            core_affinity::get_core_ids()
        } else {
            None
        };

        let planned = planned_node_workers(workers_per_node);
        let mut nodes: Vec<Arc<LocalArena>> = Vec::with_capacity(planned.len());
        for (node_id, &(primary_count, smt_extension)) in (0u32..).zip(planned.iter()) {
            // CPUs in this node, mapped to CoreId values when
            // pinning is enabled.
            let cpus_in_node: Vec<u32> = topo.cpus_in_node(node_id);
            let node_cpu_set: Option<Vec<core_affinity::CoreId>> = all_core_ids.as_ref().map(|ids| {
                cpus_in_node
                    .iter()
                    .filter_map(|&cpu| ids.get(cpu as usize).copied())
                    .collect()
            });

            nodes.push(LocalArena::held(
                primary_count,
                smt_extension,
                node_cpu_set,
            ));
        }

        Arc::new(Self {
            nodes,
            cpu_to_node,
            cross_node_rotor: AtomicU64::new(0),
        })
    }

    /// Number of sub-arenas (= number of NUMA nodes). 1 on
    /// single-NUMA hosts.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Request a K_gating migration in every sub-arena: one store per
    /// sub-arena, which each worker applies to its own deques the next
    /// time it goes idle (see [`LocalArena::migrate_all_workers_k_gating`]).
    /// Per-op cost on pushes, pops and steals is unchanged.
    pub fn migrate_all_workers_k_gating(&self, gating: super::k_gating::KGating) {
        for arena in &self.nodes {
            arena.migrate_all_workers_k_gating(gating);
        }
    }

    /// Sum the burst-vs-single profile across every worker in
    /// every sub-arena. Returns the global burst ratio in
    /// `[0.0, 1.0]`.
    pub fn global_burst_ratio(&self) -> f32 {
        let mut bursts: u64 = 0;
        let mut singles: u64 = 0;
        for arena in &self.nodes {
            for w in arena.worker_stats() {
                use core::sync::atomic::Ordering;
                bursts = bursts.saturating_add(w.burst_pushes.load(Ordering::Relaxed));
                singles = singles.saturating_add(w.single_pushes.load(Ordering::Relaxed));
            }
        }
        let total = bursts + singles;
        if total == 0 {
            0.5
        } else {
            (bursts as f32) / (total as f32)
        }
    }

    /// Every worker thread across all nodes, primaries and SMT
    /// siblings together.
    ///
    /// This counts the siblings whether or not they are awake, and
    /// they are parked unless a dispatch with `use_smt` is in flight.
    ///
    /// Under the default worker sizing there are none to count: the
    /// per-node worker count defaults to the node's logical threads,
    /// and [`Self::new`] spawns an SMT extension only when the
    /// primaries do not already cover them, so primaries equal logical
    /// threads and this equals [`Self::primary_workers`].
    ///
    /// The two diverge when the primaries are fewer than the logical
    /// threads, which is `FLYNNEL_SCHED_PHYSICAL_ONLY=on`,
    /// `FLYNNEL_SCHED_SMT=off`, or an explicit `FLYNNEL_SCHED_WORKERS`
    /// below the logical count. There a 12-primary arena on a 24-thread
    /// host reads 24 here while 12 threads run, and a caller sizing
    /// work to threads that will execute wants
    /// [`Self::primary_workers`].
    pub fn total_workers(&self) -> usize {
        self.nodes.iter().map(|a| a.worker_count()).sum()
    }

    /// The always-active workers across all nodes: one per physical
    /// core under the default sizing, excluding the SMT siblings that
    /// park unless a `use_smt` dispatch wakes them.
    pub fn primary_workers(&self) -> usize {
        self.nodes.iter().map(|a| a.primary_count()).sum()
    }

    /// The SMT-sibling workers across all nodes, which are parked
    /// unless an active SMT request keeps them awake. Zero on a host
    /// without SMT, and zero when the primaries already cover every
    /// logical thread.
    pub fn smt_extension_workers(&self) -> usize {
        self.nodes.iter().map(|a| a.smt_extension_count()).sum()
    }

    /// The workers on the sub-arena the calling thread belongs to.
    ///
    /// This is the population a fan-out dispatched from this thread
    /// can use on its own node, and it is the count the mailbox
    /// gates compare against: a worker's `ctx.sleep` covers its own
    /// node's workers, not the box's. Equal to
    /// [`Self::total_workers`] when there is one node, and smaller on
    /// a multi-socket host, where a caller sizing a fan-out to
    /// `total_workers` names threads its node does not own.
    pub fn local_worker_count(&self) -> usize {
        self.nodes[self.resolve_node_idx(None)].worker_count()
    }

    /// Which mailboxes on the calling thread's own node still hold
    /// work, by index.
    ///
    /// For finding where the work of a dispatch that has stopped making
    /// progress went. A mailbox is drained only by its own worker, so
    /// an index here while every worker is parked names work that
    /// peer-steal cannot see; an empty result says the remaining
    /// work is somewhere a thief could have taken, or that none
    /// remains and something else is blocking the caller.
    ///
    /// One node, because a fan-out gets to the workers of the node it
    /// was dispatched from, which is the same population
    /// [`Self::local_worker_count`] reports and the mailbox gates
    /// compare against.
    ///
    /// Reads `is_empty` on each ring and nothing else. No dispatch
    /// path calls this, so it adds nothing to one.
    pub fn mailbox_census(&self) -> Vec<usize> {
        self.nodes[self.resolve_node_idx(None)].mailbox_census()
    }

    /// Which mailboxes still hold work on every node, by node index and
    /// then mailbox index.
    ///
    /// For the same use as [`Self::mailbox_census`], read from a
    /// thread that is not the one that dispatched. A watchdog or a
    /// harness thread resolves to its own node, which need not be the
    /// node a stalled fan-out ran on, and a census of the wrong node
    /// reports an empty list that reads as a finding. Every node cannot
    /// be the wrong one.
    ///
    /// Prefer [`Self::mailbox_census`] when the caller is the thread
    /// that dispatched, where the one node's list is all it needs and
    /// the node index is noise.
    pub fn mailbox_census_by_node(&self) -> Vec<Vec<usize>> {
        self.nodes.iter().map(|node| node.mailbox_census()).collect()
    }

    /// Which workers each node's sleep coordinator has parked, by node
    /// index and then worker index.
    ///
    /// The companion to [`Self::mailbox_census_by_node`], read the
    /// same way and for the same reason: from a thread that did not
    /// dispatch, every node is read because the right one is not
    /// known. An index present in both a node's lists is a worker
    /// parked on top of work only it can take.
    pub fn parked_census_by_node(&self) -> Vec<Vec<usize>> {
        self.nodes.iter().map(|node| node.parked_census()).collect()
    }

    /// Iterate every per-worker stats handle across every node.
    /// Used by [`crate::sched::split_observer`] to compute pool-
    /// wide steal pressure.
    pub fn iter_worker_stats(&self) -> impl Iterator<Item = &Arc<super::arena_local::WorkerStats>> {
        self.nodes.iter().flat_map(|a| a.worker_stats().iter())
    }

    /// Acquire one SMT request across every sub-arena, returning
    /// a `Vec<SmtGuard>` whose drop releases each per-node
    /// request. Workers on every node's LocalArena that are
    /// SMT-siblings will unpark and join the work-stealing loop
    /// while the guards are held.
    ///
    /// Cost: one atomic fetch_add per node + unpark of each
    /// sibling parker on the 0->1 edge per node. Sub-microsecond
    /// for single-NUMA hosts.
    pub fn acquire_smt(&self) -> Vec<super::arena_local::SmtGuard> {
        self.nodes.iter().map(|n| n.acquire_smt()).collect()
    }

    /// Single-NUMA fast path for [`Self::acquire_smt`]. Returns
    /// `Some(guard)` on hosts with exactly one NUMA node (the common
    /// case for desktop/laptop hardware and single-socket servers).
    /// Multi-node hosts return `None` so the caller falls through to
    /// the allocating `Vec<SmtGuard>` path.
    ///
    /// Avoids the per-external-dispatch `Vec::with_capacity` +
    /// `.collect()` allocation on the SMT-on path. The `Vec` allocation
    /// is ~32 bytes per call; for SMT-on workloads under criterion's
    /// 30k iterations per cell that compounds to ~1.5ms of pure
    /// allocator overhead per bench cell. The fast path returns the
    /// `SmtGuard` on the caller's stack instead.
    #[inline]
    pub fn try_acquire_smt_single(&self) -> Option<super::arena_local::SmtGuard> {
        if self.nodes.len() == 1 {
            Some(self.nodes[0].acquire_smt())
        } else {
            None
        }
    }

    /// Whether this arena has exactly one NUMA sub-arena. Single-NUMA
    /// hosts can use the fast paths on accessors like
    /// [`Self::try_acquire_smt_single`].
    #[inline]
    pub fn is_single_numa(&self) -> bool {
        self.nodes.len() == 1
    }

    /// Return an `Arc<LocalArena>` clone for the only NUMA sub-arena
    /// when the host is single-NUMA. Returns `None` on multi-NUMA
    /// hosts. Used by external_dispatch to acquire the per-node
    /// arena handle needed for `with_external_worker_ctx`.
    #[inline]
    pub fn single_node_arc(&self) -> Option<Arc<super::arena_local::LocalArena>> {
        if self.nodes.len() == 1 {
            Some(Arc::clone(&self.nodes[0]))
        } else {
            None
        }
    }

    /// Whether a dispatch from outside the pool whose plan is not in the
    /// background is running on any node: one sub-arena's slot word and
    /// count read per node.
    #[inline]
    pub(crate) fn foreground_held(&self) -> bool {
        self.nodes.iter().any(|node| node.sleep.foreground_held())
    }

    /// Resolve a `numa_hint` (or the caller's local node) to the
    /// matching `Arc<LocalArena>`. Always returns a valid Arc: a hint
    /// of `None`, `NUMA_NODE_LOCAL` or past the last node resolves to
    /// the calling thread's node. Used by external_dispatch on
    /// multi-NUMA hosts.
    #[inline]
    pub fn node_arc(&self, node_hint: Option<u32>) -> Arc<super::arena_local::LocalArena> {
        Arc::clone(&self.nodes[self.resolve_node_idx(node_hint)])
    }

    /// Resolve a node id (or [`NUMA_NODE_LOCAL`]) to a sub-arena
    /// index. `NUMA_NODE_LOCAL`, `None` and an id past the last node
    /// resolve to the calling thread's node.
    fn resolve_node_idx(&self, node_hint: Option<u32>) -> usize {
        match node_hint {
            Some(n) if n != NUMA_NODE_LOCAL && (n as usize) < self.nodes.len() => n as usize,
            _ => current_thread_node_idx(&self.cpu_to_node, self.nodes.len()),
        }
    }

    /// Submit a [`JobRef`] to the caller's current-node sub-arena.
    /// If `node_hint` is set, routes to that node instead, or to the
    /// calling thread's node when the hint is past the last one.
    ///
    /// # Safety
    ///
    /// Same as [`LocalArena::submit`]: the underlying job's
    /// captured state must remain valid until the job runs.
    pub(crate) unsafe fn submit(&self, job: JobRef, node_hint: Option<u32>) {
        let idx = self.resolve_node_idx(node_hint);
        // SAFETY: this function's `# Safety` clause forwards
        // the captured-state-validity precondition straight to
        // `LocalArena::submit`, which has the same contract.
        unsafe { self.nodes[idx].submit(job) };
    }

    /// Try to find and execute one job. Prefers the caller's
    /// local node; falls back to cross-node probes rotating
    /// through the remaining nodes.
    pub fn try_run_one(&self, rng_state: &mut u64) -> bool {
        let local_idx = current_thread_node_idx(&self.cpu_to_node, self.nodes.len());
        if self.nodes[local_idx].try_run_one(rng_state) {
            return true;
        }
        // Cross-node fallback: walk remaining nodes starting at
        // a rotor offset so different waiters probe different
        // nodes first.
        if self.nodes.len() <= 1 {
            return false;
        }
        let rotor = self.cross_node_rotor.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
            as usize
            % (self.nodes.len() - 1);
        for offset in 0..self.nodes.len() - 1 {
            let candidate = (local_idx + 1 + (rotor + offset) % (self.nodes.len() - 1))
                % self.nodes.len();
            if candidate == local_idx {
                continue;
            }
            // Try cross-node injector steal directly (avoid
            // recursive try_run_one which would also do peer
            // steals on the remote node - we want only the
            // injector / leader-eligible path here).
            if let Steal::Success(job) = self.nodes[candidate].injector_view().steal() {
                // SAFETY: `JobRef::execute` requires the
                // captured-state pointer to remain valid until
                // the call returns; the producer that pushed
                // the job into the injector upholds that
                // contract via its own `# Safety` clause on
                // `LocalArena::submit`.
                unsafe { job.execute() };
                return true;
            }
        }
        false
    }
}

/// Read `FLYNNEL_SCHED_PIN` once (mirrors the same env probe in
/// `arena_local::pin_disabled_env`). Default is pinning disabled;
/// pass `FLYNNEL_SCHED_PIN=on` to opt in. See arena_local for the
/// full rationale (bench-driven).
fn pin_disabled_env_local() -> bool {
    static CACHE: crate::sched::set_once::FlagOnce = crate::sched::set_once::FlagOnce::new();
    CACHE.get_or_find(|| {
        match std::env::var("FLYNNEL_SCHED_PIN") {
            Ok(v) => {
                let v = v.to_ascii_lowercase();
                if v == "on" || v == "1" || v == "true" {
                    false // pinning enabled
                } else {
                    true
                }
            }
            Err(_) => true, // Default: pinning disabled
        }
    })
}

/// Map the current thread's logical CPU to a node-index, clamped
/// to `n_nodes - 1`.
fn current_thread_node_idx(cpu_to_node: &[u32], n_nodes: usize) -> usize {
    let cpu = current_thread_cpu();
    let n = cpu_to_node.get(cpu).copied().unwrap_or(0) as usize;
    n.min(n_nodes.saturating_sub(1))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    use crate::foundation::Variant;
    use crate::sched::job::{NUMA_HINT_ANY, StackJob};
    use crate::sched::latch::CoreLatch;

    /// How long a test waits for the pool. Miri interprets every step.
    const PATIENCE: Duration = Duration::from_secs(if cfg!(miri) { 600 } else { 10 });

    #[test]
    fn numa_arena_collapses_to_single_arena_on_single_numa_host() {
        // On this single-NUMA Zen+ R7 2700 host (numa_topology()
        // reports num_nodes = 1), NumaArena should produce one
        // sub-arena.
        let a = NumaArena::new(Some(4));
        assert_eq!(a.node_count(), numa_topology().num_nodes as usize);
        assert!(a.total_workers() >= 1);
    }

    #[test]
    fn numa_arena_submit_runs_job() {
        let arena = NumaArena::new(Some(2));
        let counter = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&counter);
        let job = StackJob::new(
            move |_stolen| { c.fetch_add(1, Ordering::SeqCst); },
            CoreLatch::new(),
        );
        unsafe {
            let r = job.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful);
            arena.submit(r, None);
        }
        let deadline = Instant::now() + PATIENCE;
        while !job.latch.is_set() {
            if Instant::now() > deadline {
                panic!("NumaArena job did not complete within {PATIENCE:?}");
            }
            std::thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        drop(arena);
    }

    #[test]
    fn numa_arena_submit_many_completes() {
        const N: u32 = if cfg!(miri) { 16 } else { 128 };
        let arena = NumaArena::new(Some(2));
        let counter = Arc::new(AtomicU32::new(0));
        let jobs: Vec<_> = (0..N)
            .map(|_| {
                let c = Arc::clone(&counter);
                StackJob::new(
                    move |_stolen| { c.fetch_add(1, Ordering::SeqCst); },
                    CoreLatch::new(),
                )
            })
            .collect();
        for j in &jobs {
            unsafe { arena.submit(j.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful), None) };
        }
        let deadline = Instant::now() + PATIENCE;
        loop {
            let pending = jobs.iter().filter(|j| !j.latch.is_set()).count();
            if pending == 0 { break; }
            if Instant::now() > deadline {
                panic!("only {}/{N} jobs completed within {PATIENCE:?}", N as usize - pending);
            }
            std::thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), N);
        drop(arena);
    }

    #[test]
    fn numa_arena_node_hint_oob_clamps_to_local() {
        // Passing a node hint that exceeds num_nodes routes to
        // the caller's current node instead of panicking.
        let arena = NumaArena::new(Some(2));
        let counter = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&counter);
        let job = StackJob::new(
            move |_stolen| { c.fetch_add(1, Ordering::SeqCst); },
            CoreLatch::new(),
        );
        unsafe {
            arena.submit(
                job.as_job_ref(2, NUMA_HINT_ANY, Variant::Faithful),
                Some(99), // out-of-range
            );
        }
        let deadline = Instant::now() + PATIENCE;
        while !job.latch.is_set() {
            if Instant::now() > deadline {
                panic!("OOB node-hint job did not complete");
            }
            std::thread::yield_now();
        }
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        drop(arena);
    }

    #[test]
    fn numa_arena_try_run_one_returns_false_when_empty() {
        let arena = NumaArena::new(Some(2));
        let mut rng = 0x9E37_79B9_7F4A_7C15;
        assert!(!arena.try_run_one(&mut rng),
            "try_run_one must return false when no work pending");
        drop(arena);
    }

    /// The three worker counts agree, and the primaries are the count
    /// a caller sizing to physical cores needs.
    ///
    /// A caller wanting one worker per physical core has only
    /// `total_workers` to use unless the primaries are exposed
    /// too, and on an SMT host that count is the parked siblings as
    /// well. A consumer gated a kernel on `total_workers() <= 16`,
    /// read 24 on a twelve-core host, and never ran the kernel.
    #[test]
    fn worker_counts_split_primaries_from_smt_siblings() {
        let arena = NumaArena::new(Some(2));
        let total = arena.total_workers();
        let primary = arena.primary_workers();
        let smt = arena.smt_extension_workers();

        assert_eq!(
            primary + smt,
            total,
            "primaries {primary} plus siblings {smt} must account for \
             every one of the {total} workers"
        );
        assert!(primary > 0, "an arena with no always-active worker runs nothing");
        assert!(
            primary <= total,
            "primaries {primary} cannot exceed the {total} threads spawned"
        );
        // Two per node was requested above, so the primaries are that
        // many per node however the host's SMT is configured.
        assert_eq!(
            primary,
            2 * arena.node_count(),
            "an explicit workers_per_node sets the primary count per node"
        );
        drop(arena);
    }

    /// A processor with eight cores of two threads and four cores of one,
    /// and one whose 24 cores have one thread each.
    #[test]
    fn a_node_gets_a_worker_for_each_core_and_no_more_siblings_than_processors() {
        let two_kinds = crate::cpu_info::CpuInfo {
            logical_threads: 20,
            smt_threads_per_core: 2,
            smt_threads_log2: 1,
            physical_cores: 12,
            ..*crate::cpu_info::cpu_info()
        };
        assert_eq!(node_workers(&two_kinds, 20, None), (12, 8));
        assert_eq!(node_workers(&two_kinds, 20, Some(4)), (4, 4));
        assert_eq!(node_workers(&two_kinds, 20, Some(16)), (16, 4));
        assert_eq!(node_workers(&two_kinds, 20, Some(20)), (20, 0));

        let one_thread = crate::cpu_info::CpuInfo {
            logical_threads: 24,
            smt_threads_per_core: 1,
            smt_threads_log2: 0,
            physical_cores: 24,
            ..two_kinds
        };
        assert_eq!(node_workers(&one_thread, 24, None), (24, 0));
        assert_eq!(node_workers(&one_thread, 24, Some(4)), (4, 0));
    }

    /// One node's workers are a share of the box's, and the whole of
    /// them when there is one node.
    ///
    /// `cooperative_join_n`'s Auto arm and the mailbox gates it routes
    /// to must read the same population, or the arm offers the mailbox
    /// path a fan-out that path will demote.
    #[test]
    fn local_worker_count_is_one_node_of_the_total() {
        let arena = NumaArena::new(Some(2));
        let total = arena.total_workers();
        let local = arena.local_worker_count();

        assert!(local > 0, "the calling thread's node runs no workers");
        assert!(
            local <= total,
            "one node's {local} workers cannot exceed the {total} across every node"
        );
        if arena.node_count() == 1 {
            assert_eq!(
                local, total,
                "with one node that node has every worker"
            );
        }
        drop(arena);
    }
}
