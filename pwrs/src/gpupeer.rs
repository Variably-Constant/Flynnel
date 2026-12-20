//! The GPU as a peer of the scheduler, and what bounds a piece of its
//! work.
//!
//! # What is bound here so far
//!
//! The watchdog reading, which is the one thing in this family a caller
//! needs before a peer exists and can get on a host that has no card at
//! all. Everything else in the family - the peer itself, its lanes and
//! tickets, waves, resident and wide ops, the VRAM pool, L2
//! persistence, the mirror buffers and the linear algebra - waits on a
//! live peer and lands in later slices.
//!
//! # Why the watchdog comes first
//!
//! On Windows, timeout detection and recovery resets a device whose
//! work runs too long, and the peer's poller is a bounded-quantum
//! kernel precisely so it stays under that bound. A caller sizing any
//! piece of device work is sizing it against this number, and on a host
//! whose TDR level is zero there is no number to size against. That is
//! a fact about the machine, not about a peer, so it is readable
//! without one.

use crate::delegated::Delegated;

use pwrs::prelude::*;

use flynnel::gpu_peer::linalg::{
    self, JacobiShape as CrateJacobiShape, LinalgMethod as CrateLinalgMethod,
};
use flynnel::gpu_peer::wave::Frontier as CrateFrontier;
use flynnel::gpu_peer::wave::plan::{Imbalance, PlanInputs, plan as plan_wave};
use flynnel::gpu_peer::watchdog::{self, DriverModel as CrateDriverModel};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, GpuPeerError};

use crate::host::arg_err;
use crate::validate::{a_finite_cost, above_zero_u32, at_least_one_generation};

/// How a device's driver presents it, which decides whether the
/// watchdog covers it.
#[psenum(name = "Flynnel.DriverModel")]
#[derive(Clone, Copy, Default)]
pub enum DriverModelKind {
    /// The model could not be read. Treated as covered, because only a
    /// Tcc reading rules the watchdog out and guessing the other way
    /// ends in a device reset.
    #[default]
    Unknown,
    /// Windows Display Driver Model, which the watchdog covers.
    Wddm,
    /// Tesla Compute Cluster, which the watchdog does not cover.
    Tcc,
    /// Microsoft Compute Driver Model, which the watchdog covers.
    Mcdm,
}

impl From<CrateDriverModel> for DriverModelKind {
    fn from(m: CrateDriverModel) -> Self {
        match m {
            CrateDriverModel::Wddm => DriverModelKind::Wddm,
            CrateDriverModel::Tcc => DriverModelKind::Tcc,
            CrateDriverModel::Mcdm => DriverModelKind::Mcdm,
        }
    }
}

/// The watchdog that applies to one device, and what was read to decide
/// it.
#[psclass(name = "Flynnel.PeerWatchdog")]
#[derive(Clone, Default)]
pub struct PeerWatchdog {
    /// The CUDA device ordinal this row describes.
    pub ordinal: u32,
    /// Whether a watchdog applies at all. False means no bound: on a
    /// Tcc device, at TDR level zero, or on a platform with no
    /// equivalent.
    pub applies: bool,
    /// How long one piece of device work may run before the device is
    /// reset. Null when nothing applies, which is not the same as zero.
    pub delay_ns: Option<u64>,
    /// The same bound in seconds, null on the same terms.
    pub delay_seconds: Option<f64>,
    /// The driver model as the device reported it.
    pub driver_model: DriverModelKind,
    /// Whether that model was read or guessed. False means the read
    /// failed and the row's model column is Unknown; the device is
    /// still treated as covered.
    pub driver_model_known: bool,
    /// Why the read failed, when it did.
    pub driver_model_problem: Option<String>,
    /// Everything that was read and what each read returned, including
    /// the reads that failed. This is the column to quote when a bound
    /// looks wrong, because it names which of the two reads decided it.
    pub basis: String,
}

/// Reads which watchdog bounds a piece of work on one GPU, and what was
/// read to decide it.
///
/// On Windows this is the timeout detection and recovery setting: the
/// driver model says whether the device is covered, and the registry
/// says for how long. Both are read from the host rather than assumed.
/// No other platform has an equivalent, and there the answer is that
/// nothing applies.
///
/// Applies false is a real answer with three causes, and Basis says
/// which: a Tcc device is outside the watchdog, TDR level zero turns
/// detection off, and a platform without TDR has no watchdog to read.
///
/// Where a read fails the device is treated as covered and the
/// documented two second delay is taken. That direction is deliberate:
/// a watchdog that is present and treated as absent ends in a device
/// reset, while one treated as present only shortens slices. Basis
/// names every failed read so a bound taken this way is never mistaken
/// for one that was measured.
///
/// This needs no peer and no CUDA context. It does load NVML once per
/// device to read the driver model, which costs tens of milliseconds;
/// the reading is cached for the life of the process, because neither
/// the hardware nor the driver configuration can change under a running
/// process.
///
/// # Examples
///
/// `Get-FlynnelPeerWatchdog`
///
/// `Get-FlynnelPeerWatchdog -Ordinal 1 | Select-Object Applies, DelaySeconds, Basis`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelPeerWatchdog",
    alias = "Get-FlyPeerWatchdog",
    output = ["Flynnel.PeerWatchdog"]
)]
#[derive(Default)]
pub struct GetFlynnelPeerWatchdog {
    /// Which CUDA device to read. The first one when unset.
    #[param(position = 0)]
    pub ordinal: Option<u32>,
}

/// The watchdog row for one device, shared by Get-FlynnelPeerWatchdog
/// and the Flynnel drive's `peer\watchdog` leaf so the two cannot
/// describe it differently.
pub(crate) fn watchdog_row(ordinal: u32) -> PeerWatchdog {
    let (model, state) = watchdog::detect_with_model(ordinal as usize);
    let (kind, known, problem) = match model {
        Ok(m) => (DriverModelKind::from(m), true, None),
        Err(err) => (DriverModelKind::Unknown, false, Some(err)),
    };
    PeerWatchdog {
        ordinal,
        applies: state.applies(),
        delay_ns: state.delay_ns,
        delay_seconds: state.delay_ns.map(|ns| ns as f64 / 1_000_000_000.0),
        driver_model: kind,
        driver_model_known: known,
        driver_model_problem: problem,
        basis: state.basis,
    }
}

impl Cmdlet for GetFlynnelPeerWatchdog {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        ps.write(watchdog_row(self.ordinal.unwrap_or(0)))
    }
}

// ---------------------------------------------------------------------
// The wave planner
// ---------------------------------------------------------------------

/// How a wave keeps its frontier.
#[psenum(name = "Flynnel.Frontier")]
#[derive(Clone, Copy, Default)]
pub enum FrontierKind {
    /// One frontier across the team, fixed by a barrier every
    /// generation. Load stays even and each generation waits for its
    /// slowest block.
    #[default]
    Global,
    /// One frontier per block, met and dealt out evenly every so many
    /// generations.
    Partition,
}

/// The frontier a wave should keep, and what the model prices it at.
#[psclass(name = "Flynnel.WavePlan")]
#[derive(Clone, Default)]
pub struct WavePlan {
    /// How the frontier is kept.
    pub frontier: FrontierKind,
    /// Generations between rebalances. Null on a global frontier,
    /// which has none, and also on a partition the model says should
    /// never rebalance, which is a different answer; RebalancesAtAll
    /// separates them.
    pub rebalance_every: Option<u32>,
    /// Whether the chosen plan rebalances at all.
    pub rebalances_at_all: bool,
    /// What the model expects the chosen frontier to cost per
    /// generation.
    pub cost_per_generation_ns: f64,
    /// What it expects a global frontier to cost per generation, which
    /// is the barrier. Carried beside the chosen cost so the margin is
    /// readable without a second call.
    pub global_cost_ns: f64,
    /// How much cheaper the chosen frontier is than a global one. Zero
    /// when the plan is global.
    pub saving_ns: f64,
    /// Blocks in the team the plan was chosen for.
    pub width: u32,
    /// Whether an imbalance was supplied. False means the plan is
    /// global because nothing has been observed yet, not because a
    /// global frontier won a comparison.
    pub imbalance_supplied: bool,
}

/// Chooses how a wave should keep its frontier, from what the device
/// costs and what an earlier run observed.
///
/// Two costs trade against each other. A global frontier pays a barrier
/// every generation and idles no block. A partition pays a rebalance
/// once every so many generations and idles blocks in between as their
/// frontiers diverge; one that never rebalances pays nothing and idles
/// until the divergence reaches the team width.
///
/// With no imbalance supplied the answer is a global frontier, and
/// ImbalanceSupplied false says that is because nothing has been
/// observed rather than because a comparison chose it. A wave run that
/// way records the imbalance the next plan needs.
///
/// This is the cost model alone. It launches nothing, needs no peer and
/// no device, and answers the same on a host with no card: the costs
/// are arguments. Measure them on the machine that will run the wave
/// and pass them here.
///
/// # Examples
///
/// `Get-FlynnelWavePlan -Width 32 -BarrierNs 4000 -GenerationNs 90000`
///
/// `Get-FlynnelWavePlan -Width 32 -BarrierNs 4000 -GenerationNs 90000
///     -ImbalancePerMille 1800 -ImbalanceOverGenerations 8`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelWavePlan",
    alias = "Get-FlyWavePlan",
    output = ["Flynnel.WavePlan"]
)]
#[derive(Default)]
pub struct GetFlynnelWavePlan {
    /// Blocks in the team.
    #[param(mandatory, position = 0, validate_with = above_zero_u32)]
    pub width: u32,
    /// What one cross-block barrier costs at this width.
    #[param(mandatory, position = 1, validate_with = a_finite_cost)]
    pub barrier_ns: f64,
    /// What one generation of the program takes.
    #[param(mandatory, position = 2, validate_with = a_finite_cost)]
    pub generation_ns: f64,
    /// A rebalance's fixed cost, apart from the ids it moves.
    #[param]
    pub rebalance_fixed_ns: Option<f64>,
    /// What moving one pending id through staging costs at a
    /// rebalance.
    #[param]
    pub copy_ns_per_id: Option<f64>,
    /// Ids typically pending when a rebalance happens.
    #[param]
    pub pending_ids: Option<f64>,
    /// The largest block's frontier over the mean on an earlier run, in
    /// thousandths, where 1000 is balanced. Without it the plan is
    /// global.
    #[param]
    pub imbalance_per_mille: Option<u32>,
    /// Generations of independent growth that imbalance accumulated
    /// over. One for a global frontier's per-generation share.
    #[param(validate_with = at_least_one_generation)]
    pub imbalance_over_generations: Option<u32>,
}

impl Cmdlet for GetFlynnelWavePlan {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        // An imbalance is a pair and half of one is not a reading. A
        // per-mille with no generation count would silently become one
        // generation, which prices a divergence as growing far faster
        // than it was observed to.
        let imbalance = match (self.imbalance_per_mille, self.imbalance_over_generations) {
            (Some(per_mille), Some(over_generations)) => {
                Some(Imbalance {
                    per_mille,
                    over_generations,
                })
            }
            (None, None) => None,
            _ => {
                return Err(arg_err(
                    "an imbalance needs both ImbalancePerMille and ImbalanceOverGenerations; \
                     a ratio without the generations it grew over does not price a divergence",
                )
                .terminating());
            }
        };

        let inputs = PlanInputs {
            width: self.width,
            barrier_ns: self.barrier_ns,
            rebalance_fixed_ns: self.rebalance_fixed_ns.unwrap_or(0.0),
            copy_ns_per_id: self.copy_ns_per_id.unwrap_or(0.0),
            pending_ids: self.pending_ids.unwrap_or(0.0),
            generation_ns: self.generation_ns,
            imbalance,
        };
        let chosen = plan_wave(&inputs);
        let (kind, every) = match chosen.frontier {
            CrateFrontier::Global => (FrontierKind::Global, None),
            CrateFrontier::Partition { rebalance_every } => (
                FrontierKind::Partition,
                rebalance_every.map(|n| n.get()),
            ),
        };
        ps.write(WavePlan {
            frontier: kind,
            rebalance_every: every,
            rebalances_at_all: every.is_some(),
            cost_per_generation_ns: chosen.cost_per_generation_ns,
            global_cost_ns: chosen.global_cost_ns,
            saving_ns: (chosen.global_cost_ns - chosen.cost_per_generation_ns).max(0.0),
            width: self.width,
            imbalance_supplied: imbalance.is_some(),
        })
    }
}

// ---------------------------------------------------------------------
// The peer's lifecycle
// ---------------------------------------------------------------------

/// The one peer this process holds.
///
/// One rather than a table, because a peer owns a device context, a
/// mapped region and a resident kernel, and two of them on one device
/// contend for all three. `Get-FlynnelGpuPeer` means the live one, and
/// there is only ever a live one. A call that finds another runspace's
/// call holding it hands its own to the peer's thread, which runs it
/// after the one before it, and waits for its own answer.
static PEER: Delegated<Option<Running>> = Delegated::new(None, "flynnel-module-gpu-peer");

/// Peers started in this process, so each one's handles carry a number
/// no later peer reuses.
static EPOCHS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The running peer and what this module holds against it.
///
/// The crate's tickets and resident handles are plain values with no
/// peer of their own, and nothing returns a resident block to the pool
/// when its handle is dropped. So the module keeps every buffer, wave and
/// mirror it hands out here, frees each exactly once, and drops them all
/// with the peer; every object it writes carries the epoch, and a call
/// naming one from an earlier peer is refused.
pub(crate) struct Running {
    pub(crate) peer: GpuPeer,
    pub(crate) epoch: u64,
    /// The team width the peer was asked for, so a clamped width is
    /// reported as a clamp rather than as the only number there is.
    requested_blocks: u32,
    /// The device it was started on. The peer does not report it, and
    /// the watchdog that bounds its work is read per device.
    ordinal: u32,
    block_bytes: usize,
    next_id: u64,
    residents: Vec<(u64, flynnel::gpu_peer::ResidentHandle)>,
    semaphores: Vec<(u64, flynnel::gpu_peer::ExternalSemaphore)>,
    waves: Vec<(u64, flynnel::gpu_peer::wave::Wave)>,
    mirrors: Vec<(u64, flynnel::gpu_peer::hybrid::MirrorBuf)>,
    wide_kernels: Vec<(u64, flynnel::gpu_peer::WideKernel)>,
    /// Whether a wide launch was queued without a wait since the wide stream
    /// was last waited on.
    wide_queued: bool,
    /// Per lane, the sequence numbers submitted through this module and
    /// not yet reaped, oldest first.
    outstanding: Vec<std::collections::VecDeque<u32>>,
    /// The linear-algebra kernels, loaded on first use.
    linalg: Option<flynnel::gpu_peer::linalg::LinalgKernels>,
    /// The Ozaki GEMM kernels, loaded on first use.
    ozaki: Option<flynnel::gpu_peer::ozaki::OzakiKernels>,
}

impl Running {
    fn new(peer: GpuPeer, block_bytes: u32, requested_blocks: u32, ordinal: u32) -> Self {
        let lanes = peer.geometry().lanes as usize;
        Self {
            peer,
            epoch: EPOCHS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            requested_blocks,
            ordinal,
            block_bytes: block_bytes as usize,
            next_id: 1,
            residents: Vec::new(),
            semaphores: Vec::new(),
            waves: Vec::new(),
            mirrors: Vec::new(),
            wide_kernels: Vec::new(),
            wide_queued: false,
            outstanding: (0..lanes).map(|_| std::collections::VecDeque::new()).collect(),
            linalg: None,
            ozaki: None,
        }
    }

    fn take_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Bytes in one resident block.
    pub(crate) fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// The most a slot-path copy moves: one block, and a slot's payload
    /// less the eight-byte block and count header.
    pub(crate) fn slot_copy_max(&self) -> usize {
        let payload = self.peer.geometry().payload_max();
        self.block_bytes.min(payload.saturating_sub(8))
    }

    pub(crate) fn outstanding_push(&mut self, t: flynnel::gpu_peer::Ticket) {
        if let Some(q) = self.outstanding.get_mut(t.lane as usize) {
            q.push_back(t.seq);
        }
    }

    /// Refuses a ticket that is not its lane's oldest outstanding one,
    /// naming the one that is.
    pub(crate) fn check_oldest(&self, t: flynnel::gpu_peer::Ticket) -> PsResult<()> {
        let Some(q) = self.outstanding.get(t.lane as usize) else {
            return Err(arg_err(format!(
                "lane {} does not exist; the peer has {}",
                t.lane,
                self.outstanding.len()
            ))
            .terminating());
        };
        match q.front() {
            Some(&oldest) if oldest == t.seq => Ok(()),
            Some(&oldest) => Err(arg_err(format!(
                "lane {} reaps in submission order and its oldest outstanding ticket is seq \
                 {oldest}; wait on that one before seq {}",
                t.lane, t.seq
            ))
            .terminating()),
            None => Err(arg_err(format!(
                "lane {} has no outstanding ticket at seq {}; it was waited on already or was \
                 not submitted through this module",
                t.lane, t.seq
            ))
            .terminating()),
        }
    }

    pub(crate) fn outstanding_pop(&mut self, t: flynnel::gpu_peer::Ticket) {
        if let Some(q) = self.outstanding.get_mut(t.lane as usize)
            && q.front() == Some(&t.seq)
        {
            q.pop_front();
        }
    }

    pub(crate) fn outstanding_total(&self) -> usize {
        self.outstanding.iter().map(std::collections::VecDeque::len).sum()
    }

    pub(crate) fn lane_rows(&self) -> Vec<crate::gpuops::GpuLane> {
        (0..self.outstanding.len() as u32)
            .map(|lane| {
                let q = &self.outstanding[lane as usize];
                crate::gpuops::GpuLane {
                    lane,
                    team_size: self.peer.lane_team_size(lane).unwrap_or(0),
                    outstanding: q.len() as u32,
                    oldest_seq: q.front().copied(),
                }
            })
            .collect()
    }

    pub(crate) fn register_resident(
        &mut self,
        handle: flynnel::gpu_peer::ResidentHandle,
        through_slot: bool,
        shared: bool,
    ) -> crate::gpuops::GpuResident {
        let id = self.take_id();
        self.residents.push((id, handle));
        crate::gpuops::GpuResident {
            epoch: self.epoch,
            id,
            lane: handle.lane(),
            bytes: handle.len() as u64,
            through_slot,
            imported: handle.is_imported(),
            shared,
            recipe_op: None,
        }
    }

    pub(crate) fn register_semaphore(
        &mut self,
        semaphore: flynnel::gpu_peer::ExternalSemaphore,
        kind: crate::gpuops::GpuSemaphoreHandleKind,
    ) -> crate::gpuops::GpuSemaphore {
        let id = self.take_id();
        self.semaphores.push((id, semaphore));
        crate::gpuops::GpuSemaphore { epoch: self.epoch, id, kind }
    }

    /// The peer and a held semaphore, both lent at once.
    pub(crate) fn peer_and_semaphore(
        &self,
        id: u64,
    ) -> PsResult<(&GpuPeer, &flynnel::gpu_peer::ExternalSemaphore)> {
        let semaphore = self
            .semaphores
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, s)| s)
            .ok_or_else(|| gone("semaphore", id))?;
        Ok((&self.peer, semaphore))
    }

    pub(crate) fn take_semaphore(&mut self, id: u64) -> PsResult<flynnel::gpu_peer::ExternalSemaphore> {
        let at = self
            .semaphores
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("semaphore", id))?;
        Ok(self.semaphores.swap_remove(at).1)
    }

    pub(crate) fn resident(&self, id: u64) -> PsResult<flynnel::gpu_peer::ResidentHandle> {
        self.residents
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, h)| *h)
            .ok_or_else(|| gone("resident buffer", id))
    }

    pub(crate) fn take_resident(&mut self, id: u64) -> PsResult<flynnel::gpu_peer::ResidentHandle> {
        let at = self
            .residents
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("resident buffer", id))?;
        Ok(self.residents.swap_remove(at).1)
    }

    pub(crate) fn register_wave(
        &mut self,
        wave: flynnel::gpu_peer::wave::Wave,
    ) -> crate::gpuops::GpuWave {
        let id = self.take_id();
        let row = self.wave_row(id, &wave);
        self.waves.push((id, wave));
        row
    }

    fn wave_row(&self, id: u64, wave: &flynnel::gpu_peer::wave::Wave) -> crate::gpuops::GpuWave {
        let layout = wave.layout();
        crate::gpuops::GpuWave {
            epoch: self.epoch,
            id,
            lane: wave.handle().lane(),
            width: layout.width,
            id_capacity: layout.id_capacity,
            rob_capacity: layout.rob_capacity,
            arena_bytes: layout.arena_bytes,
            total_bytes: layout.total_bytes,
            budget_ns: wave.budget_ns(),
            watchdog_basis: wave.watchdog_basis().map(str::to_string),
        }
    }

    /// Every wave held, as New-FlynnelGpuWave wrote it.
    pub(crate) fn wave_rows(&self) -> Vec<crate::gpuops::GpuWave> {
        self.waves.iter().map(|(id, w)| self.wave_row(*id, w)).collect()
    }

    pub(crate) fn wave(&self, id: u64) -> PsResult<flynnel::gpu_peer::wave::Wave> {
        self.waves
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, w)| w.clone())
            .ok_or_else(|| gone("wave", id))
    }

    /// Runs a slice of a held wave through a user op. The held wave keeps
    /// the ticket, so its host pushes and reports wait until it retires.
    pub(crate) fn submit_wave(&mut self, id: u64, op: u32, args: &[u8]) -> PsResult<flynnel::gpu_peer::Ticket> {
        let wave = self
            .waves
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, w)| w)
            .ok_or_else(|| gone("wave", id))?;
        self.peer.submit_wave(wave, op, args).map_err(peer_err)
    }

    pub(crate) fn take_wave(&mut self, id: u64) -> PsResult<flynnel::gpu_peer::wave::Wave> {
        let at = self
            .waves
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("wave", id))?;
        Ok(self.waves.swap_remove(at).1)
    }

    pub(crate) fn register_mirror(
        &mut self,
        mirror: flynnel::gpu_peer::hybrid::MirrorBuf,
        bytes: usize,
    ) -> crate::gpuops::GpuMirror {
        let id = self.take_id();
        let row = crate::gpuops::GpuMirror {
            epoch: self.epoch,
            id,
            bytes: bytes as u64,
            state: crate::gpuops::MirrorStateKind::Host,
        };
        self.mirrors.push((id, mirror));
        row
    }

    pub(crate) fn peer_and_mirror(
        &mut self,
        id: u64,
    ) -> PsResult<(&mut GpuPeer, &mut flynnel::gpu_peer::hybrid::MirrorBuf)> {
        let at = self
            .mirrors
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("mirror", id))?;
        Ok((&mut self.peer, &mut self.mirrors[at].1))
    }

    /// The peer and its linear-algebra kernels, loading the kernels on
    /// first use. Two fields, so the peer can be lent mutably beside them.
    pub(crate) fn peer_and_linalg(
        &mut self,
    ) -> PsResult<(&mut GpuPeer, &flynnel::gpu_peer::linalg::LinalgKernels)> {
        if self.linalg.is_none() {
            self.linalg =
                Some(flynnel::gpu_peer::linalg::LinalgKernels::load(&self.peer).map_err(peer_err)?);
        }
        let kernels = self.linalg.as_ref().expect("loaded above");
        Ok((&mut self.peer, kernels))
    }

    /// The peer and its Ozaki kernels, loading the kernels on first use.
    pub(crate) fn peer_and_ozaki(
        &mut self,
    ) -> PsResult<(&mut GpuPeer, &flynnel::gpu_peer::ozaki::OzakiKernels)> {
        if self.ozaki.is_none() {
            self.ozaki =
                Some(flynnel::gpu_peer::ozaki::OzakiKernels::load(&self.peer).map_err(peer_err)?);
        }
        let kernels = self.ozaki.as_ref().expect("loaded above");
        Ok((&mut self.peer, kernels))
    }

    pub(crate) fn take_mirror(&mut self, id: u64) -> PsResult<flynnel::gpu_peer::hybrid::MirrorBuf> {
        let at = self
            .mirrors
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("mirror", id))?;
        Ok(self.mirrors.swap_remove(at).1)
    }

    pub(crate) fn register_wide_kernel(
        &mut self,
        kernel: flynnel::gpu_peer::WideKernel,
        entry: String,
    ) -> crate::gpuwide::GpuWideKernel {
        let id = self.take_id();
        self.wide_kernels.push((id, kernel));
        crate::gpuwide::GpuWideKernel { epoch: self.epoch, id, entry }
    }

    /// Refuses a wide kernel the registry does not hold.
    pub(crate) fn wide_kernel_held(&self, id: u64) -> PsResult<()> {
        if self.wide_kernels.iter().any(|(i, _)| *i == id) {
            Ok(())
        } else {
            Err(gone("wide kernel", id))
        }
    }

    pub(crate) fn take_wide_kernel(&mut self, id: u64) -> PsResult<flynnel::gpu_peer::WideKernel> {
        let at = self
            .wide_kernels
            .iter()
            .position(|(i, _)| *i == id)
            .ok_or_else(|| gone("wide kernel", id))?;
        Ok(self.wide_kernels.swap_remove(at).1)
    }

    /// Launches a held wide kernel over device addresses and u32 scalars,
    /// queued only when `queue_only`, waited for otherwise.
    pub(crate) fn launch_wide(
        &mut self,
        id: u64,
        grid_blocks: u32,
        block_threads: u32,
        addresses: &[u64],
        scalars: &[u32],
        queue_only: bool,
    ) -> PsResult<()> {
        let kernel = self
            .wide_kernels
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, k)| k)
            .ok_or_else(|| gone("wide kernel", id))?;
        if queue_only {
            self.peer
                .launch_wide_async(kernel, grid_blocks, block_threads, addresses, scalars)
                .map_err(peer_err)?;
            self.wide_queued = true;
        } else {
            self.peer
                .launch_wide(kernel, grid_blocks, block_threads, addresses, scalars)
                .map_err(peer_err)?;
            self.wide_queued = false;
        }
        Ok(())
    }

    /// Waits for every wide launch queued so far.
    pub(crate) fn wait_wide(&mut self) -> PsResult<()> {
        self.peer.sync_wide().map_err(peer_err)?;
        self.wide_queued = false;
        Ok(())
    }

    /// Waits for the wide launches queued without a wait, when there are any,
    /// before a call that frees or copies what they may still be using.
    pub(crate) fn settle_wide(&mut self) -> PsResult<()> {
        if self.wide_queued {
            self.wait_wide()?;
        }
        Ok(())
    }
}

/// The refusal for a handle the registry no longer holds.
fn gone(what: &str, id: u64) -> PsError {
    arg_err(format!(
        "{what} {id} is not held by the running peer: it was removed already, or belongs to a \
         peer since removed"
    ))
    .terminating()
}

/// Runs `f` against the running peer with its context bound to the
/// thread `f` runs on, or refuses when no peer runs.
///
/// `f` runs on the calling thread when no other call holds the peer, and
/// on the peer's thread, after the call holding it, when one does. A
/// long wait or a linear algebra call therefore runs ahead of
/// Get-FlynnelGpuPeer and the drive's peer leaves called meanwhile.
pub(crate) fn with_running<R, F>(f: F) -> PsResult<R>
where
    F: FnOnce(&mut Running) -> PsResult<R> + Send,
    R: Send,
{
    with_slot(move |slot| {
        let Some(run) = slot.as_mut() else {
            return Err(PsError::new(
                ErrorCategory::ResourceUnavailable,
                "FlynnelGpuPeer",
                "no GPU peer is running in this process; New-FlynnelGpuPeer starts one",
            )
            .terminating());
        };
        run.peer.context().bind_to_thread().map_err(|e| {
            PsError::new(
                ErrorCategory::DeviceError,
                "FlynnelGpuPeer",
                format!("binding the peer's device context to this thread: {e:?}"),
            )
            .terminating()
        })?;
        f(run)
    })
}

/// Runs `f` against the peer slot, running peer or not, on the calling
/// thread or the peer's thread as [`with_running`] does.
///
/// A panic in `f` reaches the caller and leaves the slot as the panic
/// left it: the panic happened beside the peer, not inside it, and
/// refusing every later call would strand a device context with nothing
/// able to release it.
pub(crate) fn with_slot<R, F>(f: F) -> R
where
    F: FnOnce(&mut Option<Running>) -> R + Send,
    R: Send,
{
    PEER.with(f)
}

/// A peer error as an error record, with the category that matches what
/// went wrong rather than one category for the family.
pub(crate) fn peer_err(err: GpuPeerError) -> PsError {
    let category = match &err {
        GpuPeerError::NoDevice(_) | GpuPeerError::Unavailable(_) => ErrorCategory::DeviceError,
        GpuPeerError::Driver(_) => ErrorCategory::NotSpecified,
        GpuPeerError::Io(_) => ErrorCategory::WriteError,
        GpuPeerError::PayloadTooLarge { .. } | GpuPeerError::ReapOutOfOrder { .. } => {
            ErrorCategory::InvalidArgument
        }
        GpuPeerError::Timeout => ErrorCategory::OperationTimeout,
    };
    PsError::new(category, "FlynnelGpuPeer", err.to_string()).terminating()
}

/// What a peer is built from.
#[psclass(name = "Flynnel.GpuPeerConfig")]
#[derive(Clone)]
pub struct PeerConfig {
    /// Backing file for the shared region. Empty means a per-process
    /// file in the temp directory, removed when the peer goes. A fixed
    /// path is what makes the region attachable by another process.
    pub region_path: String,
    /// Lanes, each served by its own consumer.
    pub lanes: u32,
    /// Slot size in bytes, including the sixteen byte descriptor.
    pub slot_bytes: u32,
    /// Ring depth per lane.
    pub slots_per_lane: u32,
    /// How long one resident quantum runs before it exits. This is the
    /// number the watchdog bounds, so Get-FlynnelPeerWatchdog is what
    /// says whether a value is safe on this host.
    pub quantum_ns: u64,
    /// How long rank zero waits for the rest of its block team before
    /// retiring the slot. Read only when BlocksPerLane is above one.
    pub barrier_deadline_ns: u64,
    /// The gap between two of a waiting block's clock reads at and past
    /// which the wait leaves the gap out of its deadline as a pause of
    /// the whole context: rank zero's team wait and a wave's waits. Zero
    /// counts every gap.
    pub pause_cutoff_ns: u64,
    /// Idle time after which a resident quantum parks.
    pub idle_exit_ns: u64,
    /// Which CUDA device.
    pub device_ordinal: u32,
    /// Bytes of device memory per resident block.
    pub vram_block_bytes: u32,
    /// Resident blocks. Zero disables the pool.
    pub vram_blocks: u32,
    /// Allocate a pool over 256 MiB as compressible memory too, where the
    /// device supports it.
    pub compress_large_pool: bool,
    /// Blocks serving each lane. One keeps a lane on a single
    /// multiprocessor; above one a lane is worked by a team and a
    /// single doorbell spreads across the device. The peer clamps this
    /// to the device's multiprocessor count at init and reports the
    /// size it actually ran.
    pub blocks_per_lane: u32,
    /// Blocks serving each lane individually, one entry per lane, for
    /// a peer whose lanes run teams of different widths. Empty runs
    /// every lane at BlocksPerLane.
    pub lane_teams: Vec<u32>,
    /// User ops as CUDA C source, composed with the poller when the peer
    /// starts. Empty composes none from source.
    pub user_ops_cuda: String,
    /// NVRTC options for that source, passed verbatim.
    pub user_ops_nvrtc_options: Vec<String>,
    /// User ops as PTX built ahead of time, one module to an entry, which
    /// the driver links with the poller.
    pub user_ops_ptx: Vec<String>,
    /// User ops as relocatable native code built ahead of time, one object
    /// to an entry (a cubin, or a fatbinary of cubins), which the driver
    /// links with the poller and which nothing compiles when the peer
    /// starts.
    pub user_ops_native: Vec<Vec<u8>>,
}

impl Default for PeerConfig {
    fn default() -> Self {
        // Taken from the crate's own default rather than restated, so
        // the two cannot drift.
        let d = GpuPeerConfig::default();
        Self {
            region_path: String::new(),
            lanes: d.lanes,
            slot_bytes: d.slot_bytes,
            slots_per_lane: d.slots_per_lane,
            quantum_ns: d.quantum_ns,
            barrier_deadline_ns: d.barrier_deadline_ns,
            pause_cutoff_ns: d.pause_cutoff_ns,
            idle_exit_ns: d.idle_exit_ns,
            device_ordinal: d.device_ordinal as u32,
            vram_block_bytes: d.vram_block_bytes,
            vram_blocks: d.vram_blocks,
            compress_large_pool: d.compress_large_pool,
            blocks_per_lane: d.blocks_per_lane,
            lane_teams: d.lane_teams.clone(),
            user_ops_cuda: String::new(),
            user_ops_nvrtc_options: Vec::new(),
            user_ops_ptx: Vec::new(),
            user_ops_native: Vec::new(),
        }
    }
}

/// Statics of `Flynnel.GpuPeerConfig`.
#[psmethods]
impl PeerConfig {
    /// Builds peer settings as New-FlynnelGpuPeerConfig does, through the
    /// same code, starting at the crate's own defaults: so
    /// `[Flynnel.GpuPeerConfig]::new()` is the default config and not
    /// one of zeros.
    ///
    /// Every argument is optional and in the cmdlet's parameter order,
    /// and an omitted one keeps its default, so one `new` answers every
    /// arity. It refuses what the cmdlet refuses: no lanes, a LaneTeams
    /// list whose length is not the lane count, and user ops given in more
    /// than one of source, PTX and native code.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        region_path: Option<String>,
        lanes: Option<u32>,
        slot_bytes: Option<u32>,
        slots_per_lane: Option<u32>,
        quantum_ns: Option<u64>,
        barrier_deadline_ns: Option<u64>,
        idle_exit_ns: Option<u64>,
        device_ordinal: Option<u32>,
        vram_block_bytes: Option<u32>,
        vram_blocks: Option<u32>,
        blocks_per_lane: Option<u32>,
        lane_teams: Option<Vec<u32>>,
        compress_large_pool: Option<bool>,
        pause_cutoff_ns: Option<u64>,
        user_ops_cuda: Option<String>,
        user_ops_nvrtc_options: Option<Vec<String>>,
        user_ops_ptx: Option<Vec<String>>,
        user_ops_native: Option<Vec<Vec<u8>>>,
    ) -> PsResult<PeerConfig> {
        let mut c = PeerConfig::default();
        if let Some(v) = user_ops_native {
            c.user_ops_native = v;
        }
        if let Some(v) = pause_cutoff_ns {
            c.pause_cutoff_ns = v;
        }
        if let Some(v) = user_ops_cuda {
            c.user_ops_cuda = v;
        }
        if let Some(v) = user_ops_nvrtc_options {
            c.user_ops_nvrtc_options = v;
        }
        if let Some(v) = user_ops_ptx {
            c.user_ops_ptx = v;
        }
        if let Some(v) = region_path {
            c.region_path = v;
        }
        if let Some(v) = lanes {
            c.lanes = v;
        }
        if let Some(v) = slot_bytes {
            c.slot_bytes = v;
        }
        if let Some(v) = slots_per_lane {
            c.slots_per_lane = v;
        }
        if let Some(v) = quantum_ns {
            c.quantum_ns = v;
        }
        if let Some(v) = barrier_deadline_ns {
            c.barrier_deadline_ns = v;
        }
        if let Some(v) = idle_exit_ns {
            c.idle_exit_ns = v;
        }
        if let Some(v) = device_ordinal {
            c.device_ordinal = v;
        }
        if let Some(v) = vram_block_bytes {
            c.vram_block_bytes = v;
        }
        if let Some(v) = vram_blocks {
            c.vram_blocks = v;
        }
        if let Some(v) = blocks_per_lane {
            c.blocks_per_lane = v;
        }
        if let Some(v) = lane_teams {
            c.lane_teams = v;
        }
        if let Some(v) = compress_large_pool {
            c.compress_large_pool = v;
        }
        if c.lanes == 0 {
            return Err(arg_err("Lanes must be above zero").terminating());
        }
        // Refused here rather than at init, because init's refusal
        // arrives after a device context has been made and torn down.
        if !c.lane_teams.is_empty() && c.lane_teams.len() != c.lanes as usize {
            return Err(arg_err(format!(
                "LaneTeams has {} entries and Lanes is {}; a per-lane team width needs one \
                 entry for every lane",
                c.lane_teams.len(),
                c.lanes
            ))
            .terminating());
        }
        let user_op_forms = usize::from(!c.user_ops_cuda.is_empty())
            + usize::from(!c.user_ops_ptx.is_empty())
            + usize::from(!c.user_ops_native.is_empty());
        if user_op_forms > 1 {
            return Err(arg_err(
                "UserOpsCuda, UserOpsPtx and UserOpsNative each define the peer's one flynnel_user_op \
                 hook, so a config takes only one of them",
            )
            .terminating());
        }
        Ok(c)
    }
}

impl PeerConfig {
    fn to_crate(&self) -> GpuPeerConfig {
        GpuPeerConfig {
            region_path: if self.region_path.is_empty() {
                None
            } else {
                Some(std::path::PathBuf::from(&self.region_path))
            },
            lanes: self.lanes,
            slot_bytes: self.slot_bytes,
            slots_per_lane: self.slots_per_lane,
            quantum_ns: self.quantum_ns,
            barrier_deadline_ns: self.barrier_deadline_ns,
            pause_cutoff_ns: self.pause_cutoff_ns,
            idle_exit_ns: self.idle_exit_ns,
            device_ordinal: self.device_ordinal as usize,
            vram_block_bytes: self.vram_block_bytes,
            vram_blocks: self.vram_blocks,
            compress_large_pool: self.compress_large_pool,
            blocks_per_lane: self.blocks_per_lane,
            lane_teams: self.lane_teams.clone(),
            user_ops_cuda: if self.user_ops_cuda.is_empty() {
                None
            } else {
                Some(self.user_ops_cuda.clone())
            },
            user_ops_nvrtc_options: self.user_ops_nvrtc_options.clone(),
            user_ops_ptx: self.user_ops_ptx.clone(),
            user_ops_native: self.user_ops_native.clone(),
        }
    }
}

/// Builds the settings a peer is created from, starting at the crate's
/// own defaults.
///
/// Every parameter is optional and an omitted one keeps the default, so
/// a config differing in one field is one parameter rather than thirteen.
///
/// UserOpsCuda, UserOpsPtx or UserOpsNative gives the peer its one
/// flynnel_user_op hook,
/// which Submit-FlynnelGpuOp -UserOp, Submit-FlynnelGpuWave and
/// New-FlynnelGpuRecipe reach. The text goes to the driver as it stands: a
/// kernel with a bad address faults the device, one that never returns trips
/// the driver's watchdog, and either can take the peer down with it. Source
/// needs the NVRTC library on the host when the peer starts.
///
/// # Examples
///
/// `New-FlynnelGpuPeerConfig`
///
/// `New-FlynnelGpuPeerConfig -Lanes 8 -VramBlocks 64 -VramBlockBytes 1048576`
///
/// `New-FlynnelGpuPeerConfig -UserOpsCuda $source -UserOpsNvrtcOption '--fmad=false'`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuPeerConfig",
    alias = "New-FlyGpuPeerConfig",
    output = ["Flynnel.GpuPeerConfig"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuPeerConfig {
    /// A fixed path for the region, so another process can attach it.
    #[param]
    pub region_path: Option<String>,
    /// Lanes in the region, each served by its own consumer.
    #[param(validate_with = above_zero_u32)]
    pub lanes: Option<u32>,
    /// Slot size in bytes.
    #[param]
    pub slot_bytes: Option<u32>,
    /// Ring depth per lane.
    #[param]
    pub slots_per_lane: Option<u32>,
    /// How long one resident quantum runs before it exits. The
    /// watchdog is what bounds this, so Get-FlynnelPeerWatchdog says
    /// whether a value is safe here.
    #[param]
    pub quantum_ns: Option<u64>,
    /// How long rank zero waits for the rest of its block team before
    /// retiring the slot. Read only when BlocksPerLane is above one.
    #[param]
    pub barrier_deadline_ns: Option<u64>,
    /// Idle time before a quantum parks.
    #[param]
    pub idle_exit_ns: Option<u64>,
    /// CUDA device ordinal.
    #[param]
    pub device_ordinal: Option<u32>,
    /// Bytes per resident block.
    #[param]
    pub vram_block_bytes: Option<u32>,
    /// Resident blocks; zero disables the pool.
    #[param]
    pub vram_blocks: Option<u32>,
    /// Blocks serving each lane. The peer clamps this to the device's
    /// multiprocessor count and reports the width it ran.
    #[param]
    pub blocks_per_lane: Option<u32>,
    /// Blocks per lane individually, one entry per lane.
    #[param]
    pub lane_teams: Option<Vec<u32>>,
    /// Allocate a pool over 256 MiB as compressible memory too, where the
    /// device supports it.
    #[param]
    pub compress_large_pool: bool,
    /// The gap between two of a waiting block's clock reads at and past
    /// which the wait leaves the gap out of its deadline as a pause of the
    /// whole context. Zero counts every gap.
    #[param]
    pub pause_cutoff_ns: Option<u64>,
    /// User ops as CUDA C source defining flynnel_user_op, composed with
    /// the poller when the peer starts.
    #[param]
    pub user_ops_cuda: Option<String>,
    /// NVRTC options for that source, passed verbatim, such as --fmad=false
    /// for arithmetic bit-exact with a host that does not fuse multiply-adds.
    #[param]
    pub user_ops_nvrtc_option: Option<Vec<String>>,
    /// User ops as PTX built ahead of time, one module to an entry, which
    /// the driver links with the poller and which needs no NVRTC. Goes in
    /// place of UserOpsCuda.
    #[param]
    pub user_ops_ptx: Option<Vec<String>>,
    /// User ops as relocatable native code built ahead of time, one object
    /// to an entry: a cubin, or a fatbinary of cubins, built with -rdc=true
    /// and -maxrregcount=80, such as [System.IO.File]::ReadAllBytes of
    /// nvcc's output. The driver links them with the poller, and nothing
    /// compiles them when the peer starts. Goes in place of UserOpsCuda and
    /// UserOpsPtx.
    #[param]
    pub user_ops_native: Option<Vec<Vec<u8>>>,
}

impl Cmdlet for NewFlynnelGpuPeerConfig {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let c = PeerConfig::new(
            self.region_path.take(),
            self.lanes,
            self.slot_bytes,
            self.slots_per_lane,
            self.quantum_ns,
            self.barrier_deadline_ns,
            self.idle_exit_ns,
            self.device_ordinal,
            self.vram_block_bytes,
            self.vram_blocks,
            self.blocks_per_lane,
            self.lane_teams.take(),
            self.compress_large_pool.then_some(true),
            self.pause_cutoff_ns,
            self.user_ops_cuda.take(),
            self.user_ops_nvrtc_option.take(),
            self.user_ops_ptx.take(),
            self.user_ops_native.take(),
        )?;
        ps.write(c)
    }
}

/// The live peer, and what it measured about this host when it started.
#[psclass(name = "Flynnel.GpuPeer")]
#[derive(Clone, Default)]
pub struct PeerRow {
    /// Whether a peer is running in this process. False means every
    /// other column is empty rather than describing one.
    pub running: bool,
    /// Lanes the region was built with.
    pub lanes: u32,
    /// Slot size in bytes.
    pub slot_bytes: u32,
    /// Ring depth per lane.
    pub slots_per_lane: u32,
    /// Blocks actually serving a lane, after the peer clamped the
    /// requested width to the device's multiprocessor count. Below
    /// BlocksPerLaneRequested means the clamp fired.
    pub team_size: u32,
    /// Blocks per lane the config asked for.
    pub blocks_per_lane_requested: u32,
    /// Whether the peer narrowed the team. A team wider than the
    /// device loses ranks at its barrier, so the clamp is a correction
    /// rather than a preference.
    pub team_narrowed: bool,
    /// Whether starting the peer replaced a CUDA context the caller
    /// had built. The peer works on the device primary context, so a
    /// consumer holding its own finds its launches on the primary one
    /// after this.
    pub displaced_foreign_context: bool,
    /// Free blocks in the resident pool.
    pub pool_free_blocks: u32,
    /// Blocks in the resident pool. Zero means the pool is disabled,
    /// which is a setting rather than an exhausted pool.
    pub pool_total_blocks: u32,
    /// Whether the resident pool is generic compressible memory.
    pub pool_compressed: bool,
    /// Doorbell round trip, minimum observed at init.
    pub rtt_min_ns: u64,
    /// Doorbell round trip, median at init.
    pub rtt_median_ns: u64,
    /// Doorbell round trip, 99th percentile at init.
    pub rtt_p99_ns: u64,
    /// One-way visibility bound.
    pub one_way_ns: u64,
    /// Cross-device clock alignment error.
    pub clock_err_ns: u64,
    /// Kernel launch and synchronize baseline, median at init.
    pub launch_ns: u64,
    /// Whether the doorbell handshake completed and was measured.
    pub doorbell_ok: bool,
    /// Whether init served the host's stored record rather than measured.
    pub calibration_served: bool,
    /// The stored record's launch median, nanoseconds; null when the host
    /// held no record for this device.
    pub stored_launch_ns: Option<u64>,
    /// The stored record's round-trip median, nanoseconds.
    pub stored_rtt_median_ns: Option<u64>,
    /// The probe's launch median, nanoseconds; null when no probe ran.
    pub probe_launch_ns: Option<u64>,
    /// The probe's round-trip median, nanoseconds; null when none was
    /// taken.
    pub probe_rtt_median_ns: Option<u64>,
    /// Which peer this is, counting from one in this process. Every
    /// ticket, buffer, wave and mirror the peer hands out carries it.
    pub epoch: u64,
    /// Whether Suspend-FlynnelGpuPoller has paused the poller.
    pub poller_paused: bool,
    /// Team barriers whose deadline expired since the peer started. Zero
    /// at a team size of one.
    pub barrier_expiries: u32,
    /// The deepest a lane's ring stood at one of those expiries.
    pub barrier_depth_max: u32,
    /// The longest rank zero waited at a team barrier that assembled,
    /// nanoseconds. Zero at a team size of one.
    pub barrier_wait_max_ns: u32,
    /// Gaps in rank zero's team waits that the deadline left out as
    /// pauses of the whole context since the peer started. Zero at a team
    /// size of one.
    pub barrier_pauses: u32,
    /// Composed user-op modules this process has compiled.
    pub user_op_compiles: u64,
    /// Whether this peer composed user ops, from UserOpsCuda, UserOpsPtx or
    /// UserOpsNative.
    pub user_ops: bool,
}

/// The row for a live peer, or the empty row when there is none.
fn peer_row(slot: &Option<Running>) -> PeerRow {
    let Some(run) = slot else {
        return PeerRow::default();
    };
    let requested = run.requested_blocks;
    let peer = &run.peer;
    let (barrier_expiries, barrier_depth_max) = peer.barrier_stalls();
    let g = peer.geometry();
    let c = peer.calibration();
    let origin = peer.calibration_origin();
    let (free, total) = peer.pool_stats();
    let team = peer.team_size();
    PeerRow {
        running: true,
        lanes: g.lanes,
        slot_bytes: g.slot_bytes,
        slots_per_lane: g.slots_per_lane,
        team_size: team,
        blocks_per_lane_requested: requested,
        team_narrowed: requested > 0 && team < requested,
        displaced_foreign_context: peer.displaced_foreign_context(),
        pool_free_blocks: free as u32,
        pool_total_blocks: total,
        pool_compressed: peer.pool_compressed(),
        rtt_min_ns: c.rtt_min_ns,
        rtt_median_ns: c.rtt_median_ns,
        rtt_p99_ns: c.rtt_p99_ns,
        one_way_ns: c.one_way_ns,
        clock_err_ns: c.clock_err_ns,
        launch_ns: c.launch_ns,
        doorbell_ok: c.doorbell_ok,
        calibration_served: origin.served,
        stored_launch_ns: origin.stored_launch_ns,
        stored_rtt_median_ns: origin.stored_rtt_median_ns,
        probe_launch_ns: origin.probe_launch_ns,
        probe_rtt_median_ns: origin.probe_rtt_median_ns,
        epoch: run.epoch,
        poller_paused: peer.poller_paused(),
        barrier_expiries,
        barrier_depth_max,
        barrier_wait_max_ns: peer.barrier_wait_max_ns(),
        barrier_pauses: peer.barrier_pauses(),
        user_op_compiles: GpuPeer::user_ops_compiles(),
        user_ops: peer.user_ops_composed(),
    }
}

/// Reads the peer this process is running, or says there is none.
///
/// Running false is a row, never an absent one: a script asking whether
/// a peer exists has to get an answer it can branch on.
///
/// Every timing column was measured when the peer started and is not
/// re-measured by this call. They describe the host as it was at init:
/// the doorbell round trip, the cross-device clock error, the visibility
/// bound derived from them, and the launch baseline. When
/// CalibrationServed is true they are the host's stored record.
///
/// # Examples
///
/// `Get-FlynnelGpuPeer`
///
/// `if ((Get-FlynnelGpuPeer).Running) { Submit-FlynnelGpuOp ... }`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelGpuPeer",
    alias = "Get-FlyGpuPeer",
    output = ["Flynnel.GpuPeer"]
)]
#[derive(Default)]
pub struct GetFlynnelGpuPeer {}

impl Cmdlet for GetFlynnelGpuPeer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let row = with_slot(|slot| peer_row(slot));
        ps.write(row)
    }
}

/// The running peer's lane rows, for the drive's `peer\lanes` leaf, or
/// None when no peer runs.
pub(crate) fn running_lane_rows() -> Option<Vec<crate::gpuops::GpuLane>> {
    with_slot(|slot| slot.as_ref().map(Running::lane_rows))
}

/// The waves the running peer holds, for the drive's `peer\waves`
/// level, or None when no peer runs.
pub(crate) fn running_wave_rows() -> Option<Vec<crate::gpuops::GpuWave>> {
    with_slot(|slot| slot.as_ref().map(Running::wave_rows))
}

/// Whether a peer is running, for the Flynnel drive's peer level.
///
/// Separate from the row because the drive asks the question far more
/// often than it needs the answer: enumerating a container, testing a
/// path and checking a leaf all ask, and building a full row to
/// answer a boolean would read the calibration and the pool each
/// time.
pub(crate) fn peer_is_running() -> bool {
    with_slot(|slot| slot.is_some())
}

/// The running peer's row, or None when none is, so the drive's
/// `peer\summary` leaf answers the same object Get-FlynnelGpuPeer
/// writes rather than a second rendering of it.
pub(crate) fn running_peer_row() -> Option<PeerRow> {
    with_slot(|slot| if slot.is_none() { None } else { Some(peer_row(slot)) })
}

/// The watchdog row for the running peer's device, or None when no
/// peer runs, so the drive's `peer\watchdog` leaf answers the object
/// Get-FlynnelPeerWatchdog writes for that device.
pub(crate) fn running_peer_watchdog_row() -> Option<PeerWatchdog> {
    // The ordinal is the running peer's own, so a peer torn down and
    // restarted on another device cannot pair one peer's presence with
    // the other's device. The reading itself runs after the slot is let
    // go, because its first call per device loads NVML.
    let ordinal = with_slot(|slot| slot.as_ref().map(|run| run.ordinal))?;
    Some(watchdog_row(ordinal))
}

/// Starts the GPU peer: maps the shared region, registers it with the
/// driver, launches the resident poller and calibrates this host.
///
/// One peer per process. A peer owns a device context, a mapped region
/// and a resident kernel, and a second one on the same device would
/// contend for all three, so a call made while one is running is
/// refused and says so. Remove-FlynnelGpuPeer tears the running one
/// down first.
///
/// A host with no loadable CUDA driver is refused before anything is
/// created. That order matters: the check is made against the driver's
/// own loadability rather than by attempting the call and catching
/// what comes back, because the failing shape this family has already
/// had once was a CUDA entry point reached before the driver was known
/// to be there.
///
/// Starting a peer makes the device primary context current on the
/// calling thread. A consumer that built its own context finds its
/// later launches on the primary one instead, and the row says so
/// through DisplacedForeignContext rather than leaving it to be
/// discovered at a launch far from the cause.
///
/// The team width is clamped to the device's multiprocessor count,
/// because a team wider than the device loses ranks at its barrier.
/// TeamSize is what ran and TeamNarrowed says whether the clamp fired.
///
/// # Examples
///
/// `New-FlynnelGpuPeer`
///
/// `New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 8)`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuPeer",
    alias = "New-FlyGpuPeer",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuPeer"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuPeer {
    /// The settings to start with. The defaults when unset.
    #[param(position = 0)]
    pub config: Option<PeerConfig>,
}

impl Cmdlet for NewFlynnelGpuPeer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        #[expect(
            clippy::manual_unwrap_or_default,
            reason = "an absent Config is the crate's defaults by the parameter's contract, and the \
                      match says so where a default substitution would read as a swallowed value"
        )]
        let config = match self.config.take() {
            Some(c) => c,
            None => PeerConfig::default(),
        };
        with_slot(|slot| can_start(slot))?;
        let action = format!("start one on device {}", config.device_ordinal);
        if !ps.should_process("this process's GPU peer", &action)? {
            return Ok(());
        }
        // The row is built inside and written after: the next command in
        // the pipeline runs on this thread, and one that reaches the peer
        // while this call still held it would wait for an answer this call
        // gives only once it returns.
        let row = with_slot(move |slot| -> PsResult<PeerRow> {
            can_start(slot)?;
            let requested = config.blocks_per_lane;
            let ordinal = config.device_ordinal;
            let peer = GpuPeer::init(config.to_crate()).map_err(peer_err)?;
            *slot = Some(Running::new(peer, config.vram_block_bytes, requested, ordinal));
            Ok(peer_row(slot))
        })?;
        ps.write(row)
    }
}

/// Refuses a start while a peer runs, or on a host with no loadable CUDA
/// driver.
fn can_start(slot: &Option<Running>) -> PsResult<()> {
    if slot.is_some() {
        return Err(PsError::new(
            ErrorCategory::ResourceExists,
            "FlynnelGpuPeer",
            "a GPU peer is already running in this process; Remove-FlynnelGpuPeer tears it down \
             first. One peer owns the device context, the mapped region and the resident kernel, \
             and a second would contend for all three",
        )
        .terminating());
    }
    if !flynnel::backend::detect::cuda_available() {
        return Err(PsError::new(
            ErrorCategory::DeviceError,
            "FlynnelGpuPeer",
            "no loadable CUDA driver on this host, so there is no device for a peer to join. \
             Get-FlynnelBackend reports what this host has",
        )
        .terminating());
    }
    Ok(())
}

/// Tears the running peer down: stops the poller, unregisters the
/// region and releases the device memory, now rather than whenever the
/// process ends.
///
/// This is the deterministic teardown, and it is a cmdlet rather than a
/// Dispose on a handle because the peer is one per process. A handle
/// released by the garbage collector would free a device context at a
/// moment nothing chose.
///
/// Removing when nothing is running is not an error. It writes false
/// and warns, so a cleanup block does not have to ask first.
///
/// # Examples
///
/// `Remove-FlynnelGpuPeer`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuPeer",
    alias = "Remove-FlyGpuPeer",
    supports_should_process,
    confirm_impact = "Medium",
    output = ["System.Boolean"]
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuPeer {}

impl Cmdlet for RemoveFlynnelGpuPeer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let running = with_slot(|slot| slot.is_some());
        let action = "tear it down, releasing its device memory now";
        if running && !ps.should_process("this process's GPU peer", action)? {
            return Ok(());
        }
        // Dropped inside the call, so a second Remove cannot find the
        // slot empty while this teardown is still running.
        let had = with_slot(|slot| {
            let had = slot.is_some();
            *slot = None;
            had
        });
        if !had {
            pwrs::warning!(ps, "no GPU peer was running, so nothing was torn down")?;
        }
        ps.write(had)
    }
}

// ---------------------------------------------------------------------
// Which linear-algebra kernel a size gets
// ---------------------------------------------------------------------

/// Which batched decomposition a call uses.
#[psenum(name = "Flynnel.LinalgMethod")]
#[derive(Clone, Copy, Default)]
pub enum LinalgMethodKind {
    /// The Jacobi kernels, with their shape chosen by size.
    #[default]
    Jacobi,
    /// Householder reduction followed by bisection on the
    /// tridiagonal.
    Bisection,
}

impl From<CrateLinalgMethod> for LinalgMethodKind {
    fn from(m: CrateLinalgMethod) -> Self {
        match m {
            CrateLinalgMethod::Jacobi => LinalgMethodKind::Jacobi,
            CrateLinalgMethod::Bisection => LinalgMethodKind::Bisection,
        }
    }
}

/// How the Jacobi kernels lay a batch out on the device.
#[psenum(name = "Flynnel.JacobiShape")]
#[derive(Clone, Copy, Default)]
pub enum JacobiShapeKind {
    /// One block of 256 threads per matrix, the matrix in shared
    /// memory, half its dimension in disjoint rotations per round.
    #[default]
    BlockPerMatrix,
    /// One thread per matrix, the matrix in local memory, swept
    /// cyclically. Only for small matrices, and only when there are
    /// enough of them to fill the device.
    ThreadPerMatrix,
}

impl From<CrateJacobiShape> for JacobiShapeKind {
    fn from(s: CrateJacobiShape) -> Self {
        match s {
            CrateJacobiShape::BlockPerMatrix => JacobiShapeKind::BlockPerMatrix,
            CrateJacobiShape::ThreadPerMatrix => JacobiShapeKind::ThreadPerMatrix,
        }
    }
}

impl From<JacobiShapeKind> for CrateJacobiShape {
    fn from(s: JacobiShapeKind) -> Self {
        match s {
            JacobiShapeKind::BlockPerMatrix => CrateJacobiShape::BlockPerMatrix,
            JacobiShapeKind::ThreadPerMatrix => CrateJacobiShape::ThreadPerMatrix,
        }
    }
}

/// Which decomposition a batched call of one size would use.
#[psenum(name = "Flynnel.LinalgOp")]
#[derive(Clone, Copy, Default)]
pub enum LinalgOpKind {
    /// Symmetric eigenvalues.
    #[default]
    Syev,
    /// Singular values.
    Gesvd,
}

/// The kernel a batched decomposition of one size would use, and the
/// bounds that decided it.
#[psclass(name = "Flynnel.LinalgChoice")]
#[derive(Clone, Default)]
pub struct LinalgChoice {
    /// The operation asked about.
    pub operation: LinalgOpKind,
    /// The matrix dimension asked about.
    pub n: u32,
    /// The batch size asked about.
    pub batch: u32,
    /// Which method this size gets.
    pub method: LinalgMethodKind,
    /// Which Jacobi layout it would get. Reported whatever the
    /// method, because a caller comparing the two wants to see the
    /// shape bisection is being chosen over.
    pub jacobi_shape: JacobiShapeKind,
    /// The dimension at or above which bisection is chosen for this
    /// operation.
    pub bisect_min_n: u32,
    /// The largest dimension these kernels handle at all. A call
    /// above it is not a slower call, it is one the kernels do not
    /// take.
    pub max_n: u32,
    /// The largest dimension the thread-per-matrix layout handles.
    pub thread_shape_max_n: u32,
    /// Matrices per unit of dimension needed before thread-per-matrix
    /// has enough of them to fill the device.
    pub thread_shape_batch_per_n: u32,
    /// Whether the dimension is inside MaxN. False means the row
    /// describes what would be chosen if it fit, and nothing here
    /// would run.
    pub within_max_n: bool,
}

/// Reads which batched kernel a decomposition of one size would use,
/// and the measured bounds that decide it.
///
/// Two families implement each decomposition: the Jacobi kernels, and
/// Householder reduction followed by bisection. Which one wins moves
/// with the matrix dimension, and the crossover differs between
/// symmetric eigenvalues and singular values, so a caller sizing a
/// batch gets a different answer for each.
///
/// The crossovers are measured rather than assumed. Bisection is
/// chosen for symmetric eigenvalues from dimension 32, where it was
/// 1.4 to 1.8 times the block Jacobi kernel, rising to 4.0 times at
/// 64; for singular values from 64, where it was 1.05 to 1.4 times,
/// and it is behind Jacobi at 32. Both were measured on an RTX 3070
/// and an RTX 5070.
///
/// The Jacobi layout is reported whatever the method, because a caller
/// weighing the two wants to see the shape bisection is being chosen
/// over. Thread-per-matrix needs both a small dimension and enough
/// matrices to fill the device; block-per-matrix takes everything
/// else.
///
/// This needs no device. The choice is a function of the sizes and of
/// figures measured when the kernels were written.
///
/// # Examples
///
/// `Get-FlynnelLinalgMethod -N 48 -Batch 1024`
///
/// `Get-FlynnelLinalgMethod -Operation Gesvd -N 48 -Batch 1024`
///
/// `8, 16, 32, 64 | ForEach-Object { Get-FlynnelLinalgMethod -N $_ -Batch 4096 } |
///     Select-Object N, Method, JacobiShape`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelLinalgMethod",
    alias = "Get-FlyLinalgMethod",
    output = ["Flynnel.LinalgChoice"]
)]
#[derive(Default)]
pub struct GetFlynnelLinalgMethod {
    /// The matrix dimension.
    #[param(mandatory, position = 0, validate_with = above_zero_u32)]
    pub n: u32,
    /// How many matrices the call carries. One when unset, which puts
    /// every size on the block layout.
    #[param(position = 1)]
    pub batch: Option<u32>,
    /// Symmetric eigenvalues or singular values. The two have
    /// different measured crossovers, so this changes the answer.
    #[param(position = 2)]
    pub operation: LinalgOpKind,
}

impl Cmdlet for GetFlynnelLinalgMethod {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let n = self.n as usize;
        let batch = self.batch.unwrap_or(1) as usize;
        let (method, bisect_min_n) = match self.operation {
            LinalgOpKind::Syev => (linalg::syev_method_for(n), linalg::SYEV_BISECT_MIN_N),
            LinalgOpKind::Gesvd => (linalg::gesvd_method_for(n), linalg::GESVD_BISECT_MIN_N),
        };
        ps.write(LinalgChoice {
            operation: self.operation,
            n: self.n,
            batch: batch as u32,
            method: LinalgMethodKind::from(method),
            jacobi_shape: JacobiShapeKind::from(linalg::jacobi_shape_for(n, batch)),
            bisect_min_n: bisect_min_n as u32,
            max_n: linalg::LINALG_MAX_N as u32,
            thread_shape_max_n: linalg::LINALG_THR_MAX_N as u32,
            thread_shape_batch_per_n: linalg::JACOBI_THREAD_SHAPE_BATCH_PER_N as u32,
            within_max_n: n <= linalg::LINALG_MAX_N,
        })
    }
}
