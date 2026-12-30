//! Bounded-quantum persistent poller lifecycle.
//!
//! The consumer kernel runs for at most a quantum (watchdog-safe on
//! display-attached GPUs), exits when idle, and is relaunched on
//! demand. Running versus parked is tracked per lane and without
//! stream queries: every exiting block bumps its own lane's
//! device-scope-atomic exit counter in the region header (exact among
//! GPU threads), so a lane whose counter has advanced by its team size
//! has fully drained and may be relaunched. Each lane is launched as
//! its own grid, so a lane inside a long op does not hold a parked
//! lane's relaunch behind it.
//!
//! A lane is never served by two teams at once, and that is the
//! property the per-lane counter exists to guarantee. The ring tail
//! advances only when an op retires (`gpu_peer.cu`, at the end of the
//! slot body), so a second team on the same lane would read the same
//! unretired slot and run it a second time. The per-lane generation
//! word catches a straggler that outlives its launch, but it cannot
//! prevent that double read on its own: a block already inside an op
//! is past the generation check until the op returns.
//!
//! Wake-from-idle therefore costs one kernel launch (the calibrated
//! `launch_ns`, ~tens of microseconds); a continuously fed queue
//! never pays it because the resident quantum keeps consuming.

use std::sync::Arc;

use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use super::{GpuPeerError, note_teardown};
use super::layout::{HDR_STOP_OFF, lane_exits_off, lane_gen_off, team_stride};
use super::region::PeerRegion;

/// Device memory a lane's block team coordinates through: one record of
/// `stride` bytes per lane (`TEAM_*` in `gpu_peer.cu`), zeroed before the
/// first launch. Rank 0 passes each slot to the rest of its team here and
/// the team reports its arrivals here, so only rank 0 reads host memory.
pub struct TeamRecords {
    base: u64,
    stride: u64,
    ctx: Arc<CudaContext>,
}

impl TeamRecords {
    /// Records for every lane, sized for the widest team, or `None` when
    /// every lane runs one block.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        lane_teams: &[u32],
    ) -> Result<Option<Self>, GpuPeerError> {
        let widest = lane_teams.iter().copied().max().unwrap_or(1);
        if widest <= 1 {
            return Ok(None);
        }
        let stride = team_stride(widest);
        let slice = stream
            .alloc_zeros::<u8>(stride as usize * lane_teams.len())
            .map_err(|e| GpuPeerError::Driver(format!("team records alloc: {e:?}")))?;
        // The poller runs on the lane streams, so the zeroing queued on
        // this one finishes before any launch reads a record.
        stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("team records zeroing: {e:?}")))?;
        Ok(Some(Self { base: slice.leak(), stride, ctx: Arc::clone(ctx) }))
    }
}

impl Drop for TeamRecords {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: `base` came from a leaked device allocation owned
            // solely by these records; freeing once at drop with the
            // context bound is the paired release.
            note_teardown("cuMemFree of the team records", unsafe { cu::cuMemFree_v2(self.base) });
        }
    }
}

pub struct Poller {
    /// One stream per lane, indexed by lane. Work on a single stream
    /// runs in sequence, so lanes share none.
    streams: Vec<Arc<CudaStream>>,
    func: CudaFunction,
    /// Quanta launched so far per lane; each entry is also that lane's
    /// current generation tag. Grown to the region's lane count on
    /// first use.
    launches: Vec<u32>,
    quantum_ns: u64,
    idle_exit_ns: u64,
    /// Resident-pool geometry passed to every quantum (base 0 = none).
    vram_base: u64,
    vram_block_bytes: u32,
    vram_blocks: u32,
    /// Blocks serving each lane, one entry per lane. Above 1, a lane is
    /// worked by a team of consecutive blocks: rank 0 owns the ring and
    /// the descriptor, every rank runs the user op over its share of the
    /// work. This is what lets a doorbell op use the whole device rather
    /// than the single SM one block occupies.
    ///
    /// Each lane is launched as its own grid at its own width, and the
    /// kernel derives a block's lane and rank from the width it was
    /// given, so lanes of different widths coexist without the kernel
    /// knowing there is more than one.
    lane_teams: Vec<u32>,
    /// How long rank 0 waits for its team before retiring the slot as
    /// incomplete. Separate from the quantum: a healthy team assembles
    /// in microseconds, so tying this to the quantum made a caller wait
    /// a quarter second before being told a team was lost.
    barrier_deadline_ns: u64,
    /// The gap in rank 0's team wait at and past which the deadline
    /// leaves the gap out as a pause of the whole context; 0 counts every
    /// gap.
    pause_cutoff_ns: u64,
    /// The lanes' team records, when any lane runs a team.
    teams: Option<TeamRecords>,
    /// While paused, the poller holds no resident quantum and
    /// `ensure_running` will not launch one - the device is left free
    /// for a heavy wide op. Cleared by `resume`.
    paused: bool,
}

impl Poller {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor mirroring the kernel's parameter list; a config struct would restate GpuPeerConfig"
    )]
    pub fn new(
        streams: Vec<Arc<CudaStream>>,
        func: CudaFunction,
        quantum_ns: u64,
        idle_exit_ns: u64,
        vram_base: u64,
        vram_block_bytes: u32,
        vram_blocks: u32,
        lane_teams: Vec<u32>,
        barrier_deadline_ns: u64,
        pause_cutoff_ns: u64,
        teams: Option<TeamRecords>,
    ) -> Self {
        Self {
            streams,
            func,
            launches: Vec::new(),
            quantum_ns,
            idle_exit_ns,
            vram_base,
            vram_block_bytes,
            vram_blocks,
            lane_teams: lane_teams.into_iter().map(|team| team.max(1)).collect(),
            barrier_deadline_ns: barrier_deadline_ns.max(1),
            pause_cutoff_ns,
            teams,
            paused: false,
        }
    }

    /// The team width `lane` runs, refused for a lane the poller was not
    /// built with rather than defaulted, because a lane with no recorded
    /// width is a lane the region and the poller disagree about.
    fn team_of(&self, lane: u32) -> Result<u32, GpuPeerError> {
        self.lane_teams
            .get(lane as usize)
            .copied()
            .ok_or(GpuPeerError::Unavailable("no team width recorded for the lane"))
    }

    /// Quanta of `lane` that have fully drained, according to that
    /// lane's exit counter.
    fn completed_launches(&self, region: &PeerRegion, lane: u32, team: u32) -> u32 {
        // Every rank of the lane's team increments the lane's own
        // counter, so a drained quantum is one exit per block of the
        // team.
        region.load_u32(lane_exits_off(lane)) / team.max(1)
    }

    /// Launch a new quantum for `lane` when none is resident on it.
    /// Callers invoke this after every submit and periodically while
    /// waiting, which closes the exit-vs-new-work race: a quantum that
    /// idled out just before a submit is simply relaunched by that
    /// submit.
    ///
    /// Lanes are launched and counted independently, so a lane inside a
    /// long op does not hold up a parked lane's relaunch. A grid serves
    /// one lane's team, and a lane never has two teams at once because
    /// its own previous team must have drained before this relaunches
    /// it.
    pub fn ensure_running(
        &mut self,
        region: &PeerRegion,
        lane: u32,
    ) -> Result<(), GpuPeerError> {
        if self.paused {
            return Ok(()); // paused so a wide op owns the device
        }
        let lane_count = region.geometry().lanes.max(1);
        if lane >= lane_count {
            return Err(GpuPeerError::Unavailable("lane beyond the region geometry"));
        }
        if self.launches.len() < lane_count as usize {
            self.launches.resize(lane_count as usize, 0);
        }
        let team = self.team_of(lane)?;
        let launched = self.launches[lane as usize];
        if self.completed_launches(region, lane, team) < launched {
            return Ok(()); // a quantum is still resident (or draining)
        }
        let generation = launched.wrapping_add(1);
        region.store_u32(lane_gen_off(lane), generation);
        region.release_fence();

        let g = region.geometry();
        let dev_base = region.dev_base();
        let lanes = g.lanes;
        let slot_bytes = g.slot_bytes;
        let slots_per_lane = g.slots_per_lane;
        let quantum = self.quantum_ns;
        let idle = self.idle_exit_ns;
        let stream = match self.streams.get(lane as usize) {
            Some(s) => Arc::clone(s),
            None => return Err(GpuPeerError::Unavailable("no stream for lane")),
        };
        let mut b = stream.launch_builder(&self.func);
        b.arg(&dev_base);
        b.arg(&lanes);
        b.arg(&slot_bytes);
        b.arg(&slots_per_lane);
        b.arg(&quantum);
        b.arg(&idle);
        b.arg(&generation);
        b.arg(&self.vram_base);
        b.arg(&self.vram_block_bytes);
        b.arg(&self.vram_blocks);
        let barrier_deadline = self.barrier_deadline_ns;
        b.arg(&barrier_deadline);
        b.arg(&team);
        b.arg(&lane);
        let (team_base, team_stride) = self.teams.as_ref().map_or((0u64, 0u64), |t| (t.base, t.stride));
        b.arg(&team_base);
        b.arg(&team_stride);
        let pause_cutoff = self.pause_cutoff_ns;
        b.arg(&pause_cutoff);
        // SAFETY: argument types match flynnel_peer_poller(u8*, u32,
        // u32, u32, u64, u64, u32, u8*, u32, u32, u64, u32, u32, u8*,
        // u64, u64); the grid is this one lane's team of consecutive blocks at
        // this lane's width, which is what the kernel's lane = lane_base +
        // blockIdx.x / blocks_per_lane assumes; dev_base is the live
        // registered mapping, vram_base the live (or absent = 0) pool, and
        // team_base the live team records, absent (0) only when every
        // lane runs one block, which is when the kernel never reads them.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (team, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| GpuPeerError::Driver(format!("poller launch: {e:?}")))?;
        // Counted only once the driver accepted the launch: a failed
        // one leaves no team to drain, and a lane whose count ran ahead
        // of its exits would never be relaunched.
        self.launches[lane as usize] = generation;
        // Push the buffered launch to the GPU now; the caller is
        // about to spin on results.
        // SAFETY: valid stream.
        match unsafe { cu::cuStreamQuery(stream.cu_stream()) } {
            cu::CUresult::CUDA_SUCCESS | cu::CUresult::CUDA_ERROR_NOT_READY => Ok(()),
            failed => Err(GpuPeerError::Driver(format!("cuStreamQuery after the poller launch: {failed:?}"))),
        }
    }

    /// Ensure every lane has a resident quantum. For callers with no
    /// single lane in view, such as a submit waiting on whichever ring
    /// drains first.
    pub fn ensure_running_all(&mut self, region: &PeerRegion) -> Result<(), GpuPeerError> {
        for lane in 0..region.geometry().lanes.max(1) {
            self.ensure_running(region, lane)?;
        }
        Ok(())
    }

    /// Quiesce the poller: force any resident quantum to exit and hold
    /// off relaunches until [`Self::resume`]. The kernel busy-polls
    /// while resident, so a live poller steals SM occupancy and L2
    /// bandwidth from a concurrent wide op; pausing it gives the whole
    /// device to that op. Syncs the stream so the exit is observed
    /// (the SMs are actually free) before returning.
    pub fn pause(&mut self, region: &PeerRegion) -> Result<(), GpuPeerError> {
        if self.paused {
            return Ok(());
        }
        region.store_u32(HDR_STOP_OFF, 1);
        region.release_fence();
        for (lane, s) in self.streams.iter().enumerate() {
            s.synchronize()
                .map_err(|e| GpuPeerError::Driver(format!("poller pause sync lane {lane}: {e:?}")))?;
        }
        // Clear the stop flag now that the quantum has drained, so a
        // later resume + relaunch starts clean.
        region.store_u32(HDR_STOP_OFF, 0);
        region.release_fence();
        self.paused = true;
        Ok(())
    }

    /// Undo [`Self::pause`]. The next submit relaunches that lane via
    /// `ensure_running`; the paused drain left every lane's exit
    /// counter matching its launch count, so each lane is eligible.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Whether the poller is currently paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Stop consumption and drain the stream. A sync failure during
    /// teardown is unactionable; the stop flag alone already ends the
    /// resident quantum.
    pub fn shutdown(&mut self, region: &PeerRegion) {
        region.store_u32(HDR_STOP_OFF, 1);
        region.release_fence();
        for (lane, s) in self.streams.iter().enumerate() {
            if let Err(e) = s.synchronize() {
                // Teardown has nothing left to try, and the stop flag
                // has already ended the resident quantum, so this is
                // reported rather than propagated.
                notice!("flynnel gpu_peer: lane {lane} shutdown sync failed: {e:?}");
            }
        }
    }
}
