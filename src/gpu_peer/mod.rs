//! GPU-peer substrate: the GPU joins the scheduler as a shared-memory
//! peer over a CUDA-registered memory-mapped file.
//!
//! One physical region is simultaneously (a) a plain mapped file this
//! process and any other process can open, and (b) device-visible
//! memory a resident GPU kernel polls and writes. Work flows through
//! Lamport single-producer/single-consumer lanes with doorbell
//! signaling - no kernel launch on the per-message path, no atomics
//! across the CPU/GPU boundary (measured unsafe over PCIe hosts
//! without native atomics), and no data copies besides the payload
//! writes themselves.
//!
//! Every timing constant is host-calibrated at [`GpuPeer::init`]:
//! doorbell round-trip, cross-device clock error, the visibility bound
//! derived from them, and the launch baseline. Nothing is baked from a
//! reference machine; a host with a coherent CPU-GPU link measures
//! tighter constants automatically. See [`PeerCalibration`]. An init
//! with a stored record for its device serves it when a probe agrees;
//! see [`CalibrationOrigin`].
//!
//! The consumer runs as a bounded-quantum persistent kernel
//! (watchdog-safe on display GPUs) that parks when idle and costs one
//! launch to wake; a continuously fed queue never pays the wake cost
//! (see the poller module docs).
//!
//! # What the peer does to a caller's CUDA state
//!
//! Streams: the peer creates every stream it uses - one per lane, one
//! for wide launches - and never makes a caller's stream current. Work
//! a consumer enqueues on [`GpuPeer::wide_stream`] is FIFO-ordered with
//! the peer's own wide launches; everything else it owns is separate.
//!
//! Context: the peer operates on the device primary context, and makes
//! it current on whatever thread gets to one of its bind points. That
//! matters to a consumer that built its own context - cudarc's
//! `new_non_primary` is how one is obtained - because such a context is
//! replaced on the calling thread, after which the consumer's launches
//! run on the primary context instead of the one it built.
//! [`GpuPeer::init`] reports this, as a note and through
//! [`GpuPeer::displaced_foreign_context`], so a consumer can fall back
//! rather than discover it at a launch far from the cause. A consumer
//! holding the primary context, which is what `CudaContext::new`
//! returns, shares it with the peer and is unaffected.
//!
//! Device-wide state: [`l2_persist::L2Persist`] resets the persisting-L2
//! window and limit on drop. Those are context-wide rather than
//! stream-local, so a consumer that sets its own persisting-L2 window
//! will find it cleared.
//!
//! # Slot capacity
//!
//! A lane slot stores up to [`Geometry::payload_max`] payload bytes, and
//! both directions are bounded by that one figure: submitting more is
//! refused with [`GpuPeerError::PayloadTooLarge`], and so is reading
//! more, because the bytes past a slot belong to the next one. Read
//! that figure from the running geometry rather than deriving it from a
//! slot size.
//!
//! # Buffers from other APIs
//!
//! [`GpuPeer::import_external_buffer`] maps memory a D3D12 or Vulkan
//! device exported, and [`GpuPeer::signal_external`] sets a fence or
//! timeline semaphore it exported, so a peer's results get to another
//! API's resources with no copy through host memory. See [`external`].

pub mod calibration;
pub mod external;
pub mod group;
pub mod hybrid;
pub mod l2_persist;
pub mod lanes;
pub mod linalg;
pub mod ozaki;
pub mod layout;
pub mod recipe;
pub mod region;
pub mod vram;
pub mod watchdog;
pub mod wave;

mod poller;

use std::path::PathBuf;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

pub use calibration::{CalibrationOrigin, PeerCalibration};
pub use external::{
    ExternalBufferDesc, ExternalMemoryHandle, ExternalSemaphore, ExternalSemaphoreHandle,
    device_for_luid, device_for_uuid, device_luid, device_uuid,
};
pub use lanes::{LaneSet, RegionWords, Ticket};
pub use layout::{
    Geometry, OP_ADD1_F32, OP_ADD1_F32_V, OP_H2V, OP_NOP, OP_SUM_U32, OP_SUM_U32_V, OP_V2H,
    OP_V2X, RESIDENT_PARAMS_BYTES, STATUS_DONE, STATUS_ERR, STATUS_TEAM_INCOMPLETE, USER_OP_YIELD,
};
pub use group::{GroupHandle, PeerGroup};
pub use l2_persist::{L2BenchReport, L2Capability, L2Persist};
// WideKernel is defined in this module; re-exported at the crate root
// alongside the other gpu_peer types via lib.rs.
pub use recipe::{RecipeHostWork, RecipePin, RecipeRates, RecipeStep};
pub use region::PeerRegion;
pub use vram::VramPool;

/// Pre-generated PTX for the peer kernels (driver-JIT'd at runtime;
/// regenerating after a kernels/gpu_peer.cu edit requires nvcc - see
/// that file's header).
pub(crate) const PEER_PTX: &str = include_str!("../../kernels/gpu_peer.ptx");

/// Pre-generated relocatable PTX of the poller with user ops declared and
/// not defined, which the driver's linker joins with
/// [`GpuPeerConfig::user_ops_ptx`] (kernels/gpu_peer_linked.cu says how it
/// is made).
const PEER_LINKED_PTX: &str = include_str!("../../kernels/gpu_peer_linked.ptx");

/// The kernel source, embedded so NVRTC can compose user opcodes with the
/// poller into one compilation unit at init, and can build the poller for
/// a driver that refuses the checked-in PTX.
const PEER_CU: &str = include_str!("../../kernels/gpu_peer.cu");

/// Errors from the GPU-peer substrate.
#[derive(Debug)]
pub enum GpuPeerError {
    /// No usable CUDA device / driver.
    NoDevice(String),
    /// A CUDA driver call failed.
    Driver(String),
    /// Region file I/O failed.
    Io(std::io::Error),
    /// Payload exceeds the slot capacity for this geometry.
    PayloadTooLarge {
        /// Rejected payload length.
        len: usize,
        /// Slot payload capacity.
        max: usize,
    },
    /// Tickets must be reaped in submission order per lane.
    ReapOutOfOrder {
        /// Lane of the offending reap.
        lane: u32,
        /// The lane's oldest unreaped sequence.
        expected: u32,
        /// The sequence the caller tried to reap.
        got: u32,
    },
    /// A bounded wait expired.
    Timeout,
    /// The substrate cannot operate on this host (capability refused
    /// by calibration).
    Unavailable(&'static str),
}

impl core::fmt::Display for GpuPeerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoDevice(s) => write!(f, "no CUDA device: {s}"),
            Self::Driver(s) => write!(f, "CUDA driver error: {s}"),
            Self::Io(e) => write!(f, "region I/O error: {e}"),
            Self::PayloadTooLarge { len, max } => {
                write!(f, "payload {len} bytes exceeds slot capacity {max}")
            }
            Self::ReapOutOfOrder { lane, expected, got } => write!(
                f,
                "lane {lane} reap out of order: expected seq {expected}, got {got}"
            ),
            Self::Timeout => write!(f, "bounded wait expired"),
            Self::Unavailable(s) => write!(f, "substrate unavailable: {s}"),
        }
    }
}

impl std::error::Error for GpuPeerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

/// Calibrate this peer from the host's stored record when a probe agrees
/// with it, in full otherwise, and settle the result into the store.
///
/// Every way of failing to get to the table ends in a full measurement,
/// which is what this did before there was one. What it does not do is
/// fail quietly: a table that cannot be read and a device that has
/// never been measured produce the same calibration, and only the
/// diagnostic separates them.
#[cfg(feature = "persisted-calibration")]
fn calibrate_or_reuse(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &calibration::CalibKernels,
    ordinal: usize,
) -> Result<(PeerCalibration, CalibrationOrigin), GpuPeerError> {
    use crate::sched::calibration_store::{
        ACCEL_DOORBELL_OK, AccelCalibration, AccelKind, CalibrationStore, HostStamp, StoreError,
        calibration_dir, launch_agrees, round_trip_agrees,
    };

    let Some(dir) = calibration_dir() else {
        return Ok((calibration::calibrate(region, stream, kernels)?, CalibrationOrigin::default()));
    };
    let stamp = HostStamp::detect();
    let store = match CalibrationStore::open_or_create(&dir, &stamp) {
        Ok(s) => s,
        Err(e) => {
            notice!(
                "flynnel gpu peer: the calibration table under {} is unusable ({e:?}); \
                 measuring this device",
                dir.display()
            );
            return Ok((calibration::calibrate(region, stream, kernels)?, CalibrationOrigin::default()));
        }
    };

    let stored = store.read().and_then(|(_cpu, accel)| {
        accel
            .into_iter()
            .find(|a| a.is_present() && a.ordinal as usize == ordinal)
    });

    // Medians, as the record holds; round trips only once launches agree.
    let mut origin = CalibrationOrigin::default();
    let cal = match stored {
        Some(prior) => {
            origin.stored_launch_ns = Some(prior.launch_ns);
            origin.stored_rtt_median_ns = Some(prior.rtt_median_ns);
            let launches = calibration::probe_launches(region, stream, kernels)?;
            let launch_ns = calibration::median_ns(&launches);
            origin.probe_launch_ns = Some(launch_ns);
            if !launch_agrees(prior.launch_ns, launch_ns) {
                calibration::calibrate_from(region, stream, kernels, &launches)?
            } else {
                match calibration::probe_round_trips(region, stream, kernels)? {
                    None => calibration::doorbell_failed(region, launch_ns),
                    Some(rtt) if round_trip_agrees(prior.rtt_median_ns, rtt) => {
                        origin.probe_rtt_median_ns = Some(rtt);
                        origin.served = true;
                        let cal = PeerCalibration {
                            rtt_min_ns: prior.rtt_min_ns,
                            rtt_median_ns: prior.rtt_median_ns,
                            rtt_p99_ns: prior.rtt_p99_ns,
                            one_way_ns: prior.one_way_ns,
                            clock_err_ns: prior.clock_err_ns,
                            launch_ns: prior.launch_ns,
                            doorbell_ok: true,
                        };
                        cal.store(region);
                        cal
                    }
                    Some(rtt) => {
                        origin.probe_rtt_median_ns = Some(rtt);
                        calibration::calibrate_from(region, stream, kernels, &launches)?
                    }
                }
            }
        }
        None => calibration::calibrate(region, stream, kernels)?,
    };

    if !cal.doorbell_ok {
        // Nothing worth storing: the substrate did not come up.
        return Ok((cal, origin));
    }
    let caps = device_capabilities(ordinal);
    let record = AccelCalibration::new(
        AccelKind::GpuPeer,
        ordinal as u32,
        caps.capability,
        caps.multiprocessors,
        caps.clock_khz,
        caps.memory_mib,
        ACCEL_DOORBELL_OK,
        cal.rtt_min_ns,
        cal.rtt_median_ns,
        cal.rtt_p99_ns,
        cal.one_way_ns,
        cal.clock_err_ns,
        cal.launch_ns,
    );
    match store.try_acquire_writer() {
        Ok(writer) => {
            writer.beat();
            // The CPU half is passed through untouched. This path
            // measured a device, not a host, and writing a host record
            // from here would claim a calibration nothing performed.
            let (cpu, mut slots) = match store.read() {
                Some((cpu, accel)) => (cpu, accel),
                None => (Default::default(), Vec::new()),
            };
            match slots.iter().position(|a| a.ordinal as usize == ordinal) {
                // A served init's figures are the record's own: settling
                // confirms it.
                Some(i) => slots[i] = slots[i].settled_with(record),
                None => slots.push(record),
            }
            writer.publish(&cpu, &slots);
        }
        // Another process is measuring this host. Its record serves the
        // next start; this one keeps what it just established.
        Err(StoreError::WriterActive) => {}
        Err(e) => notice!(
            "flynnel gpu peer: calibrated device {ordinal} but could not publish it ({e:?})"
        ),
    }
    Ok((cal, origin))
}

/// Calibrate this peer with nothing persisted.
#[cfg(not(feature = "persisted-calibration"))]
fn calibrate_or_reuse(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &calibration::CalibKernels,
    _ordinal: usize,
) -> Result<(PeerCalibration, CalibrationOrigin), GpuPeerError> {
    Ok((calibration::calibrate(region, stream, kernels)?, CalibrationOrigin::default()))
}

/// What the driver reports about a device, as opposed to what a probe
/// measures against it. Zero for anything the driver declines to report.
#[cfg(feature = "persisted-calibration")]
struct DeviceCapabilities {
    capability: u32,
    multiprocessors: u32,
    clock_khz: u32,
    memory_mib: u32,
}

#[cfg(feature = "persisted-calibration")]
fn device_capabilities(ordinal: usize) -> DeviceCapabilities {
    let mut dev: cu::CUdevice = 0;
    // SAFETY: an out parameter and an ordinal; the driver validates the
    // ordinal and reports failure rather than writing on a bad one.
    let got = unsafe { cu::cuDeviceGet(&mut dev, ordinal as i32) };
    if got != cu::CUresult::CUDA_SUCCESS {
        return DeviceCapabilities {
            capability: 0,
            multiprocessors: 0,
            clock_khz: 0,
            memory_mib: 0,
        };
    }
    let attr = |a: cu::CUdevice_attribute| -> u32 {
        let mut v: i32 = 0;
        // SAFETY: valid device handle from cuDeviceGet.
        let r = unsafe { cu::cuDeviceGetAttribute(&mut v, a, dev) };
        if r == cu::CUresult::CUDA_SUCCESS && v > 0 { v as u32 } else { 0 }
    };
    let mut bytes: usize = 0;
    // SAFETY: an out parameter and a valid device handle.
    let mem = unsafe { cu::cuDeviceTotalMem_v2(&mut bytes, dev) };
    let memory_mib = if mem == cu::CUresult::CUDA_SUCCESS {
        (bytes / (1024 * 1024)) as u32
    } else {
        0
    };
    DeviceCapabilities {
        capability: attr(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) * 10
            + attr(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        multiprocessors: attr(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        clock_khz: attr(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CLOCK_RATE),
        memory_mib,
    }
}

/// Bytes of device memory in use, and the device's total, for the
/// device the calling thread's current context is on.
///
/// `None` when no context is current or the driver refuses the query.
///
/// This reports the whole device, every process included. It reports
/// what is resident rather than what this process allocated, which is
/// what a caller wanting to know whether it has the device to itself
/// needs: a run sizing an allocation against the total alone will
/// collide with a neighbor that the total cannot see.
///
/// Memory is what the driver exposes. Utilization is not on this
/// surface, so a process holding a context while launching nothing
/// registers here as its allocation and not as load.
pub fn device_memory_in_use() -> Option<(u64, u64)> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: two out parameters the driver writes and does not read.
    let r = unsafe { cu::cuMemGetInfo_v2(&mut free, &mut total) };
    if r != cu::CUresult::CUDA_SUCCESS {
        return None;
    }
    Some((total.saturating_sub(free) as u64, total as u64))
}

/// Construction parameters. The defaults suit control-plane traffic
/// (4 KB slots); bulk streaming raises `slot_bytes`.
#[derive(Debug, Clone)]
pub struct GpuPeerConfig {
    /// Backing file for the shared region. Default: a per-process file,
    /// removed on drop, in /dev/shm on Linux when that is a tmpfs (the
    /// CUDA driver page-locks a shared file mapping on Linux only on a
    /// shared-memory filesystem) and in the OS temp directory otherwise,
    /// or when the file cannot be made in /dev/shm, which is noted. A
    /// caller-fixed path makes the region attachable by other processes;
    /// on Linux it needs a shared-memory filesystem too.
    pub region_path: Option<PathBuf>,
    /// SPSC lane count (one consumer block each).
    pub lanes: u32,
    /// Slot size including the 16-byte descriptor.
    pub slot_bytes: u32,
    /// Ring depth per lane.
    pub slots_per_lane: u32,
    /// Poller quantum (bounded residency per launch).
    pub quantum_ns: u64,
    /// How long rank 0 waits for the rest of its block team before
    /// retiring the slot [`STATUS_TEAM_INCOMPLETE`].
    ///
    /// Only consulted when `blocks_per_lane > 1`. This is how long a caller
    /// waits before being told that a team was lost, so it trades reporting
    /// latency against abandoning teams that would have assembled. A
    /// healthy team on a measured host needs 2.4 to 13 microseconds;
    /// the default leaves several hundred times that.
    pub barrier_deadline_ns: u64,
    /// The gap between two of a waiter's clock reads at and past which a
    /// device-side wait takes the gap for a pause of the whole context
    /// (the display's or another process's time slice) and leaves it out
    /// of its deadline: rank 0's wait for its team against
    /// `barrier_deadline_ns`, and a wave's barrier and slice-end waits
    /// against theirs. The waits still publish wall-clock time, and the
    /// gaps left out are counted ([`GpuPeer::barrier_pauses`],
    /// [`wave::WaveStats::barrier_pauses`]). Zero counts every gap, which is a
    /// wall-clock deadline.
    ///
    /// On Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070, a
    /// waiter's gaps took 128 ns to 33 us, and pauses beside a GPU
    /// neighbor 65 us to 4.94 ms; no gap fell between 33 and 65 us. The
    /// default is 64 us.
    pub pause_cutoff_ns: u64,
    /// Idle time after which a resident quantum parks.
    pub idle_exit_ns: u64,
    /// CUDA device ordinal.
    pub device_ordinal: usize,
    /// Resident-pool block size (bytes of VRAM per block).
    pub vram_block_bytes: u32,
    /// Resident-pool block count (0 disables the pool), at most
    /// 4,294,967,294: the two indices above it name an imported buffer and
    /// no block.
    pub vram_blocks: u32,
    /// Allocate a pool larger than [`vram::COMPRESSIBLE_POOL_MAX_BYTES`] as
    /// generic compressible memory too, where the device supports it.
    pub compress_large_pool: bool,
    /// Blocks serving each lane. 1 keeps a lane on one SM, which suits
    /// many small ops; above 1 a lane is worked by a team of
    /// consecutive blocks so a single doorbell op spreads across the
    /// device. Rank 0 owns the ring and retires the slot once the
    /// whole team has finished; the user op receives its rank and the
    /// team size and strides its work over them.
    ///
    /// [`GpuPeer::init`] clamps this to the device's streaming
    /// multiprocessor count when the driver reports one, because a team
    /// wider than the device loses ranks at its barrier, and reports it in
    /// a note when it does. [`GpuPeer::team_size`] is the size in use,
    /// and it is the `team_size` the user op receives.
    ///
    /// Every lane runs this team unless [`Self::lane_teams`] gives each
    /// lane its own.
    pub blocks_per_lane: u32,
    /// Blocks serving each lane, one entry per lane, for a peer whose
    /// lanes run teams of different widths. Empty, the default, runs
    /// every lane at [`Self::blocks_per_lane`].
    ///
    /// A wave's barrier is paid by every block of its team whether or
    /// not that block was dealt any work, so a wave whose generations
    /// fit inside one block's threads runs fastest on a team of one,
    /// and a wide one on a wide team. A peer with lanes of different
    /// widths serves both from one region: the caller creates each wave
    /// on the lane whose team fits it with
    /// [`GpuPeer::create_wave_on_lane`], and it runs there.
    ///
    /// Non-empty, this must hold exactly [`Self::lanes`] entries or
    /// [`GpuPeer::init`] refuses the config; a zero entry runs as one
    /// block. Each entry is clamped to the device's streaming
    /// multiprocessor count and reported the way `blocks_per_lane` is.
    /// [`GpuPeer::lane_team_size`] is the width a lane runs.
    pub lane_teams: Vec<u32>,
    /// User opcode implementations as CUDA C source defining
    /// `extern "C" __device__ unsigned flynnel_user_op(unsigned op,
    /// unsigned char* block, unsigned count, volatile unsigned char*
    /// payload, unsigned team_rank, unsigned team_size)` - the
    /// six-argument team-aware hook the kernel forward-declares; a
    /// source defining any other arity fails the NVRTC compose with a
    /// duplicate-C-linkage error. When set, the poller is NVRTC-compiled at init
    /// together with this source and ops >= [`layout::OP_USER_BASE`]
    /// dispatch through it (called block-cooperatively by all 256
    /// threads). Requires the NVRTC runtime library on the host;
    /// `None` uses the pre-generated PTX and needs only the driver.
    ///
    /// The op's return value sets what happens to the slot. `0` retires it
    /// [`STATUS_DONE`]; [`USER_OP_YIELD`] (`FLYNNEL_USER_YIELD` in the
    /// source) keeps it in the ring so the same op runs again on the
    /// poller's next pass; anything else retires it [`STATUS_ERR`]. Only
    /// the value returned by thread 0 of rank 0 is read, so a failure on
    /// any other thread, or in another block of a team, gets to the slot
    /// only when the op passes it to that thread through shared device
    /// memory. A yielded slot runs again only while its lane has a
    /// resident quantum; [`GpuPeer::wait_status`] relaunches the lane as
    /// it waits.
    ///
    /// `__syncthreads` synchronizes the threads of one block. The blocks
    /// of a team meet only at atomic barriers, the kernel's or the wave
    /// helpers', and every thread of a block must get to the same number
    /// of `__syncthreads` in one op or the block deadlocks at its next
    /// barrier. Device `atomicAdd` returns the word's value from before
    /// the addition.
    ///
    /// The source is composed after the poller kernel and the wave
    /// helpers in `kernels/gpu_peer_wave.cu`, so an op may call
    /// `gtimer()`, return `FLYNNEL_USER_YIELD`, and run a segmented wave
    /// through the `flw_` helpers (see [`wave`]).
    ///
    /// A handle passed to [`GpuPeer::submit_user`] may name a span from
    /// [`GpuPeer::pin_bulk`]: the op's `count` may run to the end of the
    /// pool, not only to the end of its first block. It may also name a
    /// buffer from [`GpuPeer::import_external_buffer`], whose device
    /// address the op receives as `block` and whose length as `count`.
    pub user_ops_cuda: Option<String>,
    /// NVRTC options for the composed user-op module, passed verbatim: for
    /// example `"--fmad=false"`, which keeps a kernel's arithmetic
    /// bit-exact with a host that does not fuse multiply-adds. Empty
    /// compiles with NVRTC's defaults. Unused without
    /// [`Self::user_ops_cuda`].
    ///
    /// A module is compiled once per process for each source and set of
    /// options, and a later init with the same pair loads it again.
    pub user_ops_nvrtc_options: Vec<String>,
    /// User ops as PTX that the CUDA driver links with the poller, for ops
    /// built ahead of time to run where NVRTC is absent. Each text is one
    /// module compiled with `-rdc=true`, and together they define
    /// `extern "C" __device__ unsigned flynnel_user_op(...)` with the
    /// signature and contract of [`Self::user_ops_cuda`], which must be
    /// `None` when this is not empty. An op that runs a segmented wave
    /// includes `kernels/flynnel_wave.cuh`, which compiles the `flw_`
    /// helpers into its own module. The linker compiles the poller and the
    /// ops under a cap of 80 registers a thread, so an SM holds three of the
    /// poller's 256-thread blocks. A driver that refuses Flynnel's
    /// checked-in poller PTX, as one older than the toolchain that made it
    /// does, gets the poller compiled by NVRTC instead, and init returns a
    /// driver error on such a driver where the host has no NVRTC. Empty,
    /// the default, adds no ops.
    pub user_ops_ptx: Vec<String>,
    /// User ops as relocatable native code that the CUDA driver links with
    /// the poller, so that nothing compiles them at run time: NVRTC does not
    /// run, and the driver compiles only the poller's PTX. Each entry is one
    /// object built with `-rdc=true`, a cubin or a fatbinary of cubins, from
    /// which the linker takes the code for the device's architecture.
    /// Together they define `extern "C" __device__ unsigned
    /// flynnel_user_op(...)` with the signature and contract of
    /// [`Self::user_ops_cuda`]; that must be `None` and
    /// [`Self::user_ops_ptx`] empty when this is not empty. An op that runs a
    /// segmented wave includes `kernels/flynnel_wave.cuh`, as for PTX ops.
    ///
    /// The link keeps the poller and the ops under 80 registers a thread, so
    /// an SM holds three of the poller's 256-thread blocks, and it refuses an
    /// object compiled past that with a log naming its register count: build
    /// the ops with `-maxrregcount=80`. A link that finds no code for the
    /// device returns an error naming the device's `sm_XY`. A cubin for
    /// another architecture is refused as such, and a fatbinary with no
    /// cubin for this one leaves `flynnel_user_op` undefined. A driver that
    /// refuses the poller's PTX gets the poller compiled by NVRTC, as for
    /// [`Self::user_ops_ptx`]. Empty, the default, adds no ops.
    pub user_ops_native: Vec<Vec<u8>>,
}

impl Default for GpuPeerConfig {
    fn default() -> Self {
        Self {
            region_path: None,
            lanes: 4,
            slot_bytes: 4096,
            slots_per_lane: 64,
            quantum_ns: 250_000_000,
            barrier_deadline_ns: 5_000_000,
            pause_cutoff_ns: 64_000,
            idle_exit_ns: 2_000_000,
            device_ordinal: 0,
            vram_block_bytes: 65_536,
            vram_blocks: 1024,
            compress_large_pool: false,
            blocks_per_lane: 1,
            lane_teams: Vec::new(),
            user_ops_cuda: None,
            user_ops_nvrtc_options: Vec::new(),
            user_ops_ptx: Vec::new(),
            user_ops_native: Vec::new(),
        }
    }
}

/// A full user kernel compiled for the wide-launch path.
///
/// The doorbell user-op ([`GpuPeer::submit_user`]) runs on a single block
/// of 256 threads - one SM - which is right for many small
/// latency-sensitive ops but caps a single large data-parallel op
/// (a big convolution, a full-image stencil) at one SM. A
/// `WideKernel` is the complement: a caller-authored `__global__`
/// launched across a full grid over a resident block, so every SM
/// works the op while the data stays resident. The kernel has its
/// own grid-stride loop; [`GpuPeer::launch_wide`] sets the grid.
pub struct WideKernel {
    // Keeps the module alive for the function's lifetime.
    _module: Arc<CudaModule>,
    func: CudaFunction,
}

impl WideKernel {
    pub(crate) fn new(module: Arc<CudaModule>, func: CudaFunction) -> Self {
        Self { _module: module, func }
    }
}

/// A block of device-resident data the scheduler owns by index, or a
/// buffer imported from another API. Data pinned through
/// [`GpuPeer::pin`] stays in the VRAM pool across any number of tasks;
/// each resident task moves only an 8-byte param header over the bus.
/// [`GpuPeer::import_external_buffer`] returns a handle naming an
/// imported buffer, which user ops, wide kernels and the bulk copies
/// use the way they use pinned blocks. All tasks touching one handle
/// ride the handle's lane, so same-handle ordering (read-after-write,
/// write-after-write) is the lane's FIFO order - no extra
/// synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentHandle {
    /// First pool block, or [`layout::EXTERNAL_BLOCK`] for an imported
    /// buffer.
    block: u32,
    lane: u32,
    bytes: u64,
    /// An imported buffer's entry in the peer's imports and the
    /// process-unique id it was imported under; zero for pool blocks.
    import: u32,
    import_id: u32,
}

impl ResidentHandle {
    fn pooled(block: u32, lane: u32, bytes: usize) -> Self {
        Self { block, lane, bytes: bytes as u64, import: 0, import_id: 0 }
    }

    /// Bytes pinned in the block, or of the imported buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.bytes as usize
    }

    /// Whether this names a buffer imported from another API rather than
    /// pool blocks.
    #[inline]
    pub fn is_imported(&self) -> bool {
        self.block == layout::EXTERNAL_BLOCK
    }
    /// True when zero bytes are pinned.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    /// The lane all of this handle's tasks ride (its dependency
    /// chain).
    #[inline]
    pub fn lane(&self) -> u32 {
        self.lane
    }
}

/// What names a shared pin's bytes: their xxh3-128, their length, and
/// whether they went through the bulk path, whose handle spans blocks.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SharedKey {
    hash: u128,
    bytes: u64,
    bulk: bool,
}

/// One shared pin: the handle every holder of its bytes gets, and how
/// many holders it has.
struct SharedPin {
    handle: ResidentHandle,
    holders: u32,
}

/// The pins [`GpuPeer::pin_shared`] and [`GpuPeer::pin_bulk_shared`]
/// made, by key for a new pin to find and by first block for an unpin
/// or a write to find.
#[derive(Default)]
struct SharedPins {
    by_key: std::collections::HashMap<SharedKey, SharedPin>,
    by_block: std::collections::HashMap<u32, SharedKey>,
}

/// The GPU as a scheduler peer. Single-submitter surface (methods
/// take `&mut self`), matching the single-producer lane protocol.
pub struct GpuPeer {
    // Field order = drop order: poller shutdown flag is set in Drop
    // before region unregisters and the pool frees; module/stream/
    // context outlive all of them.
    region: PeerRegion,
    lane_set: LaneSet,
    poller: poller::Poller,
    pool: Option<VramPool>,
    /// The pins shared by content, by key and by first block.
    shared: SharedPins,
    /// The ops a recipe pin may run, and what their calls route by.
    recipes: recipe::Recipes,
    imports: external::Imports,
    calibration: PeerCalibration,
    calibration_origin: CalibrationOrigin,
    /// Blocks serving each lane after the clamp to the SM count, one
    /// entry per lane. Never empty: a region has at least one lane.
    lane_teams: Vec<u32>,
    /// The poller quantum and the kernel's team barrier deadline, which a
    /// wave's slice budget is derived after.
    quantum_ns: u64,
    barrier_deadline_ns: u64,
    /// The wait gap a wave's span stores as a pause; see
    /// [`GpuPeerConfig::pause_cutoff_ns`].
    pause_cutoff_ns: u64,
    /// The device this peer runs on, which watchdog detection reads.
    device_ordinal: usize,
    /// Whether user ops, and with them the wave helpers and Flynnel's
    /// calibration op, are composed into the poller module.
    user_ops: bool,
    /// Wave costs for this device at this team size, measured by this
    /// peer or read from the device's stored record.
    wave_costs: Option<wave::WaveCosts>,
    _module: Arc<CudaModule>,
    _stream: Arc<CudaStream>,
    // Wide ops run on their own stream so they neither serialize behind
    // a resident poller quantum nor block doorbell traffic; the two run
    // concurrently, which is exactly when pause_poller matters.
    wide_stream: Arc<CudaStream>,
    _ctx: Arc<CudaContext>,
    /// Set when init found a different context current on its thread.
    displaced_foreign_context: bool,
}

/// Prints a notice when `call`, made to release something, failed. The
/// caller goes on, because nothing is left that it could undo.
fn note_teardown(call: &str, result: cu::CUresult) {
    if result != cu::CUresult::CUDA_SUCCESS {
        notice!("flynnel: {call} failed: {result:?}");
    }
}

/// The calling thread's current CUDA context, or `None` when the
/// driver is uninitialized or no context is current.
///
/// A failed query and an absent context are the same result here:
/// both mean the caller had nothing for this peer to displace.
fn current_context() -> Option<cu::CUcontext> {
    let mut ctx: cu::CUcontext = core::ptr::null_mut();
    // SAFETY: out-parameter write to a local; the driver reports its
    // own uninitialized state through the return code rather than
    // touching the pointer.
    let rc: cu::CUresult = unsafe { cu::cuCtxGetCurrent(&mut ctx) };
    if rc == cu::CUresult::CUDA_SUCCESS && !ctx.is_null() { Some(ctx) } else { None }
}

/// The team size a lane runs: the requested blocks per lane, no wider
/// than the device's streaming multiprocessor count when that is known.
fn clamp_team_size(requested: u32, sm_count: Option<u32>) -> u32 {
    sm_count.map_or(requested, |sm| requested.min(sm))
}

/// Whether a raw submission would read its slot's side entry, which only
/// the import paths write for the slot they publish.
fn names_an_import(op: u32, payload: &[u8]) -> bool {
    op == layout::OP_V2X
        || (op >= layout::OP_USER_BASE
            && payload.get(..4).is_some_and(|w| *w == layout::EXTERNAL_BLOCK.to_le_bytes()))
}

/// The refusal a slot-path call gives an imported buffer: the slot ops
/// address pool blocks only.
fn imported_on_the_slot_path() -> GpuPeerError {
    GpuPeerError::Unavailable(
        "an imported buffer is used by user ops, wide kernels, the bulk copies and \
         submit_copy, not by the slot path",
    )
}

/// A user op's payload: the param header naming `block` and `count`,
/// then the op's own arguments.
fn user_payload(block: u32, count: u32, args: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(RESIDENT_PARAMS_BYTES + args.len());
    payload.extend_from_slice(&block.to_le_bytes());
    payload.extend_from_slice(&count.to_le_bytes());
    payload.extend_from_slice(args);
    payload
}

/// A resident span's or imported buffer's length as the 32-bit byte count
/// in an op's params, refused when it does not fit.
fn op_count(bytes: u64) -> Result<u32, GpuPeerError> {
    if bytes > u64::from(u32::MAX) {
        return Err(GpuPeerError::Unavailable(
            "an op's byte count is 32-bit and this span is longer than u32::MAX bytes",
        ));
    }
    Ok(bytes as u32)
}

/// Report a context this peer displaced on the calling thread.
///
/// Flynnel operates on the device primary context and makes it current
/// on whatever thread gets to its bind points. A caller holding a
/// different context - one built with cudarc's `new_non_primary`, say -
/// keeps working right up until a peer call rebinds its thread, after
/// which its launches land on the wrong context with nothing to say
/// so. That is undiagnosable from the far end, so it is named here, at
/// the one moment the mismatch can be introduced.
/// Returns whether a context was displaced, so a caller can act on it
/// rather than only read about it. The report is the default because
/// refusing would change `init`'s success contract for every consumer
/// over a configuration none is known to have;
/// [`GpuPeer::displaced_foreign_context`] is how a consumer that would
/// rather fall back chooses that for itself.
fn warn_on_foreign_context(prior: Option<cu::CUcontext>) -> bool {
    let Some(prior) = prior else { return false };
    match current_context() {
        Some(ours) if ours != prior => {
            notice!(
                "flynnel gpu_peer: a different CUDA context was current on this \
                 thread ({prior:?}) and the peer's primary context ({ours:?}) has \
                 replaced it. The peer operates on the device primary context; \
                 work the caller enqueues after this point runs on the primary \
                 context, not the one it built."
            );
            true
        }
        _ => false,
    }
}

/// One composed user-op module and the source and options it came from.
struct ComposedModule {
    key: (String, Vec<String>),
    ptx: Ptx,
}

/// Slot count of the composed-module cache. A process compiles one
/// module per distinct user-op source and option set, which is a
/// handful, and nothing is ever evicted.
const COMPOSED_SLOTS: usize = 256;
const COMPOSED_MASK: usize = COMPOSED_SLOTS - 1;

/// Composed user-op modules compiled in this process. Insert-once and
/// never removed, so a published slot holds a complete module for the
/// life of the process and a reader needs one atomic load per probe.
static COMPOSED_PTX: [AtomicPtr<ComposedModule>; COMPOSED_SLOTS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; COMPOSED_SLOTS];

/// NVRTC compilations of a composed user-op module in this process.
static COMPOSED_COMPILES: AtomicU64 = AtomicU64::new(0);

fn composed_key_hash(key: &(String, Vec<String>)) -> u64 {
    use core::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

/// The module compiled earlier in this process for `key`, if any.
fn composed_lookup(key: &(String, Vec<String>)) -> Option<Ptx> {
    let mut idx = (composed_key_hash(key) as usize) & COMPOSED_MASK;
    for _ in 0..COMPOSED_SLOTS {
        let published = COMPOSED_PTX[idx].load(Ordering::Acquire);
        if published.is_null() {
            return None;
        }
        // SAFETY: a non-null slot holds a leaked module that is never
        // freed, moved or rehashed.
        let entry = unsafe { &*published };
        if entry.key == *key {
            return Some(entry.ptx.clone());
        }
        idx = (idx + 1) & COMPOSED_MASK;
    }
    None
}

/// The module for `src` under `options`: the one compiled earlier in this
/// process for the same pair, or a fresh NVRTC compilation that is kept.
///
/// Two callers that miss on the same key both compile, and the first to
/// claim a slot is the one every later reader gets. That was true of the
/// map this replaces as well: it dropped the lock across the compile, so
/// the count below has always been compilations rather than distinct keys.
fn composed_ptx(src: String, options: &[String]) -> Result<Ptx, GpuPeerError> {
    let key = (src, options.to_vec());
    if let Some(ptx) = composed_lookup(&key) {
        return Ok(ptx);
    }
    if !nvrtc_loadable() {
        return Err(GpuPeerError::Driver(
            "user ops given as CUDA source need NVRTC, and this host has none to load; \
             user_ops_ptx takes ops built ahead of time"
                .to_string(),
        ));
    }
    let opts = cudarc::nvrtc::CompileOptions { options: key.1.clone(), ..Default::default() };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(&key.0, opts)
        .map_err(|e| GpuPeerError::Driver(format!("user-ops NVRTC compile: {e:?}")))?;
    COMPOSED_COMPILES.fetch_add(1, Ordering::Relaxed);
    Ok(composed_publish(key, ptx))
}

/// Bytes of the driver linker's log a failed link reports.
const LINK_LOG_BYTES: usize = 16 * 1024;

/// Registers per thread the driver's linker may give the linked poller, the
/// user ops' code included. At 80 an SM holds three of the poller's
/// 256-thread blocks; at 88 to 128 it holds two, and past 128 one.
const LINKED_MAX_REGISTERS: usize = 80;

/// Why a user-ops link failed.
enum LinkFailure {
    /// The driver refused the poller's own text, as one older than the
    /// toolchain that produced it does: the driver's code and its log.
    PollerRefused(String),
    /// Anything else, the caller's text included.
    Other(GpuPeerError),
}

/// User ops the driver's linker joins with the poller.
#[derive(Clone, Copy)]
enum UserObjects<'a> {
    /// Relocatable PTX texts, as [`GpuPeerConfig::user_ops_ptx`] takes them.
    Ptx(&'a [String]),
    /// Relocatable native objects, each a cubin or a fatbinary, as
    /// [`GpuPeerConfig::user_ops_native`] takes them.
    Native(&'a [Vec<u8>]),
}

/// The leading bytes of an ELF object, which a cubin is.
const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
/// The leading bytes of a CUDA fatbinary, 0xBA55ED50 little-endian.
const FATBIN_MAGIC: [u8; 4] = [0x50, 0xED, 0x55, 0xBA];

/// `poller`, the poller's relocatable module, linked with `user` by the
/// CUDA driver's linker, as a cubin image whose kernels use at most
/// [`LINKED_MAX_REGISTERS`] registers; NVRTC takes no part. A native object
/// goes in as a cubin or a fatbinary, as its leading bytes say, and one that
/// is neither is refused before the link starts. A failed link reports the
/// linker's log, and a refusal of `poller` itself is told apart from the
/// rest. The context must be current on this thread.
fn linked_cubin(poller: &str, user: UserObjects<'_>) -> Result<Vec<u8>, LinkFailure> {
    use core::ffi::c_void;
    use std::borrow::Cow;
    use std::ffi::CString;

    let fail = |message: String| LinkFailure::Other(GpuPeerError::Driver(message));
    let ptx_input = |name: String, text: &str| match CString::new(text) {
        Ok(data) => Ok((name, cu::CUjitInputType::CU_JIT_INPUT_PTX, Cow::Owned(data.into_bytes_with_nul()))),
        Err(e) => Err(fail(format!("{name} holds a NUL byte at offset {}", e.nul_position()))),
    };
    let mut inputs: Vec<(String, cu::CUjitInputType, Cow<'_, [u8]>)> =
        vec![ptx_input("the linked poller".to_string(), poller)?];
    match user {
        UserObjects::Ptx(texts) => {
            for (i, text) in texts.iter().enumerate() {
                inputs.push(ptx_input(format!("user_ops_ptx[{i}]"), text)?);
            }
        }
        UserObjects::Native(objects) => {
            for (i, object) in objects.iter().enumerate() {
                let name = format!("user_ops_native[{i}]");
                let kind = match object.get(..4) {
                    Some(head) if head == ELF_MAGIC => cu::CUjitInputType::CU_JIT_INPUT_CUBIN,
                    Some(head) if head == FATBIN_MAGIC => cu::CUjitInputType::CU_JIT_INPUT_FATBINARY,
                    _ => {
                        let head = &object[..object.len().min(8)];
                        return Err(fail(format!(
                            "{name} is neither a cubin nor a fatbinary: its first bytes are {head:02x?}"
                        )));
                    }
                };
                inputs.push((name, kind, Cow::Borrowed(object.as_slice())));
            }
        }
    }
    let mut log = vec![0u8; LINK_LOG_BYTES];
    let log_text = |log: &[u8]| {
        let text = match log.iter().position(|&b| b == 0) {
            Some(end) => &log[..end],
            None => log,
        };
        String::from_utf8_lossy(text).into_owned()
    };
    let mut options = [
        cu::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
        cu::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        cu::CUjit_option::CU_JIT_MAX_REGISTERS,
    ];
    let mut values: [*mut c_void; 3] = [
        log.as_mut_ptr().cast(),
        LINK_LOG_BYTES as *mut c_void,
        LINKED_MAX_REGISTERS as *mut c_void,
    ];
    let mut state: cu::CUlinkState = core::ptr::null_mut();
    // SAFETY: three options with their values, a log buffer of the size the
    // second names that outlives the link state, and an out pointer.
    let created = unsafe { cu::cuLinkCreate_v2(3, options.as_mut_ptr(), values.as_mut_ptr(), &mut state) };
    if created != cu::CUresult::CUDA_SUCCESS {
        return Err(fail(format!("cuLinkCreate: {created:?}")));
    }
    let link = LinkState(state);
    for (index, (name, kind, data)) in inputs.iter().enumerate() {
        let label = match CString::new(name.as_str()) {
            Ok(label) => label,
            Err(e) => return Err(fail(format!("link input name {name}: {e}"))),
        };
        // SAFETY: a live link state, `data.len()` bytes at `data` (a PTX text
        // with its NUL, or a native object), a NUL-terminated name, and no
        // options.
        let added = unsafe {
            cu::cuLinkAddData_v2(
                link.0,
                *kind,
                data.as_ptr() as *mut c_void,
                data.len(),
                label.as_ptr(),
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        if added != cu::CUresult::CUDA_SUCCESS {
            let detail = format!("{added:?}: {}", log_text(&log));
            return Err(match index {
                0 => LinkFailure::PollerRefused(detail),
                _ => fail(format!("linking {name}: {detail}")),
            });
        }
    }
    let mut cubin: *mut c_void = core::ptr::null_mut();
    let mut size = 0usize;
    // SAFETY: a live link state holding every input, and two out pointers.
    let completed = unsafe { cu::cuLinkComplete(link.0, &mut cubin, &mut size) };
    if completed != cu::CUresult::CUDA_SUCCESS {
        return Err(fail(format!("completing the user-ops link: {completed:?}: {}", log_text(&log))));
    }
    // SAFETY: the linker's image of `size` bytes, which the link state owns
    // until it is destroyed below, after this copy.
    let image = unsafe { core::slice::from_raw_parts(cubin as *const u8, size) }.to_vec();
    drop(link);
    Ok(image)
}

/// Whether this host's NVRTC library loads. cudarc loads NVRTC at its
/// first call and panics where none resolves, so a caller that may run
/// without NVRTC calls this before compiling.
fn nvrtc_loadable() -> bool {
    // SAFETY: the call only attempts a `libloading::Library::new` on each
    // candidate name and reports whether one resolved.
    let present = || unsafe { cudarc::nvrtc::sys::is_culib_present() };
    present() || (add_nvrtc_directories() && present())
}

/// Whether `folder` holds an NVRTC library.
#[cfg(windows)]
fn holds_nvrtc(folder: &std::path::Path) -> std::io::Result<bool> {
    for entry in std::fs::read_dir(folder)? {
        let name = entry?.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with("nvrtc64_") && name.ends_with(".dll") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Makes every `PATH` folder holding an NVRTC library a DLL directory of this
/// process, and returns whether there was one. A process hosting .NET has
/// `PATH` out of its DLL search, so a toolkit folder on `PATH` loads nothing
/// there until it is added.
#[cfg(windows)]
fn add_nvrtc_directories() -> bool {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddDllDirectory(directory: *const u16) -> *mut core::ffi::c_void;
    }
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    let mut added = false;
    for folder in std::env::split_paths(&path) {
        match holds_nvrtc(&folder) {
            Ok(true) if folder.is_absolute() => {
                let wide: Vec<u16> =
                    folder.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
                // SAFETY: `wide` is a NUL-terminated UTF-16 absolute path, and
                // the directory stays added because nothing removes its cookie.
                added |= !unsafe { AddDllDirectory(wide.as_ptr()) }.is_null();
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => notice!(
                "flynnel gpu_peer: could not read {} on PATH for NVRTC: {e}",
                folder.display()
            ),
        }
    }
    added
}

/// Elsewhere the loader's search is the process's own to set.
#[cfg(not(windows))]
fn add_nvrtc_directories() -> bool {
    false
}

/// The module of the checked-in `ptx`, or, where the driver refuses it, as
/// one older than the toolchain that made it does
/// (CUDA_ERROR_UNSUPPORTED_PTX_VERSION), of `cu` compiled by this host's
/// NVRTC for `arch` ([`fallback_ptx`]), whose PTX that driver reads, with
/// a notice. A driver error with the refusal where `nvrtc_present`
/// reports that the host has no NVRTC. `what` names the kernels in the
/// notice and the errors.
fn checked_in_module(
    ctx: &Arc<CudaContext>,
    what: &str,
    ptx: &str,
    cu: &str,
    arch: Option<&'static str>,
    nvrtc_present: fn() -> bool,
) -> Result<Arc<CudaModule>, GpuPeerError> {
    let refusal = match ctx.load_module(Ptx::from_src(ptx)) {
        Ok(module) => return Ok(module),
        Err(e) => e,
    };
    if !nvrtc_present() {
        return Err(GpuPeerError::Driver(format!(
            "the checked-in {what} PTX was refused ({refusal:?}), and this host has no NVRTC to build it in its place"
        )));
    }
    notice!(
        "flynnel gpu_peer: checked-in {what} PTX rejected ({refusal:?}); \
         compiling the {what} kernels with NVRTC instead"
    );
    let rebuilt = fallback_ptx(cu, arch).map_err(|e| {
        GpuPeerError::Driver(format!("{what} PTX load: {refusal:?}; NVRTC fallback compile: {e:?}"))
    })?;
    ctx.load_module(rebuilt)
        .map_err(|e| GpuPeerError::Driver(format!("{what} NVRTC-fallback load: {e:?}")))
}

/// `cu` compiled by this host's NVRTC as a checked-in module's fallback:
/// with no include path, so the source names no header, and for `arch`,
/// or for NVRTC's default target where that is `None`.
fn fallback_ptx(cu: &str, arch: Option<&'static str>) -> Result<Ptx, cudarc::nvrtc::CompileError> {
    cudarc::nvrtc::compile_ptx_with_opts(cu, cudarc::nvrtc::CompileOptions { arch, ..Default::default() })
}

/// The poller's relocatable module compiled by this host's NVRTC from the
/// source kernels/gpu_peer_linked.ptx is made from, as PTX text.
fn linked_poller_by_nvrtc() -> Result<String, GpuPeerError> {
    let src = format!("#define FLYNNEL_USER_OPS 1\n{PEER_CU}\n{}\n", wave::WAVE_CU);
    let opts = cudarc::nvrtc::CompileOptions { options: vec!["-rdc=true".to_string()], ..Default::default() };
    cudarc::nvrtc::compile_ptx_with_opts(&src, opts)
        .map(|ptx| ptx.to_src())
        .map_err(|e| GpuPeerError::Driver(format!("NVRTC build of the linked poller: {e:?}")))
}

/// The module of `poller` linked with `user`. A driver that refuses
/// `poller`, as one older than the toolchain that produced the checked-in
/// PTX does, gets the same source compiled by this host's NVRTC in its
/// place, and a driver error naming the refusal where `nvrtc_present`
/// reports that the host has none. A failed link of native objects names
/// the device's `sm_XY`. The context must be current on this thread.
fn linked_module(
    ctx: &Arc<CudaContext>,
    poller: &str,
    user: UserObjects<'_>,
    nvrtc_present: fn() -> bool,
) -> Result<Arc<CudaModule>, GpuPeerError> {
    let on_device = |e: GpuPeerError| match (user, e) {
        (UserObjects::Native(_), GpuPeerError::Driver(message)) => {
            GpuPeerError::Driver(format!("user_ops_native on this device, {}: {message}", device_arch(ctx)))
        }
        (_, e) => e,
    };
    let cubin = match linked_cubin(poller, user) {
        Ok(cubin) => cubin,
        Err(LinkFailure::Other(e)) => return Err(on_device(e)),
        Err(LinkFailure::PollerRefused(refusal)) => {
            if !nvrtc_present() {
                return Err(GpuPeerError::Driver(format!(
                    "the linked poller's PTX was refused ({refusal}), and this host has no NVRTC to build it in its place"
                )));
            }
            notice!(
                "flynnel gpu_peer: the linked poller's PTX was refused ({refusal}); \
                 compiling it with NVRTC instead"
            );
            let rebuilt = linked_poller_by_nvrtc()?;
            match linked_cubin(&rebuilt, user) {
                Ok(cubin) => cubin,
                Err(LinkFailure::Other(e)) => return Err(on_device(e)),
                Err(LinkFailure::PollerRefused(again)) => {
                    return Err(GpuPeerError::Driver(format!(
                        "the linked poller's PTX was refused ({refusal}), and so was NVRTC's build of it ({again})"
                    )));
                }
            }
        }
    };
    ctx.load_module(Ptx::from_binary(cubin))
        .map_err(|e| GpuPeerError::Driver(format!("linked user-ops module load: {e:?}")))
}

/// `ctx`'s device as `sm_XY`, for an error message.
fn device_arch(ctx: &CudaContext) -> String {
    match ctx.compute_capability() {
        Ok((major, minor)) => format!("sm_{major}{minor}"),
        Err(e) => format!("an architecture the driver did not report ({e:?})"),
    }
}

/// A driver link state, destroyed when dropped.
struct LinkState(cu::CUlinkState);

impl Drop for LinkState {
    fn drop(&mut self) {
        // SAFETY: a state cuLinkCreate made, destroyed only here.
        let destroyed = unsafe { cu::cuLinkDestroy(self.0) };
        if destroyed != cu::CUresult::CUDA_SUCCESS {
            notice!("flynnel gpu_peer: cuLinkDestroy: {destroyed:?}");
        }
    }
}

/// Keep `ptx` under `key` and return what every later reader will get,
/// which is a peer's module when one claimed the slot first.
fn composed_publish(key: (String, Vec<String>), ptx: Ptx) -> Ptx {
    let hash = composed_key_hash(&key);
    let mut prepared: Option<&'static ComposedModule> = None;
    let mut idx = (hash as usize) & COMPOSED_MASK;
    for _ in 0..COMPOSED_SLOTS {
        let published = COMPOSED_PTX[idx].load(Ordering::Acquire);
        if published.is_null() {
            let entry = *prepared.get_or_insert_with(|| {
                &*Box::leak(Box::new(ComposedModule { key: key.clone(), ptx: ptx.clone() }))
            });
            let fresh = entry as *const ComposedModule as *mut ComposedModule;
            match COMPOSED_PTX[idx].compare_exchange(
                core::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return entry.ptx.clone(),
                Err(taken) => {
                    // SAFETY: as in composed_lookup.
                    let other = unsafe { &*taken };
                    if other.key == key {
                        return other.ptx.clone();
                    }
                }
            }
        } else {
            // SAFETY: as in composed_lookup.
            let other = unsafe { &*published };
            if other.key == key {
                return other.ptx.clone();
            }
        }
        idx = (idx + 1) & COMPOSED_MASK;
    }
    // The cache is full. Returning the fresh compilation keeps the
    // caller working; it just will not be shared with a later one.
    ptx
}

impl GpuPeer {
    /// Initialize the substrate: CUDA context, region creation +
    /// registration, kernel load, and the host calibration (launch
    /// baseline, doorbell round trip, clock error).
    ///
    /// Returns `Err` - never panics - when no device is present, so
    /// callers can fall back to CPU-only dispatch.
    pub fn init(config: GpuPeerConfig) -> Result<Self, GpuPeerError> {
        // Read the caller's context before creating ours, because
        // creation binds: cudarc's CudaContext::new ends in
        // bind_to_thread, so afterward the current context is always
        // the one this call retained and the comparison would be with
        // itself.
        // Two gates before anything reads the driver, including the
        // context read below. cudarc resolves its symbols lazily and
        // panics when it cannot load libcuda, so the driver is proven
        // loadable first and a host without one leaves through the
        // error this function documents.
        if !crate::backend::detect::cuda_available() {
            return Err(GpuPeerError::NoDevice(
                "the CUDA driver is not loadable on this host".to_string(),
            ));
        }
        // SAFETY: the call only attempts a `libloading::Library::new` on
        // each candidate name and reports whether one resolved.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(GpuPeerError::NoDevice(
                "the CUDA driver is not loadable on this host".to_string(),
            ));
        }
        let user_op_forms = usize::from(config.user_ops_cuda.is_some())
            + usize::from(!config.user_ops_ptx.is_empty())
            + usize::from(!config.user_ops_native.is_empty());
        if user_op_forms > 1 {
            return Err(GpuPeerError::Unavailable(
                "user_ops_cuda, user_ops_ptx and user_ops_native are mutually exclusive: user ops come \
                 as source, as PTX or as native code",
            ));
        }
        let prior = current_context();
        let ctx = CudaContext::new(config.device_ordinal)
            .map_err(|e| GpuPeerError::NoDevice(format!("{e:?}")))?;
        let displaced = warn_on_foreign_context(prior);
        let stream = ctx.default_stream();
        let module = match &config.user_ops_cuda {
            None if !config.user_ops_ptx.is_empty() || !config.user_ops_native.is_empty() => {
                ctx.bind_to_thread()
                    .map_err(|e| GpuPeerError::Driver(format!("context for the user-ops link: {e:?}")))?;
                let user = if config.user_ops_native.is_empty() {
                    UserObjects::Ptx(&config.user_ops_ptx)
                } else {
                    UserObjects::Native(&config.user_ops_native)
                };
                linked_module(&ctx, PEER_LINKED_PTX, user, nvrtc_loadable)?
            }
            None => checked_in_module(&ctx, "peer", PEER_PTX, PEER_CU, None, nvrtc_loadable)?,
            Some(user_src) => {
                // Compose poller, wave helpers and user ops into a single
                // compilation unit so the device-function calls link, then JIT.
                let src = format!(
                    "#define FLYNNEL_USER_OPS 1\n{PEER_CU}\n{}\n{user_src}\n",
                    wave::WAVE_CU
                );
                let ptx = composed_ptx(src, &config.user_ops_nvrtc_options)?;
                ctx.load_module(ptx)
                    .map_err(|e| GpuPeerError::Driver(format!("user-ops PTX load: {e:?}")))?
            }
        };
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| GpuPeerError::Driver(format!("kernel `{name}`: {e:?}")))
        };
        let f_poller = load("flynnel_peer_poller")?;
        let kernels = calibration::CalibKernels {
            calib_pong: load("flynnel_peer_calib_pong")?,
        };

        // The poller tracks each lane's launches and exits in a
        // fixed-size header array, so a region with more lanes than it
        // addresses could not be scheduled.
        if config.lanes as usize > layout::MAX_POLLER_LANES {
            return Err(GpuPeerError::Unavailable(
                "lane count exceeds the per-lane poller words in the region header",
            ));
        }
        // The two block indices above the pool's name an imported buffer
        // and no block, so neither may be a pool block.
        if config.vram_blocks > layout::EXTERNAL_BLOCK {
            return Err(GpuPeerError::Unavailable(
                "vram_blocks exceeds 4,294,967,294, past which block indices name an \
                 imported buffer and no block",
            ));
        }
        let geometry = Geometry {
            lanes: config.lanes.max(1),
            slot_bytes: config.slot_bytes.max(64),
            slots_per_lane: config.slots_per_lane.max(2),
        };
        let region = match &config.region_path {
            Some(path) => PeerRegion::create(&ctx, path, geometry, false)?,
            None => {
                // Unique per instance, not just per process: a peer
                // group creates several regions in one process.
                static INSTANCE: core::sync::atomic::AtomicU32 =
                    core::sync::atomic::AtomicU32::new(0);
                let n = INSTANCE.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                let name = format!("flynnel_gpu_peer_{}_{n}.bin", std::process::id());
                let (map, path) = region::default_backing(&name, geometry.region_bytes())
                    .map_err(GpuPeerError::Io)?;
                PeerRegion::from_map(&ctx, map, path, geometry, true)?
            }
        };
        let (calibration, calibration_origin) =
            calibrate_or_reuse(&region, &stream, &kernels, config.device_ordinal)?;
        if !calibration.doorbell_ok {
            return Err(GpuPeerError::Unavailable(
                "doorbell handshake failed during calibration",
            ));
        }

        let pool = if config.vram_blocks > 0 {
            Some(VramPool::new(
                &ctx,
                &stream,
                config.vram_block_bytes.max(64),
                config.vram_blocks,
                config.compress_large_pool,
            )?)
        } else {
            None
        };
        let (vbase, vbytes, vblocks) = match &pool {
            Some(p) => (p.base(), p.block_bytes(), p.blocks()),
            None => (0, 0, 0),
        };
        let lane_set = LaneSet::new(geometry);
        // One stream per lane. Kernels on a single stream run in
        // sequence, so a lane relaunched onto the stream of a lane that
        // is still working would not start until that work finished.
        let mut lane_streams = Vec::with_capacity(geometry.lanes as usize);
        for lane in 0..geometry.lanes {
            lane_streams.push(
                ctx.new_stream()
                    .map_err(|e| GpuPeerError::Driver(format!("lane {lane} stream: {e:?}")))?,
            );
        }
        let sm_count = crate::backend::detect::cuda_sm_count(config.device_ordinal);
        // One team width per lane. A config that names some lanes and
        // not others is refused rather than padded: the caller has
        // said the lanes differ, and a padded lane would run at a
        // width nobody chose.
        let lane_count = geometry.lanes.max(1) as usize;
        let requested: Vec<u32> = if config.lane_teams.is_empty() {
            vec![config.blocks_per_lane.max(1); lane_count]
        } else if config.lane_teams.len() == lane_count {
            config.lane_teams.iter().map(|t| (*t).max(1)).collect()
        } else {
            return Err(GpuPeerError::Unavailable(
                "lane_teams must name a team for every lane, or be empty",
            ));
        };
        let lane_teams: Vec<u32> =
            requested.iter().map(|&asked| clamp_team_size(asked, sm_count)).collect();
        for (lane, (&asked, &got)) in requested.iter().zip(&lane_teams).enumerate() {
            if got != asked {
                notice!(
                    "flynnel gpu_peer: lane {lane} requested {asked} blocks, which exceeds \
                     device {}'s {got} streaming multiprocessors; it runs a team of {got}",
                    config.device_ordinal
                );
            }
        }
        let lane0_team = *lane_teams.first().expect("a region has at least one lane");
        let team_records = poller::TeamRecords::new(&ctx, &stream, &lane_teams)?;
        let poller = poller::Poller::new(
            lane_streams,
            f_poller,
            config.quantum_ns,
            config.idle_exit_ns,
            vbase,
            vbytes,
            vblocks,
            lane_teams.clone(),
            config.barrier_deadline_ns,
            config.pause_cutoff_ns,
            team_records,
        );
        let wide_stream = ctx
            .new_stream()
            .map_err(|e| GpuPeerError::Driver(format!("wide stream: {e:?}")))?;
        Ok(Self {
            region,
            lane_set,
            poller,
            pool,
            shared: SharedPins::default(),
            recipes: recipe::Recipes::default(),
            imports: external::Imports::new(&ctx),
            calibration,
            calibration_origin,
            lane_teams,
            quantum_ns: config.quantum_ns,
            barrier_deadline_ns: config.barrier_deadline_ns.max(1),
            pause_cutoff_ns: config.pause_cutoff_ns,
            device_ordinal: config.device_ordinal,
            user_ops: config.user_ops_cuda.is_some()
                || !config.user_ops_ptx.is_empty()
                || !config.user_ops_native.is_empty(),
            wave_costs: wave::stored_wave_costs(config.device_ordinal, lane0_team),
            _module: module,
            _stream: stream,
            wide_stream,
            _ctx: ctx,
            displaced_foreign_context: displaced,
        })
    }

    /// Whether [`Self::init`] replaced a different CUDA context that
    /// was current on the calling thread.
    ///
    /// The peer operates on the device primary context and makes it
    /// current where it binds. A consumer that builds its own context -
    /// cudarc's `new_non_primary` is the way to get one - can read this
    /// and then keep using the peer or fall
    /// back, rather than inheriting a policy chosen here. `false` on
    /// every host where the caller had no context of its own, or had
    /// the same primary context, which is every consumer known today.
    pub fn displaced_foreign_context(&self) -> bool {
        self.displaced_foreign_context
    }

    /// The host-measured constants and capability flags.
    #[inline]
    pub fn calibration(&self) -> PeerCalibration {
        self.calibration
    }

    /// How init came by its calibration.
    #[inline]
    pub fn calibration_origin(&self) -> CalibrationOrigin {
        self.calibration_origin
    }

    /// Region geometry.
    #[inline]
    pub fn geometry(&self) -> Geometry {
        self.region.geometry()
    }

    /// Blocks serving lane 0 after the clamp to the device's streaming
    /// multiprocessor count - which is every lane's team unless
    /// [`GpuPeerConfig::lane_teams`] set them apart. A wave from
    /// [`GpuPeer::create_wave`] is sized for it, and it is the
    /// `team_size` a user op on lane 0 receives.
    ///
    /// [`Self::lane_team_size`] is the width of any other lane.
    #[inline]
    pub fn team_size(&self) -> u32 {
        *self.lane_teams.first().expect("a region has at least one lane")
    }

    /// Blocks serving `lane` after the clamp to the device's streaming
    /// multiprocessor count, or `None` for a lane the region does not
    /// have. This is the `team_size` a user op on that lane receives,
    /// and the width a wave created on it takes.
    #[inline]
    pub fn lane_team_size(&self, lane: u32) -> Option<u32> {
        self.lane_teams.get(lane as usize).copied()
    }

    /// Whether every lane runs the same team, which is what lets
    /// [`GpuPeer::create_wave`] leave the lane to the pool.
    pub(crate) fn lanes_share_a_team(&self) -> bool {
        self.lane_teams.windows(2).all(|pair| pair[0] == pair[1])
    }

    /// Whether this peer composed user ops, from
    /// [`GpuPeerConfig::user_ops_cuda`], [`GpuPeerConfig::user_ops_ptx`] or
    /// [`GpuPeerConfig::user_ops_native`].
    /// Without them a user op's ticket retires [`STATUS_ERR`].
    #[inline]
    pub fn user_ops_composed(&self) -> bool {
        self.user_ops
    }

    /// NVRTC compilations of a composed user-op module so far in this
    /// process. An init whose source and options were compiled before
    /// loads that module and adds nothing.
    pub fn user_ops_compiles() -> u64 {
        COMPOSED_COMPILES.load(Ordering::Relaxed)
    }

    /// The shared region (attachment path, offset accessors).
    #[inline]
    pub fn region(&self) -> &PeerRegion {
        &self.region
    }

    /// Submit `payload` under a built-in opcode. Blocks (bounded) on
    /// backpressure when every lane is full.
    ///
    /// A submission that would get to an imported buffer, [`OP_V2X`] or
    /// a user op whose params name [`layout::EXTERNAL_BLOCK`], is
    /// refused: only [`Self::submit_user`] and [`Self::submit_copy`]
    /// give a slot the buffer it uses.
    pub fn submit(&mut self, op: u32, payload: &[u8]) -> Result<Ticket, GpuPeerError> {
        if names_an_import(op, payload) {
            return Err(GpuPeerError::Unavailable(
                "a raw submit cannot use an imported buffer; submit_user and submit_copy do",
            ));
        }
        let t0 = Instant::now();
        loop {
            if let Some(t) = self.lane_set.try_submit(&self.region, op, payload)? {
                self.poller.ensure_running(&self.region, t.lane)?;
                return Ok(t);
            }
            // Every lane is full, so the drain could come from any of
            // them and there is no one lane to wake.
            self.poller.ensure_running_all(&self.region)?;
            if t0.elapsed() > Duration::from_secs(10) {
                return Err(GpuPeerError::Timeout);
            }
            std::thread::yield_now();
        }
    }

    /// True when the consumer has completed `ticket`.
    #[inline]
    pub fn is_done(&self, ticket: Ticket) -> bool {
        self.lane_set.is_done(&self.region, ticket)
    }

    /// Wait (bounded) for completion and return the slot's status
    /// word, which is always [`STATUS_DONE`].
    ///
    /// A slot that completed without doing its work returns
    /// `Err(Unavailable)` rather than its status, so a caller that
    /// only tests for an error cannot read an unfilled payload as a
    /// result. `Err(Timeout)` still means the slot never completed.
    /// [`Self::wait_status`] returns the raw word instead.
    pub fn wait(&mut self, ticket: Ticket, timeout: Duration) -> Result<u32, GpuPeerError> {
        let status = self.wait_status(ticket, timeout)?;
        if status != STATUS_DONE {
            return Err(GpuPeerError::Unavailable("slot completed with a failed status"));
        }
        Ok(status)
    }

    /// [`Self::wait`] without the status check: returns whatever the
    /// slot's status word holds once it completes.
    pub fn wait_status(&mut self, ticket: Ticket, timeout: Duration) -> Result<u32, GpuPeerError> {
        let t0 = Instant::now();
        let mut spins = 0u32;
        while !self.lane_set.is_done(&self.region, ticket) {
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(4096) {
                // Self-heal the exit-vs-new-work race: if the lane's
                // quantum idled out between our submit and its poll,
                // relaunch that lane.
                self.poller.ensure_running(&self.region, ticket.lane)?;
                if t0.elapsed() > timeout {
                    return Err(GpuPeerError::Timeout);
                }
            }
            core::hint::spin_loop();
        }
        Ok(self.lane_set.status(&self.region, ticket))
    }

    /// Copy a completed ticket's result payload into `dst`, filling it
    /// entirely.
    ///
    /// `dst.len()` may not exceed the slot's payload capacity, which
    /// is `self.region().geometry().payload_max()`. Read that figure
    /// rather than deriving it from a slot size: a longer buffer is
    /// refused with [`GpuPeerError::PayloadTooLarge`], because the
    /// bytes past a slot belong to the next one.
    ///
    /// # Where a user op's bytes land
    ///
    /// This copies the slot payload from its start, while a user op is
    /// given that payload advanced past the [`RESIDENT_PARAMS_BYTES`]
    /// parameter block. So an op writing its own byte 0 appears at
    /// `dst[RESIDENT_PARAMS_BYTES]`, and a buffer sized for the op's
    /// own layout must add that prefix to fit what comes back.
    ///
    /// The two sides count from different places, which is easy to
    /// get wrong in a size calculation: an op needing `n`
    /// bytes of its own requires `RESIDENT_PARAMS_BYTES + n` here, and
    /// that total is what must fit `payload_max()`.
    pub fn read_result(&self, ticket: Ticket, dst: &mut [u8]) -> Result<(), GpuPeerError> {
        self.lane_set.read_result(&self.region, ticket, dst)
    }

    /// Release the ticket's slot for reuse (in submission order per
    /// lane).
    pub fn reap(&mut self, ticket: Ticket) -> Result<(), GpuPeerError> {
        self.lane_set.reap(ticket)
    }

    /// Barrier expiries since this peer started, and the largest ring
    /// depth seen at one: `(count, max_depth)`.
    ///
    /// A count above zero means some block team did not fully arrive
    /// before rank 0's deadline, and those slots came back
    /// [`STATUS_TEAM_INCOMPLETE`]. Both are zero when
    /// `blocks_per_lane` is 1, since a lane of one block has no
    /// barrier to miss.
    ///
    /// This counter is the only thing that sees them. A consumer
    /// measuring 12500 queries found three and six stalls leaving no
    /// mark on either signal it had: the 99th percentile there is the
    /// 125th slowest query, which a handful of expiries cannot move,
    /// and recall moved 0.0005 while the count went 0, 3, 6. The same
    /// expiries dominated the percentile in an earlier run of 300
    /// queries. So a latency tail exposes them only when the window is
    /// short enough for a few events to be most of it, which is the
    /// window least worth measuring.
    ///
    /// The depth is what separates the two ways a team can be split. A
    /// quantum boundary falling between two ranks' clock reads splits
    /// whatever the lane happened to be holding, so a lightly fed lane
    /// reports one or two. A lane relaunched late and draining a
    /// backlog claims from a full ring and reports a depth near
    /// `slots_per_lane`. The count says stalls happened; the depth says
    /// which kind, and the host cannot recover it afterward because
    /// the ring has moved on by the time a status is read.
    pub fn barrier_stalls(&self) -> (u32, u32) {
        (
            self.region.load_u32(layout::HDR_STALL_COUNT_OFF),
            self.region.load_u32(layout::HDR_STALL_MAX_DEPTH_OFF),
        )
    }

    /// Longest time rank 0 spent at the team barrier on a slot the whole
    /// team arrived at, in nanoseconds.
    ///
    /// The deadline a team is given is a whole quantum, 250 ms by
    /// default. This is what a healthy team on this host actually needs,
    /// and the ratio between them is the margin that default spends. It
    /// is the figure to consult before shortening the deadline: a
    /// shorter one tells a caller sooner that a team was lost, at the
    /// cost of abandoning teams that would have assembled.
    ///
    /// Zero when `blocks_per_lane` is 1, since there is no barrier.
    pub fn barrier_wait_max_ns(&self) -> u32 {
        self.region.load_u32(layout::HDR_BARRIER_WAIT_MAX_OFF)
    }

    /// Gaps in rank 0's wait for its team that the deadline left out as
    /// pauses of the whole context, each at least
    /// [`GpuPeerConfig::pause_cutoff_ns`] long, summed over the peer's
    /// life. Zero when `blocks_per_lane` is 1, since there is no barrier.
    pub fn barrier_pauses(&self) -> u32 {
        self.region.load_u32(layout::HDR_BARRIER_PAUSES_OFF)
    }

    /// Submit on a specific lane (bounded backpressure wait).
    fn submit_on_lane(
        &mut self,
        lane: u32,
        op: u32,
        payload: &[u8],
    ) -> Result<Ticket, GpuPeerError> {
        let t0 = Instant::now();
        loop {
            if let Some(t) = self.lane_set.try_submit_on(&self.region, lane, op, payload)? {
                self.poller.ensure_running(&self.region, t.lane)?;
                return Ok(t);
            }
            self.poller.ensure_running(&self.region, lane)?;
            if t0.elapsed() > Duration::from_secs(10) {
                return Err(GpuPeerError::Timeout);
            }
            std::thread::yield_now();
        }
    }

    /// Pin `data` into a device-resident block. Synchronous (waits
    /// for the upload); requires the assigned lane to have no
    /// unreaped tickets outstanding.
    ///
    /// The upload rides a lane slot, so `data` may be at most one pool
    /// block and at most the slot's payload capacity less the
    /// [`RESIDENT_PARAMS_BYTES`] header, `geometry().payload_max() - 8`.
    /// Anything longer is refused with [`GpuPeerError::PayloadTooLarge`].
    /// Resident state larger than that goes through [`Self::pin_bulk`],
    /// which copies straight to the device across as many consecutive
    /// blocks as it needs.
    pub fn pin(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
        let pool = self
            .pool
            .as_mut()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        let block_bytes = pool.block_bytes() as usize;
        if data.len() > block_bytes
            || data.len() + RESIDENT_PARAMS_BYTES > self.region.geometry().payload_max()
        {
            return Err(GpuPeerError::PayloadTooLarge {
                len: data.len(),
                max: block_bytes.min(
                    self.region.geometry().payload_max() - RESIDENT_PARAMS_BYTES,
                ),
            });
        }
        let block = pool
            .alloc()
            .ok_or(GpuPeerError::Unavailable("resident pool exhausted"))?;
        let lane = block % self.region.geometry().lanes;
        let mut payload = Vec::with_capacity(RESIDENT_PARAMS_BYTES + data.len());
        payload.extend_from_slice(&block.to_le_bytes());
        payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
        payload.extend_from_slice(data);
        let t = self.submit_on_lane(lane, OP_H2V, &payload)?;
        let status = self.wait(t, Duration::from_secs(10))?;
        self.reap(t)?;
        if status != STATUS_DONE {
            if let Some(p) = self.pool.as_mut() {
                p.release(block);
            }
            return Err(GpuPeerError::Unavailable("resident upload rejected"));
        }
        Ok(ResidentHandle::pooled(block, lane, data.len()))
    }

    /// Re-upload `data` into an existing resident block (synchronous
    /// H2V on the handle's lane). The residence-flip primitive: a
    /// host-modified mirror pushes its bytes back to the device
    /// without re-allocating. `data` must not exceed the handle's
    /// pinned length.
    pub fn write_resident(
        &mut self,
        handle: &ResidentHandle,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
        if handle.is_imported() {
            return Err(imported_on_the_slot_path());
        }
        if data.len() > handle.len() {
            return Err(GpuPeerError::PayloadTooLarge { len: data.len(), max: handle.len() });
        }
        self.unshare_for_write(handle)?;
        let mut payload = Vec::with_capacity(RESIDENT_PARAMS_BYTES + data.len());
        payload.extend_from_slice(&handle.block.to_le_bytes());
        payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
        payload.extend_from_slice(data);
        let t = self.submit_on_lane(handle.lane, layout::OP_H2V, &payload)?;
        let status = self.wait(t, Duration::from_secs(10))?;
        self.reap(t)?;
        if status != STATUS_DONE {
            return Err(GpuPeerError::Unavailable("resident re-upload rejected"));
        }
        Ok(())
    }

    /// Pin a buffer of any size straight into VRAM, bypassing the
    /// doorbell.
    ///
    /// [`Self::pin`] sends its data in a slot payload, so it is
    /// capped by `slot_bytes` - fine for the kilobyte operands a
    /// doorbell op takes, useless for a corpus. This copies host to
    /// device directly and spans as many consecutive pool blocks as
    /// the data needs, which is what a workload that must stay
    /// resident across many calls requires: upload once, query
    /// forever, and only the query's own arguments ever cross again.
    ///
    /// The returned handle names the first block; `resident_ptr` gives
    /// its device address and the span is contiguous by construction.
    /// The handle's lane, which every task on it rides, follows from
    /// the block; [`Self::pin_bulk_on_lane`] takes it as an argument instead.
    pub fn pin_bulk(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
        self.pin_bulk_to(data, None)
    }

    /// [`Self::pin_bulk`] with the handle's lane chosen by the caller,
    /// taken modulo the lane count.
    ///
    /// A lane is routing: the tasks on a handle run through that lane's
    /// ring, in order, on that lane's team. The pool ties no block to a
    /// lane, so any block may be served from any lane, and this is how
    /// a wave lands on the lane whose team matches its width.
    pub fn pin_bulk_on_lane(
        &mut self,
        data: &[u8],
        lane: u32,
    ) -> Result<ResidentHandle, GpuPeerError> {
        self.pin_bulk_to(data, Some(lane))
    }

    /// [`Self::pin`] for bytes more than one holder pins, such as an
    /// operand a pipeline ships again every iteration. When a live shared
    /// pin holds the same bytes, which is the same length and the same
    /// xxh3-128 over them, its handle comes back with one more holder and
    /// nothing crosses the bus; otherwise the bytes are pinned as `pin`
    /// pins them and the handle is shared from then on.
    ///
    /// Each holder calls [`Self::unpin`] once, and the block returns to
    /// the pool with the last. While the block has more than one holder,
    /// [`Self::write_resident`], [`Self::write_resident_bulk`] and
    /// [`Self::write_resident_bulk_at`] refuse it, so no holder sees
    /// another's write; a sole holder's write lands and the block stops
    /// being shared, since its hash no longer names its bytes. A device op
    /// that writes the block is the caller's to keep off a block other
    /// holders read. The hash runs on the calling thread before anything
    /// is uploaded, a cost [`Self::pin`] never pays, and is not
    /// cryptographic: two buffers built to collide would share a block.
    pub fn pin_shared(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
        self.pin_shared_as(data, false)
    }

    /// [`Self::pin_bulk`] shared by content, as [`Self::pin_shared`] is
    /// for the slot path. A bulk and a slot pin of the same bytes are two
    /// shared pins, since their handles are not interchangeable.
    pub fn pin_bulk_shared(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
        self.pin_shared_as(data, true)
    }

    fn pin_shared_as(&mut self, data: &[u8], bulk: bool) -> Result<ResidentHandle, GpuPeerError> {
        let key = SharedKey {
            hash: xxhash_rust::xxh3::xxh3_128(data),
            bytes: data.len() as u64,
            bulk,
        };
        if let Some(entry) = self.shared.by_key.get_mut(&key) {
            entry.holders = match entry.holders.checked_add(1) {
                Some(holders) => holders,
                None => return Err(GpuPeerError::Unavailable("a shared pin's holder count is full")),
            };
            return Ok(entry.handle);
        }
        let handle = if bulk { self.pin_bulk(data)? } else { self.pin(data)? };
        self.shared.by_key.insert(key, SharedPin { handle, holders: 1 });
        self.shared.by_block.insert(handle.block, key);
        Ok(handle)
    }

    /// Before a write lands in `handle`'s block: refused while the block
    /// is shared with another holder, and the block taken out of the share
    /// table when this is its sole holder.
    fn unshare_for_write(&mut self, handle: &ResidentHandle) -> Result<(), GpuPeerError> {
        let Some(key) = self.shared.by_block.get(&handle.block).copied() else {
            return Ok(());
        };
        if let Some(entry) = self.shared.by_key.get(&key)
            && entry.holders > 1
        {
            return Err(GpuPeerError::Unavailable("a shared resident block has other holders"));
        }
        self.shared.by_key.remove(&key);
        self.shared.by_block.remove(&handle.block);
        Ok(())
    }

    fn pin_bulk_to(
        &mut self,
        data: &[u8],
        lane: Option<u32>,
    ) -> Result<ResidentHandle, GpuPeerError> {
        let first = self.alloc_bulk(data.len())?;
        self.ship(first, data)?;
        let lanes = self.region.geometry().lanes.max(1);
        Ok(ResidentHandle::pooled(
            first,
            lane.map_or(first % lanes, |chosen| chosen % lanes),
            data.len(),
        ))
    }

    /// Claim the consecutive pool blocks `bytes` needs, at least one, and
    /// return the first.
    fn alloc_bulk(&mut self, bytes: usize) -> Result<u32, GpuPeerError> {
        let pool = self
            .pool
            .as_mut()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        let need = bytes.div_ceil((pool.block_bytes() as usize).max(1)).max(1);
        if need > pool.free_blocks() {
            return Err(GpuPeerError::Unavailable("resident pool exhausted"));
        }
        pool.alloc_span(need as u32)
            .ok_or(GpuPeerError::Unavailable("no contiguous resident span"))
    }

    /// Copy `data` host to device into the span starting at block `first`
    /// and wait for the copy. The span must cover `data`.
    fn ship(&self, first: u32, data: &[u8]) -> Result<(), GpuPeerError> {
        let pool = self
            .pool
            .as_ref()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        let dst = pool.block_ptr(first);
        // SAFETY: `dst` is the pool's own device allocation, and the caller
        // holds a span from it that covers `data.len()` bytes.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                dst,
                data,
                self.wide_stream.cu_stream() as _,
            )
            .map_err(|e| GpuPeerError::Driver(format!("pin_bulk htod: {e:?}")))?;
        }
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("pin_bulk sync: {e:?}")))
    }

    /// Overwrite a [`Self::pin_bulk`] span host-to-device directly,
    /// for the small per-call operands a resident workload still
    /// changes (a query's needle, a result counter's reset). Into an
    /// imported buffer, `data` must fit the buffer.
    pub fn write_resident_bulk(
        &mut self,
        handle: &ResidentHandle,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
        let (dst, len) = self.resident_ptr(handle)?;
        if handle.is_imported() && data.len() > len {
            return Err(GpuPeerError::Unavailable("the write runs past the imported buffer"));
        }
        self.unshare_for_write(handle)?;
        // SAFETY: `dst` is the pool's own device span for this handle.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                dst,
                data,
                self.wide_stream.cu_stream() as _,
            )
            .map_err(|e| GpuPeerError::Driver(format!("write_resident_bulk: {e:?}")))?;
        }
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("write_resident_bulk sync: {e:?}")))
    }

    /// Read a [`Self::pin_bulk`] span device-to-host directly. From an
    /// imported buffer, `out` must fit the buffer.
    pub fn fetch_bulk(
        &mut self,
        handle: &ResidentHandle,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
        let (src, len) = self.resident_ptr(handle)?;
        if handle.is_imported() && out.len() > len {
            return Err(GpuPeerError::Unavailable("the read runs past the imported buffer"));
        }
        // SAFETY: `src` is the pool's own device span for this handle.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                out,
                src,
                self.wide_stream.cu_stream() as _,
            )
            .map_err(|e| GpuPeerError::Driver(format!("fetch_bulk: {e:?}")))?;
        }
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("fetch_bulk sync: {e:?}")))
    }

    /// Read `out.len()` bytes of a [`Self::pin_bulk`] span, starting
    /// `offset` bytes in, device-to-host.
    pub fn fetch_bulk_at(
        &mut self,
        handle: &ResidentHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
        let (base, len) = self.resident_ptr(handle)?;
        if out.len() > len || offset > len - out.len() {
            return Err(GpuPeerError::Unavailable("the read runs past the resident span"));
        }
        // SAFETY: the bytes are inside the pool's own device span for this handle.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                out,
                base + offset as u64,
                self.wide_stream.cu_stream() as _,
            )
            .map_err(|e| GpuPeerError::Driver(format!("fetch_bulk_at: {e:?}")))?;
        }
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("fetch_bulk_at sync: {e:?}")))
    }

    /// Overwrite `data.len()` bytes of a [`Self::pin_bulk`] span, starting
    /// `offset` bytes in, host-to-device.
    pub fn write_resident_bulk_at(
        &mut self,
        handle: &ResidentHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
        let (base, len) = self.resident_ptr(handle)?;
        if data.len() > len || offset > len - data.len() {
            return Err(GpuPeerError::Unavailable("the write runs past the resident span"));
        }
        self.unshare_for_write(handle)?;
        // SAFETY: the bytes are inside the pool's own device span for this handle.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                base + offset as u64,
                data,
                self.wide_stream.cu_stream() as _,
            )
            .map_err(|e| GpuPeerError::Driver(format!("write_resident_bulk_at: {e:?}")))?;
        }
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("write_resident_bulk_at sync: {e:?}")))
    }

    /// [`Self::pin`] without waiting: zero-synchronization prefetch.
    /// The upload rides the handle's lane, and lane FIFO order is the
    /// dependency order - any task submitted on this handle
    /// afterward executes after the data has landed, with no fence,
    /// no event, no wait anywhere. The returned upload ticket must be
    /// reaped first among the lane's tickets (in-order reap rule).
    pub fn pin_prefetch(
        &mut self,
        data: &[u8],
    ) -> Result<(ResidentHandle, Ticket), GpuPeerError> {
        let pool = self
            .pool
            .as_mut()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        let block_bytes = pool.block_bytes() as usize;
        if data.len() > block_bytes
            || data.len() + RESIDENT_PARAMS_BYTES > self.region.geometry().payload_max()
        {
            return Err(GpuPeerError::PayloadTooLarge {
                len: data.len(),
                max: block_bytes
                    .min(self.region.geometry().payload_max() - RESIDENT_PARAMS_BYTES),
            });
        }
        let block = pool
            .alloc()
            .ok_or(GpuPeerError::Unavailable("resident pool exhausted"))?;
        let lane = block % self.region.geometry().lanes;
        let mut payload = Vec::with_capacity(RESIDENT_PARAMS_BYTES + data.len());
        payload.extend_from_slice(&block.to_le_bytes());
        payload.extend_from_slice(&(data.len() as u32).to_le_bytes());
        payload.extend_from_slice(data);
        let t = self.submit_on_lane(lane, layout::OP_H2V, &payload)?;
        Ok((ResidentHandle::pooled(block, lane, data.len()), t))
    }

    /// Submit a user opcode (>= [`layout::OP_USER_BASE`], implemented
    /// by the CUDA source registered via
    /// [`GpuPeerConfig::user_ops_cuda`]). With a handle, the task
    /// rides the handle's lane (ordered with its other tasks) and the
    /// hook receives the resident block, or the device address of a
    /// buffer from [`Self::import_external_buffer`], with the handle's
    /// length as its `count`; without one it round-robins and the hook
    /// receives a null block. `args` land at payload+8 (the hook's
    /// argument/result space).
    pub fn submit_user(
        &mut self,
        op: u32,
        handle: Option<&ResidentHandle>,
        args: &[u8],
    ) -> Result<Ticket, GpuPeerError> {
        if op < layout::OP_USER_BASE {
            return Err(GpuPeerError::Unavailable("op below OP_USER_BASE"));
        }
        match handle {
            Some(h) if h.is_imported() => self.submit_user_imported(op, h, args, h.lane),
            Some(h) => {
                let payload = user_payload(h.block, op_count(h.bytes)?, args);
                self.submit_on_lane(h.lane, op, &payload)
            }
            None => self.submit(op, &user_payload(layout::NO_BLOCK, 0, args)),
        }
    }

    /// A user op on an imported buffer, on `lane`. The slot's side entry
    /// names the buffer, and the submission is recorded against it, so
    /// [`Self::unpin`] refuses to release the buffer until it has run.
    fn submit_user_imported(
        &mut self,
        op: u32,
        handle: &ResidentHandle,
        args: &[u8],
        lane: u32,
    ) -> Result<Ticket, GpuPeerError> {
        let (addr, len) = self.imported(handle)?;
        let payload = user_payload(layout::EXTERNAL_BLOCK, op_count(len)?, args);
        let t = self.submit_external_on_lane(lane, op, &payload, addr, len)?;
        self.imports.note_submission(handle.import, t.lane, t.seq);
        Ok(t)
    }

    /// [`Self::submit_on_lane`] for a slot whose side entry names the
    /// imported buffer at `addr`, `len` bytes long.
    fn submit_external_on_lane(
        &mut self,
        lane: u32,
        op: u32,
        payload: &[u8],
        addr: u64,
        len: u64,
    ) -> Result<Ticket, GpuPeerError> {
        let t0 = Instant::now();
        loop {
            if let Some(t) = self
                .lane_set
                .try_submit_on_external(&self.region, lane, op, payload, addr, len)?
            {
                self.poller.ensure_running(&self.region, t.lane)?;
                return Ok(t);
            }
            self.poller.ensure_running(&self.region, lane)?;
            if t0.elapsed() > Duration::from_secs(10) {
                return Err(GpuPeerError::Timeout);
            }
            std::thread::yield_now();
        }
    }

    /// The device address and length of the live import `handle` names.
    fn imported(&self, handle: &ResidentHandle) -> Result<(u64, u64), GpuPeerError> {
        let import = self.imports.get(handle.import, handle.import_id)?;
        Ok((import.addr, import.len))
    }

    /// [`Self::submit_user`] pinned to `lane`, for diagnostics that
    /// need to control which lane's blocks stay warm.
    ///
    /// A handle's own lane owns its resident block, so passing a
    /// different lane here reads that block from another lane's
    /// team. Pass `None` unless the op does not touch resident data.
    /// `lane` is taken modulo the lane count.
    pub fn submit_user_on_lane(
        &mut self,
        op: u32,
        handle: Option<&ResidentHandle>,
        args: &[u8],
        lane: u32,
    ) -> Result<Ticket, GpuPeerError> {
        if op < layout::OP_USER_BASE {
            return Err(GpuPeerError::Unavailable("op below OP_USER_BASE"));
        }
        let lane = lane % self.region.geometry().lanes.max(1);
        match handle {
            Some(h) if h.is_imported() => self.submit_user_imported(op, h, args, lane),
            Some(h) => {
                let payload = user_payload(h.block, op_count(h.bytes)?, args);
                self.submit_on_lane(lane, op, &payload)
            }
            None => self.submit_on_lane(lane, op, &user_payload(layout::NO_BLOCK, 0, args)),
        }
    }

    /// Submit a resident-block task (`OP_ADD1_F32_V` / `OP_SUM_U32_V`).
    /// Only the 8-byte param header crosses the bus; the data stays
    /// in VRAM. Tasks on one handle execute in submission order (lane
    /// FIFO).
    pub fn submit_resident(
        &mut self,
        op: u32,
        handle: &ResidentHandle,
    ) -> Result<Ticket, GpuPeerError> {
        if handle.is_imported() {
            return Err(imported_on_the_slot_path());
        }
        let mut params = [0u8; RESIDENT_PARAMS_BYTES];
        params[..4].copy_from_slice(&handle.block.to_le_bytes());
        params[4..].copy_from_slice(&op_count(handle.bytes)?.to_le_bytes());
        self.submit_on_lane(handle.lane, op, &params)
    }

    /// Download a resident block into `out` (synchronous; same lane
    /// discipline as [`Self::pin`]). `out` receives
    /// `min(out.len(), handle.len())` bytes.
    pub fn fetch(
        &mut self,
        handle: &ResidentHandle,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
        if handle.is_imported() {
            return Err(imported_on_the_slot_path());
        }
        let mut params = [0u8; RESIDENT_PARAMS_BYTES];
        params[..4].copy_from_slice(&handle.block.to_le_bytes());
        params[4..].copy_from_slice(&op_count(handle.bytes)?.to_le_bytes());
        let t = self.submit_on_lane(handle.lane, OP_V2H, &params)?;
        let status = self.wait(t, Duration::from_secs(10))?;
        if status != STATUS_DONE {
            self.reap(t)?;
            return Err(GpuPeerError::Unavailable("resident download rejected"));
        }
        let n = out.len().min(handle.len());
        let mut buf = vec![0u8; RESIDENT_PARAMS_BYTES + n];
        let read = self.read_result(t, &mut buf);
        self.reap(t)?;
        read?;
        out[..n].copy_from_slice(&buf[RESIDENT_PARAMS_BYTES..]);
        Ok(())
    }

    /// Return the handle's block to the pool. The caller is done
    /// with the data (any still-queued tasks on the lane complete
    /// first by lane order before a new pin can reuse the block's
    /// lane slot).
    ///
    /// A handle from [`Self::import_external_buffer`] is released
    /// instead: unmapped and its import destroyed, after the wide stream
    /// drains. While a task submitted on it has not finished, the
    /// release is refused and the handle stays valid for another try.
    pub fn unpin(&mut self, handle: ResidentHandle) -> Result<(), GpuPeerError> {
        if handle.is_imported() {
            return self.release_import(&handle);
        }
        // A shared pin's block stays while it has another holder.
        if let Some(key) = self.shared.by_block.get(&handle.block).copied() {
            if let Some(entry) = self.shared.by_key.get_mut(&key)
                && entry.holders > 1
            {
                entry.holders -= 1;
                return Ok(());
            }
            self.shared.by_key.remove(&key);
            self.shared.by_block.remove(&handle.block);
        }
        let pool = self
            .pool
            .as_mut()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        // A pin_bulk handle spans every block its bytes cover.
        let span = (handle.bytes as usize)
            .div_ceil(pool.block_bytes().max(1) as usize)
            .max(1) as u32;
        for b in handle.block..handle.block + span {
            pool.release(b);
        }
        Ok(())
    }

    /// Resident-pool stats: (free blocks, total blocks); zeros when
    /// the pool is disabled.
    pub fn pool_stats(&self) -> (usize, u32) {
        match &self.pool {
            Some(p) => (p.free_blocks(), p.blocks()),
            None => (0, 0),
        }
    }

    /// Whether the resident pool is generic compressible memory; false
    /// when the pool is disabled.
    pub fn pool_compressed(&self) -> bool {
        self.pool.as_ref().is_some_and(VramPool::compressed)
    }

    /// Import a buffer another API exported and map it as device memory:
    /// a D3D12 heap or committed resource shared through an NT handle, or
    /// Vulkan memory exported as an opaque Win32 handle or file
    /// descriptor, allocated on this peer's device.
    ///
    /// The handle returned is used like a pinned span. A user op submitted
    /// with it through [`Self::submit_user`] receives the buffer's device
    /// address as its `block` and `desc.len` as its `count`;
    /// [`Self::resident_ptr`] gives the address to a wide kernel; the bulk
    /// copies ([`Self::write_resident_bulk`], [`Self::fetch_bulk`] and
    /// their `_at` forms) write and read it; [`Self::submit_copy`] moves a
    /// pool span into it for the built-in ops, which write pool blocks.
    /// The slot path ([`Self::write_resident`], [`Self::fetch`],
    /// [`Self::submit_resident`]) refuses it. [`Self::unpin`] releases it,
    /// and dropping the peer releases any still imported.
    ///
    /// The other API reads what was written once the work has finished:
    /// wait for the tickets, then [`Self::signal_external`].
    pub fn import_external_buffer(
        &mut self,
        desc: ExternalBufferDesc<'_>,
    ) -> Result<ResidentHandle, GpuPeerError> {
        self._ctx
            .bind_to_thread()
            .map_err(|e| GpuPeerError::Driver(format!("bind_to_thread: {e:?}")))?;
        let (memory, addr) = external::import_memory(&desc)?;
        let lanes = self.region.geometry().lanes.max(1);
        let (import, import_id) = self.imports.insert(memory, addr, desc.len, lanes);
        Ok(ResidentHandle {
            block: layout::EXTERNAL_BLOCK,
            lane: desc.lane.map_or(import % lanes, |chosen| chosen % lanes),
            bytes: desc.len,
            import,
            import_id,
        })
    }

    /// Copy the resident span `src` into the imported buffer `dst`,
    /// `offset` bytes in, as a built-in op on `src`'s lane. It runs after
    /// every task submitted on that lane before it, so what an op left in
    /// the span is what arrives. The whole span is copied, and it must fit
    /// the buffer from `offset`.
    pub fn submit_copy(
        &mut self,
        src: &ResidentHandle,
        dst: &ResidentHandle,
        offset: u64,
    ) -> Result<Ticket, GpuPeerError> {
        if src.is_imported() {
            return Err(GpuPeerError::Unavailable("a copy's source is a resident span"));
        }
        if !dst.is_imported() {
            return Err(GpuPeerError::Unavailable("a copy's target is an imported buffer"));
        }
        if self.pool.is_none() {
            return Err(GpuPeerError::Unavailable("resident pool disabled"));
        }
        let (addr, len) = self.imported(dst)?;
        let count = op_count(src.bytes)?;
        if offset > len || u64::from(count) > len - offset {
            return Err(GpuPeerError::Unavailable(
                "the copy runs past the end of the imported buffer",
            ));
        }
        let mut payload = [0u8; RESIDENT_PARAMS_BYTES + 8];
        payload[..4].copy_from_slice(&src.block.to_le_bytes());
        payload[4..8].copy_from_slice(&count.to_le_bytes());
        payload[8..].copy_from_slice(&offset.to_le_bytes());
        let t = self.submit_external_on_lane(src.lane, layout::OP_V2X, &payload, addr, len)?;
        self.imports.note_submission(dst.import, t.lane, t.seq);
        Ok(t)
    }

    /// Import a semaphore another API exported: a shared D3D12 fence, or
    /// a Vulkan timeline semaphore exported as an opaque Win32 handle or
    /// file descriptor. [`Self::signal_external`] sets it.
    pub fn import_external_semaphore(
        &self,
        handle: ExternalSemaphoreHandle<'_>,
    ) -> Result<ExternalSemaphore, GpuPeerError> {
        self._ctx
            .bind_to_thread()
            .map_err(|e| GpuPeerError::Driver(format!("bind_to_thread: {e:?}")))?;
        external::import_semaphore(handle, &self.wide_stream)
    }

    /// Set an imported semaphore to `value`, for the other API to wait on.
    ///
    /// The signal is queued on [`Self::wide_stream`] and runs after the
    /// wide launches queued there before it. A doorbell op's writes are
    /// covered once its ticket has been waited on, so the call belongs
    /// after [`Self::wait`] on the tickets that wrote the buffer, or after
    /// queueing the wide launches that did. It returns without waiting for
    /// the signal to run.
    ///
    /// The values the peer signals must rise past any the other API has
    /// already queued a signal of on the same fence. On an RTX 5070 under
    /// Windows 11, with a D3D12 queue told to signal 11 on a fence, a
    /// signal of 10 on it was refused with `CUDA_ERROR_INVALID_VALUE`, and
    /// the queue's wait lasted until the fence was set from the CPU. The
    /// other API's own progress belongs on a fence of its own.
    pub fn signal_external(
        &self,
        semaphore: &ExternalSemaphore,
        value: u64,
    ) -> Result<(), GpuPeerError> {
        if !Arc::ptr_eq(semaphore.stream(), &self.wide_stream) {
            return Err(GpuPeerError::Unavailable("the semaphore was imported by another peer"));
        }
        self._ctx
            .bind_to_thread()
            .map_err(|e| GpuPeerError::Driver(format!("bind_to_thread: {e:?}")))?;
        semaphore.signal(value)
    }

    /// The LUID of this peer's device, as D3D12 and DXGI report an
    /// adapter's; `None` outside Windows.
    pub fn device_luid(&self) -> Option<[u8; 8]> {
        external::device_luid(self.device_ordinal)
    }

    /// The UUID of this peer's device, as Vulkan reports a physical
    /// device's `deviceUUID`.
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
        external::device_uuid(self.device_ordinal)
    }

    /// Release an imported buffer once nothing still gets to it.
    fn release_import(&mut self, handle: &ResidentHandle) -> Result<(), GpuPeerError> {
        let import = self.imports.get(handle.import, handle.import_id)?;
        let addr = import.addr;
        for (lane, seq) in import.newest() {
            if self.lane_set.is_pending(&self.region, lane, seq) {
                return Err(GpuPeerError::Unavailable(
                    "a task on the imported buffer has not finished",
                ));
            }
        }
        // Wide launches and the bulk copies get to it on the wide stream.
        self.sync_wide()?;
        self.scrub_side_entries(addr);
        self.imports.release(handle.import, handle.import_id)
    }

    /// Clear every side entry naming `addr`, so no later slot gets to a
    /// buffer released from that address.
    fn scrub_side_entries(&self, addr: u64) {
        let g = self.region.geometry();
        for lane in 0..g.lanes {
            for seq in 0..g.slots_per_lane {
                let off = g.side_entry_off(lane, seq);
                if self.region.load_u64(off) == addr {
                    self.region.store_u64(off, 0);
                    self.region.store_u64(off + 8, 0);
                }
            }
        }
        self.region.release_fence();
    }

    /// Raw device address and byte length of a resident handle's
    /// block, or of an imported buffer. A wide-launch kernel targets
    /// this base directly.
    pub fn resident_ptr(&self, handle: &ResidentHandle) -> Result<(u64, usize), GpuPeerError> {
        if handle.is_imported() {
            let (addr, len) = self.imported(handle)?;
            return Ok((addr, len as usize));
        }
        let pool = self
            .pool
            .as_ref()
            .ok_or(GpuPeerError::Unavailable("resident pool disabled"))?;
        Ok((pool.block_ptr(handle.block), handle.len()))
    }

    /// NVRTC-compile a caller-authored full `__global__` kernel for
    /// the wide-launch path. The source is standalone (it is not
    /// composed with the poller); `entry` names the `extern "C"`
    /// entry point. Requires the NVRTC runtime; returns a driver
    /// error where it is absent.
    ///
    /// The kernel's signature is `(T0* p0, .., Tn* pn, u32 s0, ..)` -
    /// pointer arguments first (device addresses from
    /// [`Self::resident_ptr`]), then u32 scalars - matching the
    /// `ptrs` and `scalars` passed to [`Self::launch_wide`]. Write a
    /// grid-stride loop so any grid size is correct.
    pub fn compile_wide_kernel(&self, src: &str, entry: &str) -> Result<WideKernel, GpuPeerError> {
        if !nvrtc_loadable() {
            return Err(GpuPeerError::Driver(
                "compiling a wide kernel needs NVRTC, and this host has none to load".to_string(),
            ));
        }
        let ptx = cudarc::nvrtc::compile_ptx(src)
            .map_err(|e| GpuPeerError::Driver(format!("wide-kernel NVRTC compile: {e:?}")))?;
        self.load_wide_kernel(ptx, entry)
    }

    /// Load a wide-launch kernel from PTX text (pre-generated, driver-
    /// JIT'd; no NVRTC needed). Same signature contract as
    /// [`Self::compile_wide_kernel`].
    pub fn load_wide_kernel_ptx(&self, ptx: &str, entry: &str) -> Result<WideKernel, GpuPeerError> {
        self.load_wide_kernel(Ptx::from_src(ptx), entry)
    }

    fn load_wide_kernel(&self, ptx: Ptx, entry: &str) -> Result<WideKernel, GpuPeerError> {
        let module = self
            ._ctx
            .load_module(ptx)
            .map_err(|e| GpuPeerError::Driver(format!("wide-kernel PTX load: {e:?}")))?;
        let func = module
            .load_function(entry)
            .map_err(|e| GpuPeerError::Driver(format!("wide-kernel entry `{entry}`: {e:?}")))?;
        Ok(WideKernel { _module: module, func })
    }

    /// The CUDA context this peer runs on, for consumers that bind
    /// their own library handles or allocate device memory the wide
    /// kernels then read.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self._ctx
    }

    /// The stream wide launches run on. Work a consumer enqueues here
    /// (its own kernels, library calls) is FIFO-ordered with
    /// [`Self::launch_wide_async`] launches and fenced by
    /// [`Self::sync_wide`].
    pub fn wide_stream(&self) -> &Arc<CudaStream> {
        &self.wide_stream
    }

    /// Enqueue a [`WideKernel`] on the resident stream without
    /// synchronizing. Pointer arguments come first, then u32 scalars,
    /// matching the kernel signature; `grid_blocks` = 0 auto-sizes the
    /// grid from `scalars[0]` (an element count).
    fn launch_wide_inner(
        &self,
        kernel: &WideKernel,
        grid_blocks: u32,
        block_threads: u32,
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<(), GpuPeerError> {
        let block = block_threads.clamp(1, 1024);
        let grid = if grid_blocks == 0 {
            scalars.first().copied().unwrap_or(1).div_ceil(block).max(1)
        } else {
            grid_blocks
        };
        let mut b = self.wide_stream.launch_builder(&kernel.func);
        for p in ptrs {
            b.arg(p);
        }
        for s in scalars {
            b.arg(s);
        }
        // SAFETY: the caller's kernel signature matches (ptrs as
        // device-pointer args, then u32 scalars); the arg values are
        // in the caller's slices for the duration of the launch.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| GpuPeerError::Driver(format!("wide launch: {e:?}")))?;
        Ok(())
    }

    /// Launch a [`WideKernel`] across `grid_blocks x block_threads`
    /// threads and block until it finishes. This is the full-device
    /// path a large resident op takes instead of the one-block
    /// doorbell op. One-off convenience: it pays a stream sync (a
    /// WDDM command-buffer flush) per call. For a chain of many small
    /// dependent kernels use [`Self::launch_wide_async`] +
    /// [`Self::sync_wide`], which pays a single flush for the whole batch.
    pub fn launch_wide(
        &self,
        kernel: &WideKernel,
        grid_blocks: u32,
        block_threads: u32,
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<(), GpuPeerError> {
        self.launch_wide_inner(kernel, grid_blocks, block_threads, ptrs, scalars)?;
        self.sync_wide()
    }

    /// Enqueue a [`WideKernel`] on the resident stream and return
    /// immediately - no sync. The resident stream is FIFO, so kernels
    /// queued back to back run in order and a dependent chain is
    /// correct without a per-kernel sync. Queue the whole batch, then
    /// call [`Self::sync_wide`] once. This is the WDDM-friendly path
    /// for a many-small-dependent-kernel workload, where a sync per
    /// call would flush the command buffer N times.
    pub fn launch_wide_async(
        &self,
        kernel: &WideKernel,
        grid_blocks: u32,
        block_threads: u32,
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<(), GpuPeerError> {
        self.launch_wide_inner(kernel, grid_blocks, block_threads, ptrs, scalars)
    }

    /// Block until every enqueued wide launch on the resident stream
    /// has finished. One flush for a whole [`Self::launch_wide_async`]
    /// batch.
    pub fn sync_wide(&self) -> Result<(), GpuPeerError> {
        self.wide_stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("wide sync: {e:?}")))
    }

    /// Quiesce the doorbell poller: force its resident quantum to exit
    /// and hold off relaunches until [`Self::resume_poller`]. The
    /// poller busy-polls its lanes while resident, so a live poller
    /// steals SM occupancy and L2 bandwidth from a concurrent wide op.
    /// Pause it around a heavy wide batch to give the whole device to
    /// that batch, then resume. Small doorbell ops submitted while
    /// paused simply queue and are consumed after resume.
    pub fn pause_poller(&mut self) -> Result<(), GpuPeerError> {
        self.poller.pause(&self.region)
    }

    /// Undo [`Self::pause_poller`]; the next submit relaunches the
    /// poller.
    pub fn resume_poller(&mut self) {
        self.poller.resume();
    }

    /// Whether the doorbell poller is currently paused.
    #[inline]
    pub fn poller_paused(&self) -> bool {
        self.poller.is_paused()
    }

    /// The device's L2-persistence ceilings (set-aside + window max).
    pub fn l2_capability(&self) -> Result<L2Capability, GpuPeerError> {
        L2Capability::query(self._ctx_ref())
    }

    /// Measure L2 persistence on this device: the same hammer kernel
    /// timed with the hot working set pinned in L2 versus streaming.
    /// See [`l2_persist::benchmark`].
    pub fn l2_benchmark(
        &self,
        hot_bytes: usize,
        pol_bytes: usize,
        iters: u32,
        runs: u32,
    ) -> Result<L2BenchReport, GpuPeerError> {
        l2_persist::benchmark(self._ctx_ref(), hot_bytes, pol_bytes, iters, runs)
    }

    #[inline]
    fn _ctx_ref(&self) -> &Arc<CudaContext> {
        &self._ctx
    }
}

impl Drop for GpuPeer {
    fn drop(&mut self) {
        self.poller.shutdown(&self.region);
        // The pool and the imported buffers are released with the fields;
        // a wide launch still queued may be using either.
        if let Err(e) = self.wide_stream.synchronize() {
            notice!("flynnel gpu_peer: the wide stream did not drain at shutdown: {e:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether this host can run the tests that need a device, naming
    /// on stdout the ones it turns into no-ops.
    fn device_present(test_name: &str) -> bool {
        if crate::backend::detect::cuda_available() {
            return true;
        }
        println!("{test_name}: no CUDA driver on this host, so the test body did not run");
        false
    }

    /// The foreign-context detector fires, and the ordering that lets
    /// it fire is what this pins.
    ///
    /// cudarc's `CudaContext::new` ends in `bind_to_thread`, so a
    /// detector that read the current context once the peer's own had
    /// been created would compare that context against itself, report
    /// nothing on every host, and be indistinguishable from a working
    /// guard. Moving the read in `init` below the creation makes this
    /// test go quiet, which is the regression it exists to catch.
    ///
    /// Requires a CUDA device.
    #[test]
    fn init_reports_displacing_a_foreign_context() {
        if !device_present("init_reports_displacing_a_foreign_context") {
            return;
        }
        // A non-primary context is the only thing the peer's primary
        // context can displace; every consumer today holds the primary
        // one, where there is nothing to report.
        let foreign = CudaContext::new_non_primary(0, 0)
            .expect("a CUDA device is required for this test");
        foreign.bind_to_thread().expect("make the foreign context current");
        let before = current_context().expect("the foreign context is current");

        let peer = GpuPeer::init(GpuPeerConfig::default()).expect("peer init");
        assert!(
            peer.displaced_foreign_context(),
            "init replaced a context the caller had current and must report it"
        );

        let after = current_context().expect("a context is current after init");
        assert_ne!(
            after, before,
            "the report is only meaningful if the context actually changed"
        );
    }

    /// A device pointer from a displaced context is rejected rather
    /// than silently misread.
    ///
    /// This is what sets how loud the displacement report has to be.
    /// If the driver refuses the pointer, a consumer whose context was
    /// replaced gets a CUDA error at its next launch - confusing and
    /// far from the cause, but not silent. If instead the pointer reads
    /// as valid and returns another context's memory, the report is the
    /// only warning that will ever arrive, and its absence would cost
    /// wrong numbers rather than a failed call.
    ///
    /// Allocates under a non-primary context, lets `init` rebind the
    /// thread to the primary one, then reads the pointer back through
    /// the raw driver API while the primary context is current.
    ///
    /// Requires a CUDA device.
    #[test]
    fn a_pointer_from_a_displaced_context_is_refused_not_misread() {
        if !device_present("a_pointer_from_a_displaced_context_is_refused_not_misread") {
            return;
        }
        const N: usize = 256;
        const PATTERN: u8 = 0xAB;

        let foreign = CudaContext::new_non_primary(0, 0)
            .expect("a CUDA device is required for this test");
        foreign.bind_to_thread().expect("make the foreign context current");

        let mut dptr: cu::CUdeviceptr = 0;
        // SAFETY: the foreign context is current; dptr is an out
        // parameter written only on success.
        let alloc = unsafe { cu::cuMemAlloc_v2(&mut dptr, N) };
        assert_eq!(alloc, cu::CUresult::CUDA_SUCCESS, "allocate under the foreign context");
        // SAFETY: dptr owns N bytes in the current context.
        let set = unsafe { cu::cuMemsetD8_v2(dptr, PATTERN, N) };
        assert_eq!(set, cu::CUresult::CUDA_SUCCESS);
        // SAFETY: no arguments; drains the fill before the rebind.
        let sync = unsafe { cu::cuCtxSynchronize() };
        assert_eq!(sync, cu::CUresult::CUDA_SUCCESS);

        let peer = GpuPeer::init(GpuPeerConfig::default()).expect("peer init");
        assert!(
            peer.displaced_foreign_context(),
            "the peer must have replaced the context this pointer belongs to, \
             or the test is not exercising a displacement at all"
        );

        let mut back = [0u8; N];
        // SAFETY: back is N bytes of writable host memory. dptr belongs
        // to the displaced context, which is the condition under test;
        // the driver reports what it thinks of that through the return
        // code rather than by writing.
        let copy = unsafe {
            cu::cuMemcpyDtoH_v2(back.as_mut_ptr().cast::<core::ffi::c_void>(), dptr, N)
        };

        // Which branch this takes is the finding, so it is reported
        // rather than only asserted: a one-sided assertion passes
        // whichever result the driver returns and would leave the question
        // open.
        if copy == cu::CUresult::CUDA_SUCCESS {
            let intact = back.iter().all(|&b| b == PATTERN);
            println!(
                "displaced-context pointer: driver accepted the read, bytes \
                 {} what was written",
                if intact { "match" } else { "do not match" }
            );
            assert!(
                intact,
                "the driver accepted a pointer from the displaced context and \
                 returned bytes that are not the ones written to it. That is a \
                 silent cross-context read, and the displacement report is then \
                 the only warning a consumer will ever get"
            );
        } else {
            println!("displaced-context pointer: driver REFUSED the read with {copy:?}");
        }

        // SAFETY: freeing under whichever context now owns it; a
        // failure here is the same class of refusal being measured and
        // is not a reason to fail the test.
        let _free: cu::CUresult = unsafe { cu::cuMemFree_v2(dptr) };
    }

    /// The detector stays quiet when there is nothing to displace.
    ///
    /// Without this, a detector that reported unconditionally would
    /// pass the test above while being useless.
    #[test]
    fn init_reports_nothing_when_it_displaces_nothing() {
        if !device_present("init_reports_nothing_when_it_displaces_nothing") {
            return;
        }
        let peer = GpuPeer::init(GpuPeerConfig::default())
            .expect("a CUDA device is required for this test");
        assert!(
            !peer.displaced_foreign_context(),
            "the peer's own primary context is not a foreign one"
        );
    }

    /// A PTX version no driver reads. Tests use it in place of the
    /// checked-in linked poller to reproduce a driver older than the
    /// toolchain that made it.
    const REFUSED_POLLER: &str = ".version 99.0\n.target sm_75\n.address_size 64\n";

    /// A driver that refuses the linked poller's PTX gets NVRTC's build of
    /// the same source in its place, and the caller's ops still link.
    ///
    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_refused_linked_poller_is_rebuilt_by_nvrtc() {
        if !device_present("a_refused_linked_poller_is_rebuilt_by_nvrtc") {
            return;
        }
        let opts = cudarc::nvrtc::CompileOptions {
            options: vec!["-rdc=true".to_string()],
            arch: Some("compute_75"),
            ..Default::default()
        };
        let user = cudarc::nvrtc::compile_ptx_with_opts(
            "extern \"C\" __device__ unsigned flynnel_user_op(unsigned op, unsigned char* block, \
             unsigned count, volatile unsigned char* payload, unsigned team_rank, unsigned team_size) \
             { return 1u; }",
            opts,
        )
        .expect("NVRTC builds the user op")
        .to_src();
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        ctx.bind_to_thread().expect("bind the context");
        assert!(
            matches!(
                linked_cubin(REFUSED_POLLER, UserObjects::Ptx(std::slice::from_ref(&user))),
                Err(LinkFailure::PollerRefused(_))
            ),
            "the driver refuses the substitute as the poller's own text"
        );
        let module = linked_module(&ctx, REFUSED_POLLER, UserObjects::Ptx(std::slice::from_ref(&user)), nvrtc_loadable)
            .expect("NVRTC's build of the poller links in its place");
        module.load_function("flynnel_peer_poller").expect("the rebuilt poller is in the module");
    }

    /// A driver that refuses the linked poller's PTX on a host without
    /// NVRTC gets a driver error that contains the refusal, where cudarc's
    /// loader would panic at the first NVRTC call.
    ///
    /// Requires a CUDA device.
    #[test]
    fn a_refused_linked_poller_without_nvrtc_is_a_driver_error() {
        if !device_present("a_refused_linked_poller_without_nvrtc_is_a_driver_error") {
            return;
        }
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        ctx.bind_to_thread().expect("bind the context");
        let message = match linked_module(&ctx, REFUSED_POLLER, UserObjects::Ptx(&[]), || false) {
            Err(GpuPeerError::Driver(message)) => message,
            Err(other) => panic!("a refused poller without NVRTC is a driver error, not {other:?}"),
            Ok(_) => panic!("a refused poller without NVRTC cannot load"),
        };
        assert!(message.contains("no NVRTC"), "the error names the missing NVRTC: {message}");
        assert!(message.contains("was refused ("), "the error contains the driver's refusal: {message}");
    }

    /// A wave op stepping a binary tree's frontier through the header's
    /// helpers, built as relocatable PTX the way a caller's toolchain
    /// builds one.
    const LINKED_WAVE_OP: &str = r#"
#include "flynnel_wave.cuh"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (op != 400u) return 1u;
    u32 limit = ((volatile unsigned*)payload)[0];
    flw_slice s;
    u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
    if (bad != 0u) return bad;
    while (s.running) {
        for (u32 k = flw_first(&s); k < s.end; k += flw_stride(&s)) {
            u32 id = flw_id(&s, k);
            if ((id >> 24) < limit) {
                u32 child = ((id >> 24) + 1u) << 24;
                u32 serial = (id & 0xFFFFFFu) << 1;
                flw_push(&s, child | (serial & 0xFFFFFFu));
                flw_push(&s, child | ((serial | 1u) & 0xFFFFFFu));
            }
        }
        flw_generation_end(&s);
    }
    return flw_slice_end(&s);
}
"#;

    /// The shipped poller linked with a caller's wave op stays within the
    /// register cap, and an SM holds three of its 256-thread blocks.
    ///
    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_linked_wave_op_keeps_three_poller_blocks_resident_per_sm() {
        if !device_present("a_linked_wave_op_keeps_three_poller_blocks_resident_per_sm") {
            return;
        }
        let opts = cudarc::nvrtc::CompileOptions {
            options: vec!["-rdc=true".to_string()],
            include_paths: vec![concat!(env!("CARGO_MANIFEST_DIR"), "/kernels").to_string()],
            arch: Some("compute_75"),
            ..Default::default()
        };
        let user = cudarc::nvrtc::compile_ptx_with_opts(LINKED_WAVE_OP, opts)
            .expect("NVRTC builds the wave op against the header")
            .to_src();
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        ctx.bind_to_thread().expect("bind the context");
        let module = linked_module(&ctx, PEER_LINKED_PTX, UserObjects::Ptx(std::slice::from_ref(&user)), nvrtc_loadable)
            .expect("the wave op links with the shipped poller");
        let poller = module.load_function("flynnel_peer_poller").expect("the poller is in the module");
        let regs = poller.num_regs().expect("the poller's register count");
        assert!(regs as usize <= LINKED_MAX_REGISTERS, "the linked poller uses {regs} registers");
        let resident = poller
            .occupancy_max_active_blocks_per_multiprocessor(256, 0, None)
            .expect("the poller's occupancy");
        assert!(
            resident >= 3,
            "an SM holds {resident} of the linked poller's 256-thread blocks at {regs} registers"
        );
    }

    /// A driver that refuses a checked-in PTX gets NVRTC's build of the
    /// same source in its place.
    ///
    /// Requires a CUDA device and NVRTC.
    #[test]
    fn a_refused_checked_in_module_is_rebuilt_by_nvrtc() {
        if !device_present("a_refused_checked_in_module_is_rebuilt_by_nvrtc") {
            return;
        }
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        let module = checked_in_module(&ctx, "peer", REFUSED_POLLER, PEER_CU, None, nvrtc_loadable)
            .expect("NVRTC's build of the peer source loads in its place");
        module.load_function("flynnel_peer_poller").expect("the rebuilt poller is in the module");
    }

    /// A driver that refuses a checked-in PTX on a host without NVRTC gets
    /// a driver error that contains the refusal.
    ///
    /// Requires a CUDA device.
    #[test]
    fn a_refused_checked_in_module_without_nvrtc_is_a_driver_error() {
        if !device_present("a_refused_checked_in_module_without_nvrtc_is_a_driver_error") {
            return;
        }
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        let message = match checked_in_module(&ctx, "peer", REFUSED_POLLER, PEER_CU, None, || false) {
            Err(GpuPeerError::Driver(message)) => message,
            Err(other) => panic!("a refused PTX without NVRTC is a driver error, not {other:?}"),
            Ok(_) => panic!("a refused PTX without NVRTC cannot load"),
        };
        assert!(message.contains("no NVRTC"), "the error names the missing NVRTC: {message}");
        assert!(message.contains("was refused ("), "the error contains the driver's refusal: {message}");
    }

    /// Kernel sources under `kernels/` that no NVRTC fallback compiles: the
    /// nvcc build of the linked poller, whose fallback compiles the peer and
    /// wave sources together instead, and a bench kernel.
    const SOURCES_NO_FALLBACK_COMPILES: [&str; 2] = ["gpu_peer_linked.cu", "newton_sqrt_warp.cu"];

    /// Every source a checked-in module's NVRTC fallback compiles builds the
    /// way that fallback builds it, with no include path and for the target
    /// it names, so a source naming a header NVRTC cannot open fails here
    /// rather than on the first host whose driver is older than the
    /// toolchain that wrote the checked-in PTX. Every kernel source under
    /// `kernels/` is one of these or is named in
    /// [`SOURCES_NO_FALLBACK_COMPILES`].
    ///
    /// Requires NVRTC.
    #[test]
    fn every_checked_in_source_compiles_with_no_include_path() {
        if !nvrtc_loadable() {
            println!(
                "every_checked_in_source_compiles_with_no_include_path: no NVRTC on this host, so the test body did not run"
            );
            return;
        }
        let fallbacks: [(&str, &str, Option<&'static str>); 5] = [
            ("peer", PEER_CU, None),
            ("linalg", linalg::LINALG_CU, None),
            ("linalg_bisect", linalg::LINALG_BISECT_CU, None),
            ("linalg_lu", linalg::LINALG_LU_CU, None),
            ("ozaki", ozaki::OZAKI_CU, ozaki::OZAKI_ARCH),
        ];
        let mut refused = Vec::new();
        for (what, cu, arch) in fallbacks {
            match fallback_ptx(cu, arch) {
                Ok(ptx) => {
                    let text = ptx.to_src();
                    if !text.contains(".entry ") {
                        refused.push(format!("{what}: the PTX NVRTC wrote declares no kernel"));
                    }
                    if let Some(target) = arch.map(|a| a.replace("compute_", ".target sm_"))
                        && !text.contains(&target)
                    {
                        refused.push(format!("{what}: the PTX NVRTC wrote does not declare `{target}`"));
                    }
                }
                Err(e) => refused.push(format!("{what}: {e:?}")),
            }
        }
        match linked_poller_by_nvrtc() {
            Ok(text) => {
                if !text.contains(".entry ") {
                    refused.push("linked poller: the PTX NVRTC wrote declares no kernel".to_string());
                }
            }
            Err(e) => refused.push(format!("linked poller: {e:?}")),
        }

        let compiled = [
            PEER_CU,
            wave::WAVE_CU,
            linalg::LINALG_CU,
            linalg::LINALG_BISECT_CU,
            linalg::LINALG_LU_CU,
            ozaki::OZAKI_CU,
        ];
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let mut sources = 0usize;
        let mut unaccounted = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("the kernels directory lists") {
            let path = entry.expect("a kernels directory entry reads").path();
            if path.extension() != Some(std::ffi::OsStr::new("cu")) {
                continue;
            }
            sources += 1;
            let name = path.file_name().expect("a listed file has a name").to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&path).expect("a kernel source reads");
            if !compiled.contains(&text.as_str()) && !SOURCES_NO_FALLBACK_COMPILES.contains(&name.as_str()) {
                unaccounted.push(name);
            }
        }
        assert!(
            sources >= compiled.len() + SOURCES_NO_FALLBACK_COMPILES.len(),
            "{} lists {sources} kernel sources, fewer than the {} this test names",
            dir.display(),
            compiled.len() + SOURCES_NO_FALLBACK_COMPILES.len()
        );
        assert!(
            refused.is_empty() && unaccounted.is_empty(),
            "{} of {} fallback sources failed:\n{}\nkernel sources that no fallback compiles and that \
             SOURCES_NO_FALLBACK_COMPILES does not name: {unaccounted:?}",
            refused.len(),
            fallbacks.len() + 1,
            refused.join("\n")
        );
    }

    /// Every checked-in module whose PTX the driver refuses is rebuilt by
    /// its NVRTC fallback into a module this device loads, containing every
    /// kernel the checked-in PTX declares.
    ///
    /// Requires a CUDA device and NVRTC.
    #[test]
    fn every_refused_checked_in_module_is_rebuilt_with_all_its_kernels() {
        if !device_present("every_refused_checked_in_module_is_rebuilt_with_all_its_kernels") {
            return;
        }
        let ctx = CudaContext::new(0).expect("a CUDA device is required for this test");
        let modules: [(&str, &str, &str, Option<&'static str>); 5] = [
            ("peer", PEER_PTX, PEER_CU, None),
            ("linalg", linalg::LINALG_PTX, linalg::LINALG_CU, None),
            ("linalg_bisect", linalg::LINALG_BISECT_PTX, linalg::LINALG_BISECT_CU, None),
            ("linalg_lu", linalg::LINALG_LU_PTX, linalg::LINALG_LU_CU, None),
            ("ozaki", ozaki::OZAKI_PTX, ozaki::OZAKI_CU, ozaki::OZAKI_ARCH),
        ];
        let mut failures = Vec::new();
        for (what, ptx, cu, arch) in modules {
            let module = match checked_in_module(&ctx, what, REFUSED_POLLER, cu, arch, nvrtc_loadable) {
                Ok(module) => module,
                Err(e) => {
                    failures.push(format!("{what}: {e:?}"));
                    continue;
                }
            };
            let mut kernels = 0usize;
            for rest in ptx.lines().filter_map(|line| line.split(".entry ").nth(1)) {
                let name = rest.split('(').next().expect("a split yields its first piece").trim();
                kernels += 1;
                if let Err(e) = module.load_function(name) {
                    failures.push(format!("{what}: the rebuilt module has no `{name}`: {e:?}"));
                }
            }
            if kernels == 0 {
                failures.push(format!("{what}: no kernel read from the checked-in PTX"));
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// Set to `child` in the environment of the process
    /// [`source_without_nvrtc_is_a_driver_error`] starts, which is the only
    /// one in which [`source_without_nvrtc_child`] runs its body.
    const NO_NVRTC_ROLE: &str = "FLYNNEL_NO_NVRTC_ROLE";

    /// Whether `dir` holds a file whose name names NVRTC, as every
    /// candidate cudarc loads does.
    fn holds_nvrtc(dir: &std::path::Path) -> std::io::Result<bool> {
        for entry in std::fs::read_dir(dir)? {
            if entry?.file_name().to_string_lossy().to_ascii_lowercase().contains("nvrtc") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// On a host whose loader finds no NVRTC, user ops given as CUDA source
    /// and a wide kernel's source are refused with a driver error, where
    /// cudarc's loader would panic at its first call. Runs this binary
    /// again as a child whose library search path keeps only the
    /// directories shown to hold no NVRTC library.
    ///
    /// Requires a CUDA device.
    #[test]
    fn source_without_nvrtc_is_a_driver_error() {
        if !device_present("source_without_nvrtc_is_a_driver_error") {
            return;
        }
        let search_var = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
        let search = match std::env::var_os(search_var) {
            Some(search) => search,
            None => {
                println!("{search_var} is not set here, so the child runs with it empty");
                std::ffi::OsString::new()
            }
        };
        let mut kept = Vec::new();
        for dir in std::env::split_paths(&search) {
            match holds_nvrtc(&dir) {
                Ok(false) => kept.push(dir),
                Ok(true) => println!("kept off the child's {search_var}: {} holds NVRTC", dir.display()),
                Err(e) => println!(
                    "kept off the child's {search_var}: {} could not be listed ({e}), so it is not shown to hold no NVRTC",
                    dir.display()
                ),
            }
        }
        let stripped = std::env::join_paths(kept).expect("directories read from the search path join again");
        let output = std::process::Command::new(std::env::current_exe().expect("this test binary's path"))
            .args(["gpu_peer::tests::source_without_nvrtc_child", "--exact", "--nocapture", "--test-threads=1"])
            .env(NO_NVRTC_ROLE, "child")
            .env(search_var, stripped)
            .output()
            .expect("the child starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "the child failed:\n{stdout}\n{stderr}");
        assert!(stdout.contains("1 passed"), "the child ran its one test:\n{stdout}");
    }

    /// The body [`source_without_nvrtc_is_a_driver_error`] runs in its
    /// child; anywhere else it returns at once.
    #[test]
    fn source_without_nvrtc_child() {
        if std::env::var_os(NO_NVRTC_ROLE).is_none() {
            return;
        }
        assert!(!nvrtc_loadable(), "NVRTC still loads with every directory holding it off the search path");
        let composed = GpuPeer::init(GpuPeerConfig {
            user_ops_cuda: Some(
                "extern \"C\" __device__ unsigned flynnel_user_op(unsigned op, unsigned char* block, \
                 unsigned count, volatile unsigned char* payload, unsigned team_rank, unsigned team_size) \
                 { return 1u; }"
                    .to_string(),
            ),
            ..GpuPeerConfig::default()
        });
        match composed {
            Err(GpuPeerError::Driver(message)) => {
                assert!(message.contains("NVRTC"), "the error names NVRTC: {message}")
            }
            Err(other) => panic!("user ops as source without NVRTC are a driver error, not {other:?}"),
            Ok(_) => panic!("user ops as source cannot compile without NVRTC"),
        }
        let peer = GpuPeer::init(GpuPeerConfig::default()).expect("the default poller needs no NVRTC");
        match peer.compile_wide_kernel("extern \"C\" __global__ void flynnel_noop() {}", "flynnel_noop") {
            Err(GpuPeerError::Driver(message)) => {
                assert!(message.contains("NVRTC"), "the error names NVRTC: {message}")
            }
            Err(other) => panic!("a wide kernel without NVRTC is a driver error, not {other:?}"),
            Ok(_) => panic!("a wide kernel cannot compile without NVRTC"),
        }
    }
}
