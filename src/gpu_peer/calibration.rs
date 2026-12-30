//! Host calibration: every timing constant the substrate relies on is
//! measured on the running machine at init and stored in the region
//! header, so attaching processes inherit the same numbers. Nothing here
//! is baked from any reference box: a host with a coherent CPU-GPU link
//! measures a smaller visibility bound, and every derived constant
//! follows.
//!
//! Measured quantities:
//! - doorbell round-trip (min / median / p99) against a resident
//!   kernel: the substrate's signaling latency;
//! - CPU/GPU clock offset error via paired QPC/globaltimer sampling
//!   (integer-domain differencing; best-RTT-quartile spread);
//! - launch+sync baseline: the cost a wake-from-idle pays and the
//!   number the doorbell path is beating;
//! - visibility bound `L = p99/2 + clock_err`.
//!
//! A probe is the short form of the launch and round-trip measurements;
//! a full calibration after one reuses its launches.

use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::time::Instant;

use cudarc::driver::sys as cu;
use cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use super::GpuPeerError;
use super::layout::{
    self, FLAG_CALIBRATED, FLAG_DOORBELL_OK, GTS_SLOTS, HDR_CALIB_PING_OFF, HDR_CALIB_PONG_OFF,
    HDR_GTS_OFF,
};
use super::region::PeerRegion;

/// Host-measured constants for one (host, GPU, driver) combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCalibration {
    /// Doorbell round-trip, minimum observed.
    pub rtt_min_ns: u64,
    /// Doorbell round-trip, median.
    pub rtt_median_ns: u64,
    /// Doorbell round-trip, 99th percentile.
    pub rtt_p99_ns: u64,
    /// One-way visibility bound (p99 / 2 + clock error).
    pub one_way_ns: u64,
    /// Cross-device clock alignment error (best-quartile spread / 2).
    pub clock_err_ns: u64,
    /// Kernel launch + synchronize baseline (median).
    pub launch_ns: u64,
    /// Doorbell handshake completed and measured.
    pub doorbell_ok: bool,
}

impl PeerCalibration {
    /// Persist into the region header (other processes attach and
    /// read these instead of re-calibrating).
    pub fn store(&self, r: &PeerRegion) {
        r.store_u64(layout::HDR_RTT_MIN_OFF, self.rtt_min_ns);
        r.store_u64(layout::HDR_RTT_MED_OFF, self.rtt_median_ns);
        r.store_u64(layout::HDR_RTT_P99_OFF, self.rtt_p99_ns);
        r.store_u64(layout::HDR_ONE_WAY_OFF, self.one_way_ns);
        r.store_u64(layout::HDR_CLOCK_ERR_OFF, self.clock_err_ns);
        r.store_u64(layout::HDR_LAUNCH_OFF, self.launch_ns);
        let mut flags = FLAG_CALIBRATED;
        if self.doorbell_ok {
            flags |= FLAG_DOORBELL_OK;
        }
        r.store_u64(layout::HDR_FLAGS_OFF, flags);
    }
}

/// How an init came by its calibration, with the figures it was based on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CalibrationOrigin {
    /// The host's stored record served, because the probe agreed with it.
    pub served: bool,
    /// The stored record's launch median, ns, when the host's store held
    /// one for this device.
    pub stored_launch_ns: Option<u64>,
    /// The stored record's round-trip median, ns, when it held one.
    pub stored_rtt_median_ns: Option<u64>,
    /// The median of the probe's launches, ns, when a probe ran: the
    /// figure set against the stored launch median.
    pub probe_launch_ns: Option<u64>,
    /// The probe's round-trip median, ns, when its launches agreed with
    /// the record and the doorbell replied.
    pub probe_rtt_median_ns: Option<u64>,
}

/// The kernel calibration needs.
pub struct CalibKernels {
    /// Doorbell ping-pong + globaltimer sampler.
    pub calib_pong: CudaFunction,
}

fn one_one() -> LaunchConfig {
    LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 }
}

/// Force submission of buffered work without blocking (the WDDM
/// queue holds launches back until a flush; a resident spinning
/// kernel must actually get to the GPU before the CPU pings it).
fn flush_stream(stream: &Arc<CudaStream>) {
    // SAFETY: valid stream handle.
    let state = unsafe { cu::cuStreamQuery(stream.cu_stream()) };
    // NOT_READY is what a stream with a resident kernel returns. Any other
    // failure ends the measurement at its next synchronize.
    if !matches!(state, cu::CUresult::CUDA_SUCCESS | cu::CUresult::CUDA_ERROR_NOT_READY) {
        notice!("flynnel: cuStreamQuery during a GPU calibration: {state:?}");
    }
}

fn now_ns(t0: Instant) -> u64 {
    t0.elapsed().as_nanos() as u64
}

/// Launch+sync samples a full calibration takes.
const LAUNCH_SAMPLES: usize = 32;

/// Launch+sync samples a probe times, after one untimed warm-up launch.
pub const PROBE_LAUNCHES: usize = 8;

/// Doorbell round trips a probe takes.
pub const PROBE_ROUNDS: u32 = 32;

/// The median of `samples`, which must not be empty.
pub fn median_ns(samples: &[u64]) -> u64 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

/// Appends `n` launch+sync times, ns, of the pong kernel with zero
/// rounds, which exits at once.
fn sample_launches(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
    n: usize,
    samples: &mut Vec<u64>,
) -> Result<(), GpuPeerError> {
    let dev_base = region.dev_base();
    for _ in 0..n {
        let zero_rounds: u32 = 0;
        let t0 = Instant::now();
        let mut b = stream.launch_builder(&kernels.calib_pong);
        b.arg(&dev_base);
        b.arg(&zero_rounds);
        // SAFETY: argument types match the kernel signature
        // (unsigned char* base, u32 rounds); dev_base is the live
        // registered mapping.
        unsafe { b.launch(one_one()) }
            .map_err(|e| GpuPeerError::Driver(format!("calib launch: {e:?}")))?;
        stream
            .synchronize()
            .map_err(|e| GpuPeerError::Driver(format!("calib sync: {e:?}")))?;
        samples.push(now_ns(t0));
    }
    Ok(())
}

/// One doorbell ping-pong against a resident pong kernel.
struct PingPong {
    /// Each completed round trip, ns.
    rtt: Vec<u64>,
    /// Each completed round's (round trip, device timer, host midpoint).
    pairs: Vec<(u64, u64, u64)>,
    /// Whether every round got a reply within two seconds.
    answered: bool,
}

fn ping_pong(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
    rounds: u32,
) -> Result<PingPong, GpuPeerError> {
    let dev_base = region.dev_base();
    region.store_u32(HDR_CALIB_PING_OFF, 0);
    region.store_u32(HDR_CALIB_PONG_OFF, 0);
    let mut b = stream.launch_builder(&kernels.calib_pong);
    b.arg(&dev_base);
    b.arg(&rounds);
    // SAFETY: as in `sample_launches`.
    unsafe { b.launch(one_one()) }
        .map_err(|e| GpuPeerError::Driver(format!("pong launch: {e:?}")))?;
    flush_stream(stream);

    let wall = Instant::now();
    let mut rtt = Vec::with_capacity(rounds as usize);
    let mut pairs = Vec::with_capacity(rounds as usize);
    let mut answered = true;
    for i in 1..=rounds {
        let t0 = now_ns(wall);
        region.store_u32(HDR_CALIB_PING_OFF, i);
        region.release_fence();
        loop {
            if region.load_u32(HDR_CALIB_PONG_OFF) == i {
                break;
            }
            if now_ns(wall).saturating_sub(t0) > 2_000_000_000 {
                answered = false;
                break;
            }
            core::hint::spin_loop();
        }
        if !answered {
            break;
        }
        // The device writes the round's timer before its pong.
        fence(Ordering::Acquire);
        let t1 = now_ns(wall);
        let gts = region.load_u64(HDR_GTS_OFF + (i as usize) * 8);
        rtt.push(t1 - t0);
        pairs.push((t1 - t0, gts, t0 + (t1 - t0) / 2));
    }
    stream
        .synchronize()
        .map_err(|e| GpuPeerError::Driver(format!("pong drain: {e:?}")))?;
    Ok(PingPong { rtt, pairs, answered })
}

/// The calibration of a device whose doorbell did not reply: the launch
/// baseline and nothing else, marked failed, stored into the header.
pub fn doorbell_failed(region: &PeerRegion, launch_ns: u64) -> PeerCalibration {
    let cal = PeerCalibration {
        rtt_min_ns: 0,
        rtt_median_ns: 0,
        rtt_p99_ns: 0,
        one_way_ns: 0,
        clock_err_ns: 0,
        launch_ns,
        doorbell_ok: false,
    };
    cal.store(region);
    cal
}

/// A probe's launch+sync times in the order taken, ns, after one untimed
/// launch. `region` must be freshly created.
pub fn probe_launches(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
) -> Result<[u64; PROBE_LAUNCHES], GpuPeerError> {
    let mut taken = Vec::with_capacity(PROBE_LAUNCHES + 1);
    sample_launches(region, stream, kernels, 1, &mut taken)?;
    taken.clear();
    sample_launches(region, stream, kernels, PROBE_LAUNCHES, &mut taken)?;
    let mut launches = [0; PROBE_LAUNCHES];
    launches.copy_from_slice(&taken);
    Ok(launches)
}

/// The median of a probe's [`PROBE_ROUNDS`] doorbell round trips, ns, or
/// `None` when the doorbell did not reply.
pub fn probe_round_trips(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
) -> Result<Option<u64>, GpuPeerError> {
    let pp = ping_pong(region, stream, kernels, PROBE_ROUNDS)?;
    Ok((pp.answered && !pp.rtt.is_empty()).then(|| median_ns(&pp.rtt)))
}

/// Run the full calibration. `region` must be freshly created (lane
/// traffic has not started).
pub fn calibrate(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
) -> Result<PeerCalibration, GpuPeerError> {
    calibrate_from(region, stream, kernels, &[])
}

/// Run the full calibration, taking `taken`, launch+sync times a probe
/// already took on this region, as its first.
pub fn calibrate_from(
    region: &PeerRegion,
    stream: &Arc<CudaStream>,
    kernels: &CalibKernels,
    taken: &[u64],
) -> Result<PeerCalibration, GpuPeerError> {
    let mut launches = Vec::with_capacity(LAUNCH_SAMPLES.max(taken.len()));
    launches.extend_from_slice(taken);
    let more = LAUNCH_SAMPLES.saturating_sub(launches.len());
    sample_launches(region, stream, kernels, more, &mut launches)?;
    let launch_ns = median_ns(&launches);

    // ---- doorbell RTT + clock pairing ----
    let PingPong { mut rtt, mut pairs, answered } =
        ping_pong(region, stream, kernels, (GTS_SLOTS - 8) as u32)?;
    if !answered || rtt.len() < 16 {
        // Without a doorbell there is no substrate; report what is
        // known and mark the doorbell failed.
        return Ok(doorbell_failed(region, launch_ns));
    }

    rtt.sort_unstable();
    let rtt_min_ns = rtt[0];
    let rtt_median_ns = rtt[rtt.len() / 2];
    let rtt_p99_ns = rtt[(rtt.len() * 99) / 100];

    // Clock error: difference the (gts - mid) offsets against the
    // first sample in the integer domain (both clocks have
    // epoch-sized magnitudes a double cannot hold to ns precision),
    // then take the spread over the best-RTT quartile.
    pairs.sort_unstable_by_key(|p| p.0);
    let q = (pairs.len() / 4).clamp(4, pairs.len());
    let (_, g0, m0) = pairs[0];
    let mut mn = i64::MAX;
    let mut mx = i64::MIN;
    for &(_, g, m) in pairs.iter().take(q) {
        let off = (g.wrapping_sub(g0) as i64) - (m.wrapping_sub(m0) as i64);
        mn = mn.min(off);
        mx = mx.max(off);
    }
    let clock_err_ns = ((mx - mn) / 2).max(1) as u64;

    let cal = PeerCalibration {
        rtt_min_ns,
        rtt_median_ns,
        rtt_p99_ns,
        one_way_ns: rtt_p99_ns / 2 + clock_err_ns,
        clock_err_ns,
        launch_ns,
        doorbell_ok: true,
    };
    cal.store(region);
    Ok(cal)
}
