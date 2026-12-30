//! One model for data residence and execution side.
//!
//! [`hybrid_auto_resident`] routes each call through the same
//! per-call-site, per-size-bucket placement EWMAs the crate-level
//! adaptive hybrid uses - but over a [`MirrorBuf`], whose bytes are
//! on the host, on the device (resident block), or both. Any
//! transfer a placement flip requires (fetch before CPU work on a
//! device-valid mirror, re-upload before device work on a
//! host-valid mirror) executes inside the timed section, so the
//! model prices data movement and execution together. Sticky
//! residence is an emergent property of measurement: flip-flopping
//! pays the transfer every time and loses the EWMA comparison, so
//! the model parks the data where the work wins. No separate
//! residency planner exists, and none is needed. [`ProgramSite`] measures
//! whole multi-step runs and sets one placement per run.

use std::time::Instant;

use crate::sched::call_site::{Placement, SiteRef, WarmMark, caller_site, site_for_key, warm_mark};
use crate::sched::plan::JobPlan;

use super::{GpuPeer, GpuPeerError, ResidentHandle, STATUS_DONE, layout};

/// Which copy of a [`MirrorBuf`] is currently authoritative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorState {
    /// Host bytes are authoritative; device copy stale or absent.
    Host,
    /// Device block is authoritative; host bytes stale.
    Device,
    /// Both copies agree.
    Both,
}

/// A buffer whose residence the placement model controls: host bytes
/// plus an optional device-resident twin.
pub struct MirrorBuf {
    host: Vec<u8>,
    handle: Option<ResidentHandle>,
    state: MirrorState,
}

impl MirrorBuf {
    /// Start host-resident.
    pub fn new(data: Vec<u8>) -> Self {
        Self { host: data, handle: None, state: MirrorState::Host }
    }

    /// Which copy is currently authoritative.
    pub fn state(&self) -> MirrorState {
        self.state
    }

    /// Host view; synchronizes from the device first when the device
    /// copy is authoritative.
    pub fn host_bytes<'a>(&'a mut self, peer: &mut GpuPeer) -> Result<&'a [u8], GpuPeerError> {
        if self.state == MirrorState::Device {
            let h = self.handle.as_ref().expect("device-valid implies handle");
            let mut out = vec![0u8; h.len()];
            peer.fetch(h, &mut out)?;
            self.host = out;
            self.state = MirrorState::Both;
        }
        Ok(&self.host)
    }

    /// Drop the device twin (host copy made authoritative first).
    pub fn evict(&mut self, peer: &mut GpuPeer) -> Result<(), GpuPeerError> {
        if self.state == MirrorState::Device {
            self.host_bytes(peer)?;
        }
        if let Some(h) = self.handle.take() {
            peer.unpin(h)?;
        }
        self.state = MirrorState::Host;
        Ok(())
    }

    fn ensure_device(&mut self, peer: &mut GpuPeer) -> Result<(), GpuPeerError> {
        match (self.state, self.handle.is_some()) {
            (MirrorState::Host, false) => {
                self.handle = Some(peer.pin(&self.host)?);
                self.state = MirrorState::Both;
            }
            (MirrorState::Host, true) => {
                let h = *self.handle.as_ref().expect("checked");
                peer.write_resident(&h, &self.host)?;
                self.state = MirrorState::Both;
            }
            _ => {}
        }
        Ok(())
    }

    fn ensure_host(&mut self, peer: &mut GpuPeer) -> Result<(), GpuPeerError> {
        if self.state == MirrorState::Device {
            self.host_bytes(peer)?;
        }
        Ok(())
    }
}

/// Run one step of a repeated workload over `mirror` on the CPU or the
/// device, and therefore with the data resident there, as the call
/// site's measured placement model sets. `cpu_impl` mutates the host bytes
/// in place; `op` is the equivalent resident opcode (built-in `_V`
/// or user op). Returns the placement taken.
///
/// Race placements run both sides on equal inputs and keep the CPU
/// result (matching the crate-level adaptive hybrid), recording both
/// measured costs - transfers included - into the site's EWMAs.
#[track_caller]
pub fn hybrid_auto_resident<C>(
    plan: &JobPlan,
    peer: &mut GpuPeer,
    mirror: &mut MirrorBuf,
    op: u32,
    mut cpu_impl: C,
) -> Result<Placement, GpuPeerError>
where
    C: FnMut(&mut [u8]),
{
    let plan_owned = plan.with_site_if_none(caller_site());
    let site = plan_owned.site.expect("attached above").get();
    let batch = plan_owned.batch_size;

    let mark = warm_mark();
    let ordinal = peer.device_ordinal as u32;
    let device = || crate::sched::call_site::device_key(crate::Backend::Cuda { device_id: ordinal });
    match site.choose_placement_on(batch, device) {
        Placement::Cpu => {
            let ns = run_cpu(peer, mirror, &mut cpu_impl)?;
            site.record_placement_warm(mark, batch, Some(ns), None);
            Ok(Placement::Cpu)
        }
        Placement::Backend => {
            let ns = run_device(peer, mirror, op)?;
            site.record_placement_warm(mark, batch, None, Some(ns));
            Ok(Placement::Backend)
        }
        Placement::Race => {
            let (cpu_ns, dev_ns) = race(peer, mirror, op, &mut cpu_impl)?;
            site.record_placement_warm_on(mark, batch, Some(cpu_ns), Some(dev_ns), device);
            Ok(Placement::Race)
        }
    }
}

/// `cpu_impl` on the host copy, the fetch it needs included; ns.
fn run_cpu<C>(peer: &mut GpuPeer, mirror: &mut MirrorBuf, cpu_impl: &mut C) -> Result<u64, GpuPeerError>
where
    C: FnMut(&mut [u8]),
{
    let t0 = Instant::now();
    mirror.ensure_host(peer)?;
    cpu_impl(&mut mirror.host);
    mirror.state = MirrorState::Host;
    Ok(t0.elapsed().as_nanos() as u64)
}

/// `op` on the device copy, the upload it needs included; ns.
fn run_device(peer: &mut GpuPeer, mirror: &mut MirrorBuf, op: u32) -> Result<u64, GpuPeerError> {
    let t0 = Instant::now();
    mirror.ensure_device(peer)?;
    let h = *mirror.handle.as_ref().expect("ensured");
    let t = peer.submit_resident(op, &h)?;
    let s = peer.wait(t, std::time::Duration::from_secs(10))?;
    peer.reap(t)?;
    if s != STATUS_DONE {
        return Err(GpuPeerError::Unavailable("resident op rejected"));
    }
    mirror.state = MirrorState::Device;
    Ok(t0.elapsed().as_nanos() as u64)
}

/// Both sides transform the same input once: the input is brought to
/// the host untimed and snapshotted, the device leg runs from it with
/// its upload timed, the CPU leg runs on the snapshot, and the CPU result
/// stays authoritative. (cpu ns, device ns).
fn race<C>(
    peer: &mut GpuPeer,
    mirror: &mut MirrorBuf,
    op: u32,
    cpu_impl: &mut C,
) -> Result<(u64, u64), GpuPeerError>
where
    C: FnMut(&mut [u8]),
{
    mirror.ensure_host(peer)?;
    let mut snapshot = mirror.host.clone();
    let dev_ns = run_device(peer, mirror, op)?;
    let t0 = Instant::now();
    cpu_impl(&mut snapshot);
    let cpu_ns = t0.elapsed().as_nanos() as u64;
    mirror.host = snapshot;
    mirror.state = MirrorState::Host;
    Ok((cpu_ns, dev_ns))
}

/// A multi-step program over resident data whose steps share one
/// placement, measured on whole runs.
#[derive(Clone, Copy)]
pub struct ProgramSite(SiteRef);

impl ProgramSite {
    /// The program site of the caller's location.
    #[track_caller]
    pub fn here() -> Self {
        Self(caller_site())
    }

    /// The program site for `key`.
    pub fn for_key(key: u64) -> Self {
        Self(site_for_key(key))
    }

    /// Start one run of `batch` items; its placement is set now.
    pub fn begin(&self, batch: u32) -> ProgramRun {
        ProgramRun {
            site: self.0,
            batch,
            placement: self.0.get().choose_placement(batch),
            mark: warm_mark(),
            cpu_ns: 0,
            device_ns: 0,
        }
    }

    /// The site's measured `(cpu_ns, device_ns)` for `batch`; zero is
    /// unmeasured.
    pub fn placement_ewmas(&self, batch: u32) -> (u64, u64) {
        self.0.get().placement_ewmas(batch)
    }
}

/// One run of a [`ProgramSite`]: every step runs on its placement, and
/// [`ProgramRun::finish`] records the run's total. A run dropped
/// unfinished records nothing.
#[must_use = "finish records the run into its site"]
pub struct ProgramRun {
    site: SiteRef,
    batch: u32,
    placement: Placement,
    /// Taken as the run begins, so a run timed across the pool's start or
    /// a calibration draw is not recorded.
    mark: WarmMark,
    cpu_ns: u64,
    device_ns: u64,
}

/// What a finished run recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramOutcome {
    /// Where its steps ran.
    pub placement: Placement,
    /// Total CPU time of its steps, transfers included, when the CPU ran.
    pub cpu_ns: Option<u64>,
    /// Total device time of its steps, transfers included, when the
    /// device ran.
    pub device_ns: Option<u64>,
}

impl ProgramRun {
    /// Where this run's steps go.
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// One step over `mirror` on the run's placement: `cpu_impl` on the
    /// host, `op` on the device, or both on a race, as in
    /// [`hybrid_auto_resident`].
    pub fn step<C>(
        &mut self,
        peer: &mut GpuPeer,
        mirror: &mut MirrorBuf,
        op: u32,
        mut cpu_impl: C,
    ) -> Result<(), GpuPeerError>
    where
        C: FnMut(&mut [u8]),
    {
        match self.placement {
            Placement::Cpu => self.cpu_ns += run_cpu(peer, mirror, &mut cpu_impl)?,
            Placement::Backend => self.device_ns += run_device(peer, mirror, op)?,
            Placement::Race => {
                let (cpu_ns, dev_ns) = race(peer, mirror, op, &mut cpu_impl)?;
                self.cpu_ns += cpu_ns;
                self.device_ns += dev_ns;
            }
        }
        Ok(())
    }

    /// Record the run's totals into its site.
    pub fn finish(self) -> ProgramOutcome {
        let cpu_ns = (self.placement != Placement::Backend).then_some(self.cpu_ns);
        let device_ns = (self.placement != Placement::Cpu).then_some(self.device_ns);
        self.site
            .get()
            .record_placement_warm(self.mark, self.batch, cpu_ns, device_ns);
        ProgramOutcome { placement: self.placement, cpu_ns, device_ns }
    }
}

/// Convenience: the resident opcode paired with a matching CPU
/// closure for the built-in ADD1 op (demo/test symmetry helper).
pub fn add1_f32_cpu(bytes: &mut [u8]) {
    for c in bytes.as_chunks_mut::<4>().0 {
        *c = (f32::from_le_bytes(*c) + 1.0).to_le_bytes();
    }
}

/// The matching resident opcode for [`add1_f32_cpu`].
pub const ADD1_F32_RESIDENT: u32 = layout::OP_ADD1_F32_V;
