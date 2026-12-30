//! Kernels a script passes to the GPU peer for its wide path: one launch
//! across a whole grid over resident buffers, where a user op runs on one
//! block team.
//!
//! The source goes to the driver as written. A kernel receives each buffer's
//! device address and the u32 scalars, and nothing checks what it does with
//! them: a kernel that writes past a buffer writes over its neighbors in the
//! pool, and one that faults or hangs can lose the device and the peer with it.
//!
//! Wide launches and the bulk copies share one stream, so a bulk read or write
//! queued after a launch that did not wait runs after it. Freeing a buffer, a
//! copy through a slot and removing a kernel wait for the stream first.

use pwrs::prelude::*;

use crate::gpuops::{GpuResident, check_epoch, resident_of};
use crate::gpupeer::{peer_err, with_running};
use crate::host::arg_err;
use crate::validate::above_zero_u32;

/// A kernel compiled for the GPU peer's wide path.
#[psclass(name = "Flynnel.GpuWideKernel")]
#[derive(Clone, Default)]
pub struct GpuWideKernel {
    /// The peer it belongs to.
    pub epoch: u64,
    /// Its name in this module's registry.
    pub id: u64,
    /// Its entry point.
    pub entry: String,
}

/// What one wide launch dispatched.
#[psclass(name = "Flynnel.GpuWideLaunch")]
#[derive(Clone, Default)]
pub struct GpuWideLaunch {
    /// The kernel's registry name.
    pub kernel: u64,
    /// Blocks in the grid: -GridBlocks, or the first scalar divided by the
    /// block's threads and rounded up when -GridBlocks is 0.
    pub grid_blocks: u32,
    /// Threads in a block, -BlockThreads clamped to 1 to 1024.
    pub block_threads: u32,
    /// Whether the call waited for the kernel to finish.
    pub waited: bool,
}

/// Compiles a CUDA C kernel with NVRTC, or loads PTX text, for the GPU peer's
/// wide path, and keeps it loaded until Remove-FlynnelGpuWideKernel removes it
/// or the peer stops.
///
/// The kernel is an `extern "C" __global__` function whose parameters are a
/// device pointer for each buffer Invoke-FlynnelGpuWideKernel passes, then a
/// u32 for each scalar, in that order. A grid-stride loop keeps it correct at
/// any grid size. -Cuda needs NVRTC, which a host without the CUDA toolkit's
/// runtime libraries lacks; -Ptx needs only the driver.
///
/// # Examples
///
/// `$k = New-FlynnelGpuWideKernel -Entry addk -Cuda $source`
///
/// `$k = New-FlynnelGpuWideKernel -Entry addk -Ptx $ptx`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelGpuWideKernel",
    alias = "New-FlyGpuWideKernel",
    default_parameter_set = "Cuda",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.GpuWideKernel"]
)]
#[derive(Default)]
pub struct NewFlynnelGpuWideKernel {
    /// The kernel's `extern "C"` entry point.
    #[param(mandatory, position = 0)]
    pub entry: String,
    /// The kernel's CUDA C source, compiled with NVRTC.
    #[param(mandatory, position = 1, set = "Cuda")]
    pub cuda: String,
    /// The kernel's PTX text, which the driver compiles.
    #[param(mandatory, set = "Ptx")]
    pub ptx: String,
}

impl Cmdlet for NewFlynnelGpuWideKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let entry = self.entry.clone();
        let (from_ptx, text) = if self.ptx.is_empty() {
            (false, std::mem::take(&mut self.cuda))
        } else {
            (true, std::mem::take(&mut self.ptx))
        };
        with_running(|_run| Ok(()))?;
        let action = if from_ptx {
            format!("load wide kernel {entry} from PTX")
        } else {
            format!("compile wide kernel {entry} with NVRTC")
        };
        if !ps.should_process("the GPU peer", &action)? {
            return Ok(());
        }
        let row = with_running(move |run| {
            let kernel = if from_ptx {
                run.peer.load_wide_kernel_ptx(&text, &entry)
            } else {
                run.peer.compile_wide_kernel(&text, &entry)
            }
            .map_err(peer_err)?;
            Ok(run.register_wide_kernel(kernel, entry))
        })?;
        ps.write(row)
    }
}

/// Launches a wide kernel across a grid over resident buffers, and waits for
/// it unless -NoWait says not to.
///
/// The kernel receives each -Buffer's device address, then each -Scalar, in
/// order. -GridBlocks 0, the default, sizes the grid from the first scalar as
/// an element count. Every buffer must be the running peer's, and an op
/// submitted on one should have been waited on: the wide path does not order
/// itself against the lanes' tickets.
///
/// With -NoWait the call returns once the launch is queued, and launches queue
/// in order. Wait-FlynnelGpuWideKernel waits for them; a bulk read or write
/// queued after them runs after them.
///
/// # Examples
///
/// `Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 1024, 4 -BlockThreads 256`
///
/// `$k | Invoke-FlynnelGpuWideKernel -Buffer $a, $b -Scalar $n -BlockThreads 128 -GridBlocks 64 -NoWait`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuWideKernel",
    alias = "Invoke-FlyGpuWideKernel",
    output = ["Flynnel.GpuWideLaunch"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuWideKernel {
    /// The kernel to launch.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub kernel: GpuWideKernel,
    /// The resident buffers whose device addresses the kernel receives, in
    /// order.
    #[param(position = 1)]
    pub buffer: Vec<GpuResident>,
    /// The u32 scalars the kernel receives after the addresses, in order.
    #[param(position = 2)]
    pub scalar: Vec<u32>,
    /// Threads in a block, clamped to 1 to 1024.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub block_threads: u32,
    /// Blocks in the grid. Zero, the default, sizes it from the first scalar.
    #[param]
    pub grid_blocks: u32,
    /// Return once the launch is queued.
    #[param]
    pub no_wait: bool,
}

impl Cmdlet for InvokeFlynnelGpuWideKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuWideKernel {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuWideKernel {
    /// Launches the kernel and writes the launch to `out`: the pipeline, or the
    /// command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let k = self.kernel.clone();
        let buffers = self.buffer.clone();
        let scalars = self.scalar.clone();
        let (grid_blocks, block_threads, no_wait) = (self.grid_blocks, self.block_threads, self.no_wait);
        if grid_blocks == 0 && scalars.is_empty() {
            return Err(arg_err(
                "-GridBlocks 0 sizes the grid from the first scalar, and no -Scalar was given",
            )
            .terminating());
        }
        let block = block_threads.clamp(1, 1024);
        let grid = if grid_blocks == 0 { scalars[0].div_ceil(block).max(1) } else { grid_blocks };
        with_running(move |run| {
            check_epoch(run, k.epoch, "wide kernel")?;
            let mut addresses = Vec::with_capacity(buffers.len());
            for b in &buffers {
                let handle = resident_of(run, b.id, b.epoch)?;
                let (address, _len) = run.peer.resident_ptr(&handle).map_err(peer_err)?;
                addresses.push(address);
            }
            run.launch_wide(k.id, grid, block, &addresses, &scalars, no_wait)
        })?;
        out.write(GpuWideLaunch { kernel: k.id, grid_blocks: grid, block_threads: block, waited: !no_wait })
    }
}

/// Waits, with no timeout, until every wide launch queued so far has finished.
///
/// # Examples
///
/// `Wait-FlynnelGpuWideKernel`
///
/// `Invoke-FlynnelGpuWideKernel -Kernel $k -Buffer $buf -Scalar 1024 -BlockThreads 256 -NoWait; Wait-FlynnelGpuWideKernel`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Wait",
    noun = "FlynnelGpuWideKernel",
    alias = "Wait-FlyGpuWideKernel",
    output = []
)]
#[derive(Default)]
pub struct WaitFlynnelGpuWideKernel {}

impl Cmdlet for WaitFlynnelGpuWideKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        with_running(|run| run.wait_wide())
    }
}

/// Removes a wide kernel from the running peer, once the launches queued so
/// far have finished.
///
/// # Examples
///
/// `Remove-FlynnelGpuWideKernel -Kernel $k`
///
/// `$k | Remove-FlynnelGpuWideKernel`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Remove",
    noun = "FlynnelGpuWideKernel",
    alias = "Remove-FlyGpuWideKernel",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct RemoveFlynnelGpuWideKernel {
    /// The kernel to remove.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub kernel: GpuWideKernel,
}

impl Cmdlet for RemoveFlynnelGpuWideKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (id, epoch) = (self.kernel.id, self.kernel.epoch);
        with_running(|run| {
            check_epoch(run, epoch, "wide kernel")?;
            run.wide_kernel_held(id)
        })?;
        if !ps.should_process(&format!("wide kernel {id}"), "remove it from the GPU peer")? {
            return Ok(());
        }
        with_running(|run| {
            check_epoch(run, epoch, "wide kernel")?;
            run.settle_wide()?;
            run.take_wide_kernel(id).map(drop)
        })
    }
}
