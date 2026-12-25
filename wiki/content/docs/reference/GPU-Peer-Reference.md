---
title: GPU-Peer Reference
weight: 8
---

The `gpu-peer` feature makes the GPU a shared-memory peer of the
scheduler: one memory-mapped file is simultaneously a plain mapped
region (this process and any process opening the same file) and
device-visible memory (registered with the CUDA driver) that a
resident kernel polls. Work moves through Lamport single-producer /
single-consumer lanes with doorbell signaling: no kernel launch on
the per-message path, no atomics across the CPU/GPU boundary, no
copies beyond the payload writes.

Enable with `--features gpu-peer` (pulls cudarc with dynamic driver
loading + memmap2). The kernels ship as pre-generated PTX embedded in
the crate and JIT-compiled by the driver at runtime: consumers never
need the CUDA toolkit. `kernels/gpu_peer.cu` is the source of record;
its header documents the regeneration command.

## Host calibration: the constants are measured, never baked

`GpuPeer::init` measures, on the running host, everything the
substrate depends on, then stores the results in the region header so
attaching processes inherit them (`PeerCalibration`):

| Constant | How it is measured |
|---|---|
| `rtt_min/median/p99_ns` | doorbell ping-pong against a resident kernel |
| `clock_err_ns` | paired QPC/globaltimer sampling, integer-domain differencing, best-RTT-quartile spread |
| `one_way_ns` | `rtt_p99 / 2 + clock_err` (the visibility bound) |
| `launch_ns` | kernel launch + synchronize median (the wake-from-idle cost) |

`doorbell_ok` records that the ping-pong completed. Every lane signals
through the doorbell, so `GpuPeer::init` refuses a device whose
doorbell did not respond, with `GpuPeerError::Unavailable`. No
compile-time platform assumptions exist anywhere in the module.

With `persisted-calibration` on, the host's calibration store has one record per device. An init that finds one probes first: one untimed launch, then 8 timed launches and a 32-round ping-pong.

The record serves when the probe's launch median is within 27x of the record's and its round-trip median within 500 per mille; otherwise the full calibration runs, reusing the probe's launches, and the cheaper record is stored. `GpuPeer::calibration_origin` reports which happened and the figures compared.

On Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070, 30 of 30 idle inits served; beside a process keeping the device busy, 24 of 30 served and 6 measured.

## API surface

```rust,ignore {listing="true"}
pub struct GpuPeerConfig {
    pub region_path: Option<PathBuf>,
    pub lanes: u32,
    pub slot_bytes: u32,
    pub slots_per_lane: u32,
    pub quantum_ns: u64,
    pub barrier_deadline_ns: u64,
    pub pause_cutoff_ns: u64,
    pub idle_exit_ns: u64,
    pub device_ordinal: usize,
    pub vram_block_bytes: u32,
    pub vram_blocks: u32,
    pub compress_large_pool: bool,
    pub blocks_per_lane: u32,
    pub lane_teams: Vec<u32>,
    pub user_ops_cuda: Option<String>,
    pub user_ops_nvrtc_options: Vec<String>,
    pub user_ops_ptx: Vec<String>,
    pub user_ops_native: Vec<Vec<u8>>,
}

pub fn device_memory_in_use() -> Option<(u64, u64)> {
```

The peer, its slots and its calibration:

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn init(config: GpuPeerConfig) -> Result<Self, GpuPeerError> {
    pub fn calibration(&self) -> PeerCalibration {
    pub fn calibration_origin(&self) -> CalibrationOrigin {
    pub fn geometry(&self) -> Geometry {
    pub fn region(&self) -> &PeerRegion {
    pub fn submit(&mut self, op: u32, payload: &[u8]) -> Result<Ticket, GpuPeerError> {
    pub fn is_done(&self, ticket: Ticket) -> bool {
    pub fn wait(&mut self, ticket: Ticket, timeout: Duration) -> Result<u32, GpuPeerError> {
    pub fn wait_status(&mut self, ticket: Ticket, timeout: Duration) -> Result<u32, GpuPeerError> {
    pub fn read_result(&self, ticket: Ticket, dst: &mut [u8]) -> Result<(), GpuPeerError> {
    pub fn reap(&mut self, ticket: Ticket) -> Result<(), GpuPeerError> {
    pub fn barrier_stalls(&self) -> (u32, u32) {
    pub fn barrier_wait_max_ns(&self) -> u32 {
    pub fn barrier_pauses(&self) -> u32 {
    pub fn team_size(&self) -> u32 {
    pub fn lane_team_size(&self, lane: u32) -> Option<u32> {
    pub fn user_ops_compiles() -> u64 {
    pub fn user_ops_composed(&self) -> bool {
    pub fn displaced_foreign_context(&self) -> bool {
```

Resident blocks, detailed under [Device-resident blocks](#device-resident-blocks-the-pool-the-scheduler-owns-by-index):

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn pin(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
    pub fn pin_bulk(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
    pub fn pin_bulk_on_lane(
        &mut self,
        data: &[u8],
        lane: u32,
    ) -> Result<ResidentHandle, GpuPeerError> {
    pub fn pin_shared(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
    pub fn pin_bulk_shared(&mut self, data: &[u8]) -> Result<ResidentHandle, GpuPeerError> {
    pub fn pin_prefetch(
        &mut self,
        data: &[u8],
    ) -> Result<(ResidentHandle, Ticket), GpuPeerError> {
    pub fn write_resident(
        &mut self,
        handle: &ResidentHandle,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
    pub fn write_resident_bulk(
        &mut self,
        handle: &ResidentHandle,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
    pub fn write_resident_bulk_at(
        &mut self,
        handle: &ResidentHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), GpuPeerError> {
    pub fn fetch(
        &mut self,
        handle: &ResidentHandle,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
    pub fn fetch_bulk(
        &mut self,
        handle: &ResidentHandle,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
    pub fn fetch_bulk_at(
        &mut self,
        handle: &ResidentHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), GpuPeerError> {
    pub fn unpin(&mut self, handle: ResidentHandle) -> Result<(), GpuPeerError> {
    pub fn pool_stats(&self) -> (usize, u32) {
    pub fn pool_compressed(&self) -> bool {
    pub fn resident_ptr(&self, handle: &ResidentHandle) -> Result<(u64, usize), GpuPeerError> {
    pub fn submit_resident(
        &mut self,
        op: u32,
        handle: &ResidentHandle,
    ) -> Result<Ticket, GpuPeerError> {
    pub fn submit_user(
        &mut self,
        op: u32,
        handle: Option<&ResidentHandle>,
        args: &[u8],
    ) -> Result<Ticket, GpuPeerError> {
    pub fn submit_user_on_lane(
        &mut self,
        op: u32,
        handle: Option<&ResidentHandle>,
        args: &[u8],
        lane: u32,
    ) -> Result<Ticket, GpuPeerError> {
```

Recipes:

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn register_recipe<F>(&mut self, op: u32, host: F) -> Result<(), GpuPeerError>
    where
        F: Fn(&[&[u8]], &[u8], &mut [u8]) + Send + Sync + 'static,
    pub fn declare_recipe(&mut self, op: u32) -> Result<(), GpuPeerError> {
    pub fn forget_recipe(&mut self, op: u32) -> bool {
    pub fn pin_recipe(
        &mut self,
        op: u32,
        inputs: &[&ResidentHandle],
        params: &[u8],
        bytes: usize,
    ) -> Result<RecipePin, GpuPeerError> {
    pub fn begin_recipe(
        &mut self,
        op: u32,
        inputs: &[&ResidentHandle],
        params: &[u8],
        bytes: usize,
    ) -> Result<RecipeStep, GpuPeerError> {
    pub fn finish_recipe(&mut self, work: RecipeHostWork, output: &[u8]) -> Result<RecipePin, GpuPeerError> {
    pub fn abandon_recipe(&mut self, work: RecipeHostWork) -> Result<Option<RecipePin>, GpuPeerError> {
    pub fn recipe_residual(&self, op: u32) -> Option<u64> {
    pub fn recipe_rates(&self, op: u32, bytes: usize) -> Option<RecipeRates> {
```

Wide ops, the poller and the L2 probe, detailed under [Two execution shapes](#two-execution-shapes-doorbell-ops-and-wide-ops); `launch_wide_async` takes the same parameters as `launch_wide`:

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn compile_wide_kernel(&self, src: &str, entry: &str) -> Result<WideKernel, GpuPeerError> {
    pub fn load_wide_kernel_ptx(&self, ptx: &str, entry: &str) -> Result<WideKernel, GpuPeerError> {
    pub fn launch_wide(
        &self,
        kernel: &WideKernel,
        grid_blocks: u32,
        block_threads: u32,
        ptrs: &[u64],
        scalars: &[u32],
    ) -> Result<(), GpuPeerError> {
    pub fn launch_wide_async(
    pub fn sync_wide(&self) -> Result<(), GpuPeerError> {
    pub fn pause_poller(&mut self) -> Result<(), GpuPeerError> {
    pub fn resume_poller(&mut self) {
    pub fn poller_paused(&self) -> bool {
    pub fn context(&self) -> &Arc<CudaContext> {
    pub fn wide_stream(&self) -> &Arc<CudaStream> {
    pub fn l2_capability(&self) -> Result<L2Capability, GpuPeerError> {
    pub fn l2_benchmark(
        &self,
        hot_bytes: usize,
        pol_bytes: usize,
        iters: u32,
        runs: u32,
    ) -> Result<L2BenchReport, GpuPeerError> {
```

Buffers and semaphores another API exported, detailed under [Buffers and semaphores from other APIs](#buffers-and-semaphores-from-other-apis):

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn import_external_buffer(
        &mut self,
        desc: ExternalBufferDesc<'_>,
    ) -> Result<ResidentHandle, GpuPeerError> {
    pub fn submit_copy(
        &mut self,
        src: &ResidentHandle,
        dst: &ResidentHandle,
        offset: u64,
    ) -> Result<Ticket, GpuPeerError> {
    pub fn import_external_semaphore(
        &self,
        handle: ExternalSemaphoreHandle<'_>,
    ) -> Result<ExternalSemaphore, GpuPeerError> {
    pub fn signal_external(
        &self,
        semaphore: &ExternalSemaphore,
        value: u64,
    ) -> Result<(), GpuPeerError> {
    pub fn device_luid(&self) -> Option<[u8; 8]> {
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
```

Segmented waves:

```rust,ignore {listing="true"}
impl GpuPeer {
    pub fn create_wave(&mut self, spec: &WaveSpec) -> Result<Wave, GpuPeerError> {
    pub fn create_wave_on_lane(&mut self, spec: &WaveSpec, lane: u32) -> Result<Wave, GpuPeerError> {
    pub fn submit_wave(&mut self, wave: &Wave, op: u32, args: &[u8]) -> Result<Ticket, GpuPeerError> {
    pub fn wave_stats(&mut self, wave: &Wave) -> Result<WaveStats, GpuPeerError> {
    pub fn wave_rows(&mut self, wave: &Wave) -> Result<Vec<RowState>, GpuPeerError> {
    pub fn push_wave_segments(&mut self, wave: &Wave, children: &[(u32, u32)]) -> Result<(), GpuPeerError> {
    pub fn report_wave_segments(
        &mut self,
        wave: &Wave,
        reports: &[(u32, SegmentReport)],
    ) -> Result<(), GpuPeerError> {
    pub fn wave_costs(&self) -> Option<WaveCosts> {
    pub fn calibrate_waves(&mut self) -> Result<WaveCosts, GpuPeerError> {
    pub fn release_wave(&mut self, wave: Wave) -> Result<(), GpuPeerError> {
```

Built-in opcodes: `OP_NOP`, `OP_ADD1_F32` (in-place +1.0 per f32),
`OP_SUM_U32` (u64 sum replaces payload start). Slots are reusable
only after `reap` (results are written in place); reaping is in-order
per lane.

`wait` returns `Err(Unavailable)` for a slot that completed with
a failed status, so a caller that tests only for an error cannot read
an unfilled payload as a result; `Err(Timeout)` still means the slot
never completed at all. `wait_status` returns the raw status word for
callers that want to inspect it themselves.

`submit_user_on_lane` places a user op on a caller-chosen lane, for
diagnostics that need a particular lane warm. Production code wants
`submit_user`, which assigns the lane and, for a resident handle, preserves
same-handle ordering by using that handle's lane. A handle's own
lane owns its resident block, so a task sent to a different lane
reads that block through another lane's team.

## Execution model

The consumer is a bounded-quantum persistent kernel. Each lane is served by its own grid on its own stream: it runs at most `quantum_ns` per launch (watchdog-safe on display GPUs), parks after `idle_exit_ns` without work, and is relaunched on demand. Wake-from-idle costs one launch (`launch_ns`), which a continuously fed queue never pays.

Running vs parked is tracked per lane by a device-scope-atomic exit counter and a generation word, with no stream queries: a lane may relaunch once its own counter has advanced by its team size, and stragglers from a superseded launch of that lane exit at their next poll.

Both halves of that independence matter. A lane inside a long
op delays no other lane's relaunch, and a lane's launch never
queues behind another lane's work. Within a lane the opposite is true,
deliberately: one team serves a lane at a time, which is what prevents
a second team from reading a slot the first has not retired, since
the ring tail advances only at retirement. `GpuPeerConfig::lanes` is
capped at `MAX_POLLER_LANES` (64), the lanes the per-lane header
words address.

## Device-resident blocks (the pool the scheduler owns by index)

`GpuPeerConfig::vram_blocks x vram_block_bytes` of device memory back
a block pool the CPU addresses by index only; it never dereferences
device memory, exactly the discipline the host-side region already
follows. `pin(data)` uploads once into a claimed block; every
subsequent `submit_resident(OP_ADD1_F32_V | OP_SUM_U32_V, &handle)`
moves only an 8-byte param header across the bus while the payload
stays in VRAM; `fetch` downloads on demand; `unpin` returns the
block. The pool never evicts silently: placement is set by the
scheduler.

Shared pins. `pin_shared` and `pin_bulk_shared` are `pin` and `pin_bulk` for bytes more than one holder pins, such as an operand a pipeline ships again every iteration.

- They take xxh3-128 over the bytes on the calling thread. When a live shared pin contains the same bytes (the same length and hash, on the same path), its handle comes back with one more holder and nothing is uploaded; otherwise the bytes are pinned as `pin` or `pin_bulk` pins them.
- Each holder calls `unpin` once, and the block returns to the pool with the last.
- While the block has more than one holder, `write_resident`, `write_resident_bulk` and `write_resident_bulk_at` refuse it. A sole holder's write lands and the block stops being shared, since its hash no longer names its bytes.

The caller must not let a device op write a shared block that other holders read. The hash is not cryptographic, so two buffers built to collide would share a block. `pin` and `pin_bulk` never hash.

On Windows 11 Pro on an AMD Ryzen 9 7900X, xxh3-128 hashed one buffer at 44.9 to 59.3 GB/s on one thread, against 28.8 GB/s measured for a pinned host-to-device copy on the RTX 5070.

`examples/gpu_shared_pins.rs` pins a conjugate-gradient loop's operands every iteration, the 2048 by 2048 f64 matrix, its right-hand side and four fresh vectors over 40 iterations, holding every handle. Shared pins for the matrix and right-hand side measured:

| Measure | Shared pins | Plain pins |
|---|---|---|
| Bytes shipped | 36,192,256 | 1,345,454,080 |
| Pool used | 202 MB | 1.55 GB |

That is 97.31 percent fewer bytes, in 0.815 of the loop's wall time (median of 6 rounds), with every handle reading back the bytes pinned into it.

Precision ladders. A quantity stored at several precisions needs only its top precision resident: pin it once with `pin_bulk_shared`, read the byte range a lower precision needs with `fetch_bulk_at`, and round it to that precision in the caller, which owns the number format. Flynnel encodes no number format.

For a BigFloat accuracy sweep (log 2, log 3, e, sqrt 2, sin 1 and cos 1 at 64 to 1024 limbs), rounding each 1024-limb value half to even to 64, 128, 256 and 512 limbs reproduced the directly computed value in all 24 pairs. The top precision alone takes 24,576 bytes against the 47,616 every precision takes, 48.39 percent less.

When both precisions are correctly rounded, re-rounding can differ from a direct computation only where the dropped bits are exactly on a rounding boundary, which none of the 24 did. A caller that finds one stores that precision outright.

Recipe pins. `pin_recipe` pins bytes that a registered [user op](#writing-a-user-op) computes on the device from resident inputs, so none of them cross the bus, and returns an ordinary handle that `unpin` releases.

`register_recipe(op, host)` pairs the op with a host implementation doing the same IEEE add, multiply, divide and square root in the same order. `--fmad=false` in `user_ops_nvrtc_options` leaves the op's multiply-adds unfused, as a host computes them.

An op's first call runs on the device, then on the host, and compares every byte:

- On any difference the op is refused from then on, the call returns an error with the output's blocks back in the pool, and `recipe_residual` says how many bytes differed.
- Later calls are not compared.
- That first call costs a host run and a read-back of its own size, so make it small. It reaps its own ticket, so its lane must have none unreaped, and it returns none.

The op receives the output's first block as `block`, the output's length
as `count`, and these arguments at `payload`, little-endian, which it
reads on one thread as any user op does:

| Offset | Type | Contents |
|---|---|---|
| 0 | `u32` | How many inputs. |
| 4 | `u32` | How many bytes of params. |
| 8, then every 16 | `i64` | An input's first byte, as an offset from `block`. |
| 16, then every 16 | `u64` | That input's length. |
| After the inputs | | The call's params. |

Every input must have finished, so a pin must have returned and a ticket
must have completed. An imported buffer is refused as an input, and a call
is refused while the poller is paused. The output rides the first input's
lane, so that lane's team runs the op.

Later calls route per op and per power of two of `bytes`, and `recipe_rates` reports what a size routes by:

- The first three calls of a size wait for the device and time it, from submit to done, and so does every 256th.
- The first call of a size also ships into its output twice, at most 64 MiB each time, to measure the bus.
- Calls stay on a device at that rate or better, because the host route ships the same bytes after computing them.
- Below it, the third call also times the host route once: fetch the inputs, run the host implementation, ship the output.
- The faster route then takes the calls, each route's rate being the best of its newest three timed runs, and a call that takes the host route records its time.

A call on the device that is not timed returns without waiting and its ticket is reaped in the lane's order; a call on the host returns with its bytes in place and no ticket. A caller that already has the bytes ships them with `pin_bulk`.

A caller whose host implementation cannot be a Rust closure drives the call in two steps:

1. `declare_recipe(op)` makes the op a recipe with no closure, and `begin_recipe` returns either the pin or a `RecipeHostWork` containing the inputs' bytes.
2. The peer is free for other calls while the caller computes the output, and `finish_recipe(work, &output)` takes it. That time counts as the host route's.

`abandon_recipe(work)` gives the call up when the computing failed, and an op's first call given up leaves the op unproven. `forget_recipe(op)` drops what was measured for an op, a refusal included. The module's `New-FlynnelGpuRecipe` runs its script block this way.

`examples/gpu_recipe_pins.rs` on Windows 11 Pro on an AMD Ryzen 9 7900X
with an RTX 5070, composed with `--fmad=false` on one lane with a team of
48 blocks, as many as the device has multiprocessors; 8 calls at each
size, every output compared with the host's bytes on the first and last
of them, and none differing. The sine is a degree-15 polynomial, and the
product multiplies two f32 matrices one output element to a thread.

| Op | Output | `pin_recipe`, median of 8 | Host route | `pin_bulk`, best of 3 |
|---|---|---|---|---|
| f64 sine | 64 KiB | 1.78 GB/s | 1.72 GB/s | 5.55 GB/s |
| f64 sine | 1 MiB | 21.75 GB/s | not timed | 10.62 GB/s |
| f64 sine | 16 MiB | 86.75 GB/s | not timed | 18.54 GB/s |
| f64 sine | 64 MiB | 105.62 GB/s | not timed | 18.79 GB/s |
| f64 sine | 512 MiB | 110.90 GB/s | not timed | 16.64 GB/s |
| f64 square | 1 MiB | 27.09 GB/s | not timed | 10.71 GB/s |
| f64 square | 16 MiB | 247.09 GB/s | not timed | 19.45 GB/s |
| f64 square | 64 MiB | 190.33 GB/s | not timed | 19.11 GB/s |
| f64 square | 512 MiB | 209.37 GB/s | not timed | 16.53 GB/s |
| f32 product, 512 by 512 | 1 MiB | 1.82 GB/s | 0.16 GB/s | 9.75 GB/s |
| f32 product, 1024 by 1024 | 4 MiB | 1.05 GB/s | 0.09 GB/s | 14.48 GB/s |
| f32 product, 2048 by 2048 | 16 MiB | 0.35 GB/s | 0.05 GB/s | 19.15 GB/s |

All of those sizes stayed on the device: the elementwise ops above the bus
rate from 256 KiB, and the product below it and above the host route.
At 4 and 16 KiB a call took 30 to 37 us on either route and went to
whichever had read faster. The product's 16 MiB call took 47.5 ms on the
device, and the third call there, which also timed the host route, took
380 ms. The longest wait at a team barrier in the run was 60 us.

On a device that reports generic compression (device attribute 107), a pool of at most 256 MiB, or a larger one with `compress_large_pool` set, is allocated as generic compressible memory, rounded up to the allocation granularity, and `pool_compressed()` reports it. Anywhere a step of that allocation fails, the pool is plain memory and a notice names the step.

On Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070, compressible memory against plain memory:

- Read random contents as fast up to 256 MiB, and 5.3 to 6.5 percent slower at 384 and 512 MiB.
- Read zero contents 1.46 to 2.44 times faster at every size from 64 to 512 MiB.
- Filled with zeros 3.2 to 3.6 times faster at every size from 64 to 512 MiB.

Dependencies come from lane affinity: every task touching one handle
rides the handle's lane, so same-handle ordering (read-after-write,
write-after-write) is the lane's FIFO order with zero extra
synchronization; independent handles ride independent lanes in
parallel. This is data-driven dependency ordering expressed directly
in the transport instead of a separate DAG engine.

Measured on the symmetric in-repo comparison (both paths pipelined
over four lanes, 64 KB payloads, RTX 3070): resident tasks 2.1x
faster per task than shipping the payload every task, with 16,000x
less bus traffic (8 B vs 128 KB per task).

## Two execution shapes: doorbell ops and wide ops

A resident op can run two ways, and the choice is about parallelism,
not correctness. Which one fits depends on a single question: is this
one small op among many, or one large data-parallel op?

The doorbell op (`submit_user`, `submit_resident`) rides a lane
and runs on one block of the persistent poller: 256 threads, one SM.
That is exactly right for many small ops: the doorbell dispatches in
~2.9 us and the poller consumes op after op without a launch. But a
single large op, such as a 12k-pixel convolution or a full-image stencil,
stays pinned to that one SM while the rest of the device is idle.

The wide op (`launch_wide`) handles that case: a caller-authored `__global__` launched across a full grid over a resident block, so every SM works the op while the data stays resident.

- `compile_wide_kernel(src, entry)` NVRTC-compiles the kernel, and returns `GpuPeerError::Driver` on a host without NVRTC, where `load_wide_kernel_ptx` takes the kernel as PTX built ahead of time.
- `resident_ptr(&handle)` returns the block's device address.
- `launch_wide(kernel, grid, block, ptrs, scalars)` launches it (pointer arguments first, then u32 scalars, matching the kernel signature) and blocks until done.

Measured on the RTX 3070 with a 16,384-pixel 3x3 blob blur, the identical grid-stride kernel: grid=1 (one SM) 41.0 us, grid=full (64 blocks, all SMs) 19.2 us, a 2.14x lift from spreading the op across the device, same result both ways. So small ops belong on the doorbell and large ones go through `launch_wide`. E2E: [`examples/gpu_wide_op_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_wide_op_demo.rs).

Wide ops run on their own stream, separate from every poller lane's.
That matters more than it sounds. A wide op sharing a poller stream
would queue behind a resident quantum and wait up to `idle_exit_ns`
before it even starts: a wide op launched with a 40 ms-idle poller
resident measured 0.10 ms on the dedicated stream, where the shared
stream would have made it wait the full 40 ms. So a workload can
interleave doorbell ops and wide ops without one stalling the other.

The same reasoning is why lanes have separate streams from each
other. Measured on an RTX 3070 with one lane occupied by a
device-side spin and another timed after a 10 ms gap, a shared
stream made the timed lane wait out the busy lane's whole op: 139.9
ms against a 150 ms spin and 389.9 ms against a 400 ms one, the
second well past the 250 ms quantum. On per-lane streams the same
arm reads 0.140 ms and 0.122 ms against a control of 0.24 ms.
`examples/gpu_peer_lane_stall.rs` is the arm.

### Block teams per lane

`GpuPeerConfig::blocks_per_lane` is between the two shapes. At 1 a
lane is served by one poller block on one SM, which is the shape the
doorbell op description above assumes. Above 1 a lane is worked by a
team of consecutive blocks: rank 0 owns the ring and retires the slot
once the whole team has finished, and the user op receives its rank
and the team size and strides its work over them. One doorbell op
then spreads across the device without the caller authoring a
separate `__global__`.

The team size that covers the device once is the multiprocessor count
divided by the lane count.
[`backend::detect::cuda_sm_count`](Backend-System.md#device-properties)
returns that count, and returns it without a CUDA context, so the
config is sized to the host before `GpuPeer::init` reads it:

```rust {filename="peer_config.rs"}
use flynnel::backend::detect::cuda_sm_count;
use flynnel::gpu_peer::GpuPeerConfig;

fn main() {
    let lanes = 4;
    let config = GpuPeerConfig {
        lanes,
        blocks_per_lane: match cuda_sm_count(0) {
            Some(sm) => (sm / lanes).max(1),
            None => 1,
        },
        ..Default::default()
    };
    println!("{} lanes of {} blocks each", config.lanes, config.blocks_per_lane);
}
```

The RTX 3070 reports 46 multiprocessors, so four lanes take 11 blocks
each. `None` leaves the caller with the single-block default, which is
the correct shape on a host with no device to spread across. Clamp the
quotient to whatever team size the user op supports: a hook that opens
with `if (team_rank != 0u) return 0u;` serves one rank and stays on one
SM whatever the config says.

`GpuPeer::init` clamps `blocks_per_lane` to the multiprocessor count
whenever the driver reports one, notes the clamp on stderr, and `team_size()`
returns the size each lane actually runs, which is the `team_size` the
user op receives. A team wider than the device does not stay together at
its barrier. On an RTX 5070 with 48 SMs, the barrier probe
(`examples/gpu_peer_generation_barrier.rs`) measured:
- 64-block teams: 2,496 and 704 expired generation barriers across its
  two passes, slots retired incomplete, and the kernel stalled.
- Teams of up to 32 blocks: no expiry, incomplete slot or stall in
  either pass.

#### How a team takes a slot

Rank 0 alone reads the lane's ring, which is in host memory: one round trip for the stop flag, the lane's generation and `head`, and one for the slot's descriptor. It runs every built-in op by itself.

For a user op it writes the descriptor into the lane's team record, in device memory, and the other ranks take the slot from there. Each fences its writes at system scope when the op returns and records its arrival in the same record. Rank 0 waits for every arrival, for at most `barrier_deadline_ns`, then writes the slot's status and the ring's tail. When rank 0 leaves its quantum it marks that in the record, and the rest of the team leaves with it.

Measured on Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070,
with 3.5 to 3.9 cores of the host busy and the GPU idle at both ends: a
user op that does nothing, submitted, waited on and reaped one at a time
on one resident lane, 2,000 timed ops a team. Median host round trip:

| Team | Round trip |
|---:|---:|
| 1 | 3.9 us |
| 2 | 5.6 us |
| 4 | 5.6 us |
| 8 | 5.6 us |
| 16 | 5.7 us |
| 32 | 5.6 us |

The built-in NOP, which rank 0 runs alone, took 3.7 us on one block and
3.8 us on 16, on a peer with no user ops.

#### When a team does not assemble

Rank 0 does not wait forever. `GpuPeerConfig::barrier_deadline_ns`
bounds the wait and defaults to 5 ms; past it rank 0 retires the slot
with `STATUS_TEAM_INCOMPLETE`, which is distinct from the `STATUS_ERR`
a user op sets by returning non-zero. A caller that tests only for
`STATUS_DONE` needs no change; one that reports why a slot failed can
tell a lost rank from a refused op.

Rank 0 counts that wait in its own running time. When the device's time
slice goes to the display or to another process, every block of the
peer stops at once while the device timer runs on, so a gap between two
of rank 0's clock reads that is `GpuPeerConfig::pause_cutoff_ns` or
longer (default 64 us) is taken for such a pause and left out of the
deadline, and `GpuPeer::barrier_pauses` counts the gaps left out. A
cutoff of zero counts every gap, which makes the deadline wall time.

Measured on Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070: a waiter's own steps between clock reads took 128 ns to 33 us, and every pause 65 us or more, up to 0.70 ms with the GPU otherwise idle and 4.94 ms beside a process running 20 ms kernels on every multiprocessor.

Beside that process, at a 1 ms team deadline, a run of 12,384 do-nothing ops across teams of 1 to 32 blocks retired 3 to 7 of them incomplete with a cutoff of zero, and none with the default, which left 5 to 8 pauses out of the waits.

The payload of such a slot has holes in it, since the ranks that did not arrive wrote nothing. It is not a result, and only the status shows that.

Two accessors report what the guard has seen since init. `barrier_stalls()` returns `(expiries, worst_depth)`, and `barrier_wait_max_ns()` the longest time rank 0 spent at the barrier on a slot the whole team arrived at, in nanoseconds, which is zero when `blocks_per_lane` is 1.

`worst_depth` is the ring depth at the deepest expiry, which separates
a boundary landing on a lightly fed lane (one or two) from a lane
draining a backlog (a depth near `slots_per_lane`).

Read the counter rather than a latency percentile. A consumer
measuring 12500 queries per arm found three and six expiries left no
mark on either signal they had: the 99th percentile over that many
queries is the 125th slowest, which a handful of events cannot move,
and recall moved 0.0005 across arms whose counts went 0, 3, 6. A tail
exposes these only when the window is short enough for a few events to
be most of it.

### Writing a user op

`GpuPeerConfig::user_ops_cuda` is composed into one NVRTC module after
the poller kernel and the wave helpers (`kernels/gpu_peer_wave.cu`), so
the op can call `gtimer()`, return `FLYNNEL_USER_YIELD`, and use the
`flw_` helpers. On a host without NVRTC init returns
`GpuPeerError::Driver`; [user ops as PTX](#user-ops-as-ptx) need only
the driver. The poller calls it on every thread of every block of the
lane's team. What the kernel requires of it:

- Sync scope. `__syncthreads` synchronizes the 256 threads of one
  block. The blocks of a team meet only at atomic barriers: the kernel's
  after the op, or ones the op writes itself, such as the wave helpers'.
- Sync count. Every thread of a block executes the same number of
  `__syncthreads` in one op. A thread that skips one leaves the rest of
  its block waiting at the next barrier.
- Return value. Only thread 0 of rank 0's return is read. `0` retires
  the slot `STATUS_DONE`, `USER_OP_YIELD` leaves it in the ring, and anything else
  retires it `STATUS_ERR`. A failure on another thread, or in another
  block, must be passed to that thread through shared device memory.
- Reading arguments. The payload is host memory. Every warp that
  loads a word of it makes its own round trip over the bus, and on an
  RTX 5070 those round trips queue one behind another across the device.
  Read the arguments on one thread and share them through shared memory.
  - The sparse example's scatter op on a team of 16, at 64 KiB, took 190 to
    209 us when every thread read its four argument words and 34 to 51 us
    when thread 0 read them once for the block.
  - The barrier probe's generation-0 wait at 16 blocks was 204 to 211 us
    with every thread reading its arguments and 24 us with thread 0 reading them.
- `atomicAdd`. `atomicAdd(p, v)` returns `*p` from before the addition,
  like `fetch_add`. A multi-producer position is the returned value, and
  an arrival that counts itself adds one to it.
- Span handles. A handle from `pin_bulk` may be passed to
  `submit_user`, and the op's `count` may run to the end of the pool.
- Pinning limits. `pin` rides a slot, so it takes at most one pool
  block and at most `payload_max() - 8` bytes. `pin_bulk` is the route
  for anything larger.
- Compile options. `GpuPeerConfig::user_ops_nvrtc_options` passes
  NVRTC options to the composed module verbatim. For example,
  `--fmad=false` leaves multiply-adds unfused, as a host computes them. A
  module is compiled once per process for each source and set of options,
  and a later init with the same pair loads it.
  `GpuPeer::user_ops_compiles()` counts the compilations.

#### User ops as PTX

`GpuPeerConfig::user_ops_ptx` takes the ops as PTX built ahead of time,
for a host that has a CUDA driver and no NVRTC. Each text is one module
compiled with `-rdc=true`, and together they define `flynnel_user_op`
with the signature and the contract above. The driver's linker joins
them with Flynnel's poller, built the same way
(`kernels/gpu_peer_linked.ptx`), so init compiles no source. An op that
runs a segmented wave includes `kernels/flynnel_wave.cuh`, which brings
`gtimer()`, `FLYNNEL_USER_YIELD` and the `flw_` helpers into the op's
own module, where they inline as they do for `user_ops_cuda`:

```sh
nvcc -ptx -rdc=true -arch=compute_75 -I <flynnel>/kernels my_ops.cu -o my_ops.ptx
```

The config passed to `GpuPeer::init` then takes the texts, for example `user_ops_ptx: vec![std::fs::read_to_string("my_ops.ptx")?]` beside `..GpuPeerConfig::default()`.

- `user_ops_ptx` and `user_ops_cuda` are exclusive; init refuses both
  together.
- The driver's linker compiles the poller and the ops under a cap of 80
  registers a thread, so an SM fits three of the poller's 256-thread
  blocks, as it does for a poller composed from source at 72 to 80.
  Measured on an RTX 5070 with the CUDA 13.3 toolchain, over the user ops
  of Flynnel's tests and examples:
  - An op that runs no wave links at 74 registers with no stack, where its
    composed poller takes 56 to 78.
  - A wave op links at 80 with a stack of 192 to 240 bytes a thread, where
    its composed poller takes 62 to 80 and no stack.
- A round trip through the linked poller, measured quiet on the same
  card with each poller's cells run alone, three runs: a NOP 8.5 µs
  against 8.2 µs through the composed poller, and the doorbell bench's
  user op 4.6 µs against 4.5 µs (`cargo bench --bench gpu_peer_doorbell`,
  the `doorbell_linked_*` cells beside `doorbell_*`).
- A link that fails returns `GpuPeerError::Driver` with the linker's
  log. PTX that defines no `flynnel_user_op` fails this way, and the log
  names it as an undefined reference.
- A driver older than the toolchain that made `gpu_peer_linked.ptx`
  refuses that file. Init then compiles the poller's source with NVRTC
  and links that in its place, as the default path does with
  `gpu_peer.ptx`, so such a host needs NVRTC; where it has none, init
  returns `GpuPeerError::Driver` with the driver's refusal. The caller's
  own PTX must still be one its driver reads.
- The header defines the wave region's layout version, `FLW_VERSION`. A
  wave op built against a header whose version differs from the
  library's gets `wave::STATUS_BAD_SPAN` from `flw_slice_begin`, and its
  slices retire `STATUS_ERR`. Rebuild the PTX against each release's
  header.

#### User ops as native code

`GpuPeerConfig::user_ops_native` takes the ops as relocatable native code
built ahead of time, so that nothing compiles them at run time: NVRTC
does not run, and the driver compiles only the poller's PTX. Each entry
is one object compiled with `-rdc=true`, a cubin or a fatbinary of
cubins, and together they define `flynnel_user_op` with the signature and
contract above. The driver's linker takes from a fatbinary the cubin for
the device's architecture and links it with `kernels/gpu_peer_linked.ptx`.
A wave op includes `kernels/flynnel_wave.cuh`, as for PTX:

```sh
nvcc -fatbin -rdc=true -maxrregcount=80 -I <flynnel>/kernels \
     -gencode arch=compute_75,code=sm_75 -gencode arch=compute_120,code=sm_120 \
     my_ops.cu -o my_ops.fatbin
```

The config passed to `GpuPeer::init` then takes the objects, for example `user_ops_native: vec![std::fs::read("my_ops.fatbin")?]` beside `..GpuPeerConfig::default()`.

- `user_ops_native`, `user_ops_ptx` and `user_ops_cuda` are exclusive;
  init refuses any two together.
- The link keeps the poller and the ops under 80 registers a thread, and
  a cubin is linked as it was built, so build the ops with
  `-maxrregcount=80`. Measured on an RTX 5070 with NVRTC 13.3 and driver
  621.14: an op that needed 254 registers was refused with the linker's
  log, "entry function 'flynnel_peer_poller' with max regcount of 80
  calls function 'flynnel_user_op' with regcount of 254". The same op
  built with `-maxrregcount=80` linked at 80 registers with a stack of
  872 bytes a thread, and a small op linked at 74 registers with none.
- A link that finds no code for the device returns `GpuPeerError::Driver`
  naming the device's `sm_XY`, with the linker's log. A cubin for another
  architecture is refused as `CUDA_ERROR_NO_BINARY_FOR_GPU`, and a
  fatbinary with no cubin for the device leaves `flynnel_user_op`
  undefined.
- A driver that refuses `gpu_peer_linked.ptx` gets the poller compiled by
  NVRTC, as for `user_ops_ptx`, so such a host needs NVRTC for the poller.
- Rebuild the objects against each release's `flynnel_wave.cuh`, as for
  PTX. A crate's build script finds the header of the Flynnel it links in
  `DEP_FLYNNEL_KERNELS`, the path of Flynnel's `kernels` folder, which
  Flynnel's build script exports because its manifest declares
  `links = "flynnel"`. It passes that path to nvcc with `-I`, and emits
  `cargo::rerun-if-changed` on the header so that a new header rebuilds
  the objects.

#### Yielding a slot

A user op that returns `USER_OP_YIELD` leaves its slot in the ring:
- Rank 0 writes no status and does not advance the tail.
- A team still advances its generation, so every rank takes the same
  slot again.
- The next pass runs after the poller's stop, generation and quantum
  checks, so a long op paces itself across passes and across quanta,
  with its state in VRAM.
- A yielded slot runs only while its lane has a resident quantum.
  `wait_status` relaunches the lane as it waits.
- A slot published behind a yielding one waits its turn, since lane
  order is unchanged.

`tests/gpu_peer_yield.rs` covers:
- yielding on one block and on a team;
- yielding across quantum exits;
- failure after yields;
- lane order behind a yielding slot;
- a write to the last byte of a three-block span.

### Segmented waves (`gpu_peer::wave`)

A wave runs a set of segments in generations on every block of a lane's
team. A segment may push children into the next generation. The wave's
state is in one resident span: a header, a table with one entry per
block, an id array, a staging array for rebalancing, and an arena for
state created on the device.

```rust,ignore {listing="true"}
pub enum Frontier {
    Global,
    Partition {
        rebalance_every: Option<NonZeroU32>,
    },
}

pub enum Resume {
    Device,
    Host,
}

pub enum SliceBudget {
    Detected,
    Unbounded,
    Fixed(Duration),
}

pub struct RobSpec {
    pub capacity: u32,
}

pub struct WaveSpec {
    pub roots: Vec<u32>,
    pub id_capacity: u32,
    pub arena_bytes: u32,
    pub frontier: Frontier,
    pub resume: Resume,
    pub slice_budget: SliceBudget,
    pub barrier_deadline: Duration,
    pub done_deadline: Option<Duration>,
    pub longest_generation_seed: Duration,
    pub rob: Option<RobSpec>,
}
```

`roots` are the first generation's segment ids, `id_capacity` the ids the wave can take over its whole run, roots included, and `arena_bytes` the size of the arena for segment state created on the device.

`Resume::Device` yields a stopped slice's slot so the poller runs the next slice with no host round trip; `Resume::Host` retires it so the host submits the next one. `SliceBudget::Detected` takes the budget from the watchdog detected on the device, less the poller quantum and the kernel's barrier deadline; `Unbounded` runs a slice until the wave finishes or fails, and `Fixed` is a budget the caller sets. `rob` is `None` or a reorder buffer of `capacity` records.

A caller creates the wave with `create_wave(&spec)`, runs its op with `submit_wave(&wave, op, &args)` and `wait_status`, and reads the slice state, the failure, the barrier figures and the per-block figures with `wave_stats(&wave)`.

The op runs this loop on every thread of every block:

```cuda
flw_slice s;
u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
if (bad != 0u) return bad;
while (s.running) {
    for (u32 k = flw_first(&s); k < s.end; k += flw_stride(&s)) {
        u32 id = flw_id(&s, k);
        // run segment id: flw_push(&s, child), flw_alloc(&s, bytes), flw_fail(&s, id, code)
    }
    flw_generation_end(&s);
}
return flw_slice_end(&s);
```

- `Frontier::Global`. One frontier across the team, whose range is
  fixed by a barrier at every generation. Threads stride the whole team,
  so load stays even. Each generation waits for its slowest block.
- `Frontier::Partition { rebalance_every }`.
  - Each block owns a region of ids, and a child stays in its parent's
    block.
  - With an interval N, the blocks meet every N generations, and every
    block's pending ids are gathered through staging and dealt out
    evenly, which also reclaims each region.
  - With `None` the blocks never meet, and each block stops on its own.
- `Resume::Device`. A slice that stops early returns `USER_OP_YIELD`
  and runs again without a host round trip.
- `Resume::Host`. A slice that stops early retires `STATUS_DONE`
  with `SliceState::Continue`, and the host submits the next slice.
- Slice end. Block 0 waits for every block, then returns the result.
  A failure names the lowest failing segment and the largest code:
  `FAIL_IDS`, `FAIL_ARENA`, `FAIL_BARRIER`, `FAIL_DONE` or
  `FAIL_BUDGET` for the substrate's own.

A slice stops when the time it has run, plus the longest generation
measured times the generations to the next stop check, is at least the
budget. `SliceBudget::Detected` derives the budget from the device's
watchdog delay less the poller quantum and the kernel barrier deadline,
and gives no budget when no watchdog applies.

A wave's barriers, block 0's wait for the other blocks and the slice
end's wait count their deadlines in the waiter's running time the same
way as a team's: the span stores the peer's `pause_cutoff_ns`, and
`WaveStats::barrier_pauses` counts the gaps left out.

Beside a process running 20 ms kernels on every multiprocessor, at a 1 ms barrier deadline, runs of 200 waves of 500 generations on 16 blocks completed 20 to 34 of them with a cutoff of zero and all 200 with the default, which left 8,583 to 9,056 pauses out. With the GPU otherwise idle, a cutoff of zero lost 1 wave of 200 to the display's pauses.

Every thread of a block executes the same number of `__syncthreads`, and
a thread acts only on words its block's thread 0 wrote before the last
sync. A barrier's arrival count is never reset: a block waits for the
round its own arrival fell in, so rounds stay aligned from one slice to
the next.

`tests/gpu_peer_wave.rs` walks a binary segment tree and checks the
count and checksum of the ids run against the same walk on the host. It
covers:

- A global frontier on one block and on a team.
- A partition with and without rebalancing.
- Device yields and host continuation.
- A segment failure reported in the slot status.
- Id and arena exhaustion.

#### Reorder buffer

A wave created with `rob: Some(RobSpec { capacity })` stores a record for
every segment id below `capacity` and a row for each root. Segment ids are
dense below the capacity, and roots are distinct.

On the device:
- `flw_push_child(&s, parent, id)` links `id` as the parent's next child,
  in the parent's row, and pushes it. The one thread running the parent
  links all of its children, in ordinal order, before
  `flw_rob_expanded(&s, parent)`.
- `flw_rob_expanded(&s, id)` marks the segment's own step done. A leaf is
  expanded with no children.
- `flw_rob_refuse(&s, id)` marks it refused. Its row commits nothing past
  it in pre-order, and the row records its lowest refusing id.
- `flw_rob_retired(&s, id)` marks its value retired. For a root, the row's
  value is ready.
- An id already linked can be pushed again with `flw_push`, for example to
  run a parent's fold after its children.

Block 0 commits each row in pre-order over (parent, ordinal), from its
cursor up to the first segment still pending or refused. It walks while the
other blocks wait: at every global generation barrier and at the first
barrier of a rebalance it waits for every other block to arrive, walks, and
then arrives itself, so the barrier deadline covers the walk. It also walks
after the slice-end wait.

`wave_rows` returns, for each row:
- its root;
- the first segment not yet committed;
- whether the row is complete;
- the refused segment its frontier stopped at, and its lowest refusing id;
- whether the root retired, and how many segments committed.

Between slices, the host can run segments too:
- `push_wave_segments(&wave, &[(parent, id)])` links children and appends
  them to the pending frontier.
- `report_wave_segments(&wave, &[(id, SegmentReport::Expanded)])` records
  an expansion, a refusal or a retirement.

Both are refused while the wave's last slice has not retired. The rows move
at the next walk, so a slice submitted with nothing pending walks them and
returns.

`FAIL_ROB` marks a broken ROB invariant, an id outside the ROB or a cycle in
its links, never a program's verdict: a program refuses through
`flw_rob_refuse`. Codes below `0xF000` passed to `flw_fail` are the op's
own, and any `FAIL_*` code reported beside them wins.

`tests/gpu_peer_wave_rob.rs` covers:
- every row committing on each frontier;
- a leaf never expanded blocking its row;
- a refusal stopping only its row;
- rows committing across device yields;
- host-run segments joining their rows;
- host pushes and reports waiting for the slice in flight.

#### Choosing the frontier

`wave::plan::plan` prices three frontiers per generation:
- Global: one barrier.
- Partition rebalancing every N: a rebalance (its calibrated fixed
  cost, which includes its two barriers, and a copy of every pending id)
  spread over N, plus the capacity idled as block frontiers diverge.
- Partition that never rebalances: the idling alone.

How the model works:
- Divergence. An observed imbalance `r` over `n` generations
  compounds at `r^(1/n)` per generation, capped at the team width.
- Idling. A team whose largest frontier is `r` times the mean idles
  `1 - 1/r`, averaged to half across an interval.
- No observation. The plan is a global frontier.
- One-generation interval. When the cheapest partition rebalances
  every generation, the plan is a global frontier, which also meets
  every generation but copies nothing.

Measured with the barrier probe on Windows 11 Pro on an AMD Ryzen 9
7900X with an RTX 5070, 48 SMs, with 1.6 to 2.4 cores of the host busy
(medians, forward and reverse passes, counters in VRAM, 64 generations):

| Team | Steady wait, no work | Steady wait, 250 us work | Period, 250 us work | Generation-0 wait |
|---|---|---|---|---|
| 2 | 0.35 us | 0.35 us | 261.6 / 261.0 us | 1.5 / 1.7 us |
| 4 | 0.35 us | 2.43 us | 263.2 / 264.2 us | 4.5 us |
| 8 | 0.35 us | 3.62 / 3.14 us | 262.6 / 263.6 us | 10.8 us |
| 16 | 0.38 us | 3.87 / 3.84 us | 263.3 / 263.5 us | 24.2 / 24.3 us |
| 32 | 0.35 us | 6.94 / 5.41 us | 264.4 / 266.5 us | 54.4 / 51.7 us |

What the measurements show:
- Imbalance dominates. With the slowest rank at 500 us the period is
  518 to 523 us at every width from 2 blocks, so the team's time follows
  its slowest block.
- The barrier itself is small.
- The generation-0 wait is the blocks' first reads of host memory.
  Each block's thread 0 reads the probe's five argument words from the
  slot's payload before generation 0, and those reads queue across the
  device. With every thread reading them, the wait was 17 us at 2 blocks,
  204 to 211 us at 16 and 434 to 441 us at 32. It is paid once per wave.
- Counters belong in VRAM. In the host-mapped slot payload they cost
  2.3 to 3.3 us per block per generation (106 us at 32 blocks).

#### Calibrating the costs

`GpuPeer::calibrate_waves()` measures the planner's device costs at
`team_size()` and stores them. It runs Flynnel's calibration op
(`layout::OP_WAVE_CALIBRATE`). The op walks a binary segment tree whose
segments do nothing but push their children, from 64 roots to depths 2,
4, 6 and 8. Each depth runs five times as each of three frontiers:
global, a partition that never rebalances, and a partition that
rebalances every generation. The table shows the medians.

| Cost | From |
|---|---|
| `fixed_ns`, `segment_ps` | Least-squares line through the global frontier's host round trip against its segment count. |
| `barrier_ns` | Global frontier's device time above the non-rebalancing partition's, summed over every depth, per generation. |
| `start_skew_ns` | Median first-barrier wait of the global frontier, as its blocks take the slot; 0 for a team of one, which enters no barrier there. |
| `rebalance_fixed_ns`, `copy_ps_per_id` | Non-negative least-squares fit of block 0's time in rebalances against the rebalances run and the ids they moved, over every depth of the partition that rebalances every generation. |
| `generation_ns` | Longest generation any run measured. |

Device time is the slice time block 0 sums in the span. A difference
that comes out negative is recorded as zero. The op is built with the wave
helpers into the module that contains user ops, so calibration needs
`user_ops_cuda` or `user_ops_ptx` set, and it returns an error with
neither.

The costs are written to the device's record in the calibration table,
next to the doorbell timings. A peer started later on the same device
reads them into `wave_costs()` when the team size matches.
`wave_costs.plan_inputs(&stats, frontier)` builds the planner's inputs
from a program's last wave:
- Imbalance: the one that wave recorded. A global frontier records
  each block's share of the children pushed in one generation, and a
  partition records its pending ids at each rebalance.
- Pending ids: the ids moved per rebalance, or the ids pushed per
  generation when the wave never rebalanced.

### Watchdog detection (`gpu_peer::watchdog`)

`watchdog::detect(ordinal)` reports which watchdog can reset a device
whose work runs too long, and what it read to arrive at that result. On Windows, TDR
covers WDDM and MCDM devices, and its level and delay come from
`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`, with the
documented defaults (level 3, 2 s) when a value is absent. The driver
model comes from NVML, loaded at run time and matched to the CUDA
ordinal by PCI bus id.

The rules:
- TCC devices: outside TDR.
- Level 0: disables detection.
- Unreadable TDR settings: the documented delay is taken.
- Unreadable driver model: treated as covered.

Both fallbacks are named in the basis string. `watchdog::decide` contains
the rules, separate from the reads, so every case is tested without a
device.

### Batching wide ops and quiescing the poller

Two knobs matter for a many-small-kernel workload on WDDM, where
every stream sync flushes the command buffer.

`launch_wide` is synchronous: it flushes per call, which is fine for
one-off work but costly for a chain. `launch_wide_async` enqueues on
the wide stream and returns; the stream is FIFO, so a dependent chain
stays correct, and one `sync_wide` at the end pays a single flush for
the whole batch. Measured on a 200-kernel dependent chain (RTX 3070):
per-call 3.71 ms, async batch 2.16 ms, a 1.7x lift from paying one
flush instead of 200.

`pause_poller` / `resume_poller` quiesce the busy-polling doorbell
poller. The poller spins its lanes while resident, occupying the SMs;
a co-running memory-bound wide op needs those SMs to keep
enough warps in flight to saturate memory bandwidth. Pause the poller
around a heavy wide batch to give it the whole device, then resume;
small doorbell ops submitted while paused simply queue and are
consumed after resume. Measured on a 16 MiB streaming op: pausing
reclaimed ~10% on this hardware, more where the co-runner is more
occupancy-starved. E2E:
[`examples/gpu_wide_batch_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_wide_batch_demo.rs).

### Loading wide kernels from checked-in PTX; the context and stream

`load_wide_kernel_ptx(ptx, entry)` builds a `WideKernel` from PTX text the driver JIT-compiles, so a consumer can ship its kernels the same way Flynnel ships its own, with no NVRTC at run time.

`context()` and `wide_stream()` expose the CUDA context and the wide stream: work a consumer enqueues on that stream (its own kernels, library calls) is FIFO-ordered with `launch_wide_async` launches and fenced by `sync_wide`.

cudarc's `CudaContext::new` retains the
device's primary context, so device pointers from the peer's resident
pool are valid for any other cudarc user on the same device in the
process (verified by the accel-route parity test, which launches on
peer-pinned buffers through a separate `CudaBackend`).

`pin_bulk` claims the lowest free run of consecutive pool blocks that
covers the data, whatever order earlier blocks were released in, and
`unpin` returns every block of the span.

## Batched linear algebra (`gpu_peer::linalg`)

Four op families as house-owned f64 kernels in
`kernels/linalg_f64.ptx` (driver-JIT'd; NVRTC fallback from the
embedded `.cu` when a driver rejects the PTX, and `GpuPeerError::Driver`
with the refusal where the host has no NVRTC; no cuBLAS / cuSOLVER
at build or run time), over resident blocks:

| Op | Kernel | Contract |
|---|---|---|
| einsum | `flynnel_einsum_f64` | Any `"ij,jk->ik"`-style contraction over one or two operands (matmul, outer product, n-d outer, axis sums, trace, transposed contractions), batched; one thread per output element, fma-accumulated in ascending contracted-index order. |
| GEMM | `flynnel_gemm_batched_f64` | Batched row-major `C = A x B`, 16x16 shared-memory tiles, fma with `k` ascending. |
| Symmetric eigen | `flynnel_syev_jacobi_f64_{blk,thr}` | Batched Jacobi eigendecomposition, `n <= 64`; eigenvalues in diagonal order plus optional eigenvectors. |
| SVD | `flynnel_gesvd_jacobi_f64_{blk,thr}` | Batched one-sided Jacobi SVD, `m >= n`, `m <= 64`; `A` is overwritten with `U`, singular values in column order, optional `V`. |
| Symmetric eigen (bisection) | `flynnel_syev_bisect_f64_blk` (`linalg_bisect_f64.ptx`) | Batched Householder tridiagonalization (EISPACK tred2) then bisection with Sturm counts, one thread per eigenvalue; eigenvectors by inverse iteration with cluster orthonormalization; `n <= 64`, one block per matrix; eigenvalues ascending. |
| SVD (bisection) | `flynnel_gesvd_bisect_f64_blk` (`linalg_bisect_f64.ptx`) | Batched Householder bidiagonalization (LINPACK dsvdc) then bisection on the Golub-Kahan tridiagonal for the singular values, inverse iteration for the vectors; `m >= n`, `m <= 64`; `A` is overwritten with `U`, singular values descending, optional `V`, needs a scratch buffer. |
| LU | `flynnel_getrf_f64_blk`, `flynnel_getrs_f64_blk` (`linalg_lu_f64.ptx`) | Batched LU with partial pivoting, one block per matrix, `n <= 64`: the factor packs `U` and the unit-lower multipliers in place with the pivot row per step and a flag one past the first zero pivot; the solve takes `n x nrhs` right-hand sides (`nrhs <= 64`) or, with the identity flag, writes the inverse; every update is an explicit fused multiply-add in the host reference's order. |
| GEMM (Ozaki) | `flynnel_ozaki_{rowexp,colexp,split_a,split_bt,gemm}_f64` (`ozaki_f64.ptx`) | `C = A x B` on the int8 tensor cores: operands split into eight 7-bit slices aligned to their row (A) or column (B) maximum exponent, 36 slice pairs multiplied exactly by int8 mma into int32, recombined in f64 with two-sum compensation; `m`, `n`, `k` multiples of 32, `k <= 16384`, finite operands. |

Two Jacobi kernel shapes exist because the best one depends on `n` and on the batch:

- `blk` runs one 256-thread block per matrix with the matrix in 32 KB of static shared memory and applies `n / 2` disjoint rotations per tournament round.
- `thr` runs one thread per matrix in local memory (`n <= 16`) and needs enough matrices to fill the device.

`jacobi_shape_for(n, batch)` returns `thr` when `n <= 16` and `batch >= JACOBI_THREAD_SHAPE_BATCH_PER_N * n` (256 per unit of `n`), `blk` otherwise.

The constant comes from a measurement: `benches/gpu_linalg.rs` on an RTX 3070 and an RTX 5070 puts the crossover at batch 1024 for n=4, 2048 for n=8 and 4096 for n=16, for syev and gesvd alike, with `blk` ahead by up to 3x below it (n=16, batch 1024) and `thr` ahead by up to 24x above it (n=4, batch 65536). The measured tables are at the end of this section.

Three surfaces over the same kernels. The first queues work on the wide stream over device addresses:

```rust,ignore {listing="true"}
impl LinalgKernels {
    pub fn load(peer: &GpuPeer) -> Result<Self, GpuPeerError> {

impl EinsumSpec {
    pub fn parse(

pub fn jacobi_shape_for(n: usize, batch: usize) -> JacobiShape {
pub fn launch_einsum(
pub fn launch_gemm(
pub fn launch_syev(
pub fn launch_gesvd(
pub fn launch_syev_bisect(
pub fn launch_gesvd_bisect(
pub fn syev_bisect_scratch_bytes(batch: u32, n: u32) -> usize {
pub fn gesvd_bisect_scratch_bytes(batch: u32, m: u32, n: u32) -> usize {
pub fn launch_getrf(
pub fn launch_getrs(
```

Queue a step, then call `peer.sync_wide()` once. The bisection launches return eigenvalues ascending and singular values descending, and the `*_scratch_bytes` functions size their workspaces. `launch_getrf` factors in place with `i32` pivots and info; `launch_getrs` writes the solutions over `b`, or with `identity_rhs` the inverse.

The second runs synchronously over host buffers (pin, launch, sync, fetch, unpin):

```rust,ignore {listing="true"}
pub fn einsum_batched(
pub fn gemm_batched(
pub fn syev_batched(
pub fn gesvd_batched(
pub fn syev_bisect_batched(
pub fn gesvd_bisect_batched(
pub const SYEV_BISECT_MIN_N: usize = 32;
pub const GESVD_BISECT_MIN_N: usize = 64;
pub fn syev_method_for(n: usize) -> LinalgMethod {
pub fn gesvd_method_for(n: usize) -> LinalgMethod {
pub fn syev_auto_batched(
pub fn gesvd_auto_batched(
pub struct LuResult {
pub fn getrf_batched(
pub fn getrs_batched(
pub fn getri_batched(
pub fn lu_det_batched(lu: &[f64], piv: &[i32], batch: usize, n: usize) -> Vec<f64> {
```

The `_auto_` pair routes by size: bisection from `SYEV_BISECT_MIN_N` for eigenvalues and `GESVD_BISECT_MIN_N` for singular values, Jacobi below, as `syev_method_for` and `gesvd_method_for` return. `lu_det_batched` folds the factors on the host.

The third splits the batch between the device and the CPU pool by the call site's measured share (`sched::hybrid_auto_split_ranges`):

```rust,ignore {listing="true"}
pub const TANDEM_CPU_CHUNK: usize = 64;
pub fn gemm_tandem_batched(
pub fn syev_tandem_batched(
pub fn gesvd_tandem_batched(
pub fn sort_eigenpairs_ascending(w: &mut [f64], v: Option<&mut [f64]>, n: usize) {
pub fn sort_singular_descending(u: &mut [f64], sigma: &mut [f64], v: Option<&mut [f64]>, m: usize, n: usize) {
pub fn group_by_shape<S: Ord + Copy>(shapes: &[S]) -> Vec<(S, Vec<usize>)> {
pub fn gather_items(src: &[f64], offsets: &[usize], item_len: usize, indices: &[usize]) -> Vec<f64> {
pub fn scatter_items(batch: &[f64], offsets: &[usize], item_len: usize, indices: &[usize], dst: &mut [f64]) {
```

The tandem helpers are `#[track_caller]`: the share is measured per calling source location and per log2 batch bucket, starting at 500 per mille, so call each from one place. The CPU share runs the `cpu::` reference on the pool in runs sized to give two runs per worker, at most `TANDEM_CPU_CHUNK` matrices each. Eigenvalues come back ascending and singular values descending for every item, whichever side computed it. Every kernel takes one shape per call, so for ragged inputs `group_by_shape` groups the indices into one uniform batch per shape, and `gather_items` and `scatter_items` move the items.

`gpu_peer::ozaki` is the tensor-core GEMM, with its workspace pinned in the resident pool:

```rust,ignore {listing="true"}
impl OzakiKernels {
    pub fn load(peer: &GpuPeer) -> Result<Self, GpuPeerError> {

impl OzakiWorkspace {
    pub fn new(peer: &mut GpuPeer, batch: u32, m: u32, n: u32, k: u32) -> Result<Self, GpuPeerError> {
    pub fn bytes(batch: u32, m: u32, n: u32, k: u32) -> usize {
    pub fn release(self, peer: &mut GpuPeer) -> Result<(), GpuPeerError> {

pub fn launch_ozaki_gemm(
pub fn ozaki_gemm_batched(
pub fn error_bound(a_row: &[f64], b_col: &[f64]) -> f64 {
```

`launch_ozaki_gemm` queues it over device addresses and `ozaki_gemm_batched` runs it over host buffers. `error_bound` is the per-element bound the parity tests check against, `2^-53 * k * max|A row| * max|B column|`.

CPU references with the kernels' semantics, and the accel-op registrations (see [Backend System](Backend-System.md)):

```rust,ignore {listing="true"}
pub mod cpu {
    pub fn einsum(spec: &EinsumSpec, a: &[f64], b: Option<&[f64]>, batch: usize) -> Vec<f64> {
    pub fn gemm_batched(a: &[f64], b: &[f64], batch: usize, m: usize, n: usize, k: usize) -> Vec<f64> {
    pub fn syev_jacobi(a: &[f64], n: usize, max_sweeps: u32, want_v: bool) -> (Vec<f64>, Option<Vec<f64>>) {
    pub fn syev_jacobi_batched(
    pub fn gesvd_jacobi(
    pub fn gesvd_jacobi_batched(
    pub fn getrf_batched(a: &[f64], batch: usize, n: usize) -> (Vec<f64>, Vec<i32>, Vec<i32>) {
    pub fn getrs_batched(lu: &[f64], piv: &[i32], b: &[f64], batch: usize, n: usize, nrhs: usize) -> Vec<f64> {
    pub fn getri_batched(lu: &[f64], piv: &[i32], batch: usize, n: usize) -> Vec<f64> {

pub fn register_linalg_accel_ops() -> LinalgAccelOps {
pub fn bind_linalg_kernels(ops: &LinalgAccelOps, backend: Backend) -> Result<(), BackendError> {
pub fn gemm_accel(
pub fn syev_accel(
pub fn gesvd_accel(
```

Parity contract, verified on the device by `tests/gpu_linalg_parity.rs` (RTX 3070 and RTX 5070):

- Einsum and GEMM match the CPU references bit for bit (the same fma order).
- The Jacobi ops rotate pairs in tournament order while the CPU references sweep cyclically, so eigenvalues and singular values agree to `1e-10` relative, with eigenvectors checked by `A v = lambda v`, and the SVD by `A = U diag(sigma) V^T` and `U^T U = I` at `1e-9` of the operand norm.

Reducers a consumer wants (trace, Frobenius norm, spectral
radius, nuclear norm, condition number, determinant) are host-side
folds over the einsum, eigenvalue and singular-value outputs.

The bisection kernels are checked by `tests/gpu_bisect_parity.rs`
against the same Jacobi CPU references: eigenvalues and singular
values to `1e-10` relative, eigenvectors by `A v = lambda v`, the
SVD by reconstruction and orthonormal `U` and `V`, square and
rectangular, with repeated and vanishing spectra. Their outputs are
sorted (eigenvalues ascending, singular values descending), unlike
the Jacobi kernels' diagonal order. Eigenvalues closer than
`1e3 * eps * ||T||` are treated as one cluster: their inverse
iterations use distinct shifts and the cluster is orthonormalized
by its first thread.

The LU kernels are checked by `tests/gpu_lu_parity.rs`: factors,
pivots and flags match `cpu::getrf_batched` bit for bit at n = 1, 2,
3, 8, 16, 33 and 64, solves and inverses match `cpu::getrs_batched`
and `cpu::getri_batched` bit for bit, residuals `A x - b` and `A
inv(A) - I` stay within `1e-12` of the operand scale, determinants follow
the pivot signs, and a zero column sets the same flag on both sides.
The Frobenius inner product `"ij,ij->"` is covered in
`tests/gpu_linalg_parity.rs`, bit for bit against `cpu::einsum`.

The tandem helpers are checked by `tests/gpu_tandem_parity.rs`: the
GEMM result is bit-identical to the CPU reference whatever the
split, both sides always receive items, the share stays within
50..=950 per mille and after six calls is on the side of the
measured per-item balance; eigenvalues and singular values match the
sorted references to `1e-10` relative with `A v = lambda v` and the
SVD reconstruction at `1e-9`, ascending and descending per item.

The Ozaki GEMM is not bit-identical to `flynnel_gemm_batched_f64`:
its summation order differs from the fma-ordered kernel, and
elements far below their row or column maximum lose the bits that
fall outside the eight slices. `tests/gpu_ozaki_parity.rs` checks it
against the bound `error_bound` states, `2^-53 * k * max|A row| *
max|B column|` per element (plus the same allowance for the
reference's own rounding), on uniform and ill-scaled operands, and
to bit-identical results where the reference is exact (small
integers).

### Measured: kernels against the CPU

`benches/gpu_linalg.rs`. Two hosts: an RTX 3070 with a Ryzen 7 2700 (16 threads) and an RTX 5070 with a Ryzen 9 7900X (24 threads). Every contender computes the same result from the same inputs.

- GPU columns are kernel wall per call (one launch, one stream sync) with the operands already resident, taken after a 300 ms ramp of back-to-back launches so the device is at boost clocks; the 3070 otherwise measures at idle clocks for kernels under a millisecond.
- CPU-par is the CPU reference run through Flynnel `collect_indexed` with 64 matrices per item under the default adaptive plan; serial is the same reference on one thread.
- Batches of 65536 at n=64 exceed the bench's 1.5 GiB resident pool and are not measured.
- The 3070 columns come from one run of the whole bench plus the ramp; the 5070 columns from two runs on an idle machine (Jacobi sections, then GEMM and einsum), whose sub-millisecond cells were already at boost.

#### Tandem: device alone, CPU pool alone, both

`benches/gpu_linalg.rs` section `tandem`. Every column is a host-buffer helper end to end, so each includes its pin and fetch:

- The device alone: `gemm_batched` / `syev_auto_batched` / `gesvd_auto_batched`.
- The pool alone: the CPU reference through `collect_indexed` with 64 matrices per item.
- Tandem: the `*_tandem_batched` helper after twelve warm calls have set the call site's share (the model moves one eighth per call; medians of three further calls).

Every call of a cell is made from the same source line: the helpers are `#[track_caller]` and measure the share per calling location, so a call from another line starts at 500 per mille. `share` is the CPU share in per mille the site had measured, `cpu-side` and `dev-side` the two halves' own wall times on one more call. Eigen and SVD rows request vectors.

Cells whose pins would exceed half the 1.5 GiB pool are skipped (n = 64 at batch 8192). RTX 3070 with the Ryzen 7 2700 (16 threads), idle machine.

| Op | n | Batch | 3070 GPU ms | 3070 CPU-par ms | 3070 tandem ms | 3070 GPU/tan | 3070 par/tan | 3070 share | 3070 cpu-side ms | 3070 dev-side ms |
|---|---|---|---|---|---|---|---|---|---|---|
| gemm | 16 | 1024 | 6.751 | 1.379 | 2.081 | 3.24x | 0.66x | 789 | 0.975 | 1.035 |
| syev | 16 | 1024 | 8.880 | 22.253 | 8.643 | 1.03x | 2.57x | 460 | 6.148 | 6.797 |
| gesvd | 16 | 1024 | 11.228 | 19.726 | 8.315 | 1.35x | 2.37x | 621 | 7.597 | 7.304 |
| gemm | 16 | 8192 | 31.644 | 6.465 | 12.979 | 2.44x | 0.50x | 881 | 7.828 | 6.317 |
| syev | 16 | 8192 | 57.370 | 85.703 | 64.155 | 0.89x | 1.34x | 480 | 55.861 | 54.977 |
| gesvd | 16 | 8192 | 60.649 | 72.960 | 57.520 | 1.05x | 1.27x | 576 | 49.616 | 50.851 |
| gemm | 32 | 1024 | 15.059 | 10.578 | 7.868 | 1.91x | 1.34x | 818 | 5.919 | 9.286 |
| syev | 32 | 1024 | 31.110 | 152.024 | 31.906 | 0.98x | 4.76x | 314 | 29.785 | 30.434 |
| gesvd | 32 | 1024 | 45.124 | 139.589 | 60.463 | 0.75x | 2.31x | 455 | 53.221 | 52.673 |
| gemm | 32 | 8192 | 221.141 | 43.403 | 70.690 | 3.13x | 0.61x | 855 | 49.830 | 45.817 |
| syev | 32 | 8192 | 293.604 | 638.386 | 278.310 | 1.05x | 2.29x | 323 | 235.625 | 203.108 |
| gesvd | 32 | 8192 | 401.058 | 740.072 | 400.764 | 1.00x | 1.85x | 417 | 330.714 | 272.997 |
| gemm | 64 | 1024 | 98.197 | 88.010 | 56.013 | 1.75x | 1.57x | 742 | 37.126 | 31.553 |
| syev | 64 | 1024 | 144.415 | 1380.074 | 191.191 | 0.76x | 7.22x | 166 | 180.995 | 189.477 |
| gesvd | 64 | 1024 | 234.260 | 1321.027 | 305.610 | 0.77x | 4.32x | 281 | 287.879 | 292.405 |

The same section on the RTX 5070 with the Ryzen 9 7900X (24 threads);
another process's accuracy pass was running on one thread, the host's load sampled 1 percent
before the section and 0 percent after it.

| Op | n | Batch | 5070 GPU ms | 5070 CPU-par ms | 5070 tandem ms | 5070 GPU/tan | 5070 par/tan | 5070 share | 5070 cpu-side ms | 5070 dev-side ms |
|---|---|---|---|---|---|---|---|---|---|---|
| gemm | 16 | 1024 | 1.758 | 0.694 | 0.854 | 2.06x | 0.81x | 826 | 0.590 | 0.444 |
| syev | 16 | 1024 | 4.985 | 7.565 | 3.196 | 1.56x | 2.37x | 570 | 2.700 | 2.756 |
| gesvd | 16 | 1024 | 6.648 | 6.615 | 3.398 | 1.96x | 1.95x | 723 | 2.782 | 2.666 |
| gemm | 16 | 8192 | 11.871 | 1.606 | 3.411 | 3.48x | 0.47x | 929 | 1.988 | 2.780 |
| syev | 16 | 8192 | 23.604 | 31.222 | 22.149 | 1.07x | 1.41x | 618 | 19.264 | 17.939 |
| gesvd | 16 | 8192 | 24.898 | 24.602 | 20.264 | 1.23x | 1.21x | 731 | 18.364 | 17.957 |
| gemm | 32 | 1024 | 5.987 | 3.187 | 2.737 | 2.19x | 1.16x | 873 | 1.930 | 1.452 |
| syev | 32 | 1024 | 17.029 | 32.142 | 14.760 | 1.15x | 2.18x | 452 | 10.360 | 12.176 |
| gesvd | 32 | 1024 | 27.264 | 47.893 | 18.102 | 1.51x | 2.65x | 603 | 17.917 | 15.307 |
| gemm | 32 | 8192 | 46.786 | 9.731 | 13.407 | 3.49x | 0.73x | 903 | 9.944 | 17.581 |
| syev | 32 | 8192 | 131.182 | 211.761 | 102.601 | 1.28x | 2.06x | 491 | 100.501 | 110.317 |
| gesvd | 32 | 8192 | 216.579 | 197.723 | 127.142 | 1.70x | 1.56x | 606 | 120.441 | 113.048 |
| gemm | 64 | 1024 | 23.998 | 24.077 | 13.551 | 1.77x | 1.78x | 793 | 10.505 | 14.889 |
| syev | 64 | 1024 | 48.131 | 408.421 | 58.838 | 0.82x | 6.94x | 229 | 59.678 | 53.080 |
| gesvd | 64 | 1024 | 111.143 | 422.921 | 104.577 | 1.06x | 4.04x | 399 | 102.547 | 90.087 |


#### Batched LU: factor, solve (nrhs = 1), inverse

`benches/gpu_linalg.rs` section `lu`, RTX 3070 with the
Ryzen 7 2700, same method as the tables below: GPU is kernel wall with
the operands resident (the factor refactors its resident copy in
place each launch; the work per launch does not depend on the data),
CPU-par the CPU reference through `collect_indexed` with 64 matrices
per item, serial the reference on one thread. Pin+fetch is the
host-buffer helper's transfer cost per call.

| Op | n | Batch | GPU ms | CPU-par ms | serial ms | GPU/par | GPU/ser | pin+fetch ms |
|---|---|---|---|---|---|---|---|---|
| getrf | 8 | 1024 | 0.229 | 0.195 | 0.694 | 0.85x | 3.0x | 1.57 |
| getrs | 8 | 1024 | 0.102 | 0.204 | 0.360 | 2.0x | 3.5x | 0.43 |
| getri | 8 | 1024 | 0.086 | 0.325 | 1.444 | 3.8x | 16.8x | 0.66 |
| getrf | 8 | 8192 | 1.597 | 0.706 | 5.867 | 0.44x | 3.7x | 10.54 |
| getrs | 8 | 8192 | 0.653 | 0.568 | 3.086 | 0.87x | 4.7x | 3.24 |
| getri | 8 | 8192 | 0.561 | 1.254 | 10.724 | 2.2x | 19.1x | 9.72 |
| getrf | 16 | 1024 | 0.445 | 1.021 | 5.865 | 2.3x | 13.2x | 6.60 |
| getrs | 16 | 1024 | 0.200 | 0.665 | 3.304 | 3.3x | 16.6x | 2.90 |
| getri | 16 | 1024 | 0.166 | 2.880 | 12.077 | 17.4x | 72.8x | 10.28 |
| getrf | 16 | 8192 | 3.375 | 4.450 | 50.842 | 1.3x | 15.1x | 108.45 |
| getrs | 16 | 8192 | 1.320 | 3.699 | 31.514 | 2.8x | 23.9x | 22.94 |
| getri | 16 | 8192 | 1.201 | 7.496 | 89.055 | 6.2x | 74.1x | 65.87 |
| getrf | 32 | 1024 | 0.977 | 5.249 | 25.090 | 5.4x | 25.7x | 29.35 |
| getrs | 32 | 1024 | 0.372 | 2.655 | 13.135 | 7.1x | 35.3x | 10.66 |
| getri | 32 | 1024 | 0.494 | 11.150 | 65.554 | 22.6x | 132.7x | 50.47 |
| getrf | 32 | 8192 | 7.070 | 14.787 | 169.476 | 2.1x | 24.0x | 265.21 |
| getrs | 32 | 8192 | 2.277 | 12.318 | 91.214 | 5.4x | 40.1x | 67.40 |
| getri | 32 | 8192 | 3.578 | 38.783 | 463.215 | 10.8x | 129.5x | 271.97 |
| getrf | 64 | 1024 | 2.400 | 42.430 | 119.154 | 17.7x | 49.7x | 129.74 |
| getrs | 64 | 1024 | 0.713 | 22.075 | 83.828 | 31.0x | 117.6x | 53.58 |
| getri | 64 | 1024 | 2.362 | 38.649 | 266.501 | 16.4x | 112.8x | 111.90 |
| getrf | 64 | 8192 | 17.343 | 102.590 | 910.304 | 5.9x | 52.5x | 867.07 |
| getrs | 64 | 8192 | 5.231 | 44.250 | 446.476 | 8.5x | 85.4x | 253.29 |
| getri | 64 | 8192 | 17.319 | 189.269 | 1978.660 | 10.9x | 114.3x | 815.91 |

The same section on the RTX 5070 with the Ryzen 9 7900X (24 threads),
idle machine, same day:

| Op | n | Batch | GPU ms | CPU-par ms | serial ms | GPU/par | GPU/ser | pin+fetch ms |
|---|---|---|---|---|---|---|---|---|
| getrf | 8 | 1024 | 0.188 | 0.095 | 0.307 | 0.50x | 1.6x | 0.99 |
| getrs | 8 | 1024 | 0.080 | 0.073 | 0.186 | 0.91x | 2.3x | 0.33 |
| getri | 8 | 1024 | 0.058 | 0.176 | 0.610 | 3.0x | 10.4x | 0.46 |
| getrf | 8 | 8192 | 1.076 | 0.373 | 3.057 | 0.35x | 2.8x | 4.37 |
| getrs | 8 | 8192 | 0.506 | 0.253 | 2.697 | 0.50x | 5.3x | 1.41 |
| getri | 8 | 8192 | 0.380 | 0.595 | 6.038 | 1.6x | 15.9x | 4.15 |
| getrf | 16 | 1024 | 0.290 | 0.370 | 1.992 | 1.3x | 6.9x | 2.33 |
| getrs | 16 | 1024 | 0.146 | 0.205 | 1.276 | 1.4x | 8.7x | 0.94 |
| getri | 16 | 1024 | 0.148 | 0.607 | 4.402 | 4.1x | 29.7x | 2.00 |
| getrf | 16 | 8192 | 2.192 | 1.229 | 16.230 | 0.56x | 7.4x | 15.04 |
| getrs | 16 | 8192 | 0.844 | 0.814 | 9.688 | 0.97x | 11.5x | 4.67 |
| getri | 16 | 8192 | 0.824 | 2.306 | 32.130 | 2.8x | 39.0x | 14.88 |
| getrf | 32 | 1024 | 0.620 | 2.264 | 11.722 | 3.7x | 18.9x | 7.68 |
| getrs | 32 | 1024 | 0.278 | 0.664 | 4.534 | 2.4x | 16.3x | 2.31 |
| getri | 32 | 1024 | 0.321 | 4.989 | 27.752 | 15.6x | 86.5x | 6.82 |
| getrf | 32 | 8192 | 4.775 | 6.933 | 100.772 | 1.5x | 21.1x | 53.03 |
| getrs | 32 | 8192 | 1.831 | 2.920 | 40.296 | 1.6x | 22.0x | 16.14 |
| getri | 32 | 8192 | 2.609 | 14.173 | 205.939 | 5.4x | 78.9x | 50.06 |
| getrf | 64 | 1024 | 1.536 | 7.715 | 50.397 | 5.0x | 32.8x | 27.47 |
| getrs | 64 | 1024 | 0.524 | 3.378 | 21.215 | 6.5x | 40.5x | 7.54 |
| getri | 64 | 1024 | 1.573 | 16.235 | 118.151 | 10.3x | 75.1x | 24.51 |
| getrf | 64 | 8192 | 12.260 | 29.600 | 389.781 | 2.4x | 31.8x | 192.37 |
| getrs | 64 | 8192 | 3.700 | 12.119 | 134.918 | 3.3x | 36.5x | 60.77 |
| getri | 64 | 8192 | 11.568 | 70.609 | 881.799 | 6.1x | 76.2x | 189.53 |

#### Batched GEMM (m = n = k)

| n | Batch | 3070 GPU ms | 3070 CPU-par ms | 3070 serial ms | 3070 GPU/par | 3070 GPU/ser | 5070 GPU ms | 5070 CPU-par ms | 5070 serial ms | 5070 GPU/par | 5070 GPU/ser |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1024 | 0.037 | 0.192 | 0.466 | 5.2x | 12.6x | 0.018 | 0.089 | 0.363 | 4.9x | 20.2x |
| 8 | 8192 | 0.118 | 3.132 | 4.778 | 26.5x | 40.5x | 0.092 | 1.855 | 3.276 | 20.2x | 35.6x |
| 8 | 65536 | 0.828 | 23.304 | 39.653 | 28.1x | 47.9x | 0.513 | 17.197 | 25.019 | 33.5x | 48.8x |
| 16 | 1024 | 0.041 | 1.036 | 4.677 | 25.3x | 114.1x | 0.026 | 0.452 | 3.099 | 17.4x | 119.2x |
| 16 | 8192 | 0.214 | 7.197 | 38.368 | 33.6x | 179.3x | 0.133 | 4.009 | 24.555 | 30.1x | 184.6x |
| 16 | 65536 | 1.587 | 59.883 | 317.968 | 37.7x | 200.4x | 0.997 | 34.084 | 188.773 | 34.2x | 189.3x |
| 32 | 1024 | 0.216 | 11.323 | 61.322 | 52.4x | 283.9x | 0.134 | 2.958 | 22.215 | 22.1x | 165.8x |
| 32 | 8192 | 1.603 | 45.385 | 322.299 | 28.3x | 201.1x | 0.992 | 15.867 | 188.569 | 16.0x | 190.1x |
| 32 | 65536 | 12.588 | 364.272 | 2606.454 | 28.9x | 207.1x | 7.971 | 106.250 | 1314.482 | 13.3x | 164.9x |
| 64 | 1024 | 1.576 | 55.813 | 355.628 | 35.4x | 225.7x | 0.997 | 16.633 | 188.629 | 16.7x | 189.2x |
| 64 | 8192 | 12.542 | 300.222 | 2917.730 | 23.9x | 232.6x | 8.059 | 105.231 | 1538.680 | 13.1x | 190.9x |

#### einsum outer product `"i,j->ij"` and row sum `"ij->i"`

| Op | n | Batch | 3070 GPU ms | 3070 serial ms | 3070 GPU/ser | 5070 GPU ms | 5070 serial ms | 5070 GPU/ser |
|---|---|---|---|---|---|---|---|---|
| outer | 16 | 8192 | 0.591 | 23.893 | 40.4x | 0.195 | 20.283 | 104.0x |
| outer | 16 | 65536 | 4.620 | 196.956 | 42.6x | 1.152 | 166.092 | 144.2x |
| outer | 64 | 8192 | 8.897 | 422.079 | 47.4x | 2.130 | 329.642 | 154.8x |
| rowsum | 16 | 8192 | 0.201 | 12.049 | 59.9x | 0.065 | 10.102 | 155.4x |
| rowsum | 16 | 65536 | 1.294 | 108.068 | 83.5x | 0.362 | 81.475 | 225.1x |
| rowsum | 64 | 8192 | 2.844 | 156.359 | 55.0x | 0.645 | 158.184 | 245.2x |

#### Symmetric eigenvalues (Jacobi): kernel wall per shape

`thr` is thread-per-matrix and exists for `n <= 16`; the shape rule
above follows from these two tables.

| n | Batch | 3070 blk ms | 3070 thr ms | 3070 CPU-par ms | 3070 serial ms | 5070 blk ms | 5070 thr ms | 5070 CPU-par ms | 5070 serial ms |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 1024 | 0.580 | 0.254 | 0.318 | 1.661 | 0.447 | 0.169 | 0.211 | 1.280 |
| 4 | 2048 | 1.097 | 0.255 | 0.622 | 3.354 | 0.874 | 0.172 | 0.307 | 3.240 |
| 4 | 4096 | 2.192 | 0.260 | 0.917 | 6.665 | 1.714 | 0.174 | 0.466 | 5.123 |
| 4 | 8192 | 4.255 | 0.265 | 1.750 | 13.518 | 3.390 | 0.177 | 0.780 | 9.597 |
| 4 | 65536 | 33.789 | 1.508 | 11.105 | 107.614 | 27.514 | 0.974 | 5.130 | 83.492 |
| 8 | 1024 | 1.522 | 1.817 | 2.126 | 10.765 | 1.187 | 1.227 | 1.077 | 8.707 |
| 8 | 2048 | 2.844 | 1.818 | 3.901 | 21.297 | 2.354 | 1.234 | 1.596 | 15.574 |
| 8 | 4096 | 5.578 | 1.818 | 5.489 | 42.266 | 4.591 | 1.236 | 2.733 | 29.856 |
| 8 | 8192 | 11.096 | 1.873 | 9.233 | 86.540 | 9.171 | 1.278 | 4.564 | 60.196 |
| 8 | 65536 | 88.205 | 21.876 | 68.520 | 700.034 | 73.413 | 7.255 | 33.739 | 518.821 |
| 16 | 1024 | 4.207 | 13.088 | 11.858 | 63.216 | 3.107 | 9.607 | 7.300 | 60.091 |
| 16 | 2048 | 8.095 | 13.216 | 20.969 | 124.859 | 6.194 | 9.559 | 10.852 | 118.699 |
| 16 | 4096 | 15.881 | 14.783 | 33.957 | 247.766 | 12.466 | 9.629 | 18.208 | 215.571 |
| 16 | 8192 | 31.637 | 18.230 | 70.985 | 536.388 | 24.172 | 9.716 | 30.440 | 465.845 |
| 16 | 65536 | 253.246 | 200.575 | 440.614 | 4119.796 | 195.561 | 87.195 | 207.875 | 3603.960 |
| 32 | 1024 | 17.363 | - | 69.621 | 393.813 | 12.199 | - | 24.166 | 368.755 |
| 32 | 2048 | 33.796 | - | 140.201 | 802.135 | 23.935 | - | 66.348 | 709.098 |
| 32 | 4096 | 66.901 | - | 245.432 | 1705.866 | 48.235 | - | 110.128 | 1361.831 |
| 32 | 8192 | 132.476 | - | 417.251 | 3253.364 | 95.223 | - | 167.224 | 2703.140 |
| 32 | 65536 | 1067.243 | - | 3208.659 | 26405.830 | 747.293 | - | 1233.424 | 21315.795 |
| 64 | 1024 | 114.629 | - | 519.050 | 3031.548 | 78.695 | - | 328.658 | 2177.959 |
| 64 | 2048 | 222.952 | - | 1161.497 | 7842.398 | 152.554 | - | 385.959 | 4473.775 |
| 64 | 4096 | 438.150 | - | 2077.091 | 15733.000 | 297.719 | - | 831.598 | 8892.447 |
| 64 | 8192 | 873.231 | - | 3982.621 | 23943.736 | 592.702 | - | 1434.014 | 17663.988 |

#### Symmetric eigenvalues (Jacobi): best shape against the CPU

| n | Batch | 3070 best/CPU-par | 3070 best/serial | 5070 best/CPU-par | 5070 best/serial |
|---|---|---|---|---|---|
| 4 | 1024 | 1.3x | 6.5x | 1.2x | 7.6x |
| 4 | 2048 | 2.4x | 13.2x | 1.8x | 18.8x |
| 4 | 4096 | 3.5x | 25.6x | 2.7x | 29.4x |
| 4 | 8192 | 6.6x | 51.0x | 4.4x | 54.2x |
| 4 | 65536 | 7.4x | 71.4x | 5.3x | 85.7x |
| 8 | 1024 | 1.4x | 7.1x | 0.9x | 7.3x |
| 8 | 2048 | 2.1x | 11.7x | 1.3x | 12.6x |
| 8 | 4096 | 3.0x | 23.2x | 2.2x | 24.2x |
| 8 | 8192 | 4.9x | 46.2x | 3.6x | 47.1x |
| 8 | 65536 | 3.1x | 32.0x | 4.7x | 71.5x |
| 16 | 1024 | 2.8x | 15.0x | 2.3x | 19.3x |
| 16 | 2048 | 2.6x | 15.4x | 1.8x | 19.2x |
| 16 | 4096 | 2.3x | 16.8x | 1.9x | 22.4x |
| 16 | 8192 | 3.9x | 29.4x | 3.1x | 47.9x |
| 16 | 65536 | 2.2x | 20.5x | 2.4x | 41.3x |
| 32 | 1024 | 4.0x | 22.7x | 2.0x | 30.2x |
| 32 | 2048 | 4.1x | 23.7x | 2.8x | 29.6x |
| 32 | 4096 | 3.7x | 25.5x | 2.3x | 28.2x |
| 32 | 8192 | 3.1x | 24.6x | 1.8x | 28.4x |
| 32 | 65536 | 3.0x | 24.7x | 1.7x | 28.5x |
| 64 | 1024 | 4.5x | 26.4x | 4.2x | 27.7x |
| 64 | 2048 | 5.2x | 35.2x | 2.5x | 29.3x |
| 64 | 4096 | 4.7x | 35.9x | 2.8x | 29.9x |
| 64 | 8192 | 4.6x | 27.4x | 2.4x | 29.8x |

#### Singular values (one-sided Jacobi): kernel wall per shape

| n | Batch | 3070 blk ms | 3070 thr ms | 3070 CPU-par ms | 3070 serial ms | 5070 blk ms | 5070 thr ms | 5070 CPU-par ms | 5070 serial ms |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 1024 | 0.484 | 0.284 | 0.363 | 1.225 | 0.436 | 0.237 | 0.156 | 0.798 |
| 4 | 2048 | 0.831 | 0.281 | 0.488 | 2.785 | 0.915 | 0.268 | 0.252 | 1.537 |
| 4 | 4096 | 1.660 | 0.322 | 0.747 | 4.889 | 1.638 | 0.441 | 0.396 | 3.093 |
| 4 | 8192 | 3.181 | 0.414 | 1.268 | 9.946 | 2.813 | 0.302 | 0.600 | 8.037 |
| 4 | 65536 | 25.505 | 2.613 | 7.660 | 79.856 | 22.174 | 1.287 | 3.439 | 55.685 |
| 8 | 1024 | 1.460 | 1.775 | 1.494 | 8.057 | 1.319 | 1.193 | 0.826 | 6.094 |
| 8 | 2048 | 2.802 | 1.852 | 3.622 | 20.127 | 2.641 | 1.247 | 1.234 | 11.413 |
| 8 | 4096 | 5.438 | 2.077 | 4.515 | 32.887 | 5.038 | 1.267 | 1.992 | 24.055 |
| 8 | 8192 | 10.976 | 2.464 | 7.498 | 68.278 | 10.123 | 1.409 | 3.374 | 46.795 |
| 8 | 65536 | 86.557 | 19.096 | 59.530 | 531.857 | 79.913 | 10.005 | 22.321 | 382.778 |
| 16 | 1024 | 4.726 | 12.408 | 14.275 | 72.461 | 4.427 | 8.139 | 5.857 | 42.755 |
| 16 | 2048 | 9.328 | 12.868 | 19.686 | 121.088 | 8.684 | 8.547 | 9.180 | 87.569 |
| 16 | 4096 | 18.385 | 13.459 | 31.095 | 245.489 | 17.373 | 8.868 | 14.724 | 161.409 |
| 16 | 8192 | 35.871 | 15.060 | 55.793 | 509.471 | 34.695 | 9.311 | 23.862 | 322.220 |
| 16 | 65536 | 282.562 | 167.832 | 397.171 | 3911.153 | 271.411 | 63.695 | 166.895 | 2652.303 |
| 32 | 1024 | 19.582 | - | 64.942 | 551.482 | 17.546 | - | 30.628 | 322.124 |
| 32 | 2048 | 37.260 | - | 130.764 | 1041.295 | 34.782 | - | 64.407 | 624.924 |
| 32 | 4096 | 72.285 | - | 260.454 | 2118.753 | 68.028 | - | 106.918 | 1263.087 |
| 32 | 8192 | 143.887 | - | 462.471 | 4022.909 | 135.139 | - | 155.750 | 2591.528 |
| 32 | 65536 | 1139.699 | - | 3254.142 | 31962.391 | 1077.113 | - | 1192.306 | 20684.323 |
| 64 | 1024 | 94.936 | - | 627.888 | 4162.211 | 84.652 | - | 255.002 | 2852.299 |
| 64 | 2048 | 183.646 | - | 1378.476 | 8213.834 | 165.113 | - | 610.039 | 5716.008 |
| 64 | 4096 | 363.226 | - | 2478.876 | 16751.929 | 325.720 | - | 990.749 | 11398.338 |
| 64 | 8192 | 722.890 | - | 4652.798 | 34358.128 | 642.530 | - | 1686.235 | 22817.286 |

#### Singular values (one-sided Jacobi): best shape against the CPU

| n | Batch | 3070 best/CPU-par | 3070 best/serial | 5070 best/CPU-par | 5070 best/serial |
|---|---|---|---|---|---|
| 4 | 1024 | 1.3x | 4.3x | 0.7x | 3.4x |
| 4 | 2048 | 1.7x | 9.9x | 0.9x | 5.7x |
| 4 | 4096 | 2.3x | 15.2x | 0.9x | 7.0x |
| 4 | 8192 | 3.1x | 24.0x | 2.0x | 26.6x |
| 4 | 65536 | 2.9x | 30.6x | 2.7x | 43.3x |
| 8 | 1024 | 1.0x | 5.5x | 0.7x | 5.1x |
| 8 | 2048 | 2.0x | 10.9x | 1.0x | 9.2x |
| 8 | 4096 | 2.2x | 15.8x | 1.6x | 19.0x |
| 8 | 8192 | 3.0x | 27.7x | 2.4x | 33.2x |
| 8 | 65536 | 3.1x | 27.9x | 2.2x | 38.3x |
| 16 | 1024 | 3.0x | 15.3x | 1.3x | 9.7x |
| 16 | 2048 | 2.1x | 13.0x | 1.1x | 10.2x |
| 16 | 4096 | 2.3x | 18.2x | 1.7x | 18.2x |
| 16 | 8192 | 3.7x | 33.8x | 2.6x | 34.6x |
| 16 | 65536 | 2.4x | 23.3x | 2.6x | 41.6x |
| 32 | 1024 | 3.3x | 28.2x | 1.7x | 18.4x |
| 32 | 2048 | 3.5x | 27.9x | 1.9x | 18.0x |
| 32 | 4096 | 3.6x | 29.3x | 1.6x | 18.6x |
| 32 | 8192 | 3.2x | 28.0x | 1.2x | 19.2x |
| 32 | 65536 | 2.9x | 28.0x | 1.1x | 19.2x |
| 64 | 1024 | 6.6x | 43.8x | 3.0x | 33.7x |
| 64 | 2048 | 7.5x | 44.7x | 3.7x | 34.6x |
| 64 | 4096 | 6.8x | 46.1x | 3.0x | 35.0x |
| 64 | 8192 | 6.4x | 47.5x | 2.6x | 35.5x |

#### GEMM: native f64 kernel vs the Ozaki scheme

Measured on the RTX 3070 and the RTX 5070, each GPU otherwise idle; kernel wall per call
after the same ramp, operands resident, the Ozaki workspace pinned
once per shape.

| n | Batch | 3070 native ms | 3070 Ozaki ms | 3070 native/Ozaki | 5070 native ms | 5070 Ozaki ms | 5070 native/Ozaki |
|---|---|---|---|---|---|---|---|
| 64 | 1024 | 1.723 | 3.081 | 0.56x | 1.056 | 2.126 | 0.50x |
| 64 | 8192 | 12.616 | 23.785 | 0.53x | 8.122 | 16.328 | 0.50x |
| 256 | 1 | 0.133 | 0.119 | 1.12x | 0.085 | 0.170 | 0.50x |
| 512 | 1 | 0.828 | 0.346 | 2.39x | 0.911 | 0.407 | 2.24x |
| 1024 | 1 | 6.316 | 1.624 | 3.89x | 4.123 | 1.108 | 3.72x |
| 2048 | 1 | 49.594 | 14.751 | 3.36x | 31.813 | 7.120 | 4.47x |

#### Symmetric eigenvalues: Jacobi (blk) vs tridiagonalization + bisection

Measured on the RTX 3070 and the RTX 5070, eigenvalues only. The 5070's
CPU column is omitted: the CPU in that machine was saturated by other
work during the run, so only
its GPU-to-GPU ratio is reported.

| n | Batch | 3070 Jacobi ms | 3070 bisection ms | 3070 CPU-par ms | 3070 Jacobi/bisection | 5070 Jacobi ms | 5070 bisection ms | 5070 Jacobi/bisection |
|---|---|---|---|---|---|---|---|---|
| 32 | 1024 | 17.658 | 10.143 | 77.978 | 1.74x | 12.009 | 8.472 | 1.42x |
| 32 | 8192 | 134.069 | 75.448 | 469.958 | 1.78x | 93.507 | 65.924 | 1.42x |
| 64 | 1024 | 115.381 | 28.828 | 550.605 | 4.00x | 76.411 | 19.114 | 4.00x |
| 64 | 8192 | 882.849 | 216.487 | 4303.191 | 4.08x | 591.616 | 148.709 | 3.98x |

#### Singular values: Jacobi (blk) vs bidiagonalization + bisection

Same run, singular values only, square `m = n`.

| n | Batch | 3070 Jacobi ms | 3070 bisection ms | 3070 CPU-par ms | 3070 Jacobi/bisection | 5070 Jacobi ms | 5070 bisection ms | 5070 Jacobi/bisection |
|---|---|---|---|---|---|---|---|---|
| 32 | 1024 | 19.496 | 27.960 | 79.311 | 0.70x | 17.990 | 22.969 | 0.78x |
| 32 | 8192 | 148.754 | 209.385 | 506.507 | 0.71x | 133.232 | 180.310 | 0.74x |
| 64 | 1024 | 97.521 | 92.549 | 905.330 | 1.05x | 83.814 | 60.748 | 1.38x |
| 64 | 8192 | 733.331 | 670.885 | 4577.038 | 1.09x | 634.704 | 471.169 | 1.35x |

## User opcodes (a programmable doorbell op)

`GpuPeerConfig::user_ops_cuda` contains a caller-authored CUDA device function, `flynnel_user_op(op, block, count, payload, team_rank, team_size)`, that NVRTC composes with the poller at init. `user_ops_ptx` contains the same function as PTX, which the driver links with the poller (see [User ops as PTX](#user-ops-as-ptx)). Ops at or above `OP_USER_BASE` dispatch through it by doorbell, so the GPU is a programmable peer, not a fixed-function one.

`submit_user(op, handle, args)` sends one. With a handle it rides the handle's lane (ordered with its other tasks) and the hook receives the resident block; without one it round-robins and the hook receives a null block. A peer started with neither field loads the precompiled poller and rejects user ops cleanly.

These are block-cooperative like every doorbell op; a large user op belongs on `launch_wide` instead.

### Pinning the opcode on both sides

The device source is a string, so the opcode it compares against is a
literal that no compiler checks against `OP_USER_BASE`. Binding only
the host constant does not fix that; it moves the coupling from
host-against-crate to host-against-your-own-device-source, and the two
failures are not equally visible. A host that submits an opcode the
device does not recognize fails at the device with a status naming it. A host that
submits one the device recognizes and rejects fails every call as an
ordinary error, which reads as a broken accelerator rather than a
version skew.

Pin both sides at compile time:

```rust {filename="pin_opcode.rs"}
const OP_KNN: u32 = flynnel::gpu_peer::layout::OP_USER_BASE;
const _: () = assert!(OP_KNN == 100, "OP_USER_BASE moved; update the literal in the device source");

fn main() {
    println!("OP_KNN = {OP_KNN}");
}
```

```text {filename="Output"}
OP_KNN = 100
```

Write the device hook so an opcode it does not handle returns non-zero
rather than falling through to zero. A trailing `return 0u` completes
the slot as done over a payload the hook never wrote, and the caller
reads its own arguments back as a result.

### The round trip is not symmetric

`submit_user` writes an eight-byte resident-parameter block ahead of
the args, and the hook's `payload` pointer is advanced past it. So the
args a caller submits are the hook's payload starting at zero: what
the host puts at `args[k]` the device reads at `payload[k]`.

`read_result` copies from the start of the slot payload, which is the
resident-parameter block. So the same byte comes back at `dst[k + 8]`.
A caller reading a result at the offset it wrote the argument is off
by eight, and the values it finds there are its own inputs shifted -
which looks like a kernel that computed something slightly wrong
rather than a buffer read at the wrong place.

For an op whose args are a 20-byte header of its own, then `n` four-byte inputs, then `n` four-byte outputs, the caller builds `args` of `HEADER + n * 8` bytes with `HEADER = 20`, submits it with `submit_user(OP_FIELD, None, &args)` and waits with `wait_status`. It then reads `RESIDENT_PREFIX + args.len()` bytes into `res` with `read_result`, with `RESIDENT_PREFIX = 8`, and finds the outputs at `res[RESIDENT_PREFIX + HEADER + n * 4..]`.

Size `dst` to `RESIDENT_PREFIX + args.len()` as above, not to
`args.len()`: a buffer that omits the prefix stops eight bytes short
of the end of the result. `read_result` refuses a `dst` longer than
the payload with `PayloadTooLarge`, so the slot has to be sized for
the prefix too.

## Buffers and semaphores from other APIs

`import_external_buffer` maps memory that D3D12 or Vulkan exported:
a D3D12 heap or committed resource shared through an NT handle
(`ExternalMemoryHandle::D3D12Heap`, `D3D12Resource`), or Vulkan memory
exported as an opaque Win32 handle (`OpaqueWin32`) or file descriptor
(`OpaqueFd`). `ExternalBufferDesc` names the whole object's `size` and
the buffer's `offset` and `len` in it. A Windows handle stays the
caller's, who may close it once the import returns; a descriptor is
duplicated for the import. `device_for_luid` and `device_for_uuid` give
the ordinal of the device the exporter allocated on, for
`GpuPeerConfig::device_ordinal`.

The import is a `ResidentHandle`, and it is addressed the way a pinned
span is:

- `submit_user` passes a user op the buffer's device address as its
  `block` and its length as its `count`, which is 32-bit, so a buffer a
  doorbell op addresses is at most `u32::MAX` bytes;
- `resident_ptr` gives the address to a wide kernel;
- the bulk copies write and read it, and refuse a copy longer than it;
- `submit_copy` copies a pool span into it as a built-in op on the span's
  lane, after every op submitted on that lane before it.

The slot path (`write_resident`, `fetch`, `submit_resident`) refuses an
imported handle, and so does a raw `submit` whose params would address
one. `unpin` releases the import: it is refused while a task submitted
on the buffer has not finished, and otherwise drains the wide stream,
clears the slot entries that named the buffer's address and destroys
the import. Imports have ids unique in the process, so a handle that
was released, or that belongs to another peer, is refused.

`import_external_semaphore` takes a shared D3D12 fence or a Vulkan timeline semaphore, and `signal_external` queues a signal of a value on the wide stream, after the wide launches queued there before it. A doorbell op's writes are covered once its ticket has been waited on, so the signal is sent after `wait`.

The values must rise past any the other API has already queued a signal of on the same fence. On an RTX 5070 under Windows 11, with a D3D12 queue told to signal 11 on a fence, a signal of 10 on it was refused with `CUDA_ERROR_INVALID_VALUE`, and the queue's wait lasted until the test set the fence from the CPU. The tests have the other API report its own progress on a second fence.

Run on an RTX 5070 under Windows 11 against these objects (`tests/gpu_peer_external.rs`, `tests/gpu_peer_external_d3d12.rs`, `tests/gpu_peer_external_vulkan.rs`):

- A CUDA allocation exported as an opaque Win32 handle.
- A committed D3D12 resource.
- A buffer placed in a shared D3D12 heap.
- A shared D3D12 fence.
- Vulkan host-visible memory with a timeline semaphore.

In each test the D3D12 or Vulkan objects were made before the GPU peer.

The other way round, a D3D12 device made on the peer's adapter in a process that already had a live peer returned in 10 of 10 fresh processes, in 166 to 262 ms: with a user op yielding on the poller through the call, with the poller parked, after five peers had each imported, filled and released a CUDA allocation, and after the eight tests of `tests/gpu_peer_external.rs`.

One test process, which made its device after five GPU tests with a peer live, never returned from `D3D12CreateDevice`: its thread waited in the kernel in `NtGdiDdDDIDestroyHwQueue`, under NVIDIA's D3D12 driver, and stayed in that wait after the process was ended.

The file descriptor forms compile on Linux and have not run on a device.

## Zero-synchronization prefetch

`pin_prefetch(data)` uploads a block without waiting and returns the
handle plus the upload ticket. Lane FIFO order is the dependency
order, so any task submitted on that handle afterward is ordered
after the upload with no fence, no event, no wait. The scheduler
front-loads a working set the way a CPU prefetcher front-loads a
cache line: fire and forget, correctness by construction. Reap the
upload ticket first among the lane's tickets.

## Multiple GPUs (peer groups and migration)

`PeerGroup::init(configs)` runs one peer per device under a single handle namespace, or the members are used individually; the same type does both. Each peer has its own region, calibration, and resident pool, so a group spanning a PCIe card and a coherent-link card has both calibrations.

- `pin` places on the peer with the most free blocks.
- `submit_resident` routes to the owning peer.
- `migrate(handle, to_peer)` moves a resident block between peers through the host bridge (fetch from the source, pin into the destination).

It has run on one GPU only, every group code path with ordinal 0 twice.

## One model for residence and execution

`hybrid_auto_resident(plan, peer, mirror, op, cpu_impl)` routes a
repeated step through the same per-call-site placement EWMAs the
CPU/GPU hybrid uses, over a `MirrorBuf` whose bytes are on the host,
on the device, or both. Any transfer a placement flip needs runs
inside the timed section, so the one model prices data movement and
execution together and sticky residence emerges from measurement
rather than from a residency planner. E2E:
[`examples/gpu_peer_hybrid_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_peer_hybrid_demo.rs).

A multi-step program prices whole runs instead: `ProgramSite::begin`
sets one placement for the run, `ProgramRun::step` runs each step
there (both sides on a race), and `ProgramRun::finish` records the run's
totals, transfers included, as one sample of the site's model.

## One dependent chain on one block

[`examples/gpu_peer_serial_slowdown.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_peer_serial_slowdown.rs)
runs one dependent chain, x <- x * m mod 2^(32K) by low-half
schoolbook multiplication over K `u32` words, for 1000 steps, three
ways: on the calling thread; as one doorbell user op on a single block,
whose 256 threads share each step's column sums while thread 0 propagates the carries;
and as a segmented wave of one segment per step, resumed on the device.

Both device figures come from the device's global timer around the
whole chain, so no round trip is in them, and every device result is
checked against the CPU's before its time is used.

Measured on Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070,
three runs, with 3.1 to 3.9 cores of the host busy and the GPU idle at
both ends of each. Nanoseconds per step, the median of the three runs,
and the range of the device-over-CPU ratio:

| K | CPU | one block | wave | block / CPU | wave / CPU |
|---:|---:|---:|---:|---:|---:|
| 4 | 12.0 | 359.5 | 4,371 | 27.9 - 38.7 | 339 - 470 |
| 8 | 42.0 | 516.8 | 5,422 | 12.2 - 12.4 | 126 - 135 |
| 16 | 132.8 | 806.8 | 7,877 | 4.7 - 7.1 | 45 - 62 |
| 32 | 573.1 | 1,368.1 | 16,718 | 2.4 - 2.6 | 27 - 32 |
| 64 | 2,101.4 | 2,471.7 | 49,319 | 1.16 - 1.19 | 23.5 - 24.3 |
| 128 | 8,523.1 | 4,906.4 | 180,432 | 0.56 - 0.60 | 20.1 - 21.3 |
| 256 | 34,906.2 | 10,723.0 | 655,811 | 0.30 - 0.32 | 18.7 - 19.6 |
| 512 | 156,673.8 | 25,978.2 | 2,615,513 | 0.17 - 0.18 | 16.5 - 17.9 |

Up to K = 64 the in-op step costs less than one doorbell round trip for
a user op that does nothing, 3.9 us on one block of the same host (see
"How a team takes a slot" above), and from K = 128 the single block's
step is shorter than the CPU's. A wave generation
with almost no work in it costs about 4.4 us, the K = 4 row's wave
figure.

## A convergence loop on the device

[`examples/gpu_peer_converge.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_peer_converge.rs)
solves a dense n x n system by Jacobi iteration until the largest change in a sweep is at most 1e-5, in these arms:

- On the calling thread.
- As one doorbell op per sweep, the host reading each sweep's largest change and submitting another while it is above that bound.
- As one op running the whole loop on a single block.
- As a wave of one segment per row, on a lane of one block and on a lane of four, whose next generation reads the reduced change and stops by pushing nothing.

Every operation is rounded as the host rounds it, and every device solve is checked bit for bit against the CPU's x and sweep count before its time is used.

Measured on Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070,
one run of 21 rounds, with 3.4 to 7.3 cores of the host busy and the GPU
idle at both ends. Host wall time in microseconds, medians:

| n | Sweeps | CPU | Host loop | One op | Wave, 1 block | Wave, 4 blocks |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 51 | 22.3 | 702.1 | 100.1 | 350.8 | 520.4 |
| 64 | 53 | 83.6 | 787.3 | 168.6 | 435.0 | 609.1 |
| 128 | 54 | 433.0 | 949.4 | 308.0 | 578.7 | 746.1 |
| 256 | 54 | 1,740.6 | 1,258.3 | 586.5 | 898.7 | 1,057.1 |
| 512 | 54 | 7,427.0 | 3,107.7 | 2,228.3 | 2,750.3 | 1,768.3 |
| 1024 | 54 | 30,883.9 | 10,493.0 | 9,666.3 | 11,039.3 | 3,409.9 |

In one op the loop beat the host-walked loop at every n, 7.01 times faster at n = 32 and 1.09 at n = 1024.

- The one-block wave was 2.00 times faster at n = 32, falling to 1.13 at n = 512, and 0.95 of the host loop's speed at n = 1024.
- The four-block wave was 1.19 to 1.35 times faster up to n = 256, 1.76 at n = 512 and 3.08 at n = 1024.
- The host-walked loop paid about 13.8 us a sweep at n = 32.

The shortest device solve was the loop in one op at n = 32, 100.1 us (90.5 us on the device), where the CPU took 22.3 us. The CPU was faster up to n = 64; the loop in one op was faster from n = 128 (1.41 times, then 2.97 to 3.33) and the four-block wave from n = 256 (1.65 times, 9.06 at n = 1024).

A wave generation cost 6.3 us on one block at n = 32, where the same sweep inside one op cost 1.8 us.

## Shipping a sparse block

[`examples/gpu_peer_sparse_ship.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/gpu_peer_sparse_ship.rs)
ships a block of `f32` with a given share of nonzeros to the device two ways:

- The whole block with `write_resident_bulk`.
- Its nonzeros as (index, value) pairs written to a staging span, then one op that zeroes the destination and scatters the pairs, on a lane of one block and on a lane of 16. Pairs that fit one slot also go in the slot's payload.

Each block's thread 0 reads the op's four argument words from
the slot and shares them through shared memory. The destination is
filled with `0xFF` bytes before every arm and compared with the dense
block after it.

Measured on Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070,
one run of 15 rounds, with 2.8 to 4.9 cores of the host busy and the GPU
idle at both ends. The fastest pairs arm's host wall time over the whole
block's, medians:

| Nonzeros | 64 KiB | 1 MiB | 16 MiB |
|---:|---:|---:|---:|
| 0.1% | 1.18 | 0.44 | 0.09 |
| 0.2% | 1.24 | 0.46 | 0.09 |
| 0.5% | 1.94 | 0.47 | 0.10 |
| 1% | 1.63 | 0.50 | 0.11 |
| 2% | 1.77 | 0.51 | 0.15 |
| 5% | 1.75 | 0.81 | 0.21 |
| 10% | 1.91 | 0.86 | 0.36 |
| 20% | 2.08 | 0.93 | 0.54 |
| 30% | 2.28 | 1.08 | 0.68 |
| 40% | 3.04 | 1.25 | 0.93 |
| 50% | 2.54 | 1.42 | 1.21 |

The whole block took 8.7 to 25.2 us at 64 KiB, 67 to 89 us at 1 MiB and 0.78 to 0.98 ms at 16 MiB.

- Pairs never won at 64 KiB, stopped winning between 20 and 30 percent at 1 MiB, and between 40 and 50 percent at 16 MiB.
- An op on the 16-block lane cost 34 to 51 us at 64 KiB, where the one-block lane's cost 16 to 38 us; the 16-block lane was the faster from 5 percent at 1 MiB and at every density at 16 MiB.
- Reading the pairs from the slot's payload was the fastest pairs arm only at 64 KiB and 0.1 and 0.2 percent, where the whole block was faster still, and on the one-block lane it was slower than staging them at every other density that fit.

With the host's scalar scan that builds the pairs from the
dense block added, pairs won at no size and density measured.

## Examples

- `examples/gpu_peer_demo.rs`: calibration printout, 8192 verified
  ADD1 blocks serial and through a 32-deep submission window
  (latency-hiding demonstrated by the amortized per-message cost), and
  a GPU-side reduction.
- `examples/gpu_peer_serial_slowdown.rs`: one dependent chain on one
  CPU core, one doorbell op on a single block and a one-segment-per-step
  wave, with the device result checked against the CPU's (see "One
  dependent chain on one block" above).
- `examples/gpu_peer_converge.rs`: a Jacobi solve run until it
  converges, on the CPU, one doorbell op per sweep, inside one op and as
  a wave, every device solve checked bit for bit against the CPU's (see
  "A convergence loop on the device" above).
- `examples/gpu_peer_sparse_ship.rs`: a sparse block shipped as
  index-value pairs and scattered on the device, against the whole
  block, by density (see "Shipping a sparse block" above).
- `examples/gpu_peer_tandem_demo.rs`: MIMT tandem, a CPU
  `for_each_chunk` half + GPU peer half of one buffer, split share
  set from measured per-side throughput, full-buffer verification
  every round.
- `examples/gpu_peer_resident_demo.rs`: pin-once/task-many, four
  resident 64 KB blocks, 8,000 params-only tasks with full ordered
  verification, the shipped-every-task baseline under identical
  lanes/window, and a resident GPU reduction.
- `examples/gpu_peer_user_ops_demo.rs`: a caller-authored kernel run
  as a doorbell opcode against prefetched resident data, ordered by
  the transport with zero waits.
- `examples/gpu_recipe_pins.rs`: recipe pins at sizes from 4 KiB to
  512 MiB against shipping the same bytes, every op's bytes compared with
  its host implementation's (see "Device-resident blocks" above).
- `examples/gpu_shared_pins.rs`: a conjugate-gradient loop's operands
  pinned as shared against pinned every iteration, with every handle read
  back.
- `examples/gpu_peer_group_demo.rs`: one handle namespace over N
  peers: unified placement, routing, and host-bridge migration with
  byte-exact data survival.
- `examples/gpu_wide_op_demo.rs`: a 16,384-pixel resident blur
  launched grid=1 (one SM) vs full grid (all SMs), verified against a
  CPU blur, showing the wide-launch lift.
- `examples/gpu_l2_persist_demo.rs`: L2 persistence; reserve L2, pin
  a hot set, and measure the non-monotonic lift (see the
  [Cache-Residency reference](Cache-Residency-Reference.md)).

All exit cleanly with a message when no NVIDIA device is present.
