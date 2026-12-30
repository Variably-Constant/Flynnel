---
title: Backend System
weight: 4
---

The dispatch fabric that routes work to a device. The [`flynnel::backend`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend) module defines the `Backend` taxonomy enum, the `DispatchBackend` trait, the process-wide registry, the detection probes and the CPU backend every process has, and five reference backends implement the trait for real devices. The PowerShell module reads the same probes and registry through `Get-FlynnelBackend` and `Test-FlynnelBackend`, and binds measured placement as the accelerator-operation commands; see the [PowerShell Module Reference](PowerShell-Module-Reference.md). Python binds none of this page.

## How the parts fit

```text
Backend (enum) names an entry in the registry: Backend -> Arc<dyn DispatchBackend>
                                                 ^
                                                 | register_backend
DispatchBackend (trait), implemented by:
    CpuBackend                     registered in every process
    CudaBackend                    cuda-reference
    TpuJaxBackend                  tpu-jax-reference
    WasmBackend                    wasm-reference
    WgpuBackend                    wgpu-reference
    SharedMemoryChaseLevBackend    shared-memory-worker-reference
    a consumer's own type
```

`JobPlan::pick_backend()` returns the backend registered under the plan's `backend_hint`, and the CPU backend when the plan has no hint or nothing is registered under it. Routing helpers such as [`join_hybrid`](Sched-Module-Reference.md#join_hybrid) resolve through it, so every call site uses the same path. Every backend feature is in the default build.

## `Backend`

```rust,ignore {listing="true"}
pub enum Backend {
    Cpu,
    Cuda {
        device_id: u32,
    },
    Rocm {
        device_id: u32,
    },
    Metal {
        device_id: u32,
    },
    Tpu {
        device_id: u32,
    },
    Ane,
    Wasm {
        device_id: u32,
    },
    SharedMemoryWorker {
        backend_id: u32,
    },
    Wgpu {
        device_id: u32,
    },
    Custom(u32),
}
```

It derives `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq` and `Hash`. `Custom` takes an id a consumer's ecosystem agrees on for a class the enum does not name. Two backends of one class with different ids register as separate entries, so a host with two NVIDIA GPUs registers one `CudaBackend` for each.

```rust,ignore {listing="true"}
pub fn name(&self) -> &'static str {
...
pub fn is_simt(&self) -> bool {
...
```

| Method | Returns |
|--------|---------|
| `name` | A stable lowercase tag: `"cpu"`, `"cuda"`, `"rocm"`, `"metal"`, `"tpu"`, `"ane"`, `"wasm"`, `"shared-mem"`, `"wgpu"` or `"custom"`. |
| `is_simt` | True for `Cuda`, `Rocm`, `Metal`, `Tpu` and `Wgpu`; false for `Cpu`, `Ane`, `Wasm`, `SharedMemoryWorker` and `Custom`. |

## `BackendCapabilities`

```rust,ignore {listing="true"}
pub struct BackendCapabilities {
    pub simt_width: u32,
    pub max_threads_in_flight: u32,
    pub launch_latency_ns: u32,
    pub h2d_bw_bytes_per_sec: u64,
}
...
pub fn cpu_defaults() -> Self {
```

Each backend reports one, so routing can run small jobs on the CPU and send large data-parallel ones to a device.

| Field | Meaning |
|-------|---------|
| `simt_width` | Lanes that run in lockstep within one launch: 1 for the CPU and WebAssembly backends, 32 for CUDA, 128 for the TPU backend, and the device's smallest subgroup for wgpu. |
| `max_threads_in_flight` | The most threads (CPU) or work-items (device) the backend runs at once. |
| `launch_latency_ns` | The cost of one empty dispatch in nanoseconds, as the backend states it: 100 for the CPU, 10 000 for CUDA, 100 000 for the TPU bridge, 5 000 for WebAssembly, 150 for the shared-memory backend and 0 for wgpu. These are nominals, not measurements. |
| `h2d_bw_bytes_per_sec` | Host-to-device throughput in bytes a second. Zero for a backend that copies nothing. |

`BackendCapabilities::cpu_defaults()` returns a width of 1, the host's available parallelism as `max_threads_in_flight`, a 100 ns launch and no copy.

## `DispatchBackend`

Defined in [`src/backend/mod.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/mod.rs). It is object-safe, so `Arc<dyn DispatchBackend>` works, and every method takes `&self`, so one instance is shared across threads.

```rust,ignore {listing="true"}
pub trait DispatchBackend: Send + Sync + 'static {
    fn id(&self) -> Backend;
    fn capabilities(&self) -> BackendCapabilities;
    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync));
    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>);
    fn register_kernel(
        &self,
        _name: &str,
        _source: &[u8],
    ) -> Result<KernelHandle, BackendError> {
        Err(BackendError::NotSupported)
    }
    fn dispatch_kernel(
        &self,
        _handle: KernelHandle,
        _count: u32,
        _args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        Err(BackendError::NotSupported)
    }
    fn dispatch_kernel_sync(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        self.dispatch_kernel(handle, count, args)
    }
}
```

An implementation supplies the first four; the kernel methods default to `BackendError::NotSupported`, which is what the CPU backend returns.

### `id`

Returns the [`Backend`](#backend) the instance registers under.

### `capabilities`

Returns the backend's [`BackendCapabilities`](#backendcapabilities), read once when it is constructed.

### `dispatch_parallel_for`

Runs `work(i)` for every `i` in `0..count` and returns when all have run. The closure is Rust code, so every backend runs it on the processors of the computer. The CPU and WebAssembly backends use Flynnel's pool. The CUDA, TPU and wgpu backends use threads outside the pool, at most one for each available core. The shared-memory backend runs nothing, because a closure cannot be sent to another process. Work for the device goes through [`dispatch_kernel`](#dispatch_kernel).

### `dispatch_one`

Runs one closure and returns without waiting for it. The CPU, TPU and wgpu backends run each closure on a thread of its own. A thread whose closure has ended waits 10 seconds for the next one, and a new thread starts when none is waiting. The CUDA and WebAssembly backends run their closures one after another on one thread, so a closure there must not wait for a later one. The shared-memory backend panics.

### `register_kernel`

Registers a kernel and returns the [`KernelHandle`](#kernelhandle) that `dispatch_kernel` takes. What `source` contains depends on the backend:

- CUDA: PTX text.
- TPU: Python source defining a function named `name`, which the bridge calls as `name(count, *args)`.
- WebAssembly: the bytes of a `.wasm` module that exports `name`.
- Wgpu: WGSL text or SPIR-V.
- Shared memory: nothing; the handle is a hash of `name`, so every peer computes the same one.
- CPU: refused with `BackendError::NotSupported`.

### `dispatch_kernel`

Launches a registered kernel with `count` work-items and the [`KernelArg`](#kernelarg) list, and returns once the launch is queued. Whether it has also finished depends on the backend: the CUDA backend returns with the kernel queued on its stream, and the TPU and WebAssembly backends return once the call has run.

### `dispatch_kernel_sync`

Launches a registered kernel and returns once it has finished, so its writes are visible to the host. The default forwards to `dispatch_kernel`, which is right for a backend whose launches finish before they return; the CUDA backend waits for its stream. [`dispatch_accel`](#measured-placement-accel_op) times this call.

## `KernelHandle`

```rust,ignore {listing="true"}
pub struct KernelHandle(pub u64);
```

It derives `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq` and `Hash`. A handle belongs to the backend that returned it: the same number names different kernels on two backends.

## `KernelArg`

```rust,ignore {listing="true"}
pub enum KernelArg<'a> {
    I32(i32),
    I64(i64),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    DevicePtr(usize),
    HostSlice(&'a [u8]),
    Buffer(&'a dyn DeviceArg),
}
...
pub trait DeviceArg: Send + Sync + std::fmt::Debug {
    fn as_any(&self) -> &dyn std::any::Any;
}
```

Each backend passes a variant by its own calling convention, and refuses one it does not take with `BackendError::NotSupported`.

| Variant | Meaning |
|---------|---------|
| `I32` / `I64` / `U32` / `U64` / `F32` / `F64` | A scalar, passed by value. |
| `DevicePtr(usize)` | A device address the caller obtained from the backend's runtime. |
| `HostSlice(&[u8])` | Host bytes the backend copies for the launch. The CUDA backend copies them to device memory of their own and frees it after the launch; the TPU and WebAssembly backends refuse them. |
| `Buffer(&dyn DeviceArg)` | Device memory a backend allocated, passed by reference: a CUDA `DeviceBuffer` or `MappedBuffer`, or a wgpu buffer. A backend given memory another backend allocated refuses it. |

[CUDA, TPU And WebAssembly Backends](Device-Backends-Reference.md) shows how each of these three backends passes the arguments.

## `BackendError`

```rust,ignore {listing="true"}
pub enum BackendError {
    NotSupported,
    DeviceUnavailable(Backend),
    KernelCompile(String),
    Launch(String),
    Memory(String),
}
```

It implements `Display` and `std::error::Error`.

| Variant | Displays as | Returned when |
|---------|-------------|---------------|
| `NotSupported` | `backend operation not supported` | The backend does not implement the call, as for a kernel call on the CPU backend. |
| `DeviceUnavailable(Backend)` | `backend device unavailable: <name>` | The device is offline or its runtime does not load. The reason is written to the standard error output, and `flynnel::notice::raised_during` returns it as text. |
| `KernelCompile(String)` | `kernel compile failed: <text>` | Registering a kernel failed; the text is the compiler's or driver's diagnostic. |
| `Launch(String)` | `kernel launch failed: <text>` | A launch failed at run time. |
| `Memory(String)` | `backend memory error: <text>` | An allocation or a copy failed. |

A backend that fails to construct is never registered, so a plan that names it dispatches on the CPU backend. Construction is where the error is worth handling, as with `CudaBackend::new()` on a host with no CUDA driver.

## Registry

The process-wide registry maps each [`Backend`](#backend) id to one `Arc<dyn DispatchBackend>`. Defined in [`src/backend/registry.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/registry.rs). The CPU backend is registered on first access.

### `register_backend`

```rust,ignore {listing="true"}
pub fn register_backend(b: BackendRef) {
...
```

Registers `b` under its id. A backend already registered under that id is replaced, which is how a consumer installs a more capable backend over the default.

### `backend_by_id`

```rust,ignore {listing="true"}
pub fn backend_by_id(id: &Backend) -> Option<BackendRef> {
...
```

The backend registered under exactly `id`, `device_id` included, or `None`.

### `with_backend_by_id`

```rust,ignore {listing="true"}
pub fn with_backend_by_id<R>(id: &Backend, f: impl FnOnce(&BackendRef) -> R) -> Option<R> {
...
```

Runs `f` on the backend registered under `id`, lent for the call, so the call writes none of the backend's shared reference count; `None` when nothing is registered under `id`. A lookup `f` makes, itself or through the backend it calls, takes a hazard slot of its own. A backend unregistered or replaced while `f` runs is dropped when `f` returns, unless another holder still has a reference to it. `dispatch_accel` finds its target's backend this way; a caller that retains the backend uses `backend_by_id`.

### `unregister_backend`

```rust,ignore {listing="true"}
pub fn unregister_backend(b: &BackendRef) -> bool {
...
```

Removes `b` if it is still the backend registered under its id, and returns whether it did: false when another backend has replaced it, when it was removed already, or when it is the CPU backend, which is never removed. `b` is dropped once no lookup is using it and no other holder has a reference to it.

### `backends`

```rust,ignore {listing="true"}
pub fn backends() -> Vec<BackendRef> {
...
```

Every registered backend, in no meaningful order. A registration or removal made while the snapshot is taken may be missed; every backend it returns was registered when it was read.

### `cpu_backend`

```rust,ignore {listing="true"}
pub fn cpu_backend() -> BackendRef {
...
```

The CPU backend. It cannot fail: the CPU backend is registered on first access and cannot be removed.

### `ensure_default_registered`

```rust,ignore {listing="true"}
pub fn ensure_default_registered() -> bool {
...
```

Initializes the registry and returns true once the CPU backend is present, which is always. Any registry access initializes it; this is for a program that wants the cost at a known point in its startup.

## Runtime backend migration

Defined in [`src/sched/adaptive_backend.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_backend.rs). One process-wide atomic tag names the active backend for the routing that consults it, such as `AdaptiveDispatcher::execute_indexed` and `dispatch_accel`'s target resolution. It differs from a plan's `backend_hint`, which pins one call: the tag sets the default for every call that does not pin a backend.

```rust,ignore {listing="true"}
pub fn active_backend_id() -> Backend {
...
pub fn migrate_backend(backend: Backend) {
...
pub fn resolve_active_backend() -> (BackendRef, bool) {
...
```

| Function | Effect |
|----------|--------|
| `active_backend_id` | Reads the tag with one acquire load. It is `Backend::Cpu` at process start. |
| `migrate_backend` | Stores the tag with one release store; later reads anywhere in the process see the new backend. |
| `resolve_active_backend` | Returns the backend registered under the tag with `false`, or the CPU backend with `true` when nothing is registered under it, so a caller sees the fallback rather than dispatching to the wrong target unknowingly. |

`AdaptiveDispatcher` exposes the three as `dispatcher.active_backend_id()`, `dispatcher.migrate_backend(b)` and `dispatcher.resolve_active_backend()`; Section [7] of [`examples/adaptive_dispatcher_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/adaptive_dispatcher_demo.rs) runs them end to end.

## Measured placement (`accel_op`)

Defined in [`src/backend/accel_op.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/accel_op.rs). A registered device does not run anything by being registered: a Rust closure cannot execute on a GPU or TPU. An accelerator operation declares an equivalence instead, a CPU implementation and kernels on one or more backends that compute the same result, and each dispatch runs whichever side the call site has measured as faster. Code does not cross the device boundary; an id and an argument list do, as with the shared-memory backend's `pass_registry`.

```rust,ignore {listing="true"}
pub fn register_accel_op<F>(name: &str, bytes_per_item: u32, cpu: F) -> AccelOpId
where
    F: Fn(u32, &[KernelArg<'_>]) + Send + Sync + 'static,
...
pub fn unregister_accel_op(op: AccelOpId) -> bool {
...
pub fn bind_accel_kernel(
    op: AccelOpId,
    backend: Backend,
    entry: &str,
    source: &[u8],
) -> Result<(), BackendError> {
...
pub fn bind_accel_kernel_handle(op: AccelOpId, backend: Backend, handle: KernelHandle) {
...
pub fn accel_target(plan: &JobPlan, op: AccelOpId) -> Option<(Backend, KernelHandle)> {
...
pub fn dispatch_accel(
    plan: &JobPlan,
    op: AccelOpId,
    count: u32,
    cpu_args: &[KernelArg<'_>],
    kernel_args: &[KernelArg<'_>],
) -> AccelReport {
```

Each dispatch takes three steps in order:

1. Target resolution: the plan's `backend_hint` when a kernel is bound for it and it is registered, else the active-backend tag when it is not `Cpu` and has a bound, registered kernel, else the first bound backend that is registered. With no target the CPU implementation runs.
2. Static cost gate: when the plan has an explicit per-item cost, the accelerator is skipped unless the estimated total is at least `LAUNCH_AMORTIZATION_FACTOR` (4) times the backend's `launch_latency_ns` plus the time to copy `count * bytes_per_item` at its reported bandwidth. A cost the classifier filled in does not trigger the gate.
3. Measured placement: per call site and per power-of-two size bucket, a bucket races until it has two samples a side, running the kernel and then the CPU implementation and timing both; then it runs the faster side, and races again on every 32nd call times the slower side's estimate over the faster side's, rounded up, so a re-race costs about 1/32 of the bucket's own time.

A bucket's readings are stored in the host's calibration table, so a later process starts from them; `FLYNNEL_CALIBRATION_DIR` names another folder for the table.

`cpu_args` and `kernel_args` are separate because the two sides address different memory; each side reads and writes only its own. The two implementations must compute the same result and tolerate both running for one dispatch, which a race, a re-race and a fallback after a failed launch all do, the same contract `hybrid_auto` sets. Every failure lands on the CPU implementation: no binding, an unregistered backend, or a failed launch, and `AccelReport::fallback_error` then gives the launch's error.

```rust,ignore {listing="true"}
pub struct AccelReport {
    pub placement: Placement,
    pub backend: Option<Backend>,
    pub cpu_ns: Option<u64>,
    pub backend_ns: Option<u64>,
    pub gate_blocked: bool,
    pub fell_back: bool,
    pub fallback_error: Option<String>,
}
```

Flynnel registers its batched linear algebra this way: `gpu_peer::linalg::register_linalg_accel_ops()` and `bind_linalg_kernels(&ops, Backend::Cuda { .. })` make batched GEMM, Jacobi symmetric eigendecomposition and Jacobi SVD routable operations. Their CPU side is the `linalg::cpu` reference and their kernel side is the shipped PTX (see the [GPU-Peer reference](GPU-Peer-Reference.md#batched-linear-algebra-gpu_peerlinalg)).

In [`examples/accel_route_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/accel_route_demo.rs) the gate sends a 64-item batch to the CPU, the cold bucket races, and 9 of 9 warm rounds run on the GPU on both bench hosts, for a 262 144-element Newton square root:

| Host | CPU | GPU |
|---|---|---|
| An AVX2 host with an RTX 3070 | 7.4 ms | 174 us |
| An AVX-512 host with an RTX 5070 | 2.7 ms | 87 us |

## Detection probes

[`src/backend/detect.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/detect.rs) checks whether each runtime is present on the host without linking it at build time: a probe loads the runtime's shared library through `libloading`, or looks for a device file or an environment variable. The probes that load a library or look at the file system cache their result for the process.

| Probe | Checks |
|-------|--------|
| `cuda_available() -> bool` | Whether `nvcuda.dll`, `libcuda.so.1`, `libcuda.so` or `libcuda.dylib` loads. |
| `rocm_available() -> bool` | Whether `amdhip64.dll`, `libamdhip64.so`, `libamdhip64.so.6` or `libamdhip64.so.5` loads. |
| `metal_available() -> bool` | On macOS, whether `/System/Library/Frameworks/Metal.framework` exists; false elsewhere. |
| `tpu_available() -> bool` | Whether `TPU_NAME` is set, then on Linux whether `/dev/accel0`, `/dev/apex_0` or `/dev/vfio/vfio` exists. |
| `ane_available() -> bool` | True on macOS on Apple silicon, fixed at build time. |
| `wgpu_available() -> bool` | In a build with `wgpu-reference`, whether Metal is present or `vulkan-1.dll`, `d3d12.dll`, `libvulkan.so.1`, `libvulkan.so`, `libEGL.so.1` or `libEGL.so` loads. A runtime that loads can still list no adapter. |
| `wasm_available() -> bool` | Whether the build has `wasm-reference`. |
| `shared_memory_worker_available() -> bool` | Whether the build has `shared-memory-worker-reference`. Whether a peer is attached is a separate question; attaching with `SharedMemoryChaseLevBackend::open` shows it. |
| `detect_all() -> Vec<Backend>` | `Cpu`, then `Cuda`, `Rocm`, `Metal`, `Tpu`, `Ane`, `Wgpu`, `Wasm` and `SharedMemoryWorker`, each at id 0, for every probe that is true. |

`tpu_available` reports TPU hardware. `TpuJaxBackend` constructs wherever Python has JAX installed, including a host where JAX lists only its CPU device.

Detection and registration are separate: a probe that is true registers nothing, and a fresh process has only the CPU backend registered.

{{< tabs >}}

{{< tab name="Rust" >}}

```rust {filename="detect.rs"}
use flynnel::backend::detect;
use flynnel::backends;

fn main() {
    println!("detected: {:?}", detect::detect_all());
    println!("CUDA device 0 multiprocessors: {:?}", detect::cuda_sm_count(0));
    let registered: Vec<String> = backends().iter().map(|b| format!("{:?}", b.id())).collect();
    println!("registered: {}", registered.join(", "));
}
```

{{< /tab >}}

{{< tab name="PowerShell" >}}

```powershell {filename="detect.ps1"}
Import-Module Flynnel

# A row for each kind the probes cover: what the probe found now, and
# whether a backend of that kind is registered.
Test-FlynnelBackend | Format-Table Kind, Available, Registered, Probe
Get-FlynnelCudaDevice | Format-Table DeviceId, Name, Multiprocessors
```

{{< /tab >}}

{{< /tabs >}}

## Device properties

Availability is one question; how wide the device is, is another. `cuda_sm_count` gives the second for NVIDIA hardware.

```rust,ignore {listing="true"}
pub fn cuda_sm_count(device_ordinal: usize) -> Option<u32> {
...
```

Returns the streaming-multiprocessor count of the CUDA device at `device_ordinal`; a `Some` is always at least 1. It returns `None` when the host has no loadable CUDA driver, when the ordinal names no device, when the driver refuses the query, or when the build has neither the `cuda-reference` nor the `gpu-peer` feature, so a caller on a host without a GPU gets nothing to size by instead of an error.

The read is a `cuDeviceGetAttribute` of `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`, behind `cuda_available()` so no driver symbol is called on a host that cannot load one. It makes no CUDA context, so it can run before [`GpuPeer::init`](GPU-Peer-Reference.md) and build the config that call takes. Unlike the probes it is not cached: it is one driver call, and a caller walking several ordinals wants each one read. `CudaBackend::device_info` and `DeviceInfo::of_ordinal` read the rest of a device's attributes the same way.

The launch geometry that covers the device once is this count divided across the lanes in use; see [block teams per lane](GPU-Peer-Reference.md#block-teams-per-lane) for the sizing.

## Built-in backends

### `CpuBackend`

This backend is registered in every process. `dispatch_parallel_for` runs the closure on Flynnel's pool. `dispatch_one` runs the closure on a thread outside the pool. That thread then waits 10 seconds for the next closure, and a new thread starts only when none is waiting. The kernel functions return `NotSupported`.

### `CudaBackend`, `TpuJaxBackend` and `WasmBackend`

| Backend | Cargo feature | What it runs |
|---|---|---|
| `CudaBackend` | `cuda-reference` | CUDA programs on an NVIDIA graphics card. |
| `TpuJaxBackend` | `tpu-jax-reference` | JAX functions in a Python process, on the devices that JAX finds. |
| `WasmBackend` | `wasm-reference` | WebAssembly modules on the processor. |

[CUDA, TPU And WebAssembly Backends](Device-Backends-Reference.md) lists their functions, arguments and results.

### `WgpuBackend`

`backend::wgpu::WgpuBackend` runs programs on a graphics card through the library wgpu, which uses Vulkan, Metal, Direct3D 12 or OpenGL ES. Its Cargo feature is `wgpu-reference`, and its id is `Backend::Wgpu { device_id }`. `device_id` is the position of the card in the list that `backend::wgpu::adapters()` returns. A program is WGSL text or SPIR-V.

| Function | Effect |
|---|---|
| `WgpuBackend::open(device_id)` | Opens a card. |
| `adapter_info()`, `limits()` | Return the name, the maker and the limits of the card. |
| `upload(&[T])` | Returns memory on the card with a copy of a slice of numbers. |
| `copy_out(&buffer, &mut [T])` | Copies all of a buffer to a slice of the same size. It first waits for the launches that were made before it. |
| `alloc(bytes)` | Returns memory on the card, filled with zeros. |
| `alloc_indirect(bytes)` | Does the same for memory that can also contain the size of a launch. |
| `write(&buffer, offset, &[u8])` | Copies bytes to a part of a buffer. |
| `read(&buffer, offset, &mut [u8])` | Copies a part of a buffer to a slice of bytes. It first waits, as `copy_out` does. |
| `register_kernel(name, source)` | Compiles a program and returns the handle of its entry point `name`. |
| `binding_info(handle)` | Lists the buffers that a program declares. |
| `workgroup_size(handle)` | Returns the size of a program's groups in x, y and z. |
| `dispatch_kernel(handle, count, args)` | Launches a program for `count` items and returns at once. |
| `dispatch_kernel_sync(handle, count, args)` | Does the same and waits until the program has finished. |
| `launch(handle, &launch)` | Launches a program whose buffers are given by name, and returns at once. |
| `launch_sync(handle, &launch)` | Does the same and waits until the program has finished. |
| `wait()` | Waits until all launches have finished. |
| `submit_mode()`, `set_submit_mode(mode)` | Read and set which thread passes a launch to the card. |
| `measured_submit_ns()`, `measured_hop_ns()` | Return the two times from which `open` chose that mode. |

The size of a buffer and of each copy is a multiple of 4 bytes. `T` is `f32`, `f64` or an integer type with 8 to 64 bits.

- `dispatch_kernel` takes the arguments by position. The buffers come in the order of `@group` and then `@binding`. The numbers fill the immediate data (`var<immediate>`) in order.
- `launch` takes a `Launch`. Its `bindings` give each buffer by the name of the variable or as `group:binding`: a whole buffer, a part of one, or bytes that are copied for this launch.
- The `size` of a `Launch` is a number of groups in x, y and z, a number of items, or a buffer from `alloc_indirect` that contains the number of groups.
- Every buffer is passed with its exact size, so `arrayLength` in the program returns the size you gave.

`dispatch_kernel` and `launch` return once the work is on its way. They submit on the calling thread, or pass the work to a submission thread of the backend's when the submit `open` measured costs more than a cold thread hop, and launches enter the queue in the order they were made either way. `submit_mode` and `set_submit_mode` read and override that mode, and `measured_submit_ns` and `measured_hop_ns` give the measurements it was set from. The submission thread looks for more work for 50 µs before it sleeps, and sleeps with no timeout.

On a Ryzen 9 7900X with an RTX 5070 through Vulkan, `open` measured a 16.2 µs submit against a 9.4 µs hop and used the thread. In `examples/wgpu_launch.rs` a stream of launches measured:

| Path | Caller's median per call | Launch to its end |
|---|---|---|
| Submission thread | 10.6 to 11.3 µs | 25.1 to 25.4 µs |
| Inline | 19.9 to 20.1 µs | 25.7 to 26.1 µs |

`dispatch_kernel_sync` and `launch_sync` submit on the calling thread and wait, with no timeout, for the work to finish. `launch_sync` with `timed` set also reports the nanoseconds the device spent in the pass, on a device with `TIMESTAMP_QUERY`.

Registered, it takes part in measured placement as any backend does: `bind_accel_kernel` binds a kernel to an operation, and `dispatch_accel` races it against the CPU side and uses the faster. On that host, in `examples/wgpu_launch.rs`, 65,536 words of a 16-round hash took a median of 76 µs on the RTX 5070 through Vulkan against 464 µs on one CPU thread, and placement stayed on the device. On WARP they took 24 ms, and it stayed on the CPU.

On OpenGL ES its buffers are GL buffers it makes itself, read with the driver's own `glMapBufferRange`, and a synchronous dispatch ends with `glFinish`. There wgpu's own wait can return before a compute dispatch finishes, and a read through wgpu's mapping waited about 170 ms whatever its size on a Mali-T820, against 0.1 ms through the driver's map.

### `SharedMemoryChaseLevBackend`

This backend sends work to one or more worker processes. Its Cargo feature is `shared-memory-worker-reference`. The processes share two files that are mapped into memory: a queue of jobs, and a table that shows which jobs are done.

- A job contains the number of a function, 48 bytes of arguments and the place in the table where its result goes. A place belongs to one job until its result is read. When every place is taken, `dispatch_marshal` returns an error.
- Each worker process registers its functions with `pass_registry::register` when it starts. The number of a function is calculated from its name with `hash_name`, so every process gets the same number for the same name. No code is sent from one process to another.
- `dispatch_marshal` sends a job and returns a `DispatchHandle`. `poll_handle` and `wait_handle` read its result, once for each handle.
- `dispatch_kernel` sends a job whose result is not kept. `dispatch_kernel_sync` waits until the function has ended, and returns its error if it has one.
- Several worker processes can take jobs from the same queue.
- `dispatch_one` panics, and `dispatch_parallel_for` runs nothing, because a Rust closure cannot be sent to another process.

On an AMD Ryzen 7 2700, one call took 342 to 881 ns, depending on which two processor cores the processes ran on.

[How To Use Worker Processes](How-To-Use-Worker-Processes.md) shows a worker process and a main program. [Worker Processes](Shared-Memory-Worker-Backend.md) explains how the backend works inside.

## Writing a backend

[How To Write A Backend](How-To-Write-A-Backend.md) builds a backend of its own, registers it, routes a plan to it, adds kernel support, and falls back to the CPU when the device is missing.
