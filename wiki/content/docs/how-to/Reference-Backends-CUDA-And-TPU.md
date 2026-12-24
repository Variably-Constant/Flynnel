---
title: "Reference Backends: CUDA, TPU, and WASM"
weight: 2
---

Flynnel ships three reference `DispatchBackend` implementations on this page (`CudaBackend`, `TpuJaxBackend`, `WasmBackend`) and two elsewhere: `SharedMemoryChaseLevBackend`, on [How To Use The Shared-Memory Worker Backend](How-To-Use-The-Shared-Memory-Worker-Backend.md), and `WgpuBackend`, in the [Backend System](../reference/Backend-System.md) reference. Each is behind a Cargo feature, and the default build turns every one on.

None of them needs an SDK to build. The CUDA backend loads the driver library when it is constructed, the TPU backend starts a Python process, and the WebAssembly engine is Rust compiled into the crate. A backend whose runtime the host lacks fails to construct with `BackendError::DeviceUnavailable`, so one binary runs on a host with every runtime or with none, and each program on this page exits cleanly on either. The programs whose output depends on the host print what they find and show no fixed output.

Python binds none of these backends. PowerShell binds the CUDA device query, which has a tab below.

A build that turns the defaults off names the backends it wants, and the scheduler's persisted calibration with them, since it is a default too:

```toml
flynnel = { version = "0.7", default-features = false, features = ["persisted-calibration", "cuda-reference", "wasm-reference"] }
```

## `CudaBackend`

Defined in [`src/backend/cuda.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cuda.rs), under the `cuda-reference` feature. The feature pulls in [cudarc](https://crates.io/crates/cudarc) 0.19 with its `fallback-dynamic-loading`, `driver`, `nvrtc` and `cuda-13010` features: the first loads the driver library at run time, so the build needs no CUDA toolkit, and the last selects cudarc's bindings for the CUDA 13.1 driver API. A kernel loads from PTX text through the driver's own JIT and nothing in the backend calls NVRTC, so a host needs an NVIDIA driver and no other CUDA software.

`CudaBackend::new()` opens device 0 and `CudaBackend::with_device(id)` opens another. Either returns `BackendError::DeviceUnavailable` when the driver does not load or the device does not open.

### Reading the devices

`CudaBackend::device_count` counts the devices without making a context, and returns `DeviceUnavailable` when the driver does not load, which is a different result from a driver that counts none. `DeviceInfo::of_ordinal` reads one device's attributes the same way.

{{< tabs >}}

{{< tab name="Rust" >}}

```rust {filename="devices.rs"}
use flynnel::backend::cuda::{CudaBackend, DeviceInfo};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let count = match CudaBackend::device_count() {
        Ok(count) => count,
        Err(e) => {
            println!("the CUDA driver did not load: {e}");
            return Ok(());
        }
    };
    println!("the driver counts {count} CUDA devices");
    for id in 0..count {
        let info = DeviceInfo::of_ordinal(id)?;
        println!(
            "device {id}: {}, capability {}, {} multiprocessors, {} MiB",
            info.name,
            info.capability,
            info.multiprocessors,
            info.memory_bytes >> 20
        );
    }
    Ok(())
}
```

{{< /tab >}}

{{< tab name="PowerShell" >}}

```powershell {filename="devices.ps1"}
Import-Module Flynnel

# Test-FlynnelBackend runs the driver probe now. Get-FlynnelCudaDevice
# writes a row for each device the driver counts, read without a context.
if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'the CUDA driver did not load'
    return
}
$devices = @(Get-FlynnelCudaDevice)
"the driver counts $($devices.Count) CUDA devices"
foreach ($device in $devices) {
    "device $($device.DeviceId): $($device.Name), capability $($device.Capability), $($device.Multiprocessors) multiprocessors, $($device.MemoryBytes -shr 20) MiB"
}
```

{{< /tab >}}

{{< /tabs >}}

Capability is the major version times ten plus the minor: 86 for 8.6, 120 for 12.0.

### Running a kernel

A `DeviceBuffer<T>` is device memory made by `alloc_zeroed` or `upload`, passed to a kernel by its `arg()`, read back by `copy_out` or `copy_out_range`, and freed when dropped. `T` is `u8`, `i32`, `u32`, `i64`, `u64`, `f32` or `f64`. Copies and launches on the default stream run in the order they were called, and `copy_out` returns once the host slice has the data, so the copy below sees what the kernel wrote with no other wait.

The kernel is PTX for `sm_70` at PTX ISA 7.0, which the driver's JIT builds for that architecture and every later one. A launch goes out in blocks of 256 work-items, so the 1000 elements here take four blocks, and the kernel's bounds check leaves the last 24 threads idle.

```rust {filename="kernel.rs"}
use flynnel::backend::cuda::CudaBackend;
use flynnel::{DispatchBackend, KernelArg};

/// One thread an element: `data[i] += 1` for every `i` below `n`.
const ADD_ONE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry add_one(
    .param .u64 data,
    .param .u32 n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [data];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];
    add.u32 %r7, %r6, 1;
    st.global.u32 [%rd4], %r7;
DONE:
    ret;
}
"#;

const N: u32 = 1000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(e) => {
            println!("no CUDA device: {e}");
            return Ok(());
        }
    };
    let handle = backend.register_ptx("add_one", ADD_ONE)?;
    let data: Vec<u32> = (0..N).collect();
    let buf = backend.upload(&data)?;
    backend.dispatch_kernel(handle, N, &[buf.arg(), KernelArg::U32(N)])?;
    let mut out = vec![0u32; N as usize];
    backend.copy_out(&buf, &mut out)?;
    if out.iter().zip(&data).any(|(after, before)| *after != before + 1) {
        return Err("an element is not its input plus one".into());
    }
    println!("{N} elements, each one more than before, on {}", backend.device_name()?);
    Ok(())
}
```

### Two streams

`dispatch_kernel` queues on the default stream. `dispatch_kernel_on_stream` queues on a stream the caller names, and `stream_for_slot` returns the default stream for an even slot and `secondary_stream` for an odd one, so a loop alternates between two streams that run concurrently on the device. Each iteration here uses the buffer at `iter & 1`. Work on the second stream is ordered against the default stream only by waiting, so the program waits for the allocations before the loop and for both streams before it reads.

```rust {filename="streams.rs"}
use flynnel::backend::cuda::CudaBackend;
use flynnel::KernelArg;

/// One thread an element: `data[i] += 1` for every `i` below `n`.
const ADD_ONE: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry add_one(
    .param .u64 data,
    .param .u32 n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [data];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];
    add.u32 %r7, %r6, 1;
    st.global.u32 [%rd4], %r7;
DONE:
    ret;
}
"#;

const N: u32 = 1 << 20;
const ITERATIONS: usize = 8;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(e) => {
            println!("no CUDA device: {e}");
            return Ok(());
        }
    };
    let handle = backend.register_ptx("add_one", ADD_ONE)?;
    let bufs = [backend.alloc_zeroed::<u32>(N as usize)?, backend.alloc_zeroed::<u32>(N as usize)?];
    backend.stream().synchronize().map_err(|e| format!("{e:?}"))?;
    for iter in 0..ITERATIONS {
        let stream = backend.stream_for_slot(iter);
        backend.dispatch_kernel_on_stream(stream, handle, N, &[bufs[iter & 1].arg(), KernelArg::U32(N)])?;
    }
    backend.stream().synchronize().map_err(|e| format!("{e:?}"))?;
    backend.secondary_stream().synchronize().map_err(|e| format!("{e:?}"))?;
    let each = (ITERATIONS / 2) as u32;
    let mut out = vec![0u32; N as usize];
    for buf in &bufs {
        backend.copy_out(buf, &mut out)?;
        if out.iter().any(|&v| v != each) {
            return Err("a buffer missed a launch".into());
        }
    }
    println!("{ITERATIONS} launches on two streams, {each} on each buffer");
    Ok(())
}
```

### Methods

| Method | Effect |
|--------|--------|
| `id()` | Returns `Backend::Cuda { device_id }`. |
| `capabilities()` | Reports `simt_width = 32` (an NVIDIA warp), `max_threads_in_flight = 100_000`, `launch_latency_ns = 10_000` and `h2d_bw_bytes_per_sec = 25_000_000_000` (PCIe 4.0 x16 nominal). These are fixed nominals, not measurements. |
| `dispatch_parallel_for(count, work)` | Runs the Rust closure on host threads, at most one for each available core. A closure cannot compile to PTX; GPU work goes through `dispatch_kernel`. |
| `dispatch_one(work)` | Sends the closure to a worker thread the backend starts when it is constructed. |
| `register_kernel(name, source)` | Reads `source` as PTX text and calls `register_ptx`. |
| `register_ptx(name, ptx)` | Loads the PTX through the driver's JIT and returns the `KernelHandle` of the function `name`. A refusal is `BackendError::KernelCompile` with the driver's error and the JIT's logs. |
| `dispatch_kernel(handle, count, args)` | Queues the kernel on the default stream with `count` work-items, in blocks of 256 (one block of `count` when `count` is under 256), and returns once it is queued. |
| `dispatch_kernel_sync(handle, count, args)` | Queues the kernel as `dispatch_kernel` does and waits for the default stream, so the kernel's writes are visible when it returns. |
| `dispatch_kernel_on_stream(stream, handle, count, args)` | Queues the kernel on the stream the caller names. |
| `alloc_zeroed::<T>(len)` / `upload(&[T])` | Returns device memory of `len` zeros, or a copy of a host slice, as a `DeviceBuffer<T>`. |
| `copy_in(data, &mut buf)` | Copies a host slice into the start of a buffer. |
| `copy_out(&buf, out)` / `copy_out_range(&buf, offset, out)` | Copies a buffer, or a run of it, into a host slice and returns once the slice has the data. |
| `map_host::<T>(len)` | Returns page-locked host memory the device reads and writes directly, as a `MappedBuffer<T>`. |
| `device_name()` / `mem_info()` / `device_info()` | Return the device's name, its free and total memory in bytes, and its attributes as a `DeviceInfo`. |
| `CudaBackend::device_count()` | Counts the devices the driver enumerates, without making a context. |
| `context()` / `stream()` / `secondary_stream()` | Return the cudarc context, the default stream, and a second stream that runs concurrently with it. |
| `stream_for_slot(slot)` | Returns `stream()` for an even `slot` and `secondary_stream()` for an odd one. |

### `KernelArg` on CUDA

| Variant | Passed as |
|---------|-----------|
| `I32` / `I64` / `U32` / `U64` / `F32` / `F64` | The value. |
| `Buffer`, from `DeviceBuffer::arg` or `MappedBuffer::arg` | A 64-bit pointer to the buffer's first element. A buffer another `CudaBackend` allocated is refused. |
| `DevicePtr(usize)` | A 64-bit value, for device memory the caller allocated through cudarc. |
| `HostSlice(&[u8])` | A pointer to a device copy of the bytes, made on the launch's stream before the launch and freed after it. |

The argument count and types are a contract with the kernel's author, which the launch cannot check. A consumer that needs CUDA graphs, its own launch geometry or its own allocator ships its own `DispatchBackend`; [How To Write A Backend](How-To-Write-A-Backend.md) shows one.

## `TpuJaxBackend`

Defined in [`src/backend/tpu_jax.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/tpu_jax.rs), under the `tpu-jax-reference` feature, which pulls in `serde` and `serde_json` for the wire protocol. The host needs Python with JAX installed when the backend is constructed.

There is no TPU driver library for Rust to load the way the CUDA backend loads the CUDA driver: the XLA and TPU runtimes are Python packages. `TpuJaxBackend` runs JAX in a child process and exchanges one line of JSON per request with it over the child's standard input and output. Construction:

1. Writes the bridge script, `tpu_jax_bridge.py`, which is compiled into the crate, to the temp directory.
2. Starts `python3` with the script, and `python` when that one fails the handshake. Windows ships a `python3` alias that starts and exits, so a process starting proves nothing; the handshake is the test.
3. Sends `ping`. The bridge replies with JAX's version and devices once `import jax` succeeds and `jax.devices()` lists one or more.
4. Returns `BackendError::DeviceUnavailable` when any step fails, and removes the script.

JAX lists its CPU device on a host with no TPU, so the backend constructs on any host with JAX installed and runs kernels on JAX's default device. `devices()` returns the devices JAX listed, which tells a TPU host from the rest.

### Running a kernel

`register_kernel` takes Python source that defines a function under the kernel's name. The bridge runs the source with `jax` and `jnp` in scope and compiles the function with `jax.jit`. A dispatch calls it with the dispatch's count first, as a Python integer, then the arguments in order, and returns once JAX has computed the result. The count is a static argument to `jax.jit`, so a kernel can size arrays by it, and each distinct count compiles once. The bridge discards the result: a kernel's output stays with JAX, and the response reports only that the call succeeded.

Registered with the registry, the backend is what a plan that names `Backend::Tpu { device_id: 0 }` dispatches on.

```rust {filename="tpu.rs"}
use std::sync::Arc;

use flynnel::backend::tpu_jax::TpuJaxBackend;
use flynnel::{Backend, DispatchBackend, JobPlan, KernelArg, register_backend};

/// Called with the dispatch's count first, then the arguments in order.
const SCALED_SUM: &str = "
def scaled_sum(count, alpha):
    return jnp.sum(jnp.arange(count) * alpha)
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = match TpuJaxBackend::new() {
        Ok(backend) => backend,
        Err(e) => {
            println!("no Python with JAX: {e}");
            return Ok(());
        }
    };
    println!("JAX lists {} devices", backend.devices().len());
    let handle = backend.register_kernel("scaled_sum", SCALED_SUM.as_bytes())?;
    register_backend(Arc::new(backend));

    let plan = JobPlan::new(8, 4096).with_backend(Backend::Tpu { device_id: 0 });
    let backend = plan.pick_backend();
    backend.dispatch_kernel(handle, 4096, &[KernelArg::F32(2.5)])?;
    println!("dispatched on {:?}", backend.id());
    Ok(())
}
```

### Methods

| Method | Effect |
|--------|--------|
| `id()` | Returns `Backend::Tpu { device_id }`. The id is a tag only; JAX places work on its own devices. |
| `capabilities()` | Reports `simt_width = 128` (a TPU MXU lane), `max_threads_in_flight = 200_000`, `launch_latency_ns = 100_000` and `h2d_bw_bytes_per_sec = 25_000_000_000`. These are fixed nominals, not measurements. |
| `dispatch_parallel_for(count, work)` | Runs the Rust closure on host threads, as the CUDA backend does. |
| `dispatch_one(work)` | Runs the closure on a new OS thread. |
| `register_kernel(name, source)` | Sends the Python source to the bridge, which compiles the function `name` with `jax.jit`, and returns its handle. |
| `dispatch_kernel(handle, count, args)` | Sends the call to the bridge and returns once JAX has computed the result. |
| `devices()` | Returns the devices JAX listed in the handshake, as JAX prints them. |

The bridge serves one request at a time. A caller that finds the pipe free makes its own exchange; one that finds it in use queues its request for the thread serving the pipe and waits for its own response, so two callers never interleave lines.

### `KernelArg` on the bridge

| Variant | Sent as JSON |
|---------|--------------|
| `I32(v)` | `{"i32": v}` |
| `I64(v)` | `{"i64": v}` |
| `U32(v)` | `{"u32": v}` |
| `U64(v)` | `{"u64": v}` |
| `F32(v)` | `{"f32": v}` |
| `F64(v)` | `{"f64": v}` |
| `DevicePtr(p)` | `{"device_ptr": p}`, as a `u64`. |
| `HostSlice(_)` / `Buffer(_)` | Refused with `BackendError::NotSupported`. |

### Wire protocol

One JSON object per line, one response for each request, in order:

```text
->  {"op":"ping"}
<-  {"ok":true,"devices":["..."],"jax_version":"..."}

->  {"op":"register","name":"my_kernel","source":"def my_kernel(c, *a): return jnp.sum(jnp.arange(c)) + a[0]"}
<-  {"ok":true,"handle":1}

->  {"op":"dispatch","handle":1,"count":4096,"args":[{"i32":7}]}
<-  {"ok":true}

->  {"op":"shutdown"}
<-  {"ok":true,"goodbye":true}
```

## `WasmBackend`

Defined in [`src/backend/wasm.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wasm.rs), under the `wasm-reference` feature, which pulls in [wasmtime](https://crates.io/crates/wasmtime) 51 with its `cranelift` and `runtime` features and no defaults. wasmtime is a Rust crate, so the WebAssembly compiler and sandbox are inside the binary and the host needs no engine installed. `WasmBackend::new()` fails only when the OS refuses to start its worker thread.

`register_kernel` compiles the `.wasm` bytes with Cranelift, instantiates the module with no imports in a store of the kernel's own, and finds the export by name. `dispatch_kernel` checks the arguments' count and types against the export's signature and calls it; `count` is ignored, since a WebAssembly function runs as one scalar call. The reference backend drops what the export returns and exposes no linear memory, so it shows the dispatch path rather than producing a result the host can read. A consumer that needs one ships a backend that reads the export's results or memory.

```rust {filename="wasm.rs"}
use flynnel::backend::wasm::WasmBackend;
use flynnel::{BackendError, DispatchBackend, KernelArg};

/// (module
///   (func (export "add") (param i32 i32) (result i32)
///     local.get 0 local.get 1 i32.add))
const ADD_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00,
    0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00,
    0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
];

/// One dispatch's result, as the program prints it.
fn outcome(result: Result<(), BackendError>) -> String {
    match result {
        Ok(()) => "ran".to_string(),
        Err(e) => format!("refused: {e}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = WasmBackend::new()?;
    let handle = backend.register_kernel("add", ADD_WASM)?;
    let three = KernelArg::I32(3);
    println!("two i32s: {}", outcome(backend.dispatch_kernel(handle, 1, &[three, KernelArg::I32(4)])));
    println!("one i32: {}", outcome(backend.dispatch_kernel(handle, 1, &[three])));
    println!("an i32 and an f32: {}", outcome(backend.dispatch_kernel(handle, 1, &[three, KernelArg::F32(4.0)])));
    println!("a host slice: {}", outcome(backend.dispatch_kernel(handle, 1, &[KernelArg::HostSlice(&[4]), three])));
    match backend.register_kernel("sub", ADD_WASM) {
        Ok(other) => println!("an export the module lacks: registered as {other:?}"),
        Err(e) => println!("an export the module lacks: refused: {e}"),
    }
    Ok(())
}
```

```text {filename="Output"}
two i32s: ran
one i32: refused: kernel launch failed: wasm kernel arg count mismatch: function expects 2 params, caller provided 1
an i32 and an f32: refused: kernel launch failed: wasm kernel call failed: argument type mismatch: argument 1 is F32, parameter 1 is I32
a host slice: refused: backend operation not supported
an export the module lacks: refused: kernel compile failed: wasm export `sub` not found in module
```

A longer program, which registers the backend and routes a plan to it, is [`examples/wasm_dispatch_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/wasm_dispatch_demo.rs).

### Methods

| Method | Effect |
|--------|--------|
| `id()` | Returns `Backend::Wasm { device_id }`. The id has no hardware meaning; it tells several registered engines apart. |
| `capabilities()` | Reports `simt_width = 1`, `max_threads_in_flight` as the host's available parallelism, `launch_latency_ns = 5_000` and `h2d_bw_bytes_per_sec = 0`. The latency is a fixed nominal, not a measurement. |
| `dispatch_parallel_for(count, work)` | Runs the Rust closure through Flynnel's pool with `for_each_chunk`. The closure is native code, not WebAssembly. |
| `dispatch_one(work)` | Sends the closure to a worker thread the backend starts when it is constructed. |
| `register_kernel(name, source)` | Compiles `source` as a `.wasm` module and returns the handle of its export `name`. |
| `dispatch_kernel(handle, count, args)` | Calls the export with `args` and ignores `count`. Two dispatches of one kernel share its store and take turns; dispatches of different kernels do not wait on each other. |

### `KernelArg` on WebAssembly

| Variant | Passed as |
|---------|-----------|
| `I32(v)` / `I64(v)` / `F32(v)` / `F64(v)` | The matching WebAssembly scalar. |
| `U32(v)` / `U64(v)` | An `i32` or `i64` with the same bits. WebAssembly has no unsigned types; an instruction treats a value as signed or unsigned. |
| `DevicePtr(v)` | An `i32`, as an offset into the instance's linear memory. The backend does not check it. |
| `HostSlice(_)` / `Buffer(_)` | Refused with `BackendError::NotSupported`. |

### When WebAssembly fits

Use it for sandboxed, portable kernels: user-supplied transforms, plugins loaded at run time, or kernels that also run in a browser or under WASI. Compiling a module is paid once, at `register_kernel`; a dispatch is a call into the sandbox. It is not a throughput backend: each call runs one scalar function on one thread.

## Side-by-side comparison

| Aspect | `CudaBackend` | `TpuJaxBackend` | `WasmBackend` |
|--------|---------------|-----------------|---------------|
| Runtime access | The driver library, loaded at run time by cudarc. | A Python child process, over line-oriented JSON. | wasmtime in the process, compiling with Cranelift. |
| Build-time SDK | None. | None. | None. |
| Run-time requirement | An NVIDIA driver. | Python with JAX. | None. |
| Kernel source | PTX text. | Python source. | `.wasm` module bytes. |
| Launch geometry | Blocks of 256 work-items. | Set by JAX. | One scalar call. |
| Reported launch latency | 10 us. | 100 us. | 5 us. |
| Concurrency | Launches queue on the device's streams. | One request at a time through the bridge. | Dispatches of one kernel take turns; different kernels run at once. |
| Memory | `DeviceBuffer`, `MappedBuffer`, or a `DevicePtr` from cudarc. | Stays with JAX; a `DevicePtr` is passed through as an integer. | The instance's linear memory, by `i32` offset. |
| Results | Read back with `copy_out`. | Discarded by the bridge. | Discarded by the backend. |

CUDA suits a consumer with PTX kernels and data in device memory; the TPU backend suits JAX-native compute that accepts a bridge round trip per launch; WebAssembly suits sandboxed or portable plugins. For dispatch to other processes, see [How To Use The Shared-Memory Worker Backend](How-To-Use-The-Shared-Memory-Worker-Backend.md).

All of them are reference implementations. A consumer with richer needs (CUDA graphs, JAX `pmap` across a device mesh, WASI with host functions) ships its own `DispatchBackend` and registers it beside them.
