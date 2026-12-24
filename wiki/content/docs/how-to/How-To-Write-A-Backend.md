---
title: How To Write A Backend
weight: 1
---

A walkthrough for implementing your own [`DispatchBackend`](../reference/Backend-System.md) and registering it with Flynnel's registry. The programs on this page are binaries of one package that depends on `flynnel`, each in its `src/bin` folder, run by name with `cargo run --release --bin <name>`.

## When to write a backend

Write a backend when you have an accelerator that none of the built-in backends drives, or when a built-in one does not expose enough of your runtime. Examples:

- An FPGA card with its own DMA and kernel-launch API.
- A custom AI ASIC with a vendor SDK.
- A ROCm dispatcher: Flynnel detects ROCm but ships no backend for it.
- A Metal dispatcher, the same.

## The smallest backend

A `DispatchBackend` needs four methods: `id`, `capabilities`, `dispatch_parallel_for` and `dispatch_one`. The kernel methods default to `BackendError::NotSupported`. `Backend::Custom` takes an id your ecosystem agrees on for a class Flynnel does not name; this one is the ASCII bytes of "fpga". Once registered, a plan that names the id with `with_backend` dispatches on it.

```rust {filename="src/bin/backend.rs"}
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use flynnel::{Backend, BackendCapabilities, DispatchBackend, JobPlan, register_backend};

const FPGA_ID: u32 = 0x6670_6761;

struct FpgaBackend;

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        Backend::Custom(FPGA_ID)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::cpu_defaults()
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        // A device runs the body on its own work items; this stand-in
        // runs it on the calling thread.
        for i in 0..count {
            work(i);
        }
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        work();
    }
}

fn main() {
    register_backend(Arc::new(FpgaBackend));
    let plan = JobPlan::new(8, 1024).with_backend(Backend::Custom(FPGA_ID));
    let backend = plan.pick_backend();
    println!("routed to the custom backend: {}", backend.id() == Backend::Custom(FPGA_ID));

    let total = AtomicU64::new(0);
    backend.dispatch_parallel_for(1024, &|i| {
        total.fetch_add(u64::from(i), Ordering::Relaxed);
    });
    println!("sum: {}", total.load(Ordering::Relaxed));
}
```

```text {filename="Output"}
routed to the custom backend: true
sum: 523776
```

Registering a second backend with the same `Backend` id replaces the first, which is how a backend is swapped while the process runs. Backends of one class on different devices register separately, each with its own id.

## Adding kernel support

`register_kernel` turns a kernel's source into an opaque `KernelHandle`, and `dispatch_kernel` launches a handle on a number of work items with its arguments. The source is bytes your runtime reads however it needs: PTX text, SPIR-V, WGSL, a serialized descriptor. This stand-in knows one kernel by name and counts the work items it launches.

```rust {filename="src/bin/kernels.rs"}
use std::sync::atomic::{AtomicU64, Ordering};

use flynnel::{Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle};

const FPGA_ID: u32 = 0x6670_6761;
const COUNT_KERNEL: u64 = 1;

struct FpgaBackend {
    launched: AtomicU64,
}

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        Backend::Custom(FPGA_ID)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::cpu_defaults()
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        for i in 0..count {
            work(i);
        }
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        work();
    }

    fn register_kernel(&self, name: &str, _source: &[u8]) -> Result<KernelHandle, BackendError> {
        // A real backend compiles `source` here.
        match name {
            "count" => Ok(KernelHandle(COUNT_KERNEL)),
            other => Err(BackendError::KernelCompile(format!("no kernel named {other}"))),
        }
    }

    fn dispatch_kernel(&self, handle: KernelHandle, count: u32, _args: &[KernelArg<'_>]) -> Result<(), BackendError> {
        if handle.0 != COUNT_KERNEL {
            return Err(BackendError::Launch(format!("no kernel has handle {}", handle.0)));
        }
        self.launched.fetch_add(u64::from(count), Ordering::Relaxed);
        Ok(())
    }
}

fn main() -> Result<(), BackendError> {
    let backend = FpgaBackend { launched: AtomicU64::new(0) };
    let handle = backend.register_kernel("count", b"")?;
    backend.dispatch_kernel(handle, 3, &[])?;
    println!("work items launched: {}", backend.launched.load(Ordering::Relaxed));
    println!("an unknown kernel is refused: {}", backend.register_kernel("missing", b"").is_err());
    Ok(())
}
```

```text {filename="Output"}
work items launched: 3
an unknown kernel is refused: true
```

`dispatch_kernel` returns once the launch is queued. `dispatch_kernel_sync` returns once it has completed; its default calls `dispatch_kernel`, which is right for a backend that runs synchronously, and a backend with an asynchronous queue overrides it to wait.

## When the device is missing

A constructor that can find no driver or device returns an error, and the caller registers the backend only when it succeeds. A plan that names a backend id nobody registered dispatches on the CPU backend, so code that routes work needs no branch of its own.

```rust {filename="src/bin/fallback.rs"}
use std::sync::Arc;

use flynnel::{Backend, BackendCapabilities, BackendError, DispatchBackend, JobPlan, register_backend};

const FPGA_ID: u32 = 0x6670_6762;

struct FpgaBackend;

impl FpgaBackend {
    fn new() -> Result<Self, BackendError> {
        // This host has no card.
        Err(BackendError::DeviceUnavailable(Backend::Custom(FPGA_ID)))
    }
}

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        Backend::Custom(FPGA_ID)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::cpu_defaults()
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        for i in 0..count {
            work(i);
        }
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        work();
    }
}

fn main() {
    match FpgaBackend::new() {
        Ok(backend) => register_backend(Arc::new(backend)),
        Err(e) => println!("not registered, no device: {}", matches!(e, BackendError::DeviceUnavailable(_))),
    }
    let plan = JobPlan::new(8, 1024).with_backend(Backend::Custom(FPGA_ID));
    println!("the plan dispatches on: {:?}", plan.pick_backend().id());
}
```

```text {filename="Output"}
not registered, no device: true
the plan dispatches on: Cpu
```

The built-in backends follow the same contract: [the CUDA, TPU and Wasm backends](Reference-Backends-CUDA-And-TPU.md) and [the shared-memory worker backend](How-To-Use-The-Shared-Memory-Worker-Backend.md).

## What the trait does not require

- **No async.** The methods are synchronous for the caller. A backend whose runtime is asynchronous waits on its own completion inside the method.
- **No kernel ABI.** `register_kernel`'s source is bytes your runtime reads as it needs.
- **No allocation API.** Device memory, freeing it and copies between host and device are methods of your own backend type. The trait sees a device pointer only as the opaque `DevicePtr` a kernel argument carries.
- **No completion barrier on `dispatch_kernel`.** It means the launch was queued; `dispatch_kernel_sync` and your own type's methods wait for completion.

## Testing your backend

A stand-in backend that counts its calls, as the programs above do, is the test scaffold: register it, route work to it, and check the counts. [`examples/backend_dispatch_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/backend_dispatch_demo.rs) does the same with every trait method.

## Where the built-in backends are

| Backend | File |
|---|---|
| `CpuBackend` | [`src/backend/cpu.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cpu.rs) |
| `CudaBackend` | [`src/backend/cuda.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cuda.rs) |
| `TpuJaxBackend` | [`src/backend/tpu_jax.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/tpu_jax.rs) |
| `WasmBackend` | [`src/backend/wasm.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wasm.rs) |
| `WgpuBackend` | [`src/backend/wgpu.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wgpu.rs) |

The CPU backend is the simplest. The CUDA backend loads the driver at run time, with no SDK at build time. The TPU backend talks to a Python and JAX subprocess over JSON. The Wasm backend runs modules in a wasmtime sandbox. The wgpu backend drives Vulkan, Metal, Direct3D 12 and OpenGL ES devices.
