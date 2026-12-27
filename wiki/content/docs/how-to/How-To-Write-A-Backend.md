---
title: How To Write A Backend
weight: 24
---

A backend is the part of Flynnel that sends work to one kind of device.
Flynnel has backends for the processor, for graphics cards, for JAX, for
WebAssembly and for worker processes. This guide shows how to write one
for a device that Flynnel does not know. It is for Rust.

Write your own backend in these cases:

- You have a device that no built-in backend can use, such as an FPGA
  card or a special chip for machine learning.
- You need a function of your device that the built-in backend does not
  offer.

## Write the four required functions

A backend is a type that implements the trait `DispatchBackend`. Four of
its functions are required:

| Function | What it does |
|---|---|
| `id` | Returns the name of the backend, as a value of the enum `Backend`. |
| `capabilities` | Returns the properties of the device, such as how long a launch takes. |
| `dispatch_parallel_for` | Calls a closure once for each number from 0 to `count`. |
| `dispatch_one` | Calls a closure once. |

For a device that Flynnel does not know, use `Backend::Custom` with a
number that you choose. This example uses the bytes of the text "fpga".
It has no real device and runs the closures on the calling thread.

```rust {filename="src/bin/backend.rs"}
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use flynnel::{Backend, BackendCapabilities, DispatchBackend, JobPlan, register_backend};

const FPGA: Backend = Backend::Custom(0x6670_6761);

struct FpgaBackend;

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        FPGA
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
    register_backend(Arc::new(FpgaBackend));

    // A plan with this name uses the new backend.
    let plan = JobPlan::new(0, 1024).with_backend(FPGA);
    let backend = plan.pick_backend();
    println!("the plan uses the new backend: {}", backend.id() == FPGA);

    let sum = AtomicU64::new(0);
    backend.dispatch_parallel_for(1024, &|i| {
        sum.fetch_add(u64::from(i), Ordering::Relaxed);
    });
    println!("sum: {}", sum.load(Ordering::Relaxed));
}
```

```text {filename="Output"}
the plan uses the new backend: true
sum: 523776
```

`register_backend` adds the backend to a list that the whole program
uses. If you register a second backend with the same name, it replaces
the first one. If you have two devices of the same kind, give each one
its own number.

## Run programs on the device

Most devices run their own programs, not Rust closures. Two more
functions are for this:

- `register_kernel` takes the text or the bytes of a program and returns
  a handle for it. Your backend compiles or loads the program here.
- `dispatch_kernel` starts the program with this handle.

This backend knows one program. The program counts how many items it was
started with.

```rust {filename="src/bin/kernels.rs"}
use std::sync::atomic::{AtomicU64, Ordering};

use flynnel::{Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle};

const COUNT_PROGRAM: KernelHandle = KernelHandle(1);

struct FpgaBackend {
    counted: AtomicU64,
}

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        Backend::Custom(0x6670_6761)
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
        // A real backend compiles `_source` here.
        match name {
            "count" => Ok(COUNT_PROGRAM),
            other => Err(BackendError::KernelCompile(format!("no program named {other}"))),
        }
    }

    fn dispatch_kernel(&self, handle: KernelHandle, count: u32, _args: &[KernelArg<'_>]) -> Result<(), BackendError> {
        if handle != COUNT_PROGRAM {
            return Err(BackendError::Launch(format!("no program has the handle {}", handle.0)));
        }
        self.counted.fetch_add(u64::from(count), Ordering::Relaxed);
        Ok(())
    }
}

fn main() -> Result<(), BackendError> {
    let backend = FpgaBackend { counted: AtomicU64::new(0) };
    let program = backend.register_kernel("count", b"")?;
    backend.dispatch_kernel(program, 3, &[])?;
    println!("items: {}", backend.counted.load(Ordering::Relaxed));
    if let Err(error) = backend.register_kernel("missing", b"") {
        println!("{error}");
    }
    Ok(())
}
```

```text {filename="Output"}
items: 3
kernel compile failed: no program named missing
```

`dispatch_kernel` may return before the program has finished.
`dispatch_kernel_sync` returns when the program has finished. If you do
not write `dispatch_kernel_sync`, it calls `dispatch_kernel`. This is
correct only when your `dispatch_kernel` waits for the program.

The trait has no functions for the memory of the device. Add them to your
own type.

## Handle a missing device

Give your backend a function `new` that returns an error when the device
is not there. Register the backend only when `new` succeeds. A plan with
the name of a backend that is not registered uses the processor, so the
rest of your program works on both kinds of computer.

```rust {filename="src/bin/missing_device.rs"}
use std::sync::Arc;

use flynnel::{Backend, BackendCapabilities, BackendError, DispatchBackend, JobPlan, register_backend};

const FPGA: Backend = Backend::Custom(0x6670_6762);

struct FpgaBackend;

impl FpgaBackend {
    fn new() -> Result<Self, BackendError> {
        // A real backend looks for the device here.
        Err(BackendError::DeviceUnavailable(FPGA))
    }
}

impl DispatchBackend for FpgaBackend {
    fn id(&self) -> Backend {
        FPGA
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
        Err(error) => println!("not registered: {error}"),
    }
    let plan = JobPlan::new(0, 1024).with_backend(FPGA);
    println!("the plan uses: {:?}", plan.pick_backend().id());
}
```

```text {filename="Output"}
not registered: backend device unavailable: custom
the plan uses: Cpu
```

## Test the backend

Test each function without the device first. Write a second type with the
same functions that only counts its calls, register it, and check the
counts. The example
[`backend_dispatch_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/backend_dispatch_demo.rs)
does this for every function of the trait.

## The built-in backends as examples

| Backend | File | What it shows |
|---|---|---|
| `CpuBackend` | [`cpu.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cpu.rs) | The simplest backend. |
| `CudaBackend` | [`cuda.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cuda.rs) | How to load the library of a driver when the program starts. |
| `TpuJaxBackend` | [`tpu_jax.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/tpu_jax.rs) | How to exchange messages with a Python process. |
| `WasmBackend` | [`wasm.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wasm.rs) | How to use an engine that is a Rust crate. |
| `WgpuBackend` | [`wgpu.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wgpu.rs) | How to use Vulkan, Metal, Direct3D 12 and OpenGL ES. |

The [Backend System](Backend-System.md) page describes the trait, the
list of backends and the errors in detail.
