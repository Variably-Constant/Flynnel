---
title: CUDA, TPU And WebAssembly Backends
weight: 5
---

This page lists the functions of `CudaBackend`, `TpuJaxBackend` and
`WasmBackend`, and how each of them passes arguments to a program. These
guides show how to use them:

- [How To Run CUDA Programs](How-To-Run-CUDA-Programs.md)
- [How To Run JAX Functions](How-To-Run-JAX-Functions.md)
- [How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md)

The [Backend System](Backend-System.md) page describes the trait
`DispatchBackend`, which all of them implement, and the backends for wgpu
and for worker processes.

## Comparison

| Property | `CudaBackend` | `TpuJaxBackend` | `WasmBackend` |
|---|---|---|---|
| Cargo feature | `cuda-reference` | `tpu-jax-reference` | `wasm-reference` |
| Needed to build | Nothing. | Nothing. | Nothing. |
| Needed to run | An NVIDIA driver. | Python with JAX. | Nothing. |
| How it is connected | It loads the library of the driver when it starts. | It starts a Python process and exchanges messages with it. | The engine, wasmtime, is part of your program. |
| Form of a program | PTX text. | Python source. | The bytes of a `.wasm` module. |
| Work items in one launch | Blocks of 256. | Set by JAX. | One call of the function. |
| Several launches at once | They wait in the queue of a stream. | One at a time. | `call_many` and `call_arrays` run on all workers. Calls of one function with `call` run one after the other. |
| Results | Copied back with `copy_out`. | Returned by `call` as arrays. | Returned by the call. Arrays in the memory of a module are copied back with `WasmInstance::read`. |

These are the names in the other languages:

| Backend | Python | PowerShell |
|---|---|---|
| `CudaBackend` | Not available. | [The commands for the GPU](PowerShell-Module-Reference.md#the-gpu-device-46-commands), and `Get-FlynnelCudaDevice`, which lists the cards. |
| `TpuJaxBackend` | `flynnel.backend.tpu_jax.TpuJaxBackend` | `New-FlynnelJaxBackend` and [the other commands for JAX](PowerShell-Module-Reference.md#jax-5-commands). |
| `WasmBackend` | `flynnel.backend.wasm.WasmBackend` | `New-FlynnelWasmBackend` and [the other commands for WebAssembly](PowerShell-Module-Reference.md#webassembly-9-commands). |

A backend whose device or runtime is missing returns
`BackendError::DeviceUnavailable` from `new()`, so the same program can
run on computers with and without the device. The reason is written to
the standard error output. A program that needs the reason as text calls
`new()` inside `flynnel::notice::raised_during`, which returns it.

All three Cargo features are on by default. A program that needs none of
these backends builds faster without them:

```toml
[dependencies]
flynnel = { version = "0.8", default-features = false, features = ["persisted-calibration"] }
```

Add `cuda-reference`, `tpu-jax-reference` or `wasm-reference` to the list
for the ones that you use. `persisted-calibration` saves the measured
times on the disk.
[How To Calibrate A Computer](How-To-Calibrate-A-Computer.md) explains
why this is useful.

## `CudaBackend`

Defined in [`src/backend/cuda.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/cuda.rs).
It uses the crate [cudarc](https://crates.io/crates/cudarc) 0.19, which
loads the driver at run time. The driver translates the PTX for the card.

`CudaBackend::new()` opens card 0. `CudaBackend::with_device(id)` opens
another one.

### Functions

| Function | Effect |
|---|---|
| `CudaBackend::device_count()` | Counts the cards without opening one. |
| `DeviceInfo::of_ordinal(id)` | Reads the properties of one card without opening it. |
| `register_ptx(name, ptx)` | Loads the PTX and returns the handle of the function `name`. An error contains the messages of the driver. |
| `register_kernel(name, source)` | Does the same with the PTX as bytes. |
| `dispatch_kernel(handle, count, args)` | Adds the program to the queue of the default stream with `count` work items, in blocks of 256, and returns at once. With fewer than 256 items, there is one block of `count`. |
| `dispatch_kernel_sync(handle, count, args)` | Does the same and waits until the default stream has finished. |
| `dispatch_kernel_on_stream(stream, handle, count, args)` | Adds the program to the queue of the stream you name. |
| `alloc_zeroed::<T>(len)` | Returns memory on the card for `len` zeros, as a `DeviceBuffer<T>`. |
| `upload(&[T])` | Returns memory on the card with a copy of a slice. |
| `copy_in(data, &mut buf)` | Copies a slice to the start of a buffer. |
| `copy_out(&buf, out)` | Copies a buffer to a slice and returns when the slice has the data. |
| `copy_out_range(&buf, offset, out)` | Copies a part of a buffer. |
| `map_host::<T>(len)` | Returns memory of the computer that the card can read and write directly, as a `MappedBuffer<T>`. |
| `device_name()` | Returns the name of the card. |
| `mem_info()` | Returns the free and the total memory in bytes. |
| `device_info()` | Returns the properties of the card as a `DeviceInfo`. |
| `context()`, `stream()`, `secondary_stream()` | Return the cudarc context, the default stream and a second stream. |
| `stream_for_slot(slot)` | Returns the default stream for an even number and the second stream for an odd one. |
| `dispatch_parallel_for(count, work)` | Runs a Rust closure on threads of the processor, because a closure cannot run on the card. |
| `dispatch_one(work)` | Runs a Rust closure on a thread that the backend started. |
| `id()` | Returns `Backend::Cuda { device_id }`. |
| `capabilities()` | Returns fixed nominal values: `simt_width` 32, `max_threads_in_flight` 100,000, `launch_latency_ns` 10,000 and `h2d_bw_bytes_per_sec` 25,000,000,000. |

`T` is `u8`, `i32`, `u32`, `i64`, `u64`, `f32` or `f64`. A
`DeviceBuffer` is freed when it is dropped. Copies and launches on the
default stream run in the order of the calls.

The `capability` in `DeviceInfo` is ten times the major version plus the
minor version. It is 86 for version 8.6 and 120 for version 12.0.

### Arguments

| `KernelArg` | What the program receives |
|---|---|
| `I32`, `I64`, `U32`, `U64`, `F32`, `F64` | The value. |
| `Buffer`, from `DeviceBuffer::arg` or `MappedBuffer::arg` | The 64-bit address of the first element. A buffer of another `CudaBackend` is refused. |
| `DevicePtr(usize)` | A 64-bit value, for memory that you allocated with cudarc. |
| `HostSlice(&[u8])` | The address of a copy of the bytes on the card. The copy is made before the launch and freed after it. |

Nothing checks that the arguments match the program.

### Two streams

A stream is a queue of the card. The programs in one stream run one after
the other. Programs in two streams can run at the same time. This program
uses the two streams in turn, with one buffer for each. The two streams
do not wait for each other, so the program waits for both before it reads
the buffers.

```rust {filename="streams.rs"}
use flynnel::KernelArg;
use flynnel::backend::cuda::CudaBackend;

/// Adds 1 to each number, as PTX.
const ADD_ONE: &str = "
.version 7.0
.target sm_70
.address_size 64

.visible .entry add_one(.param .u64 data, .param .u32 n)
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
";

const N: u32 = 1 << 20;
const LAUNCHES: usize = 8;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(e) => {
            println!("no NVIDIA graphics card: {e}");
            return Ok(());
        }
    };
    let handle = backend.register_ptx("add_one", ADD_ONE)?;
    let bufs = [backend.alloc_zeroed::<u32>(N as usize)?, backend.alloc_zeroed::<u32>(N as usize)?];
    backend.stream().synchronize().map_err(|e| format!("{e:?}"))?;
    for i in 0..LAUNCHES {
        let stream = backend.stream_for_slot(i);
        backend.dispatch_kernel_on_stream(stream, handle, N, &[bufs[i % 2].arg(), KernelArg::U32(N)])?;
    }
    backend.stream().synchronize().map_err(|e| format!("{e:?}"))?;
    backend.secondary_stream().synchronize().map_err(|e| format!("{e:?}"))?;
    let mut out = vec![0u32; N as usize];
    for buf in &bufs {
        backend.copy_out(buf, &mut out)?;
        if out.iter().any(|&v| v != (LAUNCHES / 2) as u32) {
            return Err("a buffer missed a launch".into());
        }
    }
    println!("{LAUNCHES} launches on two streams");
    Ok(())
}
```

For CUDA graphs, other launch sizes or your own memory management, write
your own backend.
[How To Write A Backend](How-To-Write-A-Backend.md) shows how.

## `TpuJaxBackend`

Defined in [`src/backend/tpu_jax.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/tpu_jax.rs).
The TPU software is a set of Python packages, so the backend runs JAX in
a Python process.

`TpuJaxBackend::new()` does these steps:

1. It writes the script `tpu_jax_bridge.py`, which is part of the crate,
   to the folder for temporary files.
2. It starts `python3` with the script. If that fails, it starts
   `python`.
3. It sends `ping`. The script replies with the version of JAX and the
   list of devices.
4. If neither command works, it removes the script, writes the reason for
   each command to the standard error output, and returns
   `BackendError::DeviceUnavailable`.

### Functions

| Function | Effect |
|---|---|
| `devices()` | Returns the devices that JAX listed. On a computer without a TPU or a graphics card, JAX lists the processor. |
| `register_kernel(name, source)` | Sends the Python source to the process, which compiles the function `name` with `jax.jit`, and returns its handle. |
| `call(handle, count, arrays)` | Calls the function with `count` and then the arrays, and returns the arrays that it returns. |
| `dispatch_kernel(handle, count, args)` | Calls the function with `count` and then the arguments, and returns when JAX has calculated the result. The result is dropped. |
| `dispatch_parallel_for(count, work)` | Runs a Rust closure on threads of the processor. |
| `dispatch_one(work)` | Runs a Rust closure on another thread. |
| `id()` | Returns `Backend::Tpu { device_id }`. The number has no effect on the device that JAX uses. |
| `capabilities()` | Returns fixed nominal values: `simt_width` 128, `max_threads_in_flight` 200,000, `launch_latency_ns` 100,000 and `h2d_bw_bytes_per_sec` 25,000,000,000. |

`count` is a fixed value for `jax.jit`, so the function can use it as the
length of an array. JAX compiles the function again for each different
`count`.

When several threads call the backend at the same time, their calls run
one after the other.

What the function prints with `print` is written to the standard error
output of your program.

### Arrays

`call` takes and returns values of the type `JaxArray`. The numbers are
stored row by row.

| Function | Effect |
|---|---|
| `JaxArray::from_slice(&[T])` | Makes an array with one dimension. |
| `JaxArray::with_shape(&[T], &shape)` | Makes an array of the given shape. The shape must have room for exactly these numbers. |
| `JaxArray::from_number(T)` | Makes an array without dimensions, which JAX treats as one number. |
| `JaxArray::from_bytes(dtype, &shape, bytes)` | Makes an array from the bytes of its numbers, little-endian. `dtype` is the name of their type in JAX. Use it for a type that Rust does not have, such as `bfloat16`. |
| `to_vec::<T>()` | Returns the numbers. `T` must be the type that the array has. |
| `shape()` | Returns the length of each dimension. |
| `dtype()` | Returns the type of the numbers by its name in JAX, such as `float32`. |
| `as_bytes()` | Returns the bytes of the numbers, little-endian. Use it for a type that Rust does not have, such as `bfloat16`. |

`T` is `f32`, `f64`, `bool` or an integer type with 8 to 64 bits. JAX
uses 32-bit numbers unless you change its setting, so an array of 64-bit
numbers is refused. To use 64-bit numbers, put this line at the start of
the Python source:

```text
jax.config.update("jax_enable_x64", True)
```

A function that returns an array or a number gives a list with one array.
One that returns a tuple or a list gives one array for each item, and one
that returns `None` gives an empty list.

### Arguments of `dispatch_kernel`

| `KernelArg` | Sent as JSON |
|---|---|
| `I32(v)` | `{"i32": v}` |
| `I64(v)` | `{"i64": v}` |
| `U32(v)` | `{"u32": v}` |
| `U64(v)` | `{"u64": v}` |
| `F32(v)` | `{"f32": v}` |
| `F64(v)` | `{"f64": v}` |
| `DevicePtr(p)` | `{"device_ptr": p}` |
| `HostSlice(_)`, `Buffer(_)` | Refused with `BackendError::NotSupported`. |

### Messages

Each message is one line of JSON. Each request has one reply, in the same
order. The bytes of the arrays of a `call` follow its line directly, and
the bytes of the results follow the line of the reply:

```text
->  {"op":"ping"}
<-  {"ok":true,"devices":["..."],"jax_version":"..."}

->  {"op":"register","name":"my_kernel","source":"def my_kernel(c, *a): return jnp.sum(jnp.arange(c)) + a[0]"}
<-  {"ok":true,"handle":1}

->  {"op":"dispatch","handle":1,"count":4096,"args":[{"i32":7}]}
<-  {"ok":true}

->  {"op":"call","handle":1,"count":4096,"arrays":[{"dtype":"float32","shape":[1],"bytes":4}],"bytes":4}
    4 bytes
<-  {"ok":true,"arrays":[{"dtype":"float32","shape":[],"bytes":4}],"bytes":4}
    4 bytes

->  {"op":"shutdown"}
<-  {"ok":true,"goodbye":true}
```

## `WasmBackend`

Defined in [`src/backend/wasm.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/wasm.rs).
It uses the crate [wasmtime](https://crates.io/crates/wasmtime) 51.
`WasmBackend::new()` fails only if the operating system cannot start a
thread.

### Functions

| Function | Effect |
|---|---|
| `register_kernel(name, source)` | Compiles the bytes of a `.wasm` module and returns the handle of its exported function `name`. The module can have no imports. |
| `call::<R>(handle, args)` | Checks the arguments, calls the function once and returns its result as an `R`. |
| `call_many::<_, R>(plan, handle, count, args)` | Calls the function `count` times on the workers and returns the results as a `Vec<R>`, in the order of the calls. The closure `args` returns the arguments of a call from its number, which starts at 0. |
| `call_arrays(plan, handle, arrays)` | Calls the function once for each position of the arrays, on the workers, and returns the results as one `WasmArray`. |
| `signature(handle)` | Returns the types of the parameters and of the results, as a `WasmSignature`. |
| `instance(handle)` | Returns a copy of the module with a memory of its own, as a `WasmInstance`. The module is not compiled again. |
| `dispatch_kernel(handle, count, args)` | Checks the arguments and calls the function once. `count` is not used. The result is dropped. |
| `dispatch_parallel_for(count, work)` | Runs a Rust closure on the pool. The closure is not WebAssembly. |
| `dispatch_one(work)` | Runs a Rust closure on a thread that the backend started. |
| `id()` | Returns `Backend::Wasm { device_id }`. |
| `capabilities()` | Returns fixed nominal values: `simt_width` 1, `launch_latency_ns` 5,000 and `h2d_bw_bytes_per_sec` 0. `max_threads_in_flight` is the number of processors. |

Only one thread at a time can use a `WasmInstance`. It has these
functions:

| Function | Effect |
|---|---|
| `call::<R>(name, args)` | Calls the exported function `name` and returns its result as an `R`. It can call every exported function of the module. |
| `signature(name)` | Returns the types of the parameters and of the results of the function `name`. |
| `write(position, &[T])` | Copies numbers into the memory of the module, from the byte `position` on. |
| `read(position, &mut [T])` | Fills a slice with numbers from the memory of the module, from the byte `position` on. |
| `memory_bytes()` | Returns the size of the memory, or 0 for a module that has none. |

`T` is `f32`, `f64` or an integer type with 8 to 64 bits. The module must
export its memory under the name `memory`, which the Rust and C compilers
do. A copy that goes past the end of the memory returns
`BackendError::Memory`.

### Many calls

`call_many` and `call_arrays` follow these rules:

- Each worker that takes part uses its own copy of the module, and the
  copies are new each time. The function must therefore not use what an
  earlier call left in the memory of the module.
- A time that the plan states for an item is the time of one call.
- If calls fail, the result is the error of the first of them, in the
  order of the calls. Its text contains the number of the call.
- If the plan is [in the background](How-To-Run-Work-In-The-Background.md)
  and stops before all calls have run, the result is a
  `BackendError::Launch` with the text `BACKGROUND_STOPPED`.

`call_arrays` takes one `WasmArray` for each parameter of the function.
All arrays have the same length, but an array with one number gives this
number to every call. The function must return exactly one number.

| Function | Effect |
|---|---|
| `WasmArray::from_numbers(ty, &[T])` | Converts numbers to the type `ty`, which is `WasmType::I32`, `I64`, `F32` or `F64`. An integer type refuses a number that is too large or has a fraction, and the error names the number. A floating-point type rounds to the nearest number that it has. |
| `len()`, `is_empty()` | Return how many numbers there are, and whether there are none. |

`WasmArray` is an enum with the variants `I32`, `I64`, `F32` and `F64`.
Each contains a `Vec` of its type, so a `match` gives you the results.

### Results

`R` is the Rust type that the call returns. A call for another type than
the function returns is refused, and the function does not run.

| `R` | What the function returns |
|---|---|
| `()` | Nothing. |
| `i32`, `u32` | One `i32`. A `u32` has the same bits. |
| `usize` | One `i32`, which is a position in the memory of the module. |
| `bool` | One `i32`. 0 is `false`, and every other number is `true`. |
| `i64`, `u64` | One `i64`. A `u64` has the same bits. |
| `f32` | One `f32`. |
| `f64` | One `f64`. |
| `Vec<WasmValue>` | Any number of values. `WasmValue` is `I32`, `I64`, `F32` or `F64`. |

### Arguments

| `KernelArg` | What the function receives |
|---|---|
| `I32(v)`, `I64(v)`, `F32(v)`, `F64(v)` | The value. |
| `U32(v)`, `U64(v)` | An `i32` or `i64` with the same bits, because WebAssembly has no unsigned types. |
| `DevicePtr(v)` | An `i32`, which the function can use as a position in its memory. Nothing checks it. |
| `HostSlice(_)`, `Buffer(_)` | Refused with `BackendError::NotSupported`. |

### Errors

This program calls a function that adds two integers. The first call
returns the sum. The others show the errors.

```rust {filename="wasm_errors.rs"}
use flynnel::backend::wasm::WasmBackend;
use flynnel::{BackendError, DispatchBackend, KernelArg};

/// (module
///   (func (export "add") (param i32 i32) (result i32)
///     local.get 0 local.get 1 i32.add))
const ADD_WASM: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01,
    0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, 0x0a, 0x09,
    0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
];

/// What a call returned, as the program prints it.
fn outcome(result: Result<i32, BackendError>) -> String {
    match result {
        Ok(sum) => format!("returned {sum}"),
        Err(e) => format!("refused: {e}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = WasmBackend::new()?;
    let add = backend.register_kernel("add", ADD_WASM)?;
    let (three, four) = (KernelArg::I32(3), KernelArg::I32(4));
    println!("two i32s: {}", outcome(backend.call(add, &[three, four])));
    println!("one i32: {}", outcome(backend.call(add, &[three])));
    println!("an i32 and an f32: {}", outcome(backend.call(add, &[three, KernelArg::F32(4.0)])));
    println!("a slice of bytes: {}", outcome(backend.call(add, &[KernelArg::HostSlice(&[4]), three])));
    if let Err(e) = backend.call::<f64>(add, &[three, four]) {
        println!("the sum as an f64: refused: {e}");
    }
    match backend.register_kernel("sub", ADD_WASM) {
        Ok(other) => println!("a function the module lacks: registered as {other:?}"),
        Err(e) => println!("a function the module lacks: refused: {e}"),
    }
    Ok(())
}
```

```text {filename="Output"}
two i32s: returned 7
one i32: refused: kernel launch failed: wasm kernel arg count mismatch: function expects 2 params, caller provided 1
an i32 and an f32: refused: kernel launch failed: wasm kernel call failed: argument type mismatch: argument 1 is F32, parameter 1 is I32
a slice of bytes: refused: backend operation not supported
the sum as an f64: refused: kernel launch failed: the wasm function returns i32, not f64
a function the module lacks: refused: kernel compile failed: wasm export `sub` not found in module
```

A function that divides by zero or uses memory that it does not have also
returns an error. Usually the processor finds these two errors. Windows
can protect a program with hardware shadow stacks, as it does with
PowerShell 7.7, and it would end such a program when the processor finds
one of them. In a protected program, the compiled function therefore
checks every division and every use of its memory.

These checks take time. On a computer with an AMD Ryzen 9 7900X and
Windows 11, a function that does not use its memory took 1.01 to 1.03
times as long with them. A function that changes 1,024 `f64` numbers in
its memory took 1.32 to 1.34 times as long.
