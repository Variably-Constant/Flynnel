---
title: How To Use The Shared-Memory Worker Backend
weight: 6
---

This page sends work from one process, the originator, to another, a worker, through two memory-mapped files on the same host: a Chase-Lev work-stealing deque the originator pushes onto and workers steal from, and a latch arena where each worker publishes its reply. Per call, the measured cost is 342 to 881 ns on a Ryzen 7 2700, depending on the coherence tier the originator and the worker are on. [Shared-Memory Worker Backend](../explanation/Shared-Memory-Worker-Backend.md) describes the architecture, the protocol and the cost model.

The backend is in the crate's default features. The originator and every worker must be built from the same crate version, because they share the files' byte layout, and must run on the same host, whose page cache maps both files onto the same physical pages in every process.

```toml
[dependencies]
flynnel = "0.7"
```

The two programs below are binaries of one package that depends on `flynnel`. Start the worker, and while it waits, the originator, from one folder:

```sh
cargo run --release --bin worker & cargo run --release --bin originator; wait
```

## The handler protocol

Each call sends a handler id and up to 48 bytes of arguments. The worker looks the id up in its own registry of handlers, runs the handler on the argument bytes, and publishes the bytes it returns. `hash_name` turns a handler's name into its id, so the processes agree on ids by agreeing on names. The bytes' layout is yours: here an add job is two `u32` operands, little-endian.

## The worker

The worker opens the two files the originator made, registers every handler the originator will call, and then drains the deque: `drain_one` steals a slot, runs its handler and publishes the reply in one call, and returns `None` when the deque is empty. This worker stops after ten jobs; a long-running one stops on a signal or a sentinel job.

```rust {filename="src/bin/worker.rs" alongside="true"}
use std::time::{Duration, Instant};

use flynnel::backend::shared_mem::{SharedMemoryChaseLevBackend, hash_name, register};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The originator makes the files; wait up to ten seconds for them.
    let deadline = Instant::now() + Duration::from_secs(10);
    let backend = loop {
        match SharedMemoryChaseLevBackend::open(0, "deque.bin", "latches.bin") {
            Ok(backend) => break backend,
            Err(_not_made_yet) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(e.into()),
        }
    };

    register(hash_name("demo.add"), |args| {
        let a = u32::from_le_bytes(args[0..4].try_into().expect("four bytes for the first operand"));
        let b = u32::from_le_bytes(args[4..8].try_into().expect("four bytes for the second operand"));
        Ok(a.wrapping_add(b).to_le_bytes().to_vec())
    });

    let mut done = 0;
    let deadline = Instant::now() + Duration::from_secs(30);
    while done < 10 {
        match backend.drain_one()? {
            Some(()) => done += 1,
            None if Instant::now() < deadline => std::hint::spin_loop(),
            None => return Err("the originator sent fewer than ten jobs".into()),
        }
    }
    println!("worker: ran {done} jobs");
    Ok(())
}
```

```text {filename="Output"}
worker: ran 10 jobs
```

## The originator

The originator creates the two files, which makes it the deque's owner, sends ten add jobs with `dispatch_marshal`, and waits for each reply with `wait_handle`. `wait_handle` spins on the reply's latch for the number of checks it is given, then yields between checks until the reply is there. `poll_handle` is the form that does not wait, for a caller with many calls in flight. A deque capacity is how many calls can be in flight before the originator must wait or drain jobs itself, and a latch capacity is how many replies the arena has room for before it wraps; both round up to a power of two.

```rust {filename="src/bin/originator.rs"}
use flynnel::backend::shared_mem::{SharedMemoryChaseLevBackend, hash_name};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = SharedMemoryChaseLevBackend::create(0, "deque.bin", "latches.bin", 64, 128)?;
    let add = hash_name("demo.add");

    let mut calls = Vec::new();
    for i in 0..10u32 {
        let mut args = [0u8; 8];
        args[..4].copy_from_slice(&i.to_le_bytes());
        args[4..].copy_from_slice(&100u32.to_le_bytes());
        calls.push(backend.dispatch_marshal(add, &args)?);
    }

    let mut total = 0u32;
    for call in calls {
        // The outer error is the backend's; the inner one is the
        // worker's diagnostic, such as an id it has no handler for.
        let reply = backend.wait_handle(call, 1024)??;
        total += u32::from_le_bytes(reply[..4].try_into()?);
    }
    println!("originator: the ten sums add to {total}");
    Ok(())
}
```

```text {filename="Output"}
originator: the ten sums add to 1045
```

The backend also implements the `DispatchBackend` trait, so `register_kernel` and `dispatch_kernel` dispatch to the same workers through the trait the scheduler routes by; see [Backend System](../reference/Backend-System.md).

## What can go wrong

- **An id with no handler.** A worker that steals a slot whose id it has no handler for publishes `PassError::UnknownClosureId(id)` in the reply's latch, and the originator's `wait_handle` returns it as the inner error. Nothing waits forever, and the error names the id.
- **Arguments that do not fit.** A slot has room for 48 bytes of arguments. A larger payload needs another transport.
- **A full deque.** The deque has a fixed capacity, and a call made when it is full fails with `BackendError::Launch("chase-lev push failed: Full")`. The originator can wait, back off, or run jobs itself with the owner's pop.
- **A worker that dies.** The originator's `wait_handle` waits forever on a reply nobody publishes. The deque's header has an `epoch` field the owner advances in `close_owner()`, which workers and originators can check to build a watchdog.

## A larger example

[`examples/chase_lev_mmf_steal.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/chase_lev_mmf_steal.rs) starts the worker itself, as a child process of the same binary, sends 100 add jobs and checks that every result comes back exact:

```sh
cargo run --release --example chase_lev_mmf_steal
```

## See also

- [Shared-Memory Worker Backend](../explanation/Shared-Memory-Worker-Backend.md): the architecture, the per-tier latency matrix and the protocol.
- [Backend System](../reference/Backend-System.md): the `DispatchBackend` trait the backend implements.
