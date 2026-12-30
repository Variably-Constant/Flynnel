---
title: How To Use Worker Processes
weight: 16
aliases:
  - /docs/how-to/How-To-Use-The-Shared-Memory-Worker-Backend/
---

Flynnel's workers are threads inside your program. If code on one of them
crashes, the whole program ends. This guide shows how to send work to a
separate process on the same computer instead. We call it a worker
process. The guide is for Rust.

Use a worker process in these cases:

- The work calls code that can crash or that uses more and more memory. A
  crash ends only the worker process.
- The work needs a library that cannot be loaded into your program.

In all other cases, use the ordinary functions, because they are faster.
A call to a worker process took 342 to 881 nanoseconds on a computer with
an AMD Ryzen 7 2700. Running two closures with `flat::join` took 17
nanoseconds on the same computer.

## How it works

1. The main program makes two files. One is a list of calls. The other has
   a place for the result of each call. Both processes open the files as
   shared memory, so both can see every change at once.
2. The main program adds a call to the list. A call is the name of a
   function and up to 48 bytes of arguments.
3. The worker process takes the call, runs the function, and writes the
   result to its place. A result can have up to 56 bytes.
4. The main program reads the result.

You cannot send a Rust closure to another process. The worker process
registers its functions under names, and the main program uses these
names. Both processes must use the same version of Flynnel.

## Write the worker process

This worker process has one function, which adds two numbers. It stops
after ten calls. A real one runs until your program tells it to stop.

```rust {filename="src/bin/worker_process.rs" alongside="true"}
use std::time::{Duration, Instant};

use flynnel::backend::shared_mem::{SharedMemoryChaseLevBackend, hash_name, register};

/// Reads the number that starts at byte `at`.
fn number(args: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(args[at..at + 4].try_into().expect("four bytes"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Waits up to ten seconds until the main program has made the files.
    let deadline = Instant::now() + Duration::from_secs(10);
    let calls = loop {
        match SharedMemoryChaseLevBackend::open(0, "calls.bin", "results.bin") {
            Ok(calls) => break calls,
            Err(_not_there_yet) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.into()),
        }
    };

    register(hash_name("add"), |args| {
        let sum = number(args, 0) + number(args, 4);
        Ok(sum.to_le_bytes().to_vec())
    });

    let mut done = 0;
    let deadline = Instant::now() + Duration::from_secs(30);
    while done < 10 {
        // Runs the next call, if there is one.
        if calls.drain_one()?.is_some() {
            done += 1;
        } else if Instant::now() > deadline {
            return Err("the main program made fewer than ten calls".into());
        } else {
            std::thread::yield_now();
        }
    }
    println!("the worker process ran {done} calls");
    Ok(())
}
```

```text {filename="Output"}
the worker process ran 10 calls
```

## Write the main program

The main program makes the files, adds ten calls to the list, and waits
for the results. It waits no longer than ten seconds for each result. If
the worker process has crashed, the result never comes.

```rust {filename="src/bin/main_program.rs"}
use std::error::Error;
use std::time::{Duration, Instant};

use flynnel::backend::shared_mem::{SharedMemoryChaseLevBackend, hash_name};

fn main() -> Result<(), Box<dyn Error>> {
    // Room for 64 waiting calls and 128 results.
    let calls = SharedMemoryChaseLevBackend::create(0, "calls.bin", "results.bin", 64, 128)?;

    let mut waiting = Vec::new();
    for i in 0..10u32 {
        let mut args = Vec::new();
        args.extend(i.to_le_bytes());
        args.extend(100u32.to_le_bytes());
        waiting.push(calls.dispatch_marshal(hash_name("add"), &args)?);
    }

    let mut total = 0;
    for call in waiting {
        let deadline = Instant::now() + Duration::from_secs(10);
        let result = loop {
            if let Some(result) = calls.poll_handle(call)? {
                break result?;
            }
            if Instant::now() > deadline {
                return Err("the worker process did not finish the call".into());
            }
            std::thread::yield_now();
        };
        total += u32::from_le_bytes(result[..4].try_into()?);
    }
    println!("the ten sums add up to {total}");
    Ok(())
}
```

```text {filename="Output"}
the ten sums add up to 1045
```

Start both programs from the same folder:

```sh
cargo run --release --bin worker_process & cargo run --release --bin main_program; wait
```

## Errors

| What happened | What you see | What to do |
|---|---|---|
| The worker process has no function with this name. | The result is an error that contains the number of the name. | Register the function before the first `drain_one`. |
| The arguments are longer than 48 bytes. | `dispatch_marshal` returns an error. | Put the data in a shared file, and send its position. |
| The function returned more than 56 bytes. | The result is an error with both numbers of bytes. | Write the data to a shared file, and return its position. |
| The list of calls is full. | `dispatch_marshal` returns an error with the word `Full`. | Wait for some results first, or make the list larger. |
| Every result place belongs to a call whose result was not read. | `dispatch_marshal` returns an error with the words `every reply cell is taken`. | Read the results that are ready, or give `create` a larger number of results. |
| The worker process ended before it wrote the result. | `poll_handle` returns `None` every time. | Stop after a time limit, as the program above does. |

## More worker processes

Any number of worker processes can open the same two files. Each call is
run by one of them.

[Worker Processes](Shared-Memory-Worker-Backend.md) explains how the two
files work and how the times were measured. The example
[`chase_lev_mmf_steal.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/chase_lev_mmf_steal.rs)
starts its worker process itself.
