# Changelog

All notable changes to `flynnel`, by version. Numbers are
measurements from `benches/` and `tests/` on the two bench hosts, an
RTX 3070 with a Ryzen 7 2700 (16 threads) and an RTX 5070 with a
Ryzen 9 7900X (24 threads); the wiki has the full tables.

## 0.9.0

This version fixes errors in how threads share data. Some of them could
make a program wait without end or give a wrong result. A few types and
functions changed for this, and the section Changed names them.

### Fixed

- **Two threads can no longer use one receiver of an MPSC ring at the same time.** `MpscConsumer` is made for one thread at a time, but the compiler accepted a program that shared it between two threads. Both threads could then take the same item. The compiler now rejects such a program. The same is true for both handles of the SPSC ring and for `Worker`, the owner's half of the Chase-Lev deque. The compiled code of a push or a pop is the same.

- **A call from outside the pool always returns.** `cooperative_join_n` could wait without end when its work finished in the moment in which the calling thread went to sleep. `join` could do the same while more than 32 threads outside the pool called it.

- **A pipeline ends when one of its stages panics.** `pipeline::run` and `par_map_serial_reduce` waited without end after a panic in some stages.

- **A queue with sleeping receivers wakes every receiver.** A receiver of a `NotifyHub` that registered during `shutdown` could sleep without end. A receiver above the number given to `NotifyHub::new` was never woken. It now looks for items every 10 ms.

- **`VerifyChain::finalize` always returns.** On ARM processors it could miss the end of the last block. It also waited without end when the hasher had panicked, or when two clones of a chain called it at the same time. After a panic of the hasher, `finalize` now panics too, because a block is missing from the result.

- **Every handler and every binding that a thread adds is kept.** When two threads called `pass_registry::register`, or bound kernels to one operation, at the same time, one of the two could be lost.

- **A call to a worker process never gets the result of another call.** When more calls waited than the file of results had places, a new call used the place of an older one. Each place now belongs to one call until its result is read.

- **`dispatch_kernel_sync` of the shared-memory backends waits.** It returned before the worker process had run the function.

- **`NumaAlloc::alloc_bytes` returns zeroed memory on every system.** On macOS, FreeBSD and Linux on ARM the memory had random contents.

- **A thief of a deque reads only finished data on ARM processors.** The order of two memory accesses in the worker deque and in the Chase-Lev deque was too weak. On x86-64 processors the error could not appear.

- **The hazard pointers of `sched::hazard` free nothing that is still read.** Two threads that cleaned up at the same time could free a value while a third thread read it.

- **PowerShell: a command returns when a thread cannot start.** A command that waited for a thread of the module waited without end when the system refused to start it.

### Changed

- **The files of the shared-memory backends have separate handles for the two sides.** `MmfChaseLevDeque::open` returns a `MmfChaseLevStealer`, and `MmfKhlDeque::open` returns a `MmfKhlStealer`. Only the process that made the file can add items. `stealer()` returns such a handle in the same process.

- **`MmfLatchArena::alloc` returns a `Result`.** The error `LatchError::NoFreeCell` means that every place belongs to a call whose result was not read. `LatchError` has the new values `NoFreeCell`, `ReplyTaken`, `BadState` and `FailedWithoutReply`, and no longer has `NotResetable`. `PushError` has the new value `NoReplyCell`.

- **`DispatchHandle` has no public fields.** `latch_offset()` returns the position of the result. A handle reads its result once.

- **The functions of `sched::hazard` that read a protected pointer are `unsafe`.** These are `protect`, `protect_any`, `protect_local`, `with_local` and `release_reader`. Their documentation lists what the caller has to ensure.

- **The number of handlers in `pass_registry` has no limit.** Before, `register` panicked after 256 handlers.

- **Calls to a worker process take less time.** These are the times of a call, its execution and the reading of its result, all on one thread of an AMD Ryzen 9 7900X:

  | Backend | 0.8.0 | Now |
  |---|---|---|
  | `SharedMemoryChaseLevBackend`, one call | 103 ns | 86 ns |
  | `SharedMemoryLohBackend`, one call | 122 ns | 96 ns |
  | `SharedMemoryUrdBackend`, three calls | 283 ns | 246 ns |
  | `SharedMemoryKhpdBackend`, three calls | 278 ns | 241 ns |

- **Finding a registered backend takes less time.** On an AMD Ryzen 9 7900X, `with_backend_by_id` took 8.6 ns and now takes 4.6 ns.

## 0.8.0

### Added

- **A WebAssembly function returns its results, and all workers can call it.**
  - `WasmBackend::call` calls one function of a module and returns its value as the type that you name.
  - `WasmBackend::call_many` calls the function many times on the workers and returns the results in the order of the calls. A closure returns the arguments of each call.
  - `WasmBackend::call_arrays` does the same with the arguments from arrays, which are `WasmArray` values.
  - `WasmBackend::instance` makes a copy of a module with a memory of its own, a `WasmInstance`. `write` and `read` copy an array of numbers into that memory and out of it. Several threads can work at the same time when each has its own copy.
  - `WasmBackend::signature` returns the types of a function's parameters and results.

- **A JAX function takes arrays and returns arrays.** `TpuJaxBackend::call` sends a list of `JaxArray` values to the function and returns the list of arrays that the function returns. `JaxArray::from_slice` makes one from a slice of numbers, and `to_vec` returns its numbers. `JaxArray::from_bytes` makes one from bytes, for a type that Rust does not have.

- **`notice::raised_during` returns the messages that Flynnel writes while a closure runs.** For example, `TpuJaxBackend::new` returns only `BackendError::DeviceUnavailable` when no Python has JAX. The reason is such a message.

- **`WgpuBackend::upload` and `copy_out` copy a slice of numbers to a graphics card and back.** `flynnel::backend::as_bytes` and `as_bytes_mut` give the bytes of a slice of numbers, for example for a job of the GPU peer.

- **`run_job` runs a built-in operation on the workers.** It takes a plan and a job from `flynnel::kernels`, and returns the job's result. `run_job_from` does the same and records the measurements at a source line that its caller names.

### Changed

- **`RefusalId` has a new value, `BackgroundStopped`.** `run_job` returns it when a background plan stops before every block has run. A `match` on `RefusalId` without a wildcard arm needs one more arm.

- **Several workers hash one long file together.** `file_hash` divides a file of more than 8 MiB into parts of at least 1 MiB, also when the call has other files. Before, only a call with a single file did this, and only up to 1 GiB. The hashes are the same. These are medians on Windows 11 Pro with a Ryzen 9 7900X and 24 workers:

  | Files | 0.7.1 | Now |
  |---|---|---|
  | 1,000 files of 4 KiB | 55.1 ms | 8.5 ms |
  | 100 files of 2 MiB | 13.7 ms | 9.8 ms |
  | 100 files of 10 MiB | 49.3 ms | 44.1 ms |
  | One file of 256 MiB | 108.0 ms | 53.5 ms |
  | 24 files of 1 MiB and one of 256 MiB | 102.9 ms | 54.3 ms |

- **`file_line` counts the lines of a long file in about half the time.** On an AMD Ryzen 9 7900X, a file of 200 MB took 129 ms and now takes 56 ms. Files of 20 KB take as long as before.

- **The sort divides a long array into ranges of values.** The workers move the numbers of each range together and then sort the ranges. Before, they sorted parts of the array and merged them two at a time, and one thread did the last merge. These are the times for a sorted copy on a Ryzen 9 7900X:

  | Numbers | 0.7.1 | Now |
  |---|---|---|
  | 10,000 in random order | 0.19 ms | 0.09 ms |
  | 100,000 in random order | 2.3 ms | 0.36 ms |
  | 1,000,000 in random order | 21 ms | 2.4 ms |
  | 1,000,000 that are sorted already | 9.0 ms | 1.4 ms |
  | 10,000,000 in random order | 180 ms | 19 ms |

- **Short calls end on the calling thread, and long items use every worker.** When a plan states no time for an item, the calling thread now measures the first items in every parallel function and every built-in operation.
  - `reduce_chunks` ran up to 256 items on one thread, however long each item took. `for_each_chunk_triple`, `par_map_in_place` and `par_zip_apply` did so for 33 to 255 items. The workers now get such items after the first one.
  - These functions, the indexed functions and `collect_indexed` also gave very short calls to the pool. The calling thread now runs them.
  - Elements that take less time than a dispatch share a job in `par_map_in_place` and `par_zip_apply`. Before, each element was a job.
  - When earlier calls of a source line have shown that its items take long, the pool gets all the items at once.
  - The chunks of a small `reduce_chunks` call now depend on measured times. The last digits of a floating-point sum can therefore differ from call to call, as they already could for more than about 500 items for each worker.

- **Calls with many short jobs take less time.** A worker measures the time of each job and adds it to counters that all workers share. It did this after every four jobs. Now it waits until its jobs have taken about 32 times as long as adding their times takes. These are the median times of one call on Ubuntu 24.04 in a virtual machine with 16 processors on a Ryzen 7 5700G. The new times include the other changes of this version.

  | Call | 0.7.1 | Now |
  |---|---|---|
  | `for_each_chunk`, 300 items of 2 µs | 185 µs | 96 µs |
  | `for_each_chunk_indexed`, 300 items of 2 µs | 166 µs | 117 µs |
  | `collect_indexed`, 300 items of 2 µs | 158 µs | 92 µs |
  | `for_each_indexed`, 1,000 items of 0.11 µs | 134 µs | 77 µs |

- **On a busy computer, the calling thread runs the calls that the pool makes longer.** Flynnel measures how long the pool takes for its part of a call, and compares this with the time that the calling thread needs. When the pool loses time in several calls from one source line, the calling thread runs the next calls from this line. Later, the pool gets them again. These are the times of one call on Ubuntu 24.04 in a virtual machine with 16 processors on a Ryzen 7 5700G, while 16 other threads kept all processors busy:

  | Call | 0.7.1, median | Now, median | 0.7.1, mean | Now, mean |
  |---|---|---|---|---|
  | `for_each_chunk`, 48 items of 21 µs | 3,807 µs | 1,035 µs | 2,707 µs | 2,256 µs |
  | `for_each_chunk`, 100,000 numbers | 304 µs | 241 µs | 1,221 µs | 476 µs |
  | `collect_indexed`, 10,000 numbers | 147 µs | 36 µs | 1,301 µs | 61 µs |
  | `reduce_chunks`, 1,000 items of 0.12 µs | 266 µs | 164 µs | 1,120 µs | 382 µs |
  | `par_map_in_place`, 100,000 numbers | 41,879 µs | 287 µs | 45,563 µs | 687 µs |

- **`hybrid_pipeline`, `IoPool` and `NotifyHub` stay fast on a busy computer.** A thread that waited for an item gave its processor to other threads several times before it went to sleep. When more threads want to run than there are processors, it got the processor back only after milliseconds. In this case, the thread now looks for an item for a few microseconds and then sleeps, and the sender wakes it. A sender also sleeps while the ring is full. Before, it used a processor for the whole time. These are times on Ubuntu 24.04 in a virtual machine with 16 processors on a Ryzen 7 5700G, while 24 other threads used the processors:

  | Work | Before | Now |
  |---|---|---|
  | `hybrid_pipeline` with 400 inputs | 930 ms | 93 ms |
  | One item to another thread and back | 3.7 ms | 0.004 ms |
  | 256 items to four receivers | 1.4 ms | 0.09 ms |

- **A stated time per item counts for the built-in operations.** A time from `JobPlan::with_estimated_per_item_ns` is the time for one number, one byte or one file. Flynnel multiplies it by the size of a block before it plans the blocks.

- **The threads of the backends wait 10 seconds for the next call.** `join_hybrid`, both split functions, `hybrid_pipeline`, `dispatch_one` of the CPU, TPU and wgpu backends, and `dispatch_parallel_for` of the CUDA, TPU and wgpu backends started new threads in every call. When the operating system starts no more threads, the closure now runs on the calling thread. The wgpu backend did not run it at all in this case.

- **The split between the processor and a card is measured for each size.** `hybrid_auto_split` used one share for all sizes at a call site, and both split functions stored the time of one item in whole nanoseconds. They now store it in picoseconds and separately for each size, where sizes between two powers of two count as one.

- **The text that a JAX start prints no longer appears.** `TpuJaxBackend::new` tries `python3` and then `python`. It reports the errors of both only when neither has JAX.

### Fixed

- **A source line with a short stated time stays fast.** The calling thread runs a call that is shorter than a dispatch by its stated time. When such a call took longer once, for example because another program interrupted it, every later call from this line went to the pool. Now the calling thread measures the first items of these later calls. `collect_indexed` also gave calls with a short stated time to the pool, and now runs them on the calling thread. These are the median times of a call on an AMD Ryzen 9 7900X while other programs were running. The call has 1,000 items with a stated time of 1 ns, and a plain loop over them takes 0.8 µs.

  | Function | 0.7.1 | Now |
  |---|---|---|
  | `for_each_chunk` | 4.9 µs | 0.8 µs |
  | `for_each_chunk_indexed_min_leaf` | 26 µs | 0.6 µs |
  | `for_each_indexed` | 25 µs | 1.1 µs |
  | `for_each_chunk_ref`, chunks of 64 | 7.0 µs | 0.9 µs |
  | `collect_indexed` | 30 µs | 1.2 µs |
  | `reduce_chunks` | 3.3 µs | 0.9 µs |

- **Few long items with a stated time that is far too short use every worker.** With fewer than 256 items, the calling thread ran all of them. The pool now gets the items after the first one. On an AMD Ryzen 9 7900X, 64 items of 60 µs with a stated time of 1 ns took 3.8 ms. They now take 0.4 to 1.3 ms, depending on what else the computer runs.

- **A thread that moves to another processor no longer measures an enormous time.** Flynnel measures times with the counter of the processor. On some virtual machines, the counters of the processors differ, and on Ubuntu 24.04 in a virtual machine on a Ryzen 7 5700G this was up to 0.3 ms. When a thread moved to another processor in the middle of a measurement, the time could come out below zero. Flynnel then used it as a very long one. It now uses zero, or does not use the measurement.

- **The dispatch trace has times on ARM processors.** With `FLYNNEL_TRACE_DISPATCH` set, `dispatch_trace_snapshot` and `dispatch_trace_wait_snapshot` returned times near zero there. They now return nanoseconds.

- **`for_each_fixed_chunk` makes chunks of exactly the given size.** Only the last chunk is smaller. Before, the items were cut into halves until a chunk was small enough, so 300 items in chunks of 64 became eight chunks of 37 or 38 items. A call with a few chunks of long items can take longer now, because it has fewer chunks for the workers.

- **`JobPlan::with_caller_runs(false)` keeps every item off the calling thread.** Before, that thread still ran short calls and the items that Flynnel measures first. A worker now runs the whole call. `pick_tier` no longer returns `Inline` for such a plan.

- **Each source line that calls a `flat` function or `par_map_serial_reduce` has its own measured times.** Before, all calls of one of these functions in a program shared their times, so calls with long items and calls with short ones were cut in the same way.

- **`reduce_chunks` folds each item once.** The first 16 calls of a source line with a large input folded 256 items twice more, to measure the time of `reduce`. They now do this only while `FLYNNEL_ENABLE_FLAT_FANOUT` is set, which is the only case that uses the time.

- **A stated time counts for each item of a chunk in `for_each_chunk_ref`.** Before, it counted as the time of a whole chunk, so a long call could stay on the calling thread.

- **A slice of 2^32 or more items has the right length in its plan.** `flat::par_for_each_mut`, `flat::par_for_each_chunk_mut` and `execute_for_each` used the remainder of a division by 2^32.

- **Flynnel uses the number of cores that the operating system reports.** On an x86-64 processor whose cores have one thread each, or with SMT turned off, Flynnel counted two threads for each core and started half the workers. On a processor with different cores, it counted too few of them.

- **A pool with more workers than cores has no more threads than the computer has logical processors.** With `FLYNNEL_SCHED_WORKERS` above the number of cores, each worker had a second thread for plans that use SMT.

- **`hybrid_pipeline` ends when a step panics.** The call waited forever. It now panics with the same message after all three steps have ended.

- **A worker process always returns a result or an error.** A result of more than 56 bytes, or an error text of more than 56 bytes, was never sent, so the main program waited until its time limit. A result that is too long is now an error that names both sizes, and a long error text is cut.

- **An error of a WebAssembly function no longer ends PowerShell 7.7.** Windows protects this program with hardware shadow stacks. A function that divided by zero, or that used memory it did not have, ended the whole process. The call now returns an error.

- **JAX starts in the first Python of the `PATH` on Windows.** Flynnel looked in the folder of the running program first. A program that had a `python.exe` beside it started that one.

- **A sort puts every NaN above every number.** A NaN has a sign, and the sort put one with a minus sign below every number. An x86-64 processor makes such a NaN when a calculation has no result, and `[double]::NaN` in PowerShell is one too. `kernels::REVISION` is 3.

### PowerShell module

- **The module runs WebAssembly functions.** `Invoke-FlynnelWasmKernel` calls a function once, or once for each number of an array on all workers, and writes the results. `New-FlynnelWasmBackend` and `New-FlynnelWasmKernel` load the function. Six more commands work with the memory of a module and with the backend registry.

- **The module runs JAX functions.** `Invoke-FlynnelJaxKernel` sends numbers and arrays to a Python function and writes the arrays that it returns. `New-FlynnelJaxBackend` and `New-FlynnelJaxKernel` start JAX and load the function. Two more commands work with the backend registry.

- **The error for a device that does not open has the reason.** `New-FlynnelWgpuDevice` wrote the reason to the verbose stream only.

- **The array commands read a `[double[]]` where it is.** Before, they copied its numbers first. A command that returns an array now copies them once, into this array, and not twice. A script in another runspace can change the array while a command reads it, and the command then calculates with old and new numbers.

- **The array commands convert any other typed array in one step.** Examples are an `[int[]]`, a `[float[]]` and a `List[double]`. An array such as `1..1000`, whose elements are numbers of one type, takes two steps. The commands also take an empty array. These are the times of `Measure-FlynnelReduce` for the sum of 1,000,000 numbers in PowerShell 7.7 on a Ryzen 9 7900X:

  | Array | 0.7.1 | Now |
  |---|---|---|
  | `[double[]]` | 1.9 ms | 0.3 ms |
  | `List[double]` | 84 ms | 3 ms |
  | `[int[]]` | 590 ms | 2 ms |
  | `1..1000000`, without a type | 600 ms | 8 ms |

- **`-As` names the type of the array that a read returns.** `Read-FlynnelWgpuBuffer`, `Read-FlynnelGpuResident` and `Read-FlynnelGpuMirror` have this parameter. `-Data`, `-Payload`, `-Params`, `-Arguments` and `-Immediates` take a typed array of any number type and copy its bytes. They refuse an untyped array such as `1..10`, because it does not show the size of its numbers.

- **The file commands resolve paths as PowerShell does.** A relative path starts from the current folder of the session, and a path can use a drive that `New-PSDrive` made. The error for a file that cannot be read has the path in `TargetObject`.

- **`Measure-FlynnelOccupancy` keeps its thread busy for the whole period.** Its thread slept, so `Percent` was 0 on every computer. It is now near 100 on a quiet computer, and lower when other programs use the same core.

### Python package

- **`flynnel.backend.wasm` runs WebAssembly functions.** `WasmBackend.call` calls a function once, and `call_arrays` calls it for each number of an array on all workers. `instance` makes a copy of the module with a memory of its own, for a function that needs a whole array.

- **`flynnel.backend.tpu_jax` runs JAX functions in a second Python process.** `TpuJaxBackend.call` sends numbers and arrays to a function and returns the arrays that it returns.

- **A call that returns a number or changes an array uses the numbers where they are.** Before, `reduce`, `histogram`, `dot_product`, `map_into`, `zip_into` and `prefix_sum_into` copied an array of 64-bit floating-point numbers first. Other Python threads now wait during such a call, so they cannot change the array. For a call in the background, Flynnel still copies the array, and the other threads run.

- **`map`, `zip` and `prefix_sum` copy the numbers once.** They calculate in the array that they return.

- **Arrays of any number type are read in one step.** This includes NumPy arrays of `float32` and of the integer types. An array whose numbers have the byte order of another kind of computer, or that starts at an odd address, is read correctly.

## 0.7.1

### Changed

- **The GPU code loads on NVIDIA drivers from the 525 series on.** The
  checked-in PTX of the GPU peer (`kernels/gpu_peer.ptx` and
  `gpu_peer_linked.ptx`) declared PTX ISA version 9.3 and that of the
  linear-algebra, Ozaki and bisection kernels version 9.1, because they
  were built with CUDA 13.3's and 13.1's nvcc, so a driver older than
  those releases refused them, and with no NVRTC on the host
  `GpuPeer::init` failed.

  All six are now built by CUDA 12.0's nvcc and
  declare version 8.0, with the same entry points; nothing in them needs
  an instruction past 8.0. `kernels/build_ptx.bat` runs CUDA 12.0's nvcc
  and builds `gpu_peer_linked.ptx` too.

### PowerShell module

- **The module is on the PowerShell Gallery.** `Install-Module Flynnel`
  installs Flynnel 0.7.1's module.

## 0.7.0

This release is the `flynnel` crate. The PowerShell module in `pwrs/`,
the Python package in `py/` and the C ABI in `capi/` are described below
where they changed and are not published with it.

### Known problems

- **A user op's wave loop on the GPU peer can be slower than before the
  device-memory team protocol.**
  - The poller, the wave helpers and a user op compile into one kernel, and the protocol leaves more of the poller's state live across the op, which changes how the op's own loops are scheduled.
  - On Windows 11 Pro with a Ryzen 9 7900X and an RTX 5070, the wave step of `examples/gpu_peer_serial_slowdown.rs` takes 1.02 to 1.26 times as long as before, rising with its K from 4 to 512, and its block step 1.003 to 1.006 times as long at K of 4 and 8.
  - Every other measured GPU peer cell, register-heavy user ops among them, is as fast or faster.

- **Four small GPU peer cells are slower after the wave helpers
  changed.** On the same machine: a team of four's rebalance copy costs
  1.2% more for each id it moves, about 3 ps; a calibration's fixed
  rebalance cost is 9 to 14 ns more at teams of 4 and 16; the convergence
  example's in-op loop takes 0.1% to 1.1% longer at 32 to 1,024 elements;
  and the sparse example's 64 KiB slot cell at 0.5% density takes 0.6%
  longer.

- **A call site's per-call cost with many threads moves with code
  layout.** On Windows 11 Pro with a Ryzen 9 7900X, the `registry_threads`
  bench's `accel_dispatch_cpu` cell at 11 and 12 threads, 350 to 430 ns a
  call, reads about 15% slower than the earlier build in plain builds and
  the same when both builds align every function, so the difference is
  where the linker places code.

- **The placement decision alone can cost more per call with every core
  busy.** On a warm bucket whose backend side is 70 times its CPU side,
  `CallSiteState::choose_placement` read 1.14 and 1.40 times the earlier
  per-call cost of a few nanoseconds, in 16-thread FreeBSD and Linux
  virtual machines on a Ryzen 7 5700G with every logical processor but two
  spinning, where a second copy of the earlier build read 1.05 and 1.17.

  The placed dispatches themselves ran faster than before in every cell,
  by up to 3 times on a quiet machine and up to 50 times on an
  oversubscribed one.

- **One cell of `for_each_chunk_indexed_min_leaf` is unsettled under
  oversubscription.** With 64 items of 20 ns each at a leaf floor of one,
  beside half again as many spinning threads as logical processors, a
  16-thread Linux virtual machine on a Ryzen 7 5700G read it slower than
  the earlier build in 18 of 31 rounds, at a median of 1.28 times and
  with single rounds from 0.13 to 12.6 times, where a second copy of the
  earlier build read 0.81 in the same rounds. FreeBSD on the same
  processor did not flag it.

- **The tpu_jax bridge costs more per call at low concurrency.** Its
  callers share the bridge's pipe through a thread that owns it. On a
  Ryzen 9 7900X against an echo child that costs 41 us more per call
  than a lock held across the call with one caller on an idle machine
  (189 us against 147 us), 16 us more with two, and nothing measurable
  from 24 callers on.

- **The GPU tests' neighbor watch can miss a busy neighbor on a loaded
  host.** `tests/gpu_neighbor_watch.rs` checks that a GPU peer running in
  another process is seen. On Windows 11 Pro with a Ryzen 9 7900X and most
  processors busy, the watch has missed it, and the test then fails; it
  passes on a quiet host. A GPU test may then measure beside a neighbor it
  did not see.

### Fixed

- **A write to a wgpu buffer is never lost to another thread's first
  launch on it.**
  - wgpu fills a buffer made without contents with zeroes at the first submit that uses it, after that submit's queued writes, so a `WgpuBackend::write` made on one thread while another thread's launch first used the buffer could be lost.
  - `WgpuBackend::alloc` and `alloc_indirect` now clear each buffer on the device before returning it. A test that writes a fresh buffer on one thread while another thread launches on it lost 215 to 321 of 1,000 writes without the clear and none with it, on the Windows software adapter.
  - The clear costs one submit per buffer and nothing per launch. On Windows 11 Pro with a Ryzen 9 7900X, over sizes from 4 KiB to 64 MiB, `alloc` went from 0.5 us to a median of 13 to 24 us through Vulkan on an RTX 5070, from 3 to 4 us to 32 to 117 us through Direct3D 12, and from 2 us to 21 to 188 us on the software adapter.
  - Buffers on OpenGL ES are made by the driver and wgpu does not fill them, so they were never exposed.

- **A GPU peer whose config names no region path opens on Linux.**
  - On Linux the CUDA driver page-locks a shared file mapping only on a shared-memory filesystem, so a default region file in a temp directory on an overlay or disk filesystem failed `cuMemHostRegister_v2` with `CUDA_ERROR_INVALID_VALUE`, and `GpuPeer::init` returned an error.
  - The default region file now goes in `/dev/shm` when statfs reads it as a tmpfs, and in the temp directory otherwise or when the file cannot be made there, which is noted.
  - Its storage is reserved with `posix_fallocate` before its pages are written, so a full tmpfs returns an error instead of stopping the process with SIGBUS. Measured on a Linux 6.8 tmpfs, the reservation cost nothing measurable for the default region of about 1 MiB and added 1.6% to making a 16 MiB region and 1.3% to a 256 MiB one.
  - A registration refused with `CUDA_ERROR_INVALID_VALUE` on Linux names the file and the shared-memory filesystem it needs.

- **The NVRTC fallback builds the bisection and Ozaki kernels.**
  - A driver older than the toolchain that wrote a checked-in PTX module refuses it with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, and the peer then compiles that module's source with the host's NVRTC.
  - The fallback gives NVRTC no include path, so it opens no header, and the bisection source included `float.h` and `math.h` and the Ozaki source `cstdint`, `math.h` and `mma.h`: on such a host `LinalgKernels::load` and `OzakiKernels::load` returned a compile error, and on a Kaggle T4 none of the linalg kernels loaded.
  - The bisection source now defines the three binary64 limits it uses. The Ozaki source writes its int8 tensor-core products as the four PTX `wmma` instructions that `mma.h` compiles to, and is compiled for compute_75, the target of its checked-in PTX, since NVRTC 12 targets compute_52 when given none.
  - nvcc builds both sources to the same machine code as before, at sm_75 and sm_120. A test compiles every fallback source as its fallback does, and another loads each rebuilt module on the device with every kernel its checked-in PTX declares.

- **The module's help says what `ResolvedPlan.CallerPinned` and the
  `Streaming` profile are.** `CallerPinned` read as whether the caller
  pinned the worker count; it says whether the caller pinned the plan's
  tuning (a named profile, an explicit per-item cost or a declared leaf
  shape), and a pinned worker count does not set it. `Streaming` read as
  not oversubscribed; its default is two leaves per worker.

- **Each `dispatch_accel` call site has its own measured placement.** A
  dispatch whose plan names no site took its site through
  `Option::unwrap_or_else`, which loses the caller's location that
  `#[track_caller]` passes, so every such dispatch, from any caller and
  for any op, recorded its measurements at one site keyed at a line of the standard
  library's `core::ops::function`: a layout probe of `registry_lookup`'s
  threaded accel cell found all 12 threads at that one site.

  Each call now records its measurements at its own source location, as the documentation says, and
  the site file stores each under its own key. Dispatches whose plan
  names a site with `JobPlan::with_site` are unchanged.

- **A hybrid split's share is no longer set by one cold or stalled call.**
  - The split model averaged each side's first eight per-item costs with equal weight, so a cold first call, or one call stalled mid-run, set the CPU and device shares for the calls after it.
  - A tandem gemm whose CPU half ran its first round at 39.2 µs an item, against 2.5-4.8 µs warm, still gave the CPU, about four times faster than the device per item, 463 per mille at its sixth round, and one `Measure-FlynnelHybridSplit` call whose backend half stalled for 10 ms put the share at 708 per mille by the sixth call.
  - Each side's first estimate is now the cheaper of its first two calls, as placement's is, and a call more than twice a side's estimate enters only beside a next call that is as dear, so a side that has really become dearer is followed one call late.
  - Replayed through the model on the recorded calls, the gemm's sixth round reads 727 per mille, and all 80 recorded runs of the module's split case still move their share when the backend becomes four times dearer. Each call site uses 656 bytes more.

- **A process's first dispatch no longer waits for threads the OS has not
  scheduled.**
  - Under load a fresh process's first dispatch waited for the pool's start thread to read the stored calibration record, and then for a worker to take its job, and neither runs until the OS schedules it: 51.3 ms from the process's start to its first dispatch's end, and 20.0 ms for its second dispatch, on the Ryzen 9 7900X with a spinning thread on each of its 24 logical cores.
  - Now the first thread that needs the dispatch profile reads the pin or the stored record itself.
  - A caller whose job no worker has taken by the end of its plan's spin runs the job itself, on an 8 MiB stack, a worker's size, reserved for its thread: a fiber on Windows, and on Linux and FreeBSD a mapping with a guard page on each side, entered through `psm`. That caller takes work only from its own slot's deques, so it nests no deeper than a worker does, and under the join park levers its waits park on its own thread's parker as a worker's do.
  - The same start takes 1.40 ms and the second dispatch 75.7 µs, and on a quiet host the time to the first dispatch is 1.00 of what it was.
  - A plan built with `JobPlan::with_caller_runs(false)` keeps every body off the calling thread, which then parks until a worker takes its job. The module's `flynnel_run_chunks_v1` and `flynnel_run_chunks_plan_v1` run their dispatch that way, so no body of theirs runs on the calling thread, as their contract states.
  - The crate depends on `psm` 0.1.32, and on `libc` 0.2.191 on Linux and FreeBSD.

- **A K_gating migration no longer leaves a job that no thread takes.**
  `migrate_all_workers_k_gating` and `AdaptiveDispatcher::migrate_k_gating`
  flipped every deque's backing from the calling thread, so a job already
  published in the old backing, or a burst buffered there, could be
  taken by nobody and the join waiting on it hung. The call now stores a request,
  and each worker moves its own deques the next time it goes idle, and an
  external slot when a caller next claims it, so a busy worker uses its
  current backing until then.

- **A dispatch no longer waits for the dispatch-profile draw.** A process
  with no stored calibration record to serve from draws its profile as the
  pool starts, and a dispatch that needed the profile meanwhile waited
  for the rest of the draw: 15.7 ms for the first dispatch against 0.40 ms
  with a settled record, on the Ryzen 9 7900X.

  While a draw is in flight a
  dispatch now routes on the stored record's figures, or on zeros when
  there is none, which `par_iter::routing_dispatch_profile` returns; a
  caller that finds no record that serves leaves the draw to the pool's
  start thread, so no dispatch draws on its own thread, and
  `host_dispatch_profile` still waits for the measured figures.

- `examples/chunk_stack_headroom.rs` builds on FreeBSD, which has no
  `pthread_getattr_np`: there it reads its thread's stack through
  `pthread_attr_get_np` on an object `pthread_attr_init` made.

- **A dispatch whose bound backend is unregistered as it starts runs on
  the CPU.** `dispatch_accel` found its target's backend twice and
  panicked where an unregister landed between the two lookups. It now
  runs the op's CPU implementation and reports the dispatch as one with
  no target.

- **A CPU calibration draw that publishes preserves the table's device
  records.** A draw that published a new or reproduced CPU record, or any
  draw with the calibration refusal off, wrote the table with no
  devices, so a GPU peer's stored calibration and the wave costs stored
  with it were gone and the next peer measured again. Every outcome now
  writes back the device records the table already contained.

- **The calibration table's writer lease admits one holder at a time.**
  It let in every holder in its own holder's process, a second thread
  or a second linked copy of the crate, and the first of them to finish
  released it for all, so two writers could interleave a publish.

  A writer from another process took it over from any holder that had not
  beaten during one yield, as a live holder in the middle of a publish
  had not.

  The lease now refuses a second holder, its own process's
  included, and is taken over only from a holder whose last beat is more
  than 30 seconds old (`LEASE_STALE_NS`) on the host's monotonic clock; a
  beat later than now, left before a reboot, counts as stale. A
  site-file rewrite that waits out a reader beats as it waits. The
  table's layout version rises to 12, so each host measures once more.

- **A GPU peer on a host without NVRTC returns a driver error where it
  panicked.** cudarc loads NVRTC at its first call and panics where no
  library resolves, and five of the peer's paths called it without
  checking: user ops given as CUDA source, `compile_wide_kernel`, and the
  NVRTC rebuild of the checked-in poller, ozaki and linalg PTX that a
  driver older than the toolchain refuses.

  Each now checks whether NVRTC
  loads first and returns `GpuPeerError::Driver`, and a refused
  checked-in PTX's error contains the driver's refusal.

  The module's GPU
  cmdlets call NVRTC only through those rebuilds, and a cmdlet that
  called one failed with cudarc's loader message, which PoWerRuSt
  caught at the cmdlet's boundary; it now fails with the driver error.

- **A stored CPU calibration that no later draw agrees with is no longer
  permanent.** A record is stored provisional until a second draw
  agrees with it, and a cheaper one refused every dearer draw, so a
  spuriously cheap record was never confirmed, served or replaced and
  every process paid a calibration draw in its first dispatch.

  On Windows 11 Pro on an AMD Ryzen 9 7900X the stored record read 300 ns,
  drawn while its measuring thread was on a core under a twentieth of
  the time, against later draws of 1100 to 1300 ns at 806 to 864 per
  mille.

  A confirmed record still follows the cheaper-wins rule. An unconfirmed
  one now refuses a dearer draw only when its own draw got at least as
  much core time, and refuses nothing where core time is not recorded;
  the table stores the latest refused draw beside it, and a later draw
  that agrees with that one replaces the record with the cheaper of the
  pair, confirmed. The table's layout version is 11, so every host
  measures once more.

- **The placement model times warm runs only.** The pool now draws
  its dispatch profile on a thread of its own as it starts, and the
  PowerShell module starts the pool when it is first imported, so no
  command's first dispatch includes the draw, which took a first call 16.7
  ms in pwsh 7.6 and 22.1 ms in Windows PowerShell 5.1 against 0.15 to
  0.21 ms after, and which was recorded as the CPU's cost and could send
  work to a device the CPU would beat.

  A placement sample timed across
  the pool's start or a draw is not recorded, and each side's first
  estimate in a size bucket is the cheaper of its first two samples, so
  a bucket races twice before it exploits.

- **An unregistered accelerator op goes when its last reader lets go.**
  An op unregistered while another reader held it (`registered_accel_ops`,
  `accel_op_name`, `accel_target`, a kernel binding, or an
  `unregister_accel_op` given an id already removed) was kept by the
  unregister's own sweep, which found it held, and then waited for
  whatever sweep the process ran next, so its CPU implementation and what
  that captured could outlive the unregister for as long as nothing else
  was unregistered. Each of those readers now sweeps as it lets go of an
  op unlinked while it held it, as a dispatch already did.

- **The GPU peer's host side accesses the words it shares with the device
  as atomics.** Slot status, the rings' head and tail, the header's
  counters and the calibration's ping, pong and device timers were read
  and written with volatile accesses, which Rust's memory model counts as
  a data race against the device's concurrent writes, so the fences
  ordering them paired with nothing in that model.

  They are Relaxed
  atomics now, ordered by the same fences, with an acquire fence where
  the host sees a completion and then reads what the device wrote ahead
  of it: a lane's tail before a slot's status and results, and the
  calibration's pong before its device timer.

- **A pause of the whole context no longer spends a GPU peer's barrier
  deadlines.** Rank 0's wait for its team and a wave's barrier and
  slice-end waits count a gap between two of the waiter's clock reads
  only when it is shorter than `GpuPeerConfig::pause_cutoff_ns`
  (default 64 us, `-PauseCutoffNs` on New-FlynnelGpuPeerConfig); a
  longer gap is the context's time slice going to the display or to
  another process, which no awaited block could run through either, and
  is counted in `GpuPeer::barrier_pauses` and `WaveStats::barrier_pauses`
  (BarrierPauses on Get-FlynnelGpuPeer and Get-FlynnelGpuWave).

  On Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070, beside a
  process holding every multiprocessor in 20 ms kernels, single pauses
  inside those waits ran up to 4.94 ms against the 5 ms team deadline,
  while a waiter's own steps took 128 ns to 33 us and every pause 65 us
  or more.

  The poller kernel takes one more parameter and
  `kernels/gpu_peer.ptx` is regenerated.

- **A Get-FlynnelCallSite row never shows a window count above
  WindowTicks.** `CallSiteState::window_ticks` and the spread, wall and
  on-core counts out of it are each updated with a plain load and store, so
  two classifier ticks that overlap can each store over the other, and the
  row read the total before the counts: WindowSpreadTicks once read 143
  against WindowTicks 142.

  The three counts are now published after the
  total with `Release` and read with `Acquire`, the row reads them before
  the total, and it reports each no higher than the total read with it,
  since overlapping ticks can still miss a window in any count.

  Locked
  increments, which keep every count exact, read 8.5 percent slower in
  dispatch throughput on Ubuntu 24.04 in a 16-processor virtual machine
  on a Ryzen 7 5700G and stay out.

- **A GPU peer reuses its stored calibration when the device still
  matches it.** A stored record served only when its round trip's
  within-draw spread was at most 250 per mille, which no record on an
  RTX 5070 met (0 of 60), so every init measured in full.

  An init now
  probes the device (one untimed launch, 8 timed, 32 round trips) and
  serves the record when the launch median is within 27x of the
  record's and the round trip within 500 per mille; otherwise it
  measures, and the cheaper record is stored. Trust follows the
  later inits that agreed (`AccelCalibration::confirmations`).

  `GpuPeer::calibration_origin` and Get-FlynnelGpuPeer's
  CalibrationServed, Stored and Probe columns say what an init did, and
  Get-FlynnelAccelCalibration shows Confirmations. The table's layout
  version is raised, so every stored record is measured again once.

- **A resident span reports its whole length past 4 GiB.** `pin_bulk`
  stored a span's length in 32 bits, so a span longer than 4 GiB
  reported a short `len()` and `unpin` returned fewer blocks than it
  occupied. Lengths are 64-bit, and a doorbell op on such a span is refused,
  because the count an op receives is 32-bit.

- **Every race starts its arms together, whatever the plan.**
  `race_any`, `race_quorum`, `race_deadline`, `race_variants` and
  `race_refute` fork on a copy of the plan with SMT on and its profile
  pinned.

  A plan with SMT off and no declared cost had the indexed
  walker run the first attempt alone to time it, and a plan small for
  its K band ran every fork inline, one arm after another; either way
  attempt 0 could finish, win and cancel the rest before they started,
  `race_refute`'s prover could run to its end before the refuter began,
  and `race_deadline`'s explorers could start after its clock had run
  out. A worker cap of one still runs a fan-out's attempts in turn.

  `tests/race_paths.rs` races an attempt that cannot finish until a peer
  cancels it against one that finishes at once, under a plan the walker
  probes and one that tier resolution runs inline.

- **An idle `IoPool` gives its processors back on every host.** Every
  notify hub consumer, `IoPool`'s workers among them, and each pool's
  parked SMT extension worker now park in the kernel park whatever wait
  the controller has settled on; the monitor wait stays on latch waits.
  On a Ryzen 9 7900X with the controller on MONITORX, 24 idle workers
  used 20.99 processors' worth of time over a 200 ms window and now use
  0.0001 to 0.0002. `tests/pool_park_is_never_a_monitor_wait.rs` brings
  the controller to MONITORX before it reads the pool, so it fails where
  an idle park occupies its processor.

- **WAITPKG is used only where it runs, and no WAITPKG wait spins.** The
  first use of `UMONITOR`, `UMWAIT` and `TPAUSE` in a process is tried
  where a fault cannot end it: in a forked child on Linux and FreeBSD,
  after `prctl(PR_GET_TSC)` on Linux, and under a vectored exception
  handler on Windows. A hypervisor that reports WAITPKG without enabling
  it for its guest made the parker's first park raise `#UD`; a fault in
  the trial now leaves WAITPKG unused.

  The parker's `UMWAIT` wait had no
  check that its monitor stayed armed, so on a part whose microcode leaves `UMONITOR`
  disarmed (Intel names Sapphire Rapids, Emerald Rapids, Sierra Forest
  and Granite Rapids) it spun the park; it is now judged as the MONITORX
  wait is and ends in the kernel park.

  The WAITPKG documentation named
  Tiger Lake and AMD Zen 5, neither of which reports it; no AMD part
  does. No WAITPKG part has been measured here.

- **The GPU tests read another project's CUDA work on the device as
  unmeasured, including work that was running before setup.** Their
  watch saw only device memory that arrived during the timed region, so
  a neighbor already resident was invisible and its slowdown failed the
  test, and where the driver gave no memory reading it saw nothing at
  all.

  It now also names any other process that has the CUDA driver
  loaded and used one of the device's engines between the end of setup
  and the reading: on Windows from the per-process GPU engine counters
  and each such process's loaded modules, on Linux from the driver's
  compute-process list.

  On an RTX 5070 under Windows a GPU peer's
  kernels show on the 3D engine, which desktop processes use too, so
  the CUDA driver is what tells them apart. The Windows engine reading
  spans at least 50 ms, waiting out the rest after the region: across
  shorter spans the counters missed a neighbor busy at 100% of an
  engine, in 4 of 20 readings at 20 ms and every reading at 2 ms.

  A team that did not assemble, or a barrier that expired, beside such a
  process reads as unmeasured too.

  `tests/gpu_neighbor_watch.rs` runs its own binary as a neighbor that
  keeps submitting work to a GPU peer and checks that the watch names
  it.

- **The parker's MONITORX wait requests C0 from MWAITX.** It passed EAX=0,
  which requests C1, under a comment saying it requested C0; the latch
  rung's and the URD thief's waits already passed 0xF0. Every MONITORX
  figure measured for the parker until now was taken at C1.

- **The occupancy reading's documentation says what Windows counts.**
  `QueryThreadCycleTime` counts timestamp-counter ticks while the thread
  is on a core, not executed cycles. On Windows 11 Pro on an AMD Ryzen 9
  7900X with an RTX 5070, a thread spinning on a core that ran 1.10 to
  1.15 times the counter's rate read 0.976 to 1.0005 of the counter
  over windows of 1 ms to 1 s. A reading over 100 percent, which is
  clamped, comes from the two counts being read one after the other,
  not from a boosted core.

- **The wait controller's figures stay real when a wake stamp is later
  than the waking thread's clock.** Such a park reported a span that
  wrapped to nearly 2^64 cycles, and one of them lifted the report's
  mean wake cost to about 30 days. It now times no wake, as a park that
  ended without an unpark already did.

- **`every_source_file_is_a_target` passes again.** Since the
  `cross_process_wire` entry it read one `[[test]]` block as turning off
  discovery of `tests/`, which only `autotests = false` does; it now
  checks a kind only where `[package]` turns its discovery off.

- **Off x86-64 the trace ring's timestamps record time.** Each event
  records nanoseconds since the process first read the trace clock,
  where it recorded a value near zero; `trace::TIMESTAMP_IS_CYCLES`
  names the unit, true on x86-64, which still reads the time-stamp
  counter.

- **The library builds for targets other than x86-64 with warnings
  denied.** Two capability probes there had no documentation and two
  items of the monitor wait were unused.

- **The module reference names the plan class `Flynnel.JobPlan`** where
  it described what a `Flynnel.NativePlan` handle names.

- **No registration is permanent.** A backend that `register_backend`
  replaces, or `unregister_backend` removes, is dropped once no lookup is
  cloning through it, where the registry leaked it, so a CUDA backend's
  worker thread and context go with it. `unregister_backend` removes a
  backend only while it is still the one registered under its id.

  `unregister_accel_op` removes an accelerator op and gives its slot to
  the next registration; an `AccelOpId` contains its slot's generation,
  so a removed id is refused rather than resolved to the op that took
  its slot, and a dispatch already running still uses the op it started with.

  A hazard domain's reader slot goes back when its thread exits, so a
  domain serves 256 readers at once rather than 256 threads over a
  process's life.

- **A pass handler that executes a pass of its own keeps its own
  handler protected.** The inner pass took the thread's one reader slot,
  which left the outer handler unpublished while it ran, free to be
  reclaimed by a concurrent `unregister`; a nested pass now reads
  through a slot of its own.

- **The PowerShell module holds no lock.** The ring and verify-chain
  objects contain their own handles, behind each object's gate; the native
  plan table is a lock-free generational table, so a handle whose object
  is gone returns `RUN_CHUNKS_NO_PLAN` even after its slot contains another
  plan; a kernel dispatch's first error and a race's arm rows go into
  slots a compare-exchange fills.

  A call that finds the GPU peer free
  runs on its own thread, and one that finds another runspace's call
  holding it passes its call to the peer's own thread, which runs queued
  calls in the order they arrive, and waits only for its own result.

  A device context for `Invoke-FlynnelAccelOp` and `New-FlynnelAccelDevice`
  is built by the caller that finds none and published by
  compare-exchange. Two callers arriving together on a cold device both
  build, and the one that publishes second drops its own: on Windows 11
  Pro on an AMD Ryzen 9 7900X with an RTX 5070 that build costs a median
  of 7.6 to 8.1 ms and its drop 0.1 ms, three runs of 20 beside a
  published context. A context registers its backend only once it is
  published, so the build that is dropped leaves the published one's
  backend registered.

  `New-FlynnelGpuPeer` builds its row while it holds
  the peer and writes it after letting go: the next command in a
  pipeline runs on the same thread, and one that called on the peer while
  the row's writer still held it would wait for that writer's result.

### Added

- **The `link-markers` feature, on by default.** It puts
  `#[unsafe(no_mangle)]` on the 16 `__flynnel_marker_*` statics in
  `src/sched`, so `nm` finds each by its name in a binary that links the
  scheduler, as before. Without it they are ordinary statics, which a
  shared library built from the crate does not export.

  The C ABI's crate,
  `capi`, builds the scheduler with every default feature but this one, so
  its library exports only the 13 entries its header declares; built on
  Windows with MSVC it had exported 29 names, those 13 and the 16 markers.

  `capi/tests/exports.rs` reads the built library's export table and fails
  on any name the header does not declare, and `capi/tests/features.rs`
  checks that capi takes every other default feature of the crate.

- **A dependent's build script finds Flynnel's kernel headers in
  `DEP_FLYNNEL_KERNELS`.** The manifest declares `links = "flynnel"`, and
  a build script exports the path of `kernels/`, so a crate that builds
  user ops ahead of time, as PTX or as native code, compiles them against
  the `flynnel_wave.cuh` of the Flynnel it links. A Cargo dependency is a
  checkout under Cargo's home with no other stable path to that folder.

- **Flynnel has a C ABI crate, `flynnel-capi`, with its foundation.**
  `capi/` builds a shared and a static library and a header,
  `capi/include/flynnel.h`, generated by cbindgen. Every entry returns an
  `int32_t` code that `flynnel_strerror` names, and a failing call's
  detail is stored on the calling thread for `flynnel_last_error_detail`.

  Objects are named by generation-checked 64-bit handles, so a destroyed
  or made-up handle is refused, and a panic is caught at the boundary and
  poisons the handle it ran on. The entries so far are those,
  `flynnel_handle_destroy`, stop flags, and the per-thread background
  scope (`flynnel_background_scope_enter` and `_leave`). `capi-tests/`
  runs a C test suite compiled against the header with warnings as
  errors.

- **User ops as relocatable native code, `GpuPeerConfig::user_ops_native`.**
  Each entry is a cubin or a fatbinary of cubins compiled with
  `-rdc=true`, which the driver's linker joins with the poller, taking
  from a fatbinary the cubin for the device, so that nothing compiles the
  ops at run time: NVRTC does not run, and the driver compiles only the
  poller's PTX.

  A link that finds no code for the device returns an error
  naming its `sm_XY`. The link keeps the poller under 80 registers a
  thread and refuses an op built past that with the linker's log, so the
  ops are built with `-maxrregcount=80`. The field is exclusive with
  `user_ops_cuda` and `user_ops_ptx`, and the module takes it as
  `New-FlynnelGpuPeerConfig -UserOpsNative`.

- **A Python package over the crate, `flynnel`, in `py/`.** Built with PyO3
  and maturin into one abi3 wheel for CPython 3.11 and later, bound to the
  crate directly. It mirrors the crate's modules: what the crate re-exports
  at its root is at the package's root (`flynnel.JobPlan`,
  `flynnel.Variant`), and every other item in the submodule named for its
  crate module (`flynnel.kernels.map`, `flynnel.sched.plan.kband_for`).

  It binds:

  - The plan family: `JobPlan` with every option as a keyword, `replace`, and `resolve` into a `ResolvedPlan`.
  - The enums plans and kernels share.
  - The array kernels: `map`, `zip`, `reduce`, `prefix_sum`, `histogram`, `dot_product`, `sort`, with `*_into` forms that write into a caller's buffer.
  - The file kernels: `file_hash`, `file_hash_check`, `search_file`, `file_line`, `file_byte`, each returning a row for every path that read and a refusal for every path that did not, and `file_hash_streamed` for one file.
  - The text kernels: `search_text`, `text_count`, `split_text`, `update_text`, where a match's `index` counts code points and its `byte_index` is the crate's UTF-8 offset.
  - Each kernel's job for a caller to drive itself: `map_job` and the rest, a `Job` whose `run` releases the GIL so a thread pool can run one phase's blocks at once, and `drive_serial`.
  - The kernels' descriptions (`DESCRIPTORS`, `descriptor_for`, `REVISION`) and `Element`.
  - The scheduler's switches (`flynnel.sched.levers`), each returning what its environment variable set, with the serve policy and the occupancy floor.
  - How the pool's workers wait: the spin window and its controller, and the counts of how waiting workers spent and ended their waits, at the package's root as at the crate's, with the yield line, window and bucket count under `flynnel.sched.oversubscription`.
  - How a thread sleeps (`flynnel.sched.sleep`): the `Parker` one thread waits on and others wake, whose `park_until` releases the GIL and calls its predicate under it, and which refuses a wait strategy the host cannot execute and a park on any thread but the one that built it; `WaitStrategy`; the process's `wait_controller()` and its report; `monitor_doubts`; and `monitor_wait_held`, which warns that it is deprecated, as it is in the crate.
  - The split observer (`flynnel.sched.split_observer`): the multiplier the split budget scales by, the leaf-time counters as a `LeafStats` with the readings taken from them, and `spawn_observer`.
  - Whether a thread is getting its core (`flynnel.sched.occupancy`): an `OccupancyWindow` whose sample refuses a thread other than the one that started it, the `OccupancySample` and `ThreadTicks` it returns, each recording why a count is absent as a `NoReading` rather than as a zero, and `thread_on_core_ticks`.
  - The trace ring (`flynnel.sched.trace`): its switch, the calling thread's events as `TraceRecord`s whose `TraceEvent` has the number a dump writes, the dump and flush to the process's standard error, and the request that has the pool's workers dump theirs.
  - The inter-core latency table (`flynnel.sched.numa_latency`): a fresh `calibrate_table` and the process-wide `topology_latency_table`, both measuring with the GIL released, and the iteration bounds.
  - The background scope: `with flynnel.background_scope(until=flag):` over a `StopFlag`, raising `BackgroundStopped` when a dispatch stops.

  A float64 buffer crosses as one copy each way, a str is read in place, and a kernel runs on the pool with the GIL released. `flynnel.__binds__` names the crate items each exported name binds. The package is built and tested beside the module and is not published.

- **`in_background_scope`, `in_background_scope_until` and
  `BackgroundStopped` at the crate root**, beside `for_each_chunk` and the
  other workhorse primitives. The `sched::par_iter` paths keep working.

- **`Get-FlynnelSpinWindow` reports how waiting workers end their waits:**
  `ParkEvents` (workers that committed to a park) and `RescueEvents`
  (workers that found work inside the spin window), counted from the last
  `Reset-FlynnelSpinStats`, and `SelfRescues` (workers rescued by their
  own recheck), `SleeplessBackoffs` (workers that backed off instead of
  spinning) and `MonitorRounds` (idle rounds in a monitor wait, zero unless
  the `spin_monitor` lever is on), counted from process start.

- **A wgpu backend: compute on GPUs beyond CUDA.** `wgpu-reference`, on by
  default, adds `backend::wgpu::WgpuBackend` as `Backend::Wgpu { device_id }`:
  a GPU wgpu 30 opens through Vulkan, Metal, Direct3D 12 or OpenGL ES, among
  them AMD, Intel and Apple GPUs and ARM's Mali.

  Its kernels are WGSL or
  SPIR-V, and a kernel's arguments are what its entry point uses. Through
  `dispatch_kernel` buffers bind in group, then binding order and scalars
  fill the kernel's immediate data; through `WgpuBackend::launch` and
  `launch_sync` a `Launch` binds them by variable name or `group:binding`,
  over a whole buffer, a range of one or host bytes, dispatches in up to
  three dimensions or indirectly, and can time the device's pass.

  Launches
  that do not wait go through a submission thread of the backend's when the
  submit `open` measured costs more than a cold thread hop, in the order they
  were made: on the Ryzen 9 7900X with the RTX 5070 through Vulkan, 16.2 µs
  against 9.4 µs, and a call then cost its caller 10.6 to 11.3 µs against 19.9
  to 20.1 µs inline, with the stream's end at 25.1 to 25.4 µs a launch against
  25.7 to 26.1 µs. `dispatch_kernel_sync` and `launch_sync` submit on the
  calling thread and wait with no timeout.

  On OpenGL ES the backend reads through the driver's own `glMapBufferRange`
  and completes with `glFinish`, since wgpu's own wait there can return
  before a compute dispatch finishes and its mapped read waited about 170 ms
  on a Mali-T820, against 0.1 ms through the driver's map.

  The adapter list
  is made once, on the first thread that needs it. On Windows the default
  backends leave OpenGL out, and `psapi.dll` and `dbghelp.dll` are kept
  loaded before the first instance; both guard against faults of NVIDIA's
  driver. One backend holds WARP, Direct3D 12's software adapter, at a time,
  since it faults when two devices on it run work at once, and opening it
  again while that backend exists is refused.

  Registered, the backend takes
  part in measured placement as any backend does: 65,536 words of a 16-round hash
  took 76 µs on the RTX 5070 through Vulkan against 464 µs on one CPU thread,
  and placement stayed on the device; on WARP they took 24 ms, and it stayed on
  the CPU. `WgpuBackend::wait` waits for the work submitted so far.
  `detect::wgpu_available` finds the graphics runtime.
- **The PowerShell module opens wgpu devices.** `Get-FlynnelWgpuAdapter` lists
  what can be opened and `New-FlynnelWgpuDevice` opens it, reporting what
  opening measured. `New-FlynnelWgpuBuffer`, `Write-` and `Read-FlynnelWgpuBuffer`
  allocate, write and read memory on it. `New-FlynnelWgpuKernel` compiles WGSL or SPIR-V as written
  and reads what the kernel declares, and `Invoke-FlynnelWgpuKernel` launches
  it by name, over a buffer, part of one or bytes, sized by invocations,
  workgroups or a buffer of counts, or by position.

  `Set-FlynnelWgpuDevice`,
  `Wait-FlynnelWgpuDevice` and `Get-FlynnelWgpuLimit` set how launches enter the
  queue, wait for them and read the limits. `Register-` and
  `Unregister-FlynnelWgpuDevice` put it in the backend registry and take it out.

  A buffer and a kernel each hold the device that made them, and a registration
  goes with the device object. `Flynnel.BackendKind` gains `Wgpu`.
- **The PowerShell module runs a script's own device code.**
  `New-FlynnelGpuWideKernel` compiles CUDA C with NVRTC or loads PTX for the GPU
  peer's wide path, and `Invoke-FlynnelGpuWideKernel` launches it across a grid
  over resident buffers, waited for or queued, which `Wait-` and
  `Remove-FlynnelGpuWideKernel` complete. `Register-FlynnelAccelOp` registers an
  accelerator operation whose CPU side is a script block,
  `Set-FlynnelAccelKernel` binds a kernel to it on a registered CUDA or wgpu
  backend, and `Invoke-FlynnelUserAccelOp` dispatches it, racing a cold size
  bucket as any op does. The text goes to the driver as written.
- **The PowerShell module reads the crate's constants.** `Get-FlynnelConstant`
  reports the calibration file's format constants, the tuning constants the
  routing gate, the migration policy, the split observer and the tandem
  linear-algebra forms run by, and the linear-algebra kernel text the crate
  embeds, each by its name in the crate, a number in `Value` and a text in
  `Text`. `-Name` takes wildcards and names from the pipeline.
- **A whole call can be background work.**
  `par_iter::in_background_scope(|| work)` makes every dispatch the calling
  thread makes in it background work, as `JobPlan::in_background` makes one,
  and a dispatch that stops for foreground work unwinds to the scope, which
  returns `BackgroundStopped`. `in_background_scope_until(stop, work)` also
  stops at the first boundary where the caller's `stop` returns true, for
  foreground work the pool cannot see.

  A dispatch from inside a pool job
  runs as it would outside a scope, and the CPU backend's
  `dispatch_parallel_for` and the tandem linear-algebra forms' CPU runs,
  which must run every item, run as foreground work. A dispatch unwinding
  for a stop or a panic records no routing time at its site.

  In the module,
  `Invoke-FlynnelBackgroundScope` runs a script that way, writing its output
  or a `FlynnelBackgroundStopped` error in its place, and `-Until` takes a
  `Flynnel.StopFlag` a script raises. `Measure-FlynnelPrimitive` under a
  background plan reports the stop of its indexed primitive rather than a
  time for items it left unmapped.
- **A background dispatch stops inside a leaf.** A background or in-scope
  leaf calls its body once per `min_leaf` items, the last piece taking the
  remainder so no call has fewer than `min_leaf`, and reads the gate between
  pieces, so a stop waits for the pieces running rather than for whole
  leaves. A leaf a stop cuts records nothing at its call site. Foreground
  leaves run as before.
- **Identical bytes pinned as shared use one resident block.**
  `GpuPeer::pin_shared` and `GpuPeer::pin_bulk_shared` take xxh3-128 over
  the bytes and, when a live shared pin contains the same bytes, return its
  handle with one more holder and upload nothing; each holder unpins
  once and the block goes back with the last. While a shared block has
  more than one holder, `write_resident` and the bulk writes refuse it,
  and a sole holder's write ends the sharing. `pin` and `pin_bulk` are
  unchanged and never hash.

  On the Ryzen 9 7900X xxh3-128 hashed 44.9 to
  59.3 GB/s on one thread, against 28.8 GB/s measured for a pinned
  host-to-device copy on the RTX 5070.

  In `examples/gpu_shared_pins.rs`,
  a conjugate-gradient loop that pins its 2048 by 2048 f64 matrix, its
  right-hand side and four fresh vectors every iteration for 40
  iterations ships 97.31 percent fewer bytes with the operands pinned as
  shared (36,192,256 against 1,345,454,080), uses 202 MB of pool against
  1.55 GB, and takes 0.815 of the loop's wall time, every handle reading
  back what was pinned into it.

  The PowerShell module takes
  `New-FlynnelGpuResident -Shared`, and its rows include `Shared`.
- **Resident bytes can be computed on the device instead of shipped.**
  `GpuPeer::register_recipe` pairs a user op with a host implementation of
  the same arithmetic, and `GpuPeer::pin_recipe` returns an ordinary
  resident handle containing what the op computes from resident inputs. An
  op's first call runs both and compares every byte, and one that differs
  is refused; `recipe_residual` reports it.

  Calls then route per op and per
  power of two of their size: calls stay on a device materializing at the
  bus rate or better, and below that the host route is timed once and the
  faster route takes them. `recipe_rates` reports what a size routes by.

  In `examples/gpu_recipe_pins.rs` on an RTX 5070, on a team of 48 blocks, a
  degree-15 f64 sine pinned 512 MiB at 110.90 GB/s and an f64 square at
  209.37 GB/s against about 16.6 GB/s shipped, and a 2048 by 2048 f32
  product pinned 16 MiB at 0.35 GB/s against 0.05 GB/s on the host route,
  all with no byte differing from the host's.

  A caller whose host
  implementation cannot be a Rust closure drives a call through
  `declare_recipe`, `begin_recipe` and `finish_recipe`.
- **The PowerShell module runs user ops, waves and recipes.**
  `New-FlynnelGpuPeerConfig` takes `-UserOpsCuda` with `-UserOpsNvrtcOption`,
  or `-UserOpsPtx`, and passes that text to the driver unchanged.
  `Submit-FlynnelGpuOp -UserOp` runs an op, `Submit-FlynnelGpuWave` runs a
  slice of a wave through one, and `Measure-FlynnelGpuWaveCost` measures what
  waves cost. `New-FlynnelGpuRecipe` pins bytes a user op computes, with a
  script block doing the same arithmetic on the pipeline thread, and
  `Get-FlynnelGpuRecipe` and `Remove-FlynnelGpuRecipe` report on it and forget
  it.

- **A dispatch can be background work, which gives way to foreground
  work.** `JobPlan::in_background()` marks a plan's dispatches as
  background. Through `for_each_chunk_indexed_min_leaf` and the entries
  built on it, a background dispatch reads
  `flynnel::sched::foreground_waiting()` before each leaf, probe unit and
  split, and the first read that returns true stops it: no further leaf
  starts, the leaves already running finish, and the call returns with
  `par_iter::last_background_stopped()` returning true on the calling
  thread.

  A foreground dispatch is one from a thread outside the pool,
  with a plan not in the background, that takes the pool's workers; the
  slot it already claims is the mark, so its own path reads nothing new.
  A stopped dispatch's skipped leaves and wall time are not recorded at
  its call site, and a leaf body with long work can read
  `foreground_waiting()` itself and return early.

  In `examples/background_lane.rs` on the Ryzen 9 7900X, a foreground
  dispatch of 192 items of 200 µs that arrives while a dispatch of 2 ms
  items occupies all 24 workers takes 35.9 ms when that dispatch is a plain
  one, 6.17 ms when it is in the background, and 3.97 ms when its body
  also reads `foreground_waiting()` before each item, against 4.48 ms
  alone (medians of 16 rounds).

  Every other entry runs every leaf of a
  background plan, and background dispatches do not stop each other.

  The PowerShell module takes `Update-FlynnelPlan -Background`; a kernel
  whose background dispatch stopped writes FlynnelBackgroundStopped in
  place of its output, and `Get-FlynnelPool` has
  `ForegroundWaiting`. The native chunk runner runs a background plan as
  a foreground one, since its v1 contract returns 0 only when every
  chunk ran.

- **The PowerShell module's long and input-sized cmdlets run as jobs,
  and its commands take PowerShell's common surface.** Thirty-six cmdlets
  take `-AsJob`: the kernels over arrays, text and files, the linear
  algebra and accelerator calls, the calibration draws, the racing,
  hybrid and cross-process measurements, `Measure-FlynnelOccupancy`,
  `Compare-FlynnelVerifyChain`, `Measure-FlynnelGpuL2` and
  `Invoke-FlynnelGpuMirror`.

  A job runs the body the command runs inline
  and writes the same rows, records piped into one call run in order in
  one job, and the scheduler's notes go to the job's verbose stream.
  Every cmdlet's help links to the module reference, so `Get-Help
  <cmdlet> -Online` opens it.

  A value one parameter cannot take is
  refused while binding, as ParameterArgumentValidationError naming the
  parameter, before the command runs or its job starts: counts and
  dimensions of zero, shares above a thousand parts per thousand,
  windows outside zero to 600 seconds, costs that are not finite, NUMA
  nodes the host does not have, ring capacities and handle counts below
  one, a value that is not one of the module's rings or verify chains,
  and a wildcard pattern `-like` would refuse; a check that compares two
  parameters, or a value with a device's state, still runs in the
  command.

  The listing cmdlets take `-Skip`, `-First` and
  `-IncludeTotalCount`, and every cmdlet that changes the pool, a lever,
  the trace, a calibration setting or a GPU peer's state, reserves a
  cache allocation or opens an accelerator context takes `-WhatIf` and
  `-Confirm`, prompting for confirmation before it acts.

- **`with_backend_by_id` runs a closure on a registered backend lent
  for the call.** It returns `None` where no backend has the id and writes none
  of the backend's shared count, and a lookup the closure makes takes a
  hazard slot of its own. A backend unregistered or replaced while it is
  lent is dropped when the closure returns, unless another holder still
  has a reference to it.

  `HazardDomain::with_local` is the domain's form: it lends the
  thread's lease word for the closure and sweeps when the closure returns
  over a pointer unlinked meanwhile. `dispatch_accel` calls its
  target's backend through it; `backend_by_id` still clones, for a
  caller that retains the backend.

- **A GPU peer takes its user ops as PTX, linked by the driver with no
  NVRTC.** `GpuPeerConfig::user_ops_ptx` takes PTX built ahead of time
  with `-rdc=true` that defines `flynnel_user_op`, and the CUDA driver's
  linker joins it with a relocatable poller shipped as
  `kernels/gpu_peer_linked.ptx`, so the host needs only the driver.

  A wave op includes `kernels/flynnel_wave.cuh`, which compiles the `flw_`
  helpers into the op's own module, and `calibrate_waves` runs Flynnel's
  calibration op from the linked poller.

  The field is exclusive with
  `user_ops_cuda`, a failed link returns the linker's log, and a driver
  older than the toolchain that made the shipped poller gets the poller
  compiled by NVRTC instead, as the default path does, or a driver error
  with its refusal where the host has no NVRTC.

  The linker compiles
  the poller and the ops under a cap of 80 registers a thread, so an SM
  fits three of the poller's 256-thread blocks: measured on an RTX 5070,
  ops that run no wave link at 74 registers and wave ops at 80 with a
  stack of 192 to 240 bytes a thread.

  A round trip through the linked
  poller measured 8.5 µs for a NOP and 4.6 µs for the doorbell bench's
  user op, quiet, against 8.2 and 4.5 µs through the poller composed from
  source; the bench's `doorbell_linked_*` cells time it.

- **A call site's measured placement persists to the next process on
  the host.** Each size bucket's CPU and backend averages are stored per
  site, device and bucket in a file beside the calibration table, with
  how many seed races they include, and a bucket's first placement in
  a later process seeds from them, so a bucket stored after two races
  exploits from its first call.

  A seed race is stored on the calling
  thread, so a process that makes one call and ends leaves its race for
  the next process, which races once more and finishes the estimate, and
  a reprobe race is stored by a writer thread at most once a second.

  A located site is stored under its source location and a keyed
  one under its key; `hybrid_auto`, accelerator ops and resident mirrors
  store under the device the call ran on, and the plain `choose_placement`
  and `record_placement` under the process's active backend.

  Reading the
  host stamp no longer starts the worker pool: a copy of the crate whose
  pool has not started stamps the file from the pool's sizing rule, so a
  library linking the crate beside the module's pool seeds too.

  A site
  reset for an A/B arm never seeds from the file again, and the crate's
  unit tests use a calibration directory of each test process's own.

- **The PowerShell module's name filters take wildcards, and its drive
  supports Get-ItemProperty.** `Get-FlynnelAccelOp -Name` and
  `Get-FlynnelLever -Name` match a name containing a wildcard character as
  `-like` does, without regard to case, and their help says they take
  wildcards; a plain text matches anywhere in an operation's name and a
  lever's name exactly. `Get-ItemProperty` and `Get-ItemPropertyValue`
  read the properties of an item's object on the `Flynnel:` drive, and
  `Get-ChildItem -Depth` walks the drive one level at a time.

- **A GPU peer writes into another API's buffers and signals its
  semaphores.** `GpuPeer::import_external_buffer` maps a buffer that a
  D3D12 heap or committed resource shares through an NT handle, or that
  Vulkan exports as an opaque Win32 handle or file descriptor, as a
  `ResidentHandle`: user ops receive its address as their `block`, wide
  kernels address it through `resident_ptr`, the bulk copies read and
  write it, `submit_copy` fills it from a pool span on that span's lane,
  and `unpin` releases it, refusing while a task on it has not finished.

  `import_external_semaphore` takes a shared D3D12 fence or a Vulkan
  timeline semaphore, which `signal_external` sets to a value on the
  wide stream. `device_for_luid` and `device_for_uuid` find the device
  an exporter allocated on.

  Run on an RTX 5070 under Windows 11 against
  a CUDA allocation exported as an opaque Win32 handle, a committed D3D12
  resource, a buffer placed in a shared D3D12 heap, a shared D3D12 fence,
  and Vulkan host-visible memory with a timeline semaphore; the file
  descriptor forms compile on Linux and have not run on a device.

  The module gains `Import-FlynnelGpuBuffer`, `Import-FlynnelGpuSemaphore`,
  `Copy-FlynnelGpuResident`, `Send-FlynnelGpuSignal` and
  `Remove-FlynnelGpuSemaphore`, and `Uuid` and `Luid` on
  `Get-FlynnelCudaDevice`; `Remove-FlynnelGpuResident` releases an
  imported buffer and keeps holding one whose release was refused.

- **`cpu_info::waitpkg_runs`, and `WaitpkgRuns` on `Get-FlynnelCpuInfo`.**
  Whether CPUID reports WAITPKG and `UMONITOR`, `UMWAIT` and `TPAUSE`
  each ran once in this process without a fault. `HasWaitpkg` keeps
  reporting what CPUID says.

- **`Invoke-FlynnelAccelOp` and `New-FlynnelAccelDevice`.** One dispatch
  of the crate's batched GEMM, symmetric eigen or SVD, routed to the CPU
  implementation or the device kernel by the placement the op's call site
  measured for a batch of that size, with both sides timed and
  `MaxAbsDifference` between their results when a cold bucket races.

  A device context, the device's CUDA backend and the three ops bound to
  it, exists as long as a `Flynnel.AccelDevice` or a running call holds
  it; operands go into the backend's own device buffers for the call, so
  no device address is passed to a script and no GPU peer is needed. On a
  host with no CUDA driver the ops run on the CPU and the rows show that.

- Every ring object has `Kind`, a `Flynnel.RingKind`, which
  `Send-FlynnelItem` and `Receive-FlynnelItem` read to find its handle.

- **`Measure-FlynnelPlanRace` and `Measure-FlynnelPlanExplore` race
  candidate plans.** Every arm maps the same input with one declared
  kernel under its own plan from `-Plan`, all at once on one pool; the
  race takes the first to finish and stops each loser at the next block it
  would start, the exploration runs every arm to the end and takes the
  fastest. A `Flynnel.PlanArm` row per candidate contains its plan, when
  it started after the call began, its time, the blocks it ran and
  whether it won.

- `benches/registry_lookup.rs` times what finding a registered thing
  costs on the dispatch path: a backend by id, present and absent, a
  plan's backend with no hint, an accelerator op dispatched to its CPU
  side and a pass handler run by id, on one thread quiet and beside
  spinners on every logical processor, and from several threads at once
  through a team reused for the whole group.

- `HazardDomain::lease`, `ReaderLease`, `HazardDomain::protect_any` and
  `HazardDomain::release_reader`, for a reader slot held by a thread or
  by one guard.

- `HazardDomain::protect_local`, `HazardDomain::lease_with` and
  `ReaderSlot`, for a thread that reads a domain on a hot path: the
  thread caches where its lease publishes in a constant-initialized
  thread-local, and a read finds it with one load.
  `HazardDomain::late_reads` counts the reads that found the thread's
  lease gone at thread exit. `sched::hazard::asymmetric`, `barriers_run` and
  `barrier_failures` say which protocol the process runs and how its
  sweeps' barriers went, and `reader_fence` is the reader's half of a
  pair whose writer half is an unlink followed by a sweep.

- `Flynnel.HybridJoin` rows include `CpuStartNs`, `BackendStartNs`,
  `OverlapNs`, how long both halves ran at once, and
  `BackendOnOwnThread`, whether the backend half was passed to a thread
  other than the caller's, so a script reads the hand-off and the
  overlap rather than inferring either from wall time.

- `Flynnel.TraceEvent` rows include `ElapsedNs` off x86-64, where `Tsc`
  stays null.

- **The PowerShell module drives a running GPU peer.** 32 commands:
  built-in ops on the lanes (`Submit-`, `Wait-`, `Test-FlynnelGpuOp`,
  `Get-FlynnelGpuLane`), buffers in the resident pool (`New-`, `Write-`,
  `Read-`, `Remove-FlynnelGpuResident`, bulk by default, through a slot
  with `-ThroughSlot`), the poller, L2 persistence, device memory, waves
  created, fed, read and freed from the host, a mirrored buffer stepped
  on whichever side its call site measured as cheaper, and batched GEMM
  (exact, Ozaki, or split with the CPU), symmetric eigen, SVD, LU,
  solve and inverse, and einsum, each with `-OnCpu` for the crate's CPU
  reference.

  Every ticket, buffer, wave and mirror has its peer's
  epoch and is freed once, a lane's tickets are waited on in submission
  order, and shapes are checked before anything is sent to the device. The
  drive gains `peer\lanes` and `peer\waves\<id>`. The module census now
  passes with every public item of the crate bound or recorded.

- **`examples/gpu_peer_serial_slowdown.rs`** times one dependent chain of
  K-word multiplies on one CPU core, as one doorbell op on a single block
  and as a one-segment-per-step wave, and checks each device result
  against the CPU's; the GPU peer reference has its table.

- **`examples/gpu_peer_converge.rs`** times a Jacobi solve that runs until
  it converges: on the CPU, as one doorbell op per sweep with the host
  checking whether to go on, as one op running the whole loop, and as a
  wave on one block and on four, and checks every device solve bit for
  bit against the CPU's; the GPU peer reference has its table.

- **`examples/gpu_peer_sparse_ship.rs`** times shipping a sparse block as
  index-value pairs scattered on the device, on one block and on 16,
  against shipping the whole block, by density at 64 KiB, 1 MiB and
  16 MiB; the GPU peer reference has its table.

- `gpu_peer::linalg::bind_linalg_kernels_on` binds the three
  linear-algebra ops on a given backend, registered or not.

- `gpu_peer::hybrid::ProgramSite` prices a multi-step program over
  resident data as whole runs: one placement per run, and the run's
  total time, transfers included, recorded once.

### Changed

- **Every dependency is at its newest stable release, and the minimum
  Rust is 1.98.** wasmtime 51.0.2 (from 49.0.1, with cranelift 0.138.2),
  wgpu and naga 31.0.1, glow 0.18.0, blake3 1.8.9, libloading 0.9.1,
  memmap2 0.9.12, serde 1.0.230, serde_json 1.0.157, xxhash-rust 0.8.21
  and libc 0.2.192, with every lock file refreshed. Flynnel's own API does
  not change with them. `rust-version` rises from 1.96 to 1.98. The
  PowerShell module moves on to PoWerRuSt 1.2.0 with cargo-pwrs 1.2.0, and
  its license entries name the wasmtime and cranelift versions the lock
  now links.

- **A warm placement bucket re-probes on a budget of its own time.**
  `CallSiteState::choose_placement` raced both sides on every 32nd call of
  a warm bucket whatever its two estimates were, and a race waits for the
  slower side, so a backend many times slower than the CPU added about
  1/32 of its own time to every call.

  It now races on every 32nd call
  times the slower side's estimate over the faster side's, rounded up, so
  a re-probe costs about 1/32 of the bucket's own time at any ratio, and
  two equal sides race on every 32nd call as before.

  Measured before the
  change in a program that places a scan between the cores and a backend,
  on Windows 11 with a Ryzen 9 7900X: a no-match scan the cores finish in
  0.148 ms, with the backend side at 10.70 ms, ran 0.48 to 0.52 ms through
  the placed route, and over its matrix the cores alone beat the placed
  route in 37 of 80 rows built with one codegen unit and 59 of 80 built
  for the native processor, by up to 45 and 50 times.

- **`for_each_chunk_indexed_min_leaf` compiles its dispatch once for the
  whole program.** The function is generic over the caller's item type and
  closure, so every call site compiled its own copy of the site record,
  the routing record, the probe and the bisect. The dispatch now runs in
  one function that is not generic: the scheduler cuts a slice of
  zero-sized units, and each leaf finds the caller's items through its
  first index and count. Each call's site record still comes from the
  caller's source location.

  Measured in a program that calls it from many
  sites: its binary, built with one codegen unit, went from 40,885,248 to
  17,956,864 bytes, and no cell of its timing set was slower over 11
  rounds.

- **The census checks every binding surface, re-exports and statics
  included.** `pwrs/src/bin/census.rs` takes `--surface pwrs`, the
  module and the default, `--surface python`, the package, or `--surface
  c`, the C ABI, each with a table of its own (`pwrs/census.toml`,
  `py/census.toml`, `capi/census.toml`) and the same six reasons. The
  package's bound items come from `flynnel.__binds__`, and the C ABI's from
  the table in `capi/src/binds.rs`, which capi's `binds` example prints;
  both match exactly by crate path.

  An item that a public module re-exports
  with `pub use` out of a private one is checked at the re-export's path,
  such as `crate::kernels::map`, with a re-exported type's methods beneath
  it, and `pub static` items count as public items. A `pub use` naming
  nothing the census collects is listed.

- **A wave whose team is one block enters no barrier at a slice's start
  or around a rebalance.** A generation's end already skipped the
  barrier and the wait for the others for a team of one; the coupled
  slice's first barrier, the rebalance's wait for the others and its two
  barriers now skip them too.

  A team of one therefore records no barrier
  wait at those sites, so the span's barrier wait and start skew figures
  of a one-block wave whose ops enter no barrier of their own, and the
  wave calibration's `start_skew_ns` at a width of one, read 0.

- **A process's first dispatch no longer spins for the counter's rate.**
  The rate is read over the pool's own start, on the thread that starts
  it, and stored before a dispatch can run, where every worker that
  flushed leaves before the first store spun three rounds of 1 ms each.
  A first read with no pool behind it spins 100 µs.

- **A pool's start no longer measures the K_gating winner in every
  process.** A stored dispatch profile includes the winner, and the first
  `KGating::Auto` a process resolves reads it from the host's calibration
  table, so `LAYOUT_VERSION` rises to 13 and every host measures once
  more.

  A worker's stealer table and peer lists are one shared read-only
  copy of each, where every worker and external slot had its own. Every
  ring of a pool is carved from one zeroed allocation, so a start touches
  none of them and a ring's pages fault in on the thread that first
  pushes to it.

- **The global pool starts without a lock, off the caller's thread.**
  First callers that meet each build a pool, one compare-and-swap
  publishes, and the published pool's release spawns one worker per NUMA
  node, runnable at once, which starts the others. Every caller gets the
  pool at once, and a dispatch that arrives before the workers are up
  queues and runs as they come.

  A caller whose pool was not published
  drops it having started no thread. A worker that cannot be started
  leaves the pool narrower and reports it, and a pool whose first worker
  cannot be started says it has no workers.

- **Nothing waits on a set-once value.** Environment
  switches, CPU and device probes, the topology tables, time origins and
  thread handles are in lock-free set-once cells: first callers that
  meet each work the value out, the first stored value is used, and a read is
  one load.

  The I/O pool is built the same way, and a pool that is not
  published shuts its own workers down as it drops. The split observer
  starts once, and a caller that meets its start goes on. The module's
  delegated calls share a queue built the same way, and a call that
  meets the owner thread's start queues for it.

- The backend registry hashes an id with a multiply-shift hash and
  starts its probe at the hash's top bits, which every word of the id
  has mixed.

- **The module's text cmdlets accept an empty `-Text`.**
  `Search-FlynnelText` finds no match in it, `Measure-FlynnelTextCount`
  measures zero bytes, lines and words, `Split-FlynnelText` splits it into
  one empty piece or, with `-NoEmpty`, none, and `Update-FlynnelText`
  rewrites it as an empty text, whether it is named or piped. Each refused
  it at binding before. A null `-Text` is still refused.

- **The PowerShell module is built on PoWerRuSt 1.0.0 with cargo-pwrs
  1.0.0.** In Windows PowerShell 5.1 it shares a session with other
  modules that cargo-pwrs 1.0.0 built, in either import order, and not
  with one built by cargo-pwrs 0.8.0 or earlier: whichever of the two is
  imported second fails with a `TypeLoadException`, and the first keeps
  working. PowerShell 7 imports them together in either order.

  Its gallery listing takes its paragraph and its tags from the manifest's
  own description and tags, while the package still has the registry's one
  line and five keywords.

  The pack dry run packages the joined Windows
  and Linux folder with `cargo pwrs publish --release --folder <folder>
  --dry-run`, which refuses a platform whose build record is not a
  release build, names a placeholder, links a crate without its license
  text, or requires CPU features the manifest does not declare, so both
  platforms are built for packing at the x86-64 baseline.

- **The PowerShell module writes the scheduler's notes on its commands'
  verbose stream, never on standard error.** Importing the module
  installs a notice sink that stores each note, from any thread, on a
  lock-free stack.

  Every command writes the notes collected since the last
  command as `Flynnel noted: <note>` when it starts and again as it
  returns, so `-Verbose` on the command whose work raised a note shows
  it. A command run without `-Verbose` takes the notes and writes none of
  them, and a note raised after `Remove-Module` waits for the first
  command after the next import. A session that imported the module no
  longer prints lines such as the host-dispatch calibration note on its
  console.

- **A doorbell op on a block team costs about what it costs on one block,
  and an op on one block costs less.** Rank 0's thread 0 alone reads the
  lane's ring, which is in host memory: one round trip for the stop flag,
  the lane's generation and `head`, one for the slot's descriptor. A user
  op on a team is passed to the other ranks through a team record in device
  memory, where each rank also records its arrival, so they read nothing
  from host memory to take a slot.

  On Windows 11 Pro on an AMD Ryzen 9
  7900X with an RTX 5070, a user op that does nothing took 3.9 us on one
  block and 5.6 to 5.7 us on teams of 2 to 32 blocks, where it took 18.0,
  37.0, 71.7, 149.3, 305.8 and 623.7 us at 1, 2, 4, 8, 16 and 32 blocks;
  the doorbell bench's round-trip cells at one block took 0.22 to 0.70 of
  their time before.

  The serial example's wave step takes 1.04 to 1.25 of
  its time before and its block step 1.003 to 1.006 at K = 4 and 8: its
  loops compile differently in the kernel the poller is composed into.
  The poller kernel takes two more parameters, the team records and their
  stride, and `kernels/gpu_peer.ptx` is regenerated.

- `examples/gpu_peer_sparse_ship.rs`'s scatter op and
  `examples/gpu_peer_generation_barrier.rs`'s probe read their arguments
  on one thread a block and share them through shared memory, as the
  wiki's guidance for user ops now says. The 16-block scatter at 64 KiB
  takes 34 to 51 us where it took 190 to 209, and the probe's
  generation-0 wait at 16 blocks 24 us where it took 204 to 211.

- **A wave generation costs less, most of all on one block.** The wave
  helpers fence at device scope: every word a wave uses is in VRAM, the
  host reads the span only between slices, and the poller fences at
  system scope before it retires the slot. A wave on a team of one block
  no longer arrives at its own barriers, and each block publishes a
  generation's length only when it is the longest that block has seen.

  On Windows 11 Pro on an AMD Ryzen 9 7900X with an RTX 5070, a
  generation of 32 push-only segments took 0.70 of its time before on
  one block, 0.85 to 0.89 on four and 0.93 on 16; the serial example's
  wave step 0.70 to 0.96 up to K = 64; the convergence example's waves
  0.70 to 0.99.

  Slower: `calibrate_waves`' rebalance copy cost per id at
  four blocks 1.012 of before, the sparse example's 64 KiB slot arm at
  0.5 percent density 1.006, and the convergence example's loop in one
  op 1.001 to 1.002 at n = 64 to 512, whose loops compile differently in
  the kernel the helpers are composed into.

- **The GPU peer's resident pool is generic compressible memory where
  the device supports it, up to 256 MiB; a larger pool only with
  `GpuPeerConfig::compress_large_pool` (`-CompressLargePool` on
  New-FlynnelGpuPeerConfig).** On an RTX 5070 compressible memory read
  zero contents 1.46 to 2.44 times faster, and random contents as fast
  as plain memory up to 256 MiB and 5.3 to 6.5 percent slower at 384 and
  512 MiB. `GpuPeer::pool_compressed` and Get-FlynnelGpuPeer's
  PoolCompressed say which; a failed step of the allocation falls back
  to plain memory with a notice.

- **A park starts on the kernel park on every host, and no wait gives
  the monitor up for the process.** On a WAITPKG host the parker started
  on `UMWAIT` unraced; the wait controller now races it against the
  kernel park, as it races MONITORX. A parker's monitor wait whose first
  four arms come back inside 50,000 cycles ends that wait in the kernel
  park and nothing more: the process-wide verdict that, after eight such
  waits, kept every later wait from trying is gone, and `monitor_doubts`
  counts them.

- **A WAITPKG wait that replaces a spin sleeps in `TPAUSE` where
  `UMONITOR` does not arm.** The latch rung, the foreign caller's slot
  latch, the backend spin phase, the URD thief and the `spin_monitor`
  idle round judge their first `UMWAIT` arms: one that ran to its
  deadline or the operating system's limit stayed armed, and four that came
  back early with the line unchanged inside 50,000 cycles move the rest
  of that wait to `TPAUSE` slices, each as long as the wait has run and
  cut at its deadline.

  A MONITORX wait in those places re-arms through
  its span as before: `MWAITX` counts units no CPUID leaf sizes, half a
  TSC cycle on a Ryzen 9 7900X, so a short arm that stayed armed cannot be told
  from one that never armed.

- **An uncontended call through the TPU JAX bridge makes no thread
  hand-off.** A caller that finds the pipe free takes it with one
  compare-exchange and makes its own exchange; one that finds it held
  queues for the thread that owns the bridge, and waits on a reply slot
  of its own rather than a std channel.

- `benches/jax_bridge_transport` times the fast path beside the owning
  thread alone and a held lock in one process, and `JAX_TRANSPORT_ROTATE`
  sets the order the three run in. `JAX_TRANSPORT_TRACE=1` adds a line
  per cell with the gaps the pipe was idle between round trips, split by
  whether the owning thread or a caller made the next one.

- **A hazard reader publishes with a relaxed store where the host has a
  process-wide memory barrier.** A sweep runs the barrier before it
  reads the published slots: FlushProcessWriteBuffers on Windows,
  membarrier on Linux for x86-64 and aarch64 and on FreeBSD 14.1 and
  later; elsewhere every publish stays SeqCst. A sweep whose barrier
  fails frees nothing and counts the failure. The backend,
  accelerator-op and pass registries find each thread's slot with one
  thread-local load.

- A hazard domain's reader slots are each in a 128-byte block of their
  own, so readers on different cores write no line between them. A
  dispatch keeps its accelerator op published for its whole run where it
  held a reference count every dispatching thread wrote, and an op
  unregistered while its dispatch ran is dropped as that dispatch
  returns. A guard's clear is a release store.

- A kernel's per-block range is held by a flag per range rather than a
  lock per range. A second take of a range already held panics naming
  the block, which the lock absorbed.

- `benches/notify_hub`'s load arm spins on all but two logical
  processors, so its cells read the hand-off under contention rather
  than the time the measured threads spend off every processor.

- Three tests that read parallelism from timing now read it from what
  the scheduler did. `pipeline_actually_overlaps_stages` asserts that
  two stages' recorded spans intersect, the two `min_leaf` contracts in
  `consumer_reported_contracts` assert the leaves the entry cut, and the
  module's hybrid join test asserts `BackendOnOwnThread`. Each prints the
  wall time, thread count or overlap it used to assert. All three pass
  with every logical processor spinning, where the timed forms failed;
  with every processor busy the join's two CPU-bound halves ran one
  after the other in two of four loaded runs, on two threads each time.

### Deprecated

- **`sched::sleep::monitor_wait_held`.** No wait gives the monitor up for
  the process any more, so it is always true. `monitor_doubts` counts
  the waits that found the monitor not staying armed.

### Removed

- **The GPU peer's timed lock and its atomics probe.**
  `GpuPeer::timed_lock_acquire` and `timed_lock_release`, the
  `gpu_peer::timed_lock` module, `calibration::calibrate_with_prior` and
  `calibration::derive_delta_ns`, `CalibKernels::fischer` and
  `cas_probe`, `PeerRegion::load_i32` and `store_i32`;
  `PeerCalibration`'s `delta_ns`, `timed_lock_ok`, `sys_atomics_ok`,
  `lock_cpu_contended` and `lock_gpu_contended`; `layout`'s
  `HDR_DELTA_OFF`, `HDR_FISCHER_*`, `FLAG_TIMED_LOCK_OK` and
  `FLAG_SYS_ATOMICS_OK`; `calibration_store`'s `ACCEL_TIMED_LOCK_OK`,
  `ACCEL_SYS_ATOMICS_OK` and `AccelCalibration::delta_ns`, with
  `AccelCalibration::new`'s margin argument; and the `DeltaNs`,
  `TimedLockOk`, `SysAtomicsOk`, `LockCpuContended` and
  `LockGpuContended` columns of `Flynnel.GpuPeer`.

  No protocol the peer
  runs needs either: every word the CPU and the GPU share has one
  writer, and the blocks of a team meet through device-scope atomics.
  `GpuPeer::init` runs neither the lock's contention self-test nor the
  CAS conservation probe.

  On Windows 11 Pro on an AMD Ryzen 9 7900X with
  an RTX 5070, an init that calibrates in full went from a median of
  83.3 ms to 59.6 ms, 60 inits a side with the two builds' runs
  interleaved. The stored calibration record keeps its layout, with the
  margin's field and the two flag bits unassigned.

## 0.6.0

This release is the `flynnel` crate. The PowerShell module in `pwrs/`
is described below where it changed and is not published with it.

### Known problems

- **An idle `IoPool` can read as every worker busy.** On a host where
  the scheduler's wait controller settles on MONITORX, which AMD
  processors offer, each idle `IoPool` worker waits in that
  instruction, and the operating system counts a thread in a monitor
  wait as running. On a Ryzen 9 7900X an idle pool of 24 workers used
  processor time equal to all 24 for the whole of a 50 ms window in
  most runs. The workers are waiting rather than computing, but the
  pool shows as fully busy and keeps its processors out of deeper idle
  states.

- **The PowerShell module's text commands are slower on about 1 MiB of
  text than before its kernels moved into the crate.** Counting,
  search, split, replace and case mapping over 15 to 16 blocks of
  64 KiB take 1.10 to 1.50 times as long, measured on Windows in both
  shells; on larger texts they run at 0.96 to 1.14 of the earlier
  time. The crate's text kernels cut a text into 64 KiB blocks, where
  the module's own kernels cut it into four chunks a worker; 16 KiB
  blocks were slower still on a 64 KiB text.

- **Off x86-64 the trace ring's timestamps record no time.** Every event
  records a value near zero, so a trace dumped with `FLYNNEL_TRACE` on
  those targets does not order its events in time. x86-64 reads the
  time-stamp counter and is unaffected.

- **Three tests can fail on a host whose processors are all busy.**
  `sched::hybrid::tests::pipeline_actually_overlaps_stages`,
  `min_leaf_one_keeps_a_heavy_batch_parallel_at_both_sizes` in
  `tests/consumer_reported_contracts.rs`, and the PowerShell module's
  check that Measure-FlynnelHybridJoin's halves overlap each assert
  wall time or observed parallelism, and under saturation they can fail
  although the scheduler did what they guard.

- **The tpu_jax bridge costs more per call at low concurrency.** Its
  callers share the bridge's pipe through a thread that owns it. On a
  Ryzen 9 7900X against an echo child that costs 41 us more per call
  than a lock held across the call with one caller on an idle machine
  (189 us against 147 us), 16 us more with two, and nothing measurable
  from 24 callers on.

### Future enhancements

- A park for pool and hub workers that never uses a monitor wait, so an
  idle pool reads as idle.
- A text block sized by the input, 64 KiB blocks up to 256 KiB of text
  and 16 KiB blocks beyond, to remove the slowdown on medium texts.
- A real clock for trace timestamps off x86-64, in nanoseconds.
- Tests that check overlap and splitting directly rather than through
  wall time, so they pass on a saturated host.
- In the PowerShell module: the GPU peer's lanes, waves and resident
  and wide operations; invoking a registered accelerator operation from
  a script; racing candidate plans over a declared kernel; and
  publication to the PowerShell Gallery.

### Changed

- The PowerShell module's notices quote a license text for every crate
  its library links. Seven crates of the wasmtime repository ship no
  license file in their packages at the versions wasmtime 49 brings:
  cranelift-assembler-x64 and cranelift-bitset 0.136.1, and
  pulley-interpreter, wasmtime-internal-component-util,
  wasmtime-internal-core, wasmtime-internal-jit-debug and
  wasmtime-internal-jit-icache-coherence 49.0.1, each licensed
  `Apache-2.0 WITH LLVM-exception`. The module supplies that
  repository's license, as the wasmtime 49.0.1 and cranelift-codegen
  0.136.1 packages ship it, from `pwrs/licenses/wasmtime-LICENSE.txt`
  under `[package.metadata.pwrs.license-files]`, so cargo-pwrs 0.2.3
  builds the module naming no crate without a text.

- The twenty constant-size `chunks_exact` calls clippy 1.98's
  `chunks_exact_to_as_chunks` names read through `as_chunks` instead,
  whose chunks are arrays, so a value is read with `from_le_bytes(*c)`
  and no index: `gpu_peer::hybrid::add1_f32_cpu`, `gpu_peer::linalg`'s
  f64 and i32 readers, five tests and eight examples.
  `flynnel_ring_composed`'s tests take their producers and consumers
  with `std::mem::take`, as 1.98's `drain_collect` suggests, so the crate
  is clippy-clean under 1.98.

  `benches/byte_chunks.rs` times each of the three production loops as
  three arms in one process: the `chunks_exact` form, the `as_chunks`
  form, and the `chunks_exact` form again as the control, back to back
  from an arm that rotates by process, quiet and beside threads
  spinning on half and on all of the logical processors, at 1,000,
  100,000 and 1,000,000 values.

  Six processes a machine, two at each
  starting arm, 27 cells each: on the Ryzen 9 7900X, the Ryzen 7 2700
  and Ubuntu 24.04 in a 16-processor virtual machine on a Ryzen 7 5700G
  the `as_chunks` form is slower in none and faster in none, and every
  cell is inside its control's range.

- The declared kernels run each block at the highest x86-64 level the
  CPU offers, so a library built for the x86-64 floor, SSE2 alone, runs
  them with AVX2 or AVX-512 wherever the CPU has them. A job records a
  level when it is made, and each block runs through one of three
  `#[target_feature]` functions, for x86-64-v2, -v3 and -v4, or as built
  at the baseline.

  A kernel whose loop can use a wider level implements
  the crate-private `Block` trait with its block marked
  `#[inline(always)]`, and so are the helpers in that loop, so its body
  compiles inside each level's function: the map, zip and reduction
  kernels and the histogram have AVX2 and AVX-512 copies, and the running
  total, the dot product and the sort have per-level copies that preserve
  their serial order of arithmetic.

  The text search, split, replace and
  case mapping, the file kernels and hashing spend their time in I/O or
  in code built outside the crate, and run one copy at every level.

  The level is the highest whose every extension the CPU reports with the
  operating system's state for it, read once per process and capped by
  `PWRS_CPU_MAX` as PoWerRuSt caps it (`x86-64`, `x86-64-v2`,
  `x86-64-v3` or `x86-64-v4`; `native`, empty or unset is no cap).

  Every result that is not a NaN is the same bits at every level: no
  level contracts a multiply and an add or reorders floating-point
  arithmetic, and the tests run every array, text and file kernel at
  every level the CPU offers and compare the bits, the array kernels
  over signed zeros, infinities, NaNs, subnormals and halves.

  A NaN
  result is a NaN at every level, its sign and payload unspecified, as
  Rust specifies for floating-point arithmetic: Round can keep a
  signaling NaN at the baseline, where the C runtime rounds it, and
  quiets it from x86-64-v2 up, where it rounds inline; two NaNs meeting
  in a zip's addition or multiplication, or in a mean, a variance or a
  dot product, can leave either one's payload from x86-64-v3 up.

  Zip's Min and Max now take the right operand first, `right.min(left)`
  and `right.max(left)`. Written the other way, AVX2 code stored each
  block through a masked store that Zen runs 1.4 to 1.6 times slower than
  the baseline's blend; this order blends in registers at every level.
  The two orders give the same results except for which zero a +0 and -0 pair
  gives and which of two NaNs survives, so `kernels::REVISION` is 2.

  Measured with `benches/kernels.rs` before and after, a second file of
  the base build as the copy, six rounds in rotated order, one process a
  run, every cell quiet and beside a spinning thread on every logical
  processor; no cell of any row was slower with every run separated, and
  the copy arm separated in none.

  On the Ryzen 9 7900X a build for the
  host moved no cell, and a floor build ran 8 of 28 cells faster: the
  square root at 0.46 to 0.48 of the base, the counted reduction at 0.41
  to 0.58, the histogram at 0.64 to 0.71, and zip's Min and Max under
  load at 0.68 and 0.62.

  On Ubuntu 24.04 in a 16-processor virtual
  machine on a Ryzen 7 5700G a floor build ran 13 of 28 faster: the
  square root at 0.51 to 0.53, the clamp at 0.62 to 0.71, zip's Min and
  Max at 0.59 to 0.84, the counted reduction at 0.47 to 0.69; an
  x86-64-v3 build there ran zip's Min and Max faster and no other cell,
  at 0.68 and 0.70 quiet and 0.36 and 0.41 under load. On the Ryzen 7
  2700 a floor build separated no cell either way.

  The per-level timing,
  every level against the baseline timed again as the control in one
  process, puts zip's Min and Max at x86-64-v3 at 0.49 to 0.61 of the
  baseline under load and 0.82 to 0.93 quiet on the 7900X and on the
  virtual machine.

- The PowerShell module is built on PoWerRuSt 0.2.3, from 0.2.0, by
  cargo-pwrs 0.2.3, and PoWerRuSt, pwrs-macros and pwrs-sys are all at
  0.2.3 in its lock. A class whose constructor refuses, such as
  `[Flynnel.IoPool]::new(0)`, throws and the host goes on, as it did on
  0.2.0; 0.2.2, whose finalizer ended the process on such an object, is
  skipped.

  What it costs: on the Ryzen 7 2700, Measure-FlynnelTextCount run
  serially over one large text takes 1.177 times as long as on 0.2.0
  under PowerShell 7 and 1.100 times under Windows PowerShell 5.1, each
  against a second copy of the 0.2.0 module at about 1.0. The cost grows
  with the text, about 10 to 12 percent a character from 71,000
  characters up, and a short call costs what it did; it is in
  PoWerRuSt's reading of a string argument.

  The same comparison on the
  Ryzen 9 7900X and on Ubuntu 24.04 in a 16-processor virtual machine on
  a Ryzen 7 5700G separates nothing.

  PoWerRuSt's string conversion timed
  alone, both releases linked in one process with a second 0.2.0 as the
  copy: a 25-character call reads 3.1 to 9.9 percent slower on the
  7900X in every run against copies of 0.958 to 0.981, and no slower on
  the 2700; 40,000 and 160,000 rows read no slower on the 7900X and, on
  the 2700, above the copy in two of three runs at 160,000 rows (1.030
  and 1.085 against 1.022).

- Every dependency requirement names its newest stable release, written
  in full: blake3 1.8.7, cudarc 0.19.10, libc 0.2.189, libloading 0.9.0,
  memmap2 0.9.11, rayon 1.12.0, serde 1.0.229 and serde_json 1.0.151,
  and in the PowerShell module blake3 1.8.7, serde_json 1.0.151 and syn
  3.0.6, which the census tool parses the crate with. Both lock files
  take the newest compatible releases. The census reads the same crate
  under syn 3 as under syn 2, 111 files, 104 modules and 1,541 public
  items, and the module's suites pass under Pester 6.2.0 as under 5.7.1,
  653 tests in each shell.

  The CUDA launch path, measured against the build before it on both
  hosts with a card: one kernel launched back to back on one stream for
  a window, once with a scalar argument and once with a device buffer,
  with no load and beside threads spinning on half and on all of the
  logical processors, at 16, 512 and 4,096 work-items, a copy of the
  earlier build as every cell's floor, six trials a cell.

  In 60 cells no
  interval is below its copy's. The medians run 0.789 to 1.122 on the
  7900X's RTX 5070 (copies 0.778 to 1.074) and 0.794 to 1.202 on the
  2700's RTX 3070 (copies 0.686 to 1.173); two are under their copy's
  interval, both in a quiet window, 0.980 at 16 work-items on the 7900X
  and 0.997 at 4,096 on the 2700, and two over.

- The WebAssembly backend runs on wasmtime 49.0.1, from 25.0.3, with the
  same `cranelift` and `runtime` features. The crate's lock moves
  wasmtime's tree with it; what stays behind the newest stable in that
  lock is each pinned by a dependent at its own newest release, most of it
  by wasmtime 49 itself.

  wasmtime 49's untyped `Func::call` builds the function's type from the
  engine's shared type registry on every call, taking the registry's
  lock and its reference counts, where 25 borrowed it from the store.

  Timed in one process with both releases linked and a second 25 as the
  copy, the untyped call went from 83 to 161 ns on Ubuntu 24.04 in a
  16-processor virtual machine on a Ryzen 7 5700G, from 68-84 to 105-114
  ns on the Ryzen 9 7900X and from 122-164 to 255-291 ns on the Ryzen 7
  2700 (ranges over three runs), and the backend's dispatch path over it
  from 133 to 200 ns on the virtual machine and from 273-344 to 392-479
  ns on the 2700.

  The backend now reads each kernel's parameter types and result count
  once, when it instantiates the kernel, checks every dispatch's
  argument count and types against them itself, refusing a mismatch
  with the same errors as before, and calls the kernel through
  `Func::call_unchecked` over at most 16 stack slots, with no allocation
  per dispatch. `call_unchecked` itself reads about 27 ns under either
  release on the virtual machine, 20 to 26 ns under 49 on the 7900X, and
  35 to 54 ns under 49 against 47 to 59 under 25 on the 2700.

- The classifier tick publishes its window readers with plain loads and
  stores. It updated the extremes and counts behind
  `window_cv2_range_per_mille`, `window_wall_cv2_range_per_mille`,
  `window_oncore_cv2_range_per_mille`, `window_ticks` and
  `window_oncore_ticks` with `fetch_min`, `fetch_max` and `fetch_add` on
  every tick, each a locked read-modify-write and on x86 the first two a
  compare-exchange loop.

  It now reads each extreme and stores only when
  it moves, the way it already updated its snapshot of the counters. Two
  ticks that overlap can each store over the other, so under overlap a
  count can miss a window and an extreme can miss the window that set
  it. No scheduling path reads any of them.

  Measured by `examples/throughput_under_load`, each trial running the
  change, the build before it, and that earlier build again from a
  second file, the three taking the six orders in turn, so the earlier
  build over its own copy is each cell's floor.

  Against the build before
  the change, 18 trials at 16 and 512 reps, quiet and under load, on a
  24-thread Ryzen 9 7900X (beside other builds in most trials), Ubuntu
  24.04 in a 16-processor virtual machine on a Ryzen 7 5700G, and a
  16-thread Ryzen 7 2700: every cell's median ratio
  is inside the 95 percent interval of its copy's, the ratios running
  0.970 to 1.052 on the 7900X, 0.923 to 1.097 on the 5700G and 0.938 to
  1.062 on the 2700, against copies of 0.971 to 1.051, 0.901 to 1.143
  and 0.946 to 1.071.

  Against the build without the window readers, 36
  trials at 16 reps, quiet: 1.0044 [0.9856, 1.0160] on the 7900X (copy
  0.9954); on the 5700G, whose processes land at one of two levels,
  1.002 within the lower and 0.990 within the upper (copy 0.988 and
  0.976); on the 2700, 0.9665 [0.9343, 1.0289] (copy 0.9753 [0.9316,
  1.0307]), where with the locked read-modify-writes the readers had
  leaned 1.5 to 2.7 percent slower over five runs.

- The module's kernel cmdlets run the crate's own jobs from
  `flynnel::kernels` (see Added). Each resolves its managed input, builds
  its kernel's job, dispatches the job's blocks on the pool through
  `for_each_chunk_indexed_min_leaf`, the entry `flynnel_run_chunks_v1`
  runs a native caller's chunks on, and writes the result as the
  module's own classes. Each cmdlet's dispatch is a call site of its
  own, so what the pool measures from one kernel's leaves never sets
  how another kernel's blocks are dispatched. Every class, cmdlet and
  parameter keeps its name and shape.

  A result now depends on the input alone. The kernels cut their input
  from its length rather than into four chunks a worker, and fold in
  block order, so Sum, Product, Mean, Variance, DotProduct and PrefixSum
  move once in their last bits and from then on return the same bits on
  every host and under every `-Plan`. A plan now governs only how the
  blocks are dispatched.

  Measure-FlynnelReduce, and Get-FlynnelHistogram when it finds its own
  bounds, ran on `reduce_chunks`, which times no leaves. The entry every
  kernel now runs on times them, as the other kernels' entries did, so
  their leaves enter the process-wide leaf statistics: Get-FlynnelLeafStat
  counts them, and a plan with no call site reads them to determine
  whether to use the SMT siblings.

  ToLower splits text only right after an ASCII whitespace byte. The
  standard library lowercases a capital sigma to a final or a medial
  sigma by the letters on both sides of it within the string it is
  given, and the cut on any character boundary put pieces beside sigmas,
  so Greek text lowercased differently with the worker count. It now
  lowercases as the whole string does.

  Clamp refuses a NaN bound with `FlynnelArgument`, "Min and Max must be
  numbers, not NaN". `f64::clamp` panics on one, on a worker.

  Get-FlynnelReducePath reads the path of Measure-FlynnelPrimitive's
  `reduce_chunks` fold. No declared kernel runs on `reduce_chunks` now.

- Sort-FlynnelArray is Invoke-FlynnelSort, alias Invoke-FlySort. Sort is
  not one of PowerShell's approved verbs, so every plain
  `Import-Module Flynnel` warned twice about it; Invoke is the verb
  Invoke-FlynnelMap and Invoke-FlynnelZip already take. Sort-FlynnelArray
  and Sort-FlyArray remain aliases, so a script that calls either runs
  unchanged. `kernels::DESCRIPTORS` names the new cmdlet; the kernel and
  its results are unchanged, so `kernels::REVISION` is not raised.

- The crate, the PowerShell module and the wiki are spelled in US
  English throughout, and three public names are respelled with them:
  `CancelToken::is_canceled`, `CallSiteState::stabilize_seed_depth`,
  and the `CanceledEarly` property of Flynnel.RaceArm and
  Flynnel.RaceOutcome, each of which had the British spelling. No alias
  has the old spelling, so a caller takes the new one; what each does
  is unchanged. The `parker_wait_strategy` bench's groups are
  `parker_neighbors_*` and `parker_idle_neighbors_*`, with a
  `neighbor_work` cell, so a Criterion baseline saved under the British
  spelling does not compare.

- `external_dispatch`'s documentation says what the caller does: it
  passes the join to a worker, spins for the plan's budget, then parks
  until the latch sets, and runs none of the join's work itself.

- The parker records what it did, under `FLYNNEL_TRACE=1`. `ParkEnter`
  (kind 14) on every park, payload the strategy it used (0 kernel
  park, 1 WAITPKG, 2 MONITORX) plus 16 when that park is one half of a
  controller probe and is therefore being timed. `WorkerWake` (8) on a
  sampled park, payload that wake's cost in nanoseconds. `WaitSwitch`
  (15) when the controller moves, payload the strategy now in use.

  The strategy is recorded per park rather than read from the controller
  afterward, because the controller reports where it ended up and a run
  that switched partway through looks from its report exactly like one
  that started there.

  None of the three has yet been observed to fire. The one trace taken
  produced 110,458 rows over 201 dispatches with no park event among
  them: `examples/trace_dispatch` dispatched back to back and no worker
  went idle long enough to park. Its fourth argument is now a gap in
  milliseconds, applied between dispatches and once more before the
  timed call, which is the condition under which these events have
  anything to record. A run at gap zero still records none.

- The park path reads the trace switch before it builds the payload.
  Rust evaluates arguments before the call, so passing the payload to
  `trace::emit` computed it on every park and discarded it inside when
  tracing was off.

  Measured by `examples/trace_predicate_cost` on Ubuntu 24.04 in a
  16-processor virtual machine on a Ryzen 7 5700G,
  five cells interleaved in one process, 500,000,000 calls a cell, seven
  repeats, the control interleaved with the rest and its span across its
  own repeats printed as the run's resolution floor. Nanoseconds over
  that control, on the two runs of six that passed their own readability
  test:

  quiet, control 0.5958 ns at a 2.11 percent spread, floor 0.0126 ns -
  payload alone 0.5603, whole emit 1.2316.

  loaded at 8 spinners on 16 cores, control 1.8348 ns at a 4.00 percent
  spread, floor 0.0734 ns; payload alone 0.4705, emit with the payload
  passed as an argument 1.2533, emit with the switch read first 0.1299.
  The difference between those last two is 1.1234 ns a park, against a
  floor of 0.0734.

  The other four runs declared themselves unreadable on control spreads
  of 45.46, 76.70, 79.96 and 62.51 percent and are not quoted. An
  earlier batch was unreadable for a different reason, a control sampled
  only at the run's two endpoints while every other cell was
  interleaved, which put the one cell everything is subtracted from on
  the extremes of the warm-up curve.

- `FLYNNEL_LEVER_ALLOWED_WIDTH` defaults on. A plan's worker count is
  capped by the CPUs the process may use at that moment, re-read every
  250 ms, so a process whose affinity mask or cgroup quota narrows after
  the pool is spawned stops chunking for threads that cannot get a
  core; `tests/affinity_follows_process_mask.rs` checks that on Linux,
  FreeBSD and Windows.

  Its price is the re-read on a host whose mask
  never changes, measured twice paired by trial on a 24-thread
  bare-metal box at 4096 reps of uniform work over 40 trials with no
  setting moving between the arms: 1.0006 at a 0.13 percent bound
  over 40 clean pairs, retained 1.0005 at 0.17, control 1.0000 at 0.10,
  on the code that ships; and 1.0000 at 0.15 over 23 clean pairs,
  retained 1.0014 at 0.21, control 1.0000 at 0.30, on a tree whose
  Windows probe was still `available_parallelism`.

  Off restores the
  shipped sizing, the arena's spawned width whatever the host allows.

- `FLYNNEL_LEVER_ONCORE_SPREAD` is documented as a correctness lever and
  includes its measured price. It swaps the classifier's input from wall
  time to the thread clock, which excludes descheduled time, so what it
  changes is proportional to how much descheduling a host does: the
  measured class differs between its two arms in 29 trials of 40 on
  Ubuntu 24.04 in a virtual machine, 6 of 40 on FreeBSD in another on
  the same Ryzen 7 5700G, and 1 of 40 on bare metal. A
  host that does not deschedule has nothing for it to correct.

  Its cost, every figure an upper bound rather than a resolved
  difference: 0.9978 at a 0.22 percent bound on a 24-thread bare-metal
  box over 32 clean pairs of 40, control 0.9988 at 0.38, and 1.3 to 1.9
  on the Ubuntu virtual machine.

  That cell was read twice. An earlier
  rotation gave
  0.9964 at 1.90 over 7 pairs while an unrelated process occupied a core
  continuously, putting the box's idle floor at 1.81 cores against the
  harness's 1.4-core gate, so most trials were dropped for a condition
  none of them caused. The difference between the two bounds is the
  floor, not the lever.

  On that virtual machine at an 8 second window
  over 40 trials it reads 0.9814 at a 2.52
  percent bound in the trials where the class moves and 0.9872 at 4.34
  where it stays: about the same either way. An earlier reading at a 2
  second window put those at 1.0000 and 0.9759 and suggested the routing
  change paid for the bracket; the longer window cut the bound from 6.44
  to 2.52 and reversed the ordering, so that was noise.

  No speed-up is claimed, and the reason is structural. Four cells were
  screened on bare metal for one where the class could move at all
  (reps 4096 uniform, 4096 irregular, 8192 and 16384), and none did.
  `classify_observed` returns `PortBound` below 500 ns and never reads
  cv^2; raising reps lifts the mean past that gate while averaging the
  variance out of cv^2, so the two conditions a class change needs pull
  apart. Where the lever acts, the host is too noisy to resolve what it
  did; where the host resolves it, the lever has nothing to do.

- The split multiplier is set from the window passed to it rather
  than from the globals the sampler reads. `sample_and_compute` summed
  process-global arena counters and then asserted against them, so the
  test covering its sparse-window short-circuit raced every other test
  in the binary: a concurrent dispatch could push those counters back
  over the floor between the test's reset and its assert. It failed once
  in a gate and passed five times on re-run (alone, in the full
  parallel suite and single-threaded), which is the shape that gets a
  gate ignored.

  The computation now takes the window as arguments and the
  wrapper reads the globals, so the three tests replacing it are
  deterministic: nine consecutive suite runs on the virtual machine that
  caught it read 749 passed and none failed. The early return still skips
  `reset_leaf_stats`, which is what lets a window too sparse to read
  accumulate its leaves into the next one.

- The adaptive spin controller is measured on what it does rather than
  on throughput. Where it shrinks the window, idle yields fall to
  between 0.22 and 0.51 of the arm without it; where it does not, they
  read 1.000 to 1.019. Four rotations, two hosts, two operating systems,
  with the unshrunk trials of each rotation as its own control.

  No throughput effect survives a change of host or load. Pinning the
  window directly with `FLYNNEL_SPIN_WINDOW_ROUNDS` (8 against 500,
  the controller out of the comparison and every trial usable) gives
  1.0250 and 1.0271 on Ubuntu 24.04 in a virtual machine at half and
  full load, and 0.9980 and 1.0655 on FreeBSD in another on the same
  Ryzen 7 5700G, at bounds of 3.9 to 9.0 percent. The
  ratio is flat across load, so the lever cannot show faster-under-load
  whatever its size: there is nothing for load to change.

  How often the controller shrinks at all is a host property, not a
  setting: 1, 17, 18 and 21 arms in 40 on one virtual machine and 39 in
  40 on the other, at identical settings.

- The paired lever harness, kept outside the repository, runs on FreeBSD
  as well as Linux. It takes
  busy cores from `kern.cp_time` where `/proc/stat` is absent, the core
  count from `hw.ncpu` where `nproc` is, and it strips the padding
  FreeBSD's `wc` puts around a count, which had made every arm line
  unparseable, so a 40-trial rotation reported forty trials and no pairs
  rather than failing. It also takes the SMT prior as an argument,
  without which `effective_use_smt` returns on its first line and the
  window lever's two arms are the same arm.

- A lever A/B runs paired by trial on Linux, from a harness kept outside
  the repository, and `examples/paired_arms_report.py` takes an optional field to split
  its pairs on. The three-arm rotation compares arms that ran at
  different times, so drift between them lands in the ratio: its null
  read 11 percent on a quiet 16-processor virtual machine where the
  paired shape reads
  0.61 percent on ten pairs on a busier host. Every speed lever here is
  smaller than the first figure and larger than the second.

  The split exists because a mechanism can fire in one run and not the
  next at identical settings. The adaptive spin controller leaves its
  window at the tuned default in about three runs in four, so one median
  over every trial averages the trials where it acted with the trials
  where it did not and reports neither. Split, the trials where it stayed
  are a control for the ones where it moved, from the same rotation on
  the same box.

- All three rotation readers assert engagement themselves rather than
  leaving it to whoever reads the log.
  `examples/paired_arms_report.py` lists which settings differ between
  the two arms before printing any ratio, and prints that plainly when none
  does; `examples/lever_report.py` and `examples/smt_report.py` compare
  each arm's resolved switch state against its label and refuse
  mismatched cells by name. A log written before its harness reported
  lever states is described as unrecorded rather than treated as a pass.

  An arm label naming a value neither line reports is described as
  unverified rather than counted as a mismatch, because refusing the
  table on it discards a sound run: an arm that pins a width rather than
  flipping a switch names something the levers line does not include. That
  width is read from the engagement line under the same name and
  compared literally, so a pin that did not take is caught the way a
  lever arm is. `examples/paired_armstate_defect_sample.log` and
  `examples/paired_pinstate_defect_sample.log` are what the two refusals
  are checked against.

  `levers::describe()` includes `spin_adaptive` and `spin_window`, which
  it did not. It is documented as every switch and its state, and the
  two that set how the pool parks were absent, so a row printed from
  it could not say whether adaptation ran; the harnesses fetched
  `spin_adaptive` separately, which is why the engagement line had it
  and the levers line did not.

  That puts a width on a line that
  otherwise has booleans, so the label check now goes by the
  values it found rather than by which line they came from: a field
  containing only `true` or `false` reads the label as a switch, anything
  else compares literally. Without that, an arm labeled
  `spin_window=8` would have been compared against `false` and a sound
  arm reported as a mismatch.

  Two levers now ship on, so an arm that expressed "off" by leaving its
  variable unset ran the lever on: all three arms of a rotation became
  one arm, with a tight null, because two identical arms agree. The
  rotations at `examples/lever_rounds.sh` and `examples/width_rounds.sh`
  now name the value on both arms, and `examples/smt_recovery.rs` and
  `examples/class_migration_under_load.rs` print the resolved states the
  way `throughput_under_load` already did.

  A switch's own flag is not counted as a setting that moved. Including
  `spin_adaptive`, which differs between the arms by construction, made
  the moved-setting test pass for every rotation of the spin lever
  whatever the controller went on to do: a 432-arm run has it running
  36 to 50 times per process and leaving the window at the tuned default
  on both arms, which that test called engaged. A lever can be read,
  then move a setting, and still change nothing, and only the third says a
  throughput row is a reading of it.

- The Windows lever A/B harness, kept outside the repository, takes the
  engagement markers from its
  caller as `-ReadPattern` and `-ActedPattern`, and reports them as two
  figures rather than one. It counted `oncore_items`, which is one
  lever's marker, so every other lever's rotation passed the check
  without the switch having changed anything: a 40-trial run of the SMT
  window lever reported 80 engaged rows of 80 on a counter its
  mechanism never touches.

  A caller naming no pattern gets the word
  `unjudged` instead of a zero, and a run whose read pattern never
  matches exits non-zero rather than reporting a comparison between two
  arms that were the same arm.

- A stored calibration is served once an independent draw has agreed
  with it, where before it was served if the spread across its own nine
  samples was under `PROVISIONAL_SPREAD_PER_MILLE`. `CpuCalibration`
  has a `confirmations` count, raised when another draw's dispatch,
  collapse and wake figures all land within that bound;
  `is_trustworthy` reads the count. A record with none is stored and not
  served, so a fresh stamp serves from its third start.

  On a 12-core host with at most two other processes running, 40 draws
  gave within-draw spreads of 273 to 7429, median 1136, and not one met
  the bound of 250. The same draws, paired, disagreed on their dispatch
  medians by 0 to 206, median 74. So nothing served on that host and
  every process paid a 13.9 to 23.1 ms draw, while the figure the draws
  agreed on went unread.

  All three figures must agree because all three are served. Over 42
  consecutive pairs there, dispatch agreed 40 times, collapse 38 and
  wake 37; a pair agreeing on dispatch alone published a collapse of
  29183 against a 10733 median of the same 43 draws.

  `LAYOUT_VERSION` 7 to 8, which invalidates stored tables by stamp.

  Against the never-slower criterion, both halves on that host: serving
  removes the draw at start, and routing shows no difference at 1.05
  percent resolution over 14 paired trials whose control resolves to 0.24.

- `PublishOutcome::Published` and `KeptIncumbent` include the agreement
  count, and `KeptIncumbent`'s two figures are dispatch costs in
  nanoseconds. The line reporting them named them parts per mille of
  occupancy, which cannot exceed 1000.

### Added

- **A program that embeds Flynnel sets where its notes go.**
  `flynnel::notice::set_sink(Some(sink))` installs a `fn(&str)` that
  receives every note the library writes, one line without its
  newline: the calibration outcomes, a lever set to something
  unreadable, a device or driver that refused, the diagnostics a
  `FLYNNEL_` variable turns on. The program may log each note or drop
  it; `set_sink(None)` sends notes to stderr again. With no sink
  installed each note goes to stderr exactly as before, so a program
  that installs none sees no difference.

  The sink is stored in an atomic
  pointer: installing it is one store and each note one load, with no
  lock, from any thread. The `FLYNNEL_TRACE` dump is event data rather
  than a note and goes to stderr whatever sink is installed, and the
  crate's own tests, examples and benches print as they did.

- **What each cross-process deque variant costs for a shape, measured
  on the host.** Measure-FlynnelCrossProcessRouting takes the shape
  Get-FlynnelCrossProcessRoute takes and writes one
  Flynnel.CrossProcessMeasurement per variant: NsPerCall, Fastest, and
  RoutedVariant, the variant the routing table returns for that shape.

  Each variant runs as `dispatch_calibration::calibrate_cell` runs it,
  on temporary mapped files with drain threads of its own in the
  calling process, a warm-up and then Iterations rounds of
  ExpectedBurstSize dispatches; a variant too narrow for the arguments
  reports null rather than a cost. The table the calibration writes its
  winner into is made for the call and dropped, so nothing is pinned.

  The module's cross-process suite also runs the crate's four
  cross-process examples from a release build, each a whole round trip
  in which the originator starts itself again as the worker on the same
  deque and latch files: every sum read back, the worker's exit
  acknowledged and both files removed, under a deadline that stops the
  pair if it runs past it.

- **Four more readings on the `Flynnel:` drive, and the trace ring as
  rows.** `backends\accel-ops\<name>` contains a leaf per registered
  accelerator operation, the row Get-FlynnelAccelOp writes.
  `calibration\store` is the row Get-FlynnelCalibrationStore writes, and
  contains nothing where no calibration directory is configured.
  `peer\watchdog` is Get-FlynnelPeerWatchdog's row for the device the
  running peer was started on, present while a peer is. `trace\state` is
  now `trace\enabled`, the same Flynnel.TraceState row, and
  `trace\events` streams one Flynnel.TraceEvent per event under
  Get-Content, while Get-Item returns them all as one object.

  Get-FlynnelTraceEvent writes those rows: the events stored in the trace
  ring of the thread running the command, oldest first, which is the
  caller's side of each dispatch that thread entered. Reading leaves the
  ring as it was; Clear-FlynnelTrace empties it. Each worker's ring
  still goes to stderr only. `sched::trace::snapshot_current_thread` is
  the crate's read of the calling thread's ring, a copy that no dispatch
  path calls. A row's Tsc is null off x86-64, where the ring reads no
  counter.

  `TraceEvent`'s documentation gives each payload as the scheduler
  emits it: LeafStart and LeafEnd record zero; a cooperative fan-out's
  JoinPush, JoinWaitBegin and JoinWaitEnd record its closure count;
  `join_in_worker`'s JoinWaitEnd records 1 when a thief ran the right
  half and 0 when the joining thread ran it; WorkerWake records a
  sampled park's wake cost in nanoseconds; and no path emits StealHit.

- **A native caller can pass the chunk runner a plan for one call.**
  `flynnel_run_chunks_plan_v1(n, min_leaf, site, plan, body, ctx)` is
  beside `flynnel_run_chunks_v1` and runs the call under the plan a
  handle names, resolved as the kernel cmdlets resolve `-Plan`, with the
  call's site key still naming the site; `flynnel_run_chunks_v1` still
  sizes its plan to each call's item count.

  New-FlynnelNativePlan turns
  a Flynnel.Plan into a Flynnel.NativePlan whose `Handle` names that plan
  while the object exists. A released handle, 0 or a number never issued
  runs no body and returns -2. Get-FlynnelNativeEntry reports the
  entry's address as `RunChunksPlanV1` and its presence as `PlanHandle`;
  `AbiVersion` stays 1, the entry being a new symbol beside the old one.

  `examples/chunk_stack_headroom.rs` reports the least stack a body is
  left under the sized plan and under caller plans chosen to split as
  deep as a plan can: a task per item at 100 microseconds an item, one
  worker, and eight times the pool's workers, one dispatch at a time and
  4 and 16 at once. On the Ryzen 9 7900X, 24 workers of 8 MiB, the least
  any body was left was 7,994 KiB, under the per-item plan at 1,048,576
  items with 4 callers.

- **Mapped host memory and the device's facts on the CUDA backend.**
  `CudaBackend::map_host::<T>(len)` returns a `MappedBuffer<T>`:
  page-locked host memory the device reads and writes directly, set to
  zero, over the element types `DeviceBuffer` takes. `MappedBuffer::arg`
  passes its device address to a kernel, `as_mut_slice` and `as_slice`
  write and read it on the host with no copy, and it is freed when
  dropped.

  A host slice, and the free, first wait for every launch that
  passed the buffer: for the last of them when every launch since the
  previous host slice ran on one stream, and for all work on the device
  once a second stream, or the per-thread stream, used it. Launches on
  two streams are not ordered against each other, as with
  `DeviceBuffer`. A device that cannot map host memory refuses
  `map_host`.

  `CudaBackend::device_info` and `DeviceInfo::of_ordinal` return a
  `DeviceInfo`: the device's name, compute capability, multiprocessors,
  peak clocks, single-to-double throughput ratio, memory, L2 cache,
  memory bus width, warp and block limits, shared memory per block and
  asynchronous engines, and whether it is integrated, maps host memory,
  shares one address space with the host, has native host atomics and
  runs kernels under a watchdog.

  It reads through the driver's
  attribute, name and memory queries with no context made, and a fact
  the driver refuses fails the read, with the fact named on stderr,
  rather than reading as zero. `CudaBackend::device_count` counts the
  devices the same way. Get-FlynnelCudaDevice writes one
  Flynnel.CudaDevice row per device, or the one `-DeviceId` names.

  `benches/cuda_mapped_memory.rs` times a light kernel over f64 elements
  fed and read through device memory and copies against the same kernel
  over mapped memory, at 1,000, 100,000 and 1,000,000 elements, quiet
  and beside threads spinning on half and on all logical processors.
  Its medians, mapped against copies, on the 7900X's RTX 5070: 11.33
  against 44.86 us at 1,000 elements, 127.68 against 288.85 us at
  100,000 and 1.029 against 1.501 ms at 1,000,000, quiet, and mapped is
  faster by 1.46 to 3.96 times across all nine cells.

  On the 2700's RTX
  3070: 37.50 against 59.78 us, 326.83 against 769.78 us and 2.955
  against 4.815 ms, quiet, and 1.17 to 2.37 times across all nine.

  A launch now looks through its arguments for mapped buffers. The
  launch path, measured against the build before it as the device
  memory entry below describes, once with a scalar argument and once
  with a device buffer: in 60 cells no interval is below its copy's.

  The medians run 0.845 to 1.143 on the 7900X (copies 0.880 to 1.273)
  and 0.880 to 1.435 on the 2700 (copies 0.835 to 1.252); three are
  under their copy's interval, 0.981 at 512 work-items quiet and 0.845
  at 512 beside all 24 threads on the 7900X with a device buffer, and
  0.976 at 16 beside all 16 threads on the 2700 with a scalar, and one
  over.

- **Device memory on the CUDA backend, and PTX through the driver
  alone.** `CudaBackend::alloc_zeroed` and `upload` make a
  `DeviceBuffer<T>` of `u8`, `i32`, `u32`, `i64`, `u64`, `f32` or
  `f64`. `copy_in` writes a prefix of one, `copy_out` reads all of it
  back and `copy_out_range` reads a run from an offset, and both reads
  return only once the host slice contains the data. A buffer is freed when
  dropped, after every copy and launch that used it.

  `DeviceBuffer::arg`
  passes one to a kernel as a 64-bit device pointer, through the new
  `KernelArg::Buffer` and the `DeviceArg` trait a backend implements for
  its own memory; the other backends return `NotSupported` for it, and a
  match over `KernelArg` outside the crate needs an arm for it. A
  `KernelArg::HostSlice` is copied to device memory of its own for the
  launch, where it was refused.

  `register_ptx` loads PTX through the
  driver's JIT, and a refusal includes the JIT's error and information
  logs; nothing on the path calls NVRTC or needs the CUDA toolkit, so PTX
  written for a target the driver supports loads on any machine with an
  NVIDIA driver.

  `device_name` and `mem_info` return the device's name
  and its free and total memory. A launch of zero work-items launches
  nothing and returns `Ok`, where it requested a zero-size grid from the
  driver, and a driver refusal during construction writes the driver's
  error to stderr beside the `DeviceUnavailable` it returns.

  `sched::arena::global_local_arena_started` reports whether the
  process's arena has started, without starting it, and
  Get-FlynnelNativeEntry includes it as `PoolStarted`. A library that
  links the crate beside the module's pool can make sure it starts
  none; `tests/cuda_device_memory.rs` does, in a test binary of its own.

  The launch path, measured against the build before it on both hosts
  with a card: one kernel launched back to back on one stream for a
  window, with no load and beside threads spinning on half and on all
  of the logical processors, at 16, 512 and 4,096 work-items, a copy of
  the earlier build as every cell's floor, six trials a cell. Every
  cell's median is inside its copy's 95 percent interval, 0.848 to
  1.088 on the 7900X's RTX 5070 and 0.914 to 1.089 on the 2700's RTX
  3070. The CPU dispatch path, which this touches nowhere, reads the
  same way on all three hosts (the leaf-spread entry under Fixed).

- `flynnel::kernels`: every declared kernel as plain Rust, its
  partition, per-block work and combine, with no pool, plan or arena
  behind any of it. A kernel is a `Job` from a validating constructor
  (`map`, `zip`, `reduce`, `prefix_sum`, `histogram`, `dot_product`,
  `sort`, `file_hash`, `file_hash_check`, `search_file`, `file_line`,
  `file_byte`, `search_text`, `text_count`, `split_text`,
  `update_text`): phases of blocks cut from the input alone, a block
  claimed before its work so it runs at most once a phase, a serial
  combine between phases that refuses, naming the block, when one did
  not finish, and a result folded in block order.

  A caller runs the
  blocks on any runner, so a library that links the crate and drives
  them through `flynnel_run_chunks_v1` on the module's pool gets the same
  results as the module's cmdlets, to the bit.

  Refusals are values containing
  the cmdlets' identifiers and words, and an unreadable file is a row of
  the result. `REVISION` numbers the kernels' results, `DESCRIPTORS`
  gives each kernel's cmdlet, parameters, input and result, and the
  module's tests check the descriptors against the cmdlets.

- Get-FlynnelNativeEntry's `KernelsRevision`, the `flynnel::kernels`
  revision the module's cmdlets run, beside `AbiVersion`.

- The module's native chunk runner,
  `flynnel_run_chunks_v1(n, min_leaf, site, body, ctx)`, with
  Get-FlynnelNativeEntry reporting its address as `RunChunksV1`. Another
  native library in the process runs a body over `[0, n)` in chunks on
  the module's worker pool instead of starting a pool of its own.

  The call blocks until every chunk has finished or a body's nonzero return
  has stopped the run, returns that code, or -1 for a panic caught in the
  dispatch, and runs no body on the calling thread.

  `site` is the
  caller's key for the kind of work: jobs passed one key record their
  dispatch measurements at one site and jobs passed different keys are
  measured separately, as the module's own cmdlets each record theirs at
  their own. `SiteKey` on
  Get-FlynnelNativeEntry is true on an entry that takes the key, and a
  caller checks it before calling: an entry without the key has the same
  name and ABI version, and calling one form as the other jumps through
  the wrong argument.

  `sched::call_site::site_for_key` resolves a caller-chosen `u64` to a
  site in a table apart from the source locations', 4096 keys and then
  one shared overflow site that `keyed_site_table_overflow` counts;
  `registered_keyed_sites` lists them. Get-FlynnelCallSite writes a keyed
  site's row with its `Key` and no file, line or column, the Flynnel:
  drive names it `sites/key-` and the key in hex, and both cmdlets and
  Reset-FlynnelCallSite cover keyed sites with the located ones.
  Get-FlynnelCallSite warns with both tables' overflow counts when either
  has filled, since a site past a table's capacity has no row.

- `FromColumns` on Flynnel.TextMatch, FileMatch, FileMeasure, FileHash,
  HashCheck and HistogramBin: one typed array per property, all one
  length, and the class's array back, built by the module. Another
  library passes a whole result in one call instead of building the
  rows by type name. An empty `Actual` column entry is an unreadable
  file and becomes null.

- Measure-FlynnelPrimitive (Flynnel.PrimitiveRun, Flynnel.Primitive):
  one declared element operation run through `reduce_chunks`,
  `for_each_chunk`, `for_each_chunk_indexed` or `collect_indexed`,
  returning the sum and the call's time, so the pool's primitives can be
  measured against each other on one body.

- A classified window's spread on each clock apart. `window_cv2_per_mille`
  is the spread the class was set from: the on-core clock's where
  the window had on-core samples, wall time's otherwise, so under
  `FLYNNEL_LEVER_ONCORE_SPREAD` a reader could not set the classifier's
  input beside the wall spread it would have used without the lever.

  `CallSiteState` now also returns `window_wall_cv2_per_mille` and
  `window_wall_cv2_range_per_mille` for every classified window,
  `window_oncore_cv2_per_mille` and `window_oncore_cv2_range_per_mille`
  for the windows classified on the on-core clock (`None` until there is
  one, so a run that took no on-core timing reads as nothing), and
  `window_oncore_ticks`. Written once per classifier tick, never per
  leaf. The module's `Get-FlynnelCallSite` rows include them as
  `WindowWallCv2PerMille`, `WindowOncoreCv2PerMille`, their minima and
  maxima, and `WindowOncoreTicks`.

- `FLYNNEL_LEVER_BACKEND_SPIN_MONITOR`, off. A shared-memory backend's
  `wait_handle` (Chase-Lev, KHPD, LOH and URD) spends its `iter_budget`
  polls as a timed floor of 512 and then bounded monitor waits on the
  result cell's own cache line, for as long as the rest of the polls
  would have taken, before the yields the wait has always ended in.

  The cell is one 64-byte line whose state byte the publishing process
  stores to, and the waiter has nothing else to do, so a monitor wait
  there ends on the store a poll would have seen and issues nothing into
  the pipeline while it waits. A host without a monitor, or whose
  monitor does not stay armed, polls the whole span. `total_backend_monitor_waits()`
  counts the waits that got to the rung and `total_backend_monitor_arms()`
  the armings inside them; the `dispatcher_routing` bench prints both
  beside the switch.

  It stays off: on against off through that bench,
  with a second file of off as the copy and six rounds in the six
  orders, separated no cell either way on the Ryzen 9 7900X or the
  Ryzen 7 2700, with the rung used 193,739 to 530,504 times a run
  when on and never when off.

- `FLYNNEL_LEVER_KERNEL_PHASE_SITES`, off. The PowerShell module's
  kernels dispatch each phase of a job under a site keyed by the kernel,
  the phase and the log2 of the phase's block size in items, rather than
  one site per kernel, so the scheduler measures what a phase costs at a
  block size instead of a mix of every phase and size the kernel runs; a
  site the caller's plan has still wins.

  With the lever off a call
  reads the switch once and runs as before. KernelShapes records the
  keyed sites in its process and any site warnings with each result.
  On the Ryzen 9 7900X under PowerShell 7.6.6, on against off with a
  copy of off, six rounds, keyed 24 sites a run when on and none when
  off, and separated no cell either way on a machine running other
  builds throughout.

- `FLYNNEL_LEVER_JOIN_PARK` and `FLYNNEL_LEVER_SLOT_PARK_NOW`, both off.
  A thread that waits by calling `yield_now` while its process has
  more runnable threads than cores gives its core to a ready thread for
  the rest of that thread's time slice, and sees a latch already set
  milliseconds late. On a 24-thread Windows host, with 18 spinning
  threads in the process, an outside caller's dispatch of 1e6 items
  finished every leaf within about 1 to 3 ms and completed as much as
  30 ms later, at a loaded p99 of 33.9 ms against a quiet 1.44.

  `JOIN_PARK` parks a join waiter in the kernel once its spin budget is
  spent and it finds nothing to steal, and the thief that sets the right
  half's latch wakes it. `SLOT_PARK_NOW` takes the yield rounds out of
  the outside caller's slot wait, which has already spun for its budget.
  The right half's latch is a `JoinLatch`, which names the forking
  worker's own parker by address, so a set reads one pointer and clones
  no `Arc`. `total_join_parks()` counts the parks, so a run can show it
  took them.

  Both stay off. On the 24-thread host, with its idle profile pinned
  and three rounds of that reproducer against the same code with every
  switch off, `JOIN_PARK` left the loaded median level, 1.17 ms against
  1.13, and cut the tail: p99 15.2 ms against 32.2, and calls of 5 ms or
  more 23 against 128 in the median round. Its quiet median rose 5.8
  percent beside a serial control that rose 3.7.

  On Ubuntu 24.04 in a
  16-processor virtual machine on a Ryzen 7 5700G it raised the
  quiet median from about 1.3 to 3.1 ms in each round,
  with the serial control level across the arms, because a parked
  thread halts its vCPU and the wake through the hypervisor costs far
  more than the yield it replaced. `SLOT_PARK_NOW` moved nothing on
  either host, in four arms of the reproducer (neither, each, both;
  three rounds, positions rotating), on a 24-thread run that routed on
  a profile drawn on a pool worker (see Fixed).

- `FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED`, on: the join park, taken
  only while a yield somewhere in the process has lately given its core
  away. A yield with nothing else ready returns in about a microsecond,
  and one that loses the core returns a time slice later, so the pool's
  idle rounds, which yield with no latch pending, time their yields
  while the switch is on, and one of 2 ms or more marks the process
  oversubscribed for the next 10 ms.

  A join waiter whose spin budget is
  spent parks while that mark is fresh and yields otherwise.
  `total_long_yields()` counts the readings and `yield_histogram()`
  counts every timed yield in log2 buckets of microseconds.

  The line is read from those buckets. On that virtual machine, processes
  with no spinners saw 13 and 37 of about 7.9 million yields last 2 ms,
  and processes with 12 spinners saw 10,106 and 27,393 of about 7.3
  million. A first line of 100 us did not separate them: the quiet
  processes read about 1,970 each, because a guest's vCPU is descheduled
  mid-yield often enough to look like a lost core, and parked 15,400 to
  21,300 times at a quiet cost of about 6 percent.

  At 2 ms it ships on. On the virtual machine, in two runs of 15 rounds
  of the
  reproducer against the same code with it off, each on a fresh
  calibration, the quiet median read 0.994 and 0.991 of the off arm's,
  slower in 6 rounds of 15 in each run (0.977 to 1.017 and 0.944 to
  1.034 across the middle nine), and the calls of 5 ms or more under load
  fell to 0.56 and 0.60 of the off arm's, fewer in 13 and 12 rounds,
  while the loaded median resolved in neither.

  `JOIN_PARK` in the same
  runs cost the quiet median 23 percent in all 30 rounds. On the
  24-thread host the median round's loaded p99 was 25.0 ms against 32.2
  and its calls of 5 ms or more 104 against 128, with the quiet median at
  0.469 ms against 0.452 beside a serial control at 3.710 against 3.576;
  on the 16-thread host the loaded median was 2.76 ms against 5.31 and
  the calls of 5 ms or more 120 against 414.
  `FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED=0` turns it off.

- Two trace events under `FLYNNEL_TRACE=1`. `LatchSet` (kind 20) comes
  just before a thief sets the latch of the stolen job it ran.
  `JoinLastYield` (21) comes before the `JoinWaitEnd` of a join wait
  that yielded, with payload the last yield's length in microseconds.
  A last yield that spans the awaited half's `LatchSet` is a waiter
  that was away while its latch was set, which is how the case above
  was told apart from a thief that set its latch late.

- `total_self_rescues()`, `total_park_events()` and
  `total_rescue_events()`: how pool workers leave the idle path, whether
  parking, rescued inside the spin window, or rescued by the recheck
  after publishing sleep.

- `examples/oversubscribed_caller`: an outside caller's dispatch timed
  with and without spinning threads in the same process, beside the
  same work run serially, reporting the tail. With `FLYNNEL_TRACE=1` it
  dumps every thread's trace so a slow call can be split.

- **`MONITORX`/`MWAITX`, so AMD parts before Zen 5 stop falling back
  to the kernel.** `cpu_info::has_monitorx` reads CPUID `Fn8000_0001`
  ECX bit 29, and the worker parker gained a third arm.

  **Which wait a worker uses is measured, not fixed in advance.** A monitor
  wait beats a kernel park on some parts and loses on others, and on
  a Ryzen 7 2700 it does both: five to nine times faster on an idle
  host and twenty times slower on a loaded one. Nothing readable at
  construction separates those, because CPUID reports the instruction
  and not what it costs, and the cost moves with the load.

  So `WaitController` times the parks the pool makes in normal operation. A
  probe is two consecutive timed parks, one per arm; the unparker
  stamps its TSC only when the waiter armed it, out of the cache line
  it is already writing `wake_counter` into, so a wake between probes
  pays one relaxed load and no clock read, and a host with no second
  strategy never calls the controller at all.

  **The two halves of a probe are back to back**, so every baseline
  reading has a challenger reading beside it in time. That pairing is
  the control, and it is not decoration: a quiet draw and a loaded
  draw of one quantity differ on these hosts by 350 to 4000 times,
  far more than the two waits differ from each other, so readings
  gathered over different stretches would compare the machine's mood.

  **The pair is also what sets the wait.** Each one credits a point to
  whichever arm was cheaper in it, saturating at 64, and the process
  moves at a net 24; a pair whose readings are within a fifth of each
  other separates nothing and scores neither way.

  Comparing the two
  means instead follows their largest draws, and a wake latency
  has a long tail. Measured on a 7900X, the controller read its
  challenger at 17939 ns over 100 samples while a pinned arm measured
  that same wait at 888 ns in the same group under the same load,
  because a handful of draws near 340 us dominated the average; on that
  average it did not switch to a wait nearly seven times cheaper.

  Within a pair
  the slower reading is the slower wait under the conditions that
  applied to both, and how large the loss was never enters. The means
  are kept and reported, because a tail that costs 340 us is worth
  seeing, and they no longer change the process's wait.

  **How often a probe runs is itself adaptive**, because a probe
  spends one park on the arm not in use, and on a host that settled
  against the monitor wait that park costs twenty times what the
  one in use costs. At a fixed one park in sixty-four that is about a
  sixth of every park for the life of the process, on exactly the
  host whose measurements already went against it.

  The interval doubles to 4096
  parks once the score saturates, meaning one arm has won every
  recent pair, and collapses to 64 as soon as the score falls back
  inside the switching threshold, which is the order coming apart
  and happens before it flips. Probing never stops, so no verdict
  outlives its evidence and the setting moves back when a host gets
  busy.

  A process starts on WAITPKG or the kernel park, exactly as before,
  and leaves that only on measurement. `Parker::with_strategy` pins an
  arm and is never sampled, so the benches that pin one still cannot
  move the default they inform.

  **The URD thief waits in two stages.** Its spin is the fastest wake
  there is, because it never stopped looking, and it is also the most
  expensive way to be idle, because it occupies a logical CPU throughout.
  Those are not alternatives to choose between, which is what the
  earlier comparison treated them as: the thief now spins for
  `SPIN_BEFORE_WAIT` polls and only then enters whatever monitor wait
  the host has, so a publish already in flight is caught at spin
  latency and never gets to the second stage at all.

  Measured with no floor, so the monitor wait was doing the spin's job
  as well as its own, it was slower in three cells of four (1.54
  against 2.00 us idle at a 50 us inter-arrival, 1.66 against 1.92 us
  under load; best median of three runs on a 7900X).

  What the second stage buys is narrower than a core, and the
  difference determines whether it is worth having. A `PAUSE`-spin takes
  both the physical core's execution resources and a logical CPU the
  operating system could have given elsewhere. `MWAITX` halts the
  logical processor, giving the core's issue width to its SMT
  sibling, but it does not deschedule the thread: the kernel still
  counts that logical CPU as occupied. A pool with more runnable work
  than CPUs wants the second of those, and the instruction does not
  supply it.

  Neither is visible in the rows above, which time the thief rather
  than its neighbors. The co-runner group in
  `benches/urd_thief_wait.rs` times the neighbors and oversubscribes
  deliberately, one per logical CPU, which is the arrangement where
  the difference has somewhere to show. It has not run on any host,
  so the thief uses the instruction because it is present, not because
  it was measured cheaper here. Nothing outside that bench calls
  `UrdDeque::wait_and_drain`.

  The gap this closes is the whole AMD line from 2015 to Zen 5.
  `has_waitpkg` was the only probe, and it is false on Zen 1 through
  4, so every such host took the fallback although AMD's user-mode
  monitor-wait has been present throughout. For the parker that
  fallback is a syscall, not a spin.

  **Each arm re-checks and waits again rather than trusting one
  instruction, because `MWAITX`'s unit is not a constant.** It counts
  a relative number of `EBX` units where `UMWAIT` takes an absolute
  TSC deadline, and one unit measures 0.4999 RDTSC cycles on a Ryzen 9
  7900X against 0.9987 on a Ryzen 7 2700: a factor of two between two
  AMD parts, with nothing in CPUID reporting which applies. Both
  figures are least-squares fits over a sweep from 10,000 to 2,000,000
  units, worst residual 1.8% and 0.4%; the pair's fixed cost is 2369
  and 1606 cycles.

  Neither number is read anywhere in the crate. The
  code passes the remaining count through unscaled, which can only
  undershoot a deadline and never overshoot it, and the difference
  costs an iteration.

  **And a monitor wait that decodes is not a monitor wait that
  stays armed.** On a Ryzen 9 7900X the arm beats the kernel park in every
  cell measured, 4.7 to 1.2 us idle and 5.1 to 0.7 us under load at a
  50 us inter-arrival, over three runs, but the identical code on a
  Ryzen 7 2700 is a severe regression under load: 444 to 755 us
  against the 15 to 25 us of the park it replaced.

  There the monitor
  does not survive to be waited on, `MWAITX` returns straight back,
  and re-arming becomes a spin over a 1600-cycle instruction pair.
  CPUID reports bit 29 on both parts and distinguishes them not at
  all; only the length of a real wait does.

  So the wait checks that its monitor stayed armed. Four arms inside 50,000 RDTSC
  cycles is a monitor that never armed, and the wait then ends in
  `thread::park`. This settles a narrower question than the
  controller above and runs beneath it: whether the instruction
  does anything at all on this host, which determines whether there is a
  second strategy worth timing. Which of two working waits is cheaper
  is the controller's job, and no threshold can settle it.

  **There are three cases and the threshold has to separate all
  three**, which is why that figure is measured rather than argued.
  Four arms on a monitor that never armed cost about four times the
  instruction pair: 9,476 cycles on a 7900X, 6,424 on a 2700. Four
  arms on a monitor that armed and was cut short by something else
  measured 420,791 cycles on a 7900X under load, about 22
  microseconds each. A monitor that stays armed covers the whole budget in
  one arm.

  The middle case is a monitor doing its job while the host
  is busy, and an earlier threshold of a million cycles swallowed it:
  a working monitor was condemned for being woken by exactly the load
  the arm exists to survive.

  **The verdict is not taken on one wait.** It is permanent and
  process-wide, so eight separate waits have to agree before the
  process stops trying. A host whose monitor never stays armed supplies
  those in microseconds; one whose monitor stays armed needs eight
  independent coincidences.

  Requiring only one was tried and is why
  this is written down: a single unlucky wait on a 7900X condemned
  the process, and every group after it in that run measured the
  kernel park under a MONITORX label, so two runs of one binary read
  0.99 us and 5.08 us for the same cell depending only on when it
  fired.

  Once taken, the verdict is never cleared: a wrong `false` costs the
  kernel park that was already there, a wrong `true` costs the
  regression on every park, and the two directions are not worth the
  same.

  **Each `Parker` owns a cache line.** A monitor wait watches the line
  its `wake_counter` is in and wakes on any store to it. The struct
  was 32 bytes with no alignment, so two parkers shared a line and
  each one's unpark fired the other's monitor, and an `Arc`'s
  refcounts are immediately before its data so every clone and drop
  fired it too. In a pool the monitor therefore never stayed armed. Found by
  a consumer's workload rather than by this crate's bench, which
  constructs one parker and so has no neighbor to be disturbed by.

  `benches/parker_wait_strategy.rs` has all three arms in one
  process, each at a 50 us and a 500 us inter-arrival and each both
  idle and against busy threads occupying half the host, plus a group
  that allocates a parker per logical CPU the way an arena does and
  times one of them while a thread unparks the rest.

  It names the group the fallback fired in, not merely that it fired.
  A fallen-back row is numerically identical to the control row
  beside it, and because the verdict is process-wide one group can
  turn every later group into the kernel park, so a run-level notice
  leaves every row after it unreadable and every row before it
  indistinguishable from those.

  Both benches print the tree they were built from. Two hosts here
  have a directory called `Flynnel-verify` and they are different
  checkouts, so a run could otherwise be against source several
  commits behind the one being reasoned about with nothing in the
  output showing it.

- **A PowerShell module, `pwrs/`, binding the scheduler surface
  directly to the Rust.** 109 cmdlets, 79 classes and 36 enumerations
  over PWRS, plus a read-only `Flynnel:` drive. It is a binary module:
  no marshaling layer, no second implementation, and the objects a
  cmdlet writes are the crate's own readings.

  The families: the host's topology, CPU facts, inter-core latency
  table and cache allocation; job plans that resolve a worker count,
  leaf shape and execution tier; the worker pool with its spin, split
  and IO dials; kernels over arrays, files and text that run on the
  scheduler's own threads; the trace ring, leaf statistics, occupancy
  and call sites; the calibration store; the nine in-process ring
  shapes; backends and accelerator ops; the hybrid CPU-and-device
  shapes; the verify chain and the CGRA mode region; the GPU peer's
  watchdog, wave planner, linear-algebra chooser and peer lifecycle;
  and the cross-process router and pass registry.

  **Anything over many items is passed in one call.** A call from a
  script takes longer than the work on one item, so every cmdlet that
  can take many items takes them all at once, and a per-record form exists only where a script wants to
  interleave, with its cost in its own help.

  **No cmdlet runs a script block on a worker.** A script block runs
  only on the thread owning the pipeline: the binding framework's
  pipeline token is `!Send` and the managed side refuses a stream call
  from another thread. Work that runs on the pool is therefore work
  the module declares.

  **Objects construct from script as well as from their cmdlets.**
  `[Flynnel.JobPlan]::new(8, 100000)` builds what `New-FlynnelPlan 8
  100000` builds, and `[Flynnel.GpuPeerConfig]::new()` builds the
  crate's default peer settings, as `New-FlynnelGpuPeerConfig` does.
  Each cmdlet calls its constructor, so the two routes cannot drift,
  and the suites check them equal at every arity on both editions.

  The five singly built proxy classes have constructors on the same terms,
  and the ring shapes that come as several objects build from one
  factory type. A constructor has no pipeline, so where a cmdlet warns,
  it refuses or builds as requested: a plan with a PerItemNs and no
  TaskOverheadNs, which New-FlynnelPlan warns leaves the leaf-width
  model nothing to solve, is built as given.

  **Sizes take a suffix on both editions.** PowerShell 7 binds the
  string `'2MB'` to a numeric parameter by itself, and Windows
  PowerShell 5.1 refuses it, which is the form a size takes when it
  comes from a variable, a CSV or a settings file.

  So 18 byte-size and
  large-count parameters have a transform that reads the forms 7
  reads, exactly as 7 reads them, and returns everything else
  unchanged. On the 24-thread host a bind through it costs 0.8 to
  0.9 us more on PowerShell 7.6 and 6 to 10 us more on 5.1, whose
  binder adds 5 to 8 us for any transform at all.

  **A completeness gate, `pwrs/src/bin/census.rs`, reads the crate and
  fails on any public item neither bound nor recorded in
  `census.toml` with one of six fixed reasons.** A binding missing a
  function is invisible otherwise: the module imports, every suite
  passes, and the gap shows up when someone needs the thing. A test
  written against the module cannot find it, because the module is
  what is incomplete. 368 items remain uncovered, all of them in the
  GPU-peer and cross-process families and in the racing arms that need
  a body able to decline or disagree.

  Built on PoWerRuSt 0.2.0. 631 tests pass on Windows under
  PowerShell 7.6.6 and the same 631 under Windows PowerShell 5.1, and
  628 on Ubuntu 24.04 in a virtual machine under 7.6.5, which skips
  three more; each suite
  prints the host and edition before it
  asserts, because one pipeline record costs three times more on 5.1
  and a figure without its edition cannot be compared with one from
  the other.

- `benches/verify_chain_fold.rs`, which measures what ordering the
  verify chain's fold costs, per chunk and per byte, with a quiet arm
  and a loaded arm in one process.

  Measured on the 24-thread bare-metal box under the measurement
  lease, three arms: a baseline, the same code against that baseline,
  and the unordered fold patched back. The ordering costs about 11
  percent on a sequential stream of 64-byte chunks and about 43 percent
  on a four-producer fan-out of them; at 4 KiB and above it disappears
  into the hasher.

  Only two of the five cells are readable and the control shows
  which. Identical code against its own baseline moved +3.05, +0.92,
  +5.16, +10.46 and +7.45 percent, four of them at p = 0.00, so
  criterion's own significance test cannot detect between-run drift at
  all: it is computed from the spread within one run. The three cells
  reporting the unordered fold as slower are mechanically impossible
  (it does strictly less work), and all three are in the drift
  direction. A comparison taken this way resolves nothing below about
  ten percent on either host.

- `tests/affinity_follows_process_mask.rs` tests what
  `FLYNNEL_LEVER_ALLOWED_WIDTH` does. It starts the arena at full width,
  narrows the process affinity mask to two CPUs, and asserts that
  `allowed_parallelism` follows, that `resolved_workers` caps by it, and
  that both come back when the mask widens, so it measures a pool
  started before the change rather than one sized after it. Before this,
  the behavior was measured only from outside, on a virtual machine, so
  no test here failed when it regressed.

  It has a test binary of its own because the mask is process-wide: a
  test running beside it would be narrowed by it and timed through a
  mask it did not set. A host that cannot narrow, or allows fewer than
  four CPUs, fails rather than returning early, because `eprintln` in a
  test binary is captured and a skip reports the same green as a run. It
  polls for the width instead of sleeping the re-read cadence, so it
  has no second copy of `RECHECK_INTERVAL_MS`.

  `libc` joins the dev-dependencies for the Linux and FreeBSD arms,
  whose affinity calls differ in name, arguments and set type. The
  Windows arm declares the kernel32 symbols it calls, so no binding
  crate is added for it.

  Running it found that `FLYNNEL_LEVER_ALLOWED_WIDTH` capped by nothing
  on Windows. The Linux and FreeBSD arms passed; the Windows arm
  narrowed the process mask to two CPUs on a 24-thread host and
  `allowed_parallelism` still read 24.
  `std::thread::available_parallelism` documents the reason: it "may
  overcount the amount of parallelism available on systems limited by
  process-wide affinity masks, or job object limitations", so
  `sched::host_width` was reporting the machine there rather than the
  share of it the process may use.

  `sched::host_width` now reads `GetProcessAffinityMask` on Windows and
  `available_parallelism` elsewhere, so each platform's width comes from
  the call that platform provides, and the lever caps on all three.
  A failed call falls back to `available_parallelism` rather than
  publishing a width nothing measured, and the mask is per processor
  group, so above 64 CPUs it describes the group. Both the module and
  the architecture page had said the width honored the mask without
  naming a platform, and now say which call each platform uses.

  The test reads the mask back through `sched_getaffinity`,
  `cpuset_getaffinity` or `GetProcessAffinityMask` and asserts on that
  before the width, so a mask that never took and a mask the platform
  ignored fail with different messages. Without that the two fail as
  the same assertion, which is how the Windows result read at first.

### Fixed

- **Every target builds without the default features.** The
  `urd_thief_wait` and `verify_chain_fold` benches, the
  `staging_buffer_cost` example and the `cross_process_wire` test use
  modules behind a feature and now name it in `required-features`
  (`shared-memory-worker-reference`, or `verify-chain` for
  `verify_chain_fold`), so `cargo check --no-default-features
  --all-targets` skips them rather than failing, and a default build,
  which has every feature, still builds and runs them.

- **An IoPool task could stay queued while a worker was parked.** A
  NotifyHub with several consumers, which every IoPool is, woke the next
  consumer round-robin whether it was parked or busy, and a consumer
  that was running or had just started took an item no wake was meant
  for, so the wake the parked consumer needed went to a busy one.

  Where the park has no deadline, the task then waited until some
  running task returned: n long tasks submitted to a fresh pool of n
  workers could leave some unstarted.

  A consumer of a hub with several
  consumers now counts itself idle and raises its slot's flag, behind a
  fence, before it parks, and a send wakes only a consumer whose raised
  flag it lowers, and none when no consumer is idle; a hub with one
  consumer is woken on every send as before. A full ring never dropped a
  task and still does not.

  Two ignored tests reproduce the defect,
  `sched::notify_ring::tests::a_wake_on_a_busy_consumer_still_reaches_a_parked_one`
  and `sched::io_pool::tests::n_tasks_on_n_workers_all_run_together`;
  both failed on the Ryzen 9 7900X and the Ryzen 7 2700 before and pass
  on the 7900X after. `benches/notify_hub.rs` times the hub's hand-offs
  and the pool's start, drain and idle cost; before and after on the
  7900X with a copy arm, six rounds, no cell separated either way in a
  build for the host or for the floor.

- **A plan capped at one worker ran on the pool at most entries.**
  `JobPlan::with_workers(1)` is documented as serial execution on the
  calling thread, which is what a caller holding a lock, a thread-local
  or a context bound to its thread relies on. Only
  `for_each_chunk_min_leaf`, `for_each_chunk_triple_min_leaf`,
  `for_each_chunk_indexed_min_leaf` and the entries built on them
  honored it.

  `collect_indexed` with its heartbeat, token-bucket and
  tiny-tasks variants, `reduce_chunks`, and `for_each_fixed_chunk` with
  `par_map_in_place` and `par_zip_apply` split the input as usual and
  dispatched it: on the 24-thread host a variance through
  `reduce_chunks` under a one-worker plan had all 24 workers taking
  jobs, at 34.7 times as much processor time as wall time.

  Every data-parallel entry now runs a capped call on the calling
  thread, before it reads the pool's width, which starts the pool.
  `reduce_chunks` folds the whole input once and reports
  `ReduceChunksPath::Caller`, which Get-FlynnelReducePath reports as
  `Caller`; `for_each_fixed_chunk` passes its body the same chunks a
  dispatch would. A capped body also no longer reads the host dispatch
  profile, whose first read in a process measures by dispatching into
  the pool, and no longer sets its site's latch from the inline-collapse
  estimate, which does not describe a body the cap ran on the caller.

  What it costs on an uncapped plan, one compare of the plan's worker
  cap at each entry: the build before it against the build with it,
  through one load harness on the heartbeat entry, with a copy of the
  earlier build as every cell's floor, six trials a cell on the
  24-thread 7900X and the 2700 and eighteen on Ubuntu 24.04 in a
  16-processor virtual machine on a Ryzen 7 5700G.

  No cell's interval is below its copy's. Of 36 cells one median is
  under its copy's 95 percent interval (the 7900X at 16 reps with no
  load, 0.953 against a copy interval from 0.957) and none over it. The
  medians ran 0.853 to 1.096 on the 7900X, 0.940 to 1.159 on the 2700
  and 0.920 to 1.138 on the 5700G.

- **`join` and the cooperative joins ran a plan capped at one worker on
  the pool.** `join` and `join_context` with a plan, and
  `cooperative_join_n` with its tree, flat and mailbox variants, set
  their tier without reading the worker cap, so a capped plan's closures
  went to workers. Each now runs a capped call's closures on the calling
  thread, in the caller's order, before it reads the pool, so a capped
  call does not start it.

  `race_variants`, `race_refute` and
  `race_deadline` keep their arms concurrent under any cap, since each
  arm is timed against the others and `race_deadline`'s clock runs
  beside its explorers; their fan-outs through `collect_indexed` follow
  the cap as before.

  What it costs on an uncapped plan, one compare of the plan's worker
  cap at each of these entries: the build before it against the build
  with it, through the same load harness on the indexed and heartbeat
  entries, with a copy of the earlier build as every cell's floor,
  twelve trials a cell on the 7900X and the 2700 and eighteen on Ubuntu
  24.04 in a 16-processor virtual machine on a Ryzen 7 5700G.

  No cell's interval is below its copy's. Of 72 cells three
  medians are under their copy's 95 percent interval, each interval
  overlapping its copy's (the 7900X at 4,096 reps in the quiet window
  beside 24 spinners' run, 0.957 against a copy interval from 0.963, and
  at 16 reps beside 12, 0.969 against one from 0.972; the 2700 at 512
  reps beside 8, 0.965 against one from 0.985), and none over it. The
  medians ran 0.870 to 1.259 on the 7900X, 0.795 to 1.206 on the 2700
  and 0.918 to 1.113 in the virtual machine.

- **A wide cooperative fan-out left work in parked workers'
  mailboxes.** A mailbox is drained only by the worker that owns it,
  and a mailbox push was served by the deque's wake, which claims
  whichever parked worker it finds first and, under the cooperative
  fan-out's wake scope, issued nothing at all, so the fan-out's one wake
  was the broadcast after its push loop. On Ubuntu 24.04 in a
  16-processor virtual machine on a Ryzen 7 5700G, 11
  of 12 runs of `simc_cooperative` at a width of 1024 stopped, usually
  with all fifteen peer mailboxes still containing jobs.

  A push now wakes its target worker by index whatever the wake scope
  is set to, reading the target's state with a plain load and attempting
  the claim only when that read shows it is parked. A worker that has
  published itself as sleeping checks its own mailbox, beside the
  injector, before it parks, which covers a push that arrives while it
  is going to sleep, before any wake can claim it. Each half alone leaves the hang: the
  recheck alone stalled 8 runs of 12, the two together none of 12.

  What it costs, on the 24-thread host with the two behaviors switched
  inside one binary: per park transition one injector check, one flag
  load and one `SeqCst` fence, and per mailbox push one load. Neither
  bench resolves a time cost.

  `simc_cooperative` at widths 12 to 512,
  eight rounds a side under comparable load, left 0 of 20 cells outside
  their own run-to-run spread, the cells the change touches no more
  often than the rayon cells it does not. `cold_workloads` read the old
  behavior's time over the new at 1.000 and 1.006 on a quiet box and
  0.990 and 0.951 beside twelve spinning threads, where the two
  in-process controls, the same code in both, read 0.995 and 0.988; no
  figure was outside its resolvable spread.

  The pool wakes more often:
  one traced run after an idle gap woke it 2,541 times against 1,983
  and parked it 4,926 times against 4,873, medians of five runs, each
  higher with the fix in 23 of 25 pairs of runs.

- **A spread the statistics could not resolve read as perfectly
  uniform.** The leaf-spread statistics square each leaf in units of
  256 ns, and returned zero for a window whose mean leaf was under one
  unit: `split_observer::leaf_cv_squared_per_mille`,
  `per_item_cv_squared_per_mille` for a mean item under 256 ns,
  `CallSiteState::cv2_per_mille` and the classifier tick's window
  spread.

  A plan with no call site read that zero as uniform leaves and
  turned SMT off. On the 24-thread host, with the module as it was
  before its kernels moved into the crate, three maps over 4,000
  doubles in a fresh process left eight leaves at a spread of 0 and a
  LatencyBound plan's `EffectiveUseSmt` false, in both PowerShell
  editions.

  Each now returns `None` below its resolution, as does the tick's
  per-item spread for an item under a nanosecond. SMT then stays at the
  plan's prior setting, and the split multiplier reads the steal rate
  alone, as it already did for a window with too few leaves; for the
  multiplier a low reading and no reading always gave the same result.

  The classifier reads a spread only for a mean at or above
  `port_heavy_ns` (500 ns by default), where each of these resolves, so
  no class changes, and a window whose class would depend on a spread
  it could not show sets no class. `collect_indexed_heartbeat` sends a
  site whose leaves are too short for a spread to SLAW at any size, as
  the zero did, now based on the mean it measured.

  `CallSiteState::window_spread_ticks` and `window_wall_ticks` count the
  windows whose spread could be read, and `window_cv2_per_mille`,
  `window_wall_cv2_per_mille` and their ranges cover those windows
  alone, so a window with a mean and no spread leaves them as they
  were. Get-FlynnelCallSite rows include the counts as
  `WindowSpreadTicks` and `WindowWallTicks`.

  What it costs, measured on the default path together with the CUDA
  backend's device memory, which touches no CPU dispatch path: the
  build before both against the build with both, through one load
  harness on the indexed entry and on the heartbeat entry whose router
  this moves, with a copy of the earlier build as every cell's floor,
  six trials a cell on the 24-thread 7900X and the 2700 and eighteen on
  Ubuntu 24.04 in a 16-processor virtual machine on a Ryzen 7 5700G.

  No cell's interval is below its copy's, and of 72
  cells one median is under its copy's 95 percent interval, by a
  tenth of a percent (the 7900X's heartbeat entry at 4,096 reps with
  no load, 0.996 against a copy interval from 0.997), while eight are
  over theirs. The medians ran 0.975 to 1.594 and 0.960 to 1.242 on the
  7900X's two entries, 0.939 to 1.241 and 1.023 to 1.112 on the 5700G's,
  and 0.933 to 1.065 and 0.945 to 1.092 on the 2700's.

- **Heartbeat and token-bucket spans entered a call site's classifier in
  counter ticks.** Both fillers time the serial stretch between their
  promotions with the timestamp counter and recorded the difference
  against the site as nanoseconds, which on x86_64 put a heartbeat
  site's leaf times out by the counter's rate, the factor of 4.66 the
  leaf path's conversion corrected on one bench host.

  The spans now go
  through the leaf path's conversion. The whole-input serial passes
  time their spans in nanoseconds and are unchanged. Two tests fill
  through a stretch each filler cannot promote and check that the one
  span it records is between half the items' own interval and twice the
  wall time around the fill.

- **A span's time entered its call site's per-item mean without the items
  it covered.** The heartbeat and token-bucket fillers and the whole-input
  serial passes record each serial stretch against the site as one span,
  and a span had no item count, while the site's per-item mean is its
  summed time over its summed items.

  So a site with spans and leaves
  divided the spans' time among the leaves' items: one uniform workload at
  reps 16 read 57 ns an item and class `MemoryBound` through the heartbeat
  collect, against 3 and 4 and `FineGrain` through the indexed and
  token-bucket collects, in one short run on Ubuntu 24.04 in a virtual
  machine on a Ryzen 7 5700G.

  The same mean sets a site's smallest leaf, the pool's dispatch cost over the per-item
  cost, so an inflated mean also split the site's leaves finer than its
  items' cost called for.

  A span now records the items it covered, those filled before a promotion or all of
  them at completion, and enters the per-item statistics as a leaf of that
  many items does, still at the site only.

  The fillers are called through
  `collect_indexed_heartbeat` and `collect_indexed_token_bucket`, and the
  passes through `for_each_fixed_chunk` and the helpers built on it, where
  a chunk size of one makes a one-item input the pass. A test gives each
  of the four span paths a site with four spans and nothing else, and
  reads a per-item mean equal to the summed time over the items the spans
  covered, where before there was none.

- **A token-bucket fill whose tokens under-counted its items never
  tripped on the time its documentation promises.**
  `collect_indexed_token_bucket` promotes its serial prefix when the
  accumulated tokens cross the threshold or when a heartbeat quantum has
  passed, and the filler restarted the quantum at every poll that did not
  trip, so the time trip fired only when one poll window of 32 items took
  a whole quantum. Light items with few or no tokens therefore filled
  serially however long the input.

  The quantum now counts from the
  span's start, as the heartbeat filler's does. A test fills 65,536 light
  items with no tokens, reads how many items the filler requested tokens
  for, which is the serial prefix's length, and requires fewer than all
  of them, with every slot containing its item.

- **The heartbeat quantum was a fixed count of counter ticks while the
  entry gates beside it assume 20 µs.** `HEARTBEAT_CYCLES` was 60,000
  ticks, 20 µs only on a 3 GHz counter: 12.8 µs on a 4.7 GHz one, and
  60 µs off x86_64, where the counter is a nanosecond clock. The two
  entry gates each had their own 20 µs constant.

  There is now one
  `HEARTBEAT_NS`, and both fillers take the quantum in ticks from the
  counter rate the process has already measured, falling back to the
  fixed count until something has, so a fill never pays the rate probe's
  three one-millisecond spins itself. A test converts the quantum back
  through the leaf path's own conversion and requires it within one
  percent of `HEARTBEAT_NS`.

- **With every park switch off, the park-lever changes made fine-grained
  dispatch slower.** On a 24-thread Windows host, paired by trial on one
  harness source with the host profile pinned, the quiet window at about
  5 ns an item read 0.9853 of the release before them, slower in 15
  trials of 15. Two causes, each found by bisecting the commits between.

  The right half's latch became 16 bytes and 8-aligned, and a `StackJob`
  in declaration order put it first, beside the closure slot the thief
  writes as it starts, where the 1-byte latch had been last, beside the
  result; `StackJob` is now `#[repr(C)]` with the latch declared last.
  And the join waiter's round after its spin budget grew with the park
  and timed-yield paths inside every instantiation of `join_in_worker`;
  that round is now one out-of-line, cold, non-generic function.

  Against
  the release before the levers the fixed tree still reads 0.9884 over
  40 paired trials, slower in 30, so these two changes recover about a
  fifth of the cost and about 1.2 percent remains. An 8-core desktop's
  pairs spread too widely to resolve any of the three comparisons, the
  original cost included.

  Three more changes close the rest. The join latch is one word, the
  forking worker's join parker's address with the latch state in its two
  low bits, which the parker's 64-byte alignment leaves free, so a set is
  one swap and `StackJob` has a pointer-wide latch. The join parker
  is boxed, so a worker's context no longer inherits the parker's
  alignment. And `StackJob` is 64-byte aligned.

  Timed on the tree before
  the levers plus the earlier two fixes, 40 paired trials against the
  release before the levers, read so a neighbor's load cannot move it
  (per arm, windows more than four robust scales below the arm's upper
  half dropped, then the 75th-percentile ratio with an interval from
  resampling trials): 0.9973 [0.9920, 1.0035], where the earlier two
  fixes alone read 0.9906 [0.9855, 0.9938] the same way. The latch and
  box without the alignment read 0.9945 [0.9877, 1.0003].

- **A process whose first host-profile query came from a pool worker
  calibrated on that worker's own join, and could publish the result for
  every process on the host.** `host_dispatch_profile` measures on the
  thread that calls it first. On a worker the draw's two-item joins go
  through `join_in_worker`: the worker pushes the right half to its own
  deque, runs the one-item left half and pops the right half back before
  a parked peer can take it, so the dispatch cost timed an inline pass.

  The module's chunk runner, `flynnel_run_chunks_v1`, starts its dispatch
  on a worker by design, and two PowerShell processes running typed
  blocks through it, one per edition, drew and confirmed a 100 ns record
  in a Windows host's shared store. The store declines to displace a
  cheaper record, so every honest draw after them was refused.

  A first query on a worker now passes the draw to a helper thread
  outside the pool and runs pool jobs until it ends, so the figure is an
  outside caller's dispatch whichever thread calls first, and a pool of
  one worker still finds the draw's dispatches through its own search.
  A worker that cannot start the thread draws on itself, reports that on
  stderr, and does not store the draw. `LAYOUT_VERSION` is 9, which gives
  builds with this change a table of their own, so no record written by
  a build without it is read.

  `tests/calibration_first_asked_on_a_worker.rs` queries first from a worker
  whose peers have parked, draws again from outside the pool in the same
  process, and requires the worker's figure to be at least half the outside
  one.

  On Ubuntu 24.04 in a 16-processor virtual machine on a Ryzen 7
  5700G, under the release-test profile, it fails
  on the previous commit in five runs of five (a worker's draw 131 to 180
  ns against 1203 to 1303 from outside) and passes on this one in five of
  five (1043 to 1202 against 1242 to 1372).

  A release-test build on the
  24-thread Windows host drew 100 ns from a worker in four runs of five
  on the previous commit. The gate runs the test under release-test,
  since in a debug build the inline pass costs about what a dispatch
  does.

- **A monitor wait reported its own deadline as a wake.**
  `Parker::park_until` dispatched to the wait once and returned `true`
  whatever came back, but `UMWAIT` returns on its TSC deadline as well
  as on a store to the watched line. An idle worker was therefore
  returned to its caller at every deadline with nothing to do, and the
  caller re-entered through the whole spin floor; with the 10 ms cap
  that is a worker waking a hundred times a second to find the same
  empty deque. It also broke the shutdown contract outright, returning
  `true` before any shutdown arrived.

  Both monitor arms now re-read
  state on the deadline and wait again, which is what the deadline was
  for: catching a store that went missing, not announcing one that
  never happened.

  Present since the WAITPKG arm was written and never executed, because
  no host this project measures on has WAITPKG. The MONITORX arm below
  is what ran it for the first time.

- **The MONITORX inline-asm blocks promised flags they clobbered.**
  Both cleared `ECX` and `EDX` with `xor` inside a block marked
  `options(preserves_flags)`. `xor` writes flags, so the promise was
  false and the caller's next conditional read whatever the block left
  behind; on a Zen 4 host this surfaced as `park_until` returning
  `true` straight through a shutdown. The zeros are operands now, so
  nothing in either block writes flags ahead of the wait instruction.

- **`VerifyChain` rooted over the order chunks finished, not the order
  they were submitted.** A hash chain is ordered: `update(a)` then
  `update(b)` is not `update(b)` then `update(a)`. Submitting to the IO
  pool means tasks complete in whatever order the pool runs them, and
  each folded itself in as its own task finished, so two runs over
  identical chunks could root differently. A chain whose entire purpose
  is checking whether a CPU trace and a device trace are bit-exact
  would have reported a mismatch between identical ones.

  The index is now taken on the submitting thread and a ready prefix is
  folded as it completes, with `finalize` folding whatever is left.
  Proved to fire by restoring the old behavior: both new tests fail
  on it (`arrivals [3, 1, 0, 2] rooted differently from submission
  order`, and `nothing folds while index 0 is missing`) and pass on
  the fix. Its cost is in Added, above.

- Two intra-doc links in `JobPlan::k_inner_log2` pointed at items
  behind the `gpu-peer` feature, so they resolved with that feature on
  and dangled with it off. Neither `cargo check` configuration reported
  it, because neither runs rustdoc, and rustdoc's own default for the
  lint is a warning a gate reading exit codes cannot act on. The crate
  now denies `rustdoc::broken_intra_doc_links`, which found both, and the
  doc leg of the gate can fail.

- `registered_accel_ops()` is new, because the accelerator-op registry
  could not be read at all: `registry()` was private, `AccelOp` was
  private, and `AccelOpId`'s field was private, so a caller with no id
  from `register_accel_op` had no way to look up an op. That is the
  position anything inspecting the process from outside is in.

  It returns the id, name, per-item byte estimate and bound backends
  under one read lock, with two tests: that a registered op appears
  with its bytes and bindings, and that every listed id resolves back
  to the name it was listed under, since the id is an index into a
  private vector and a mispaired listing would send every later
  `accel_target` at the wrong op.

- `watchdog::detect_with_model()` is new. `detect` read the device's
  driver model and threw it away, so a caller reporting both the model
  and the watchdog state would have loaded NVML twice for a fact that
  cannot change under a running process. Both entry points share one
  cache.

- `.gitignore` ignored `/target` only at the workspace root, so
  `pwrs/target` was untracked and unignored.

### Also in 0.6.0

#### Removed

- `JobPlan::k_gating`, `JobPlan::with_k_gating` and
  `WorkloadShapeHints::k_gating`. The field was written by three
  constructors, the builder and the shape mapping, and read by nothing.

  It could not be wired either: every worker has a KHL and an Fcl
  backing at once with an atomic tag naming the live one, and a job
  pushed to the other can be taken only while that worker's orphan-drain
  flag is set, a flag any pop or steal clears on finding that backing
  empty, so a push racing a probe leaves a job that no thread takes. Honoring the hint per
  dispatch means probing both backings on every steal, which is the cost
  the flag exists to reclaim.

  A hint with no reader cannot report that it is doing nothing, so it
  reads as working forever. Deprecating it would have left that on the
  surface for another release.

  `KGating` itself is untouched and still load-bearing:
  `calibrate_k_gating`, the per-worker `AtomicU32` tags,
  `LocalArena::migrate_all_workers_k_gating` and
  `AdaptiveDispatcher::migrate_k_gating` are the granularity K-gating
  actually has. Callers pinning a backing should use the migrate call.

  `WorkloadShape::hints()` now returns the hints that change what the
  scheduler does.

#### Added

- `CallSiteState::window_cv2_range_per_mille()` reports the smallest and
  largest per-window cv^2 across every classifier tick.
  `window_cv2_per_mille` is the latest tick of what is often
  thousands, and on Ubuntu 24.04 in a 16-processor virtual machine on a
  Ryzen 7 5700G five identical runs of the same
  harness cell read 1, 0, 527, 209 and 217 per mille, spanning both the
  uniform edge at 50 and the high-variance edge at 500. So one reading
  cannot show which regimes a run passed through, and a maximum below the
  uniform edge is what shows a spread-driven mechanism was never used
  in its own regime.

  `examples/throughput_under_load` and
  `examples/smt_recovery` print it as `cv2_window_min` and
  `cv2_window_max`, `examples/class_migration_under_load` as a
  `window_cv2_range` column, and `examples/lever_report.py` and
  `examples/smt_report.py` pass them through.
  `throughput_under_load` also takes the mode-2 block size as a ninth
  argument, because the block that clears the edge differs by host.

  The dispatch path is unchanged. `JobPlan::effective_use_smt` reads the
  latest tick deliberately: it is read per dispatch and needs the
  classification current at that moment, which goes out of date as later
  windows replace it. Only the reporting was wrong.

- `spin_adapt_decisions()` reports how many times the adaptive spin
  controller passed its 256-event gate and recomputed the spin window.
  The window alone cannot show whether the controller ran: a
  rescue-dominated workload grows the window and is clamped to the
  tuned default it started from, so `spin_window()` reads 500 whether
  the controller recomputed it on every park or never collected enough
  events to run.

  Probed on a 24-thread host with `FLYNNEL_ADAPTIVE_SPIN=1`, a
  `Streaming` shape at 8192 reps and a `FineGrain` shape at 512 both
  reported a window of 500, and which of the two had happened was not
  recoverable from any published figure.
  `examples/throughput_under_load` prints it as `spin_adapts` beside
  `spin_window`.

- `JobPlan::optimal_chunk_count_for(workers, n)` sizes the Tiny-Tasks
  model over an item count the caller names, where
  `optimal_chunk_count` sizes it over the plan's own `batch_size`. The
  model was consulted at one site in the crate,
  `collect_indexed_tiny_tasks`, which allocates and returns a `Vec`, so
  a kernel accumulating into a caller's buffer could not use it and
  had to hand-roll a leaf floor from a constant of its own. Reported by
  a consumer with the constant attached.
- `gpu_peer::device_memory_in_use()` reports bytes in use and the
  device total for the calling thread's current context, covering the
  whole device rather than this process. A caller sizing an allocation
  against the total alone collides with a neighbor the total does not
  show. Memory is what the driver exposes; utilization is not on this
  surface, so a process holding a context while launching nothing
  registers as its allocation and not as load.
- `JobPlan::resolved_workers()` returns how many workers will actually
  run this plan's work: the arena's primaries, plus its SMT siblings
  when the plan wakes them, capped by `worker_cap`. `effective_workers`
  takes the pool width as an argument and there was no supported route
  to it from outside the crate.

  The chunked walks divide by this count.

  Under the default worker sizing it equals the arena's whole width,
  because the per-node count defaults to the node's logical threads and
  no SMT extension is spawned when the primaries already cover them. It
  diverges only under `FLYNNEL_SCHED_PHYSICAL_ONLY=on`,
  `FLYNNEL_SCHED_SMT=off`, or an explicit `FLYNNEL_SCHED_WORKERS` below
  the logical count, where the siblings exist and park unless a
  dispatch with `use_smt` wakes them.

  There `NumaArena::total_workers`
  counts threads that exist rather than threads that run, and sizing a
  plan against it overstates parallelism twofold, requesting chunks
  about 1.4 times too narrow. The arena's own doc gave that 24-against-12
  example without saying it describes the non-default sizing.

#### Changed

- `for_each_chunk_indexed_min_leaf` and `for_each_chunk_triple_min_leaf`
  derive their leaf width from the Tiny-Tasks model when the plan
  has both `estimated_per_item_ns` and `task_overhead_ns`, treating
  the caller's `min_leaf` as a floor under the derived width rather
  than as the whole width. A per-item cost the entry probe measured
  counts as given, so a plan supplying only `task_overhead_ns` gets
  the model on this host's own measurement. A plan with neither
  hint, or only the per-item cost, splits exactly where it did: no call
  site in `src/` sets `task_overhead_ns`.

- Every helper taking `min_leaf` documents what the parameter bounds.
  It is a floor on leaf size, not a granularity leaves are multiples
  of, so `items.len() / min_leaf` caps the leaf count at any worker
  count; a consumer read it as a granularity, tied it to a cache
  blocking width, and turned a four-cell blocking sweep into a sweep of
  parallel-leaf count. `for_each_chunk_min_leaf` bounds from the
  opposite side, capping what `adaptive_min_leaf` may return, and
  `for_each_chunk_ref` takes a chunk width rather than a bisect bound.

- A declared matrix-extension `hw_class` no longer promotes a batch of
  one. One item is one leaf, so there is nothing to split and the
  dispatch can only add its own cost. A consumer's sweep on an
  AMX-emulating strip measures a one-tile grid at 2,388 ns serial
  against 2,827 ns dispatched. The promotion is still too eager above
  one: the same sweep has a 2x2 grid at 0.94x and a 4x4 at 2.71x, so
  the crossover is between 4 and 16 tiles and is not yet measured.

- A declared matrix-extension `hw_class` promotes the scheduler tier.
  `with_hw_class` set a field that nothing outside tests read, under a
  `SchedTier` doc naming `hw_class` among the inputs the tier is
  selected from.

  The smallest tile a caller can mean by `AmxBf16`,
  `AmxInt8`, `Sme` or a tensor-core class is a multiply-accumulate over
  a 16x16 block, orders above the dispatch the inline fold weighs
  against, so the tier selection now treats such a class as heavy per
  item alongside an explicit per-item cost and `use_smt`. The vector
  classes add nothing to what the batch size gives and still change
  nothing. `SchedTier`'s doc now lists what the selection reads.

- Five noisy-host mechanisms ship behind runtime switches, every one
  off by default, read once per process from the environment:
  `FLYNNEL_LEVER_ONCORE_SPREAD`, `FLYNNEL_LEVER_BATCH_WEIGHT`,
  `FLYNNEL_LEVER_SMT_WINDOW`, `FLYNNEL_LEVER_ALLOWED_WIDTH` and
  `FLYNNEL_LEVER_CALIBRATION_REFUSAL`. `sched::levers::describe` reports
  their state for a harness to print beside a result.

  Off is what shipped before them, so a consumer who sets nothing gets
  the behavior it already had. Each has to earn its default against the
  same code without it: never slower on a quiet host, faster on a
  contended one. A switch is what makes that measurable: one binary
  runs both arms, so the comparison has no difference in commit,
  harness, build or machine.

  Environment rather than cargo features, because a feature is chosen at
  build time and an A/B across one needs two binaries that differ in
  more than the feature.

  The entries below describe what each switch does when it is on.

- `FLYNNEL_LEVER_ONCORE_SPREAD`: a call site's classifier takes its
  per-item spread from the thread's own clock, and still takes its mean
  from wall time.

  Wall time rises both because the work is irregular and because the
  thread lost its core, and preemption affects some leaves and not
  others, so it enters a wall-time spread as variance indistinguishable
  from the work's own. A thread's clock does not advance off a core, so
  a preempted leaf reports what it cost rather than what it waited. The
  sampled path brackets each leaf with both clocks; a window that
  had no on-core reading is classified on wall time, as every window
  was before.

  Which dispatch entries it covers: the bracket is taken by the
  sampled leaf recorder, and only the plain steal-driven bisect calls
  that, so the switch changes what `for_each_chunk` and
  `for_each_chunk_min_leaf` record and nothing else. The indexed and
  triple bisects time every leaf through a recorder with no bracket, so
  a site dispatching through `for_each_chunk_indexed`,
  `for_each_chunk_indexed_min_leaf` or `for_each_chunk_triple_min_leaf`
  takes no on-core reading whatever this switch is set to. A caller can
  tell which case it is in from `CallSiteState::oncore_items`, which
  stays at zero when no leaf was bracketed.

  Measured paired inside one process, where the two figures cover the
  same leaves and differ only in which clock timed them: across a load
  event the wall spread rose more than the on-core spread in every one
  of six trials on the gather shape, with the two agreeing on the quiet
  window either side of it.

  The on-core ticks are never converted to nanoseconds. On Windows that
  clock counts executed cycles against a fixed-rate elapsed counter, so
  a conversion would bring the achieved-to-base clock ratio into every
  figure; a cv^2 is a ratio and a common factor cancels out of it. They
  have their own item count, because the sampled path takes a reading
  for some leaves and not others and each figure divides by the items it
  covers.

  Two clock pairs per sampled leaf, taken only on the sampled path.
  Each worker pays for its own sampled leaves, so what a dispatch adds
  is that cost times the sampled leaves one worker ran, not times the
  whole dispatch's.

  The cost is not a constant, and not a constant per target either.
  Measured with `examples/clock_cost.rs`, in nanoseconds, where the
  bracket is two pairs and the last column is that amortized at the
  sample stride:

  | host | thread clock | elapsed | bracket | per leaf |
  |---|---|---|---|---|
  | Ryzen 9 7900X, Windows, quiet | 206.8 | 6.1 | 425.7 | 53.2 |
  | Ryzen 7 5700G, Ubuntu in a virtual machine | 670.6 | 28.6 | 1398.4 | 174.8 |
  | Ryzen 7 5700G, Ubuntu in a virtual machine, busier | 973.4 | 38.1 | 2022.8 | 252.9 |

  On Linux and FreeBSD the thread-clock half is
  `clock_gettime(CLOCK_THREAD_CPUTIME_ID)`, which the vDSO fast path
  refuses, so it enters the kernel; on Windows it is
  `QueryThreadCycleTime` against `rdtsc`. Two readings on that virtual
  machine
  differ by 1.45x, so the machine and what runs on it vary more than the
  target does. A caller sizing anything against this figure should read
  it on the host rather than assume one.

  What it is against: at a per-item cost of 1 ns a 256-item leaf is
  256 ns, and the bracket is most of it. At 2 us an item the same leaf
  is 512 us and the bracket is a fraction of a percent. The switch also
  has an effect only in the second regime, because
  `classify_observed` returns on the mean alone below `port_heavy_ns`
  and never reads the spread this improves.
- `FLYNNEL_LEVER_BATCH_WEIGHT`: a leaf batch is recorded at the share of
  its interval the pool spent on a core, and every sum a call site
  stores, and the count it is divided by, includes that weight as a
  factor, so the means do not move and only a contended batch's
  influence does.

  The pool ticks are recorded either way, because that
  clock pair is read regardless and a site's reported occupancy should
  not depend on which arm is running. `leaf_count` stays a
  count of leaves, because the sample guards and the classifier quantum
  read it, and a batch whose ends did not both have an on-core reading
  counts as a whole batch: no reading is not evidence of contention.

  This weighting affects the class through the split rather than through
  the figure the classifier reads (the chain runs weight, cv^2, SMT
  setting, leaf floor, split), so it separated from the baseline on an
  adaptive routing and on neither pinned one. It is kept because a
  contended sample counting for less is right on its own terms, and it
  is not what the spread change above depends on.

  It changes a figure only where batches differ in the share they had.
  Each statistic divides a weighted total by a weighted count, so a
  share every batch in the window shares cancels exactly: a host that is
  contended steadily moves nothing here however contended it is. What
  the weighting is for is a window with contended batches and quiet
  ones together, which is what `examples/throughput_under_load.rs` makes
  with its `duty_ms` argument.
- `FLYNNEL_LEVER_SMT_WINDOW`: `JobPlan::effective_use_smt` sets SMT from
  the window the site's classifier last read rather than from its
  lifetime cv^2, falling back
  to the lifetime figure only until a window has been classified. The
  lifetime figure is an equal-weight average over every leaf a site has
  ever run, so a contended stretch could be diluted only by running
  enough later leaves to outweigh it, and an SMT setting based on it
  did not return when the host went quiet. The window is also the
  quantity `cv2_low_per_mille` bounds when a class is set.
- `FLYNNEL_LEVER_ALLOWED_WIDTH`: `JobPlan::resolved_workers` caps by the
  CPUs the process may currently use, through the new
  `sched::host_width::allowed_parallelism`. The
  pool is spawned once and its threads outlive a change to the process
  affinity mask or the cgroup CPU quota, so a host that has narrowed
  since startup left the arena counting workers that cannot get a
  core.

  `std::thread::available_parallelism` honors both and is re-read
  at most every 250 ms, because the read costs a syscall and on Linux
  a cgroup read. A failed query is reported once, naming the error and
  the width in use, and the last successful reading stays in use: one
  is a width a genuinely pinned process has, so resolving an error to
  one would cut the pool to one worker wherever the query is
  unsupported.

  The cap binds only where the allowed width has actually narrowed. A
  busy neighbor does not move the affinity mask or the cgroup quota, so
  on a merely contended host this switch caps nothing and changes
  nothing. `examples/width_narrowing.rs` reports the allowed width and
  the resolved worker count beside each window so a run shows which
  case it was in.
- `CpuCalibration` records the occupancy its draw ran at, and
  `CALIBRATION` layout version rises from 4 to 5, so the first start on
  any host after this measures again. The spread a record already
  had shows whether its samples agreed with each other; it cannot show
  whether they agreed on the wrong number, which is what a draw taken
  while a neighbor was using half the machine produces: every sample
  slow, and slow by about the same amount.

  The figure gates nothing: the
  share of free cores is a continuous property of a host rather than a
  state it is in, so no cutoff separates a contended draw from a clean
  one, and a reader with two records can prefer the better-drawn one.
  `OCCUPANCY_UNRECORDED` is distinct from zero, which is the share a
  thread that never ran on a core genuinely reports.
- `CpuCalibration::new` takes the occupancy as a sixth argument, which
  is a breaking change for a caller constructing one directly.
- `OccupancySample::per_mille` reports the same fraction as `percent` at
  a thousandth rather than a hundredth. Ten per mille is the whole
  distance between a pool that had all its cores and one that lost a
  hundredth of them, which is what a reader comparing two records is
  looking at.
- `FLYNNEL_LEVER_CALIBRATION_REFUSAL`: a calibration draw no longer
  displaces one taken on a quieter host.
  `publish` overwrote whatever the table contained, so a process
  measuring while a neighbor was using half the machine replaced a
  better-drawn record and published its own for every later process to
  read. `WriterGuard::publish_if_better` compares the two records
  instead.

  It is an ordering between two records, not a threshold on either. No
  occupancy is called good or bad: the share of free cores is a
  continuous property of a host rather than a state it is in, so a
  cutoff would be a policy about how much of a machine a calibration
  requires and would have to be argued as one. Two records can still
  be compared without settling that.

  The comparison runs only where it can order the two records. An
  incumbent whose own samples disagreed is replaced whatever it was
  drawn at, because its spread already shows it does not describe the
  host. Where either record lacks an occupancy the two cannot be ordered
  and the offer is published, so a platform with no thread clock cannot
  freeze the table. A tie publishes, because the fresher draw describes
  the host now. A refusal returns `PublishOutcome::KeptIncumbent` naming
  both figures rather than passing silently.

  The comparison never runs and the switch changes nothing, on any
  host. A consumer setting it should expect no behavior change until
  that is fixed.

  `publish_if_better` has one caller: the branch `stored_or_measured`
  takes when the stored record is absent or failed
  `CpuCalibration::is_trustworthy`. `prefers_incumbent` returns `None`
  on its first line unless the incumbent passed the same check. A record
  that passes is returned before that branch runs and is never
  offered for comparison, so the two conditions cannot both hold.

  The unit tests build a `CalibrationStore` directly and call the guard
  with an incumbent they build themselves, which is why they pass while the
  path a process takes is never exercised.

  Making a stored record something a fresh draw can displace is what
  would deliver an incumbent to the comparison. Until then
  `CpuCalibration::occupancy` is provenance a reader can inspect and
  nothing acts on.
- `sched::par_iter::sample_iqr_per_mille` reports the interquartile
  range of a sorted sample set over its median, beside the existing
  `sample_spread_per_mille`, which reports the full range over the same
  median. Nothing reads either, and the pair is reported together
  because having both is what showed that neither works for this.

  A range is set by the two extreme samples, which a median is built to
  ignore, so one scheduling hiccup in nine sets it. The interquartile
  range fixes that and does not fix the thing that matters: measured
  across three load levels on two hosts, both invert.

  Under saturation every sample
  in a draw is slowed by about the same factor, so the samples agree
  with each other while the medians independent draws produce scatter
  enormously. On Ubuntu 24.04 in a virtual machine on a Ryzen 7 5700G
  the interquartile range read 128 per
  mille quiet against 86 saturated, while the medians of independent
  draws went from 83 to 432,299.

  The consequence for a caller: a dispersion figure taken over one
  draw's samples does not show whether that draw's median is
  reproducible, and under load it shows the opposite. The figure that
  shows it is the disagreement between two draws, which on the same data
  separated those conditions by 14,149 times where the samples' own
  spread separated them by 2.4.
- `examples/clock_cost.rs` times what a thread-clock read costs on the
  running host and what the sampled leaf bracket amortizes to at a given
  stride, timing each half as the platform runs it -
  `clock_gettime(CLOCK_THREAD_CPUTIME_ID)` against `Instant::elapsed` on
  Linux and FreeBSD, `QueryThreadCycleTime` against `rdtsc` on Windows.
  It refuses to run where there is no thread clock rather than reporting
  the cost of returning an absence.
- `examples/width_narrowing.rs` times dispatch throughput while the CPUs
  the process may use are reduced during the run, printing its pid
  before it starts so a driver can narrow it partway through. It exits 3
  when every window had one allowed width, because a run the narrowing
  never touched produces the same rows as a switch with no effect.
- `sched::spin_adaptive` reports whether the park-versus-rescue
  controller is running, after the environment has been read. The window
  `sched::spin_window` returns is at its tuned default both when the
  controller is off and when it is on and its measurements leave it
  there, so a caller reporting only the window cannot tell those apart.
- `examples/throughput_under_load.rs` takes the per-item cost and
  whether it varies with the index. A workload whose items all cost the
  same gives the call-site classifier a per-item spread of zero, and
  every adaptive mechanism here reads that classifier, so such a
  workload cannot show any of them doing anything. The irregular shape
  varies the cost over `1 ..= 2 * reps - 1`, keeping the mean at `reps`
  so the two shapes are comparable in total work.

#### Fixed

- The GPU tests no longer report a neighbor as a Flynnel regression.
  `gpu_peer_team`'s barrier assertion and `gpu_peer_wave_calibration`
  are wall-clock, and the device lock in the test tree excludes
  Flynnel's own test binaries and nothing else, so a process from
  another project can be using the device and the reading then measures
  that process.

  A 48-block team cannot assemble until that many streaming
  multiprocessors are free, so it is the size that suffers: on one host
  the same binary at the same commit read 267,104 ns quiet and
  2,369,440 ns loaded, a spread of about nine times, while teams of 2,
  4 and 8 barely moved.

  Both tests now sample device memory across
  their timed region through the new `gpu_peer::device_memory_in_use`
  and report a reading taken against foreign residency as unmeasured
  rather than failed, printing rather than skipping quietly. The
  threshold is the run's own measured footprint, not a number set by hand.
  Deadline expiries are still asserted unconditionally: a team that
  missed its deadline missed it whatever else was resident.
- The wiki's `JobPlan` reference contained four claims the code does not
  support, each the published form of a defect this release corrects.
  `task_span_ns` was documented as "currently unused in
  `optimal_chunk_count`; reserved for span-aware extensions" and the
  formula beside it divided by the overhead alone.

  `k_gating`'s entry
  described a per-call backing selector and the builder table said the
  hint made "this dispatch land on a pinned backing"; both entries are
  gone with the field they described. `k_inner_log2`
  described a kernel naming `mul_slice` and `add_slice` that this crate
  does not contain. `hw_class` named only a mode-region path and not the
  tier promotion.

  The reference now also documents
  `optimal_chunk_count_for` and `resolved_workers`, and the scheduler
  reference states what `min_leaf` bounds on each helper that takes it,
  which is the sentence a consumer needed and did not have.
- `with_task_span_ns` and `with_k_inner_log2` have an effect. Both
  shipped in 0.5.0 setting a field that nothing in the crate read, so a
  caller setting either got no error, no effect, and no way to tell.
  `task_span_ns` is now the other half of a chunk's fixed cost in
  `JobPlan::optimal_chunk_count`, which divides by `overhead + span`
  rather than by overhead alone: a larger span yields fewer, coarser
  chunks, and an unset or zero span leaves every existing split exactly
  where it was.

  `k_inner_log2` resolves through the new
  `JobPlan::k_inner_lanes` to the cell count
  `gpu_peer::linalg::cpu::gemm_batched_lanes` handles per k-iteration,
  which `gemm_tandem_batched` now uses for the CPU half of its split.
  Every output cell accumulates over `k` in the same order against the
  same operands at every width, so the result is bit-identical to the
  one-cell loop and the device-parity oracle `cpu::gemm_batched` is
  untouched.
- `k_inner_log2`'s documentation described a kernel this crate does not
  contain, naming `mul_slice`, `add_slice`, `FpN<N>` widths and a
  scalar fallback, and recommended widths per instruction set. It now
  states what reads the hint and what that does, and recommends no
  width: which one pays is a property of the host and the matrix shape,
  and `benches/gemm_k_inner.rs` measures it.
- `tests/no_hint_is_silently_dropped.rs` asserted only that these two
  builders stored their value, which a hint wired to no reader passes
  forever, under a file whose name claims that cannot happen. Both now
  have an assertion that the hint changes what it names, and the header
  says a round-trip assertion is not coverage.

## 0.5.0

This release is **0.5.0, not 0.4.1**: it changes public signatures under
`sched::occupancy`, and in a `0.x` version the minor position is where a
breaking change goes.

Two things a consumer has to do rather than read:

- **A manifest pinning `flynnel = "0.4"` will not resolve this release.**
  Cargo reads `"0.4"` as `>=0.4.0, <0.5.0`, so the build keeps resolving
  the older crate, reports nothing, and looks exactly as it would if the
  release had never happened. Change the requirement to `"0.5"`.
- **`thread_on_core_ticks`, `OccupancySample` and
  `OccupancySample::percent` have new signatures, and
  `HAS_THREAD_CLOCK` is gone.** The Changed entry below says what each
  became and why. A caller that only read the occupancy percentage needs
  to decide what it does when the figure is absent, which is the point
  of the change.

### Changed

- A call site's measured class is set from the cost of one item and
  the spread of that cost, not from whole-leaf times. A leaf's time
  scales with the items in it, and how finely work is split follows from
  the class, so classifying leaf times made a class self-reinforcing:
  a uniform-item site that once left `Streaming` could not return, and
  measured 18 percent below `Streaming` on fine-grain work for as long
  as it stayed there.

  Every leaf recorder now records its item count,
  and `CallSiteState::per_item_ns` and `per_item_cv2_per_mille` report
  what the class was set from. A window whose samples have no item
  count, such as the heartbeat's serial spans, still classifies on leaf
  times.

- The recursion floor comes from the site's measured per-item cost
  rather than from `use_smt` used as a sign that the items are heavy. A
  class that turns SMT on no longer drops the floor to one item, which
  is how a 5 ns item could get its own dispatch.

- Leaf times enter the classifiers in nanoseconds. `read_tsc` returns
  raw counter ticks on x86_64, and every consumer (the class bands,
  `effective_use_smt`, the split multiplier, the site's window) read
  them as nanoseconds, so every boundary was off by the tick rate: a
  factor of 4.66 on one bench host. The conversion happens once per
  batch, from a rate measured once per process. On other targets the
  fallback clock now measures elapsed time rather than reading about
  zero.

- A thread's on-core count shows whether it was measured, so a platform
  that cannot read one can no longer be mistaken for a thread that got
  no core. `thread_on_core_ticks` returns `ThreadTicks`, either
  `Measured(ticks)` or `Absent(reason)`, where the reason separates a
  platform with no such clock from a clock that failed to read: the
  first is permanent and the second is a fault.

  `OccupancySample` becomes an enum with a `Measured` and an `Unmeasured` case, and
  `percent` returns `Option<u32>`, whose `None` is an interval nobody
  measured. `HAS_THREAD_CLOCK` is gone: it stated the same fact as the
  returned value, and two mechanisms for one fact drift apart.

  This changes the signatures of `thread_on_core_ticks`,
  `OccupancySample` and `OccupancySample::percent`, all public under
  `sched::occupancy`.

  A batch of leaves whose on-core count is absent at either end now
  contributes neither figure to its call site, where before it would
  have added elapsed time against no on-core time and read as a site
  whose workers never ran on a core. The ratio is therefore taken only
  over batches that were measured, on every platform.

  The arm that reports no clock is compiled by none of the gated hosts,
  which are Windows, Linux and FreeBSD. The behavior a platform without
  a clock would get is tested on every host by constructing the values
  directly, and a separate test asserts that each gated host does read
  its own thread clock, so an arm that goes dead fails a test instead
  of reporting zeros.
- A global frontier's `imbalance_per_mille` is taken over the blocks a
  generation could cover rather than over the team.

  The frontier is
  dealt in runs of one block's threads from rank 0, so a generation of
  `n` ids covers only its first `ceil(n / threads per block)` blocks,
  256 of them at the poller's launch; measuring the
  largest block's share against the whole team therefore scored a
  generation that covered one block as the worst imbalance possible,
  `1000 * team`.

  Since the figure records the largest reading of the wave,
  and a wave with fewer roots than a block has threads always starts
  with such a generation, the counter reported `1000 * team` for the
  whole run whatever the later generations did.

  It was measured at
  exactly 8000, 24000 and 48000 across 36 cells at teams 8, 24 and 48,
  with no variation at any depth or in any round: a constant, not a
  measurement. A partition is unaffected: every block there has a region
  of its own, so the blocks that could have work are the team.

- A call site's per-item cv^2, the figure that sets a class above
  the port-heavy boundary, is formed in 128 bits from the recorder's
  scaled sums with no integer variance in between.

  It used to move in
  steps of `1000 / (mean^2 >> 16)` per mille, 26 at 1.6 us per item
  and 333 at the 500 ns bottom of the heavy band, against class edges
  at 50 and 500, so a site whose items cost a few microseconds read a
  cv^2 of 0, 25 or 51 depending on how a window's sums rounded and
  crossed the Streaming/MemoryBound edge tick to tick.

  Measured on a
  1.6 us-per-item shape on a quiet host: the class flapped on both the
  adaptive and the pinned arms before, and stays in one class on every
  trial after, at the same wall. `CallSiteState::per_item_cv2_per_mille`
  and `window_cv2_per_mille` report the corrected figure; the integer
  mean is the one rounding left, at most `2 / mean` per mille.

### Added

- A call site measures what acting on its class is worth. The site runs
  a routing A/B on its own counters: one arm is the plan its measured
  class re-derives, the other the plan as the caller built it. It
  explores both, uses the faster by moving average, and re-tests on a
  cadence, so a class that stops describing the work costs the trial
  rate rather than every dispatch until it is corrected.

- `CallSiteState::window_mean_ns`, `window_cv2_per_mille` and
  `window_ticks` report the delta window the latest classifier tick
  classified: its mean leaf time in nanoseconds and its cv^2 per mille,
  which are what the site's measured class is set from, and how many
  windows have been classified. `cv2_per_mille` stays the site's
  lifetime figure. `examples/class_migration_under_load` prints them
  beside the class, with the sizes, counts, mean times and cv^2 of the
  leaves each row's interval ran, and takes `adaptive` or `pinned`
  routing so a class's effect on the split can be told from the load's.
- A user op can keep its slot. Returning `USER_OP_YIELD`
  (`FLYNNEL_USER_YIELD` in the CUDA source) leaves the slot in the ring
  with no status written, and the poller runs the same op again on its
  next pass, after its stop, generation and quantum checks. So an op can
  pace itself across passes and quanta while its state stays in VRAM.
  Only the return value of thread 0 of rank 0 counts. A failing op, or a team that does not
  assemble, still retires as before. The pre-generated PTX is rebuilt
  from the new source.
- A user op may address a `pin_bulk` span. Its byte count is now bounded
  by the end of the resident pool rather than by one pool block.
- `gpu_peer::watchdog` reads which GPU watchdog can reset a device. On
  Windows it reads the TDR level and delay from the registry and the
  driver model from NVML, both loaded at run time with no new
  dependency. TCC devices are outside TDR and level 0 disables it, and
  every failed read is named in the result.
- `gpu_peer::wave`: segmented waves across a lane's team. A wave runs a
  set of segments in generations on every block of the team, with its
  state in one resident span. `kernels/gpu_peer_wave.cu` is composed
  with the user source and provides:
  - a push index and an arena over `atomicAdd`;
  - a per-generation cross-block barrier with its own deadline and
    instrumentation. On a global frontier, block 0 reads the push count
    once every other block has arrived and publishes the next range, and
    every block takes its range from that;
  - a global frontier, or per-block frontiers that deal pending
    segments out evenly every N generations;
  - a slice end at which block 0 waits for every block;
  - a failure report that names the lowest failing segment;
  - a self-timed stop from the measured longest generation against a
    budget derived from the detected watchdog.

  A slice that stops early yields to run again on the device, or retires
  for the host to continue. `GpuPeer::create_wave`, `submit_wave`,
  `wave_stats` and `release_wave` drive it from the host.
  `wave::plan::plan` sets a global frontier or a partition, and the
  rebalance interval, from the calibrated barrier and rebalance costs
  and an observed imbalance. A best interval of one generation is
  planned as a global frontier.
- `GpuPeer::calibrate_waves` measures a device's wave costs at its team
  size: the barrier, the start skew, a rebalance's fixed cost and its
  copy per pending id, the fixed and per-segment cost of a slice round
  trip, and the longest generation. It runs Flynnel's own tree op
  (`layout::OP_WAVE_CALIBRATE`), which composing any user source brings
  into the poller module. The costs stay on the peer and are stored on
  the device record, and `GpuPeer::wave_costs` returns them. A later
  peer on the same device at the same team size starts with them.

  `WaveCosts::plan_inputs` turns the costs and a wave's stats into the
  planner's inputs. A global frontier records its per-generation
  imbalance. `WaveStats` also reports the ids moved by rebalances, the
  time block 0 spent in them, and the summed slice time.
- A wave can have a reorder buffer (`WaveSpec::rob`), with a record per
  segment id and a row per root.
  - Segments link their children with `flw_push_child` and report
    themselves expanded, refused or retired.
  - While the other blocks wait at a barrier, block 0 commits each row in
    pre-order over (parent, ordinal). It stops at the first pending or
    refused segment, and the row records its lowest refusing id.
  - `GpuPeer::wave_rows` reads the rows.
  - Between slices, `push_wave_segments` and `report_wave_segments` add
    host-run segments to the same span.
- `GpuPeer::fetch_bulk_at` and `write_resident_bulk_at` read and write a
  resident span at an offset.
- `GpuPeerConfig::lane_teams` gives each lane its own team width, so one
  peer serves narrow waves from a one-block lane and wide ones from a
  wide lane. A wave's barrier is paid by every block of its team whether
  or not that block was dealt work: a global frontier covers only its
  first `ceil(n / threads per block)` blocks, so a wave whose
  generations fit inside one block's threads ran faster on a team of one
  than on any wider team at every depth measured, and the only way to
  get both widths from Flynnel was two peers.

  Now `GpuPeer::create_wave_on_lane` lays a wave out for a named lane's
  team and pins it there; `GpuPeer::lane_team_size` reports each lane's
  width; `GpuPeer::pin_bulk_on_lane` sets a handle's lane. Each entry
  is clamped to the device's streaming multiprocessor count and reported
  the way `blocks_per_lane` is, and a config naming some lanes but not
  all is refused rather than padded.

  The kernel is unchanged: every lane
  was already launched as its own grid at a width the kernel is given.
  `create_wave` refuses a peer whose lanes differ, since the lane the
  pool would use may not run the width the wave was laid out for;
  `team_size` and `calibrate_waves` describe lane 0.
- `GpuPeerConfig::user_ops_nvrtc_options` passes NVRTC options to the
  composed user-op module, such as `--fmad=false` for a kernel that must
  match the host bit for bit. A composed module is compiled once per
  process for each source and set of options, and
  `GpuPeer::user_ops_compiles` counts the compilations.
- `GpuPeer::team_size`, the blocks each lane actually runs.

### Changed

- `GpuPeer::init` clamps `blocks_per_lane` to the device's streaming
  multiprocessor count whenever the driver reports one, and reports the
  clamp on stderr. A team wider than the device loses ranks at its
  barrier.
  Measured on an RTX 5070 with 48 SMs, 64-block teams expired generation
  barriers in both passes of the barrier probe (2,496 and 704), retired
  slots incomplete and stalled the kernel, while teams of up to 32
  blocks ran clean. `team_size` returns the size in use, and it is the
  `team_size` a user op receives.

- An oversubscription factor the caller set with
  `with_oversubscription_log2` now applies to the seed-depth route, which
  is what `for_each_chunk` and `for_each_chunk_indexed` take when the
  plan has an authoritative per-item estimate. It was read only on
  the routes that take a split budget, so the override did nothing
  exactly when the caller had supplied the per-item cost the docs call
  for.

  It shifts the depth rather than scaling the target.
  `adaptive_seed_depth` derives a depth from the estimate, applies the
  worker floor and the hysteresis stabilizer, then adds the log2, capped
  at one leaf per item. Both of those stabilizers already work in depth,
  and the two orders agree only when the target is already a power of
  two: on a target of 51 with a factor of 2, scaling the target gives
  102 and seeds 128, while shifting the depth rounds 51 to 64 and then
  doubles it.

  Only a factor the caller set applies. One that arrived from a profile
  or a measured class does not, and neither does the process-global split
  multiplier, so on this route the only oversubscription is one the
  caller requested. `oversubscription_log2_explicit` is what separates
  the two.

  A plan that sets no factor seeds what it seeded before.

### Fixed

- A deque-shape cooperative fan-out wider than one worker's ring could
  hang, with the dispatching worker spinning and every other worker
  parked. `cooperative_join_n_flat` at N = 1024 on a 24-worker host is
  where it was caught; any caller taking the deque shape with more
  than `ADAPTIVE_SLOT_CAPACITY * JOBS_PER_SLOT` closures could trigger
  it, which is 768 at the shipped values.

  The fan-out pushed all N-1 closures onto one worker's tier before
  waking anybody. Those pushes go through the burst path, which
  publishes to a ring of 256 slots holding three jobs each, and
  publishing to a full ring spins until a consumer frees a slot. The
  only wake came after the push loop. So past 768 jobs the producer
  waited for a consumer nobody had woken and could not get to the line
  that would have woken one.

  ```text
     N   jobs pushed   ring holds 768
   512          511    fits
   768          767    fits, just
  1024         1023    over by 255
  ```

  Whether it hung depended on timing: if peers left awake by a previous
  dispatch happened to drain the ring, the push completed. That is why
  it appeared as an intermittent hang at one width rather than a
  reproducible failure at a threshold.

  The first slot's worth still bursts and is then published and
  broadcast, so peers drain while the rest is pushed; the deque path's
  per-push wake is measured at 3.7x on N=8 and is kept. Past that the
  push refuses instead of waiting, and the caller runs a refused
  closure inline. That bound is the one `try_push_tier` already applied
  to the single-push path after the 65,536-item hang; the burst path
  had not taken it.

  Below one slot's worth nothing changed, so narrow fan-outs take the
  same path as before.

  The widths that do change are measured, because deferring the first
  broadcast had been measured at 3.7x on N = 8 and the early wake had
  to be shown not to undo it. Both trees at N = 8, 12, 16, 24 and 32,
  four passes alternating which tree ran first, every width in both
  registration orders, on a 24-worker Zen 4 under a measurement lease.

  No width regresses. Nine of the ten cells run faster on the fixed
  tree, by 0.9 to 7.7 percent, and the tenth is 0.9 percent the other
  way, which is inside the spread of one binary measured against itself
  across two passes.

  How much of that is the change is not separable on this host, and the
  reason is worth stating rather than rounding away. Three of the four
  arms in that sweep run the same push loop at these widths: the
  mailbox entry point gates at 32 times the worker count, which is 768
  here, so below it that arm runs the deque branch too. They agree with
  each other, which is a second reading rather than a control.

  The one arm this change cannot affect is the rayon comparison, and across
  these ten cells it moves between 7 percent faster and 32 percent
  slower with no pattern, so it bounds nothing. The tree-shape arm is a
  control at N = 8, 12 and 16, where it moves under half a percent in
  one registration order and up to 4 percent in the other.

  So the claim this entry makes is the one the measurement supports:
  the fix does not cost the narrow widths anything.

- The crate builds and lints on Linux and FreeBSD. Three defects were in
  code one platform compiles and the other does not, so a Windows-only
  gate could not detect any of them: an undocumented public function in the
  non-Windows arms of `thread_on_core_ticks`, which failed
  `deny(missing_docs)`; a nested `if let` pair in the Linux NUMA probe,
  which clippy rejects at `-D warnings`; and the TDR defaults in
  `examples/gpu_peer_generation_barrier`, read only by `cfg(windows)`
  code and therefore dead elsewhere.

  A malformed entry under `/sys/devices/system/node` is now reported on
  stderr rather than discarded. An entry whose name does not begin with
  `node` is not a node and is skipped as before; one that does and whose
  suffix is not a number is named, since nothing else would report that
  the topology was read from fewer nodes than the directory offered.

  The leaf-floor test that covers the per-item recursion floor asserted
  an exact leaf count, which occurs only above a particular
  `pool_dispatch_cost_ns`. That figure is measured per process and moves
  with load, so the test passed on a loaded host and failed on a quiet
  one. It now asserts what the floor must satisfy on any host: never above the
  caller's cap, never one item per leaf, and unless the cap binds first,
  one item fewer would not cover a dispatch.

- A host with no NVIDIA driver gets the error the API documents instead
  of an aborted process. cudarc resolves its driver symbols lazily and
  panics when it cannot load libcuda, and both `CudaBackend::with_device`
  and `GpuPeer::init` made a driver call with no probe, the second
  while documenting that it never panics when no device is present,
  which is the contract a CPU-only fallback relies on.

  Both now check
  that the driver loads first, through the cached availability probe and
  then `is_culib_present` against cudarc's own candidate library names.
  In `GpuPeer::init` the check comes before the current-context read,
  which also calls the driver. On a GPU-less host the lib suite goes from
  seven aborting tests to none.

- `GpuPeer::create_wave` reads a device's watchdog once per process
  rather than once per wave. `watchdog::detect` loaded NVML, initialized
  it, read the driver model and shut it down on every call, and
  `create_wave` calls it for every wave whose slice budget is `Detected`.

  Measured on an RTX 5070 by a consumer crate, that was a flat 24.8 to
  28.2 ms per wave across spans from 120 to 41 000 ids (indifferent to
  span size because none of it was the span), and 99.7 percent of the
  time spent setting a wave up. The driver model and the TDR settings
  describe hardware and a driver configuration a running process cannot
  change, so the reading is stored per device.

- Occupancy reads a thread's own CPU time on FreeBSD, where it
  previously read nothing. `thread_on_core_ticks` had a Linux arm and a
  fallback returning zero, and FreeBSD took the fallback, so a spinning
  thread there reported no time on core. The per-thread CPU clock exists
  on that kernel; its id is 14 where Linux numbers the same clock 3, so
  one implementation now covers both and the id is set per kernel.

  The zero that fallback returns is no longer ambiguous. It meant both
  that a platform has no such clock and that a thread genuinely spent no
  time on a core, and `OccupancySample::percent` guarded only a
  zero-length interval, so a real interval with no clock read 0 where
  the module documents full occupancy. `HAS_THREAD_CLOCK` states which
  case a reader has, and `OccupancyWindow::sample` reports the
  interval as owned where the fraction is unknowable: the reading that
  leaves the scheduler's settings as they were, rather than the one that
  would change them by treating every interval as idle.

### Scheduler

- The cooperative fan-out's mailbox gate moves from the worker count to
  32 times it. Below the gate a fan-out takes the deque shape, which
  distributes through the parent's own deque and random peer-steal;
  at or above it, the mailbox shape, which pushes each closure to one
  worker's mailbox.

  A call to `cooperative_join_n` at a width between the pool
  count and 32 times it was previously routed to the mailbox shape and
  is now routed to the deque one. Nothing about either shape changed and
  both remain callable directly.

  Measured on a 24-worker Zen 4, every width run in both registration
  orders, comparing the deque fan-out against the routed entry point a
  caller actually calls:

  ```text
     N   xpool    deque   routed   faster
    24      1     19.65    22.77   deque   by 13.0%
    64      3     34.01    38.23   deque   by 13.3%
   256     11    108.16   121.39   deque   by 12.1%
   512     21    197.77   202.81   deque   by  2.5%
   640     27    233.15   261.77   deque   by 12.3%
   768     32    270.85   262.27   routed  by  3.2%
   896     37    313.77   295.30   routed  by  5.9%
  1024     43    384.93   322.43   routed  by 19.4%
  ```

  Microseconds, mean of both orders. The crossing is between 640 and
  768. Below the pool count both flynnel shapes run the same code and
  agree to within 1.5 percent, which is the control the rest relies on.

  The design's argument for owner-directed placement is that it beats
  random peer-steal once a fan-out is deep enough to be worth directing.
  That is true, but only at widths far past the pool width: mailbox mode
  leaves the parent and every untargeted worker idle for the wait,
  because peer-steal reads deques and cannot take a closure in a
  mailbox. Until a fan-out is wide enough that nearly every worker
  gets a target, that idleness costs more than the directed placement
  saves.

  The gate is a multiple of the pool rather than a constant, because the
  crossing is a property of how many workers must be targeted before
  directed placement repays its cost. The multiple is measured on one
  host and one workload shape; a host whose sync costs differ will put
  the crossing elsewhere.

  Applied where the fallback is the deque fan-out. The `Auto` arm of
  `cooperative_join_n` still sends anything at or above the pool count
  onward, because its own fallback is the tree shape and routing the
  newly-excluded band there would be slower than either.

- `sched::occupancy` reports what fraction of a measured interval the
  measuring thread was actually on a core. Nothing consumes it: no
  adaptive mechanism refuses a window on it and no dispatch is routed on it, so the
  scheduler behaves exactly as it did without it.

  It is reported rather than acted on because what figure marks a
  contended measurement is not known. A threshold chosen ahead of the
  distribution describes whoever picked it, and this one would have been
  picked against a scale that turned out to be wrong by the host's clock
  rate. `FLYNNEL_OCCUPANCY` prints the host calibration's figure; the
  seed-depth bench prints one per arm.

  Every adaptive input in the scheduler was derived from wall time: the
  calibrated dispatch cost and its two thresholds, a call site's
  coefficient of variation, the policy-arm averages. Wall time rises and
  spreads for two unrelated reasons (the work is expensive or
  irregular, and the thread is not getting its core), and nothing
  separated them.

  Preemption affects some leaves and not others, so the classifier
  sees it as variance rather than as a uniform slowdown:
  a site whose leaves are uniform reads as irregular, migrates class,
  and the class it moves to selects a different fan-out shape and a
  different SMT setting. `Streaming` parks SMT siblings because both
  threads would contend for the bandwidth it is already saturating;
  `Gather` wakes them to interleave cache-miss loads.

  So a busy host
  changed the scheduler's settings rather than only its speed, and the
  settings remained after the load that caused them was gone. What a wrong class costs is
  not measured.

  `OccupancyWindow` reads both counters at construction and again at
  `sample`, so they cover the same interval by construction rather than
  by a caller pairing them, and both come from the same clock so their
  ratio is a fraction.

  On Windows that is `QueryThreadCycleTime` against
  the timestamp counter, because the thread figure counts cycles rather
  than time: divided by
  a nanosecond clock it yields achieved GHz, which on a 4 GHz part reads
  100 percent for anything above a quarter of one core. On Linux both
  sides are nanoseconds through `CLOCK_THREAD_CPUTIME_ID`.

  The two Windows counters advance for different reasons, one per
  executed cycle and one at a fixed rate, so a boosted core reads over 1.0 and is
  clamped. A platform with no thread clock reports full occupancy, so it
  behaves as it did rather than reading every interval as idle.

  What a dispatch reports is its pool's occupancy, not its caller's:
  each worker contributes its own
  on-core and elapsed counts for the leaves it ran, summed per call
  site, and a dispatch takes the difference across itself.

  Measuring the
  calling thread instead gave the opposite of the intended reading,
  because a dispatch is exactly the interval in which the caller stops
  working and waits for its leaves: the better the spread, the longer
  the wait and the lower the figure. On an idle host the regimes ordered
  backward from load: the floor-bound one that barely parallelizes read
  100 percent, the one that spreads furthest read 60.

  The counts are stored in the existing leaf buffer, read once when a site's
  batch opens and once when it flushes, so they cost two clock reads per
  batch of up to four leaves rather than two per leaf. A dispatch whose
  leaves never took that path reports nothing rather than zero, which
  would read as total contention instead of as no reading.

- `sched::calibration_store` persists measured dispatch costs and device
  capabilities per host in a memory-mapped file, behind the new
  `persisted-calibration` feature, which is on by default and pulls in
  `memmap2`. Without it every process measures its own at first use, and
  that measurement is only as good as the host was quiet: the entry
  below records a 62 percent spread across nine processes on one host,
  two of which installed a threshold about 40 percent below the median
  of their own sweeps.

  A process that finds a table for its own host reads it and measures
  nothing. One that does not takes the writer lease, measures, and
  publishes. The table is keyed by a `HostStamp` (vendor, cpuid
  signature, architecture, operating system, primary and total worker
  counts, layout version), so a different chip, a different core count
  or a different probe set is a different table rather than a stale one.
  `LAYOUT_VERSION` enters the stamp, so raising it makes the next start
  on every host measure again.

  Three things make a read safe. The magic is written last, after every
  other field is in place, so a process attaching to a region another is
  still laying out sees a zero magic and waits rather than reading an
  unwritten record as real.

  Readers take the record under a SeqLock: the
  writer raises `seq_version` to an odd value before touching the
  payload and to the next even value after, and a reader that observes
  an odd version, or a different version either side of its copy,
  retries, so a record is never half old and half new.

  A writer that dies mid-measurement leaves its pid in the header and
  stops updating its heartbeat, and a later start whose heartbeat has
  not advanced within `LEASE_GRACE_EPOCHS` takes the lease from it.
  Without that, one killed process would stop every later start on the
  host from ever calibrating.

  A record whose own nine samples spread more than
  `PROVISIONAL_SPREAD_PER_MILLE` of their median, which is 250, is
  marked provisional and a later start on a quieter host overwrites it.
  The calibration already takes nine samples and uses their median, so
  the spread costs nothing to compute and is the sharpest available
  signal for whether the host was quiet.

  It is scheduler surface rather than a reference backend, which matters
  for a consumer that turns the default set off. `--no-default-features`
  is the way to drop the CUDA, JAX, WASM and GPU-peer backends, and it
  takes this with them unless it is named back:
  `features = ["persisted-calibration"]`. Nothing reports the loss,
  because a process that measures its own calibration behaves exactly
  like one that read a table; it is simply the only process that ever
  uses the measurement.

  The directory is `FLYNNEL_CALIBRATION_DIR` when set, otherwise
  `%LOCALAPPDATA%\flynnel\calibration` on Windows and
  `$XDG_CACHE_HOME/flynnel/calibration` or `~/.cache/flynnel/calibration`
  elsewhere. A host with more than `MAX_ACCEL` devices records the first
  eight and leaves the rest unrecorded rather than overflowing.

- `for_each_chunk_min_leaf` takes the recursion floor from the caller,
  as `for_each_chunk_indexed_min_leaf` and `for_each_chunk_triple_min_leaf`
  already did. `for_each_chunk` was the only member of the family with
  the floor fixed at `MIN_LEAF_ITEMS`, so a heavy-per-element op on a
  plain `&mut [T]` had no way to request a leaf per item and ran a small
  batch serially. `for_each_chunk` now delegates with the old default,
  so its behavior is unchanged.

- `cooperative_join_n`'s `Auto` arm compares the fan-out against the
  calling thread's own node rather than against every node summed.
  `NumaArena::total_workers` spans all nodes; the two gates inside
  `cooperative_join_n_flat_mailbox` read `ctx.sleep.worker_count()`,
  which counts one node, because each worker's context has a clone
  of its own arena's sleep coordinator. On a single-node host a sum of
  one term equals that term and the two agreed.

  On a two-node host with
  24 workers each, `Auto` routed to mailbox at 48 while the gate inside
  that path opened at 24, so a fan-out between the two went to the tree
  shape where the population heuristic intended mailbox.
  `NumaArena::local_worker_count` is the new accessor, resolving through
  the node lookup that already existed. This host is single-node, so the
  band is empty here and the change is a no-op on it.

  Whether mailbox beats deque at the widths where it engages has since
  been measured, and it does not. Against the deque fan-out on the same
  closures, mailbox costs 13 percent more at N=24, 22 at 32, 9.7 at 56
  and 14 at 64: four widths, one direction. Below the gate the two arms
  run the same code and match to within 1.5 percent, which is the
  control that makes the rest readable.

  So the fan-out a caller gets through `cooperative_join_n` is not the
  fastest one the crate has at those widths, and where rayon has been
  seen to win it is winning against the routed shape rather than against
  the deque fan-out, which beats it at every width measured. Where the
  gate belongs instead is not known until the sweep extends past 64.

- Seed-depth hysteresis is on. A change of seeded leaf count now needs
  two consecutive dispatches requesting it, so one estimate on the far
  side of a power-of-two boundary cannot halve or double the fan-out
  by itself. `FLYNNEL_SEED_HYSTERESIS=0` turns it off, and
  `set_seed_hysteresis` switches it at run time so both arms of a
  comparison fit in one process; arms measured across separate processes
  include whatever else differed between them.

  Measured against the defect rather than only against the clock. Over
  one bench group of 32768 items whose estimate alternates across a
  boundary every dispatch, the number of dispatches seeding a different
  leaf count from the one before them:

  | | flips | cost |
  |---|---|---|
  | off | 15013 | - |
  | on | 0 | ~2.3% |

  Zero in both registration orders. The cost appears only in that
  straddling group; with the estimate fixed, and with it so far under
  the worker floor that it never gets to the seeding step, the arm with
  hysteresis measured slightly faster than the arm without.
  So it is charged to callers who are crossing a boundary and to nobody
  else.

  An estimate-smoothing arm was measured beside it and is not shipped.
  It was free, and it removed 8 percent of the flips in one order and
  none in the other: not distinguishable from no effect. Reading cost
  alone would have kept it and dropped hysteresis, since one was free
  and the other was not; the flip count is what separates a mechanism
  that works from one that only looks affordable.

- `cooperative_join_n_flat_mailbox` sets its mode and its mailbox
  targets from the worker count. Both read `ctx.stealers.len()`, which
  is the worker count plus `EXTERNAL_SLOT_COUNT`, so the two uses were
  the same binding and moved together: the gate opened at 32 above the
  pool width, and the round-robin at `(ctx.index + 1 + i) % n_workers`
  spread targets across the whole stealer table.

  The first fan-out wide enough to open the gate was therefore also the
  first whose targets extended past the last worker. Indices at or above
  the worker count are external slots, and a slot's mailbox is drained
  only by a thread that has claimed that slot; `find_work` pops a
  thread's own mailbox and peer-steal reads deques, so nothing else
  drains one.

  `push_to_mailbox` accepts those indices because the
  mailbox vector is allocated for slots too, and the ring holds 16
  against a per-target depth of 1, so the full-mailbox fallback onto
  the caller's deque never fires. The join's latch counts every
  dispatched closure, so a fan-out at that width does not complete.

  On a 24-worker host the gate opened at 56, where roughly 32 of 55
  dispatched closures were routed to slot mailboxes. A 56-closure
  fan-out was stuck for 39 minutes inside a 2 second warm-up while the
  same fan-out in deque mode completed. No caller triggered this: the gate
  had never opened, because `cooperative_join_n` routes on the worker
  count and so never requested a fan-out wide enough.

  Mailbox mode now engages at N at or above the worker count instead of
  32 above it, so a fan-out in that band takes owner-directed
  distribution where it previously demoted to the shared deque. That
  band has not been measured against deque mode on any host.
  `cooperative_join_n_flat` and its callers are unaffected: the changed
  binding is read only by the gate and by the mailbox arm's target
  computation, and a deque fan-out uses neither.

- `NumaArena::primary_workers` and `NumaArena::smt_extension_workers`
  sum the counts `LocalArena` already published per node.
  `total_workers` was the only count available across nodes and counts
  SMT siblings whether or not they are awake. A consumer sizing to
  physical cores gated a kernel on `total_workers() <= 16`, read 24 on
  a twelve-core host, and never ran that kernel there.

- The collapse and wake crossovers are the median of the calibration's
  nine sweeps rather than the fastest. Nine were already run and eight
  discarded. A crossover is derived from two timings rather than being
  one, so the fastest of several runs is whichever run's cancellation
  noise fell furthest in one direction: biased low, and far wider in
  spread than the median of the same samples. The timing points inside
  a sweep use their own minimum, where suppressing that noise is what
  it is for.

  Measured across nine processes on a Ryzen 9 7900X, both statistics
  taken from the same samples: the fastest spans 42400 to 68600 ns, a
  62 percent spread; the median spans 68200 to 71000, 4.1 percent. Two
  of the nine installed a threshold about 40 percent below the median
  of their own sweeps. A consumer reported the same 57 percent spread
  from four of its own processes, which is what prompted this.

  The threshold rises, so more work collapses inline, and that is worth
  what it costs. Measured with the two thresholds pinned as the only
  difference between arms, alternating, on a host at 1.12 of 24 cores:
  a cell whose work falls between them runs 86.3 us dispatched against
  9.3 us inline. A cell under both thresholds reads 6.3 and 6.4 across
  the arms and one over both reads 92.7 and 93.3, so the two controls
  take the same path in both arms and the middle cell is the
  measurement.

  The eight pre-existing workload cells move between -0.05
  and +0.03 with the sign flipping four up and four down, which is
  noise. So the old statistic's low draws were not merely unstable, they
  dispatched work that cost nine times more dispatched than inline.

  `benches/cold_workloads.rs` gains the three cells this was measured
  with. Every shape it had was orders above the threshold (the smallest
  is 32 ms of work), so none of them came near the threshold at all.

  The spread figures above were taken on a loaded host and are not
  comparable to the 14.4 us in the 0.3.0 entry; only the two spreads,
  computed from one set of samples, are compared.

- `inline_collapse_threshold_ns` and `pool_dispatch_cost_ns` document that
  their figures are per process rather than properties of the machine:
  measured once on first use and cached for that process's life, so a
  figure read in one process does not describe another.

  The 0.3.0 entry
  below gives a range across six processes for the Ryzen 7 2700 but a
  single 14.4 us figure for the 7900X, which reads as a constant of
  that chip and was one draw. A consumer compared a threshold printed
  in one process against behavior in another and reported a
  contradiction in the collapse control flow; there was none.

### GPU peer

- A peer start reuses the host's stored record for its device instead of
  re-measuring the round trip, when there is one and it was taken on a
  device nothing else was resident on. The round trip, the clock error
  and the launch baseline are properties of a host, device and driver
  combination and are reused unchanged.

  The margin and the atomics flag are not reused. They are re-established
  on every start whichever path it takes, because what they assert is
  how this device behaved under contention, and only a run on it can show
  that. A stored record therefore shortens a start without ever replacing
  the check of a safety property.

  Whether the stored record is usable is determined the same way the CPU
  half is. The peer already times the round trip at three points, so how
  far apart they fell is the device's equivalent of the CPU sweep's
  sample spread and costs nothing extra: another process resident on the
  device stretches the tail without moving the minimum, which is what
  that spread reads. The capability fields are read from the driver and
  do not vary with what else is running, so they are stored beside the
  timings and reused unconditionally.

  Every way of failing to read the table ends in a full measurement,
  which is what a start did before there was a table. What it does not
  do is fail quietly: a table that cannot be read and a device that has
  never been measured produce the same calibration, and a diagnostic on
  stderr is the only thing separating them.

  A device publish leaves the host's CPU half unchanged rather than
  writing a default beside it. That path measured a device, not a
  host, and a default record reads as a completed measurement of one
  sample with zero spread, which is the shape a reader trusts most.

### Tests

- `benches/seed_depth_stability.rs` measures what seed-depth hysteresis
  and estimate smoothing cost against each other and against neither, in
  three regimes: an estimate that alternates across a power-of-two
  boundary every dispatch, one fixed, and one so far under the worker
  floor that the estimate never gets to the seeding step. The two cost
  regimes are what determine whether either mechanism can ship, because
  a cost there is paid by every caller including those that can never
  cross a boundary.

  Every regime is registered twice, in opposite arm order. Criterion
  runs arms sequentially, so a load arriving during a group affects
  some arms and not others, and an effect present in one order and
  absent in the other is the machine while one whose ratio appears in
  both is the code.

  On the first run this separated the groups rather
  than the arms: the four arms of the straddle group, which ran first,
  agree across both orders to within 3 percent, while the two groups
  that ran after a burst of compilation started disagree between orders
  by 61 and 68 percent, which is unreadable rather than noisy.

  Each arm
  owns a distinct `CallSiteState`, so the depth one settles on never
  becomes another's starting condition, and each prints its site's
  occupancy and suppressed-migration count so a degraded run shows in
  its own output.

- `FLYNNEL_SEED_DEPTH` prints, per distinct workload shape, the leaf
  count the cost model computed beside the power of two it rounded to.
  The two differ by up to a factor of two and only the second is
  dispatched, so a caller reading its own fan-out had no way to see
  which of the two it got. Deduplicated on the pair the result depends
  on, so a sweep prints once per size rather than once per dispatch.

  It also reports the recursion floor beside the seeded count, as a
  `leaf floor:` line with the caller's floor and the effective one.
  They are two separate settings derived from two separate inputs, and
  only the second was observable: with an authoritative per-item
  estimate the floor is `pool_dispatch_cost_ns()` divided by that
  estimate, and that numerator is measured once per process.

  On the bench host the sweep reports a caller floor of 256 against an
  effective floor of 92, so the figure a caller gets is neither the
  default nor a constant of the machine, and it could change without
  any printed number changing.

  Both reports read the environment once rather than per dispatch.
  `env::var_os` takes the process environment lock and allocates on
  each call, and the seed-depth report was on a per-dispatch path,
  paying that to read a value that cannot change.

- `CallSiteState::seed_depth_flips` counts dispatches at a site that
  seeded a different leaf count from the one before them. Throughput
  cannot express that: a flip between two adjacent depths costs little
  either way, so an arm can be fast and unstable or slow and steady and
  the timings rank them the same. It is what the seed-depth mechanisms
  were finally measured against, and it reversed which of them shipped.

- `examples/trace_mailbox_hang` runs a mailbox fan-out at a chosen width
  with the caller's join push and wait recorded and every closure
  emitting its own index on entry and exit, so a fan-out that does not
  complete shows which closures never ran rather than only that it
  stopped. A worker that never dumps its buffer never woke, since a
  parked worker flushes only when woken. It takes a repeat count,
  because a single call is the one thing a standalone reproduction does
  that a criterion sweep does not.

- `benches/seed_depth_smoothness.rs` measures what an input size costs
  for crossing a fan-out boundary, at sizes close enough together that
  only the leaf count differs. The leaf count is rounded up to a power
  of two as the last step, so it is a step function of the input size:
  two calls whose sizes differ by one percent can seed 32 leaves and 64.
  Nothing is noisy and nothing flips: a consumer sweeping sizes reads
  the discontinuity as its own kernel changing behavior.

  It does not search for the boundary. The division is integer and the
  floor is the pool width, so the count is 32 until the quotient is
  33: items at or above `33e6 / est`, which is 660_000 at 50 ns an item
  on 24 workers. Six sizes bracket that with the closest pair five
  thousand apart, and the per-item work is tuned to the same 50 ns the
  plan is told. On a host of another width the boundary moves and the
  reported leaf count per size shows where it fell.

  What it measures is whether the step is larger than the within-size
  spread. A step smaller than that spread is a fact about the code with
  no consequence, which is a result rather than an absence of one.

  Measured, 24 workers at 50 ns an item, every size run forward and
  reversed: crossing 655_000 to 665_000 the larger input is faster per
  element, by 2.6 percent in one order and 6.8 in the other. Both orders
  agree on the direction, which is the counter-intuitive one: the
  sawtooth costs the smaller input, so a consumer's throughput curve
  gets faster as `n` grows past a boundary. The reason is load balance:
  32 leaves on 24 workers leaves eight workers with two and a tail
  about twice one leaf, where 64 leaves is 2.67 each and averages the
  imbalance out.

  It is not larger than the spread. The same size measured in the two orders
  differed by 3.5 percent at 655_000, so the step is present and is not
  a number a consumer can rely on measuring. It is documented beside
  `adaptive_seed_depth` and where the fan-out helpers are described, as
  the reason a reader's curve has a step in it rather than as a figure
  to depend on. Nothing in the fan-out changed: interpolating between
  boundaries or seeding a ragged split would give up the power-of-two
  bisect for an effect this size.

- `examples/pair_orders.py` pairs each arm's forward reading against its
  reversed one across a whole log. It compares an arm's movement against
  its group's median movement rather than against a threshold: the raw
  cross-order difference is unpaired, including whatever the machine did
  between two readings at opposite ends of a group, while criterion's
  interval is a within-arm estimate, so testing one against the other
  rejects arms that merely drifted with everything around them.

  It refuses rather than under-reports. A timing line it cannot
  attribute ends the run, having once dropped sixteen arms while
  reporting twenty as though that were all of them; an arm present in
  only one order is named; an unrecognized time unit is an error rather
  than a guess; and the per-arm figures are read as key-value pairs
  rather than by position, so a field added or removed leaves the rest
  readable instead of reporting the column as absent.

- `benches/simc_cooperative.rs` registers every size twice, in opposite
  arm order. Criterion measures arms sequentially, so a load arriving
  partway through a group moves the arms it covers and not the others,
  and a confidence interval does not catch it: an interval describes
  spread within an arm, so two arms can have tight disjoint intervals
  and still be separated by the machine.

  That is not hypothetical for this sweep. Its founding figures and a
  re-run at the same commit disagree by 53 percent at N=16 and by a
  factor of five at N=8, and the re-run's rayon numbers are incoherent
  on their own terms: 73 us at N=8 against 21.5 us at N=16, slower
  with less work. The original argument that rayon beat
  `cooperative_join_n_flat` by 16 percent depended on non-overlapping
  intervals, which is the evidence this shows to be unreliable, so those
  numbers are withdrawn rather than re-argued.

  A ratio present in both orders is the code; one present in one order
  and absent or reversed in the other is the host, and the group is
  unreadable rather than noisy. The four shapes are now an enum behind
  one dispatch function, so both orders run identical code and differ
  only in registration sequence. The sweep doubles to roughly six and a
  half minutes, which makes it possible to tell a contaminated run from
  a clean one without a second quiet window to compare against.

- `FLYNNEL_BENCH_STALL_REPORT=1` makes every closure in
  `benches/simc_cooperative.rs` record that it started and that it
  finished, and arms a watchdog that prints how far a dispatch got
  once it stops advancing. It is off by default because it puts two
  atomic stores and one lock acquisition in each closure, which moves
  the numbers that bench exists to take: a run with it on diagnoses and
  does not measure.

  It reports a stall as sets rather than an event log: the indices
  that never started, the ones that started and never finished, and the
  threads that ran anything. Those are bounded by the fan-out width
  whatever the iteration count, where an event log is bounded by
  iterations times width, which at this bench's counts is tens of
  millions of records across forty-nine threads.

  The three readings are distinct. Indices that never started with
  workers missing from the thread list is work nothing was woken to
  take; indices that never started with every worker present is work
  routed where no worker checks; started-and-unfinished is a closure
  still running or a thread that died inside one.

  It is what located the deque fan-out hang recorded under Fixed. The
  stalled dispatch reported all 1024 closures unstarted, every worker
  present from earlier dispatches and none from this one, and nothing
  started-and-unfinished. The last closure runs inline on the calling
  thread before the wait loop, so its never having started placed the
  hang in the push loop and ruled out the wait loop. The stall rates
  measured before it could show how often the hang happened but never
  where it was.

- The GPU test binaries take one cross-process lock on the device.
  Each file declared its own `static Mutex`, which serializes the tests
  inside that binary and nothing else, and cargo runs the binaries
  concurrently; two of them had no lock at all. The 64-block barrier
  wait in `gpu_peer_team` printed 51264, 53440 and 412416 ns across
  three runs on one host, an eight times swing caused by which other
  binary was resident, and an assertion bounding it was measuring its
  neighbor.

  Serialized, the wait reads 55008 ns. The lock is a file,
  since a `Mutex` does not work across processes, and it is advisory:
  a process that does not take the lock still gets the device. A lock left behind
  by a killed process is reclaimed after 120 seconds.

## 0.4.0

### Breaking

- `GpuPeer::read_result` returns `Result<(), GpuPeerError>` and refuses
  a `dst` longer than the slot's payload with `PayloadTooLarge`, naming
  both the length and the capacity. It previously copied `dst.len()`
  bytes with no check, so a buffer longer than the payload read across
  the slot boundary into the next slot's descriptor, and past the last
  slot outside the mapping.

  The only guard was a `debug_assert` against
  the whole region, which is the wrong bound and is compiled out in
  release. Every submit path already refused an oversized buffer the
  same way; the read path now matches them. Callers testing the result
  need a `?` or an `expect`.

### GPU peer

- `STATUS_TEAM_INCOMPLETE` is set when a block team does not fully
  arrive before rank 0's deadline. It was `STATUS_ERR`, which is also
  what a user op returning non-zero sets, so a caller could tell only
  that a slot was refused. A failing op still outranks an
  incomplete team. Additive: a caller testing `!= STATUS_DONE` is
  unaffected.

- `GpuPeerConfig::barrier_deadline_ns` sets how long rank 0 waits for
  its team, defaulting to 5 ms. It was the poller quantum, 250 ms. On
  an RTX 5070 with a Ryzen 9 7900X, over thirty-two submissions per
  size, a team that assembles costs 1.7 us at two blocks, 5.2 us at
  four, 13.7 us at eight and 53.4 us at sixty-four, the widest team any
  consumer here configures; a loaded host roughly doubles the small
  sizes.

  The margin at 64 is the one that matters, because that setting
  was chosen while the 250 ms quantum bounded the wait, and it is 94
  times the measured cost. Only read when `blocks_per_lane > 1`.

- `GpuPeer::barrier_stalls` reports how many teams missed that deadline
  and the largest ring depth at one; `GpuPeer::barrier_wait_max_ns`
  reports the longest wait on a slot the whole team arrived at. Depth
  separates a missed deadline on a lightly fed lane, which shows one
  or two, from a lane draining a backlog, which shows a depth near the
  ring size. A consumer measuring 12500 queries per arm saw three and
  six expiries change neither signal it had: the 99th
  percentile there is the 125th slowest query, and recall moved 0.0005
  across arms counting 0, 3 and 6.

- `GpuPeer::displaced_foreign_context` reports whether `init` replaced a
  CUDA context that was current on the calling thread. The peer
  operates on the device primary context and makes it current where it
  binds, and a consumer holding its own context sees no error when that
  happens: a device pointer from the displaced context still reads
  back correctly through `cuMemcpyDtoH`. The displacement is also
  written to stderr.

- `blocks_per_lane > 1` has tests. The barrier, the rank-0 retirement
  and the follower generation wait had none, and a consumer runs teams
  in production.

### Scheduler

- The host profile's dispatch cost is observed rather than
  differenced. It was a dispatched timing minus a serial one at the
  same size, which recovers a quantity smaller than either operand, so
  the noise on the dispatched side exceeded the thing being measured.
  Across twelve draws on an idle Ryzen 7 2700 it read 1, 400 and 10200
  ns among values clustered near 2000, with one draw at 250400; the 1
  was the floor engaging on a difference that had fallen to zero.

  It is now the median of a thousand timings of one join whose halves are a
  single item each, so the dispatch is what is timed. The same twelve
  draws now span 2100 to 5500 ns and the floor never engages.

  The workload cells are unchanged: across four alternating runs per arm,
  every cell differs by less than its own repeat spread. This value
  sizes leaves through `adaptive_min_leaf`; the collapse threshold that
  sets routing was already stable and is untouched.

- A leaf shape the caller names outranks an estimate the caller did
  not. `JobPlan::new` seeds `estimated_per_item_ns` from the
  process-active profile and marks it non-explicit; the shape
  classifier's fine-grain guard read that estimate without checking
  whether the caller supplied it, so below roughly 4200 items an
  explicit `with_leaf_shape` was classified fine-grain and discarded.
  The plan still reported having the shape, so nothing a caller could
  inspect showed the drop.

  `with_estimated_per_item_ns` is unchanged: a
  figure the caller passes still governs. A consumer dispatching 32 to
  a few hundred items with `LatencyCompute` and no estimate was routed
  as though no shape had been given at all five of its sites, on work
  measured at 38 to 48 percent device wait.

- `with_cost_ns_per_elem` and `with_estimated_per_item_ns` are the same
  call. The first stored the figure and returned; the second stored it
  and re-ran the static classifier, so `use_smt`,
  `oversubscription_log2`, `use_mailbox_routing` and `deque_tier_hint`
  followed from the caller's cost. The README and the JobPlan reference
  both say the two are equivalent and that the first is the canonical
  name, so a caller taking the documented advice set a field and
  changed no routing. At every size tested the two produced different
  plans from identical input.

- A profile the caller named stays in force after a later cost hint. That
  classifier pass overwrote `use_smt` and the rest whether or not the
  profile had been set explicitly, so `set_profile(MemoryBound)`
  followed by a cost hint routed as whatever the classifier inferred
  while the plan still reported `MemoryBound`. The builder's own
  documentation says the hint overrides the size-only guess `new` made;
  a named profile is not that guess. Both now apply: the estimate is
  used and the profile stays.

- The host calibration no longer subtracts past zero. Its crossover
  interpolation took the span between two timed counts as
  `a - a_prev` over `u64`, guarded only by the gap having narrowed and
  never by the larger count having cost more. A contended host times
  2n faster than n often enough to matter: that panics in debug, and
  in release it wraps, producing a collapse threshold that then governs
  every dispatch for the life of the process. Called from
  `calibrate_inline_collapse_threshold`, so a busy machine at process
  start is the whole condition.

- `calibrate_host_dispatch`'s documentation says that installing the
  three figures into the process globals is the effect of calling it,
  not of using what it returns. A call site that binds the result and
  only prints it has still installed the figures for the whole program.

- `FLYNNEL_HOST_PROFILE_NS=<dispatch>,<collapse>,<wake>` pins the host
  dispatch profile to three nanosecond counts and skips the
  calibration. It exists for comparing this scheduler against one that
  never measures its own dispatch cost: unpinned, the two arms differ
  in whether they adapt as well as in how they schedule, and a ratio
  between them mixes the two.

  All three fields are required, zero is
  refused in any of them because an installed collapse threshold of
  zero is what marks a profile as uncalibrated, and anything that does
  not parse is reported on stderr and the host measured instead. Unset,
  which is the default, nothing changes.

## 0.3.0

### Scheduler

- The dispatch constants a call uses are measured on the running
  host, not set by hand. `par_iter::host_dispatch_profile` measures,
  once per process at first use (13 to 20 ms on the Ryzen 7 2700) or
  earlier by `par_iter::calibrate_host_dispatch`, the pool's dispatch
  cost, the collapse crossover (floored at that cost) and the
  polling-versus-wake crossover, from a compute-bound body serial
  against dispatched, sixteen warm-up dispatches then five sweeps
  each.

  Readers:

  - The inline collapse in every walker and the tier resolution's
    heavy-item override (the 50 us floor and 800 us cap of 0.2.3 and
    the tier resolution's own 50 us constant are gone).
  - Leaf sizing from an explicit or probed per-item cost (one dispatch
    cost of work per leaf, in place of a 5 us target).
  - Whether the probe dispatches its tail (in place of workers times
    5 us times a small-host factor).
  - The switch between polling and the sleep-counter wake path (in
    place of 200 us).

  `INLINE_COLLAPSE_FLOOR_NS` and `INLINE_COLLAPSE_CAP_NS` are removed;
  `inline_collapse_threshold_ns` and
  `calibrate_inline_collapse_threshold` remain and read the profile.

  Measured on the Ryzen 7 2700 across six processes:
  dispatch cost 4.9 to 12.7 us, collapse 16.0 to 30.2 us, wake 14.0
  to 19.3 us; on the Ryzen 9 7900X the collapse threshold measures
  14.4 us, so a 29 us slice add there dispatches (the 50 us floor of
  0.2.3 had collapsed it to 27 us where the pool finishes in 11). The
  256-item leaf floor for hint-less work and the probe sizes stay at
  their bench-sweep values.

- An idle worker probes the held external slots' deques every round
  and draws its random victims from the workers alone. The stealer
  table contains the workers and the thirty-two external slots, and a
  random draw over all of them found a caller's wrapped join once
  in twelve rounds on a 16-worker pool: traced on the Ryzen 7 2700,
  a 10k-item light call's job started 4.1 us after the push and its
  helpers arrived over the following 22 us; with the probe, 0.6 us
  and 3.4 us.

- A worker waiting on a stolen join half polls the latch in a spin
  before it yields, where it yielded every round before, which cost
  one to three microseconds per level of an eight-deep steal chain
  (10 us of drain after the last leaf on the traced call, 2 us now).
  An external caller waiting on its slot job spins on the same
  budget before parking, over a fixed 256-spin floor that covers a
  fast-completion race.

- `JobPlan::spin_before_yield_ns` and its builder
  `with_spin_before_yield_ns` set that budget, and
  `effective_spin_before_yield_ns` resolves it: the caller's value
  when set, else this host's measured collapse threshold, dropping
  to zero when the plan's per-item cost is at least that threshold.

  A waiter spins because the half it waits on is about to finish;
  when one item outlasts the whole spin that premise is false and
  the spin only denies a core to the thief being waited on. The
  setting reads the per-item cost rather than `use_smt`, which is a
  claim about execution ports and tells nothing about how long to
  poll: a caller who sets `with_smt` for a memory-stall reason still
  gets the spin its item cost earns. `par_iter::measured_collapse_threshold_ns`
  is public and reports `None` until the host profile is measured.

- Gate-shaped cells on a Ryzen 9 7900X, built there with
  `-C target-cpu=native` and measured on an idle host, medians of
  five interleaved runs of 1000 calls each with the busy-core count
  sampled before every round (median 0.07 of 24).

  A light body at
  10k items 13.5 to 11.1 us, which is 3.70x to 4.50x over serial. A
  body of about 80 ns per item through
  `for_each_chunk_triple_min_leaf` at 1k 10.4 to 9.0 us and at 10k
  44.5 to 40.5 us. Two cells are flat: the light body at 100k, 56.9
  to 56.8 us, and a heavy body at 100k, 633.6 to 633.9 us.

- The cold-dispatch bench on a Ryzen 7 2700, from a binary
  cross-built on the other host so the measuring machine stayed
  idle, medians of seven interleaved rounds, as a ratio against
  rayon where lower is better. The one movement outside its own
  noise is 16384 items of 10us, 1.14 to 1.04. Every other shape is
  inside the spread described next, the heavy ones flat at 1.00.

- What "inside the spread" means here, because it determines which of
  the figures above are claims. The same base binary measured in two
  separate sessions disagrees with itself by up to 13 points at 128
  items of 500us and 6 points at 1024 items of 100us, against 2
  points at 16384 items of 10us.

  A cell's own repeat spread is the
  floor a difference has to clear, and this bench does not resolve a
  few points either way at its mid sizes. Earlier sessions reported
  movement at those cells in both directions, which was the spread
  rather than the code.

- Probing every worker peer per round instead of four was measured
  and is not adopted: the light cells gained within noise and the
  heavy cell lost the same.

- A body that the inline collapse ran on the calling thread, and that
  then took longer than the collapse threshold which admitted it,
  sets a latch on its call site. Later calls there dispatch whatever
  the caller's per-item estimate is. The collapse relies on that estimate,
  and one low enough to admit work that overruns costs the difference
  between running inline and running on the pool.

  Measured on an idle
  Ryzen 9 7900X by sweeping a deliberately scaled estimate against a
  fixed workload: an 80 ns-per-item body at 1000 items took 43.8 us
  with its estimate set to an eighth of the truth, against 9.0 us at
  every factor from a quarter to eight times; after the change the
  same point reads 9.8 us against 9.3 to 9.6 across the rest.

  An estimate eight times too high still costs a light body at 10k items
  about 47 percent through leaf over-splitting, which is monotone in
  the error rather than a cliff.

- The host dispatch profile takes the fastest of nine timings at every
  point and every crossover sweep, where it took a median of five.
  Interference only adds time to a timing measurement, so the fastest
  run reads the cost itself and a median reads whatever else the host
  was doing.

  Measured across 60 processes on an idle Ryzen 9 7900X:
  the dispatch cost, which divides into leaf sizing, narrows from a
  900 to 3500 ns band to 700 to 1700, standard deviation 551 to 198;
  the wake threshold from 2700 to 6203 down to 1300 to 2100, deviation
  992 to 217. The collapse threshold's band narrows from 14564 to
  24030 down to 6957 to 14165, deviation 1888 to 1193, with its
  coefficient of variation unchanged at 0.10: that value is
  interpolated from a doubling sweep, so its precision is bounded by
  the sweep's granularity rather than by sample noise.

- A call site's averaged costs (policy arms, hybrid placement, and
  the tandem split's per-item cost on each side) weight their first
  eight samples equally before the update turns exponential at
  1/8. The first sample of a site is a cold one, and seeded straight
  into the exponential average it still had half the weight at the
  sixth sample: on the gemm tandem parity test the CPU share was
  474 to 572 per mille after six rounds against a device 2.2
  times slower per item, so the run-to-run spread crossed the 500
  the test asserts.

- Three documented per-call overrides now take effect at the dispatch
  entries, where they were previously ignored. The leaf-count
  oversubscription factor was read nowhere: every entry used the
  process-global split observer's multiplier, so
  `with_oversubscription_log2` changed nothing.

  `effective_leaves_per_worker` resolves it, and a factor the caller
  set skips the observer entirely, while a profile-derived or
  class-derived one is still replaced by it; the new
  `oversubscription_log2_explicit` field tells the two apart.

  The worker cap applied only at `for_each_chunk`, and
  `effective_workers` now applies it at the triple, indexed,
  collect, token-bucket and reduce entries as well.

  A cap of one,
  documented as forcing serial execution on the calling thread,
  dispatched into the pool at every entry; `runs_on_caller` resolves
  it from the plan alone, so a capped call uses neither the pool
  nor the host profile.

- `examples/trace_dispatch` traces one dispatch of a chosen shape
  with `FLYNNEL_TRACE=1`, and the trace records the slot push, the
  caller's wait end, and the wrapped join's start and end on the
  worker; `trace::worker_flushes_done` counts completed worker dumps
  so a tracer can wait for them before exit.

- `FLYNNEL_PROFILE_SAMPLES=1` prints every sample behind each point of
  the host dispatch calibration, so the spread can be read off one run
  rather than inferred from repeated ones. The estimator is unchanged
  and still takes the fastest of nine, but that is now documented as
  the biased-low choice it is: on a Ryzen 7 2700 a dispatched point
  read 6200 ns against a 9600 ns median of the same nine samples,
  while serial points repeat to within a percent.

  The bias is kept
  because both corrections measured worse. Taking the median of each
  point separately gave dispatch costs from 300 to 6700 ns over six
  calibrations of an idle host, since it differences two numbers of
  comparable size never observed together; pairing the samples and
  differencing within each iteration had a spread comparable to the
  current one but drew 38700 ns on one calibration, which raised the
  collapse threshold and took the light 10k cell from 25.8 to 49.4 us.

  Under-estimating dispatch spends overhead on work that did not need
  the pool; over-estimating it forfeits the parallelism outright.

### GPU peer

- An opcode the kernel does not recognize is marked failed instead of
  completing. The dispatch chain had no branch for one, so `op` still
  had its submitted value and the slot was written `STATUS_DONE`; the
  comment claiming otherwise had never been true.

  A caller who mistyped
  an opcode, or submitted a user op before its source was composed in,
  received success and read the payload it had submitted back as a
  result. `GpuPeer::wait` could not protect against it, because the
  slot never had a failed status to convert into an error. Measured
  against 0.3.0 on an RTX 5070: opcode 42, past the last built-in and
  below `OP_USER_BASE`, returned `Ok(STATUS_DONE)` from both `wait` and
  `wait_status`; both now report the failure.

### Tests

- `tests/gpu_peer_status_contract.rs` exercises the failed-slot
  contract against a slot that genuinely fails on the device rather
  than a constructed status: `wait` reports an error, `wait_status`
  returns the raw failed word, and an `OP_NOP` control still
  completes, so the test can tell the two apart.
- `for_each_chunk_small_input_runs_serial` supplies an explicit
  per-item cost, which is what the inline collapse gates on, so the
  routing it asserts follows the plan rather than a live probe of the
  body. Without one it failed on a loaded host, and identically on a
  tree predating the change it was blamed on.
  `for_each_chunk_small_input_without_an_estimate` still takes the
  probed path and asserts what is true there whichever way it routes:
  every item processed exactly once.

### GPU peer

- A lane's poller launches, drains and counts independently of the
  others. Each lane has its own launch count, exit counter
  (`HDR_LANE_EXITS_OFF`) and generation word (`HDR_LANE_GEN_OFF`), and
  runs as its own grid on its own stream; before, one stream ran
  every lane and no lane relaunched until every block of the previous
  launch had exited. A submit on a lane whose block had parked
  therefore waited for whichever block was still working, for as long
  as that block's work lasted.

  On an RTX 3070 with one lane occupied by
  a device-side spin and another timed after a 10 ms gap, the timed
  lane's p50 was 139.918 ms against a 150 ms feeder and 389.871 ms
  against a 400 ms feeder, the second past the 250 ms quantum; both now
  read 0.140 ms and 0.122 ms against a control of 0.24 ms, with no
  separation at 1, 2 or 4 blocks per lane.

  A lane still runs one team
  at a time, which is what stops a second team from reading a slot the
  first has not retired: the ring tail advances only at retirement, so
  the generation word cannot prevent that read once a block is inside
  an op. `examples/gpu_peer_lane_stall` is the measuring arm.

- `GpuPeer::init` rejects a lane count above `MAX_POLLER_LANES` (64),
  which is what the per-lane header words address.

- Both sides of the team barrier are bounded by the quantum: rank 0
  stops waiting for a rank that never arrives and marks the slot
  `STATUS_ERR`, and a follower stops waiting for a retirement that will
  not be published.

- `GpuPeer::wait` returns `Err(Unavailable)` for a slot that completed
  with a failed status, so a caller testing only for an error cannot
  read an unfilled payload as a result. `GpuPeer::wait_status` returns
  the raw status word instead.

- `GpuPeer::submit_user_on_lane` places a user op on a caller-chosen
  lane, for diagnostics that need a particular lane warm.

## 0.2.3

### Scheduler
- `for_each_chunk_triple`, `for_each_chunk_triple_min_leaf`,
  `for_each_chunk_indexed` and `for_each_chunk_indexed_min_leaf` (and
  so `for_each_indexed` and `for_each_chunk_ref`) run the body once on
  the calling thread when the caller's explicit per-item estimate
  puts the total under the collapse threshold, as `for_each_chunk`
  already did. A 1000-item slice add estimated at 1 ns per item:
  13.7 us to 0.5 us on the 2700, 5.1 us to 0.3 us on the 7900X (serial
  0.4 and 0.1); 10000 items: 37.7 to 4.4 us and 14.2 to 1.5 us.
- The collapse threshold is measured per host.
  `par_iter::inline_collapse_threshold_ns` returns the floor of 50 us
  until `par_iter::calibrate_inline_collapse_threshold` has run; the
  first query starts that calibration on a thread of its own, and a
  process may run it at start-up. The calibration times a
  compute-bound body over doubling item counts, serial against
  dispatched, and takes the interpolated crossover, three sweeps,
  median, clamped to 50..=800 us. Both bench hosts measure the floor.
  `INLINE_COLLAPSE_FLOOR_NS` and `INLINE_COLLAPSE_CAP_NS` are public.

### Tests
- The core-pair ping-pong test takes the best of five measurements.

## 0.2.2

Everything in 0.2.1 (yanked) plus:

### Benches
- `gpu_linalg` measures every call of a tandem cell from one call
  site: the tandem helpers measure their share per calling source
  location, so the earlier tables had timed cells at an unmeasured
  split. Re-measured tables on both hosts; per-side times balance
  (n = 64 eigen on the 3070: 181 ms CPU side against 189 ms device).

### Tests
- The LOH stress test's final flush loops until it completes; a full ring
  had left entries in the LIFO and the thieves spinning (one run in
  five).
- Clippy clean on all targets.

## 0.2.1 (yanked)

Yanked the same day: it shipped while the tandem bench defect above
was open. All of it is in 0.2.2.

### Scheduler
- `for_each_indexed(plan, n, min_leaf, f)`: `f(i)` for every index
  once, over a zero-sized slice, so the probe, per-site statistics
  and lazy-steal bisect apply unchanged. `for_each_chunk_ref(plan,
  items, min_leaf, f)`: the read-only chunk walk at a fixed width.
- `CancelToken::new`, `cancel` and `Default`, for a race the caller
  composes on `join` or the walkers.
- `hybrid_auto_split_ranges(plan, n, cpu, backend)`: the measured
  CPU/backend split by index range; the share is measured per call
  site and per log2 batch bucket
  (`CallSiteState::split_cpu_share_per_mille_for`,
  `record_split_for`), so the backend side may work on resident data.
- The `for_each_chunk` probe confirms a single trusted first-item
  reading with up to three more items (minimum taken): a cold first
  call at a site measured 30 to 79 us for a one-add item and had sent
  a light batch to the pool at a one-item leaf.
- All four walkers and the token are re-exported at the crate root.

### GPU peer
- Batched LU with partial pivoting (`kernels/linalg_lu_f64.cu`):
  `launch_getrf`, `launch_getrs` (with an identity flag for the
  inverse), `getrf_batched`, `getrs_batched`, `getri_batched`,
  `lu_det_batched`; bit-exact with `cpu::getrf_batched` at n <= 64;
  the device leads the pool by 1.3x to 31x from n = 16.
- `gemm_tandem_batched`, `syev_tandem_batched`,
  `gesvd_tandem_batched`: the batch split between the device and the
  CPU pool by the call site's measured share, eigenvalues ascending
  and singular values descending for every item whichever side
  computed it (`sort_eigenpairs_ascending`,
  `sort_singular_descending`).
- `group_by_shape`, `gather_items`, `scatter_items` for ragged inputs.
- The Frobenius inner product `"ij,ij->"` is covered by the einsum
  parity tests.

### Tests
- The profile migration tests hold a lock shared with the tests that
  read the global profile; the inline-join order test builds an
  inline plan explicitly.

## 0.2.0

### Scheduler
- The KHL ring's owner pops newest (Chase-Lev discipline) and thieves
  take oldest; noop dispatch of 10000 items: 41 to 53 us against 430
  to 660 us with the owner popping oldest, rayon 100 to 160 us.
- A push into a full deque is refused and the fork runs inline
  instead of blocking; `WorkerStats::push_refusals` counts them.
  This removed an intermittent `collect_indexed` hang at 65536 items
  with a one-item leaf.
- `Sleep::debug_state`, `LocalArena::debug_snapshot` and
  `NumaArena::debug_snapshot` for hang diagnosis.

### GPU peer
- House-owned f64 linear algebra over resident VRAM blocks, driver-JIT
  PTX, no vendor library: einsum, batched GEMM, Jacobi symmetric
  eigen and one-sided Jacobi SVD, each with a CPU reference and an
  `accel_op` registration; the Jacobi kernel shape (block per matrix
  or thread per matrix) is set from measurement
  (`JACOBI_THREAD_SHAPE_BATCH_PER_N`).
- Symmetric eigen and SVD by Householder reduction and bisection with
  inverse iteration for n >= 32 (`syev_bisect_batched`,
  `gesvd_bisect_batched`); `syev_auto_batched` and
  `gesvd_auto_batched` route by the measured rule
  (`SYEV_BISECT_MIN_N = 32`, `GESVD_BISECT_MIN_N = 64`).
- Ozaki-scheme f64 GEMM on the int8 tensor cores (`gpu_peer::ozaki`),
  explicit only, verified against its stated error bound.
- `pin_bulk` allocates contiguous spans and unpins whole spans.

### Benches and docs
- `gpu_linalg` bench with section selection
  (`FLYNNEL_BENCH_SECTIONS`), a GPU clock ramp before every timing,
  and cells over the pool's capacity skipped; measured tables for
  every op on both hosts in the wiki.
- Every repository URL points at `Variably-Constant/Flynnel`.

## 0.1.0

First published crate: the K-aware, NUMA-aware work-stealing
scheduler with extended-Flynn-taxonomy dispatch (`join`,
`for_each_chunk`, `cooperative_join_n`, `join_hybrid`,
`hybrid_pipeline`, the racing family, `k_join`), per-call `JobPlan`
with dispatch profiles and adaptive call sites, the backend registry
with CUDA, TPU-JAX, WebAssembly and shared-memory reference backends,
and the GPU-peer substrate (memory-mapped lanes, doorbell dispatch,
resident VRAM blocks, wide kernels).
