---
title: Worker Processes
weight: 6
---

This page explains how Flynnel sends work to another process on the same
computer and receives the result.
[How To Use Worker Processes](How-To-Use-Worker-Processes.md) shows the
code. You need this page only when you want to know what the two processes
do, for example to find out why a result does not come.

## Why a second process

A worker is a thread of your program, and all threads of a program use the
same memory. If code on one worker crashes, the whole program ends. A
worker process has its own memory. If it crashes, your program continues.

This safety costs time. A call to a worker process takes at least 20 times
as long as running two closures with `flat::join`. The table below contains
the times.

## The two files

The main program makes two files, and all the processes map them into
memory. A process reads and writes a mapped file like ordinary memory.
All the processes that map the same file use the same memory for it, so
each process can immediately read what another one has written.

| File | What one place in it contains |
|---|---|
| List of calls | The number of a function, up to 48 bytes of arguments, and the position of the result place. |
| Results | One byte for the state of the result, and up to 56 bytes for the result itself. |

A place in either file has 64 bytes. This is the size of one cache line,
which is the amount of memory that processors exchange in one step. Two
processes that work on different places therefore do not slow each other
down.

You choose the number of places when you make the files. Flynnel rounds
both numbers up to a power of two, and it uses the places again.

A call keeps its result place until you read the result. The second file
therefore needs a place for every call whose result you have not read yet.
When all places are taken, the next call returns an error and sends
nothing. Read every result, also when you do not need it. A result that
nobody reads keeps its place as long as the file is used.

## The steps of one call

1. The main program takes a free result place. Its state is "empty".
2. It writes the function number, the arguments and the position of the
   result place into the list. After that, it increases the number of
   calls in the list.
3. A worker process takes the oldest call from the list. When several
   worker processes try to take the same call, exactly one of them gets it.
4. The worker process finds the function that belongs to the number and
   runs it.
5. It copies the result into the result place. After that, it changes the
   state to "done" or to "failed".
6. The main program checks the state until it is no longer "empty". It
   then reads the result and sets the state back to "empty". The result
   place is free again.

In steps 2 and 5, the number of calls and the state change last. The other
process looks only at these two values, so it never reads a call or a
result that is not complete.

## Why you send a name instead of a closure

A closure consists of code and of the values that the code uses. The code
is at a different address in each process. The values can point to memory
that the other process does not have. A closure from one process therefore
cannot run in another one.

Flynnel sends a number that stands for the function. `hash_name("add")`
calculates this number from the name and gives the same number in every
process. Each worker process has a table of numbers and functions.
`register` adds a function to this table.

The main program always gets a result or an error for a call that a worker
process has finished:

| What happened | What the main program gets |
|---|---|
| The function returned up to 56 bytes. | These bytes. |
| The function returned more than 56 bytes. | An error that contains the length of the result. |
| The function returned an error. | The text of the error. Only the first 56 bytes are sent. |
| The worker process has no function with this number. | An error that contains the number. |

## What happens when a process ends

| Which process ends | What happens |
|---|---|
| A worker process that is not running a call | The calls stay in the list. The other worker processes run them. |
| A worker process during a call | This call never gets a result and keeps its result place. The other calls are not affected. |
| The main program | The worker processes find no more calls. They continue to look for calls until your code stops them. |

Your main program therefore needs a time limit when it waits for a result.
A worker process needs a condition to stop. Both programs in the guide have
them.

## How long a call takes

These times are for a call that adds two numbers, from the start of the
call until the main program has the result. They were measured on an AMD
Ryzen 7 2700 with 16 logical processors. On this computer, eight logical
processors share a cache. Two threads of one program took the places of the
two processes. They used the two files in the same way.

| Where the two threads ran | Time for one call |
|---|---|
| On the two logical processors of one core | 342 ns |
| On two cores that share a cache | 424 ns |
| Where the operating system put them | 533 ns |
| On two cores that do not share a cache | 881 ns |

On the same computer, `flat::join` took 17 ns to run two closures. Sending
a message to another thread and receiving a reply with
`std::sync::mpsc::sync_channel` took 910 ns.

The times differ because each call moves data from the cache of one core
to the cache of another one, and back. The distance between the two cores
sets the time. [Processors And Memory](NUMA-And-Topology.md) shows how to
measure this distance on your computer.

You can repeat the measurement in a copy of the source code:

```sh
cargo bench --features shared-memory-worker-reference --bench chase_lev_mmf
```

## Limits

- All the processes must run on the same computer, because they share its
  memory.
- Only the process that made the files can add calls to the list.
- All the processes must use the same version of Flynnel, because the
  layout of the files can change between versions.
- The pool does not use worker processes. `for_each_chunk` and the other
  parallel functions run your closures on the threads of your program.

## Where the ideas come from

- The list of calls is the queue that Chase and Lev described in
  [Dynamic Circular Work-Stealing Deque](https://dl.acm.org/doi/10.1145/1073970.1073974)
  (2005). Flynnel puts this queue into a mapped file.
- [Ray](https://www.usenix.org/conference/osdi18/presentation/moritz)
  (2018) also sends a number for a function instead of its code.
- The [POSIX standard](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html)
  defines how several processes map the same file. Flynnel uses the crate
  [memmap2](https://crates.io/crates/memmap2), which does this on Windows,
  Linux and macOS.
