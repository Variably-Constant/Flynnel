---
title: How A Call Runs
weight: 1
---

This page follows one parallel call from its start to its return. Read it
when you want to understand the times you measure. It describes
`for_each_chunk` in Rust and the built-in operations in every language,
which run in the same way.

The times on this page were measured on an AMD Ryzen 9 7900X with 24
logical processors and Windows 11.

## The first call starts the workers

A worker is a thread that does the work of parallel calls. All the workers
together are the pool. The first parallel call of your program starts one
worker for each processor that your program may use. This took about
0.6 ms.

The workers stay until your program ends, so later calls start no
threads. A worker without work goes to sleep and uses no processor time.

## The call compares the work with the cost of the pool

Waking workers and waiting for their result takes time. Flynnel measures
this time on your computer, and here it was 3.6 µs. When all the items of
a call take less time than that, the calling thread is faster on its own.
The calling thread is the thread that made the call.

Flynnel therefore needs to know how long one item takes. It gets the time
in one of these ways:

- Your plan can contain the time.
- The calling thread runs the first few items and measures them. After
  that, the calling thread or the pool runs the remaining items.
- Earlier calls from the same place in your program have measured the
  time. When it shows that the items take long, the pool gets all of them
  at once.

Flynnel also measures how long the pool takes. On a computer where other
programs use all the processors, the pool can be slower than the calling
thread. The calling thread then runs the next calls from this place in
your program for a while.

[How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md) gives the exact
rules.

## The workers cut the items into chunks

The calling thread gives the whole call to the pool as one job, and one
worker takes it. This worker cuts the items into two halves. It puts one
half into its own queue and cuts the other half again. It stops cutting
when a piece has the size of one chunk, and runs that chunk.

A worker without work looks into the queues of the other workers and takes
a piece from one of them. It then cuts this piece in the same way. This
method is called work stealing.

This is one way in which 8,000 items can be divided into four chunks:

```text
items 0 to 7,999
├── items 0 to 3,999          worker 1 cuts this half again
│   ├── items 0 to 1,999          worker 1 runs this chunk first
│   └── items 2,000 to 3,999      worker 3 takes this chunk
└── items 4,000 to 7,999      worker 2 takes this half and cuts it again
    ├── items 4,000 to 5,999      worker 2 runs this chunk first
    └── items 6,000 to 7,999      worker 2 runs this chunk next
```

A worker takes the newest piece from its own queue. That piece is small,
and its data is close to the data that the worker has just used. From the
queue of another worker, it takes the oldest piece. That piece is the
largest one, so the worker has work for a longer time.

Because of this, chunks can take different times. While one worker runs a
slow chunk, the other workers take the remaining ones.

The workers do not run the same chunks in every call. Your result does not
depend on this, because each chunk works on its own items.

## A built-in operation cuts its input into blocks first

A block is a part of the input with a fixed size. The size depends on the
input and not on the number of workers. For an array, a block has at least
2,048 numbers, and there are at most 256 blocks.

The blocks are the items of the parallel call. The workers divide them as
described above. Flynnel then combines the results of the blocks, always
in the same order. The result is therefore the same with any plan and any
number of workers, also for a sum of floating-point numbers.

## The calling thread waits for the last chunk

After the calling thread has given the job to the pool, it checks for a
short time whether the job is done. A short job often ends within this
time. Then the calling thread goes to sleep, and the worker that finishes
last wakes it.

It can happen that no worker takes the job in this time, because all of
them are busy with other calls. The calling thread then takes the job back
and starts to run it itself. Your call therefore makes progress while
other calls use the pool.

The call returns when every chunk is done. If a closure panics, the call
raises the panic on the calling thread.

## Later calls use measured times

Flynnel measures the chunks of every call and saves the times. In Rust, it
saves them for the line of code that made the call. In Python and
PowerShell, it saves them for each built-in operation. The next call from
the same place uses these times to set the size of its chunks.

The first call of a program is therefore the slowest one. A call that
calculated 100,000 logarithms usually took 1.0 to 1.3 ms as the first call
of a program. The next calls took about 0.1 ms.

## A chunk can make another parallel call

A closure can make a parallel call itself. The worker cuts the items of
the inner call and puts the pieces into its own queue, where other workers
can take them. Until the inner call is done, the worker runs other pieces.
The number of threads stays the same, however many calls are inside each
other.

## An item must not wait for another item

A closure must not wait for another item of the same call, for example
with a barrier or a channel. One thread can run both items, one after the
other. The first item then waits for an item that cannot start, and the
call never ends.

To run a few closures that wait for each other, start one thread for each
of them with `std::thread::scope`.

## An item can run on the calling thread

The calling thread runs the items of a short call and the first items of
most other calls. It runs them on its own stack, which is the memory for
function calls and local variables. A worker has a stack of 8 MiB. The
main thread of a Rust program on Windows has 1 MiB.

A closure needs a large stack when it calls itself many times or has
large arrays as local variables. For such a closure, use a plan with
`with_caller_runs(false)`. Every item then runs on a worker, and the
calling thread waits.

## Flynnel reads arrays from Python and PowerShell directly

In Rust, a closure works directly on your slice. In Python and
PowerShell, the built-in operations read an array of 64-bit
floating-point numbers directly from your program's memory. The calling
thread first copies and converts the numbers of any other array or list.
When an operation returns an array, the calling thread also makes this
array, as a copy of your numbers. The workers then calculate in the new
array.

For a short calculation, these copies can take longer than the
calculation. [How To Pass Arrays Quickly](How-To-Pass-Arrays-Quickly.md)
shows how to avoid them.

## See the steps yourself

[Measure A Parallel Call](Measure-A-Parallel-Call.md) records the steps of
a real call and prints them with the worker that ran each item.
