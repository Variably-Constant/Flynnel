---
title: How Flynnel Uses A Plan
weight: 2
---

This page gives the rules for where a call runs and how many chunks it
has. Read it when you want to choose the values of a plan yourself.
[Understand Plans](Understand-Plans.md) shows how to write a plan.

The rules are for `for_each_chunk` and the `flat` functions in Rust. The
built-in operations in all languages use the same rules for
[their blocks](#the-blocks-of-a-built-in-operation).

The times and counts on this page were measured on an AMD Ryzen 9 7900X
with 24 logical processors and Windows 11.

## The values in a plan

| Value | What it is used for |
|---|---|
| Number of items | Multiplied by the time for one item, it gives the time for the whole call. |
| Size of one item | Together with the number of items, it sets the profile when you do not set one yourself. |
| Profile | It describes the kind of work, and gives an estimated time for one item. |
| Time for one item | It sets where the call runs and how many chunks it has. |
| Number of workers | At most this many workers run chunks of the call. |

A plan always contains the number of items and the size of one item. The
other values are optional. [JobPlan Reference](JobPlan-Reference.md) lists
every setting.

## Where a call runs

Giving a call to the pool takes time. Flynnel measures this time on your
computer, and here it was 3.6 µs. A call that needs less time than that
is faster on the calling thread.

### With a time in the plan

Flynnel multiplies the time by the number of items. When the result is
less than 3.6 µs, the calling thread runs all the items. Otherwise, the
pool runs them.

If the time in your plan is too short, a long call can stay on the calling
thread. A short call can also take longer than usual, for example when
another program interrupts it. When a call with less than 3.6 µs of work by
its plan takes longer, Flynnel saves this for the line of code that made the
call. In later short calls from this line, the calling thread measures the
first items, as it does without a time in the plan. If they are short, it
runs all the items. If they are long, the pool runs the remaining items.

### Without a time in the plan

The calling thread runs the first item and measures it. A very short item
cannot be measured exactly, so the calling thread then measures a few
more. From the measured time, Flynnel calculates how much work the other
workers would take over. If this is 3.6 µs of work or more, the pool runs
the remaining items. Otherwise, the calling thread runs them.

In the first call from a line of code, the other workers have to take over
at least four times as much work, which is 14.4 µs here. The workers often
sleep before such a call, and then they need more time to start.

In these cases, the pool gets all the items at once:

- The call has 32 items or fewer, and it is the first call from its line
  of code. Flynnel expects that each item takes long, as files and images
  do.
- Earlier calls from the same line have shown that one item takes 3.6 µs
  or longer, and the other workers would take over at least 14.4 µs of
  work.
- The call has at least 256 items. Earlier calls from the same line have
  shown that the other workers would take over at least 7.2 µs of work.
  The second call from a line and one in 64 later calls are an exception:
  the calling thread measures its first items again.

The profiles `LatencyBound` and `MemoryBound` are for long items. With one
of them in the plan, the pool gets all the items of the first call from a
line at once, however many there are.

### When the pool takes longer than the calling thread

The pool can need much more time than usual. When other programs use all
the processors, a worker can lose its processor in the middle of a chunk.
The call then waits until the worker gets a processor again, and that can
take several milliseconds.

For this reason, Flynnel measures how long the pool takes for its part of
each call. It compares this with the time that the calling thread needs
for the same items. When the pool loses time in several calls from one
line, Flynnel does this:

1. The next call from this line is a test. The calling thread runs all its
   items.
2. If the calling thread was faster, it also runs the next calls from this
   line. This lasts as long as the time that the pool had lost.
3. Then the pool gets the calls again. If it still takes longer, there is
   another test, and the calling thread runs the calls for a longer time
   than before.

During a test and after it, the pool still gets the rest of a call when
the other workers would take over more work than the pool has lost.

This does not apply to the following calls:

- Calls with a time in the plan, unless the calling thread measures their
  first items.
- Calls with 32 long items or fewer from `for_each_chunk`,
  `for_each_indexed` and `collect_indexed`. Their items always start
  together.

## How many chunks a call has

The workers cut the items into two halves, and then cut the halves again.
[How A Call Runs](How-A-Call-Runs.md) shows this with an example. Three
rules set when they stop:

1. At first, the workers cut the items into about one or two pieces for
   each worker. When the plan contains a time, there is also at least one
   piece for each millisecond of work. For example, 1,000 items of 100 µs are
   100 ms of work, so the workers cut them into at least 100 pieces.
2. After that, a worker cuts a piece again only when another worker has
   taken work from its queue. Other workers do this when they have no work
   of their own. Because of this, a call has more chunks when some of its
   items take longer than others.
3. A worker does not cut a piece of 256 items or fewer. When Flynnel has a
   time for one item, this limit can be lower. It is then the number of
   items that take 3.6 µs together. For items of 200 ns, the limit is 18
   items. For items of 3.6 µs or longer, it is one item. The first call
   from a line of code has a higher limit for short items. It is the number
   of items that take 14.4 µs together, which are 72 items of 200 ns. This
   limit is always low enough for two pieces for each worker, because the
   later items can take longer than the measured ones.

This table shows the number of chunks in five calls from the same line of
code. The program ran twice, so there are two first calls:

| Items | Time for one item | Time in the plan | Chunks in the first call | Chunks in the next four calls |
|---|---|---|---|---|
| 1,000,000 | 5 ns | No | 143 and 150 | 185 to 232 |
| 16,000 | 200 ns | No | 63 and 65 | 63 to 1,248 |
| 1,000 | 20 µs | No | 721 and 767 | 456 to 797 |
| 1,000 | 10 µs | Yes | 519 and 571 | 482 to 561 |
| 1,000 | 100 µs | Yes | 518 and 594 | 511 to 592 |
| 1,000 | 2 ns | Yes | 1 and 1 | 1 |

The second row shows the third rule. In the first call, the limit was 72
items. In the later calls, it was 18 items, and the workers could cut the
pieces further.

In the last row, all the items together take 2 µs. The calling thread
runs them as one chunk.

The number of chunks is different in each call. Do not write code that
depends on it.

`for_each_chunk_indexed_min_leaf` takes the limit of the third rule from
you. [How To Handle Uneven Work](How-To-Handle-Uneven-Work.md) shows when
a limit of one item helps.

## What later calls use

Flynnel saves the times of the chunks for the line of code that made the
call. A later call from the same line uses them in four ways:

- When the measured items are long, the pool gets all the items at once,
  as described [above](#without-a-time-in-the-plan).
- When the pool was slower, the calling thread runs the call. The section
  [When the pool takes longer than the calling thread](#when-the-pool-takes-longer-than-the-calling-thread)
  describes this.
- The measured time for one item sets the limit of the third rule, when
  the plan contains no time.
- Flynnel compares two ways to run the call. The first way uses your plan
  as it is. The second way uses the profile that fits the measured times.
  Flynnel measures some calls of each kind and then uses the faster way.
  From time to time, it measures the other way again.

Flynnel makes this comparison only when your plan contains neither a time
nor a profile. When you set one of them, every call uses your plan as it
is.

## The blocks of a built-in operation

A built-in operation cuts its input into blocks of a fixed size. The rules
above then apply to the blocks, and one block is one item:

- An input with one block runs on the calling thread. An array of up to
  4,095 numbers has one block. For the sort, an array of up to 16,383
  numbers has one block.
- Without a time in the plan, the calling thread runs the first block and
  measures it. When earlier calls have shown that a block takes 3.6 µs or
  longer, the pool gets all the blocks at once.
- With 32 files or fewer, the pool gets all of them at once.
- The limit of the third rule is one block. An array has at most 256
  blocks, so an operation on an array has at most 256 chunks.

The time in your plan is the time for one number of an array, one byte of
a text, or one file. Flynnel multiplies it by the size of a block.

Python and PowerShell save the measured times for each built-in operation,
and not for each line of code.

## What a plan does not change

Every item is processed exactly once with every plan. A built-in operation
also returns the same result with every plan, because its blocks depend on
the input only.

A closure of yours can get different chunks in each call. This matters
when you add floating-point numbers, for example with `reduce_chunks`. The
last digits of such a sum depend on the order of the additions, so they
can be different in each call. `run_job` with the built-in sum returns the
same digits every time.

## See the values for your own calls

- [Understand Plans](Understand-Plans.md#read-a-plan) shows how to print
  where a plan runs its items and how long Flynnel expects them to take.
- [Measure A Parallel Call](Measure-A-Parallel-Call.md) shows how to
  record the chunks of a call.
- [How To Calibrate A Computer](How-To-Calibrate-A-Computer.md) shows how
  to print the time for giving a call to the pool on your computer.
