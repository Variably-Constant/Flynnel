---
title: How Workers Find Work
weight: 4
---

This page is for people who want to read or change the source code of the
pool. It describes what a worker does from one job to the next, and how it
goes to sleep. You do not need it to use Flynnel.
[How A Call Runs](How-A-Call-Runs.md) describes the same steps for users.

## Words on this page

| Word | Meaning |
|---|---|
| Worker | A thread of the pool. |
| Job | A piece of work that a worker can run. In the source code it is a `JobRef`: a pointer to the data, a pointer to the function, and four bytes that describe the job. |
| Queue | A list of jobs that belongs to one worker. The source code calls it a deque, because jobs can be taken from both ends. |
| Slot | A queue for a thread that is not part of the pool. Each NUMA node has 32 slots. |
| Latch | A value in memory that shows whether a job is done. |
| Round | One search for work in all the places that a worker looks in. |

## A call from your program becomes a job

A call to a parallel function comes from a thread of your program. In most
calls, this thread runs and measures the first items.
[How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md#without-a-time-in-the-plan)
gives the rules. To give the remaining items to the pool, the thread does
the following:

1. It takes a free slot.
2. It puts one job, which is all these items, into the queue of the slot.
3. It wakes all sleeping workers.
4. It checks for a short time whether the job is done. The plan sets this
   time.
5. When no worker has taken the job by then, the thread takes the job back
   and runs it. `with_caller_runs(false)` turns this step off for a plan.
6. Otherwise, the thread goes to sleep. The worker that finishes the job
   wakes it.

When more than 32 threads make calls at the same time, the other jobs go
into a queue that all workers share.

## A worker divides a job with `join`

The parallel functions cut their items into two halves with `join`. It
takes two closures, one for each half. A worker runs `join` in these steps:

1. It puts the second closure into its own queue. When too few workers are
   looking for work, it wakes a sleeping one.
2. It runs the first closure. This closure often calls `join` again and
   cuts its half further.
3. It looks for the second closure. When the closure is still in the
   queue, the worker takes it out and runs it.
4. When another worker has taken the closure, this worker runs other jobs
   until the closure is done.

A queue has 256 places, and each place can contain three jobs. When the
queue is full, the worker does not wait for a free place. It runs both
closures itself. If workers waited here, a program could stop completely:
all queues could be full while every worker waits, and no worker would be
left to take a job out.

If a closure panics, `join` still waits for the other closure. The data of
both closures is on the stack of the worker, so the stack must stay in
place until both are done. After that, `join` continues the panic.

## Where a worker looks for a job

A worker that has finished a job looks in these places, in this order:

1. The jobs that it took from another worker together with an earlier one.
   A worker can take up to three jobs at once.
2. Its mailbox. This is a small queue for jobs that only this worker may
   run. `cooperative_join_n` can put one closure into the mailbox of each
   worker, and plans with `with_mailbox_routing` use the mailboxes too.
3. Its own queues, newest job first.
4. The queue that all workers share.
5. The slots of the calling threads.
6. The queues of other workers, oldest job first. The first worker is
   chosen at random. In a pool with more than eight workers, one round
   looks at four of them.

While a worker waits in step 4 of `join`, it uses almost the same order.
It then looks first at the worker from which it took its last job, because
more jobs often follow in the same queue.

### Why a worker takes its own newest job

The newest job in a queue is the smallest piece, and its data was used
last. This data is often still in the cache of the processor.

Taking the oldest job from the worker's own queue was measured too, on an
AMD Ryzen 7 2700. A call with 10,000 items that do no work took 430 to
660 µs this way, and 41 to 53 µs with the newest job first.

### Why a worker takes the oldest job of others

The oldest job in a queue is the largest piece. A worker that takes it has
work for a longer time, and does not have to look again soon. The two
workers also use different ends of the queue, so they disturb each other
less.

### Queues for near and far workers

Two processors that share a cache can exchange data faster than two
others. Each worker therefore has four queues, one for each distance:

| Queue | Which workers can take its jobs |
|---|---|
| `SmtLocal` | The second hardware thread of the same core. |
| `IntraCcx` | The cores that share the same L3 cache, and the workers above. |
| `CrossCcx` | The same workers as `IntraCcx`. |
| `Public` | All workers. |

A job goes into `Public` unless the plan contains another value in
`deque_tier_hint`.

## How a worker goes to sleep

A sleeping thread uses no processor time, but waking it takes longer than
a short job. A worker therefore looks for work for a while before it goes
to sleep:

1. After a round without work, it lets the system run another thread and
   then looks again. It does this 32 times.
2. It then marks itself as sleepy in a counter that all workers share, and
   does up to 500 more rounds. A thread that adds a job changes the
   counter, and the worker then stays awake.
3. It marks itself as sleeping, looks once more for work, and goes to
   sleep.

The last look is needed because a job can arrive just before the worker
marks itself as sleeping. The thread that added this job did not see a
sleeping worker, so it woke none.

A thread that adds a job reads the shared counter. When its queue was
empty before, it wakes a sleeping worker only if fewer workers are looking
for work than there are new jobs. When its queue already contained jobs,
it always wakes one. In a program with many short calls, the workers stay
awake between the calls, so no thread has to be woken.

The variable `FLYNNEL_SPIN_WINDOW_ROUNDS` changes the number of rounds in
the second step. [Environment Variables](Environment-Variables.md)
describes it.

## How a thread waits for a job

A latch has four states:

| State | Meaning |
|---|---|
| `UNSET` | The job is not done. |
| `SLEEPY` | The job is not done, and the waiting thread is about to sleep. |
| `SLEEPING` | The job is not done, and the waiting thread is asleep. |
| `SET` | The job is done. |

The waiting thread changes the state from `UNSET` to `SLEEPY` and then to
`SLEEPING`. Each change fails when the state is already `SET`. The thread
then does not go to sleep, so it cannot sleep after its job is done.

The thread that finishes the job stores `SET` and reads the state that was
there before. Only when that state was `SLEEPING` does it wake the waiting
thread.

The memory of a latch can be reused as soon as it is `SET`, because the
waiting thread returns and its stack changes. Code that sets a latch must
therefore read everything it needs before it stores `SET`. This is why
`Latch::set` takes a pointer and not a reference.

## Workers for the second hardware thread

Many processors run two threads on each core. By default, the pool has one
worker for each of these hardware threads, and all of them take part in
every call.

With `FLYNNEL_SCHED_PHYSICAL_ONLY=on` or `FLYNNEL_SCHED_SMT=off`, the pool
has one normal worker for each core and an extra one for the second
hardware thread. The extra workers sleep until a plan uses them. Plans with
the profile `LatencyBound` or `MemoryBound` and plans with `with_smt` do
this.

## Several NUMA nodes

`NumaArena` contains one `LocalArena` for each NUMA node, and each
`LocalArena` has its own workers, slots and shared queue. A call goes to
the node in the plan, or to the node of the calling thread. Workers take
jobs only from workers of the same node.
[Processors And Memory](NUMA-And-Topology.md) describes how Flynnel finds
the nodes.

## Counters of a worker

`flynnel::sched::arena::global_local_arena()` returns the pool. Its
function `iter_worker_stats()` returns the counters of every worker since
the start of the program:

| Counter | What it counts |
|---|---|
| `local_pops` | Jobs that the worker took from its own queues. |
| `peer_steal_hits` | Jobs that it took from other workers. |
| `peer_steal_misses` | Rounds in which it found no job at any other worker. |
| `times_stolen_from` | Jobs that other workers took from it. |
| `single_pushes`, `burst_pushes` | Jobs that it put into a queue one at a time, and in groups. |
| `push_refusals` | Jobs that it ran itself because its queue was full. |

With `FLYNNEL_SCHED_SMT_AS_IO=on`, a thread in the background reads these
counters at regular times. It sets the number of pieces for each worker
that a call without a time starts with. The number is usually 2. It is 4
when workers take many jobs from each other, and 1 when they take few.

The function `debug_snapshot()` returns a text with the state of every
worker and the number of jobs in every queue. Use it when a program does
not continue.

## Values in the source code

| Name | Value | What it sets |
|---|---|---|
| `MIN_LEAF_ITEMS` | 256 | The largest number of items that `for_each_chunk` never cuts, when it has no time for one item. |
| `ADAPTIVE_SLOT_CAPACITY` | 256 | The places in a queue of a worker. |
| `JOBS_PER_SLOT` | 3 | The jobs in one place. |
| `EXTERNAL_SLOT_COUNT` | 32 | The slots for calling threads in one node. |
| `PROBE_FULL_CUTOFF` | 8 | The largest pool in which one round looks at every worker. |
| `PROBE_LARGE` | 4 | The workers that one round looks at in a larger pool. |
| `ROUNDS_UNTIL_SLEEPY` | 32 | The rounds before a worker marks itself as sleepy. |
| `DEFAULT_SPIN_WINDOW_ROUNDS` | 500 | The rounds after that, before it goes to sleep. |

## The source files

This is a good order for reading them:

| File in `src/sched/` | Contents |
|---|---|
| [`job.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/job.rs) | `JobRef`, and `StackJob` for a job whose data is on the stack of the waiting thread. |
| [`latch.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/latch.rs) | The latch with its four states, and one latch type for each kind of waiting thread. |
| [`jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs) | How workers go to sleep and are woken. |
| [`sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs) | `Parker`, which puts one thread to sleep until another one wakes it. |
| [`adaptive_worker.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_worker.rs) | The queue of a worker. It has two forms, and the pool can change from one to the other while it runs. |
| [`khl_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/khl_local.rs) | The form in which each place has its own number that shows whether its jobs can be taken. |
| [`fcl_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/fcl_local.rs) | The form in which one number shows this for all places. |
| [`chase_lev_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/chase_lev_local.rs) | The queue of Chase and Lev, on which the second form is built. |
| [`flynnel_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring.rs) | A ring with a fixed size, which several threads can write and read. |
| [`injector.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/injector.rs) | The queue that all workers of a node share. |
| [`notify_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/notify_ring.rs) | A ring whose readers sleep while it is empty. |
| [`arena_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_local.rs) | The workers of one node and the loop that each of them runs. |
| [`arena_numa.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_numa.rs) | The pools of all nodes together. |
| [`arena.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena.rs) | `join`, and the way a call from outside the pool starts. |
| [`par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs) | `for_each_chunk` and the other functions that cut items into chunks. |

The structure of the pool comes from
[rayon-core](https://crates.io/crates/rayon-core) 1.13. `jec_sleep.rs` is
based on the module `sleep` of that crate. rayon-core uses a mutex and a
condition variable for a sleeping worker. Flynnel stores the state of the
worker in an atomic value and parks its thread.
