---
title: Kinds Of Parallel Work
weight: 7
---

A computer can work in parallel in several ways, and it can use more than
one of them at the same time. This page describes the eight kinds that
Flynnel has functions for. For each kind, it names the functions and the
guide that shows them.

## Flynn's four classes

[Michael J. Flynn](https://en.wikipedia.org/wiki/Michael_J._Flynn) is a
computer scientist. In 1966, he divided computers into four classes. A
class depends on two questions: How many sequences of instructions does
the computer run at the same time? How many sequences of data do these
instructions work on?

| Class | Meaning | Example |
|---|---|---|
| SISD | Single instruction, single data | An ordinary loop on one thread. |
| SIMD | Single instruction, multiple data | One instruction that adds four pairs of numbers. |
| MISD | Multiple instruction, single data | Several methods that calculate the same result. |
| MIMD | Multiple instruction, multiple data | Cores that each run their own part of a program. |

The name Flynnel combines Flynn with flannel, a fabric. Fabric is made of
two sets of threads that cross each other.

## Four more classes

Some parallel work does not fit into these four classes. Flynnel uses four
more names for it. NVIDIA introduced the name SIMT for its graphics cards.
The other three names come from Flynnel.

| Class | Meaning | Example |
|---|---|---|
| SIMT | Single instruction, multiple threads | A graphics card that runs one program in thousands of threads. |
| MIMT | Multiple instruction, multiple threads | A processor and a graphics card that each calculate a part of a job. |
| SIMC | Single instruction, multiple cores | Cores that run the same code for the parts of one result. |
| MIMC | Multiple instruction, multiple cores | Cores that run different code for the parts of one result. |

## The functions for each kind

| Kind | Functions | Guide |
|---|---|---|
| SISD | Every parallel function, when the plan allows one worker. | [How To Limit Workers](How-To-Limit-Workers.md) |
| SIMD | The loop inside your closure. | [Use vector instructions](#use-vector-instructions-in-each-chunk) on this page |
| MISD | `race_any`, `race_agree` and the other functions whose names begin with `race_`. | [How To Race Several Versions](How-To-Race-Several-Versions.md) |
| MIMD | `for_each_chunk`, `join`, all the built-in operations, and most other functions. | [Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md) |
| SIMT | The backends for graphics cards, and the GPU peer. | [How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md) |
| MIMT | `join_hybrid`, `hybrid_pipeline` and the other functions whose names begin with `hybrid_`. | [How To Split Work Between CPU And GPU](How-To-Split-Work-Between-CPU-And-GPU.md) |
| SIMC and MIMC | `cooperative_join_n`. | [Run a list of closures](Run-Your-Own-Code-In-Parallel.md#run-a-list-of-closures) |

[How To Choose A Function](How-To-Choose-A-Function.md) starts from what
you want to calculate and names the function in each language.

## Different work on each core

Most calls of Flynnel are of the kind MIMD. Each worker runs its own chunk
and needs nothing from the other chunks. The workers therefore never wait
for each other. The call only has to wait for the last chunk.

## Use vector instructions in each chunk

One core can also calculate with several numbers at the same time. It has
vector instructions for this. One such instruction works on two, four or
eight numbers of type `f64`, depending on the processor.

`for_each_chunk` gives your closure a whole chunk, and your closure has a
loop over the numbers of the chunk. The Rust compiler can often use vector
instructions for such a loop. Your program then uses both kinds together:
several cores, and on each core several numbers in one instruction.

The compiler does not change the order of additions of floating-point
numbers, because another order can give a slightly different sum. For a
simple sum, it therefore cannot use vector instructions. You can choose
another order in your own code. This program calculates a sum in both ways.
In the second way, each chunk has eight partial sums that do not depend on
each other:

```rust {filename="src/bin/partial_sums.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::reduce_chunks;

fn sum_in_order(numbers: &[f64]) -> f64 {
    numbers.iter().sum()
}

fn sum_in_eight_parts(numbers: &[f64]) -> f64 {
    let mut parts = [0.0; 8];
    let (groups, rest) = numbers.as_chunks::<8>();
    for group in groups {
        for (part, x) in parts.iter_mut().zip(group) {
            *part += x;
        }
    }
    sum_in_order(&parts) + sum_in_order(rest)
}

fn main() {
    let numbers: Vec<f64> = (0..1_000_000).map(f64::from).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let calculate = |sum_of_chunk: fn(&[f64]) -> f64| {
        reduce_chunks(
            &plan,
            &numbers,
            || 0.0,
            |so_far, chunk| so_far + sum_of_chunk(chunk),
            |a, b| a + b,
        )
    };
    println!("in order:       {}", calculate(sum_in_order));
    println!("in eight parts: {}", calculate(sum_in_eight_parts));
}
```

```text {filename="Output"}
in order:       499999500000
in eight parts: 499999500000
```

This table shows the times of both functions, on one thread and on the 24
workers of an AMD Ryzen 9 7900X with Windows 11:

| Numbers | One thread, in order | One thread, in eight parts | Workers, in order | Workers, in eight parts |
|---|---|---|---|---|
| 1,000,000 | 0.58 ms | 0.08 ms | 0.08 ms | 0.03 ms |
| 10,000,000 | 5.7 ms | 1.5 ms | 1.1 ms | 1.0 ms |

## Several methods for one result

Two or more methods can calculate the same result at the same time. There
are two reasons to do this:

- You do not know which method is the fastest for your data. The call
  returns the first result, and the other methods stop.
- You want to find errors. The call compares the results of the methods.

This uses more processor time than one method alone.

## One program in many threads of a graphics card

A graphics card runs the same program in thousands of threads. The threads
work in groups. On an NVIDIA card, a group has 32 threads, and all of them
run the same instruction at the same time.

At an `if`, some threads of a group can need one branch, and the others the
other branch. The group then runs both branches, one after the other. A
graphics card is therefore good for calculations that need the same steps
for every item.

## A processor and a graphics card together

The processor and the graphics card can work at the same time on different
parts of a job, or on different steps of it. The data for the card must be
copied to its memory first, and the results must be copied back. If these
copies take too long, one device alone is faster than both together.

## Several cores for one result

Sometimes a program can continue only when several parts are ready.
`cooperative_join_n` runs a list of closures. It waits for all of them and
returns their results in the order of the list, whichever worker ran each
one.

The kind is SIMC when all the closures contain the same code, and MIMC when
they contain different code. Flynnel runs both in the same way.
