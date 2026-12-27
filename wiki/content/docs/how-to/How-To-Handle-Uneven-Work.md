---
title: How To Handle Uneven Work
weight: 5
---

Work is uneven when some items take much longer than others. Files of
different sizes are an example. So are rows of a table with different
lengths, and searches that stop as soon as they find something.

## Start with a normal call

You usually do not have to do anything. Flynnel gives each worker a few
chunks. A worker that has finished its own chunks takes a chunk from
another worker, so the workers finish at about the same time.

This program uses the rule of the Collatz problem. Start with a number.
If it is even, divide it by 2. If it is odd, multiply it by 3 and add 1.
Repeat this until the number is 1. The number 8 needs 3 steps, and some
other numbers need hundreds. The program finds the number below one
million that needs the most steps.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/collatz.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::reduce_chunks;

/// The number of steps until `n` becomes 1.
fn steps(mut n: u64) -> u32 {
    let mut count = 0;
    while n != 1 {
        n = if n.is_multiple_of(2) { n / 2 } else { 3 * n + 1 };
        count += 1;
    }
    count
}

fn main() {
    let numbers: Vec<u64> = (1..1_000_000).collect();
    let plan = JobPlan::new(0, 999_999);
    let (most, number) = reduce_chunks(
        &plan,
        &numbers,
        || (0, 0),
        |best, chunk| chunk.iter().map(|&n| (steps(n), n)).fold(best, Ord::max),
        Ord::max,
    );
    println!("{number} needs {most} steps");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
837799 needs 524 steps
```

## Allow small chunks

`collect_indexed` and `for_each_indexed` have an argument for the
smallest number of items in a chunk. One worker runs a whole chunk, one
item after the other. If several long items are in one chunk, the other
workers cannot help with them. Use 1 when the items are uneven and each
one takes a microsecond or more.

This table shows the effect. The call has 2,000 items. The last 40 items
take 1 millisecond each, and the other items take 10 microseconds each.
The times on this page were measured on an AMD Ryzen 9 7900X with 24
logical processors and Windows 11.

| Smallest number of items in a chunk | Time |
|---|---|
| 1 | 3.1 ms |
| 64 | 41 ms |

## Divide a very long item

A call cannot end before its longest item has ended. If one item takes as
long as many others together, divide it. A closure can make a parallel
call of its own, and the free workers then help with that item.

This program counts the vowels in 1,001 texts. The last text is much
longer than the others.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/divide_item.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::{collect_indexed, reduce_chunks};

/// Counts the vowels in some letters.
fn count(letters: &[u8]) -> usize {
    letters.iter().filter(|letter| b"aeiou".contains(letter)).count()
}

/// Counts the vowels in one text. A long text is divided between workers.
fn vowels(text: &str) -> usize {
    let letters = text.as_bytes();
    let plan = JobPlan::new(0, letters.len() as u32);
    reduce_chunks(&plan, letters, || 0, |sum, chunk| sum + count(chunk), |a, b| a + b)
}

fn main() {
    let mut texts = vec!["a short text".to_string(); 1_000];
    texts.push("a very long text ".repeat(500_000));
    let plan = JobPlan::new(0, texts.len() as u32);
    let counts = collect_indexed(&plan, texts.len(), 1, |i| vowels(&texts[i]));
    println!("first text: {}, last text: {}", counts[0], counts[1_000]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
first text: 3, last text: 2000000
```

The program does not check whether a text is long. For a short text, the
worker that makes the inner call also runs it, and the call does not use
other workers.

If a problem divides into parts, and these parts divide again, use
`flat::join`.
[Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md#divide-a-job-into-smaller-jobs)
shows how to sort a slice this way.

## Files of different sizes

The functions that count lines and search files give each file to one
worker. This is the same in Rust, Python and PowerShell. Pass all the
files in one call. The order of the files makes little difference, but
the call cannot end before the largest file is done.

The functions that hash files share a long file among several workers, so
one large file does not delay the call in this way.

## Check the result

[Measure A Parallel Call](Measure-A-Parallel-Call.md#read-the-times-of-the-chunks)
shows how to read the times of the chunks. The spread of these times
tells you how uneven the chunks are.
