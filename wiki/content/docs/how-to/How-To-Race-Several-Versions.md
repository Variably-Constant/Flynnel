---
title: How To Race Several Versions
weight: 13
---

Sometimes you have several ways to solve a problem, and you cannot tell
in advance which one is best for your data. With Flynnel you can run them
at the same time and keep one result. This is called a race. The functions
on this page are for Rust.

| What you want | Function |
|---|---|
| The first result. The other versions can then stop. | `race_any` |
| The best result of all the versions. | `explore_select` |
| The best result that is found within a time limit. | `race_deadline` |
| A result that several versions agree on. | `race_agree` |

## Keep the first result

An insertion sort is fast when the values are almost in order, and very
slow when they are not. This program runs it at the same time as the sort
of the standard library. It uses the result of the version that finishes
first.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/first_result.rs"}
use flynnel::{CancelToken, JobPlan, race_any};

/// Sorts by moving each value to its place, one step at a time.
fn insertion_sort(mut values: Vec<u32>, cancel: &CancelToken) -> Vec<u32> {
    for i in 1..values.len() {
        // The other version has finished, so this one can stop.
        if cancel.is_canceled() {
            return values;
        }
        let mut j = i;
        while j > 0 && values[j - 1] > values[j] {
            values.swap(j - 1, j);
            j -= 1;
        }
    }
    values
}

fn main() {
    let values: Vec<u32> = (0..100_000).map(|i| i * 7_919 % 100_003).collect();
    let plan = JobPlan::new(0, 2);
    let (version, sorted) = race_any(&plan, 2, |version, cancel| {
        let mut copy = values.clone();
        if version == 0 {
            insertion_sort(copy, cancel)
        } else {
            copy.sort_unstable();
            copy
        }
    })
    .expect("a race with two versions");
    println!("version {version} finished first");
    println!("sorted: {}", if sorted.is_sorted() { "yes" } else { "no" });
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
version 1 finished first
sorted: yes
```

The call returns when all the versions have returned. A slow version must
therefore check `is_canceled` often and return when it is true. The value
it returns then is not used.

## Keep the best result

`explore_select` runs every version to the end and keeps the best result.
You decide which of two results is better. In this program, eight walkers
start at different places and walk uphill. A walker stops on the top of
the nearest hill, so only some of them find the highest one.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/best_result.rs"}
use flynnel::{JobPlan, explore_select};

/// The height of the land at `x`. There are several hills.
fn height(x: f64) -> f64 {
    x.sin() * x
}

/// Walks uphill from `start` and returns the place and the height of the top.
fn climb(start: f64) -> (f64, f64) {
    let mut x = start;
    let step = 0.001;
    loop {
        if height(x + step) > height(x) {
            x += step;
        } else if height(x - step) > height(x) {
            x -= step;
        } else {
            return (x, height(x));
        }
    }
}

fn main() {
    let plan = JobPlan::new(0, 8);
    let (walker, (x, top)) = explore_select(
        &plan,
        8,
        // Each walker starts at a different place.
        |walker| climb(walker as f64 * 4.0),
        // The higher top is better.
        |a, b| a.1 > b.1,
    )
    .expect("a race with eight walkers");
    println!("walker {walker} is the highest: {top:.2} at {x:.2}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
walker 7 is the highest: 26.72 at 26.74
```

If two results are equally good, the version with the lower number wins.

## Stop at a time limit

`race_deadline` is for calculations that keep improving their result. Each
version sends every better result to Flynnel with `submit`, and returns
when `is_expired` is true. This program looks for the largest value of a
function at random places for 50 milliseconds.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/time_budget.rs"}
use std::time::Duration;

use flynnel::{JobPlan, race_deadline};

fn main() {
    let plan = JobPlan::new(0, 8);
    let (best, x) = race_deadline(&plan, Duration::from_millis(50), 8, |version, clock| {
        // A simple random number generator. Each version has its own start value.
        let mut random = 1_234_567 + version as u64;
        let mut best = f64::NEG_INFINITY;
        while !clock.is_expired() {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let x = random as f64 / u64::MAX as f64 * 30.0;
            let value = x.sin() * x;
            if value > best {
                best = value;
                clock.submit(value, x);
            }
        }
    })
    .expect("a race with eight versions");
    println!("largest value {best:.2} at {x:.2}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
largest value 26.72 at 26.74
```

## Check that several versions agree

`race_agree` runs all the versions on the same input and counts how many
give the same result. You can use it to check a fast new version against
an old one. This program adds up the numbers from 1 to 1,000 in three
ways and needs at least two equal results.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/agree.rs"}
use flynnel::{Agreement, JobPlan, race_agree};

fn main() {
    let plan = JobPlan::new(0, 3);
    let result = race_agree(&plan, 3, 2, |version| match version {
        0 => (1..=1_000u64).sum::<u64>(),
        1 => 1_000 * 1_001 / 2,
        // This version has a mistake. It leaves out the last number.
        _ => (1..1_000u64).sum::<u64>(),
    });
    match result {
        Agreement::Consensus { value, agree, total } => {
            println!("{agree} of {total} versions returned {value}");
        }
        Agreement::Split { total, .. } => println!("the {total} versions do not agree"),
    }
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
2 of 3 versions returned 500500
```

## Other races

The [Sched Module Reference](Sched-Module-Reference.md#race) describes
five more functions:

| Function | Result |
|---|---|
| `race_variants` | The first result that is good enough, from a fast, a more exact and a fully correct version. |
| `race_quorum` | The first results of several versions, for example the first 3 of 5. |
| `race_refute` | The first of two opposite results, such as a proof or a counterexample. |
| `race_tournament` | The last version that is left after several rounds. Each round removes the weaker ones. |
| `race_statistical` | The best version when each measurement is partly random. |
