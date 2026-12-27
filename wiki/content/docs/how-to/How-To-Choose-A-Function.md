---
title: How To Choose A Function
weight: 1
---

Find what you want to do in the tables on this page. Each row names the
function to call in each language. The Rust functions in
`flynnel::kernels` are the same built-in operations as in Python and
PowerShell.

## Arrays of numbers

| What you want to do | Rust | Python | PowerShell |
|---|---|---|---|
| Change every element | `flat::par_for_each_mut` | `kernels.map` | `Invoke-FlynnelMap` |
| Change every element in the same array | `flat::par_for_each_mut` | `kernels.map_into` | `Update-FlynnelArray` |
| Combine two arrays | `for_each_chunk_triple` | `kernels.zip` | `Invoke-FlynnelZip` |
| Calculate a sum, a mean or another single number | `reduce_chunks` | `kernels.reduce` | `Measure-FlynnelReduce` |
| Calculate a dot product | `kernels::dot_product` | `kernels.dot_product` | `Get-FlynnelDotProduct` |
| Count the values in each part of a range | `kernels::histogram` | `kernels.histogram` | `Get-FlynnelHistogram` |
| Calculate running totals | `kernels::prefix_sum` | `kernels.prefix_sum` | `Get-FlynnelPrefixSum` |
| Sort | `kernels::sort` | `kernels.sort` | `Invoke-FlynnelSort` |

[Process An Array](Process-An-Array.md) has a complete program for most
of these rows.

## Files

| What you want to do | Rust | Python | PowerShell |
|---|---|---|---|
| Count the lines of many files | `kernels::file_line` | `kernels.file_line` | `Measure-FlynnelFileLine` |
| Count the bytes of many files | `kernels::file_byte` | `kernels.file_byte` | `Measure-FlynnelFileByte` |
| Find text in many files | `kernels::search_file` | `kernels.search_file` | `Search-FlynnelFile` |
| Calculate the hash of each file | `kernels::file_hash` | `kernels.file_hash` | `Measure-FlynnelFileHash` |
| Compare files with saved hashes | `kernels::file_hash_check` | `kernels.file_hash_check` | `Test-FlynnelFileHash` |

[Search And Check Files](Search-And-Check-Files.md) uses these functions.

## Text in memory

| What you want to do | Rust | Python | PowerShell |
|---|---|---|---|
| Count lines, words and matches | `kernels::text_count` | `kernels.text_count` | `Measure-FlynnelTextCount` |
| Find text | `kernels::search_text` | `kernels.search_text` | `Search-FlynnelText` |
| Split text | `kernels::split_text` | `kernels.split_text` | `Split-FlynnelText` |
| Replace text, or change it to capital or small letters | `kernels::update_text` | `kernels.update_text` | `Update-FlynnelText` |

[Work With Text](Work-With-Text.md) uses these functions.

## Your own Rust code

These functions run a closure on the workers. The functions without a
module name are in `flynnel`. The others are in
`flynnel::sched::par_iter`, and `flat` is `flynnel::flat`.

| What you want to do | Function |
|---|---|
| Change every item of a slice | `flat::par_for_each_mut` |
| Change a slice one chunk at a time | `flat::par_for_each_chunk_mut`, or `for_each_chunk` with a plan |
| Change a slice, and know the position of each chunk | `par_iter::for_each_chunk_indexed` |
| Change a slice in chunks of one exact size | `par_iter::for_each_fixed_chunk` |
| Change one slice with the values of another | `par_iter::par_zip_apply` |
| Calculate one slice from two others | `par_iter::for_each_chunk_triple` |
| Read a slice without changing it | `for_each_chunk_ref` |
| Run a closure for each index | `for_each_indexed` |
| Calculate one result for each index | `par_iter::collect_indexed` |
| Calculate one result from a whole slice | `par_iter::reduce_chunks` |
| Run two closures at the same time | `flat::join`, or `join` with a plan |
| Run a list of closures at the same time | `cooperative_join_n` |
| Run several versions and use the first result | `race_any` |
| Run a closure on the CPU and another on a GPU | `join_hybrid` |

[Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md) has a
program for most of these rows. The
[Sched Module Reference](Sched-Module-Reference.md) lists every function.

The items or closures of one call must not wait for each other.
[How A Call Runs](How-A-Call-Runs.md#an-item-must-not-wait-for-another-item)
explains why.

## Your own Python or PowerShell code

The workers cannot run Python or PowerShell code. You have two choices:

- Build your calculation from built-in operations. For example, a
  standard score is a mean, a variance, an `Offset` and a `Scale`.
  [Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md#calculate-standard-scores)
  shows this.
- Write the calculation in Rust, C or another language that can be
  compiled to WebAssembly. The workers can run a WebAssembly function,
  and Python and PowerShell can call it for every number of an array.
  [How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md)
  shows this.

## When not to use Flynnel

Use an ordinary loop when the whole job takes only a few microseconds.
Also use one when each item needs a very short calculation and there are
not many items. This table shows two calculations. The first one adds 1 to
every number of an array, and the second one calculates its base-2
logarithm. The times were measured on an AMD Ryzen 9 7900X with 24 logical
processors and Windows 11.

| Numbers | Add 1, loop | Add 1, Flynnel | Logarithm, loop | Logarithm, Flynnel |
|---|---|---|---|---|
| 100 | Less than 0.1 µs | 0.25 µs | 0.4 µs | 0.6 µs |
| 1,000 | 0.1 µs | 0.35 µs | 4.0 µs | 4.2 µs |
| 10,000 | 1.0 µs | 1.4 µs | 69 µs | 16 µs |
| 100,000 | 9.6 µs | 12 µs | 600 µs | 81 µs |
| 1,000,000 | 200 µs | 150 µs | 4,200 µs | 480 µs |

[Getting Started](Getting-Started.md#compare-flynnel-with-an-ordinary-loop)
has a program that measures this on your computer.
