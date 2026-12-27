---
title: How To Compare Two Results
weight: 14
---

Sometimes two calculations must give exactly the same bytes. Examples are
an old and a new version of a program, or the same calculation on the
processor and on a graphics card. This guide shows how to check this
without keeping both results.

You give Flynnel the parts of a result, one after the other. It
calculates one short value from all of them, which is called the root.
If two roots are the same, the two results are the same. You can also
save a root and compare it with the root of a later run.

This program calculates a result with ten parts three times. The third
time, it changes one number in part 7.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/compare_results.rs"}
use flynnel::sched::VerifyChain;

/// Calculates a result with ten parts and returns its root.
fn root(changed_part: Option<i32>) -> [u8; 32] {
    let chain = VerifyChain::new();
    for part in 0..10 {
        let mut numbers: Vec<f64> = (0..1_000).map(|i| f64::from(part * 1_000 + i).sqrt()).collect();
        if changed_part == Some(part) {
            numbers[0] += 0.001;
        }
        let bytes = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
        chain.submit_chunk(bytes);
    }
    chain.finalize()
}

fn main() {
    let first = root(None);
    let second = root(None);
    let third = root(Some(7));
    println!("first and second are the same: {}", first == second);
    println!("first and third are the same: {}", first == third);
}
```

```text {filename="Output"}
first and second are the same: true
first and third are the same: false
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="compare_results.ps1"}
Import-Module Flynnel

# Calculates a result with ten parts.
function Get-Result([int] $ChangedPart = -1) {
    $chain = New-FlynnelVerifyChain
    foreach ($part in 0..9) {
        [double[]] $numbers = foreach ($i in 0..999) { [Math]::Sqrt($part * 1000 + $i) }
        if ($part -eq $ChangedPart) { $numbers[0] += 0.001 }
        $null = $chain.Add($numbers)
    }
    $chain
}

$first = Get-Result
$second = Get-Result
$third = Get-Result -ChangedPart 7
"first and second are the same: $((Compare-FlynnelVerifyChain $first $second).RootsAgree)"
$comparison = Compare-FlynnelVerifyChain $first $third
"first and third are the same: $($comparison.RootsAgree)"
"the first different part: $($comparison.FirstDivergingIndex)"
```

```text {filename="Output"}
first and second are the same: True
first and third are the same: False
the first different part: 7
```
{{< /tab >}}

{{< /tabs >}}

Add the parts in the same order each time. The same parts in another
order give another root.

In PowerShell, `Compare-FlynnelVerifyChain` also shows which part is the
first one that differs. To save the root of a chain, use its method
`Root()`, which returns it as text. In Rust, `finalize` returns the root
as 32 bytes.

If a process has an [I/O pool](How-To-Read-Files-On-Separate-Threads.md#use-the-io-pool-of-the-process),
Rust calculates the root on that pool while your program makes the next
part.

## Results that are almost the same

A root shows only whether the bytes are equal. Two results that differ in
the last digit have different roots. This often happens when a
floating-point sum is added up in a different order.
[Process An Array](Process-An-Array.md#why-you-always-get-the-same-result)
explains which functions always add in the same order.
