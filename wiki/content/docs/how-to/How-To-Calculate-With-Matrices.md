---
title: How To Calculate With Matrices
weight: 23
---

Flynnel can calculate with many small matrices in one call. It can
multiply matrices, solve systems of equations, and find eigenvalues. The
same functions exist for the processor and for an NVIDIA graphics card,
and one function uses both together.

All numbers are 64-bit floating-point numbers (`f64` in Rust, `[double]`
in PowerShell).

## How to write the matrices

Put all matrices of a call one after the other in one array. Write each
matrix row by row. These two matrices with 2 rows and 2 columns

```text
1 2      2 0
3 4      0 2
```

become this array:

```text
1, 2, 3, 4, 2, 0, 0, 2
```

All matrices of one call have the same size. The number of matrices is
called the batch.

## Multiply matrices

This program multiplies two pairs of matrices on the processor.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/multiply.rs"}
use flynnel::gpu_peer::linalg::cpu;

fn main() {
    // Two matrices of 2 x 2 numbers in each array.
    let a = [1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0];
    let b = [5.0, 6.0, 7.0, 8.0, 1.0, 1.0, 1.0, 1.0];

    // The batch, the rows of a, the columns of b, and the columns of a.
    let c = cpu::gemm_batched(&a, &b, 2, 2, 2, 2);
    println!("first result:  {:?}", &c[..4]);
    println!("second result: {:?}", &c[4..]);
}
```

```text {filename="Output"}
first result:  [19.0, 22.0, 43.0, 50.0]
second result: [2.0, 2.0, 2.0, 2.0]
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="multiply.ps1"}
Import-Module Flynnel

# Two matrices of 2 x 2 numbers in each array.
[double[]] $a = 1, 2, 3, 4, 2, 0, 0, 2
[double[]] $b = 5, 6, 7, 8, 1, 1, 1, 1

# M is the rows of a, N the columns of b, and K the columns of a.
$c = (Invoke-FlynnelGpuGemm $a $b -Batch 2 -M 2 -N 2 -K 2 -OnCpu).Values
"first result:  $($c[0..3])"
"second result: $($c[4..7])"
```

```text {filename="Output"}
first result:  19 22 43 50
second result: 2 2 2 2
```
{{< /tab >}}

{{< /tabs >}}

The matrices do not have to be square. The number of columns of the
first matrix must be the same as the number of rows of the second
matrix.

## Solve a system of equations

This program finds the two numbers x and y for which `2x + y = 5` and
`x + 3y = 10`. The first call splits the matrix into factors. The second
call uses the factors to solve the equations.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/solve.rs"}
use flynnel::gpu_peer::linalg::cpu;

fn main() {
    let matrix = [2.0, 1.0, 1.0, 3.0];
    let right_side = [5.0, 10.0];

    // One matrix of 2 x 2 numbers.
    let (factors, row_swaps, singular) = cpu::getrf_batched(&matrix, 1, 2);
    if singular[0] != 0 {
        println!("the equations have no single solution");
        return;
    }
    // The last number is how many right sides there are for each matrix.
    let solution = cpu::getrs_batched(&factors, &row_swaps, &right_side, 1, 2, 1);
    println!("x = {}, y = {}", solution[0], solution[1]);
}
```

```text {filename="Output"}
x = 1, y = 3
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="solve.ps1"}
Import-Module Flynnel

[double[]] $matrix = 2, 1, 1, 3
[double[]] $rightSide = 5, 10

# One matrix of 2 x 2 numbers.
$factors = Invoke-FlynnelGpuLu $matrix -Batch 1 -N 2 -OnCpu
if ($factors.Info[0] -ne 0) {
    'the equations have no single solution'
    return
}
# Rhs is how many right sides there are for each matrix.
$solution = Invoke-FlynnelGpuSolve $factors $rightSide -Rhs 1 -OnCpu
"x = $($solution[0]), y = $($solution[1])"
```

```text {filename="Output"}
x = 1, y = 3
```
{{< /tab >}}

{{< /tabs >}}

You can use the same factors again for other right sides. This saves
time, because the first call does most of the work.

## Find eigenvalues

The matrices must be symmetric: the number in row 1 and column 2 is the
same as the number in row 2 and column 1, and so on. A matrix can have
at most 64 rows.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/eigenvalues.rs"}
use flynnel::gpu_peer::linalg::cpu;

fn main() {
    let matrix = [2.0, 1.0, 1.0, 2.0];

    // One matrix of 2 x 2 numbers, at most 30 rounds, without eigenvectors.
    let (mut values, _) = cpu::syev_jacobi_batched(&matrix, 1, 2, 30, false);
    values.sort_by(f64::total_cmp);
    println!("the eigenvalues are {:.3} and {:.3}", values[0], values[1]);
}
```

```text {filename="Output"}
the eigenvalues are 1.000 and 3.000
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="eigenvalues.ps1"}
Import-Module Flynnel

[double[]] $matrix = 2, 1, 1, 2

# One matrix of 2 x 2 numbers. Sorted puts the smallest eigenvalue first.
$result = Invoke-FlynnelGpuEigen $matrix -Batch 1 -N 2 -Sorted -OnCpu
'the eigenvalues are {0:F3} and {1:F3}' -f $result.Values[0], $result.Values[1]
```

```text {filename="Output"}
the eigenvalues are 1.000 and 3.000
```
{{< /tab >}}

{{< /tabs >}}

To get the eigenvectors too, set the last argument to `true` in Rust, or
add `-Vectors` in PowerShell.

## Use a graphics card

With many matrices, a graphics card can be faster than the processor.
This program multiplies 10,000 pairs of matrices of 16 x 16 numbers on
the card, and then with the card and the workers together. The results
are the same as those of the processor.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/multiply_on_card.rs"}
use flynnel::JobPlan;
use flynnel::gpu_peer::linalg::{LinalgKernels, cpu, gemm_batched, gemm_tandem_batched};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Prepares the card, with 256 MiB of its memory for the matrices.
    let config = GpuPeerConfig {
        vram_blocks: 4096,
        ..GpuPeerConfig::default()
    };
    let mut card = match GpuPeer::init(config) {
        Ok(card) => card,
        Err(error) => {
            println!("no NVIDIA graphics card: {error}");
            return Ok(());
        }
    };
    let programs = LinalgKernels::load(&card)?;

    let a: Vec<f64> = (0..2_560_000).map(|i| f64::from(i % 7)).collect();
    let b: Vec<f64> = (0..2_560_000).map(|i| f64::from(i % 5)).collect();
    let expected = cpu::gemm_batched(&a, &b, 10_000, 16, 16, 16);

    // The card alone.
    let on_card = gemm_batched(&mut card, &programs, &a, &b, 10_000, 16, 16, 16)?;
    println!("the card gives the same result: {}", on_card == expected);

    // The card and the workers together. Flynnel measures how to share the work.
    let plan = JobPlan::new(0, 10_000);
    let (together, _shares) =
        gemm_tandem_batched(&mut card, &programs, &plan, &a, &b, 10_000, 16, 16, 16)?;
    println!("both together give the same result: {}", together == expected);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="multiply_on_card.ps1"}
Import-Module Flynnel

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'no NVIDIA graphics card'
    return
}
# Prepares the card, with 256 MiB of its memory for the matrices.
$null = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -VramBlocks 4096)
try {
    # 10,000 matrices of 16 x 16 numbers in each array.
    $a = [double[]]::new(2560000)
    $b = [double[]]::new(2560000)
    for ($i = 0; $i -lt 2560000; $i++) { $a[$i] = $i % 7; $b[$i] = $i % 5 }
    $size = @{ Batch = 10000; M = 16; N = 16; K = 16 }
    $expected = (Invoke-FlynnelGpuGemm $a $b @size -OnCpu).Values

    # The card alone.
    $onCard = (Invoke-FlynnelGpuGemm $a $b @size).Values
    "the card gives the same result: $([Linq.Enumerable]::SequenceEqual($onCard, $expected))"

    # The card and the workers together. Flynnel measures how to share the work.
    $together = (Invoke-FlynnelGpuGemm $a $b @size -Method Tandem).Values
    "both together give the same result: $([Linq.Enumerable]::SequenceEqual($together, $expected))"
} finally {
    $null = Remove-FlynnelGpuPeer
}
```
{{< /tab >}}

{{< /tabs >}}

The other functions exist for the card too. In Rust, they have the same
names without `cpu::`. In PowerShell, leave out `-OnCpu`.

If the card has too little memory for the matrices, the call returns an
error. The setting is a number of blocks, and each block has 65,536
bytes. A call needs memory for its matrices and for the results.

## Which one is fastest

This depends on the number and the size of the matrices. These times
include the copies to the card and back. The computer had an AMD Ryzen 9
7900X, an NVIDIA RTX 5070 and Windows 11.

| Products | One processor thread | Card | Card and workers |
|---|---|---|---|
| 100 of 4 × 4 | 0.013 ms | 0.23 ms | 0.20 ms |
| 10,000 of 4 × 4 | 1.2 ms | 1.6 ms | 0.50 ms |
| 100 of 16 × 16 | 0.68 ms | 0.58 ms | 0.44 ms |
| 10,000 of 16 × 16 | 62 ms | 18 ms | 5.9 ms |
| 1,000 of 64 × 64 | 370 ms | 28 ms | 23 ms |

This table is for systems of linear equations:

| Systems of equations | One processor thread | Card |
|---|---|---|
| 100 with 8 unknowns | 0.04 ms | 0.54 ms |
| 10,000 with 8 unknowns | 4.7 ms | 6.1 ms |
| 1,000 with 64 unknowns | 120 ms | 24 ms |

## Related pages

- [GPU Peer Reference](GPU-Peer-Reference.md) describes every matrix
  function, and also the singular value decomposition and `einsum`.
- [How To Run Many Small Jobs On An NVIDIA GPU](How-To-Run-Many-Small-Jobs-On-An-NVIDIA-GPU.md)
  shows how to run your own calculation on the card.
