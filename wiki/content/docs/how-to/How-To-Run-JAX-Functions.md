---
title: How To Run JAX Functions
weight: 18
---

JAX is a Python package for calculations with large arrays. It runs them
on a TPU, a graphics card or the processor. A TPU is a processor that
Google builds for this kind of calculation.

With Flynnel, a Rust or PowerShell program can use JAX. The program sends
numbers and arrays to a function that is written in Python. It receives
the arrays that the function returns.

A Python program can usually import JAX, and then it does not need
Flynnel for this. The Python example on this page is for a program whose
own Python cannot import JAX, or that keeps JAX in another process.

## Install JAX

```sh
python -m pip install jax
```

Flynnel starts a Python process for JAX. It tries the command `python3`
first and then `python`, and uses the first one that can import JAX. If
JAX is in a virtual environment, activate the environment before you
start your program.

## Call a function

These programs calculate the distance between every two points of a list.
The Python function is a text in the program. Its first parameter is
always a whole number, `count`. Here it is the number of points. The
numbers and arrays that you send are the parameters after it.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/distances.rs"}
use flynnel::DispatchBackend;
use flynnel::backend::tpu_jax::{JaxArray, TpuJaxBackend};

/// The function. The names `jax` and `jnp` are ready to use in it.
const DISTANCES: &str = "
def distances(count, numbers):
    points = numbers.reshape(count, 2)
    difference = points[:, None, :] - points[None, :, :]
    return jnp.sqrt((difference ** 2).sum(axis=-1))
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let jax = match TpuJaxBackend::new() {
        Ok(jax) => jax,
        Err(error) => {
            println!("no Python with JAX: {error}");
            return Ok(());
        }
    };
    println!("devices: {}", jax.devices().join(", "));
    let distances = jax.register_kernel("distances", DISTANCES.as_bytes())?;

    // The points (0, 0), (3, 4) and (6, 8).
    let points = JaxArray::from_slice(&[0.0_f32, 0.0, 3.0, 4.0, 6.0, 8.0]);
    let results = jax.call(distances, 3, &[points])?;

    // One row for each point, with its distance to each of the points.
    for row in results[0].to_vec::<f32>()?.chunks(3) {
        println!("{} {} {}", row[0], row[1], row[2]);
    }
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="distances.py"}
from array import array

from flynnel import BackendError
from flynnel.backend.tpu_jax import TpuJaxBackend

# The function. The names jax and jnp are ready to use in it.
DISTANCES = """
def distances(count, numbers):
    points = numbers.reshape(count, 2)
    difference = points[:, None, :] - points[None, :, :]
    return jnp.sqrt((difference ** 2).sum(axis=-1))
"""

try:
    jax = TpuJaxBackend()
except BackendError as error:
    print(error)
    raise SystemExit
print("devices:", ", ".join(jax.devices()))
distances = jax.register_kernel("distances", DISTANCES)

# The points (0, 0), (3, 4) and (6, 8).
points = array("f", [0, 0, 3, 4, 6, 8])
[table] = jax.call(distances, 3, points)

# One row for each point, with its distance to each of the points.
for row in table.tolist():
    print(*(f"{distance:g}" for distance in row))
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="distances.ps1"}
Import-Module Flynnel

# The function. The names jax and jnp are ready to use in it.
$source = @'
def distances(count, numbers):
    points = numbers.reshape(count, 2)
    difference = points[:, None, :] - points[None, :, :]
    return jnp.sqrt((difference ** 2).sum(axis=-1))
'@

try {
    $jax = New-FlynnelJaxBackend
} catch {
    "$_"
    return
}
"devices: $($jax.Devices -join ', ')"
$distances = New-FlynnelJaxKernel $jax -Name distances -Source $source

# The points (0, 0), (3, 4) and (6, 8).
[float[]] $points = 0, 0, 3, 4, 6, 8
$table = Invoke-FlynnelJaxKernel $distances -Count 3 -Arguments (, $points)

# One row for each point, with its distance to each of the points.
foreach ($row in 0..2) {
    "$($table[$row, 0]) $($table[$row, 1]) $($table[$row, 2])"
}
```
{{< /tab >}}

{{< /tabs >}}

With JAX installed, each program prints the devices that JAX found, and
then the distances. On a computer without a TPU and without a graphics
card that JAX can use, the output is:

```text
devices: cpu:0
0 5 10
5 0 5
10 5 0
```

- A function can return one array, or several in a tuple. Rust and Python
  give you a list of them. PowerShell writes them one after the other.
- In Rust, `to_vec` returns the numbers of a table, one row after the
  other. In Python, a table is a `memoryview`. `tolist()` returns its
  rows, and `numpy.asarray` makes a NumPy array from it without a copy.
  In PowerShell, `$table[1, 2]` is the third number of the second row.
- In PowerShell, the comma in `(, $points)` makes the array one argument.
  Without it, each number would be an argument.
- JAX compiles the function at the first call. It compiles the function
  again for each new `count` and for arrays of a new shape or type, so
  these calls take longer.
- Each call copies the arrays to the Python process, and the results
  back.

This table shows the times of the call for more points. JAX ran on an AMD
Ryzen 9 7900X, without a graphics card:

| Points | Size of the result | First call | Later calls |
|---|---|---|---|
| 3 | 36 bytes | 0.26 ms | 0.13 ms |
| 100 | 40 kB | 55 ms | 0.32 ms |
| 1,000 | 4 MB | 21 ms | 5.0 ms |
| 3,000 | 36 MB | 43 ms | 30 ms |

The program had called the function once with three points before, so only
the other sizes had to be compiled.

## Use 64-bit numbers

JAX uses 32-bit numbers unless you change its setting. If you send an
array of 64-bit numbers, the call gives you an error. You can do one of
these:

- Send 32-bit numbers. This is `f32` or `i32` in Rust, `array("f")` or a
  NumPy array of `float32` in Python, and `[float[]]` or `[int[]]` in
  PowerShell.
- Allow 64-bit numbers. Put this line at the start of the source of the
  first function that you register:

```text
jax.config.update("jax_enable_x64", True)
```

## See also

- [CUDA, TPU And WebAssembly Backends](Device-Backends-Reference.md#tpujaxbackend)
  lists every function, and the types of the arrays.
- [How To Calculate With Matrices](How-To-Calculate-With-Matrices.md)
  uses the operations for matrices that Flynnel itself has.
