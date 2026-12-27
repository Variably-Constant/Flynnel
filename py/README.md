# Flynnel for Python

Flynnel runs operations on arrays, text and files on all the processors of your computer. You call one function. Flynnel divides the work into parts, runs the parts at the same time, and returns the result.

## Install

```sh
pip install flynnel
```

Flynnel needs Python 3.11 or later. There are wheels for Windows x64 and for Linux x64 with glibc 2.28 or later. On other systems, `pip` builds the package from its source, which needs Rust 1.98 or later.

## Example

This program calculates the base-2 logarithm of a million numbers:

```python
from array import array
from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
logarithms = kernels.map(numbers, kernels.MapOp.Log2)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```

```text
the logarithm of 1024 is 10
```

On an AMD Ryzen 9 7900X with 24 logical processors, this takes 1.6 ms. A Python loop takes 68 ms.

## What it can do

- [Arrays](https://wiki.variablyconstant.com/flynnel/tutorial/Process-An-Array/): calculate with every number, combine two arrays, add up, count and sort. NumPy arrays of 64-bit numbers are read where they are.
- [Files](https://wiki.variablyconstant.com/flynnel/tutorial/Search-And-Check-Files/): count lines, find text and calculate hashes in many files at the same time.
- [Text](https://wiki.variablyconstant.com/flynnel/tutorial/Work-With-Text/): count, find, split and replace.
- [WebAssembly functions](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-WebAssembly-Functions/): run your own calculation on all processors.
- [JAX functions](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-JAX-Functions/): send them arrays from another process and receive their results.

## Documentation

- [Getting Started](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) explains the example above.
- [How To Choose A Function](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Choose-A-Function/) lists the functions for each task.
- [Python Package Reference](https://wiki.variablyconstant.com/flynnel/reference/Python-Package-Reference/) lists every name of the package.
- [Changelog](https://github.com/Variably-Constant/Flynnel/blob/main/CHANGELOG.md)

Flynnel is also a [Rust crate](https://crates.io/crates/flynnel) and a [PowerShell module](https://www.powershellgallery.com/packages/Flynnel). Its license is MIT.
