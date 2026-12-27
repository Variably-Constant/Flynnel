---
title: How To Run WebAssembly Functions
weight: 17
---

A WebAssembly module is a file whose name ends in `.wasm`. The compilers
of Rust, C and many other languages can make one. With Flynnel, your
program calls the functions of the module and receives their results.

Use WebAssembly for these tasks:

- Run your own calculation on all processors from Python or PowerShell.
  The workers cannot run Python or PowerShell code, but they can run a
  WebAssembly function.
- Let other people write functions for your program. A WebAssembly
  function can use only the numbers that you give it and the memory of
  its own module. It cannot open files, use the network or read the
  memory of your program.

In Rust, the workers can run your closures directly.
[Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md) shows
this.

## Write a function

This function is written in Rust. It counts the steps from a number to 1.
In each step, an even number is halved, and an odd number `n` becomes
`3 * n + 1`.

```rust {filename="steps.rs" library="true"}
#[unsafe(no_mangle)]
pub extern "C" fn steps(mut n: u64) -> u32 {
    let mut steps = 0;
    while n > 1 {
        n = if n.is_multiple_of(2) { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    steps
}
```

`#[unsafe(no_mangle)]` and `extern "C"` make the function available under
the name `steps`. If you do not have Rust, install it with
[rustup](https://rustup.rs). These two commands then create the file
`steps.wasm`:

```sh
rustup target add wasm32-unknown-unknown
rustc --edition 2024 --crate-type cdylib --target wasm32-unknown-unknown -C opt-level=s -C strip=symbols steps.rs
```

## Call the function

Each program here calls the function once. Then it calls the function for
one million numbers on all workers. The bytes of `steps.wasm` are part of
the program, so that you can run it at once.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/call_steps.rs"}
use flynnel::backend::wasm::WasmBackend;
use flynnel::{DispatchBackend, JobPlan, KernelArg};

/// The bytes of `steps.wasm`. In your own program, read the file with
/// `std::fs::read("steps.wasm")`.
const STEPS: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60, 0x01, 0x7e, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00, 0x04, 0x05, 0x01, 0x70, 0x01, 0x01, 0x01, 0x05, 0x03, 0x01, 0x00, 0x10,
    0x06, 0x09, 0x01, 0x7f, 0x01, 0x41, 0x80, 0x80, 0xc0, 0x00, 0x0b, 0x07, 0x12, 0x02, 0x06, 0x6d,
    0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, 0x05, 0x73, 0x74, 0x65, 0x70, 0x73, 0x00, 0x00, 0x0a,
    0x3f, 0x01, 0x3d, 0x01, 0x01, 0x7f, 0x41, 0x00, 0x21, 0x01, 0x02, 0x40, 0x20, 0x00, 0x42, 0x02,
    0x54, 0x0d, 0x00, 0x41, 0x00, 0x21, 0x01, 0x03, 0x40, 0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01,
    0x20, 0x00, 0x42, 0x01, 0x88, 0x20, 0x00, 0x42, 0x03, 0x7e, 0x42, 0x01, 0x7c, 0x20, 0x00, 0x42,
    0x01, 0x83, 0x50, 0x1b, 0x22, 0x00, 0x42, 0x01, 0x56, 0x0d, 0x00, 0x0b, 0x0b, 0x20, 0x01, 0x0b,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wasm = WasmBackend::new()?;
    let steps = wasm.register_kernel("steps", STEPS)?;

    // Calls the function once.
    let count: u32 = wasm.call(steps, &[KernelArg::U64(27)])?;
    println!("27 takes {count} steps");

    // Calls it for the numbers from 0 to 999,999 on all workers.
    let plan = JobPlan::new(0, 1_000_000);
    let counts: Vec<u32> = wasm.call_many(&plan, steps, 1_000_000, |n| [KernelArg::U64(n as u64)])?;
    println!("837799 takes {} steps", counts[837_799]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="call_steps.py"}
import base64

from flynnel.backend.wasm import WasmBackend

# The bytes of steps.wasm. In your own program, read the file with
# pathlib.Path("steps.wasm").read_bytes().
STEPS = base64.b64decode(
    "AGFzbQEAAAABBgFgAX4BfwMCAQAEBQFwAQEBBQMBABAGCQF/AUGAgMAACwcSAgZtZW1vcnkCAAVz"
    "dGVwcwAACj8BPQEBf0EAIQECQCAAQgJUDQBBACEBA0AgAUEBaiEBIABCAYggAEIDfkIBfCAAQgGD"
    "UBsiAEIBVg0ACwsgAQs="
)

wasm = WasmBackend()
steps = wasm.register_kernel("steps", STEPS)

# Calls the function once.
print("27 takes", wasm.call(steps, 27), "steps")

# Calls it for the numbers from 0 to 999,999 on all workers.
counts = wasm.call_arrays(steps, range(1_000_000))
print("837799 takes", counts[837_799], "steps")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="call_steps.ps1"}
Import-Module Flynnel

# The bytes of steps.wasm. In your own script, use -Path steps.wasm
# instead of -Module.
[byte[]] $module = [Convert]::FromBase64String(
    'AGFzbQEAAAABBgFgAX4BfwMCAQAEBQFwAQEBBQMBABAGCQF/AUGAgMAACwcSAgZtZW1vcnkCAAVz' +
    'dGVwcwAACj8BPQEBf0EAIQECQCAAQgJUDQBBACEBA0AgAUEBaiEBIABCAYggAEIDfkIBfCAAQgGD' +
    'UBsiAEIBVg0ACwsgAQs=')

$wasm = New-FlynnelWasmBackend
$steps = New-FlynnelWasmKernel $wasm -Name steps -Module $module

# Calls the function once.
"27 takes $(Invoke-FlynnelWasmKernel $steps -Arguments 27) steps"

# Calls it for the numbers from 0 to 999,999 on all workers.
$counts = Invoke-FlynnelWasmKernel $steps -InputObject (0..999999)
"837799 takes $($counts[837799]) steps"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
27 takes 111 steps
837799 takes 524 steps
```

These are the functions and commands for each step:

| Step | Rust | Python | PowerShell |
|---|---|---|---|
| Load a function | `register_kernel` | `register_kernel` | `New-FlynnelWasmKernel` |
| Call it once | `call` | `call` | `Invoke-FlynnelWasmKernel -Arguments` |
| Call it for each number on all workers | `call_many` | `call_arrays` | `Invoke-FlynnelWasmKernel -InputObject` |

- The results have the same order as the numbers.
- A function can have several parameters. In Python, give `call_arrays` an
  array for each of them, or one number that is the same in every call.
  In PowerShell, `-InputObject $a, $b` gives an array for each of the
  first two parameters, and `-Arguments` gives the numbers for the others.
  In Rust, the closure returns all the arguments of one call.
- The workers use several copies of the module at the same time. The
  function must therefore not use what an earlier call left in the memory
  of the module.
- Python and PowerShell convert each number to the type of its parameter.
  A number that does not fit is refused, for example 2.5 for a whole
  number. In Rust, you choose the types, and a wrong type is an error.
- WebAssembly does not store whether a whole number is signed. If the
  function returns unsigned numbers that can be large, use
  `unsigned=True` in Python or `-Unsigned` in PowerShell.
- If the function divides by zero or uses memory that it does not have,
  the call gives you an error and your program continues.
- Flynnel has no time limit for a function. If the function never ends,
  the call never returns.

This table shows the time to calculate `steps` for the numbers from 0 to
999,999. The ordinary loops and `multiprocessing` used the same function,
written in the language itself. The computer had an AMD Ryzen 9 7900X with
24 logical processors and Windows 11.

| Way | Time |
|---|---|
| Rust, ordinary loop | 81 ms |
| Rust, `call_many` | 12 ms |
| Python, ordinary loop | 7,300 ms |
| Python, `multiprocessing` | 770 ms |
| Python, `call_arrays` | 12 ms |
| PowerShell, ordinary loop | 12,000 ms |
| PowerShell, `Invoke-FlynnelWasmKernel -InputObject` | 14 ms |

## Pass an array to a function

One call for each number is enough when the calculation needs only that
number. Some calculations need the whole array. For example, the balance
of an account after a payment depends on the balance before it.

A WebAssembly function can read an array only in the memory of its own
module. The module therefore needs a place for the array, and a function
that returns the position of this place:

```rust {filename="balances.rs" library="true"}
/// A place for 1,024 numbers in the memory of the module.
static mut NUMBERS: [f64; 1024] = [0.0; 1024];

/// Returns the position of this place.
#[unsafe(no_mangle)]
pub extern "C" fn position() -> *mut f64 {
    (&raw mut NUMBERS).cast()
}

/// Replaces each of the first `count` numbers, which are payments, with the
/// balance after it. `interest` is the interest between two payments.
#[unsafe(no_mangle)]
pub extern "C" fn balances(count: usize, interest: f64) {
    let numbers = unsafe { std::slice::from_raw_parts_mut(position(), 1024) };
    let mut balance = 0.0;
    for number in numbers.iter_mut().take(count) {
        balance = balance * (1.0 + interest) + *number;
        *number = balance;
    }
}
```

Compile it like `steps.rs`. The next programs calculate the balances
after three payments of 100, with 2 percent interest between two
payments. They do these steps:

1. Make a copy of the module, which has a memory of its own.
2. Write the payments into this memory.
3. Call the function.
4. Read the balances from the same place.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/call_balances.rs"}
use flynnel::backend::wasm::WasmBackend;
use flynnel::{DispatchBackend, KernelArg};

/// The bytes of `balances.wasm`.
const BALANCES: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60, 0x02, 0x7f, 0x7c, 0x00,
    0x60, 0x00, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x01, 0x04, 0x05, 0x01, 0x70, 0x01, 0x01, 0x01,
    0x05, 0x03, 0x01, 0x00, 0x11, 0x06, 0x09, 0x01, 0x7f, 0x01, 0x41, 0x80, 0x80, 0xc0, 0x00, 0x0b,
    0x07, 0x20, 0x03, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, 0x08, 0x62, 0x61, 0x6c,
    0x61, 0x6e, 0x63, 0x65, 0x73, 0x00, 0x00, 0x08, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e,
    0x00, 0x01, 0x0a, 0x75, 0x02, 0x6a, 0x02, 0x01, 0x7c, 0x02, 0x7f, 0x02, 0x40, 0x20, 0x00, 0x45,
    0x0d, 0x00, 0x20, 0x00, 0x41, 0x7f, 0x6a, 0x21, 0x00, 0x20, 0x01, 0x44, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xf0, 0x3f, 0xa0, 0x21, 0x02, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x21, 0x01, 0x41, 0x88, 0x40, 0x21, 0x03, 0x03, 0x40, 0x20, 0x03, 0x22, 0x04, 0x41, 0xf8, 0xbf,
    0xc0, 0x80, 0x00, 0x6a, 0x22, 0x03, 0x20, 0x02, 0x20, 0x01, 0xa2, 0x20, 0x03, 0x2b, 0x03, 0x00,
    0xa0, 0x22, 0x01, 0x39, 0x03, 0x00, 0x20, 0x00, 0x45, 0x0d, 0x01, 0x20, 0x04, 0x41, 0x08, 0x6a,
    0x21, 0x03, 0x20, 0x00, 0x41, 0x7f, 0x6a, 0x21, 0x00, 0x20, 0x04, 0x0d, 0x00, 0x0b, 0x0b, 0x0b,
    0x08, 0x00, 0x41, 0x80, 0x80, 0xc0, 0x80, 0x00, 0x0b,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wasm = WasmBackend::new()?;
    let balances = wasm.register_kernel("balances", BALANCES)?;
    let mut copy = wasm.instance(balances)?;

    let mut numbers = [100.0, 100.0, 100.0];
    let position: usize = copy.call("position", &[])?;
    copy.write(position, &numbers)?;
    copy.call::<()>("balances", &[KernelArg::U32(3), KernelArg::F64(0.02)])?;
    copy.read(position, &mut numbers)?;
    println!("{:.2} {:.2} {:.2}", numbers[0], numbers[1], numbers[2]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="call_balances.py"}
import base64
from array import array

from flynnel.backend.wasm import WasmBackend

# The bytes of balances.wasm.
BALANCES = base64.b64decode(
    "AGFzbQEAAAABCgJgAn98AGAAAX8DAwIAAQQFAXABAQEFAwEAEQYJAX8BQYCAwAALByADBm1lbW9y"
    "eQIACGJhbGFuY2VzAAAIcG9zaXRpb24AAQp1AmoCAXwCfwJAIABFDQAgAEF/aiEAIAFEAAAAAAAA"
    "8D+gIQJEAAAAAAAAAAAhAUGIQCEDA0AgAyIEQfi/wIAAaiIDIAIgAaIgAysDAKAiATkDACAARQ0B"
    "IARBCGohAyAAQX9qIQAgBA0ACwsLCABBgIDAgAAL"
)

wasm = WasmBackend()
copy = wasm.instance(wasm.register_kernel("balances", BALANCES))

numbers = array("d", [100, 100, 100])
position = copy.call("position")
copy.write(position, numbers)
copy.call("balances", 3, 0.02)
copy.read(position, numbers)
print(*(f"{number:.2f}" for number in numbers))
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="call_balances.ps1"}
Import-Module Flynnel

# The bytes of balances.wasm.
[byte[]] $module = [Convert]::FromBase64String(
    'AGFzbQEAAAABCgJgAn98AGAAAX8DAwIAAQQFAXABAQEFAwEAEQYJAX8BQYCAwAALByADBm1lbW9y' +
    'eQIACGJhbGFuY2VzAAAIcG9zaXRpb24AAQp1AmoCAXwCfwJAIABFDQAgAEF/aiEAIAFEAAAAAAAA' +
    '8D+gIQJEAAAAAAAAAAAhAUGIQCEDA0AgAyIEQfi/wIAAaiIDIAIgAaIgAysDAKAiATkDACAARQ0B' +
    'IARBCGohAyAAQX9qIQAgBA0ACwsLCABBgIDAgAAL')

$kernel = New-FlynnelWasmBackend | New-FlynnelWasmKernel -Name balances -Module $module
$copy = New-FlynnelWasmInstance $kernel

[double[]] $payments = 100, 100, 100
$position = Invoke-FlynnelWasmInstance $copy -Name position
Write-FlynnelWasmInstance $copy $payments -Offset $position
Invoke-FlynnelWasmInstance $copy -Name balances -Arguments 3, 0.02
# Three numbers of the type [double] have 24 bytes.
$balances = Read-FlynnelWasmInstance $copy -As Double -Offset $position -Length 24
"$($balances | ForEach-Object { '{0:F2}' -f $_ })"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
100.00 202.00 306.04
```

- The numbers keep their type when they are written and read. The function
  must use the same type. In this example it is a floating-point number of
  64 bits, which is `f64` in Rust, `array("d")` in Python and `[double[]]`
  in PowerShell.
- Flynnel gives you an error if the array goes past the end of the
  memory. It does not know how large the place in the module is. This one
  has room for 1,024 numbers.
- Only one thread at a time can use a copy. Threads that work at the same
  time need a copy each.

## See also

- [CUDA, TPU And WebAssembly Backends](Device-Backends-Reference.md#wasmbackend)
  lists every function and the types of arguments and results.
- [How To Choose A Function](How-To-Choose-A-Function.md) lists the
  built-in operations, which need no code of your own.
