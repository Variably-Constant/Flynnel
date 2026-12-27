---
title: How To Read Files On Separate Threads
weight: 8
---

A worker that waits for a slow disk or for the network cannot calculate
during that time. This guide shows how to let other threads do the
waiting, so that the workers stay free for calculations. Flynnel calls
such a group of threads an I/O pool. I/O stands for input and output.

## Make an I/O pool in Rust

`IoPool::new(4)` starts four threads. `submit` gives a closure to the
pool and returns at once. The first free thread runs the closure.

This program makes eight files, reads them on four threads, and counts
the words of each file on the workers as soon as the file has been read.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/read_beside.rs"}
use std::fs;
use std::sync::mpsc;

use flynnel::JobPlan;
use flynnel::sched::io_pool::IoPool;
use flynnel::sched::par_iter::reduce_chunks;

fn main() -> std::io::Result<()> {
    fs::create_dir_all("parts")?;
    for i in 0..8 {
        fs::write(format!("parts/{i}.txt"), "one line of text\n".repeat(100_000))?;
    }

    // These threads read the files.
    let readers = IoPool::new(4);
    let (sender, receiver) = mpsc::channel();
    for i in 0..8 {
        let sender = sender.clone();
        readers.submit(move || {
            let text = fs::read(format!("parts/{i}.txt"));
            sender.send(text).expect("the main thread receives every file");
        });
    }
    drop(sender);

    // The workers count the words of each file.
    let mut words = 0;
    for text in receiver {
        let text = text?;
        let plan = JobPlan::new(0, text.len() as u32);
        words += reduce_chunks(
            &plan,
            &text,
            || 0,
            |sum, chunk| sum + chunk.iter().filter(|c| c.is_ascii_whitespace()).count(),
            |a, b| a + b,
        );
    }
    println!("{words} words");
    Ok(())
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
3200000 words
```

The files can arrive in any order. If you need to know which file a text
comes from, send the name of the file together with the text.

The threads stop when the last copy of the pool is dropped.

## Use the I/O pool of the process

Flynnel can also make one I/O pool for the whole process, with one thread
for each physical core. Set the environment variable
`FLYNNEL_SCHED_SMT_AS_IO` to `on` before the first Flynnel call. The
functions that hash files can then read the files on this pool.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/shared_pool.rs"}
use std::sync::mpsc;

use flynnel::sched::io_pool::submit_io_or_inline;

fn main() {
    let (sender, receiver) = mpsc::channel();
    // Runs on the I/O pool if the process has one, and on this thread if not.
    submit_io_or_inline(move || {
        sender.send("the task ran").expect("the main thread receives the text");
    });
    println!("{}", receiver.recv().expect("the text"));
}
```

```text {filename="Output"}
the task ran
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="hash_on_io_pool.py"}
import os
from pathlib import Path

os.environ["FLYNNEL_SCHED_SMT_AS_IO"] = "on"

from flynnel import kernels

Path("notes.txt").write_text("hello", encoding="utf-8")
result = kernels.file_hash(["notes.txt"], use_io_pool=True)
print("read on:", result.route)
print("hash:", result.rows[0].hash[:16])
```

```text {filename="Output"}
read on: io_pool
hash: ea8f163db3868292
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="hash_on_io_pool.ps1" os="windows"}
$env:FLYNNEL_SCHED_SMT_AS_IO = 'on'
Import-Module Flynnel

$file = Join-Path $PWD 'notes.txt'
[IO.File]::WriteAllText($file, 'hello')
$row = Measure-FlynnelFileHash -Path $file -UseIoPool
"threads for reading: $((Get-FlynnelIoPool).WorkerCount -gt 0)"
"hash: $($row.Hash.Substring(0, 16))"
```

```text {filename="Output"}
threads for reading: True
hash: ea8f163db3868292
```
{{< /tab >}}

{{< /tabs >}}

On Linux, a PowerShell session does not pass variables that you set in
the session to Flynnel. Set the variable before you start PowerShell.

If the process has no I/O pool, the files are read on the workers. Python
then gives a `RuntimeWarning`, and PowerShell writes a warning. The hashes
are the same.

Do not give calculations to an I/O pool. Its threads use the same
processors as the workers, so both would become slower.
