---
title: Search And Check Files
weight: 3
---

When you have many files to read, each worker can read a different file
at the same time. In this tutorial you make three log files, count their
lines, find the errors in them, and check which file has changed.

Save all the programs in one folder and run them in order. The first
program makes the files, and the others read them.

## Make the files

This program makes a folder named `logs` and writes three files into it.
Each file has 1,000 lines, and every 250th line is an error message.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/make_files.rs"}
use std::fs;

fn main() -> std::io::Result<()> {
    fs::create_dir_all("logs")?;
    for name in ["app", "jobs", "web"] {
        let mut text = String::new();
        for i in 1..=1000 {
            let state = if i % 250 == 0 { "ERROR disk full" } else { "ok" };
            text.push_str(&format!("{name} {i}: {state}\n"));
        }
        fs::write(format!("logs/{name}.log"), text)?;
    }
    println!("3 files of 1000 lines in logs");
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="make_files.py"}
import os

os.makedirs("logs", exist_ok=True)
for name in ("app", "jobs", "web"):
    lines = (
        f"{name} {i}: {'ok' if i % 250 else 'ERROR disk full'}\n"
        for i in range(1, 1001)
    )
    with open(f"logs/{name}.log", "w", newline="\n") as file:
        file.writelines(lines)
print("3 files of 1000 lines in logs")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="make_files.ps1"}
$folder = New-Item -ItemType Directory -Path logs -Force
foreach ($name in 'app', 'jobs', 'web') {
    $lines = foreach ($i in 1..1000) {
        $state = if ($i % 250 -eq 0) { 'ERROR disk full' } else { 'ok' }
        "$name ${i}: $state"
    }
    $file = Join-Path $folder.FullName "$name.log"
    [IO.File]::WriteAllText($file, ($lines -join "`n") + "`n")
}
'3 files of 1000 lines in logs'
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
3 files of 1000 lines in logs
```

## Count the lines

You give one call the paths of all the files. It returns one row for each
file, with the number of lines and the number of bytes.

In Rust, `kernels::file_line` returns a job, and `run_job` runs it on the
workers, as in [Process An Array](Process-An-Array.md#make-a-histogram).

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/count_lines.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let files = ["app", "jobs", "web"].map(|name| format!("logs/{name}.log"));
    let plan = JobPlan::new(0, files.len() as u32);
    for row in run_job(&plan, files.len(), kernels::file_line(&files))? {
        let row = row?;
        println!("{}: {} lines, {} bytes", row.path, row.lines, row.bytes);
    }
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="count_lines.py"}
from flynnel import kernels

files = [f"logs/{name}.log" for name in ("app", "jobs", "web")]
for row in kernels.file_line(files).rows:
    print(f"{row.path}: {row.lines} lines, {row.bytes} bytes")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="count_lines.ps1"}
Import-Module Flynnel

$files = (Get-ChildItem logs -Filter *.log).FullName
foreach ($row in Measure-FlynnelFileLine -Path $files) {
    "logs/$(Split-Path $row.Path -Leaf): $($row.Lines) lines, $($row.Bytes) bytes"
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
logs/app.log: 1000 lines, 11945 bytes
logs/jobs.log: 1000 lines, 12945 bytes
logs/web.log: 1000 lines, 11945 bytes
```

The rows are in the same order as the paths. In PowerShell,
`Get-ChildItem` gives the full path of each file in the property
`FullName`. You can also give a path that starts from the current folder,
such as `logs/app.log`.

## Find the errors

A search returns one row for each line that contains the text you are
looking for. Each row has the path of the file, the line number and the
line.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/find_errors.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let files = ["app", "jobs", "web"].map(|name| format!("logs/{name}.log"));
    let plan = JobPlan::new(0, files.len() as u32);
    let mut found = Vec::new();
    // The result has one entry for each file: the matching lines, or the
    // reason why the file could not be read.
    for matches in run_job(&plan, files.len(), kernels::search_file("ERROR", &files, false)?)? {
        found.extend(matches?);
    }
    println!("{} matching lines", found.len());
    let first = &found[0];
    println!("{} line {}: {}", first.path, first.line_number, first.line);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="find_errors.py"}
from flynnel import kernels

files = [f"logs/{name}.log" for name in ("app", "jobs", "web")]
found = kernels.search_file("ERROR", files).rows
print(len(found), "matching lines")
first = found[0]
print(f"{first.path} line {first.line_number}: {first.line}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="find_errors.ps1"}
Import-Module Flynnel

$files = (Get-ChildItem logs -Filter *.log).FullName
$found = Search-FlynnelFile -Pattern 'ERROR' -Path $files
"$($found.Count) matching lines"
$first = $found[0]
"logs/$(Split-Path $first.Path -Leaf) line $($first.LineNumber): $($first.Line)"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
12 matching lines
logs/app.log line 250: app 250: ERROR disk full
```

The search looks for plain text, not for a regular expression. To ignore
the difference between capital and small letters, pass `true` as the last
argument in Rust, `ignore_case=True` in Python or `-IgnoreCase` in
PowerShell. This works for the letters A to Z only.

## Check which file has changed

A hash is a short code calculated from the bytes of a file. If the file
changes, its hash changes too. You can save the hash of a file, calculate
it again later, and compare the two.

This program saves the hashes of the three files, adds a line to one of
the files, and then checks all three files against the saved hashes.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/check_files.rs"}
use std::fs::OpenOptions;
use std::io::Write;

use flynnel::kernels;
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files = ["app", "jobs", "web"].map(|name| format!("logs/{name}.log"));
    let plan = JobPlan::new(0, files.len() as u32);
    let mut saved = Vec::new();
    for row in run_job(&plan, files.len(), kernels::file_hash(&files))? {
        saved.push(row?.hash);
    }

    OpenOptions::new().append(true).open("logs/web.log")?.write_all(b"web 1001: ok\n")?;

    for row in run_job(&plan, files.len(), kernels::file_hash_check(&files, &saved)?)? {
        let state = if row.check.is_match { "not changed" } else { "changed" };
        println!("{}: {state}", row.check.path);
    }
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="check_files.py"}
from flynnel import kernels

files = [f"logs/{name}.log" for name in ("app", "jobs", "web")]
saved = [row.hash for row in kernels.file_hash(files).rows]

with open("logs/web.log", "a", newline="\n") as file:
    file.write("web 1001: ok\n")

for row in kernels.file_hash_check(files, saved).rows:
    print(f"{row.path}: {'not changed' if row.is_match else 'changed'}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="check_files.ps1"}
Import-Module Flynnel

$files = (Get-ChildItem logs -Filter *.log).FullName
$saved = (Measure-FlynnelFileHash -Path $files).Hash

[IO.File]::AppendAllText($files[2], "web 1001: ok`n")

foreach ($row in Test-FlynnelFileHash -Path $files -Manifest $saved) {
    $state = if ($row.IsMatch) { 'not changed' } else { 'changed' }
    "logs/$(Split-Path $row.Path -Leaf): $state"
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
logs/app.log: not changed
logs/jobs.log: not changed
logs/web.log: changed
```

Flynnel uses the BLAKE3 hash function and writes the hash as hexadecimal
digits. Other BLAKE3 tools give the same hash for the same file.

## When a file cannot be read

If one file cannot be read, Flynnel still reads the others. You get a row
for each file that was read, and an error for each file that was not.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/missing_file.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let files = ["app", "missing", "web"].map(|name| format!("logs/{name}.log"));
    let plan = JobPlan::new(0, files.len() as u32);
    let rows = run_job(&plan, files.len(), kernels::file_line(&files))?;
    for (file, row) in files.iter().zip(rows) {
        match row {
            Ok(row) => println!("{file}: {} lines", row.lines),
            // The error message has the path and the reason from the system.
            Err(_error) => println!("{file}: could not be read"),
        }
    }
    Ok(())
}
```

```text {filename="Output"}
logs/app.log: 1000 lines
logs/missing.log: could not be read
logs/web.log: 1001 lines
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="missing_file.py"}
from flynnel import kernels

files = [f"logs/{name}.log" for name in ("app", "missing", "web")]
result = kernels.file_line(files)
for row in result.rows:
    print(f"{row.path}: {row.lines} lines")
# The error message has the path and the reason from the system.
for error in result.refusals:
    print(f"{error.path}: could not be read")
```

```text {filename="Output"}
logs/app.log: 1000 lines
logs/web.log: 1001 lines
logs/missing.log: could not be read
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="missing_file.ps1"}
Import-Module Flynnel

$files = foreach ($name in 'app', 'missing', 'web') { "logs/$name.log" }
$rows = Measure-FlynnelFileLine -Path $files -ErrorAction SilentlyContinue -ErrorVariable failed -WarningAction SilentlyContinue
foreach ($row in $rows) { "logs/$(Split-Path $row.Path -Leaf): $($row.Lines) lines" }
# Each error message has the path and the reason from the system.
"files that could not be read: $($failed.Count)"
```

```text {filename="Output"}
logs/app.log: 1000 lines
logs/web.log: 1001 lines
files that could not be read: 1
```
{{< /tab >}}

{{< /tabs >}}

In PowerShell, each file that could not be read gives one error, and a
warning at the end gives the number of these files. This program hides
both with `SilentlyContinue`. Without these settings, PowerShell shows
the errors and the warning in the console.

A hash check returns a row for every file, also for a file that could not
be read. That file is reported as changed, so you will see it in the
results.

## How the work is split

One worker reads a whole file. This works best when you have many files
of about the same size. If one file is much larger than the others, one
worker is still reading it after the other workers have finished.

Hashing is the exception. Several workers hash different parts of a long
file at the same time, and the result is the same hash. A file is long
when it has more than 8 MiB, or more than 1 MiB when it is the only file
in the call.

While a worker waits for a slow disk, it cannot do other work.
[How To Read Files On Separate Threads](How-To-Read-Files-On-Separate-Threads.md)
shows how to keep the workers free.

## Where to go next

- [Work With Text](Work-With-Text.md): the next tutorial, for text that
  is already in memory.
- [How To Handle Errors](How-To-Handle-Errors.md): the errors you can get
  in each language, and what to do with them.
