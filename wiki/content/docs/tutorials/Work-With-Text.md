---
title: Work With Text
weight: 4
---

In this tutorial you work with one large string that is already in
memory, such as a log you have read or a page you have downloaded. You
count its lines and words, find text in it, split it and change it. Each
step is one call to Flynnel.

Every program makes the same text. It has 100,000 lines such as
`order 1 shipped`. Every 20,000th line ends with `delayed` instead.

## Count lines, words and matches

One call counts the lines, the words, and how many times a piece of text
occurs.

In Rust, `kernels::text_count` returns a job, and `run_job` runs it on the
workers, as in [Process An Array](Process-An-Array.md#make-a-histogram).
The number you pass to `run_job` is the length of the text in bytes.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/count.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

/// 100,000 lines, one for each order.
fn orders() -> String {
    let state = |i: u32| if i.is_multiple_of(20_000) { "delayed" } else { "shipped" };
    (1..=100_000).map(|i| format!("order {i} {}\n", state(i))).collect()
}

fn main() -> Result<(), Refusal> {
    let text = orders();
    let plan = JobPlan::new(0, text.len() as u32);
    let counts = run_job(&plan, text.len(), kernels::text_count(&text, Some("delayed"))?)?;
    println!("{} lines, {} words", counts.lines, counts.words);
    println!("delayed: {}", counts.matches.expect("a count, because a pattern was given"));
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="count.py"}
from flynnel import kernels


def orders():
    """100,000 lines, one for each order."""
    state = lambda i: "shipped" if i % 20_000 else "delayed"
    return "".join(f"order {i} {state(i)}\n" for i in range(1, 100_001))


text = orders()
counts = kernels.text_count(text, pattern="delayed")
print(f"{counts.lines} lines, {counts.words} words")
print("delayed:", counts.matches)
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="count.ps1"}
Import-Module Flynnel

# 100,000 lines, one for each order.
$lines = foreach ($i in 1..100000) {
    if ($i % 20000 -eq 0) { "order $i delayed" } else { "order $i shipped" }
}
$text = ($lines -join "`n") + "`n"

$counts = Measure-FlynnelTextCount -Text $text -Pattern 'delayed'
"$($counts.Lines) lines, $($counts.Words) words"
"delayed: $($counts.Matches)"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
100000 lines, 300000 words
delayed: 5
```

A word is any group of characters between spaces, tabs or line breaks.
The last line is counted even when it does not end with a line break. The
pattern is optional. If you leave it out, the number of matches is `None`
in Rust and Python, and `$null` in PowerShell.

## Find text

A search returns one result for each match. Each result has the line
number and the text of the line.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/find.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

/// 100,000 lines, one for each order.
fn orders() -> String {
    let state = |i: u32| if i.is_multiple_of(20_000) { "delayed" } else { "shipped" };
    (1..=100_000).map(|i| format!("order {i} {}\n", state(i))).collect()
}

fn main() -> Result<(), Refusal> {
    let text = orders();
    let plan = JobPlan::new(0, text.len() as u32);
    for found in run_job(&plan, text.len(), kernels::search_text(&text, "delayed")?)? {
        println!("line {}: {}", found.line_number, found.line);
    }
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="find.py"}
from flynnel import kernels


def orders():
    """100,000 lines, one for each order."""
    state = lambda i: "shipped" if i % 20_000 else "delayed"
    return "".join(f"order {i} {state(i)}\n" for i in range(1, 100_001))


for found in kernels.search_text(orders(), "delayed"):
    print(f"line {found.line_number}: {found.line}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="find.ps1"}
Import-Module Flynnel

# 100,000 lines, one for each order.
$lines = foreach ($i in 1..100000) {
    if ($i % 20000 -eq 0) { "order $i delayed" } else { "order $i shipped" }
}
$text = ($lines -join "`n") + "`n"

foreach ($found in Search-FlynnelText -Text $text -Pattern 'delayed') {
    "line $($found.LineNumber): $($found.Line)"
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
line 20000: order 20000 delayed
line 40000: order 40000 delayed
line 60000: order 60000 delayed
line 80000: order 80000 delayed
line 100000: order 100000 delayed
```

The results are in the same order as the text. Flynnel splits the text
into blocks for the workers, and it also finds a match that starts in one
block and ends in the next.

Each result also has the position of the match in the text:

- In Rust and PowerShell, `index` is the number of bytes before the
  match, with the text encoded as UTF-8.
- In Python, `index` is the number of characters before the match, so
  `text[found.index:]` starts at the match. `byte_index` is the number of
  bytes.

If the text before the match has only ASCII characters, the two numbers
are the same.

## Split the text

This program splits the text at every line break. The first call returns
all the pieces. The second call leaves out the empty ones.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/split.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

/// 100,000 lines, one for each order.
fn orders() -> String {
    let state = |i: u32| if i.is_multiple_of(20_000) { "delayed" } else { "shipped" };
    (1..=100_000).map(|i| format!("order {i} {}\n", state(i))).collect()
}

fn main() -> Result<(), Refusal> {
    let text = orders();
    let plan = JobPlan::new(0, text.len() as u32);
    let all = run_job(&plan, text.len(), kernels::split_text(&text, "\n", false)?)?;
    let not_empty = run_job(&plan, text.len(), kernels::split_text(&text, "\n", true)?)?;
    println!("{} pieces, {} of them not empty", all.len(), not_empty.len());
    println!("first piece: {}", all[0]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="split.py"}
from flynnel import kernels


def orders():
    """100,000 lines, one for each order."""
    state = lambda i: "shipped" if i % 20_000 else "delayed"
    return "".join(f"order {i} {state(i)}\n" for i in range(1, 100_001))


text = orders()
all_pieces = kernels.split_text(text, "\n")
not_empty = kernels.split_text(text, "\n", no_empty=True)
print(f"{len(all_pieces)} pieces, {len(not_empty)} of them not empty")
print("first piece:", all_pieces[0])
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="split.ps1"}
Import-Module Flynnel

# 100,000 lines, one for each order.
$lines = foreach ($i in 1..100000) {
    if ($i % 20000 -eq 0) { "order $i delayed" } else { "order $i shipped" }
}
$text = ($lines -join "`n") + "`n"

$all = Split-FlynnelText -Text $text -Separator "`n"
$notEmpty = Split-FlynnelText -Text $text -Separator "`n" -NoEmpty
"$($all.Length) pieces, $($notEmpty.Length) of them not empty"
"first piece: $($all[0])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
100001 pieces, 100000 of them not empty
first piece: order 1 shipped
```

This text ends with a line break, so there is one empty piece after the
last line. The separator can be longer than one character.

## Change the text

One call can replace a piece of text everywhere it occurs. It can also
change the whole text to capital letters or to small letters.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/change.rs"}
use flynnel::kernels::{self, Refusal, TextTransform};
use flynnel::{JobPlan, run_job};

/// 100,000 lines, one for each order.
fn orders() -> String {
    let state = |i: u32| if i.is_multiple_of(20_000) { "delayed" } else { "shipped" };
    (1..=100_000).map(|i| format!("order {i} {}\n", state(i))).collect()
}

fn main() -> Result<(), Refusal> {
    let text = orders();
    let plan = JobPlan::new(0, text.len() as u32);
    let replace = kernels::update_text(&text, TextTransform::Replace, Some("order"), Some("parcel"))?;
    let parcels = run_job(&plan, text.len(), replace)?;
    println!("{}", parcels.lines().next().expect("a first line"));
    let to_upper = kernels::update_text(&text, TextTransform::ToUpper, None, None)?;
    let upper = run_job(&plan, text.len(), to_upper)?;
    println!("{}", upper.lines().next().expect("a first line"));
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="change.py"}
from flynnel import kernels
from flynnel.kernels import TextTransform


def orders():
    """100,000 lines, one for each order."""
    state = lambda i: "shipped" if i % 20_000 else "delayed"
    return "".join(f"order {i} {state(i)}\n" for i in range(1, 100_001))


text = orders()
parcels = kernels.update_text(text, TextTransform.Replace, pattern="order", replacement="parcel")
print(parcels[: parcels.index("\n")])
upper = kernels.update_text(text, TextTransform.ToUpper)
print(upper[: upper.index("\n")])
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="change.ps1"}
Import-Module Flynnel

# 100,000 lines, one for each order.
$lines = foreach ($i in 1..100000) {
    if ($i % 20000 -eq 0) { "order $i delayed" } else { "order $i shipped" }
}
$text = ($lines -join "`n") + "`n"

$parcels = Update-FlynnelText -Text $text -Operation Replace -Pattern 'order' -Replacement 'parcel'
$parcels.Substring(0, $parcels.IndexOf("`n"))
$upper = Update-FlynnelText -Text $text -Operation ToUpper
$upper.Substring(0, $upper.IndexOf("`n"))
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
parcel 1 shipped
ORDER 1 SHIPPED
```

If you leave out the replacement, Flynnel deletes every match. The change
to capital letters also works for letters such as `ä`, which becomes `Ä`.

## How the work is split

Flynnel splits the text into blocks of 64 KiB or more, and makes no more
than 256 blocks. A text shorter than 128 KiB is one block, so only one
worker works on it. The text in this tutorial is about 2 MB and has 30
blocks.

The size of the blocks depends only on the length of the text. You get
the same result on every computer.

## Where to go next

- [Understand Plans](Understand-Plans.md): the next tutorial.
- [Search And Check Files](Search-And-Check-Files.md): the same kinds of
  search in many files at once.
