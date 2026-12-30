---
title: How To Send Items Between Threads
weight: 9
---

You do not need this guide for ordinary calls, because Flynnel gives the
work to the workers itself. Read it when your program has its own threads
and one thread has to pass items to another.

Flynnel has several queues for this. A queue holds items until another
thread takes them. The names of the queues contain the word ring, because
the places for the items are used again and again, one after the other.

| Senders | Receivers | A receiver without items | Rust | PowerShell |
|---|---|---|---|---|
| Many | Many | Sleeps until an item comes. | `NotifyHub` | |
| One | One | Gets "empty" at once. | `new_spsc` | `New-FlynnelSpscRing` |
| Many | One | Gets "empty" at once. | `new_mpsc` | `New-FlynnelMpscRing` |
| Many | Many | Gets "empty" at once. | `FlynnelRing` | `New-FlynnelRing` |

In Rust, start with `NotifyHub`. Use one of the others when the receiver
has other work to do while the queue is empty.

## Let the receivers sleep

This program has one thread that sends orders and two threads that work
on them. When there are no orders, the two threads sleep and use no
processor time.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/orders.rs"}
use std::thread;

use flynnel::sched::notify_ring::{NotifyHub, NotifySendResult};

fn main() {
    // Room for 256 waiting orders, and two receivers.
    let hub = NotifyHub::<u64>::new(256, 2);
    let mut receivers = Vec::new();
    for _ in 0..2 {
        let hub = hub.clone();
        receivers.push(thread::spawn(move || {
            let receiver = hub.register_consumer();
            let mut sum = 0;
            while let Some(order) = receiver.recv() {
                sum += order;
            }
            sum
        }));
    }

    let sender = hub.sender();
    for order in 1..=1_000 {
        assert_eq!(sender.send(order), NotifySendResult::Ok);
    }
    // There are no more orders. The receivers finish the waiting ones and stop.
    hub.shutdown();

    let total: u64 = receivers.into_iter().map(|r| r.join().expect("a receiver")).sum();
    println!("total {total}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
total 500500
```

Call `register_consumer` on the thread that receives, as this program
does. `send` waits when the queue is full. `try_send` does not wait. It
gives the item back instead.

After `shutdown`, `recv` still returns the items that are waiting. It
returns `None` when the queue is empty.

Register at most as many receivers as you named in `NotifyHub::new`. The
hub wakes only these. An additional receiver also gets items, but it looks
for them only once every 10 ms.

## Do other work while the queue is empty

With the other queues, a call never waits. A full queue does not take the
item, and an empty queue returns nothing. Your program can then do other
work and try again. This program sends 100 numbers from a second thread.
The main thread adds them up.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/two_threads.rs"}
use std::thread;

use flynnel::sched::flynnel_ring_spsc::{SpscPopResult, SpscPushResult, new_spsc};

fn main() {
    let (producer, consumer) = new_spsc::<u64>(16);
    let second = thread::spawn(move || {
        for number in 1..=100 {
            let mut item = number;
            // A full queue gives the item back. Let other threads run, then try again.
            while let SpscPushResult::Full(returned) = producer.push(item) {
                item = returned;
                thread::yield_now();
            }
        }
    });

    let mut sum = 0;
    let mut received = 0;
    while received < 100 {
        match consumer.pop() {
            SpscPopResult::Ok(number) => {
                sum += number;
                received += 1;
            }
            // The queue is empty. A real program does other work here.
            SpscPopResult::Empty => thread::yield_now(),
        }
    }
    second.join().expect("the second thread");
    println!("sum {sum}");
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="two_threads.ps1"}
Import-Module Flynnel

$producer, $consumer = New-FlynnelSpscRing -Capacity 16
$second = [powershell]::Create().AddScript({
    param($producer)
    foreach ($number in 1..100) {
        $item = [BitConverter]::GetBytes($number)
        # A full queue does not take the item. Wait a little, then try again.
        while (-not $producer.Push($item).Accepted) { Start-Sleep -Milliseconds 1 }
    }
}).AddArgument($producer)
$running = $second.BeginInvoke()

$sum = 0
$received = 0
while ($received -lt 100) {
    $items = $consumer.PopMany(16)
    # The queue is empty. A real script does other work here.
    if ($items.Count -eq 0) { Start-Sleep -Milliseconds 1; continue }
    foreach ($item in $items) { $sum += [BitConverter]::ToInt32($item, 0) }
    $received += $items.Count
}
$second.EndInvoke($running)
$producer.Dispose()
$consumer.Dispose()
"sum $sum"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum 5050
```

In Rust, `producer` and `consumer` are each for one thread at a time. You
can move them to another thread, as this program does with `producer`. The
compiler rejects a program in which two threads use the same one. This is
also true for the receiver of `new_mpsc`. Its sender can be cloned, and
each sending thread then uses its own copy.

In PowerShell, an item is an array of numbers of one type, for example
`[byte[]]` or `[double[]]`. The queue stores the bytes of the numbers, and
`Pop` and `PopMany` return them as a `[byte[]]`. The second thread is a
second runspace, which `[powershell]::Create()` makes.

PowerShell needs time for every item, however small it is. `PushMany` and
`PopMany` move many items in one call and save a part of this time. It is
much faster to put many numbers into one array and to send the array as
one item. On an AMD Ryzen 9 7900X with PowerShell 7.7, 16 bytes took
about 1.3 µs with `Push` and 0.9 µs with `PushMany`. As a part of an
array of 16,000 bytes, they took about 0.02 µs.

## Choose the size

You give the number of places when you make the queue. Flynnel raises it
to the next power of two. A larger queue lets the sender continue longer
while the receiver is busy. If the queue is often full, the receiver is
too slow, and a larger queue does not help for long.

The [Sched Module Reference](Sched-Module-Reference.md#flynnel_ring)
describes all the queues. Two more are made of several queues with one
sender and one receiver each.
