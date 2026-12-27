---
title: Explanation
weight: 3
sidebar:
  open: true
---

These pages explain how Flynnel works. You do not need them to use Flynnel.
They help you to understand the times you measure and to choose between
several solutions.

If you read only one of them, read
[How A Call Runs](How-A-Call-Runs.md).

{{< cards >}}
  {{< card link="How-A-Call-Runs/" title="How A Call Runs" subtitle="Follow one parallel call from its start to its return." >}}
  {{< card link="How-Flynnel-Uses-A-Plan/" title="How Flynnel Uses A Plan" subtitle="The exact rules for the number of workers and the size of the chunks." >}}
  {{< card link="Architecture-Overview/" title="The Parts Of Flynnel" subtitle="What Flynnel consists of, and how the parts work together." >}}
  {{< card link="Internals-Work-Stealing/" title="How Workers Find Work" subtitle="The queues of the workers, and how a worker sleeps and wakes." >}}
  {{< card link="NUMA-And-Topology/" title="Processors And Memory" subtitle="Cores, caches and memory, and how Flynnel uses what it finds." >}}
  {{< card link="Shared-Memory-Worker-Backend/" title="Worker Processes" subtitle="How two processes exchange calls and results through shared memory." >}}
  {{< card link="Extended-Flynn-Taxonomy/" title="Kinds Of Parallel Work" subtitle="The eight kinds, the functions for each one, and where the name Flynnel comes from." >}}
  {{< card link="Comparison-To-Other-Schedulers/" title="Flynnel And Other Libraries" subtitle="When to use rayon, tokio, NumPy or `ForEach-Object -Parallel` instead." >}}
{{< /cards >}}
