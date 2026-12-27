---
title: Reference
weight: 4
sidebar:
  open: true
---

These pages list the functions, types, commands and settings of Flynnel.
Use them when you know what you are looking for. To learn how to use
Flynnel, start with [Getting Started](Getting-Started.md).

{{< cards >}}
  {{< card link="JobPlan-Reference/" title="JobPlan Reference" subtitle="Every setting of a plan, with its default value." >}}
  {{< card link="Foundation-Types-Reference/" title="Foundation Types Reference" subtitle="The types that plans and calls use, such as `SchedTier` and `DispatchProfile`." >}}
  {{< card link="Sched-Module-Reference/" title="Sched Module Reference" subtitle="The Rust functions that run work in parallel, race versions of a function, and send items between threads." >}}
  {{< card link="Backend-System/" title="Backend System" subtitle="The trait and the functions for running work outside the pool." >}}
  {{< card link="Device-Backends-Reference/" title="CUDA, TPU And WebAssembly Backends" subtitle="What each of these backends needs, and the functions for starting programs and passing arrays." >}}
  {{< card link="Environment-Variables/" title="Environment Variables" subtitle="Every environment variable that changes how Flynnel works." >}}
  {{< card link="Glossary/" title="Glossary" subtitle="The terms used in this wiki and in the source code." >}}
  {{< card link="Benchmarks/" title="Benchmarks" subtitle="The programs that measure Flynnel, and their results." >}}
  {{< card link="GPU-Peer-Reference/" title="GPU-Peer Reference" subtitle="Runs many small jobs on an NVIDIA graphics card without starting a program for each one." >}}
  {{< card link="Cache-Residency-Reference/" title="Cache-Residency Reference" subtitle="Keeps data that you use often in the cache of the processor or the graphics card." >}}
  {{< card link="PowerShell-Module-Reference/" title="PowerShell Module Reference" subtitle="197 commands, 129 object types and 55 enumerations, in groups." >}}
  {{< card link="Python-Package-Reference/" title="Python Package Reference" subtitle="Every name in the Python package, module by module." >}}
  {{< card link="C-Library-Reference/" title="C Library Reference" subtitle="Every function in the C library." >}}
{{< /cards >}}
