---
title: Reference
weight: 4
sidebar:
  open: true
---

Information-oriented technical descriptions. Look up a type, a primitive, an env var, or a measured number.

{{< cards >}}
  {{< card link="JobPlan-Reference/" title="JobPlan Reference" subtitle="Every field on the plan struct, the four `DispatchProfile` defaults, the `bare` escape hatch, and the power-user override builders." >}}
  {{< card link="Foundation-Types-Reference/" title="Foundation Types Reference" subtitle="The vocabulary every Flynnel call site speaks: `Variant`, `SchedTier`, `HwClass`, `DispatchProfile`, `OpClass`, `WorkloadClass`, `WorkloadShape`." >}}
  {{< card link="Sched-Module-Reference/" title="Sched Module Reference" subtitle="Every primitive in `flynnel::sched`, organized by Flynn axis. The crate-root re-exports plus the adaptive dispatcher, in-house Chase-Lev / Vyukov / Lamport rings, NotifyHub, Injector, K_gating, WorkloadShape surfaces." >}}
  {{< card link="Backend-System/" title="Backend System" subtitle="The `DispatchBackend` trait + registry, plus the runtime backend-tag swap surface (`migrate_backend`, `resolve_active_backend`). How CPU is the default and how consumers plug CUDA / ROCm / Metal / TPU / WASM / shared-memory." >}}
  {{< card link="Environment-Variables/" title="Environment Variables" subtitle="Every env var Flynnel honors at startup. All optional; defaults are tuned for general-purpose CPU compute." >}}
  {{< card link="Glossary/" title="Glossary" subtitle="Terms specific to Flynnel and the broader extended-Flynn-taxonomy vocabulary." >}}
  {{< card link="Benchmarks/" title="Benchmarks" subtitle="The internal bench harness organized by category (dispatch overhead / data-parallel / deque backing / cross-mode dispatch), with per-host transparency about which `JobPlan` shape generated each cell." >}}
  {{< card link="GPU-Peer-Reference/" title="GPU-Peer Reference" subtitle="The `gpu-peer` feature makes the GPU a shared-memory peer: a resident kernel reads work from lanes in one mapped file, with no kernel launch per message." >}}
  {{< card link="Cache-Residency-Reference/" title="Cache-Residency Reference" subtitle="Keep a hot working set in fast on-chip memory: L2 persistence on the GPU, L3 way reservation on the CPU and VMEM staging on the TPU, each used only where the running host supports it and it measures a gain." >}}
  {{< card link="PowerShell-Module-Reference/" title="PowerShell Module Reference" subtitle="183 commands, 124 object types and 53 enumerations, by family. The host, plans, the pool, kernels, observation, calibration and the rings, with what each family's objects contain." >}}
  {{< card link="Python-Package-Reference/" title="Python Package Reference" subtitle="Every name the Python package exports, by module, with the Rust items each one binds." >}}
  {{< card link="C-Library-Reference/" title="C Library Reference" subtitle="Every entry the C library exports, with what each one does." >}}
{{< /cards >}}
