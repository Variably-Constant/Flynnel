---
title: Python Package Reference
weight: 11
---

Every name the Flynnel Python package exports, dotted from the package root as Python imports it, with the Rust items it binds as `py/src/binds.rs` records them.

## The package root

| Python name | Rust items |
|---|---|
| `BackendError` | `flynnel::backend::BackendError` |
| `BackgroundStopped` | `flynnel::sched::par_iter::BackgroundStopped`<br>`flynnel::sched::par_iter::last_background_stopped` |
| `BisectVariant` | `flynnel::sched::plan::BisectVariant` |
| `DispatchProfile` | `flynnel::dispatch_profile::DispatchProfile`<br>`flynnel::dispatch_profile::DispatchProfile::default_ns_per_elem`<br>`flynnel::dispatch_profile::DispatchProfile::default_oversubscription_log2`<br>`flynnel::dispatch_profile::DispatchProfile::is_latency_bound`<br>`flynnel::dispatch_profile::DispatchProfile::use_mailbox_routing`<br>`flynnel::dispatch_profile::DispatchProfile::deque_tier_hint` |
| `HwClass` | `flynnel::foundation::HwClass` |
| `JobPlan` | `flynnel::sched::plan::JobPlan`<br>`flynnel::sched::plan::JobPlan::new`<br>`flynnel::sched::plan::JobPlan::bare`<br>`flynnel::sched::plan::JobPlan::set_profile`<br>`flynnel::sched::plan::JobPlan::with_smt`<br>`flynnel::sched::plan::JobPlan::in_background`<br>`flynnel::sched::plan::JobPlan::with_hw_class`<br>`flynnel::sched::plan::JobPlan::with_variant`<br>`flynnel::sched::plan::JobPlan::with_numa_hint`<br>`flynnel::sched::plan::JobPlan::with_leaf_shape`<br>`flynnel::sched::plan::JobPlan::with_estimated_per_item_ns`<br>`flynnel::sched::plan::JobPlan::with_task_overhead_ns`<br>`flynnel::sched::plan::JobPlan::with_task_span_ns`<br>`flynnel::sched::plan::JobPlan::with_effective_task_count`<br>`flynnel::sched::plan::JobPlan::with_k_inner_log2`<br>`flynnel::sched::plan::JobPlan::with_cost_ns_per_elem`<br>`flynnel::sched::plan::JobPlan::with_spin_before_yield_ns`<br>`flynnel::sched::plan::JobPlan::with_oversubscription_log2`<br>`flynnel::sched::plan::JobPlan::with_bisect_variant`<br>`flynnel::sched::plan::JobPlan::with_deque_tier_hint`<br>`flynnel::sched::plan::JobPlan::with_mailbox_routing`<br>`flynnel::sched::plan::JobPlan::with_cooperative_routing`<br>`flynnel::sched::plan::JobPlan::with_workload_shape`<br>`flynnel::sched::plan::JobPlan::with_workers` |
| `KernelHandle` | `flynnel::backend::KernelHandle` |
| `LeafShape` | `flynnel::sched::adaptive_profile::LeafShape` |
| `ResolvedPlan` | `flynnel::sched::plan::JobPlan::resolved_workers`<br>`flynnel::sched::plan::JobPlan::caller_pinned`<br>`flynnel::sched::plan::JobPlan::effective_use_smt`<br>`flynnel::sched::plan::JobPlan::effective_ns_per_elem`<br>`flynnel::sched::plan::JobPlan::effective_oversubscription_log2`<br>`flynnel::sched::plan::JobPlan::effective_leaves_per_worker`<br>`flynnel::sched::plan::JobPlan::effective_spin_before_yield_ns`<br>`flynnel::sched::plan::JobPlan::estimated_total_ns`<br>`flynnel::sched::plan::JobPlan::k_inner_lanes`<br>`flynnel::sched::plan::JobPlan::optimal_chunk_count`<br>`flynnel::sched::plan::JobPlan::pick_backend`<br>`flynnel::sched::plan::pick_tier` |
| `SchedTier` | `flynnel::foundation::SchedTier` |
| `StopFlag` | `flynnel::sched::par_iter::in_background_scope_until` |
| `Variant` | `flynnel::foundation::Variant` |
| `WorkloadClass` | `flynnel::sched::adaptive_profile::WorkloadClass` |
| `background_scope` | `flynnel::sched::par_iter::in_background_scope`<br>`flynnel::sched::par_iter::in_background_scope_until` |
| `reset_spin_stats` | `flynnel::sched::reset_spin_stats` |
| `set_spin_adaptive` | `flynnel::sched::set_spin_adaptive` |
| `set_spin_window` | `flynnel::sched::set_spin_window` |
| `spin_adapt_decisions` | `flynnel::sched::spin_adapt_decisions` |
| `spin_window` | `flynnel::sched::spin_window` |
| `total_backend_monitor_arms` | `flynnel::sched::sleep::total_backend_monitor_arms` |
| `total_backend_monitor_waits` | `flynnel::sched::sleep::total_backend_monitor_waits` |
| `total_idle_yields` | `flynnel::sched::total_idle_yields` |
| `total_join_parks` | `flynnel::sched::arena::total_join_parks` |
| `total_latch_monitor_arms` | `flynnel::sched::sleep::total_latch_monitor_arms` |
| `total_latch_monitor_waits` | `flynnel::sched::sleep::total_latch_monitor_waits` |
| `total_long_yields` | `flynnel::sched::oversubscription::total_long_yields` |
| `total_monitor_rounds` | `flynnel::sched::total_monitor_rounds` |
| `total_park_events` | `flynnel::sched::total_park_events` |
| `total_rescue_events` | `flynnel::sched::total_rescue_events` |
| `total_self_rescues` | `flynnel::sched::total_self_rescues` |
| `total_sleepless_backoffs` | `flynnel::sched::total_sleepless_backoffs` |
| `yield_histogram` | `flynnel::sched::oversubscription::yield_histogram` |

## `flynnel.backend.tpu_jax`

| Python name | Rust items |
|---|---|
| `backend.tpu_jax.TpuJaxBackend` | `flynnel::backend::tpu_jax::TpuJaxBackend`<br>`flynnel::backend::tpu_jax::TpuJaxBackend::new`<br>`flynnel::backend::tpu_jax::TpuJaxBackend::with_device`<br>`flynnel::backend::tpu_jax::TpuJaxBackend::devices`<br>`flynnel::backend::tpu_jax::TpuJaxBackend::call`<br>`flynnel::backend::tpu_jax::JaxArray`<br>`flynnel::backend::tpu_jax::JaxArray::from_slice`<br>`flynnel::backend::tpu_jax::JaxArray::with_shape`<br>`flynnel::backend::tpu_jax::JaxArray::from_number`<br>`flynnel::backend::tpu_jax::JaxArray::from_bytes`<br>`flynnel::backend::tpu_jax::JaxArray::dtype`<br>`flynnel::backend::tpu_jax::JaxArray::shape`<br>`flynnel::backend::tpu_jax::JaxArray::to_vec`<br>`flynnel::backend::tpu_jax::JaxArray::as_bytes`<br>`flynnel::backend::tpu_jax::JaxNumber` |
| `backend.tpu_jax.replies_unclaimed` | `flynnel::backend::tpu_jax::replies_unclaimed` |

## `flynnel.backend.wasm`

| Python name | Rust items |
|---|---|
| `backend.wasm.WasmBackend` | `flynnel::backend::wasm::WasmBackend`<br>`flynnel::backend::wasm::WasmBackend::new`<br>`flynnel::backend::wasm::WasmBackend::with_device`<br>`flynnel::backend::wasm::WasmBackend::call`<br>`flynnel::backend::wasm::WasmBackend::signature`<br>`flynnel::backend::wasm::WasmBackend::instance`<br>`flynnel::backend::wasm::WasmArray`<br>`flynnel::backend::wasm::WasmArray::from_numbers`<br>`flynnel::backend::wasm::WasmArray::len`<br>`flynnel::backend::wasm::WasmArray::is_empty`<br>`flynnel::backend::wasm::WasmReturn`<br>`flynnel::backend::wasm::WasmValue` |
| `backend.wasm.WasmInstance` | `flynnel::backend::wasm::WasmInstance`<br>`flynnel::backend::wasm::WasmInstance::call`<br>`flynnel::backend::wasm::WasmInstance::signature`<br>`flynnel::backend::wasm::WasmInstance::memory_bytes`<br>`flynnel::backend::wasm::WasmInstance::write`<br>`flynnel::backend::wasm::WasmInstance::read` |
| `backend.wasm.WasmSignature` | `flynnel::backend::wasm::WasmSignature` |
| `backend.wasm.WasmType` | `flynnel::backend::wasm::WasmType` |

## `flynnel.kernels`

| Python name | Rust items |
|---|---|
| `kernels.AnswerKind` | `flynnel::kernels::AnswerKind` |
| `kernels.BlockError` | `flynnel::kernels::BlockError` |
| `kernels.BlockState` | `flynnel::kernels::BlockState` |
| `kernels.DESCRIPTORS` | `flynnel::kernels::DESCRIPTORS` |
| `kernels.Element` | `flynnel::kernels::Element`<br>`flynnel::kernels::Element::new`<br>`flynnel::kernels::Element::apply`<br>`flynnel::kernels::Element::apply_slice` |
| `kernels.FileHash` | `flynnel::kernels::FileHash` |
| `kernels.FileMatch` | `flynnel::kernels::FileMatch` |
| `kernels.FileMeasure` | `flynnel::kernels::FileMeasure` |
| `kernels.FileRows` | `flynnel::kernels::Refusal` |
| `kernels.HashCheck` | `flynnel::kernels::HashCheck`<br>`flynnel::kernels::HashChecked` |
| `kernels.Histogram` | `flynnel::kernels::Histogram`<br>`flynnel::kernels::Histogram::bins` |
| `kernels.HistogramBin` | `flynnel::kernels::HistogramBin` |
| `kernels.InputKind` | `flynnel::kernels::InputKind` |
| `kernels.Job` | `flynnel::kernels::Job` |
| `kernels.KernelDescriptor` | `flynnel::kernels::KernelDescriptor` |
| `kernels.MapOp` | `flynnel::kernels::MapOp` |
| `kernels.ParamDescriptor` | `flynnel::kernels::ParamDescriptor` |
| `kernels.ParamType` | `flynnel::kernels::ParamType`<br>`flynnel::kernels::ParamType::clr` |
| `kernels.REVISION` | `flynnel::kernels::REVISION` |
| `kernels.ReduceOp` | `flynnel::kernels::ReduceOp` |
| `kernels.Reduction` | `flynnel::kernels::Reduction` |
| `kernels.Refusal` | `flynnel::kernels::Refusal` |
| `kernels.RefusalId` | `flynnel::kernels::RefusalId`<br>`flynnel::kernels::RefusalId::as_str` |
| `kernels.TextMatch` | `flynnel::kernels::TextMatch` |
| `kernels.TextMeasure` | `flynnel::kernels::TextMeasure` |
| `kernels.TextTransform` | `flynnel::kernels::TextTransform` |
| `kernels.ZipOp` | `flynnel::kernels::ZipOp` |
| `kernels.descriptor_for` | `flynnel::kernels::descriptor_for` |
| `kernels.dot_product` | `flynnel::kernels::dot_product`<br>`flynnel::kernels::DotProductJob` |
| `kernels.dot_product_job` | `flynnel::kernels::dot_product`<br>`flynnel::kernels::DotProductJob` |
| `kernels.drive_serial` | `flynnel::kernels::drive_serial` |
| `kernels.file_byte` | `flynnel::kernels::file_byte`<br>`flynnel::kernels::FileByteJob` |
| `kernels.file_byte_job` | `flynnel::kernels::file_byte`<br>`flynnel::kernels::FileByteJob` |
| `kernels.file_hash` | `flynnel::kernels::file_hash`<br>`flynnel::kernels::FileHashJob`<br>`flynnel::sched::io_pool::global_io_pool`<br>`flynnel::sched::io_pool::IoPool::submit` |
| `kernels.file_hash_check` | `flynnel::kernels::file_hash_check`<br>`flynnel::kernels::FileHashCheckJob` |
| `kernels.file_hash_check_job` | `flynnel::kernels::file_hash_check`<br>`flynnel::kernels::FileHashCheckJob` |
| `kernels.file_hash_job` | `flynnel::kernels::file_hash`<br>`flynnel::kernels::FileHashJob` |
| `kernels.file_hash_streamed` | `flynnel::kernels::file_hash_streamed` |
| `kernels.file_line` | `flynnel::kernels::file_line`<br>`flynnel::kernels::FileLineJob` |
| `kernels.file_line_job` | `flynnel::kernels::file_line`<br>`flynnel::kernels::FileLineJob` |
| `kernels.histogram` | `flynnel::kernels::histogram`<br>`flynnel::kernels::HistogramJob` |
| `kernels.histogram_job` | `flynnel::kernels::histogram`<br>`flynnel::kernels::HistogramJob` |
| `kernels.map` | `flynnel::kernels::map`<br>`flynnel::kernels::MapOperands`<br>`flynnel::kernels::MapJob`<br>`flynnel::sched::run_job`<br>`flynnel::sched::run_job_from`<br>`flynnel::kernels::drive`<br>`flynnel::kernels::Job`<br>`flynnel::kernels::Refusal`<br>`flynnel::kernels::RefusalId`<br>`flynnel::kernels::BlockError` |
| `kernels.map_into` | `flynnel::kernels::map`<br>`flynnel::kernels::MapJob` |
| `kernels.map_into_job` | `flynnel::kernels::map`<br>`flynnel::kernels::MapJob` |
| `kernels.map_job` | `flynnel::kernels::map`<br>`flynnel::kernels::MapJob` |
| `kernels.prefix_sum` | `flynnel::kernels::prefix_sum`<br>`flynnel::kernels::PrefixSumJob` |
| `kernels.prefix_sum_into` | `flynnel::kernels::prefix_sum`<br>`flynnel::kernels::PrefixSumJob` |
| `kernels.prefix_sum_into_job` | `flynnel::kernels::prefix_sum`<br>`flynnel::kernels::PrefixSumJob` |
| `kernels.prefix_sum_job` | `flynnel::kernels::prefix_sum`<br>`flynnel::kernels::PrefixSumJob` |
| `kernels.reduce` | `flynnel::kernels::reduce`<br>`flynnel::kernels::ReduceJob` |
| `kernels.reduce_job` | `flynnel::kernels::reduce`<br>`flynnel::kernels::ReduceJob` |
| `kernels.refusal_tally` | `flynnel::kernels::refusal_tally` |
| `kernels.search_file` | `flynnel::kernels::search_file`<br>`flynnel::kernels::SearchFileJob` |
| `kernels.search_file_job` | `flynnel::kernels::search_file`<br>`flynnel::kernels::SearchFileJob` |
| `kernels.search_text` | `flynnel::kernels::search_text`<br>`flynnel::kernels::SearchTextJob` |
| `kernels.search_text_job` | `flynnel::kernels::search_text`<br>`flynnel::kernels::SearchTextJob` |
| `kernels.sort` | `flynnel::kernels::sort`<br>`flynnel::kernels::SortJob` |
| `kernels.sort_job` | `flynnel::kernels::sort`<br>`flynnel::kernels::SortJob` |
| `kernels.split_text` | `flynnel::kernels::split_text`<br>`flynnel::kernels::SplitTextJob` |
| `kernels.split_text_job` | `flynnel::kernels::split_text`<br>`flynnel::kernels::SplitTextJob` |
| `kernels.text_count` | `flynnel::kernels::text_count`<br>`flynnel::kernels::TextCountJob` |
| `kernels.text_count_job` | `flynnel::kernels::text_count`<br>`flynnel::kernels::TextCountJob` |
| `kernels.update_text` | `flynnel::kernels::update_text`<br>`flynnel::kernels::UpdateTextJob` |
| `kernels.update_text_job` | `flynnel::kernels::update_text`<br>`flynnel::kernels::UpdateTextJob` |
| `kernels.zip` | `flynnel::kernels::zip`<br>`flynnel::kernels::ZipJob` |
| `kernels.zip_into` | `flynnel::kernels::zip`<br>`flynnel::kernels::ZipJob` |
| `kernels.zip_into_job` | `flynnel::kernels::zip`<br>`flynnel::kernels::ZipJob` |
| `kernels.zip_job` | `flynnel::kernels::zip`<br>`flynnel::kernels::ZipJob` |

## `flynnel.sched`

| Python name | Rust items |
|---|---|
| `sched.spin_adaptive` | `flynnel::sched::spin_adaptive` |

## `flynnel.sched.adaptive_cooperative`

| Python name | Rust items |
|---|---|
| `sched.adaptive_cooperative.CooperativeRouting` | `flynnel::sched::adaptive_cooperative::CooperativeRouting` |

## `flynnel.sched.adaptive_variant_routing`

| Python name | Rust items |
|---|---|
| `sched.adaptive_variant_routing.VariantRouting` | `flynnel::sched::adaptive_variant_routing::VariantRouting` |

## `flynnel.sched.deque_tier`

| Python name | Rust items |
|---|---|
| `sched.deque_tier.DequeTier` | `flynnel::sched::deque_tier::DequeTier` |

## `flynnel.sched.levers`

| Python name | Rust items |
|---|---|
| `sched.levers.ServePolicy` | `flynnel::sched::levers::ServePolicy` |
| `sched.levers.allowed_width` | `flynnel::sched::levers::allowed_width` |
| `sched.levers.backend_spin_monitor` | `flynnel::sched::levers::backend_spin_monitor` |
| `sched.levers.batch_weight` | `flynnel::sched::levers::batch_weight` |
| `sched.levers.calibration_refusal` | `flynnel::sched::levers::calibration_refusal` |
| `sched.levers.describe` | `flynnel::sched::levers::describe` |
| `sched.levers.join_park` | `flynnel::sched::levers::join_park` |
| `sched.levers.join_park_oversubscribed` | `flynnel::sched::levers::join_park_oversubscribed` |
| `sched.levers.kernel_phase_sites` | `flynnel::sched::levers::kernel_phase_sites` |
| `sched.levers.latch_monitor` | `flynnel::sched::levers::latch_monitor` |
| `sched.levers.occupancy_floor_per_mille` | `flynnel::sched::levers::occupancy_floor_per_mille` |
| `sched.levers.oncore_spread` | `flynnel::sched::levers::oncore_spread` |
| `sched.levers.serve_policy` | `flynnel::sched::levers::serve_policy` |
| `sched.levers.slot_park_now` | `flynnel::sched::levers::slot_park_now` |
| `sched.levers.smt_from_window` | `flynnel::sched::levers::smt_from_window` |
| `sched.levers.spin_monitor` | `flynnel::sched::levers::spin_monitor` |
| `sched.levers.wasm_local_store` | `flynnel::sched::levers::wasm_local_store` |

## `flynnel.sched.numa_latency`

| Python name | Rust items |
|---|---|
| `sched.numa_latency.CALIBRATION_BUDGET` | `flynnel::sched::numa_latency::CALIBRATION_BUDGET` |
| `sched.numa_latency.DEFAULT_PING_PONG_ITERS` | `flynnel::sched::numa_latency::DEFAULT_PING_PONG_ITERS` |
| `sched.numa_latency.MAX_PING_PONG_ITERS` | `flynnel::sched::numa_latency::MAX_PING_PONG_ITERS` |
| `sched.numa_latency.MIN_PING_PONG_ITERS` | `flynnel::sched::numa_latency::MIN_PING_PONG_ITERS` |
| `sched.numa_latency.TopologyLatencyTable` | `flynnel::sched::numa_latency::TopologyLatencyTable`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::n`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::latency_ns`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::mean_offdiag_ns`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::min_offdiag_ns`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::max_offdiag_ns`<br>`flynnel::sched::numa_latency::TopologyLatencyTable::format_as_matrix` |
| `sched.numa_latency.calibrate_table` | `flynnel::sched::numa_latency::calibrate_table` |
| `sched.numa_latency.topology_latency_table` | `flynnel::sched::numa_latency::topology_latency_table` |

## `flynnel.sched.occupancy`

| Python name | Rust items |
|---|---|
| `sched.occupancy.NoReading` | `flynnel::sched::occupancy::NoReading` |
| `sched.occupancy.OccupancySample` | `flynnel::sched::occupancy::OccupancySample`<br>`flynnel::sched::occupancy::OccupancySample::percent`<br>`flynnel::sched::occupancy::OccupancySample::per_mille` |
| `sched.occupancy.OccupancyWindow` | `flynnel::sched::occupancy::OccupancyWindow`<br>`flynnel::sched::occupancy::OccupancyWindow::start`<br>`flynnel::sched::occupancy::OccupancyWindow::sample` |
| `sched.occupancy.ThreadTicks` | `flynnel::sched::occupancy::ThreadTicks`<br>`flynnel::sched::occupancy::ThreadTicks::ticks` |
| `sched.occupancy.thread_on_core_ticks` | `flynnel::sched::occupancy::thread_on_core_ticks` |

## `flynnel.sched.oversubscription`

| Python name | Rust items |
|---|---|
| `sched.oversubscription.LONG_YIELD` | `flynnel::sched::oversubscription::LONG_YIELD` |
| `sched.oversubscription.WINDOW` | `flynnel::sched::oversubscription::WINDOW` |
| `sched.oversubscription.YIELD_BUCKETS` | `flynnel::sched::oversubscription::YIELD_BUCKETS` |

## `flynnel.sched.plan`

| Python name | Rust items |
|---|---|
| `sched.plan.kband_for` | `flynnel::sched::plan::kband_for` |

## `flynnel.sched.sleep`

| Python name | Rust items |
|---|---|
| `sched.sleep.Parker` | `flynnel::sched::sleep::Parker`<br>`flynnel::sched::sleep::Parker::new`<br>`flynnel::sched::sleep::Parker::with_strategy`<br>`flynnel::sched::sleep::Parker::wait_strategy`<br>`flynnel::sched::sleep::Parker::park_until`<br>`flynnel::sched::sleep::Parker::unpark`<br>`flynnel::sched::sleep::Parker::shutdown`<br>`flynnel::sched::sleep::Parker::is_shutdown` |
| `sched.sleep.WaitController` | `flynnel::sched::sleep::WaitController`<br>`flynnel::sched::sleep::WaitController::report` |
| `sched.sleep.WaitControllerReport` | `flynnel::sched::sleep::WaitControllerReport` |
| `sched.sleep.WaitStrategy` | `flynnel::sched::sleep::WaitStrategy`<br>`flynnel::sched::sleep::WaitStrategy::baseline`<br>`flynnel::sched::sleep::WaitStrategy::pick` |
| `sched.sleep.monitor_doubts` | `flynnel::sched::sleep::monitor_doubts` |
| `sched.sleep.monitor_wait_held` | `flynnel::sched::sleep::monitor_wait_held` |
| `sched.sleep.wait_controller` | `flynnel::sched::sleep::wait_controller` |

## `flynnel.sched.split_observer`

| Python name | Rust items |
|---|---|
| `sched.split_observer.AUTO_CLASSIFY_QUANTUM` | `flynnel::sched::split_observer::AUTO_CLASSIFY_QUANTUM` |
| `sched.split_observer.LeafStats` | `flynnel::sched::split_observer::LeafStats` |
| `sched.split_observer.leaf_cv_squared_per_mille` | `flynnel::sched::split_observer::leaf_cv_squared_per_mille` |
| `sched.split_observer.observed_mean_leaf_ns` | `flynnel::sched::split_observer::observed_mean_leaf_ns` |
| `sched.split_observer.observed_per_item_ns` | `flynnel::sched::split_observer::observed_per_item_ns` |
| `sched.split_observer.per_item_cv_squared_per_mille` | `flynnel::sched::split_observer::per_item_cv_squared_per_mille` |
| `sched.split_observer.reset_leaf_stats` | `flynnel::sched::split_observer::reset_leaf_stats` |
| `sched.split_observer.set_split_multiplier` | `flynnel::sched::split_observer::set_split_multiplier` |
| `sched.split_observer.snapshot_leaf_stats` | `flynnel::sched::split_observer::snapshot_leaf_stats` |
| `sched.split_observer.spawn_observer` | `flynnel::sched::split_observer::spawn_observer` |
| `sched.split_observer.split_multiplier` | `flynnel::sched::split_observer::split_multiplier` |

## `flynnel.sched.trace`

| Python name | Rust items |
|---|---|
| `sched.trace.TIMESTAMP_IS_CYCLES` | `flynnel::sched::trace::TIMESTAMP_IS_CYCLES` |
| `sched.trace.TraceEvent` | `flynnel::sched::trace::TraceEvent` |
| `sched.trace.TraceRecord` | `flynnel::sched::trace::TraceRecord` |
| `sched.trace.clear_worker_flush_request` | `flynnel::sched::trace::clear_worker_flush_request` |
| `sched.trace.dump_to_stderr` | `flynnel::sched::trace::dump_to_stderr` |
| `sched.trace.flush_with_label` | `flynnel::sched::trace::flush_with_label` |
| `sched.trace.is_enabled` | `flynnel::sched::trace::is_enabled` |
| `sched.trace.request_worker_flush` | `flynnel::sched::trace::request_worker_flush` |
| `sched.trace.reset_current_thread` | `flynnel::sched::trace::reset_current_thread` |
| `sched.trace.set_enabled` | `flynnel::sched::trace::set_enabled` |
| `sched.trace.snapshot_current_thread` | `flynnel::sched::trace::snapshot_current_thread` |
| `sched.trace.worker_flushes_done` | `flynnel::sched::trace::worker_flushes_done` |

## `flynnel.sched.workload_shape`

| Python name | Rust items |
|---|---|
| `sched.workload_shape.WorkloadShape` | `flynnel::sched::workload_shape::WorkloadShape` |

## See also

- [PowerShell Module Reference](PowerShell-Module-Reference.md).
- [C Library Reference](C-Library-Reference.md).
- [JobPlan Reference](JobPlan-Reference.md).
- [Sched Module Reference](Sched-Module-Reference.md).
- [Foundation Types Reference](Foundation-Types-Reference.md).
