//! What each exported name binds: the crate items it reaches, written as
//! the census writes them (`crate::module::item`, with a method under its
//! type). An item the crate defines in a private module and re-exports is
//! named by the path a caller writes, such as `crate::kernels::map`.
//!
//! A name is dotted from the package root, as Python reaches it:
//! `JobPlan` at the root, `kernels.map` in its submodule. The extension
//! exposes the table as `__binds__`. The census reads it to prove the
//! package covers the crate, and the suite checks it against what the
//! package actually exports, so the table cannot name a Python name that is
//! not there or leave out one that is.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

/// Every exported name with the crate items it reaches.
pub const BINDS: &[(&str, &[&str])] = &[
    ("BackendError", &["crate::backend::BackendError"]),
    (
        "BackgroundStopped",
        &[
            "crate::sched::par_iter::BackgroundStopped",
            "crate::sched::par_iter::last_background_stopped",
        ],
    ),
    ("BisectVariant", &["crate::sched::plan::BisectVariant"]),
    (
        "DispatchProfile",
        &[
            "crate::dispatch_profile::DispatchProfile",
            "crate::dispatch_profile::DispatchProfile::default_ns_per_elem",
            "crate::dispatch_profile::DispatchProfile::default_oversubscription_log2",
            "crate::dispatch_profile::DispatchProfile::is_latency_bound",
            "crate::dispatch_profile::DispatchProfile::use_mailbox_routing",
            "crate::dispatch_profile::DispatchProfile::deque_tier_hint",
        ],
    ),
    ("HwClass", &["crate::foundation::HwClass"]),
    (
        "JobPlan",
        &[
            "crate::sched::plan::JobPlan",
            "crate::sched::plan::JobPlan::new",
            "crate::sched::plan::JobPlan::bare",
            "crate::sched::plan::JobPlan::set_profile",
            "crate::sched::plan::JobPlan::with_smt",
            "crate::sched::plan::JobPlan::in_background",
            "crate::sched::plan::JobPlan::with_hw_class",
            "crate::sched::plan::JobPlan::with_variant",
            "crate::sched::plan::JobPlan::with_numa_hint",
            "crate::sched::plan::JobPlan::with_leaf_shape",
            "crate::sched::plan::JobPlan::with_estimated_per_item_ns",
            "crate::sched::plan::JobPlan::with_task_overhead_ns",
            "crate::sched::plan::JobPlan::with_task_span_ns",
            "crate::sched::plan::JobPlan::with_effective_task_count",
            "crate::sched::plan::JobPlan::with_k_inner_log2",
            "crate::sched::plan::JobPlan::with_cost_ns_per_elem",
            "crate::sched::plan::JobPlan::with_spin_before_yield_ns",
            "crate::sched::plan::JobPlan::with_oversubscription_log2",
            "crate::sched::plan::JobPlan::with_bisect_variant",
            "crate::sched::plan::JobPlan::with_deque_tier_hint",
            "crate::sched::plan::JobPlan::with_mailbox_routing",
            "crate::sched::plan::JobPlan::with_cooperative_routing",
            "crate::sched::plan::JobPlan::with_workload_shape",
            "crate::sched::plan::JobPlan::with_workers",
        ],
    ),
    ("KernelHandle", &["crate::backend::KernelHandle"]),
    ("LeafShape", &["crate::sched::adaptive_profile::LeafShape"]),
    (
        "ResolvedPlan",
        &[
            "crate::sched::plan::JobPlan::resolved_workers",
            "crate::sched::plan::JobPlan::caller_pinned",
            "crate::sched::plan::JobPlan::effective_use_smt",
            "crate::sched::plan::JobPlan::effective_ns_per_elem",
            "crate::sched::plan::JobPlan::effective_oversubscription_log2",
            "crate::sched::plan::JobPlan::effective_leaves_per_worker",
            "crate::sched::plan::JobPlan::effective_spin_before_yield_ns",
            "crate::sched::plan::JobPlan::estimated_total_ns",
            "crate::sched::plan::JobPlan::k_inner_lanes",
            "crate::sched::plan::JobPlan::optimal_chunk_count",
            "crate::sched::plan::JobPlan::pick_backend",
            "crate::sched::plan::pick_tier",
        ],
    ),
    ("SchedTier", &["crate::foundation::SchedTier"]),
    (
        "StopFlag",
        &["crate::sched::par_iter::in_background_scope_until"],
    ),
    ("Variant", &["crate::foundation::Variant"]),
    ("WorkloadClass", &["crate::sched::adaptive_profile::WorkloadClass"]),
    (
        "backend.tpu_jax.TpuJaxBackend",
        &[
            "crate::backend::tpu_jax::TpuJaxBackend",
            "crate::backend::tpu_jax::TpuJaxBackend::new",
            "crate::backend::tpu_jax::TpuJaxBackend::with_device",
            "crate::backend::tpu_jax::TpuJaxBackend::devices",
            "crate::backend::tpu_jax::TpuJaxBackend::call",
            "crate::backend::tpu_jax::JaxArray",
            "crate::backend::tpu_jax::JaxArray::from_slice",
            "crate::backend::tpu_jax::JaxArray::with_shape",
            "crate::backend::tpu_jax::JaxArray::from_number",
            "crate::backend::tpu_jax::JaxArray::from_bytes",
            "crate::backend::tpu_jax::JaxArray::dtype",
            "crate::backend::tpu_jax::JaxArray::shape",
            "crate::backend::tpu_jax::JaxArray::to_vec",
            "crate::backend::tpu_jax::JaxArray::as_bytes",
            "crate::backend::tpu_jax::JaxNumber",
        ],
    ),
    (
        "backend.tpu_jax.replies_unclaimed",
        &["crate::backend::tpu_jax::replies_unclaimed"],
    ),
    (
        "backend.wasm.WasmBackend",
        &[
            "crate::backend::wasm::WasmBackend",
            "crate::backend::wasm::WasmBackend::new",
            "crate::backend::wasm::WasmBackend::with_device",
            "crate::backend::wasm::WasmBackend::call",
            "crate::backend::wasm::WasmBackend::signature",
            "crate::backend::wasm::WasmBackend::instance",
            "crate::backend::wasm::WasmArray",
            "crate::backend::wasm::WasmArray::from_numbers",
            "crate::backend::wasm::WasmArray::len",
            "crate::backend::wasm::WasmArray::is_empty",
            "crate::backend::wasm::WasmReturn",
            "crate::backend::wasm::WasmValue",
        ],
    ),
    (
        "backend.wasm.WasmInstance",
        &[
            "crate::backend::wasm::WasmInstance",
            "crate::backend::wasm::WasmInstance::call",
            "crate::backend::wasm::WasmInstance::signature",
            "crate::backend::wasm::WasmInstance::memory_bytes",
            "crate::backend::wasm::WasmInstance::write",
            "crate::backend::wasm::WasmInstance::read",
        ],
    ),
    ("backend.wasm.WasmSignature", &["crate::backend::wasm::WasmSignature"]),
    ("backend.wasm.WasmType", &["crate::backend::wasm::WasmType"]),
    (
        "background_scope",
        &[
            "crate::sched::par_iter::in_background_scope",
            "crate::sched::par_iter::in_background_scope_until",
        ],
    ),
    ("kernels.AnswerKind", &["crate::kernels::AnswerKind"]),
    ("kernels.BlockError", &["crate::kernels::BlockError"]),
    ("kernels.BlockState", &["crate::kernels::BlockState"]),
    ("kernels.DESCRIPTORS", &["crate::kernels::DESCRIPTORS"]),
    (
        "kernels.Element",
        &[
            "crate::kernels::Element",
            "crate::kernels::Element::new",
            "crate::kernels::Element::apply",
            "crate::kernels::Element::apply_slice",
        ],
    ),
    ("kernels.FileHash", &["crate::kernels::FileHash"]),
    ("kernels.FileMatch", &["crate::kernels::FileMatch"]),
    ("kernels.FileMeasure", &["crate::kernels::FileMeasure"]),
    ("kernels.FileRows", &["crate::kernels::Refusal"]),
    (
        "kernels.HashCheck",
        &["crate::kernels::HashCheck", "crate::kernels::HashChecked"],
    ),
    (
        "kernels.Histogram",
        &["crate::kernels::Histogram", "crate::kernels::Histogram::bins"],
    ),
    ("kernels.HistogramBin", &["crate::kernels::HistogramBin"]),
    ("kernels.InputKind", &["crate::kernels::InputKind"]),
    ("kernels.Job", &["crate::kernels::Job"]),
    ("kernels.KernelDescriptor", &["crate::kernels::KernelDescriptor"]),
    ("kernels.MapOp", &["crate::kernels::MapOp"]),
    ("kernels.ParamDescriptor", &["crate::kernels::ParamDescriptor"]),
    (
        "kernels.ParamType",
        &["crate::kernels::ParamType", "crate::kernels::ParamType::clr"],
    ),
    ("kernels.REVISION", &["crate::kernels::REVISION"]),
    ("kernels.ReduceOp", &["crate::kernels::ReduceOp"]),
    ("kernels.Reduction", &["crate::kernels::Reduction"]),
    ("kernels.Refusal", &["crate::kernels::Refusal"]),
    (
        "kernels.RefusalId",
        &["crate::kernels::RefusalId", "crate::kernels::RefusalId::as_str"],
    ),
    ("kernels.TextMatch", &["crate::kernels::TextMatch"]),
    ("kernels.TextMeasure", &["crate::kernels::TextMeasure"]),
    ("kernels.TextTransform", &["crate::kernels::TextTransform"]),
    ("kernels.ZipOp", &["crate::kernels::ZipOp"]),
    ("kernels.descriptor_for", &["crate::kernels::descriptor_for"]),
    (
        "kernels.dot_product",
        &["crate::kernels::dot_product", "crate::kernels::DotProductJob"],
    ),
    (
        "kernels.dot_product_job",
        &["crate::kernels::dot_product", "crate::kernels::DotProductJob"],
    ),
    ("kernels.drive_serial", &["crate::kernels::drive_serial"]),
    (
        "kernels.file_byte",
        &["crate::kernels::file_byte", "crate::kernels::FileByteJob"],
    ),
    (
        "kernels.file_byte_job",
        &["crate::kernels::file_byte", "crate::kernels::FileByteJob"],
    ),
    (
        "kernels.file_hash",
        &[
            "crate::kernels::file_hash",
            "crate::kernels::FileHashJob",
            "crate::sched::io_pool::global_io_pool",
            "crate::sched::io_pool::IoPool::submit",
        ],
    ),
    (
        "kernels.file_hash_check",
        &[
            "crate::kernels::file_hash_check",
            "crate::kernels::FileHashCheckJob",
        ],
    ),
    (
        "kernels.file_hash_check_job",
        &[
            "crate::kernels::file_hash_check",
            "crate::kernels::FileHashCheckJob",
        ],
    ),
    (
        "kernels.file_hash_job",
        &["crate::kernels::file_hash", "crate::kernels::FileHashJob"],
    ),
    (
        "kernels.file_hash_streamed",
        &["crate::kernels::file_hash_streamed"],
    ),
    (
        "kernels.file_line",
        &["crate::kernels::file_line", "crate::kernels::FileLineJob"],
    ),
    (
        "kernels.file_line_job",
        &["crate::kernels::file_line", "crate::kernels::FileLineJob"],
    ),
    (
        "kernels.histogram",
        &["crate::kernels::histogram", "crate::kernels::HistogramJob"],
    ),
    (
        "kernels.histogram_job",
        &["crate::kernels::histogram", "crate::kernels::HistogramJob"],
    ),
    (
        "kernels.map",
        &[
            "crate::kernels::map",
            "crate::kernels::MapOperands",
            "crate::kernels::MapJob",
            "crate::sched::run_job",
            "crate::sched::run_job_from",
            "crate::kernels::drive",
            "crate::kernels::Job",
            "crate::kernels::Refusal",
            "crate::kernels::RefusalId",
            "crate::kernels::BlockError",
        ],
    ),
    (
        "kernels.map_into",
        &["crate::kernels::map", "crate::kernels::MapJob"],
    ),
    (
        "kernels.map_into_job",
        &["crate::kernels::map", "crate::kernels::MapJob"],
    ),
    (
        "kernels.map_job",
        &["crate::kernels::map", "crate::kernels::MapJob"],
    ),
    (
        "kernels.prefix_sum",
        &["crate::kernels::prefix_sum", "crate::kernels::PrefixSumJob"],
    ),
    (
        "kernels.prefix_sum_into",
        &["crate::kernels::prefix_sum", "crate::kernels::PrefixSumJob"],
    ),
    (
        "kernels.prefix_sum_into_job",
        &["crate::kernels::prefix_sum", "crate::kernels::PrefixSumJob"],
    ),
    (
        "kernels.prefix_sum_job",
        &["crate::kernels::prefix_sum", "crate::kernels::PrefixSumJob"],
    ),
    (
        "kernels.reduce",
        &["crate::kernels::reduce", "crate::kernels::ReduceJob"],
    ),
    (
        "kernels.reduce_job",
        &["crate::kernels::reduce", "crate::kernels::ReduceJob"],
    ),
    ("kernels.refusal_tally", &["crate::kernels::refusal_tally"]),
    (
        "kernels.search_file",
        &["crate::kernels::search_file", "crate::kernels::SearchFileJob"],
    ),
    (
        "kernels.search_file_job",
        &["crate::kernels::search_file", "crate::kernels::SearchFileJob"],
    ),
    (
        "kernels.search_text",
        &["crate::kernels::search_text", "crate::kernels::SearchTextJob"],
    ),
    (
        "kernels.search_text_job",
        &["crate::kernels::search_text", "crate::kernels::SearchTextJob"],
    ),
    (
        "kernels.sort",
        &["crate::kernels::sort", "crate::kernels::SortJob"],
    ),
    (
        "kernels.sort_job",
        &["crate::kernels::sort", "crate::kernels::SortJob"],
    ),
    (
        "kernels.split_text",
        &["crate::kernels::split_text", "crate::kernels::SplitTextJob"],
    ),
    (
        "kernels.split_text_job",
        &["crate::kernels::split_text", "crate::kernels::SplitTextJob"],
    ),
    (
        "kernels.text_count",
        &["crate::kernels::text_count", "crate::kernels::TextCountJob"],
    ),
    (
        "kernels.text_count_job",
        &["crate::kernels::text_count", "crate::kernels::TextCountJob"],
    ),
    (
        "kernels.update_text",
        &["crate::kernels::update_text", "crate::kernels::UpdateTextJob"],
    ),
    (
        "kernels.update_text_job",
        &["crate::kernels::update_text", "crate::kernels::UpdateTextJob"],
    ),
    ("kernels.zip", &["crate::kernels::zip", "crate::kernels::ZipJob"]),
    (
        "kernels.zip_into",
        &["crate::kernels::zip", "crate::kernels::ZipJob"],
    ),
    (
        "kernels.zip_into_job",
        &["crate::kernels::zip", "crate::kernels::ZipJob"],
    ),
    ("kernels.zip_job", &["crate::kernels::zip", "crate::kernels::ZipJob"]),
    ("reset_spin_stats", &["crate::sched::reset_spin_stats"]),
    (
        "sched.adaptive_cooperative.CooperativeRouting",
        &["crate::sched::adaptive_cooperative::CooperativeRouting"],
    ),
    (
        "sched.adaptive_variant_routing.VariantRouting",
        &["crate::sched::adaptive_variant_routing::VariantRouting"],
    ),
    ("sched.deque_tier.DequeTier", &["crate::sched::deque_tier::DequeTier"]),
    ("sched.levers.ServePolicy", &["crate::sched::levers::ServePolicy"]),
    (
        "sched.oversubscription.LONG_YIELD",
        &["crate::sched::oversubscription::LONG_YIELD"],
    ),
    (
        "sched.oversubscription.WINDOW",
        &["crate::sched::oversubscription::WINDOW"],
    ),
    (
        "sched.oversubscription.YIELD_BUCKETS",
        &["crate::sched::oversubscription::YIELD_BUCKETS"],
    ),
    ("sched.levers.allowed_width", &["crate::sched::levers::allowed_width"]),
    (
        "sched.levers.backend_spin_monitor",
        &["crate::sched::levers::backend_spin_monitor"],
    ),
    ("sched.levers.batch_weight", &["crate::sched::levers::batch_weight"]),
    (
        "sched.levers.calibration_refusal",
        &["crate::sched::levers::calibration_refusal"],
    ),
    ("sched.levers.describe", &["crate::sched::levers::describe"]),
    ("sched.levers.join_park", &["crate::sched::levers::join_park"]),
    (
        "sched.levers.join_park_oversubscribed",
        &["crate::sched::levers::join_park_oversubscribed"],
    ),
    (
        "sched.levers.kernel_phase_sites",
        &["crate::sched::levers::kernel_phase_sites"],
    ),
    ("sched.levers.latch_monitor", &["crate::sched::levers::latch_monitor"]),
    (
        "sched.levers.occupancy_floor_per_mille",
        &["crate::sched::levers::occupancy_floor_per_mille"],
    ),
    ("sched.levers.oncore_spread", &["crate::sched::levers::oncore_spread"]),
    ("sched.levers.serve_policy", &["crate::sched::levers::serve_policy"]),
    ("sched.levers.slot_park_now", &["crate::sched::levers::slot_park_now"]),
    ("sched.levers.smt_from_window", &["crate::sched::levers::smt_from_window"]),
    ("sched.levers.spin_monitor", &["crate::sched::levers::spin_monitor"]),
    (
        "sched.levers.wasm_local_store",
        &["crate::sched::levers::wasm_local_store"],
    ),
    (
        "sched.numa_latency.CALIBRATION_BUDGET",
        &["crate::sched::numa_latency::CALIBRATION_BUDGET"],
    ),
    (
        "sched.numa_latency.DEFAULT_PING_PONG_ITERS",
        &["crate::sched::numa_latency::DEFAULT_PING_PONG_ITERS"],
    ),
    (
        "sched.numa_latency.MAX_PING_PONG_ITERS",
        &["crate::sched::numa_latency::MAX_PING_PONG_ITERS"],
    ),
    (
        "sched.numa_latency.MIN_PING_PONG_ITERS",
        &["crate::sched::numa_latency::MIN_PING_PONG_ITERS"],
    ),
    (
        "sched.numa_latency.TopologyLatencyTable",
        &[
            "crate::sched::numa_latency::TopologyLatencyTable",
            "crate::sched::numa_latency::TopologyLatencyTable::n",
            "crate::sched::numa_latency::TopologyLatencyTable::latency_ns",
            "crate::sched::numa_latency::TopologyLatencyTable::mean_offdiag_ns",
            "crate::sched::numa_latency::TopologyLatencyTable::min_offdiag_ns",
            "crate::sched::numa_latency::TopologyLatencyTable::max_offdiag_ns",
            "crate::sched::numa_latency::TopologyLatencyTable::format_as_matrix",
        ],
    ),
    (
        "sched.numa_latency.calibrate_table",
        &["crate::sched::numa_latency::calibrate_table"],
    ),
    (
        "sched.numa_latency.topology_latency_table",
        &["crate::sched::numa_latency::topology_latency_table"],
    ),
    ("sched.occupancy.NoReading", &["crate::sched::occupancy::NoReading"]),
    (
        "sched.occupancy.OccupancySample",
        &[
            "crate::sched::occupancy::OccupancySample",
            "crate::sched::occupancy::OccupancySample::percent",
            "crate::sched::occupancy::OccupancySample::per_mille",
        ],
    ),
    (
        "sched.occupancy.OccupancyWindow",
        &[
            "crate::sched::occupancy::OccupancyWindow",
            "crate::sched::occupancy::OccupancyWindow::start",
            "crate::sched::occupancy::OccupancyWindow::sample",
        ],
    ),
    (
        "sched.occupancy.ThreadTicks",
        &[
            "crate::sched::occupancy::ThreadTicks",
            "crate::sched::occupancy::ThreadTicks::ticks",
        ],
    ),
    (
        "sched.occupancy.thread_on_core_ticks",
        &["crate::sched::occupancy::thread_on_core_ticks"],
    ),
    ("sched.plan.kband_for", &["crate::sched::plan::kband_for"]),
    (
        "sched.sleep.Parker",
        &[
            "crate::sched::sleep::Parker",
            "crate::sched::sleep::Parker::new",
            "crate::sched::sleep::Parker::with_strategy",
            "crate::sched::sleep::Parker::wait_strategy",
            "crate::sched::sleep::Parker::park_until",
            "crate::sched::sleep::Parker::unpark",
            "crate::sched::sleep::Parker::shutdown",
            "crate::sched::sleep::Parker::is_shutdown",
        ],
    ),
    (
        "sched.sleep.WaitController",
        &[
            "crate::sched::sleep::WaitController",
            "crate::sched::sleep::WaitController::report",
        ],
    ),
    (
        "sched.sleep.WaitControllerReport",
        &["crate::sched::sleep::WaitControllerReport"],
    ),
    (
        "sched.sleep.WaitStrategy",
        &[
            "crate::sched::sleep::WaitStrategy",
            "crate::sched::sleep::WaitStrategy::baseline",
            "crate::sched::sleep::WaitStrategy::pick",
        ],
    ),
    ("sched.sleep.monitor_doubts", &["crate::sched::sleep::monitor_doubts"]),
    (
        "sched.sleep.monitor_wait_held",
        &["crate::sched::sleep::monitor_wait_held"],
    ),
    ("sched.sleep.wait_controller", &["crate::sched::sleep::wait_controller"]),
    ("sched.spin_adaptive", &["crate::sched::spin_adaptive"]),
    (
        "sched.split_observer.AUTO_CLASSIFY_QUANTUM",
        &["crate::sched::split_observer::AUTO_CLASSIFY_QUANTUM"],
    ),
    (
        "sched.split_observer.LeafStats",
        &["crate::sched::split_observer::LeafStats"],
    ),
    (
        "sched.split_observer.leaf_cv_squared_per_mille",
        &["crate::sched::split_observer::leaf_cv_squared_per_mille"],
    ),
    (
        "sched.split_observer.observed_mean_leaf_ns",
        &["crate::sched::split_observer::observed_mean_leaf_ns"],
    ),
    (
        "sched.split_observer.observed_per_item_ns",
        &["crate::sched::split_observer::observed_per_item_ns"],
    ),
    (
        "sched.split_observer.per_item_cv_squared_per_mille",
        &["crate::sched::split_observer::per_item_cv_squared_per_mille"],
    ),
    (
        "sched.split_observer.reset_leaf_stats",
        &["crate::sched::split_observer::reset_leaf_stats"],
    ),
    (
        "sched.split_observer.set_split_multiplier",
        &["crate::sched::split_observer::set_split_multiplier"],
    ),
    (
        "sched.split_observer.snapshot_leaf_stats",
        &["crate::sched::split_observer::snapshot_leaf_stats"],
    ),
    (
        "sched.split_observer.spawn_observer",
        &["crate::sched::split_observer::spawn_observer"],
    ),
    (
        "sched.split_observer.split_multiplier",
        &["crate::sched::split_observer::split_multiplier"],
    ),
    (
        "sched.trace.TIMESTAMP_IS_CYCLES",
        &["crate::sched::trace::TIMESTAMP_IS_CYCLES"],
    ),
    ("sched.trace.TraceEvent", &["crate::sched::trace::TraceEvent"]),
    ("sched.trace.TraceRecord", &["crate::sched::trace::TraceRecord"]),
    (
        "sched.trace.clear_worker_flush_request",
        &["crate::sched::trace::clear_worker_flush_request"],
    ),
    ("sched.trace.dump_to_stderr", &["crate::sched::trace::dump_to_stderr"]),
    (
        "sched.trace.flush_with_label",
        &["crate::sched::trace::flush_with_label"],
    ),
    ("sched.trace.is_enabled", &["crate::sched::trace::is_enabled"]),
    (
        "sched.trace.request_worker_flush",
        &["crate::sched::trace::request_worker_flush"],
    ),
    (
        "sched.trace.reset_current_thread",
        &["crate::sched::trace::reset_current_thread"],
    ),
    ("sched.trace.set_enabled", &["crate::sched::trace::set_enabled"]),
    (
        "sched.trace.snapshot_current_thread",
        &["crate::sched::trace::snapshot_current_thread"],
    ),
    (
        "sched.trace.worker_flushes_done",
        &["crate::sched::trace::worker_flushes_done"],
    ),
    (
        "sched.workload_shape.WorkloadShape",
        &["crate::sched::workload_shape::WorkloadShape"],
    ),
    ("set_spin_adaptive", &["crate::sched::set_spin_adaptive"]),
    ("set_spin_window", &["crate::sched::set_spin_window"]),
    ("spin_adapt_decisions", &["crate::sched::spin_adapt_decisions"]),
    ("spin_window", &["crate::sched::spin_window"]),
    (
        "total_backend_monitor_arms",
        &["crate::sched::sleep::total_backend_monitor_arms"],
    ),
    (
        "total_backend_monitor_waits",
        &["crate::sched::sleep::total_backend_monitor_waits"],
    ),
    ("total_idle_yields", &["crate::sched::total_idle_yields"]),
    ("total_join_parks", &["crate::sched::arena::total_join_parks"]),
    (
        "total_latch_monitor_arms",
        &["crate::sched::sleep::total_latch_monitor_arms"],
    ),
    (
        "total_latch_monitor_waits",
        &["crate::sched::sleep::total_latch_monitor_waits"],
    ),
    (
        "total_long_yields",
        &["crate::sched::oversubscription::total_long_yields"],
    ),
    ("total_monitor_rounds", &["crate::sched::total_monitor_rounds"]),
    ("total_park_events", &["crate::sched::total_park_events"]),
    ("total_rescue_events", &["crate::sched::total_rescue_events"]),
    ("total_self_rescues", &["crate::sched::total_self_rescues"]),
    (
        "total_sleepless_backoffs",
        &["crate::sched::total_sleepless_backoffs"],
    ),
    (
        "yield_histogram",
        &["crate::sched::oversubscription::yield_histogram"],
    ),
];

/// Adds `__binds__`, the table as a dictionary from each exported name to
/// the list of crate items it reaches.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let table = PyDict::new(root.py());
    for (name, paths) in BINDS {
        table.set_item(*name, paths.to_vec())?;
    }
    root.add("__binds__", table)
}
