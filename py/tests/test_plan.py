"""JobPlan, as the crate builds and resolves it."""

import pytest

import flynnel
from flynnel.sched.adaptive_cooperative import CooperativeRouting
from flynnel.sched.deque_tier import DequeTier
from flynnel.sched.plan import kband_for
from flynnel.sched.workload_shape import WorkloadShape


def test_a_plan_keeps_what_it_was_built_with():
    plan = flynnel.JobPlan(8, 100_000, smt=True, workers=4, variant=flynnel.Variant.Faithful)
    assert (plan.k_outer, plan.batch_size, plan.smt, plan.workers) == (8, 100_000, True, 4)
    assert plan.variant == flynnel.Variant.Faithful
    assert plan.profile is None
    assert plan.bare is False
    assert plan.background is False


def test_every_option_reads_back_as_it_was_given():
    options = {
        "profile": flynnel.DispatchProfile.Streaming,
        "smt": True,
        "background": True,
        "workers": 3,
        "numa_hint": 0,
        "hw_class": flynnel.HwClass.Scalar,
        "variant": flynnel.Variant.Fast,
        "leaf_shape": flynnel.LeafShape.Streaming,
        "per_item_ns": 40,
        "task_overhead_ns": 900,
        "task_span_ns": 5000,
        "effective_task_count": 64,
        "k_inner_log2": 2,
        "cost_ns_per_elem": 12,
        "spin_before_yield_ns": 2000,
        "oversubscription_log2": 1,
        "bisect_variant": flynnel.BisectVariant.RayonStyleReplenish,
        "deque_tier_hint": DequeTier.IntraCcx,
        "mailbox_routing": False,
        "cooperative_routing": CooperativeRouting.ForceTree,
        "shape": WorkloadShape.WorkSteal,
        "shape_consumers": 4,
        "shape_batch_size": 64,
    }
    plan = flynnel.JobPlan(10, 1024, **options)
    for name, value in options.items():
        assert getattr(plan, name) == value, name


def test_each_shape_takes_the_numbers_it_needs():
    assert flynnel.JobPlan(8, 1000, shape=WorkloadShape.Streaming).shape == WorkloadShape.Streaming
    assert flynnel.JobPlan(8, 1000, shape=WorkloadShape.ProducerFast, shape_burst=4).shape_burst == 4
    assert flynnel.JobPlan(8, 1000, shape=WorkloadShape.Cooperative, shape_cores=4).shape_cores == 4
    assert (
        flynnel.JobPlan(8, 1000, shape=WorkloadShape.VariantRace, shape_variants=3).shape_variants
        == 3
    )


@pytest.mark.parametrize(
    "shape, missing",
    [
        (WorkloadShape.ProducerFast, "shape_burst"),
        (WorkloadShape.WorkSteal, "shape_consumers"),
        (WorkloadShape.Cooperative, "shape_cores"),
        (WorkloadShape.VariantRace, "shape_variants"),
    ],
)
def test_a_shape_without_its_numbers_is_refused(shape, missing):
    with pytest.raises(ValueError, match=missing):
        flynnel.JobPlan(8, 1000, shape=shape)


def test_bare_with_a_profile_is_refused():
    with pytest.raises(ValueError, match="bare and profile"):
        flynnel.JobPlan(8, 1000, bare=True, profile=flynnel.DispatchProfile.Streaming)


def test_zero_workers_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        flynnel.JobPlan(8, 1000, workers=0)


def test_an_option_the_plan_does_not_have_is_refused():
    with pytest.raises(TypeError, match="no option named"):
        flynnel.JobPlan(8, 1000, wrokers=4)


def test_replace_changes_only_what_it_is_given():
    plan = flynnel.JobPlan(8, 1000, workers=4, smt=True)
    changed = plan.replace(variant=flynnel.Variant.Faithful, workers=2)
    assert (changed.workers, changed.smt, changed.variant) == (2, True, flynnel.Variant.Faithful)
    assert (plan.workers, plan.variant) == (4, None)


def test_replace_clears_an_option_given_none():
    assert flynnel.JobPlan(8, 1000, workers=4).replace(workers=None).workers is None


def test_replace_refuses_what_the_constructor_refuses():
    with pytest.raises(ValueError, match="at least one"):
        flynnel.JobPlan(8, 1000).replace(workers=0)


def test_plans_compare_by_value():
    assert flynnel.JobPlan(8, 1000, smt=True) == flynnel.JobPlan(8, 1000, smt=True)
    assert flynnel.JobPlan(8, 1000, smt=True) != flynnel.JobPlan(8, 1000)


def test_a_resolution_answers_for_this_host():
    resolved = flynnel.JobPlan(12, 1 << 20).resolve()
    assert (resolved.k_outer, resolved.batch_size) == (12, 1 << 20)
    assert resolved.resolved_workers >= 1
    assert isinstance(resolved.tier, flynnel.SchedTier)
    assert isinstance(resolved.variant, flynnel.Variant)
    assert isinstance(resolved.hw_class, flynnel.HwClass)
    assert isinstance(resolved.leaf_shape, flynnel.LeafShape)
    assert resolved.caller_pinned is False
    assert resolved.profile_explicit is False
    assert resolved.backend
    assert resolved.k_inner_lanes >= 1
    assert resolved.effective_leaves_per_worker >= 1
    assert resolved.effective_oversubscription_log2 >= 0
    assert resolved.effective_spin_before_yield_ns >= 0
    assert isinstance(resolved.effective_use_smt, bool)
    assert isinstance(resolved.use_mailbox_routing, bool)
    assert resolved.effective_ns_per_elem is None or resolved.effective_ns_per_elem >= 0
    hint = resolved.deque_tier_hint
    assert hint is None or isinstance(hint, DequeTier)


def test_a_pinned_worker_count_is_what_resolves():
    assert flynnel.JobPlan(12, 1 << 20, workers=2).resolve().resolved_workers == 2


def test_caller_pinned_means_the_caller_pinned_the_tuning():
    assert flynnel.JobPlan(12, 1 << 20, workers=2).resolve().caller_pinned is False
    shaped = flynnel.JobPlan(12, 1 << 20, leaf_shape=flynnel.LeafShape.Streaming)
    assert shaped.resolve().caller_pinned is True
    assert flynnel.JobPlan(12, 1 << 20, per_item_ns=40).resolve().caller_pinned is True


def test_a_named_profile_is_explicit_on_the_resolution():
    plan = flynnel.JobPlan(12, 1 << 20, profile=flynnel.DispatchProfile.Streaming)
    assert plan.resolve().profile_explicit is True


def test_the_leaf_width_model_solves_only_with_both_costs():
    both = flynnel.JobPlan(16, 1 << 16, bare=True, per_item_ns=50, task_overhead_ns=2000).resolve()
    assert both.optimal_chunk_count is not None
    assert both.estimated_total_ns is not None
    one = flynnel.JobPlan(16, 1 << 16, bare=True, per_item_ns=50).resolve()
    assert one.optimal_chunk_count is None


def test_kband_for_answers_a_tier_for_every_band():
    tiers = [kband_for(k) for k in range(15)]
    assert all(isinstance(tier, flynnel.SchedTier) for tier in tiers)
    assert tiers[0] == flynnel.SchedTier.Inline


def test_each_dispatch_profile_carries_its_defaults():
    profile = flynnel.DispatchProfile
    assert profile.LatencyBound.is_latency_bound() is True
    assert profile.PortBound.is_latency_bound() is False
    assert profile.LatencyBound.default_oversubscription_log2() == 2
    assert profile.PortBound.default_oversubscription_log2() == 1
    assert profile.Streaming.default_oversubscription_log2() == 1
    assert profile.MemoryBound.default_oversubscription_log2() == 1
    assert profile.Unspecified.default_oversubscription_log2() == 1
    assert profile.Unspecified.default_ns_per_elem() is None
    for each in (profile.LatencyBound, profile.PortBound, profile.MemoryBound, profile.Streaming,
                 profile.Unspecified):
        assert isinstance(each.use_mailbox_routing(), bool)
        hint = each.deque_tier_hint()
        assert hint is None or isinstance(hint, DequeTier)


def test_enums_compare_hash_and_read_as_integers():
    assert flynnel.Variant.Correct == flynnel.Variant.Correct
    assert flynnel.Variant.Correct != flynnel.Variant.Fast
    assert len({flynnel.HwClass.Scalar, flynnel.HwClass.Scalar, flynnel.HwClass.Avx2}) == 2
    assert int(flynnel.SchedTier.Inline) == 0
