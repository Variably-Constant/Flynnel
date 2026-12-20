"""The scheduler's switches, each read once from its environment
variable."""

import os
import subprocess
import sys

from flynnel.sched import levers

SWITCHES = [
    "oncore_spread",
    "batch_weight",
    "wasm_local_store",
    "latch_monitor",
    "backend_spin_monitor",
    "kernel_phase_sites",
    "slot_park_now",
    "join_park",
    "join_park_oversubscribed",
    "spin_monitor",
    "smt_from_window",
    "allowed_width",
    "calibration_refusal",
]


def test_every_switch_answers_a_bool():
    for name in SWITCHES:
        assert isinstance(getattr(levers, name)(), bool), name
    assert isinstance(levers.occupancy_floor_per_mille(), int)


def test_the_serve_policy_names_its_kind():
    policy = levers.serve_policy()
    assert policy.kind in {"Spread", "Any", "Occupancy", "SpreadAt"}
    assert (policy.bound is None) == (policy.kind != "SpreadAt")
    assert policy == levers.serve_policy()
    assert repr(policy).startswith("ServePolicy(")


def test_describe_names_every_switch_on_one_line():
    line = levers.describe()
    assert "\n" not in line
    for name in ("oncore_spread=", "batch_weight=", "calibration_refusal="):
        assert name in line


def read_in_a_child(settings, expression):
    """`expression` over flynnel.sched.levers in a fresh interpreter whose
    environment carries `settings` and no other lever variable, since a
    switch is read once in a process."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLYNNEL_LEVER_")}
    env.update(settings)
    done = subprocess.run(
        [sys.executable, "-I", "-c", f"from flynnel.sched import levers; print({expression})"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout.strip()


def test_a_switch_off_by_default_reads_the_value_its_variable_names():
    assert read_in_a_child({"FLYNNEL_LEVER_JOIN_PARK": "1"}, "levers.join_park()") == "True"
    assert read_in_a_child({"FLYNNEL_LEVER_JOIN_PARK": "0"}, "levers.join_park()") == "False"


def test_a_switch_on_by_default_is_turned_off_by_zero():
    assert read_in_a_child({"FLYNNEL_LEVER_ALLOWED_WIDTH": "0"}, "levers.allowed_width()") == "False"
    assert read_in_a_child({"FLYNNEL_LEVER_ALLOWED_WIDTH": "1"}, "levers.allowed_width()") == "True"
