"""The inter-core sync-latency table: one-way latencies between the host's
cores, measured fresh or read as the process-wide table."""

import sys
from datetime import timedelta

from flynnel.sched import numa_latency
from flynnel.sched.numa_latency import TopologyLatencyTable

# Hosts whose core list the crate pins to, so a table is measured there.
PINS = sys.platform in ("win32", "linux")


def check_table(table, iters):
    """Checks what every table returns, whatever this host measured."""
    assert isinstance(table, TopologyLatencyTable)
    n = table.n()
    assert n >= 1
    assert table.iters == iters
    assert table.calibration_wall_ns > 0
    for core in range(n):
        assert table.latency_ns(core, core) == 0
    assert table.latency_ns(0, n) == 0
    if n >= 2:
        assert table.latency_ns(0, 1) == table.latency_ns(1, 0)
        low, high = table.min_offdiag_ns(), table.max_offdiag_ns()
        assert low <= high
        assert 0.0 <= table.mean_offdiag_ns() <= high
    assert table.format_as_matrix().startswith(f"TopologyLatencyTable n={n} iters={iters}")
    assert repr(table) == f"TopologyLatencyTable(n={n}, iters={iters})"


def test_the_iteration_bounds_contain_the_default():
    assert (
        numa_latency.MIN_PING_PONG_ITERS
        <= numa_latency.DEFAULT_PING_PONG_ITERS
        <= numa_latency.MAX_PING_PONG_ITERS
    )


def test_the_calibration_budget_is_a_duration():
    assert isinstance(numa_latency.CALIBRATION_BUDGET, timedelta)
    assert numa_latency.CALIBRATION_BUDGET > timedelta(0)


def test_a_fresh_table_has_a_latency_for_every_pair():
    table = numa_latency.calibrate_table(numa_latency.MIN_PING_PONG_ITERS)
    if PINS:
        assert table is not None
    if table is not None:
        check_table(table, numa_latency.MIN_PING_PONG_ITERS)


def test_the_process_table_is_measured_once_and_stored():
    first = numa_latency.topology_latency_table()
    second = numa_latency.topology_latency_table()
    if PINS:
        assert first is not None
    if first is not None:
        check_table(first, numa_latency.DEFAULT_PING_PONG_ITERS)
        assert second.calibration_wall_ns == first.calibration_wall_ns
        assert second.format_as_matrix() == first.format_as_matrix()
