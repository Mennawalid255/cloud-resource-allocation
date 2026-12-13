import pytest

from scheduler.evaluation import metrics as m

VMS = [
    {"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.05},
    {"id": "VM2", "mips": 500, "ram": 4, "cost_per_sec": 0.02},
]
TASKS = [
    {"id": "T1", "length": 1000, "memory": 2, "arrival_time": 0, "priority": 1, "deadline": 5},
    {"id": "T2", "length": 2000, "memory": 2, "arrival_time": 0, "priority": 1, "deadline": 3},
    {"id": "T3", "length": 500, "memory": 1, "arrival_time": 1, "priority": 1, "deadline": 10},
]
ALLOC = {"T1": "VM1", "T2": "VM2", "T3": "VM1"}


@pytest.fixture
def sim():
    return m.simulate(TASKS, VMS, ALLOC)


def test_makespan(sim):
    assert m.makespan(sim) == pytest.approx(4.0)


def test_total_cost(sim):
    assert m.total_cost(sim) == pytest.approx(0.155)


def test_avg_response_time(sim):
    assert m.avg_response_time(sim) == pytest.approx(5.5 / 3, abs=1e-3)


def test_utilization(sim):
    util = m.vm_utilization(sim)
    assert util["VM1"] == pytest.approx(0.375)
    assert util["VM2"] == pytest.approx(1.0)
    assert m.avg_utilization(sim) == pytest.approx(0.6875)


def test_throughput(sim):
    assert m.throughput(sim) == pytest.approx(0.75)


def test_sla(sim):
    assert m.sla_violations(sim) == 1
    assert m.sla_violation_rate(sim) == pytest.approx(100 / 3)


def test_evaluate_returns_all_metrics():
    r = m.evaluate(TASKS, VMS, ALLOC)
    assert set(r) == {
        "makespan", "total_cost", "avg_response_time", "avg_utilization",
        "throughput", "sla_violations", "sla_violation_rate",
    }
    assert r["makespan"] == pytest.approx(4.0)
    assert r["sla_violations"] == 1


def test_queueing_on_same_vm():
    vms = [{"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.1}]
    tasks = [
        {"id": "A", "length": 2000, "memory": 1, "arrival_time": 0, "priority": 1, "deadline": 100},
        {"id": "B", "length": 1000, "memory": 1, "arrival_time": 0, "priority": 2, "deadline": 100},
    ]
    alloc = {"A": "VM1", "B": "VM1"}
    sim = m.simulate(tasks, vms, alloc)
    assert sim["task_results"]["B"]["start_time"] == 2
    assert m.makespan(sim) == 3
    assert m.avg_response_time(sim) == pytest.approx((2 + 3) / 2)
    assert m.avg_utilization(sim) == pytest.approx(1.0)


def test_idle_vm_counts_as_zero_utilization():
    vms = [
        {"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.1},
        {"id": "VM2", "mips": 1000, "ram": 8, "cost_per_sec": 0.1},
    ]
    tasks = [{"id": "A", "length": 1000, "memory": 1, "arrival_time": 0, "priority": 1}]
    sim = m.simulate(tasks, vms, {"A": "VM1"})
    assert m.vm_utilization(sim) == {"VM1": 1.0, "VM2": 0.0}
    assert m.avg_utilization(sim) == pytest.approx(0.5)


def test_finishing_exactly_on_deadline_is_not_a_violation():
    vms = [{"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.1}]
    tasks = [{"id": "A", "length": 1000, "memory": 1, "arrival_time": 5,
              "priority": 1, "deadline": 6}]
    assert m.sla_violations(m.simulate(tasks, vms, {"A": "VM1"})) == 0


def test_tasks_without_deadline_are_ignored_by_sla():
    vms = [{"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.1}]
    tasks = [{"id": "A", "length": 1000, "memory": 1, "arrival_time": 0, "priority": 1}]
    sim = m.simulate(tasks, vms, {"A": "VM1"})
    assert m.sla_violations(sim) == 0
    assert m.sla_violation_rate(sim) == 0.0


def test_invalid_allocation_is_rejected():
    with pytest.raises(ValueError):
        m.evaluate(TASKS, VMS, {"T1": "VM1", "T2": "VM2"})
    with pytest.raises(ValueError):
        m.evaluate(TASKS, VMS, {"T1": "VM1", "T2": "VM9", "T3": "VM1"})
    big = [{"id": "BIG", "length": 100, "memory": 6, "arrival_time": 0, "priority": 1}]
    with pytest.raises(ValueError):
        m.evaluate(big, VMS, {"BIG": "VM2"})
