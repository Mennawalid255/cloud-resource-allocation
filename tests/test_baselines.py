import copy
import random

import pytest

from scheduler.baselines import fcfs, random_alloc
from scheduler.core.interface import run_checked
from scheduler.evaluation.metrics import evaluate

VMS2 = [
    {"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.05},
    {"id": "VM2", "mips": 1000, "ram": 8, "cost_per_sec": 0.05},
]


def mk(tid, length=1000, memory=1, arrival=0, priority=1):
    return {"id": tid, "length": length, "memory": memory,
            "arrival_time": arrival, "priority": priority}


def workload(n=30):
    rng = random.Random(0)
    tasks = [mk(f"T{i}", length=rng.randint(500, 5000), memory=rng.choice([1, 2, 4]),
                arrival=rng.randint(0, 10), priority=rng.randint(1, 3)) for i in range(n)]
    vms = [{"id": f"VM{j}", "mips": 500 * (j + 1), "ram": 4 * (j + 1), "cost_per_sec": 0.01 * (j + 1)}
           for j in range(3)]
    return tasks, vms


def test_fcfs_by_hand():
    tasks = [mk("T1"), mk("T2"), mk("T3")]
    assert fcfs.run(tasks, VMS2) == {"T1": "VM1", "T2": "VM2", "T3": "VM1"}


def test_fcfs_serves_by_arrival_then_priority():
    tasks = [mk("LATE", arrival=5), mk("LOW", arrival=0, priority=3), mk("HIGH", arrival=0, priority=1)]
    assert list(fcfs.run(tasks, VMS2)) == ["HIGH", "LOW", "LATE"]


def test_fcfs_prefers_the_vm_that_frees_first():
    tasks = [mk("T1", length=10000), mk("T2"), mk("T3")]
    alloc = fcfs.run(tasks, VMS2)
    assert alloc == {"T1": "VM1", "T2": "VM2", "T3": "VM2"}


def test_fcfs_respects_ram():
    vms = [{"id": "SMALL", "mips": 5000, "ram": 2, "cost_per_sec": 0.01},
           {"id": "BIG", "mips": 1000, "ram": 8, "cost_per_sec": 0.05}]
    assert fcfs.run([mk("T1", memory=6)], vms) == {"T1": "BIG"}


def test_fcfs_task_fits_no_vm():
    with pytest.raises(ValueError):
        fcfs.run([mk("T1", memory=100)], VMS2)


def test_random_is_reproducible_with_random_seed():
    tasks, vms = workload()
    random.seed(42)
    a = random_alloc.run(tasks, vms)
    random.seed(42)
    b = random_alloc.run(tasks, vms)
    assert a == b


def test_random_uses_several_vms():
    tasks = [mk(f"T{i}") for i in range(50)]
    random.seed(1)
    assert set(random_alloc.run(tasks, VMS2).values()) == {"VM1", "VM2"}


def test_random_respects_ram():
    vms = [{"id": "SMALL", "mips": 1000, "ram": 2, "cost_per_sec": 0.01},
           {"id": "BIG", "mips": 1000, "ram": 8, "cost_per_sec": 0.05}]
    tasks = [mk(f"T{i}", memory=6) for i in range(20)]
    random.seed(3)
    assert set(random_alloc.run(tasks, vms).values()) == {"BIG"}


def test_random_task_fits_no_vm():
    with pytest.raises(ValueError):
        random_alloc.run([mk("T1", memory=100)], VMS2)


@pytest.mark.parametrize("algo", [fcfs, random_alloc])
def test_contract_with_run_checked(algo):
    tasks, vms = workload()
    alloc = run_checked(algo.run, tasks, vms)
    assert set(alloc) == {t["id"] for t in tasks}


@pytest.mark.parametrize("algo", [fcfs, random_alloc])
def test_inputs_are_not_modified(algo):
    tasks, vms = workload()
    tasks_before, vms_before = copy.deepcopy(tasks), copy.deepcopy(vms)
    algo.run(tasks, vms)
    assert tasks == tasks_before and vms == vms_before


@pytest.mark.parametrize("algo", [fcfs, random_alloc])
def test_output_can_be_evaluated(algo):
    tasks, vms = workload()
    result = evaluate(tasks, vms, algo.run(tasks, vms))
    assert result["makespan"] > 0 and result["total_cost"] > 0
