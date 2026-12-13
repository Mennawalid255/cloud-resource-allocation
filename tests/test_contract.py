import pytest
from scheduler.algorithms.ga import ga
from scheduler.algorithms.ma import ma
from scheduler.baselines import fcfs, random_alloc
from scheduler.core.interface import run_checked
from src.scheduler.algorithms.ga.ga import genetic_algorithm

TASKS = [
    {"id": "T1", "length": 1000, "memory": 2, "arrival_time": 0, "priority": 1},
    {"id": "T2", "length": 2000, "memory": 4, "arrival_time": 0, "priority": 1},
]
VMS = [
    {"id": "VM1", "mips": 1000, "ram": 8, "cost_per_sec": 0.05},
    {"id": "VM2", "mips": 2000, "ram": 8, "cost_per_sec": 0.10},
]


@pytest.mark.parametrize("algo", [ga, ma, fcfs, random_alloc])
def test_algorithm_obeys_contract(algo):
    run_checked(algo.run, TASKS, VMS)


    def run(tasks, vms, **params):
        """Contract entry point: tasks, vms -> Allocation {task_id: vm_id}."""
        from scheduler.algorithms.common.encoding import feasible_vms, decode
        from scheduler.core.fitness import make_fitness  # or scheduler.core.fitness, wherever yours lives

        allowed = feasible_vms(tasks, vms)
        score = make_fitness(tasks, vms)
        best, _, _ = genetic_algorithm(
            allowed, lambda c: score(decode(c, tasks, vms)), **params)
        return decode(best, tasks, vms)