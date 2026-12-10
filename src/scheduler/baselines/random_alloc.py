import random

from scheduler.core.models import Allocation, Task, VM, fits


def run(tasks: list[Task], vms: list[VM]) -> Allocation:
    allocation: Allocation = {}
    for t in tasks:
        candidates = [v for v in vms if fits(t, v)]
        if not candidates:
            raise ValueError("task " + str(t["id"]) + " fits no VM")
        allocation[t["id"]] = random.choice(candidates)["id"]
    return allocation
