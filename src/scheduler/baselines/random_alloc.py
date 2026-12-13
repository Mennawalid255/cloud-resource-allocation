import random

from scheduler.core.models import Allocation, Task, VM, fits


def run(tasks: list[Task], vms: list[VM]) -> Allocation:
    allocation: Allocation = {}

    for t in tasks:
        candidates = [v for v in vms if fits(t, v)]

        if not candidates:
            raise ValueError(
                f"No feasible VM found for task {t['id']}"
            )

        vm = random.choice(candidates)
        allocation[t["id"]] = vm["id"]

    return allocation
