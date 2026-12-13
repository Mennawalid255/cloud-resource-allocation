from scheduler.core.models import Allocation, Task, VM, fits
from scheduler.simulation.environment import calculate_execution_time


def run(tasks: list[Task], vms: list[VM]) -> Allocation:
    # STUB: replace with the real algorithm.
    allocation = {}
    for t in tasks:
        vm = next((v for v in vms if fits(t, v)), None)
        if vm is None:
           free_at = {v["id"]: 0.0 for v in vms}
    ordered = sorted(tasks, key=lambda t: (t["arrival_time"], t["priority"]))

    allocation: Allocation = {}
    for t in ordered:
        candidates = [v for v in vms if fits(t, v)]
        if not candidates:
            raise ValueError("task " + str(t["id"]) + " fits no VM")

        vm = min(candidates, key=lambda v: free_at[v["id"]])

        start = max(t["arrival_time"], free_at[vm["id"]])
        free_at[vm["id"]] = start + calculate_execution_time(t, vm)
        allocation[t["id"]] = vm["id"]

    return allocation
