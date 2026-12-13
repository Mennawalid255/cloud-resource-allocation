"""First-Come, First-Served cloud task allocation baseline."""
from scheduler.core.models import Allocation, Task, VM, fits
from scheduler.simulation.environment import calculate_execution_time
from scheduler.simulation.environment import calculate_execution_time


def run(tasks: list[Task], vms: list[VM]) -> Allocation:

    if not tasks:
        return {}

    if not vms:
        raise ValueError("at least one VM is required")

    free_at = {vm["id"]: 0.0 for vm in vms}
    allocation: Allocation = {}

    ordered = sorted(
        tasks,
        key=lambda task: (
            task.get("arrival_time", 0),
            task.get("priority", 0)
        ),
    )

    for task in ordered:
        candidates = [vm for vm in vms if fits(task, vm)]

        if not candidates:
            raise ValueError(f"task {task['id']} fits no VM")

        vm = min(
            candidates,
            key=lambda candidate: free_at[candidate["id"]]
        )

        start = max(
            task.get("arrival_time", 0),
            free_at[vm["id"]]
        )

        free_at[vm["id"]] = (
            start + calculate_execution_time(task, vm)
        )

        allocation[task["id"]] = vm["id"]

    return allocation
