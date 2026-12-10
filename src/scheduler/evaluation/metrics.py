from scheduler.core.models import Allocation, Task, VM, validate_allocation
from scheduler.simulation.environment import simulate_allocation


def simulate(tasks: list[Task], vms: list[VM], allocation: Allocation) -> dict:
    validate_allocation(allocation, tasks, vms)
    return simulate_allocation(tasks, vms, allocation)


def makespan(sim: dict) -> float:
    return sim["makespan"]


def total_cost(sim: dict) -> float:
    return sim["total_cost"]


def avg_response_time(sim: dict) -> float:
    results = list(sim["task_results"].values())
    if not results:
        return 0.0
    return sum(r["response_time"] for r in results) / len(results)


def vm_utilization(sim: dict) -> dict[str, float]:
    span = sim["makespan"]
    if span <= 0:
        return {vm_id: 0.0 for vm_id in sim["vm_results"]}
    return {vm_id: r["busy_time"] / span for vm_id, r in sim["vm_results"].items()}


def avg_utilization(sim: dict) -> float:
    util = vm_utilization(sim)
    return sum(util.values()) / len(util) if util else 0.0


def throughput(sim: dict) -> float:
    span = sim["makespan"]
    if span <= 0:
        return 0.0
    return len(sim["task_results"]) / span


def sla_violations(sim: dict) -> int:
    return sum(1 for r in sim["task_results"].values() if r["sla_violated"])


def sla_violation_rate(sim: dict) -> float:
    with_deadline = [r for r in sim["task_results"].values() if r["deadline"] is not None]
    if not with_deadline:
        return 0.0
    return 100.0 * sum(1 for r in with_deadline if r["sla_violated"]) / len(with_deadline)


def evaluate(tasks: list[Task], vms: list[VM], allocation: Allocation) -> dict:
    sim = simulate(tasks, vms, allocation)
    return {
        "makespan": makespan(sim),
        "total_cost": total_cost(sim),
        "avg_response_time": avg_response_time(sim),
        "avg_utilization": avg_utilization(sim),
        "throughput": throughput(sim),
        "sla_violations": sla_violations(sim),
        "sla_violation_rate": sla_violation_rate(sim),
    }
