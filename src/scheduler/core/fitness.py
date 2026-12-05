"""Scoring an Allocation. Works for ANY algorithm (baselines, GA, MA)."""
from scheduler.core.models import fits
 
KEYS = ("makespan", "cost", "imbalance", "wait")
 
 
def schedule_metrics(allocation, tasks, vms):
    """Simulate each VM running its tasks one at a time, first-come-first-served
    (by arrival_time, ties -> higher priority first).
 
    makespan  : time the last task finishes
    cost      : sum(busy_seconds * cost_per_sec)
    imbalance : std-dev of VM busy times
    wait      : priority-weighted average waiting time (start - arrival)
    """
    vm_by_id = {v["id"]: v for v in vms}
    queues = {v["id"]: [] for v in vms}
    for t in tasks:
        queues[allocation[t["id"]]].append(t)
 
    makespan = cost = wait_sum = weight_sum = 0.0
    busy_times = []
    for vm_id, queue in queues.items():
        vm = vm_by_id[vm_id]
        queue.sort(key=lambda t: (t["arrival_time"], -t["priority"]))
        clock = busy = 0.0
        for t in queue:
            start = max(clock, t["arrival_time"])
            run = t["length"] / vm["mips"]
            clock = start + run
            busy += run
            w = t["priority"] + 1            # assumes priority >= 0, higher = more important
            wait_sum += w * (start - t["arrival_time"])
            weight_sum += w
        makespan = max(makespan, clock)
        cost += busy * vm["cost_per_sec"]
        busy_times.append(busy)
 
    mean = sum(busy_times) / len(busy_times)
    imbalance = (sum((b - mean) ** 2 for b in busy_times) / len(busy_times)) ** 0.5
    return {"makespan": makespan, "cost": cost, "imbalance": imbalance,
            "wait": wait_sum / weight_sum if weight_sum else 0.0}
 
 
def make_fitness(tasks, vms, weights=(0.4, 0.25, 0.15, 0.2)):
    """Returns fitness(allocation) -> float (LOWER is better).
    weights follow KEYS = (makespan, cost, imbalance, wait).
    Each metric is divided by its value in a reference allocation
    (every task on its fastest feasible VM) so the weights are comparable."""
    ref_alloc = {t["id"]: max((v for v in vms if fits(t, v)),
                              key=lambda v: v["mips"])["id"] for t in tasks}
    ref = schedule_metrics(ref_alloc, tasks, vms)
    ref_vals = {k: (ref[k] if ref[k] > 1e-9 else 1.0) for k in KEYS}
    w = dict(zip(KEYS, weights))
 
    def fitness(allocation):
        m = schedule_metrics(allocation, tasks, vms)
        return sum(w[k] * m[k] / ref_vals[k] for k in KEYS)
 
    return fitness
 