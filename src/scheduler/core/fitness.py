"""GA/MA fitness built on the team's simulator (simulation/environment.py).
 
fitness(allocation) -> float, LOWER is better.
"""
import random
 
from scheduler.core.models import fits
from scheduler.simulation.environment import simulate_fast
 
INVALID_PENALTY = 1e9
 
 
def _sorted_tasks(tasks):
    # simulate_fast assumes tasks are pre-sorted by (arrival_time, priority);
    # priority 1 = highest, so ascending order. sorted() returns a new list.
    return sorted(tasks, key=lambda t: (t["arrival_time"], t["priority"]))
 
 
def schedule_metrics(allocation, tasks, vms):
    """Metrics of an allocation, straight from the simulator."""
    r = simulate_fast(_sorted_tasks(tasks), vms, allocation)
    return {"makespan": r["makespan"], "total_cost": r["total_cost"],
            "sla_violations": r["sla_violations"]}
 
 
def make_fitness(tasks, vms, weights=(0.5, 0.3, 0.2), ref_samples=20, seed=0):
    """weights = (makespan, cost, sla_violation_rate).
 
    Each term is normalised so the weights are comparable:
      makespan and cost are divided by their average over `ref_samples` random
      feasible allocations (so a score near 1.0 means "as good as random");
      SLA violations are divided by the number of tasks.
    A local Random is used for the reference so global seeding is untouched.
    """
    w_make, w_cost, w_sla = weights
    ordered = _sorted_tasks(tasks)
    vm_map = {v["id"]: v for v in vms}
    n = len(ordered)
 
    rng = random.Random(seed)
    feasible = [[v["id"] for v in vms if fits(t, v)] for t in ordered]
    sum_m = sum_c = 0.0
    for _ in range(ref_samples):
        alloc = {t["id"]: rng.choice(f) for t, f in zip(ordered, feasible)}
        r = simulate_fast(ordered, vms, alloc, vm_map)
        sum_m += r["makespan"]
        sum_c += r["total_cost"]
    ref_m = sum_m / ref_samples
    ref_c = sum_c / ref_samples
    ref_m = ref_m if ref_m > 1e-9 else 1.0
    ref_c = ref_c if ref_c > 1e-9 else 1.0
 
    def fitness(allocation):
        r = simulate_fast(ordered, vms, allocation, vm_map)
        if not r["is_valid"]:
            return INVALID_PENALTY + r["memory_violations"]
        return (w_make * r["makespan"] / ref_m
                + w_cost * r["total_cost"] / ref_c
                + w_sla * r["sla_violations"] / n)
 
    return fitness
 
