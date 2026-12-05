"""Run from the repo root:  python -m scheduler.experiments.run_ga"""
import random
 
from scheduler.core.models import validate_inputs, validate_allocation
from scheduler.algorithms.common.encoding import feasible_vms, decode
from scheduler.algorithms.ga.ga import genetic_algorithm, random_individual
from scheduler.core.fitness import make_fitness, schedule_metrics
 
 
def make_instance(n_tasks=60, n_vms=8, seed=1):
    """Temporary synthetic data. Replace with a loader for data/workloads."""
    rng = random.Random(seed)
    tasks = [{"id": f"t{i}", "length": rng.uniform(500, 5000),
              "memory": rng.choice([0.5, 1, 2, 4, 8]),
              "arrival_time": rng.uniform(0, 20), "priority": rng.randint(0, 3)}
             for i in range(n_tasks)]
    vms = []
    for j in range(n_vms):
        mips = rng.choice([500, 1000, 1500, 2000])
        vms.append({"id": f"vm{j}", "mips": mips, "ram": rng.choice([4, 8, 16]),
                    "cost_per_sec": mips / 1000 * rng.uniform(0.8, 1.2)})
    return tasks, vms
 
 
if __name__ == "__main__":
    tasks, vms = make_instance()
    validate_inputs(tasks, vms)
 
    allowed = feasible_vms(tasks, vms)
    score = make_fitness(tasks, vms)                      # takes an Allocation
    fit = lambda chrom: score(decode(chrom, tasks, vms))  # GA works on chromosomes
 
    random.seed(0)
    rand_alloc = decode(random_individual(allowed), tasks, vms)
    print("random  :", round(score(rand_alloc), 4))
 
    best, f, history = genetic_algorithm(allowed, fit, pop_size=100,
                                         generations=200, seed=42)
    allocation = decode(best, tasks, vms)
    validate_allocation(allocation, tasks, vms)           # raises if invalid
    print("GA best :", round(f, 4))
    print({k: round(v, 2) for k, v in schedule_metrics(allocation, tasks, vms).items()})
 