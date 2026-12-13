"""
ma.py  --  Memetic Algorithm (GA + local search) for cloud task scheduling.

Public interface (agreed by the team):
    run(tasks, vms, ...) -> allocation   e.g. {"T1": "VM1", "T2": "VM2"}

Task: {"id", "length", "memory", "arrival_time", "priority"}
VM  : {"id", "mips", "ram", "cost_per_sec"}

Chromosome: list, gene i = index of the VM assigned to task i.
"""
import math
import random
import time
from typing import Dict, List, Sequence, Tuple, Union

try:                                    # works as package or as a script
    from .local_search import local_search, feasible_vms
except ImportError:
    from local_search import local_search, feasible_vms


# --------------------------------------------------------------------------
# Problem model + fitness
# --------------------------------------------------------------------------
class SchedulingProblem:
    """
    Pre-computes everything needed to evaluate a chromosome quickly.

    Execution time of task i on VM j : length_i / mips_j
    Tasks on one VM run sequentially, ordered by (arrival_time, priority);
    a task starts at max(VM free time, its arrival time).
    (Assumption: smaller `priority` number = more important.)

    Objectives (both minimised):
        makespan = latest finish time over all VMs
        cost     = sum(exec_time * cost_per_sec)
    fitness = alpha * makespan/makespan_LB + (1-alpha) * cost/cost_LB
    (the lower bounds only normalise the two terms to similar scales).
    """

    def __init__(self, tasks, vms, alpha: float = 0.7):
        if not vms:
            raise ValueError("at least one VM is required")
        self.tasks, self.vms, self.alpha = tasks, vms, alpha
        self.n, self.m = len(tasks), len(vms)
        self.exec = [[t["length"] / v["mips"] for v in vms] for t in tasks]
        self.price = [v.get("cost_per_sec", 0.0) for v in vms]
        self.arrival = [t.get("arrival_time", 0) for t in tasks]
        self.order = sorted(range(self.n), key=lambda i: (
            self.arrival[i], tasks[i].get("priority", 0), i))
        self.feasible = feasible_vms(tasks, vms)

        total_len = sum(t["length"] for t in tasks)
        total_mips = sum(v["mips"] for v in vms)
        self.ms_lb = max(total_len / total_mips, 1e-9)
        self.cost_lb = max(sum(min(self.exec[i][j] * self.price[j]
                                   for j in self.feasible[i])
                               for i in range(self.n)), 1e-9)
        self._cache: Dict[Tuple[int, ...], Tuple[float, float, float]] = {}
        self.evaluations = 0

    def evaluate(self, chrom: Sequence[int]) -> Tuple[float, float, float]:
        """Return (fitness, makespan, cost) of a chromosome."""
        key = tuple(chrom)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self.evaluations += 1
        free = [0.0] * self.m
        cost = 0.0
        for i in self.order:
            j = chrom[i]
            start = free[j] if free[j] > self.arrival[i] else self.arrival[i]
            free[j] = start + self.exec[i][j]
            cost += self.exec[i][j] * self.price[j]
        makespan = max(free) if free else 0.0
        fit = (self.alpha * makespan / self.ms_lb
               + (1 - self.alpha) * cost / self.cost_lb)
        res = (fit, makespan, cost)
        self._cache[key] = res
        return res

    def fitness(self, chrom: Sequence[int]) -> float:
        return self.evaluate(chrom)[0]

    def to_allocation(self, chrom: Sequence[int]) -> Dict[str, str]:
        return {self.tasks[i]["id"]: self.vms[g]["id"]
                for i, g in enumerate(chrom)}


# --------------------------------------------------------------------------
# GA operators
# --------------------------------------------------------------------------
def _random_individual(p: SchedulingProblem, rng: random.Random) -> List[int]:
    return [rng.choice(p.feasible[i]) for i in range(p.n)]


def _greedy_individual(p: SchedulingProblem) -> List[int]:
    """Min-completion-time heuristic (only used if seed_greedy=True)."""
    free = [0.0] * p.m
    chrom = [0] * p.n
    for i in p.order:
        j = min(p.feasible[i], key=lambda v: max(free[v], p.arrival[i]) + p.exec[i][v])
        free[j] = max(free[j], p.arrival[i]) + p.exec[i][j]
        chrom[i] = j
    return chrom


def _tournament(pop, fits, k, rng) -> List[int]:
    idx = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[min(idx, key=lambda i: fits[i])][:]


def _crossover(a, b, kind, rng):
    n = len(a)
    if n < 2:
        return a[:], b[:]
    if kind == "one_point":
        c = rng.randint(1, n - 1)
        return a[:c] + b[c:], b[:c] + a[c:]
    # uniform
    c1, c2 = a[:], b[:]
    for i in range(n):
        if rng.random() < 0.5:
            c1[i], c2[i] = b[i], a[i]
    return c1, c2


def _mutate(chrom, p, mut_rate, rng):
    for i in range(len(chrom)):
        if rng.random() < mut_rate:
            chrom[i] = rng.choice(p.feasible[i])
    return chrom


# --------------------------------------------------------------------------
# Memetic Algorithm
# --------------------------------------------------------------------------
def run(tasks: Sequence[Dict], vms: Sequence[Dict],
        pop_size: int = 50,
        generations: int = 100,
        cx_rate: float = 0.8,
        mut_rate: float = 0.1,
        ls_rate: float = 0.1,
        ls_iter: int = 5,
        tournament_k: int = 3,
        elite_size: int = 2,
        crossover: str = "uniform",
        alpha: float = 0.7,
        fitness_fn=None,
        seed_greedy: bool = False,
        seed: int = None,
        return_details: bool = False
        ) -> Union[Dict[str, str], Tuple[Dict[str, str], Dict]]:
    """
    Run the Memetic Algorithm and return the best allocation found.

    Args:
        pop_size, generations : population size / number of generations
                                (keep identical to the GA for a fair comparison).
        cx_rate, mut_rate     : crossover probability / per-gene mutation prob.
        ls_rate               : fraction of offspring improved by local search.
        ls_iter               : max hill-climbing moves per local search.
        tournament_k          : tournament size for selection.
        elite_size            : best individuals copied unchanged each generation.
        crossover             : "uniform" or "one_point".
        alpha                 : weight of makespan (1-alpha for cost) in fitness.
        seed_greedy           : add one greedy individual to the initial population.
        seed                  : random seed (reproducible experiments).
        return_details        : also return (makespan, cost, history, ...) dict.

    Returns:
        allocation {task_id: vm_id}  (or (allocation, details)).
    """
    if not tasks:
        return ({}, {"makespan": 0.0, "cost": 0.0, "history": []}) \
            if return_details else {}

    t0 = time.perf_counter()
    rng = random.Random(seed if seed is not None else random.getrandbits(32))
    p = SchedulingProblem(tasks, vms, alpha)
    if fitness_fn is None:
        fit=p.fitness
    else:
        fit=lambda chrom: fitness_fn(p.to_allocation(chrom))
    elite_size = min(elite_size, pop_size)

    # ---- initial population ----
    pop = [_random_individual(p, rng) for _ in range(pop_size)]
    if seed_greedy:
        pop[0] = _greedy_individual(p)
    fits = [fit(c) for c in pop]

    history = []          # best fitness per generation (for convergence plots)
    ls_calls = 0

    for _ in range(generations):
        ranked = sorted(range(pop_size), key=lambda i: fits[i])
        history.append(fits[ranked[0]])

        # elitism
        new_pop = [pop[i][:] for i in ranked[:elite_size]]
        new_fits = [fits[i] for i in ranked[:elite_size]]

        while len(new_pop) < pop_size:
            p1 = _tournament(pop, fits, tournament_k, rng)
            p2 = _tournament(pop, fits, tournament_k, rng)
            if rng.random() < cx_rate:
                c1, c2 = _crossover(p1, p2, crossover, rng)
            else:
                c1, c2 = p1, p2
            for child in (c1, c2):
                if len(new_pop) >= pop_size:
                    break
                _mutate(child, p, mut_rate, rng)
                f = fit(child)
                # --- memetic step: local search on a fraction of offspring ---
                if rng.random() < ls_rate:
                    child, f = local_search(child, tasks, vms, fit,
                                            max_iter=ls_iter, feasible=p.feasible, rng=rng)
                    ls_calls += 1
                new_pop.append(child)
                new_fits.append(f)

        pop, fits = new_pop, new_fits

    # ---- final polish of the best individual ----
    b = min(range(pop_size), key=lambda i: fits[i])
    best, best_fit = local_search(pop[b], tasks, vms, fit,
                                  max_iter=max(ls_iter, 50),
                                  feasible=p.feasible, full_scan=True, rng=rng)
    history.append(best_fit)

    allocation = p.to_allocation(best)
    if not return_details:
        return allocation
    internal_fitness, makespan, cost = p.evaluate(best)
    return allocation, {
        "best_fitness": best_fit, "makespan": makespan, "cost": cost,
        "history": history, "evaluations": p.evaluations,
        "local_search_calls": ls_calls,
        "runtime_sec": time.perf_counter() - t0,
        "chromosome": best,
        "internal_fitness":internal_fitness
    }


def evaluate_allocation(allocation: Dict[str, str], tasks, vms, alpha=0.7):
    """Convenience: makespan / cost / fitness of an allocation dictionary."""
    vm_index = {v["id"]: j for j, v in enumerate(vms)}
    chrom = [vm_index[allocation[t["id"]]] for t in tasks]
    p = SchedulingProblem(tasks, vms, alpha)
    fit, ms, cost = p.evaluate(chrom)
    return {"makespan": ms, "cost": cost, "fitness": fit}


# --------------------------------------------------------------------------
# Demo:  python -m algorithms.ma     (from the project root)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    demo_tasks = [
        {"id": "T1", "length": 1000, "memory": 2, "arrival_time": 0, "priority": 1},
        {"id": "T2", "length": 4000, "memory": 4, "arrival_time": 0, "priority": 2},
        {"id": "T3", "length": 2500, "memory": 2, "arrival_time": 1, "priority": 1},
        {"id": "T4", "length": 3000, "memory": 8, "arrival_time": 2, "priority": 3},
        {"id": "T5", "length": 1500, "memory": 1, "arrival_time": 3, "priority": 2},
    ]
    demo_vms = [
        {"id": "VM1", "mips": 1000, "ram": 8,  "cost_per_sec": 0.05},
        {"id": "VM2", "mips": 2000, "ram": 16, "cost_per_sec": 0.10},
        {"id": "VM3", "mips": 500,  "ram": 4,  "cost_per_sec": 0.02},
    ]
    alloc, info = run(demo_tasks, demo_vms, seed=42, return_details=True)
    print("Allocation :", alloc)
    print("Makespan   : %.3f s" % info["makespan"])
    print("Cost       : %.4f" % info["cost"])
    print("Evaluations:", info["evaluations"], "| LS calls:", info["local_search_calls"])
