"""
local_search.py  --  Local search (hill climbing) used by the Memetic Algorithm.

Chromosome format (agreed with Member 2):
    a list of length n_tasks, gene i = index of the VM that runs task i.
    e.g. [0, 1, 0]  ->  T1->VM1, T2->VM2, T3->VM1

The fitness is MINIMISED (lower = better).

Neighbourhood (steepest-descent hill climbing):
    1. RELOCATE : move one task from the bottleneck VM to another VM.
    2. SWAP     : swap a task on the bottleneck VM with a task on another VM.
Each iteration evaluates all relocations (swaps are tried only when no
relocation improves, on a random sample) and applies the single best move; it stops when no move improves the fitness (a local optimum) or when
max_iter is reached.
"""
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

EPS = 1e-12


def feasible_vms(tasks: Sequence[Dict], vms: Sequence[Dict]) -> List[List[int]]:
    """For every task, the list of VM indices whose RAM can hold the task."""
    result = []
    for t in tasks:
        ok = [j for j, v in enumerate(vms)
              if t.get("memory", 0) <= v.get("ram", float("inf"))]
        result.append(ok if ok else list(range(len(vms))))  # fallback: all VMs
    return result


def _vm_loads(chrom: Sequence[int], tasks, vms) -> List[float]:
    loads = [0.0] * len(vms)
    for i, g in enumerate(chrom):
        loads[g] += tasks[i]["length"] / vms[g]["mips"]
    return loads


def local_search(chrom: Sequence[int],
                 tasks: Sequence[Dict],
                 vms: Sequence[Dict],
                 fitness_fn: Callable[[List[int]], float],
                 max_iter: int = 20,
                 feasible: Optional[List[List[int]]] = None,
                 full_scan: bool = False,
                 max_swaps: int = 30,
                 rng=None) -> Tuple[List[int], float]:
    """
    Improve `chrom` with hill climbing.

    Args:
        chrom       : chromosome (list of VM indices).
        tasks, vms  : the problem data (dicts in the agreed format).
        fitness_fn  : callable(chromosome) -> float, to be minimised.
        max_iter    : maximum number of improving moves.
        feasible    : feasible[i] = allowed VM indices for task i (RAM check).
        max_swaps   : max number of swap candidates tried per iteration
                      (sampled randomly) - keeps the cost of local search low.
        rng         : random.Random used only to sample swap candidates.
        full_scan   : if True and the bottleneck neighbourhood has no
                      improving move, also try relocating every task
                      (useful when the cost term of the fitness matters).

    Returns:
        (improved_chromosome, its_fitness). Never worse than the input.
    """
    n, m = len(tasks), len(vms)
    if feasible is None:
        feasible = feasible_vms(tasks, vms)

    best = list(chrom)
    best_fit = fitness_fn(best)
    if n == 0 or m < 2:
        return best, best_fit

    for _ in range(max_iter):
        loads = _vm_loads(best, tasks, vms)
        crit = max(range(m), key=lambda j: loads[j])          # bottleneck VM
        crit_tasks = [i for i in range(n) if best[i] == crit]

        move, move_fit = None, best_fit

        # ---- 1) relocate a task of the bottleneck VM ----
        for i in crit_tasks:
            for v in feasible[i]:
                if v == crit:
                    continue
                cand = best[:]
                cand[i] = v
                f = fitness_fn(cand)
                if f < move_fit - EPS:
                    move, move_fit = cand, f

        # ---- 2) swap with a task on another VM (only if relocation failed) ----
        if move is None:
            pairs = [(i, j) for i in crit_tasks for j in range(n)
                     if best[j] != crit and best[j] in feasible[i]
                     and crit in feasible[j]]
            if len(pairs) > max_swaps:
                pairs = (rng or random).sample(pairs, max_swaps)
            for i, j in pairs:
                cand = best[:]
                cand[i], cand[j] = best[j], crit
                f = fitness_fn(cand)
                if f < move_fit - EPS:
                    move, move_fit = cand, f

        # ---- 3) optional wider scan ----
        if move is None and full_scan:
            for i in range(n):
                for v in feasible[i]:
                    if v == best[i]:
                        continue
                    cand = best[:]
                    cand[i] = v
                    f = fitness_fn(cand)
                    if f < move_fit - EPS:
                        move, move_fit = cand, f

        if move is None:          # local optimum reached
            break
        best, best_fit = move, move_fit

    return best, best_fit
