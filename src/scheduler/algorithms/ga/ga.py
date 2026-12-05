"""Genetic Algorithm for task -> VM allocation.
 
Works on chromosomes (list[int]). Use algorithms.common.encoding to convert
to/from the team's Allocation dict. The MA reuses this loop via `local_search`.
"""
import random
 
from . import selection, crossover as cx_mod, mutation as mut_mod
from scheduler.algorithms.common.encoding import decode, feasible_vms
from scheduler.core.fitness import make_fitness
 
 
def random_individual(allowed):
    return [random.choice(a) for a in allowed]
 
 
def genetic_algorithm(allowed, fitness, pop_size=100, generations=200,
                      crossover_rate=0.9, mutation_rate=None, elite=2,
                      tournament_k=3, crossover="uniform",
                      mutation="random_reset", local_search=None, seed=None):
    """allowed       : allowed[i] = feasible VM indices for task i
    fitness(chrom)   : float, lower is better
    local_search(chrom, fitness) -> chrom : None = pure GA, set = Memetic
    Returns (best_chromosome, best_fitness, best_fitness_per_generation)."""
    if seed is not None:
        random.seed(seed)
    n = len(allowed)
    mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / n
    cx = cx_mod.CROSSOVERS[crossover]
    mut = mut_mod.MUTATIONS[mutation]
 
    pop = [random_individual(allowed) for _ in range(pop_size)]
    fits = [fitness(c) for c in pop]
    history = []
 
    for _ in range(generations):
        ranked = sorted(range(pop_size), key=lambda i: fits[i])
        new_pop = [pop[i][:] for i in ranked[:elite]]          # elitism
 
        while len(new_pop) < pop_size:
            p1 = selection.tournament(pop, fits, tournament_k)
            p2 = selection.tournament(pop, fits, tournament_k)
            children = cx(p1, p2) if random.random() < crossover_rate else (p1[:], p2[:])
            for c in children:
                c = mut(c, allowed, mutation_rate)
                if local_search:
                    c = local_search(c, fitness)
                new_pop.append(c)
 
        pop = new_pop[:pop_size]
        fits = [fitness(c) for c in pop]
        history.append(min(fits))
 
    best_i = min(range(pop_size), key=lambda i: fits[i])
    return pop[best_i], fits[best_i], history

def run(tasks, vms, **params):
    """Team contract: run(tasks, vms) -> Allocation {task_id: vm_id}.
    Does not mutate its inputs. Seed with random.seed(...) for reproducibility.
    Optional GA parameters (pop_size, generations, ...) can be passed as keywords."""
    allowed = feasible_vms(tasks, vms)
    score = make_fitness(tasks, vms)
    best, _, _ = genetic_algorithm(
        allowed, lambda chrom: score(decode(chrom, tasks, vms)), **params)
    return decode(best, tasks, vms)
