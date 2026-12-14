
import random

from . import selection, crossover as cx_mod, mutation as mut_mod
from scheduler.algorithms.common.encoding import decode, feasible_vms
from scheduler.core.fitness import make_fitness


def random_individual(allowed):
    return [random.choice(a) for a in allowed]


def genetic_algorithm(
    allowed, fitness, pop_size=100, generations=200,
    crossover_rate=0.9, mutation_rate=None, elite=2,
    tournament_k=3, crossover="uniform",
    mutation="random_reset", local_search=None,
    local_search_rate=0.1, seed=None
):
    """Returns (best_chromosome, best_fitness, fitness_history)."""

    if seed is not None:
        random.seed(seed)

    n = len(allowed)

    if n == 0:
        return [], 0.0, []

    if pop_size < 1:
        raise ValueError("pop_size must be positive")

    if not 0 <= elite <= pop_size:
        raise ValueError("elite must be between 0 and pop_size")

    if not 0 <= local_search_rate <= 1:
        raise ValueError("local_search_rate must be between 0 and 1")

    mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / n

    cx = cx_mod.CROSSOVERS[crossover]
    mut = mut_mod.MUTATIONS[mutation]

    pop = [random_individual(allowed) for _ in range(pop_size)]
    fits = [fitness(c) for c in pop]

    history = []
    ls_calls = 0

    for _ in range(generations):

        ranked = sorted(range(pop_size), key=lambda i: fits[i])

        history.append(fits[ranked[0]])

        new_pop = [pop[i][:] for i in ranked[:elite]]

        while len(new_pop) < pop_size:

            p1 = selection.tournament(pop, fits, tournament_k)
            p2 = selection.tournament(pop, fits, tournament_k)

            children = (
                cx(p1, p2)
                if random.random() < crossover_rate
                else (p1[:], p2[:])
            )

            for c in children:

                if len(new_pop) >= pop_size:
                    break

                c = mut(c, allowed, mutation_rate)

                if local_search and random.random() < local_search_rate:
                    c = local_search(c, fitness)
                    ls_calls += 1

                new_pop.append(c)

        pop = new_pop
        fits = [fitness(c) for c in pop]

    best_i = min(range(pop_size), key=lambda i: fits[i])

    return pop[best_i], fits[best_i], history


def run(
    tasks, vms,
    use_local_search=False,
    ls_rate=0.1,
    ls_iter=5,
    return_details=False,
    **params
):
    allowed = feasible_vms(tasks, vms)

    if not tasks:
        return ({}, {"history": [], "best_fitness": 0.0,
                     "local_search_calls": 0}) if return_details else {}

    score = make_fitness(tasks, vms)

    fitness = lambda chrom: score(decode(chrom, tasks, vms))

    ls_callback = None

    if use_local_search:
        from .local_search import local_search as hill_climb

        def ls_callback(chrom, fitness_fn):
            improved, _ = hill_climb(
                chrom,
                tasks,
                vms,
                fitness_fn,
                max_iter=ls_iter,
                feasible=allowed
            )
            return improved

    best, best_fit, history = genetic_algorithm(
        allowed,
        fitness,
        local_search=ls_callback,
        local_search_rate=ls_rate,
        **params
    )

    allocation = decode(best, tasks, vms)

    if return_details:
        return allocation, {
            "best_fitness": best_fit,
            "history": history,
            "local_search_enabled": use_local_search,
            "local_search_rate": ls_rate if use_local_search else 0,
        }

    return allocation
