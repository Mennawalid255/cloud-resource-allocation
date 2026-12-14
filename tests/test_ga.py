"""GA tests on a tiny hand-made example (4 tasks, 2 VMs) small enough to brute-force."""
import itertools
import random

from scheduler.algorithms.ga import ga
from scheduler.core.models import validate_allocation
from scheduler.algorithms.common.encoding import feasible_vms, decode
from scheduler.algorithms.ga.ga import genetic_algorithm, random_individual
from scheduler.core.fitness import make_fitness
 
TASKS = [
    {"id": "t0", "length": 4000, "memory": 1, "arrival_time": 0, "priority": 1},
    {"id": "t1", "length": 2000, "memory": 1, "arrival_time": 0, "priority": 0},
    {"id": "t2", "length": 3000, "memory": 8, "arrival_time": 1, "priority": 2},  # only fits vm_big
    {"id": "t3", "length": 1000, "memory": 2, "arrival_time": 2, "priority": 1},
]
VMS = [
    {"id": "vm_small", "mips": 1000, "ram": 4, "cost_per_sec": 1.0},
    {"id": "vm_big", "mips": 2000, "ram": 16, "cost_per_sec": 2.2},
]
 
 
def setup():
    allowed = feasible_vms(TASKS, VMS)
    score = make_fitness(TASKS, VMS)
    return allowed, score, (lambda c: score(decode(c, TASKS, VMS)))
 
 
def test_allowed_respects_memory():
    allowed, _, _ = setup()
    assert allowed[2] == [1]            # t2 needs 8 GB -> only vm_big (index 1)
    assert allowed[0] == [0, 1]
 
 
def test_result_is_valid_and_feasible():
    allowed, _, fit = setup()
    best, _, _ = genetic_algorithm(allowed, fit, pop_size=30, generations=30, seed=1)
    validate_allocation(decode(best, TASKS, VMS), TASKS, VMS)
 
 
def test_elitism_never_gets_worse():
    allowed, _, fit = setup()
    _, _, history = genetic_algorithm(allowed, fit, pop_size=30, generations=50, seed=2)
    assert all(b <= a + 1e-12 for a, b in zip(history, history[1:]))
 
 
def test_genes_stay_in_allowed_sets():
    allowed, _, fit = setup()
    for cx in ("one_point", "two_point", "uniform"):
        for mu in ("random_reset", "swap"):
            best, _, _ = genetic_algorithm(allowed, fit, pop_size=20, generations=20,
                                           crossover=cx, mutation=mu, seed=3)
            assert all(g in allowed[i] for i, g in enumerate(best))
 
 
def test_ga_finds_brute_force_optimum():
    allowed, _, fit = setup()
    optimum = min(fit(list(c)) for c in itertools.product(*allowed))
    best, f, _ = genetic_algorithm(allowed, fit, pop_size=40, generations=60, seed=4)
    assert abs(f - optimum) < 1e-9
 
 
def test_ga_beats_random_on_average():
    allowed, _, fit = setup()
    random.seed(0)
    avg_random = sum(fit(random_individual(allowed)) for _ in range(200)) / 200
    _, f, _ = genetic_algorithm(allowed, fit, pop_size=30, generations=30, seed=5)
    assert f <= avg_random



def test_ga_with_local_search():
    allowed, _, fitness = setup()

    best, best_fitness, history = genetic_algorithm(
        allowed,
        fitness,
        pop_size=30,
        generations=50,
        seed=42,
        local_search=lambda chrom, fitness_fn: __import__(
            "scheduler.algorithms.ma.local_search",
            fromlist=["local_search"]
        ).local_search(
            chrom,
            TASKS,
            VMS,
            fitness_fn,
            max_iter=10,
            feasible=allowed
        )[0],
        local_search_rate=0.5
    )

    allocation = decode(best, TASKS, VMS)

    validate_allocation(allocation, TASKS, VMS)

    assert best is not None
    assert len(best) == len(TASKS)
    assert len(history) == 50

    print("GA + Local Search fitness:", best_fitness)
    print("GA + Local Search allocation:", allocation)


 
