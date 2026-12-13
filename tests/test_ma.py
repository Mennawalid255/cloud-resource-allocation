import itertools, random, sys, os, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scheduler.algorithms.ma.ma import (
    run,
    SchedulingProblem,
    evaluate_allocation
)
from scheduler.algorithms.ma.local_search import local_search

TASKS = [
    {"id": "T1", "length": 1000, "memory": 2, "arrival_time": 0, "priority": 1},
    {"id": "T2", "length": 4000, "memory": 4, "arrival_time": 0, "priority": 2},
    {"id": "T3", "length": 2500, "memory": 2, "arrival_time": 1, "priority": 1},
    {"id": "T4", "length": 3000, "memory": 8, "arrival_time": 2, "priority": 3},
    {"id": "T5", "length": 1500, "memory": 1, "arrival_time": 3, "priority": 2},
]
VMS = [
    {"id": "VM1", "mips": 1000, "ram": 8,  "cost_per_sec": 0.05},
    {"id": "VM2", "mips": 2000, "ram": 16, "cost_per_sec": 0.10},
    {"id": "VM3", "mips": 500,  "ram": 4,  "cost_per_sec": 0.02},
]

def big(n=40, m=6, seed=1):
    r = random.Random(seed)
    t = [{"id": f"T{i+1}", "length": r.randint(500, 8000), "memory": r.choice([1, 2, 4]),
          "arrival_time": r.randint(0, 5), "priority": r.randint(1, 3)} for i in range(n)]
    v = [{"id": f"VM{j+1}", "mips": r.choice([500, 1000, 2000]), "ram": r.choice([4, 8, 16]),
          "cost_per_sec": 0.01 * r.randint(1, 10)} for j in range(m)]
    return t, v

class TestMA(unittest.TestCase):
    def test_format(self):
        a = run(TASKS, VMS, seed=1)
        self.assertEqual(set(a), {t["id"] for t in TASKS})
        self.assertTrue(set(a.values()) <= {v["id"] for v in VMS})

    def test_reproducible(self):
        self.assertEqual(run(TASKS, VMS, seed=7), run(TASKS, VMS, seed=7))

    def test_memory_constraint(self):
        a = run(TASKS, VMS, seed=3)
        ram = {v["id"]: v["ram"] for v in VMS}
        for t in TASKS:
            self.assertLessEqual(t["memory"], ram[a[t["id"]]])

    def test_finds_optimum_small(self):
        p = SchedulingProblem(TASKS, VMS)
        opt = min(p.fitness(c) for c in itertools.product(range(3), repeat=5)
                  if all(c[i] in p.feasible[i] for i in range(5)))
        a = run(TASKS, VMS, seed=0)
        self.assertAlmostEqual(evaluate_allocation(a, TASKS, VMS)["fitness"], opt, places=9)

    def test_local_search_never_worse(self):
        t, v = big()
        p = SchedulingProblem(t, v)
        r = random.Random(5)
        for _ in range(10):
            c = [r.choice(p.feasible[i]) for i in range(p.n)]
            c2, f2 = local_search(c, t, v, p.fitness, feasible=p.feasible)
            self.assertLessEqual(f2, p.fitness(c) + 1e-12)

    def test_beats_random_large(self):
        t, v = big()
        a = run(t, v, seed=2)
        p = SchedulingProblem(t, v)
        r = random.Random(9)
        rand_avg = sum(p.fitness([r.choice(p.feasible[i]) for i in range(p.n)])
                       for _ in range(50)) / 50
        self.assertLess(evaluate_allocation(a, t, v)["fitness"], rand_avg)

    def test_edge_cases(self):
        self.assertEqual(run([], VMS), {})
        self.assertEqual(run(TASKS[:1], VMS[:1]), {"T1": "VM1"})

if __name__ == "__main__":
    unittest.main()
