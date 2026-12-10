# Member 4: Baselines & Evaluation Metrics

Part of Project 24 (Cloud Resource Allocation using GA and MA).

## Where things are

| File | What it does |
|---|---|
| `src/scheduler/baselines/fcfs.py` | FCFS baseline, `run(tasks, vms)` |
| `src/scheduler/baselines/random_alloc.py` | Random baseline, `run(tasks, vms)` |
| `src/scheduler/evaluation/metrics.py` | All evaluation metrics |
| `tests/test_metrics.py` | Metric tests (values calculated by hand) |
| `tests/test_baselines.py` | Baseline tests + contract checks |

Run the tests: `python -m pytest tests -v`

## Baselines

Both follow the project contract (`core/interface.py`): `run(tasks, vms) -> Allocation`,
inputs are not modified, the allocation is complete and RAM-feasible, and a task that fits
no VM raises `ValueError`.

* **FCFS**: serves tasks by `arrival_time`, then `priority` (1 = highest), the same order the
  simulator uses. Each task goes to the VM that becomes free first among the VMs with enough RAM
  (ties: the first VM in the list).
* **Random**: each task gets a random VM among the VMs with enough RAM. It uses Python's global
  `random` module, so call `random.seed(n)` before `run` to repeat a result exactly.

## Metrics

Everything is computed from the team's simulator (`simulate_allocation`), so all members get
the same numbers.

| Metric | Meaning | Formula | Better |
|---|---|---|---|
| `makespan` | Finish time of the last task | `max(finish)` | lower |
| `total_cost` | Total money spent | `sum(exec_time * cost_per_sec)` | lower |
| `avg_response_time` | Average time from arrival to finish | `mean(finish - arrival_time)` | lower |
| `avg_utilization` | How busy the VMs are (idle VMs count as 0) | `mean(busy_time / makespan)` | higher |
| `throughput` | Tasks completed per second | `n_tasks / makespan` | higher |
| `sla_violations` | Tasks that missed their deadline | `count(finish > deadline)` | lower |
| `sla_violation_rate` | % of tasks with a deadline that missed it | `100 * violations / tasks_with_deadline` | lower |

`deadline` is an absolute time (same axis as `arrival_time`). Tasks without a deadline are
not counted in the SLA metrics. Finishing exactly on the deadline is not a violation.

## How to use

```python
from scheduler.evaluation.metrics import evaluate

results = evaluate(tasks, vms, allocation)
```

`evaluate` returns a flat dict with all 7 metrics. It raises `ValueError` if the allocation is
invalid (missing task, unknown VM, not enough RAM).

To get several metrics from one simulation:

```python
from scheduler.evaluation.metrics import simulate, makespan, total_cost, vm_utilization

sim = simulate(tasks, vms, allocation)
makespan(sim), total_cost(sim), vm_utilization(sim)
```

GA and MA should keep using `simulate_fast` inside their fitness function (it is much faster).
`metrics.py` is for the final comparison and the results tables.

Several runs of the random baseline:

```python
import random
from scheduler.baselines import random_alloc

random.seed(run_id)
allocation = random_alloc.run(tasks, vms)
```
