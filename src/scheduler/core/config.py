SEEDS = list(range(1, 31))          # 30 runs per scenario and algorithm
POP_SIZE = 50                       # same for GA and MA (fair comparison)
GENERATIONS = 100                   # same for GA and MA
MA_PARAMS = {"ls_rate": 0.1, "ls_iter": 5}

DATA_DIR = "data"
SCENARIOS = {                       # name -> workload file
    "small": "small_workload.json",
    "medium": "medium_workload.json",
    "large": "large_workload.json",
}
RESULTS_DIR = "results"
