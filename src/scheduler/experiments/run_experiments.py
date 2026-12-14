import argparse
import csv
import os
import random
import time


import scheduler.core.config as cfg
from scheduler.algorithms.ga import ga
from scheduler.algorithms.ma import ma
from scheduler.baselines import fcfs, random_alloc
from scheduler.core.fitness import make_fitness
from scheduler.core.interface import run_checked
from scheduler.evaluation.metrics import evaluate
from scheduler.experiments.configs.statistics import compare_paired, statistics_report, summarize
from scheduler.simulation.workload_generator import load_workload
from scheduler.visualization.plots import (
    plot_boxplot,
    plot_mean_bars,
    plot_convergence
)


def build_algorithms(tasks, vms, pop, gens, current_seed=(None,)):
    score = make_fitness(tasks, vms)       # the SAME fitness for GA and MA
    return {
        "FCFS": fcfs.run,
        "Random": random_alloc.run,
        "GA": lambda t, v: ga.run(t, v, pop_size=pop, generations=gens),
        # MA gets its seed explicitly, so every run is repeatable
        "MA": lambda t, v: ma.run(t, v, pop_size=pop, generations=gens,
                                  fitness_fn=score, seed=current_seed[0], **cfg.MA_PARAMS),
    }


def run_all(scenarios, seeds, pop, gens, data_dir=cfg.DATA_DIR):
    rows = []
    for name in scenarios:
        tasks, vms = load_workload(os.path.join(data_dir, cfg.SCENARIOS[name]))
        current_seed = [None]
        algorithms = build_algorithms(tasks, vms, pop, gens, current_seed)
        for algo_name, fn in algorithms.items():
            # FCFS is deterministic, so one run is enough
            for seed in (seeds[:1] if algo_name == "FCFS" else seeds):
                random.seed(seed)
                current_seed[0] = seed
                start = time.perf_counter()
                allocation = run_checked(fn, tasks, vms)
                runtime = time.perf_counter() - start
                row = {"scenario": name, "algorithm": algo_name, "seed": seed,
                       "runtime_sec": round(runtime, 3)}
                row.update(evaluate(tasks, vms, allocation))
                rows.append(row)
                print(name, algo_name, seed, round(row["makespan"], 2), flush=True)
    return rows


def save_results(rows, out_dir=cfg.RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def save_plots(rows, out_dir=cfg.RESULTS_DIR):
    """Boxplot and mean-bar chart of makespan and cost for every scenario."""
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    paths = []
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        for metric in ("makespan", "total_cost"):
            paths.append(plot_boxplot(rows, scenario, metric,
                                      os.path.join(plots_dir, f"{scenario}_{metric}_box.png")))
            paths.append(plot_mean_bars(rows, scenario, metric,
                                        os.path.join(plots_dir, f"{scenario}_{metric}_bars.png")))
    return paths


def summary_markdown(rows, metric="makespan"):
    lines = ["| Scenario | Algorithm | Runs | Mean | Std | Best | Worst |", "|---|---|---|---|---|---|---|"]
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    for sc in scenarios:
        for algo in dict.fromkeys(r["algorithm"] for r in rows if r["scenario"] == sc):
            vals = [r[metric] for r in rows if r["scenario"] == sc and r["algorithm"] == algo]
            s = summarize(vals)
            lines.append(f"| {sc} | {algo} | {len(vals)} | {s['mean']:.2f} | {s['std']:.2f} "
                         f"| {s['best']:.2f} | {s['worst']:.2f} |")
    lines += ["", "Paired Wilcoxon test, MA vs GA (makespan):", ""]
    for sc in scenarios:
        ma_v = [r[metric] for r in sorted(rows, key=lambda r: r["seed"])
                if r["scenario"] == sc and r["algorithm"] == "MA"]
        ga_v = [r[metric] for r in sorted(rows, key=lambda r: r["seed"])
                if r["scenario"] == sc and r["algorithm"] == "GA"]
        if len(ma_v) == len(ga_v) and len(ma_v) > 1:
            c = compare_paired(ma_v, ga_v)
            lines.append(f"- {sc}: p = {c['p_value']:.4f}, MA better by {c['improvement_percent']:.2f}%")
    return "\n".join(lines)


def save_convergence_plots(tasks, vms, pop, gens, seed=42,
                           out_dir=cfg.RESULTS_DIR):

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    
    _, ga_details = ga.run(
        tasks, vms,
        pop_size=pop,
        generations=gens,
        seed=seed,
        return_details=True
    )

    # Run MA
    _, ma_details = ma.run(
        tasks, vms,
        pop_size=pop,
        generations=gens,
        fitness_fn=make_fitness(tasks, vms),
        seed=seed,
        return_details=True,
        **cfg.MA_PARAMS
    )

    # Separate plots
    ga_path = plot_convergence(
        {"GA": ga_details["history"]},
        os.path.join(plots_dir, "GA_convergence.png")
    )

    ma_path = plot_convergence(
        {"MA": ma_details["history"]},
        os.path.join(plots_dir, "MA_convergence.png")
    )

    print("GA convergence:", ga_path)
    print("MA convergence:", ma_path)

    return ga_path, ma_path



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=len(cfg.SEEDS))
    ap.add_argument("--pop", type=int, default=cfg.POP_SIZE)
    ap.add_argument("--gens", type=int, default=cfg.GENERATIONS)
    ap.add_argument("--scenarios", nargs="+", default=list(cfg.SCENARIOS))
    args = ap.parse_args()
    rows = run_all(args.scenarios, cfg.SEEDS[:args.runs], args.pop, args.gens)
    print("saved", save_results(rows))
    tasks, vms = load_workload(
    os.path.join(cfg.DATA_DIR, cfg.SCENARIOS[args.scenarios[0]])
)

    save_convergence_plots(
        tasks,
        vms,
        args.pop,
        args.gens,
        seed=cfg.SEEDS[0]
    )
    text = summary_markdown(rows)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(cfg.RESULTS_DIR, "statistics.md"), "w", encoding="utf-8") as f:
        f.write(statistics_report(rows))
    print(text)
    print("full statistical report: results/statistics.md")
    print("plots saved:", len(save_plots(rows)), "files in results/plots/")


