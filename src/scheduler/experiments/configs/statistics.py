import itertools
import math
import statistics

from scipy import stats

ALPHA = 0.05
HIGHER_IS_BETTER = {"utilization", "throughput"}      # every other metric: lower is better
DEFAULT_METRICS = ("makespan", "total_cost", "avg_response_time", "utilization",
                   "sla_violations")


def summarize(values):
    n = len(values)
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    half = stats.t.ppf(0.975, n - 1) * std / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "best": min(values), "worst": max(values),
            "ci_low": mean - half, "ci_high": mean + half}


def cliffs_delta(a, b):
    """P(a > b) - P(a < b), in [-1, 1]. |d| < 0.15 negligible, < 0.33 small,
    < 0.47 medium, otherwise large."""
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def effect_label(d):
    d = abs(d)
    return "negligible" if d < 0.15 else "small" if d < 0.33 else "medium" if d < 0.47 else "large"


def holm_adjust(p_values):
    """Holm step-down correction. Returns adjusted p-values in the original order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def compare_paired(values_a, values_b):
    """Wilcoxon signed-rank test for two algorithms run with the same seeds.
    improvement_percent > 0 means A has the lower mean."""
    if len(values_a) != len(values_b):
        raise ValueError("both lists must come from the same seeds")
    mean_a, mean_b = statistics.mean(values_a), statistics.mean(values_b)
    pct = (mean_b - mean_a) / mean_b * 100 if mean_b else 0.0
    if list(values_a) == list(values_b):
        return {"p_value": 1.0, "improvement_percent": 0.0}
    return {"p_value": float(stats.wilcoxon(values_a, values_b).pvalue),
            "improvement_percent": pct}


def align(values_by_algo):
    """Repeat single-value (deterministic) algorithms so all lists have the same length."""
    n = max(len(v) for v in values_by_algo.values())
    out = {}
    for name, v in values_by_algo.items():
        if len(v) == n:
            out[name] = list(v)
        elif len(v) == 1:
            out[name] = list(v) * n
        else:
            raise ValueError(f"{name}: {len(v)} values, expected {n} (or 1)")
    return out


def friedman_test(values_by_algo):
    """p-value of the Friedman test, or None if it cannot be computed."""
    data = [v for v in align(values_by_algo).values()]
    if len(data) < 3 or len(data[0]) < 2:
        return None
    if all(len(set(row)) == 1 for row in zip(*data)):
        return 1.0
    return float(stats.friedmanchisquare(*data).pvalue)


def pairwise_tests(values_by_algo, metric="makespan"):
    """All pairs, Wilcoxon + Holm + Cliff's delta. Each row says who is better."""
    data = align(values_by_algo)
    pairs = list(itertools.combinations(data, 2))
    raw = []
    for a, b in pairs:
        raw.append(1.0 if data[a] == data[b] else float(stats.wilcoxon(data[a], data[b]).pvalue))
    adjusted = holm_adjust(raw)
    sign = -1 if metric in HIGHER_IS_BETTER else 1       # so that "d < 0" always means A is better
    rows = []
    for (a, b), p, p_adj in zip(pairs, raw, adjusted):
        d = sign * cliffs_delta(data[a], data[b])
        if p_adj < ALPHA and d != 0:
            winner = a if d < 0 else b
        else:
            winner = "no significant difference"
        rows.append({"A": a, "B": b, "p_value": p, "p_holm": p_adj,
                     "cliffs_delta": d, "effect": effect_label(d), "better": winner})
    return rows


def statistics_report(rows, metrics=DEFAULT_METRICS):
    """Markdown report from the runner's result rows (dicts with scenario, algorithm, seed, metrics)."""
    lines = ["# Statistical comparison", "",
             f"Significance level {ALPHA}. Pairwise p-values are Holm-corrected. "
             "Cliff's delta is negative when A is better. "
             "FCFS is deterministic (one run) and is treated as a constant.", ""]
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        sc_rows = sorted((r for r in rows if r["scenario"] == scenario), key=lambda r: r["seed"])
        for metric in metrics:
            data = {}
            for r in sc_rows:
                data.setdefault(r["algorithm"], []).append(r[metric])
            direction = "higher is better" if metric in HIGHER_IS_BETTER else "lower is better"
            lines += [f"## {scenario} - {metric} ({direction})", "",
                      "| Algorithm | Runs | Mean | Std | 95% CI | Best | Worst |",
                      "|---|---|---|---|---|---|---|"]
            for algo, vals in data.items():
                s = summarize(vals)
                lines.append(f"| {algo} | {s['n']} | {s['mean']:.3f} | {s['std']:.3f} | "
                             f"[{s['ci_low']:.3f}, {s['ci_high']:.3f}] | {s['best']:.3f} | {s['worst']:.3f} |")
            fp = friedman_test(data)
            lines += ["", "Friedman test: " + ("not available (need 3+ algorithms and 2+ runs)"
                                                if fp is None else f"p = {fp:.4g}"), ""]
            try:
                tests = pairwise_tests(data, metric)
            except ValueError as err:
                lines += [f"Pairwise tests skipped: {err}", ""]
                continue
            lines += ["| A | B | p | p (Holm) | Cliff's d | Effect | Better |",
                      "|---|---|---|---|---|---|---|"]
            for t in tests:
                lines.append(f"| {t['A']} | {t['B']} | {t['p_value']:.4g} | {t['p_holm']:.4g} | "
                             f"{t['cliffs_delta']:.2f} | {t['effect']} | {t['better']} |")
            lines.append("")
    return "\n".join(lines)
