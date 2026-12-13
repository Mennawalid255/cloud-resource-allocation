import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _values(rows, scenario, metric):
    out = {}
    for r in rows:
        if r["scenario"] == scenario:
            out.setdefault(r["algorithm"], []).append(r[metric])
    return out


def plot_boxplot(rows, scenario, metric="makespan", path="boxplot.png"):
    data = _values(rows, scenario, metric)
    plt.figure(figsize=(7, 4))
    plt.boxplot(list(data.values()))
    plt.xticks(range(1, len(data) + 1), list(data.keys()))
    plt.ylabel(metric)
    plt.title(f"{metric} over runs ({scenario})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_mean_bars(rows, scenario, metric="makespan", path="bars.png"):
    data = _values(rows, scenario, metric)
    plt.figure(figsize=(7, 4))
    plt.bar(list(data.keys()), [sum(v) / len(v) for v in data.values()])
    plt.ylabel("mean " + metric)
    plt.title(f"Mean {metric} ({scenario})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_convergence(histories, path="convergence.png"):
    """histories[name] = best fitness per generation (e.g. details['history'] from ma.run)."""
    plt.figure(figsize=(7, 4))
    for name, h in histories.items():
        plt.plot(h, label=name)
    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.title("Convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
