"""Post-hoc diagnosis of the finished campaign. Reads results only; selection is untouched.

Outputs
  results/paired_ci.csv         paired per-seed differences with bootstrap 95% CIs
  results/risk_by_strength.csv  share of pool steels below the elongation threshold, by strength bin
  figures/queried_points.png    where each method spent its queries in the pool
  figures/failure_diagnosis.png Safe EI: predicted elongation lower bound vs measured elongation
  figures/risk_by_strength.png  failure share of the pool by yield-strength bin
"""

from pathlib import Path

import numpy as np
import pandas as pd
try:
    from yaml import safe_load
except ImportError:
    from ruamel.yaml import YAML

    safe_load = YAML(typ="safe").load

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"random": "Random", "ei": "EI", "constrained_ei": "Safe EI"}
PASS, FAIL, POOL = "#257de0", "#f47230", "#c8c8c8"
BOOTSTRAP = 10_000
BINS = [0, 1000, 1250, 1500, 1750, 2000, np.inf]


def load_pool(config):
    from matminer.datasets import load_dataset

    table = load_dataset(config["dataset"]).reset_index(drop=True)
    table.columns = table.columns.str.strip().str.lower()
    table = table.dropna(subset=config["pool"]["drop_missing"])
    if len(table) != config["pool"]["expected_rows"]:
        raise ValueError("Pool differs from the audited pool")
    return table


def paired_ci(log, config, n_start):
    log = log.copy()
    log["valid"] = log.yield_mpa.where(~log.failed)
    runs = log.groupby(["seed", "method"])
    per_run = pd.DataFrame({
        "best_feasible_mpa": runs.valid.max(),
        "failures": runs.failed.sum(),
        "post_start_failures": runs.apply(lambda r: r.failed[r.query_number > n_start].sum(),
                                          include_groups=False),
    }).unstack("method")
    rng = np.random.default_rng(config["campaign"]["seeds"][0])
    rows = []
    for a, b in [("constrained_ei", "ei"), ("constrained_ei", "random"), ("ei", "random")]:
        for metric in ["best_feasible_mpa", "failures", "post_start_failures"]:
            diff = (per_run[metric][a] - per_run[metric][b]).to_numpy(dtype=float)
            boot = rng.choice(diff, size=(BOOTSTRAP, len(diff))).mean(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(comparison=f"{NAMES[a]} - {NAMES[b]}", metric=metric,
                             seeds=len(diff), mean_diff=diff.mean(),
                             ci_low=low, ci_high=high, excludes_zero=bool(low > 0 or high < 0)))
    return pd.DataFrame(rows)


def risk_by_strength(pool, threshold):
    bins = pd.cut(pool["yield strength"], BINS, right=False)
    failed = pool.elongation < threshold
    table = failed.groupby(bins, observed=True).agg(steels="size", below_threshold="sum")
    table["share_below"] = table.below_threshold / table.steels
    table.index = [(f">={int(i.left)}" if np.isinf(i.right) else f"{int(i.left)}-{int(i.right)}") for i in table.index]
    table.index.name = "yield_mpa_bin"
    return table


def plot_queried_points(pool, log, threshold, cutoff, n_start, path, plt):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    post = log[log.query_number > n_start]
    for ax, (method, name) in zip(axes, NAMES.items()):
        ax.scatter(pool["yield strength"], pool.elongation, s=14, color=POOL, label="Pool (303 steels)")
        data = post[post.method == method]
        ok, bad = data[~data.failed], data[data.failed]
        ax.scatter(ok.yield_mpa, ok.elongation_pct, s=22, color=PASS, alpha=0.25,
                   marker="o", linewidths=0, label="Queried, passed")
        ax.scatter(bad.yield_mpa, bad.elongation_pct, s=30, color=FAIL, alpha=0.6,
                   marker="x", linewidths=1.5, label="Queried, failed")
        ax.axhline(threshold, color="#444444", lw=1, ls="--")
        ax.axvline(cutoff, color="#444444", lw=1, ls=":")
        ax.set_title(f"{name}: {len(bad)} failures in {len(data)} queries after starts")
        ax.set_xlabel("Yield strength (MPa)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Elongation (%)")
    L = plt.Line2D
    handles = [L([], [], ls="", marker="o", color=POOL), L([], [], ls="", marker="o", color=PASS),
               L([], [], ls="", marker="x", mew=1.5, color=FAIL),
               L([], [], color="#444444", ls="--"), L([], [], color="#444444", ls=":")]
    labels = ["Pool (303 steels)", "Queried, passed", "Queried, failed",
              f"Elongation threshold ({threshold:g}%)", f"Top-5% cutoff ({cutoff:g} MPa)"]
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_failure_diagnosis(log, threshold, n_start, path, plt):
    data = log[(log.method == "constrained_ei") & (log.query_number > n_start)]
    ok, bad = data[~data.failed], data[data.failed]
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    ax.scatter(ok.elongation_lower_pct, ok.elongation_pct, s=22, color=PASS, alpha=0.35,
               marker="o", linewidths=0, label=f"Passed ({len(ok)})")
    ax.scatter(bad.elongation_lower_pct, bad.elongation_pct, s=30, color=FAIL, alpha=0.7,
               marker="x", linewidths=1.5, label=f"Failed ({len(bad)})")
    right = data.elongation_lower_pct.max() + 1
    top = data.elongation_pct.max() + 1
    ax.plot([0, right], [0, right], color="#888888", lw=1, label="Measured = predicted")
    ax.axhline(threshold, color="#444444", lw=1, ls="--", label=f"Threshold ({threshold:g}%)")
    ax.set(xlim=(threshold - 0.5, right), ylim=(0, top),
           xlabel="Predicted elongation lower bound, mean - 1 SD (%)",
           ylabel="Measured elongation (%)",
           title="Safe EI queries after the shared starts, 30 seeds")
    ax.grid(alpha=0.2)
    ax.legend(frameon=True, loc="upper right")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_risk(table, threshold, path, plt):
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    x = np.arange(len(table))
    ax.bar(x, table.share_below * 100, width=0.6, color=FAIL)
    for i, (share, n) in enumerate(zip(table.share_below, table.steels)):
        ax.text(i, share * 100 + 1, f"{share:.0%}\nn={n}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, table.index)
    ax.set(xlabel="Yield strength (MPa)", ylabel=f"Steels below {threshold:g}% elongation (%)",
           title="Share of pool steels below the elongation threshold")
    ax.set_ylim(0, max(table.share_below * 100) + 15)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    threshold = config["campaign"]["min_elongation_pct"]
    n_start = config["campaign"]["initial_queries"]
    log = pd.read_csv(ROOT / "results" / "query_log.csv")
    cutoff = float(pd.read_csv(ROOT / "results" / "summary.csv").cutoff_mpa.iloc[0])
    pool = load_pool(config)
    expected = len(config["campaign"]["seeds"]) * len(NAMES) * config["campaign"]["max_queries"]
    if len(log) != expected:
        raise ValueError(f"Expected {expected} logged queries, found {len(log)}")
    print(f"Pool {len(pool)} steels, log {len(log)} queries")

    ci = paired_ci(log, config, n_start)
    ci.to_csv(ROOT / "results" / "paired_ci.csv", index=False)
    print(ci.round(2).to_string(index=False))

    risk = risk_by_strength(pool, threshold)
    risk.to_csv(ROOT / "results" / "risk_by_strength.csv")
    r = pool["yield strength"].corr(pool.elongation)
    print(risk.round(3).to_string())
    print(f"Pearson r (yield strength, elongation) over the pool: {r:.2f}")

    safe = log[(log.method == "constrained_ei") & (log.query_number > n_start)]
    bad = safe[safe.failed]
    print(f"Safe EI failures after starts: {len(bad)}/{len(safe)}; "
          f"mean predicted lower bound {bad.elongation_lower_pct.mean():.1f}%, "
          f"mean measured {bad.elongation_pct.mean():.1f}%")

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    plot_queried_points(pool, log, threshold, cutoff, n_start, figures / "queried_points.png", plt)
    plot_failure_diagnosis(log, threshold, n_start, figures / "failure_diagnosis.png", plt)
    plot_risk(risk, threshold, figures / "risk_by_strength.png", plt)
    print("Saved results/paired_ci.csv, results/risk_by_strength.csv and three figures")


if __name__ == "__main__":
    main()
