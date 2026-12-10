"""Data figures for the method slides. Reads the pool and the finished query log; changes nothing.

Outputs
  figures/pool_overview.png       all 303 steels: yield strength vs elongation, threshold, targets
  figures/target_histogram.png    yield strength of the pool, split by the elongation threshold
  figures/surrogate_parity.png    GP predictions from 30 random steels vs measured, both targets
  figures/selection_snapshot.png  one real Safe EI decision: EI vs predicted elongation lower bound
  results/surrogate_check.csv     R^2 and lower-bound coverage behind surrogate_parity.png
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PASS, FAIL, POOL, TARGET = "#257de0", "#f47230", "#c8c8c8", "#14213d"
TRAIN_SIZE, REPEATS = 30, 10


def load_campaign():
    spec = importlib.util.spec_from_file_location("campaign", ROOT / "scripts" / "02_run_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_table(config):
    from matminer.datasets import load_dataset

    table = load_dataset(config["dataset"]).reset_index(drop=True)
    table.columns = table.columns.str.strip().str.lower()
    table = table.dropna(subset=config["pool"]["drop_missing"])
    if len(table) != config["pool"]["expected_rows"]:
        raise ValueError("Pool differs from the audited pool")
    return table


def pool_overview(table, threshold, cutoff, path, plt):
    ok = table.elongation >= threshold
    target = ok & (table["yield strength"] >= cutoff)
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    ax.scatter(table.loc[ok & ~target, "yield strength"], table.loc[ok & ~target, "elongation"],
               s=26, color=PASS, alpha=0.55, linewidths=0, label=f"At least {threshold:g}% ({(ok & ~target).sum()})")
    ax.scatter(table.loc[~ok, "yield strength"], table.loc[~ok, "elongation"], s=40, color=FAIL,
               marker="x", linewidths=1.6, label=f"Below {threshold:g}%: failure ({(~ok).sum()})")
    ax.scatter(table.loc[target, "yield strength"], table.loc[target, "elongation"], s=110,
               color=TARGET, marker="*", label=f"Target: top {target.sum()} feasible")
    ax.axhline(threshold, color="#444444", lw=1, ls="--")
    ax.set(xlabel="Yield strength (MPa)", ylabel="Elongation (%)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper right", title=f"{len(table)} steels")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def target_histogram(table, threshold, cutoff, budget, path, plt):
    ok = table.elongation >= threshold
    bins = np.arange(900, table["yield strength"].max() + 100, 100)
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    ax.hist([table.loc[ok, "yield strength"], table.loc[~ok, "yield strength"]], bins=bins,
            stacked=True, color=[PASS, FAIL], edgecolor="white", linewidth=1.5,
            label=[f"Elongation at least {threshold:g}% ({ok.sum()})", f"Below {threshold:g}% ({(~ok).sum()})"])
    ax.axvline(cutoff, color=TARGET, lw=2, ls=":", label=f"Success cutoff {cutoff:g} MPa (top 14 feasible)")
    ax.set(xlabel="Yield strength (MPa)", ylabel="Steels")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, title=f"{len(table)} steels, {budget} queries per run")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def surrogate_parity(campaign, table, features, settings, path, plt):
    targets = [("yield strength", "Yield strength (MPa)"), ("elongation", "Elongation (%)")]
    rows, points = [], {t: [] for t, _ in targets}
    for seed in range(REPEATS):
        rng = np.random.default_rng(seed)
        train = rng.choice(features.index, size=TRAIN_SIZE, replace=False)
        test = features.index.drop(train)
        scaler = StandardScaler().fit(features.loc[train])
        x_train, x_test = scaler.transform(features.loc[train]), scaler.transform(features.loc[test])
        for column, _ in targets:
            mean, sd = campaign.predict(x_train, table.loc[train, column], x_test, settings)
            actual = table.loc[test, column].to_numpy()
            points[column].append(pd.DataFrame({"pred": mean, "actual": actual}))
            r2 = 1 - ((actual - mean) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
            rows.append(dict(seed=seed, target=column, r2=r2,
                             coverage_mean_minus_1sd=float((actual >= mean - settings["lower_bound_sd"] * sd).mean())))
    check = pd.DataFrame(rows)
    summary = check.groupby("target")[["r2", "coverage_mean_minus_1sd"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (column, label) in zip(axes, targets):
        data = pd.concat(points[column])
        ax.scatter(data.actual, data.pred, s=12, color=PASS, alpha=0.25, linewidths=0)
        low, high = min(data.actual.min(), data.pred.min()), max(data.actual.max(), data.pred.max())
        ax.plot([low, high], [low, high], color="#444444", lw=1)
        ax.set(xlabel=f"Measured {label[0].lower() + label[1:]}", ylabel=f"Predicted {label[0].lower() + label[1:]}",
               title=f"{label.split(' (')[0]}: R² = {summary.loc[column, 'r2']:.2f}")
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return check, summary


def selection_snapshot(campaign, features, log, settings, path, plt):
    runs = log[(log.method == "constrained_ei") & (log.query_number > settings["initial_queries"])]
    differ = runs[runs.candidate_id != runs.unrestricted_choice]
    if differ.empty:
        raise ValueError("No step where Safe EI and plain EI disagree")
    step = differ.sort_values(["seed", "query_number"]).iloc[0]
    seed, number = int(step.seed), int(step.query_number)
    history = log[(log.method == "constrained_ei") & (log.seed == seed) & (log.query_number < number)]
    scores = campaign.rank_candidates(features, history.to_dict("records"), settings)
    threshold = settings["min_elongation_pct"]
    eligible = scores.elongation_lower_pct >= threshold
    safe_pick = scores[eligible].ei_mpa.idxmax()
    ei_pick = scores.ei_mpa.idxmax()
    if safe_pick != step.candidate_id or ei_pick != step.unrestricted_choice:
        raise ValueError("Recomputed choices differ from the logged run")
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    ax.axvspan(threshold, scores.elongation_lower_pct.max() + 1, color=PASS, alpha=0.08)
    ax.scatter(scores.loc[~eligible, "elongation_lower_pct"], scores.loc[~eligible, "ei_mpa"], s=24,
               color=POOL, linewidths=0, label=f"Screened out ({(~eligible).sum()})")
    ax.scatter(scores.loc[eligible, "elongation_lower_pct"], scores.loc[eligible, "ei_mpa"], s=24,
               color=PASS, alpha=0.6, linewidths=0, label=f"Eligible ({eligible.sum()})")
    ax.scatter(*scores.loc[ei_pick, ["elongation_lower_pct", "ei_mpa"]], s=260, color="#ff7f0e",
               marker="o", edgecolors="white", linewidths=2, label="EI pick", zorder=3)
    ax.scatter(*scores.loc[safe_pick, ["elongation_lower_pct", "ei_mpa"]], s=260, color="#2ca02c",
               marker="o", edgecolors="white", linewidths=2, label="Safe EI pick", zorder=3)
    ax.axvline(threshold, color="#444444", lw=1, ls="--")
    ax.set(xlabel="Predicted elongation lower bound, mean − 1 SD (%)", ylabel="Expected improvement (MPa)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, title=f"Seed {seed}, query {number}", loc="upper right")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return seed, number


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    campaign = load_campaign()
    config = campaign.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["campaign"]
    threshold = settings["min_elongation_pct"]
    table = load_table(config)
    features = table[campaign.ELEMENTS]
    log = pd.read_csv(ROOT / "results" / "query_log.csv")
    cutoff = float(pd.read_csv(ROOT / "results" / "summary.csv").cutoff_mpa.iloc[0])
    print(f"Pool {len(table)} steels, log {len(log)} queries, cutoff {cutoff:g} MPa")

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    pool_overview(table, threshold, cutoff, figures / "pool_overview.png", plt)
    target_histogram(table, threshold, cutoff, settings["max_queries"], figures / "target_histogram.png", plt)
    check, summary = surrogate_parity(campaign, table, features, settings, figures / "surrogate_parity.png", plt)
    check.to_csv(ROOT / "results" / "surrogate_check.csv", index=False)
    print(f"Surrogates trained on {TRAIN_SIZE} random steels, {REPEATS} repeats "
          f"(a one-sided mean - 1 SD bound would cover about 84% if calibrated):")
    print(summary.round(3).to_string())
    seed, number = selection_snapshot(campaign, features, log, settings, figures / "selection_snapshot.png", plt)
    print(f"Selection snapshot: seed {seed}, query {number}, matches the logged choices")
    print("Saved four figures and results/surrogate_check.csv")


if __name__ == "__main__":
    main()
