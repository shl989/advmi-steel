"""Post-run checks and evaluation. No scores feed back into selection."""

import math

import numpy as np
import pandas as pd


def check_pilot(log, pilot_path):
    if not pilot_path.exists():
        return
    pilot = pd.read_csv(pilot_path)
    first = log[log.seed == pilot.seed.iloc[0]]
    for method, run in first.groupby("method"):
        expected = pilot[pilot.method.isin(["shared", method])]
        actual = run.iloc[:len(expected)]
        for field in ["candidate_id", "yield_mpa", "elongation_pct"]:
            np.testing.assert_allclose(actual[field], expected[field])


def validate(log, pool_ids, settings):
    n = settings["initial_queries"]
    budget = settings["max_queries"]
    if log.duplicated(["seed", "method", "candidate_id"]).any():
        raise ValueError("Repeated candidate within a run")
    if not log.candidate_id.isin(pool_ids).all():
        raise ValueError("Unknown candidate")
    for seed in settings["seeds"]:
        runs = log[log.seed == seed]
        expected = np.random.default_rng(seed).choice(pool_ids, size=n, replace=False)
        for method in settings["methods"]:
            run = runs[runs.method == method]
            if not np.array_equal(run.candidate_id.iloc[:n], expected):
                raise ValueError("Unmatched initial candidates")
            if run.query_number.tolist() != list(range(1, len(run) + 1)):
                raise ValueError("Nonsequential query log")
            stopped = run.stop_reason.iloc[-1] == "empty_screen"
            if len(run) != budget and not (method == "constrained_ei" and stopped and len(run) < budget):
                raise ValueError("Unexpected run length")
            if method == "constrained_ei":
                lower = run.elongation_lower_pct.iloc[n:]
                if lower.isna().any() or (lower < settings["min_elongation_pct"]).any():
                    raise ValueError("Constrained choice violated the predicted lower bound")


def save_plots(curves, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(exist_ok=True)
    names = {"random": "Random", "ei": "EI", "constrained_ei": "Safe EI"}
    for column, label, filename in [
        ("best_feasible_mpa", "Best feasible yield strength (MPa)", "best_so_far.png"),
        ("failures", "Cumulative violations", "failures.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for method, name in names.items():
            data = curves[curves.method == method]
            stats = data.groupby("query_number")[column].agg(["mean", "std"])
            mean = stats["mean"].to_numpy()
            spread = stats["std"].to_numpy()
            line, = ax.plot(stats.index, mean, label=name)
            ax.fill_between(stats.index, mean - spread, mean + spread,
                            alpha=0.14, color=line.get_color())
        ax.set(xlabel="Queries including shared starts", ylabel=label)
        ax.legend(title="Observed runs, mean ± 1 SD")
        fig.savefig(folder / filename, dpi=180)
        plt.close(fig)


def evaluate(log, pool_ids, config, root):
    from matminer.datasets import load_dataset

    settings = config["campaign"]
    validate(log, pool_ids, settings)
    check_pilot(log, root / "results" / "pilot_query_log.csv")
    pool = load_dataset(config["dataset"]).reset_index(drop=True)
    pool.columns = pool.columns.str.strip().str.lower()
    pool = pool.loc[pool_ids]
    threshold = settings["min_elongation_pct"]
    for field, column in [("yield_mpa", "yield strength"), ("elongation_pct", "elongation")]:
        np.testing.assert_allclose(log[field], pool.loc[log.candidate_id, column])
    feasible = pool.loc[pool.elongation >= threshold, "yield strength"]
    k = math.ceil(len(feasible) * config["evaluation"]["top_fraction_of_feasible"])
    cutoff = feasible.nlargest(k).min()
    if not np.isfinite(cutoff):
        raise ValueError("Missing feasible target")

    keys = ["seed", "method"]
    n = settings["initial_queries"]
    log["valid_strength"] = log.yield_mpa.where(~log.failed)
    log["post_failure"] = log.failed & (log.query_number > n)
    groups = log.groupby(keys, sort=False)
    log["failures"] = groups.failed.cumsum()
    log["post_start_failures"] = groups.post_failure.cumsum()
    log["best_feasible_mpa"] = groups.valid_strength.cummax()
    log["best_feasible_mpa"] = groups.best_feasible_mpa.ffill()
    log["success"] = log.best_feasible_mpa >= cutoff
    curves = log[keys + ["query_number", "best_feasible_mpa", "failures",
                         "post_start_failures", "success"]]
    final = groups.tail(1).copy()
    final["post_queries"] = final.query_number - n
    final["stopped"] = final.stop_reason == "empty_screen"
    summary = final.groupby("method").agg(
        runs=("seed", "size"), stopped=("stopped", "sum"),
        mean_queries=("query_number", "mean"), successes=("success", "sum"),
        success_rate=("success", "mean"), runs_with_feasible=("best_feasible_mpa", "count"),
        best_mpa=("best_feasible_mpa", "mean"), best_sd=("best_feasible_mpa", "std"),
        failures=("failures", "mean"), failures_sd=("failures", "std"),
        post_failures=("post_start_failures", "sum"), post_queries=("post_queries", "sum"),
    )
    summary["post_failure_rate"] = summary.post_failures / summary.post_queries.replace(0, np.nan)
    summary["cutoff_mpa"] = cutoff
    output = root / "results"
    output.mkdir(exist_ok=True)
    log.to_csv(output / "query_log.csv", index=False)
    curves.to_csv(output / "curves.csv", index=False)
    summary.to_csv(output / "summary.csv")
    print(f"Verified {len(log)} queries, {len(final)} runs. Top {k} cutoff: {cutoff:g} MPa")
    print(summary.round(4).T.to_string())
    save_plots(curves, root / "figures")
