"""Run the one-step pilot by default or the paired benchmark with --full."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from yaml import safe_load
except ImportError:
    from ruamel.yaml import YAML

    safe_load = YAML(typ="safe").load
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = "al c co cr mn mo n nb ni si ti v w".split()


def load_pool(config):
    from matminer.datasets import load_dataset

    table = load_dataset(config["dataset"]).reset_index(drop=True)
    table.columns = table.columns.str.strip().str.lower()
    if len(table) != config["pool"]["raw_rows"]:
        raise ValueError("Unexpected source size. Repeat the audit.")
    table = table.dropna(subset=config["pool"]["drop_missing"])
    features = table[ELEMENTS].copy()
    if len(features) != config["pool"]["expected_rows"] or features.duplicated().any():
        raise ValueError("Candidate pool differs from the audited pool")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid composition values")

    def query(candidate):
        strength = float(table.at[candidate, "yield strength"])
        elongation = float(table.at[candidate, "elongation"])
        if not np.isfinite([strength, elongation]).all():
            raise ValueError(f"Invalid measurements for row {candidate}")
        return strength, elongation

    return features, query


def predict(train, values, remaining, settings):
    kernel = Matern(length_scale=settings["length_scale"], nu=settings["matern_nu"])
    kernel += WhiteKernel(noise_level=settings["white_noise"])
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None)
    model.fit(train, values)
    return model.predict(remaining, return_std=True)


def rank_candidates(features, observations, settings):
    observed = pd.DataFrame(observations).set_index("candidate_id")
    candidates = features.drop(index=observed.index)
    scaler = StandardScaler()
    train = scaler.fit_transform(features.loc[observed.index])
    remaining = scaler.transform(candidates)
    strength = observed["yield_mpa"]
    mean, sd = predict(train, strength, remaining, settings)
    improvement = mean - strength.max()
    z = improvement / sd
    ei = improvement * norm.cdf(z) + sd * norm.pdf(z)
    elongation, uncertainty = predict(train, observed["elongation_pct"], remaining, settings)
    lower = elongation - settings["lower_bound_sd"] * uncertainty
    return pd.DataFrame({"ei_mpa": ei, "elongation_lower_pct": lower}, index=candidates.index)


def observe(features, query, candidate, method, number, seed, config):
    strength, elongation = query(candidate)
    threshold = config["campaign"]["min_elongation_pct"]
    return dict(seed=seed, method=method, query_number=number, candidate_id=int(candidate),
                queried_at_utc=datetime.now(timezone.utc).isoformat(), source=config["dataset"],
                yield_mpa=strength, elongation_pct=elongation, failed=elongation < threshold,
                **features.loc[candidate].to_dict())


def pilot(config, features, query):
    settings = config["campaign"]
    seed = settings["seeds"][0]
    rng = np.random.default_rng(seed)
    threshold = settings["min_elongation_pct"]
    starts = rng.choice(features.index, size=settings["initial_queries"], replace=False)

    initial = [observe(features, query, candidate, "shared", i, seed, config)
               for i, candidate in enumerate(starts, 1)]
    scores = rank_candidates(features, initial, settings)
    eligible = scores[scores["elongation_lower_pct"] >= threshold]
    # Freeze all three decisions before revealing any new measurements.
    choices = {
        "random": rng.choice(scores.index),
        "ei": scores["ei_mpa"].idxmax(),
        "constrained_ei": None if eligible.empty else eligible["ei_mpa"].idxmax(),
    }
    rows = initial.copy()
    print(f"Seed {seed}: {len(features)} candidates, {len(eligible)}/{len(scores)} pass the screen")
    for method, candidate in choices.items():
        if candidate is None:
            print(f"{method}: stopped, no candidate passed the screen")
            continue
        row = observe(features, query, candidate, method, len(starts) + 1, seed, config)
        row.update(scores.loc[candidate].to_dict())
        rows.append(row)
    log = pd.DataFrame(rows)
    columns = ["method", "query_number", "candidate_id", "ei_mpa", "elongation_lower_pct",
               "yield_mpa", "elongation_pct", "failed"]
    print(log[columns].round(3).fillna("-").to_string(index=False))
    output = ROOT / "results" / "pilot_query_log.csv"
    output.parent.mkdir(exist_ok=True)
    log.to_csv(output, index=False)
    print(f"Saved {output}")


def run_one(features, query, method, seed, config):
    settings = config["campaign"]
    rng = np.random.default_rng(seed)
    starts = rng.choice(features.index, size=settings["initial_queries"], replace=False)
    rows = []
    selected = set()
    for number in range(1, settings["max_queries"] + 1):
        diagnostics = {}
        if number <= len(starts):
            candidate = starts[number - 1]
        elif method == "random":
            candidate = rng.choice(features.index.drop(list(selected)))
        else:
            scores = rank_candidates(features, rows, settings)
            eligible = scores[scores.elongation_lower_pct >= settings["min_elongation_pct"]]
            choices = eligible if method == "constrained_ei" else scores
            if choices.empty:
                rows[-1]["stop_reason"] = "empty_screen"
                break
            candidate = choices.ei_mpa.idxmax()
            diagnostics = scores.loc[candidate].to_dict()
            diagnostics["eligible_count"] = len(eligible)
            diagnostics["unrestricted_choice"] = scores.ei_mpa.idxmax()
        if candidate in selected or candidate not in features.index:
            raise ValueError("Invalid or repeated selection")
        selected.add(candidate)
        row = observe(features, query, candidate, method, number, seed, config)
        row.update(diagnostics)
        row["stop_reason"] = "budget" if number == settings["max_queries"] else ""
        rows.append(row)
    return rows


def full(config, features, query):
    from threadpoolctl import threadpool_limits
    from evaluate_campaign import evaluate

    settings = config["campaign"]
    if settings["max_queries"] > min(150, len(features) // 10):
        raise ValueError("Budget exceeds the course limit")
    records = []
    with threadpool_limits(limits=1):
        for seed in settings["seeds"]:
            for method in settings["methods"]:
                records.extend(run_one(features, query, method, seed, config))
            print(f"Finished seed {seed}", flush=True)
    # Evaluation obtains the reference labels only after all decisions are final.
    evaluate(pd.DataFrame(records), features.index, config, ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    config = safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    features, query = load_pool(config)
    if args.full:
        full(config, features, query)
    else:
        pilot(config, features, query)
