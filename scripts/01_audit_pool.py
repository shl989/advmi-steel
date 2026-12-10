"""Inspect the original steel table before choosing a constraint or filtering rows."""

from pathlib import Path

import pandas as pd
from matminer.datasets import load_dataset


ELEMENTS = "al c co cr mn mo n nb ni si ti v w".split()
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "pool_audit.txt"


def main():
    steel = load_dataset("steel_strength")
    if len(steel) != 312:
        raise ValueError(f"Expected 312 rows, received {len(steel)}")

    # Normalize headers only. Keep the original measurements and all rows.
    steel.columns = steel.columns.str.strip().str.lower()
    required = set(ELEMENTS) | {"yield strength", "elongation"}
    missing = required.difference(steel.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    complete = steel.dropna(subset=ELEMENTS)
    duplicates = complete.duplicated(subset=ELEMENTS, keep=False)
    groups = complete.loc[duplicates, ELEMENTS].drop_duplicates()
    report = [
        "Source: matminer steel_strength",
        f"Raw rows: {len(steel)}",
        "Missing values by column:",
        steel.isna().sum().to_string(),
        f"Rows with incomplete composition: {len(steel) - len(complete)}",
        f"Duplicate groups by exact element percentages: {len(groups)}",
        f"Rows in those groups: {duplicates.sum()}",
    ]
    elongation = pd.to_numeric(steel["elongation"], errors="raise").dropna()
    if elongation.empty:
        raise ValueError("No measured elongation values available")
    report.extend(["Elongation (%) distribution:", elongation.describe().to_string()])
    for threshold in (3, 5, 8):
        failures = int((elongation < threshold).sum())
        report.append(
            f"Elongation < {threshold}%: {failures}/{len(elongation)} "
            f"({failures / len(elongation):.2%})"
        )

    summary = "\n".join(report)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
