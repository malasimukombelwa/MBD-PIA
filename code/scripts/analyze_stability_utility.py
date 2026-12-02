import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "reports/corruption_summary"
output = root / "reports/stability_utility"

output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    source / "active_corrupted_test.csv"
)

assert len(df) == 792
assert df.checkpoint_id.nunique() == 72

df["affinity_stability"] = (
    1 - df.affinity_js_mean / np.log(2)
)

assert df.affinity_stability.between(
    -1e-8, 1+1e-8
).all()

df["code_stability"] = (
    df.exact_code_tuple_agreement
)

df["semantic_degradation"] = (
    df.clean_f1
    - df.delta_f1
    - df.semantic_f1
)

# Use directly supported variables for correlations.
pairs = [
    ("affinity_stability", "NPU"),
    ("affinity_stability", "delta_NPU"),
    ("code_stability", "NPU"),
    ("code_stability", "delta_NPU"),
    ("IR", "NPU"),
    ("IR", "delta_NPU"),
    ("f1_degradation", "delta_NPU"),
    ("semantic_agreement", "NPU")
]

records = []

def analyze(group, name):

    for x, y in pairs:

        data = group[[x, y]].dropna()

        if len(data) < 3:
            continue

        if data[x].nunique() < 2:
            continue

        if data[y].nunique() < 2:
            continue

        records.append({
            "group": name,
            "predictor": x,
            "outcome": y,
            "n_conditions": len(data),
            "spearman": data[x].rank().corr(
                data[y].rank()
            ),
            "pearson": data[x].corr(data[y])
        })

analyze(df, "all_active")

for key, group in df.groupby(
    ["encoder", "dataset", "architecture"]
):
    analyze(group, "__".join(key))

for key, group in df.groupby("corruption"):
    analyze(group, f"corruption__{key}")

# Within-checkpoint associations:
# avoids mixing all between-model differences
# with within-model corruption responses.

within = []

for checkpoint, group in df.groupby(
    "checkpoint_id"
):

    assert len(group) == 11

    for x, y in pairs:

        data = group[[x, y]].dropna()

        if len(data) < 3:
            continue

        if data[x].nunique() < 2:
            continue

        if data[y].nunique() < 2:
            continue

        within.append({
            "checkpoint_id": checkpoint,
            "encoder": group.encoder.iloc[0],
            "dataset": group.dataset.iloc[0],
            "architecture":
                group.architecture.iloc[0],
            "predictor": x,
            "outcome": y,
            "spearman": data[x].rank().corr(
                data[y].rank()
            )
        })

results = pd.DataFrame(records)
within = pd.DataFrame(within)

summary = within.groupby(
    ["predictor", "outcome"]
).spearman.agg(
    ["count", "mean", "median", "std"]
)

print("===== GLOBAL ASSOCIATIONS =====")

print(
    results[
        results.group == "all_active"
    ].round(6).to_string(index=False)
)

print("\n===== WITHIN-CHECKPOINT ASSOCIATIONS =====")

print(summary.round(6).to_string())

print("\n===== ARCHITECTURE ASSOCIATIONS =====")

print(
    results[
        results.group.str.contains(
            "residual"
        )
    ].round(6).to_string(index=False)
)

results.to_csv(
    output / "correlation_summary.csv",
    index=False
)

within.to_csv(
    output / "within_checkpoint_correlations.csv",
    index=False
)

summary.to_csv(
    output / "within_checkpoint_summary.csv"
)

print("\nSTABILITY_UTILITY_ANALYSIS_PASS")
