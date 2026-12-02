import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"])

SOURCE = (
    ROOT / "RODA_VLM_CYBER_2026"
    / "results/jisa_pgd_budget_sweep_v2"
)

OUT = ROOT / "MBD_PIA_2026/reports/cyber_adversarial"
OUT.mkdir(parents=True, exist_ok=True)

files = sorted(SOURCE.rglob("*.csv"))

assert files

print("DISCOVERED_CSV_FILES:", len(files))

required = {
    "attack", "epsilon_255", "prediction",
    "wrong", "loss", "linf", "task_index",
    "true_label", "clean_prediction",
    "pgd_steps", "pgd_restarts", "alpha_255",
    "configuration", "attack_version",
    "evaluation_attention", "gradient_attention",
    "gradient_preprocessing"
}

frames = []
inventory = []

for path in files:

    d = pd.read_csv(path)

    missing = required - set(d.columns)

    if missing or d.empty:

        inventory.append({
            "file": str(path),
            "status": "SKIPPED",
            "rows": len(d),
            "missing": ";".join(sorted(missing))
        })

        continue

    match = re.fullmatch(
        r"(.+)_idx(\d+)\.csv", path.name
    )

    if match:

        assert d.configuration.eq(match.group(1)).all()
        assert d.task_index.eq(int(match.group(2))).all()

    d["source_file"] = str(path)
    frames.append(d)

    inventory.append({
        "file": str(path),
        "status": "VALID",
        "rows": len(d)
    })

inv = pd.DataFrame(inventory)

inv.to_csv(
    OUT / "pgd_file_inventory.csv",
    index=False
)

print("\n===== FILE INVENTORY =====")
print(inv.status.value_counts().to_string())

assert frames

df = pd.concat(frames, ignore_index=True)

numeric = [
    "epsilon_255", "prediction", "wrong",
    "loss", "linf", "task_index", "true_label",
    "clean_prediction", "pgd_steps",
    "pgd_restarts", "alpha_255"
]

for c in numeric:
    df[c] = pd.to_numeric(df[c], errors="raise")

assert np.isfinite(df[numeric]).all().all()

assert df.wrong.isin([0, 1]).all()

assert np.array_equal(
    df.wrong.to_numpy(),
    (df.prediction != df.true_label).astype(int)
)

assert (df.epsilon_255 >= 0).all()
assert (df.linf >= 0).all()

assert (
    df.linf <= df.epsilon_255/255 + 1e-6
).all(), "PGD_BUDGET_VIOLATION"

raw_rows = len(df)

df = df.drop_duplicates(
    subset=[
        c for c in df.columns
        if c != "source_file"
    ]
).copy()

keys = [
    "configuration",
    "attack_version",
    "attack",
    "task_index",
    "epsilon_255"
]

conflicts = df[df.duplicated(keys, keep=False)]

if len(conflicts):

    conflicts.to_csv(
        OUT / "pgd_conflicting_duplicates.csv",
        index=False
    )

    raise RuntimeError(
        f"Conflicting duplicates: {len(conflicts)}"
    )

reference_keys = [
    "configuration",
    "attack_version",
    "attack",
    "task_index"
]

for c in ["true_label", "clean_prediction"]:

    assert (
        df.groupby(reference_keys)[c]
        .nunique().max() == 1
    ), f"REFERENCE_MISMATCH_{c}"

protocol = [
    "attack_version", "attack",
    "pgd_steps", "pgd_restarts",
    "evaluation_attention", "gradient_attention",
    "gradient_preprocessing"
]

protocol_inventory = (
    df.groupby(protocol, dropna=False)
    .size()
    .reset_index(name="rows")
)

protocol_inventory.to_csv(
    OUT / "pgd_protocol_inventory.csv",
    index=False
)

print("\n===== DATA INTEGRITY =====")
print("Raw rows:", raw_rows)
print("Exact duplicates removed:", raw_rows-len(df))
print("Unique rows:", len(df))
print("Budget violations: 0")

print("\n===== PROTOCOL =====")
print(protocol_inventory.to_string(index=False))

df["clean_correct"] = (
    df.clean_prediction == df.true_label
)

df["robust_correct"] = (
    df.prediction == df.true_label
)

df["attack_success"] = (
    df.clean_correct & ~df.robust_correct
)

df["recovery"] = (
    ~df.clean_correct & df.robust_correct
)

df["prediction_changed"] = (
    df.prediction != df.clean_prediction
)

group_columns = [
    "configuration",
    *protocol,
    "epsilon_255",
    "alpha_255"
]

records = []

for key, d in df.groupby(
    group_columns, dropna=False
):

    n = len(d)
    clean = int(d.clean_correct.sum())
    robust = int(d.robust_correct.sum())
    success = int(d.attack_success.sum())
    recovery = int(d.recovery.sum())

    assert clean-robust == success-recovery

    records.append({
        **dict(zip(group_columns, key)),
        "n_samples": n,
        "n_classes_present": d.true_label.nunique(),
        "n_clean_correct": clean,
        "n_robust_correct": robust,
        "n_attack_success": success,
        "n_wrong_to_correct": recovery,
        "clean_accuracy": clean/n,
        "robust_accuracy": robust/n,
        "accuracy_drop": (clean-robust)/n,
        "attack_success_rate":
            success/clean if clean else np.nan,
        "prediction_change_rate":
            d.prediction_changed.mean(),
        "mean_linf": d.linf.mean(),
        "max_linf": d.linf.max(),
        "mean_loss": d.loss.mean()
    })

summary = pd.DataFrame(records)

coverage = []

for key, d in df.groupby(
    ["configuration", *protocol],
    dropna=False
):

    reference = set(d.task_index)

    for epsilon, subset in d.groupby("epsilon_255"):

        observed = set(subset.task_index)
        missing = reference - observed

        coverage.append({
            **dict(zip(["configuration", *protocol], key)),
            "epsilon_255": epsilon,
            "n_observed": len(observed),
            "n_union": len(reference),
            "n_missing": len(missing),
            "missing_indices":
                ";".join(map(str, sorted(missing)))
        })

coverage = pd.DataFrame(coverage)

df.to_csv(
    OUT / "pgd_sample_level_results.csv",
    index=False
)

summary.to_csv(
    OUT / "pgd_budget_summary.csv",
    index=False
)

coverage.to_csv(
    OUT / "pgd_sample_coverage.csv",
    index=False
)

print("\n===== CONFIGURATION INVENTORY =====")

print(
    df.groupby("configuration")
    .agg(
        samples=("task_index", "nunique"),
        budgets=("epsilon_255", "nunique"),
        rows=("task_index", "size")
    )
    .to_string()
)

print("\n===== COVERAGE =====")
print("Configurations:", df.configuration.nunique())
print("Budgets:", sorted(df.epsilon_255.unique()))
print("Missing sample-budget pairs:", coverage.n_missing.sum())

if coverage.n_missing.sum():
    print("WARNING: INCOMPLETE_COVERAGE")

if not summary.duplicated(
    ["configuration", "epsilon_255"]
).any():

    for metric in [
        "clean_accuracy",
        "robust_accuracy",
        "attack_success_rate",
        "prediction_change_rate"
    ]:

        table = summary.pivot(
            index="configuration",
            columns="epsilon_255",
            values=metric
        )

        table.to_csv(OUT / f"{metric}_table.csv")

        print("\n=====", metric.upper(), "=====")
        print(table.round(6).to_string())

else:
    print("MULTIPLE_PROTOCOLS: SEE DETAILED CSV")

print("\nOUTPUT:", OUT)
print("CYBER_PGD_CONSOLIDATION_PASS")
