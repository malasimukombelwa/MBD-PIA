import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

out = root / "reports/digit_utility_transfer"
out.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(
    root / "reports/digit_validation/native_metrics_all_runs.csv"
)

test = pd.read_csv(
    root / "reports/digit_target_test/native_metrics_all_runs.csv"
)

assert len(val) == len(test) == 46

assert (val.split == "source_val").all()
assert (test.split == "target_test").all()

keys = [
    "checkpoint_sha256",
    "target",
    "seed",
    "method"
]

pairs = val.merge(
    test,
    on=keys,
    suffixes=("_val", "_test"),
    validate="one_to_one"
)

assert len(pairs) == 46

assert (pairs.threshold_mismatches_val == 0).all()
assert (pairs.threshold_mismatches_test == 0).all()

metrics = [
    "IR", "CR", "HR", "NFR", "NPU",
    "delta_macro_f1",
    "oracle_gain_over_fusion"
]

for metric in metrics:
    pairs[f"transfer_{metric}"] = (
        pairs[f"{metric}_test"]
        - pairs[f"{metric}_val"]
    )

def classify(x):
    return np.select(
        [x > 1e-12, x < -1e-12],
        ["positive", "negative"],
        default="zero"
    )

pairs["utility_val"] = classify(pairs.NPU_val)
pairs["utility_test"] = classify(pairs.NPU_test)

pairs["sign_reversal"] = (
    pairs.NPU_val * pairs.NPU_test < 0
)

pairs["benefit_lost"] = (
    (pairs.NPU_val > 1e-12)
    & (pairs.NPU_test <= 1e-12)
)

pairs["benefit_preserved"] = (
    (pairs.NPU_val > 1e-12)
    & (pairs.NPU_test > 1e-12)
)

pairs["new_benefit"] = (
    (pairs.NPU_val <= 1e-12)
    & (pairs.NPU_test > 1e-12)
)

order = ["negative", "zero", "positive"]

transition = pd.crosstab(
    pairs.utility_val,
    pairs.utility_test
).reindex(
    index=order,
    columns=order,
    fill_value=0
)

assert transition.to_numpy().sum() == 46

print("===== DIGIT UTILITY TRANSITION =====")
print(transition.to_string())

for method, group in pairs.groupby("method"):

    print(f"\n===== {method.upper()} =====")

    matrix = pd.crosstab(
        group.utility_val,
        group.utility_test
    ).reindex(
        index=order,
        columns=order,
        fill_value=0
    )

    print(matrix.to_string())

    print("Sign reversals:", group.sign_reversal.sum())
    print("Benefits lost:", group.benefit_lost.sum())
    print("Benefits preserved:", group.benefit_preserved.sum())
    print("New benefits:", group.new_benefit.sum())

    matrix.to_csv(
        out / f"{method}_transition.csv"
    )

cols = [
    "IR_val", "IR_test",
    "NPU_val", "NPU_test",
    "transfer_NPU",
    "transfer_delta_macro_f1"
]

summary = pairs.groupby(
    ["target", "method"]
)[cols].mean()

balanced = summary.groupby("method").mean()

print("\n===== DOMAIN TRANSFER =====")
print(summary.round(6).to_string())

print("\n===== DOMAIN-BALANCED TRANSFER =====")
print(balanced.round(6).to_string())

print("\n===== GLOBAL TRANSFER =====")
print("Checkpoints:", len(pairs))
print("Sign reversals:", pairs.sign_reversal.sum())
print("Benefits lost:", pairs.benefit_lost.sum())
print("Benefits preserved:", pairs.benefit_preserved.sum())
print("New benefits:", pairs.new_benefit.sum())
print("USR:", pairs.sign_reversal.mean())

pairs.to_csv(
    out / "checkpoint_transfer.csv",
    index=False
)

transition.to_csv(
    out / "utility_transition_matrix.csv"
)

summary.to_csv(
    out / "domain_transfer_summary.csv"
)

balanced.to_csv(
    out / "domain_balanced_transfer.csv"
)

print("\nDIGIT_UTILITY_TRANSFER_PASS")
