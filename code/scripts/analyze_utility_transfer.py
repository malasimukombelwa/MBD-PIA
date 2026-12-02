import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

output = root / "reports/utility_transfer"
output.mkdir(parents=True, exist_ok=True)

def collect(folder, split):

    records = []

    for path in sorted(folder.glob("*/native_summary.json")):

        row = json.loads(path.read_text())
        meta = row.pop("source_metadata")

        assert meta["split"] == split

        records.append({
            "configuration": path.parent.name,
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "encoder": meta["encoder"],
            "dataset": meta["dataset"],
            "method": meta["method"],
            "architecture": meta["architecture"],
            "seed": meta["seed"],
            **row
        })

    return pd.DataFrame(records)

val = collect(
    root / "diagnostics/cyber_complete",
    "validation"
)

test = collect(
    root / "diagnostics/cyber_independent_test",
    "independent_test"
)

print("VALIDATION:", len(val))
print("TEST:", len(test))

assert len(val) == 102
assert len(test) == 102

pairs = val.merge(
    test,
    on=[
        "checkpoint_sha256",
        "encoder",
        "dataset",
        "method",
        "architecture",
        "seed"
    ],
    suffixes=("_val", "_test"),
    validate="one_to_one"
)

assert len(pairs) == 102

assert (
    pairs.threshold_mismatches_val == 0
).all()

assert (
    pairs.threshold_mismatches_test == 0
).all()

active = pairs[
    pairs.architecture != "prototype_only"
].copy()

assert len(active) == 72

metrics = [
    "IR", "CR", "HR", "NFR",
    "NPU", "delta_macro_f1",
    "oracle_gain_over_fusion"
]

for metric in metrics:

    active[f"transfer_{metric}"] = (
        active[f"{metric}_test"]
        - active[f"{metric}_val"]
    )

def utility_sign(x):

    return np.select(
        [x > 1e-12, x < -1e-12],
        ["positive", "negative"],
        default="zero"
    )

active["utility_val"] = utility_sign(
    active.NPU_val
)

active["utility_test"] = utility_sign(
    active.NPU_test
)

active["sign_reversal"] = (
    active.NPU_val * active.NPU_test < 0
)

active["benefit_lost"] = (
    (active.NPU_val > 1e-12)
    & (active.NPU_test <= 1e-12)
)

active["new_benefit"] = (
    (active.NPU_val <= 1e-12)
    & (active.NPU_test > 1e-12)
)

active["variant"] = (
    active.configuration_val.str.extract(
        r"(roda_.+)_seed\d+$"
    )[0]
)

assert active.variant.notna().all()

transition = pd.crosstab(
    active.utility_val,
    active.utility_test
).reindex(
    index=["negative", "zero", "positive"],
    columns=["negative", "zero", "positive"],
    fill_value=0
)

print("\n===== UTILITY TRANSITION MATRIX =====")
print(transition)

print("\n===== TRANSFER BY ENCODER / DATASET =====")

summary = active.groupby(
    ["encoder", "dataset"]
)[[
    "IR_val", "IR_test",
    "CR_val", "CR_test",
    "HR_val", "HR_test",
    "NPU_val", "NPU_test",
    "transfer_NPU",
    "transfer_delta_macro_f1"
]].mean()

print(summary.round(6).to_string())

print("\n===== TRANSFER BY VARIANT =====")

variant = active.groupby(
    ["encoder", "dataset", "variant"]
)[[
    "NPU_val", "NPU_test",
    "transfer_NPU",
    "transfer_IR",
    "transfer_delta_macro_f1"
]].mean()

print(variant.round(6).to_string())

print("\n===== SIGN REVERSAL =====")

print("Active checkpoints:", len(active))
print("Sign reversals:", active.sign_reversal.sum())
print("Benefits lost:", active.benefit_lost.sum())
print("New benefits:", active.new_benefit.sum())

print("USR:", active.sign_reversal.mean())

print("\n===== TEST UTILITY DISTRIBUTION =====")

print(active.utility_test.value_counts())

print(
    "No test interventions:",
    (active.IR_test == 0).sum()
)

pairs.to_csv(
    output / "all_checkpoint_pairs.csv",
    index=False
)

active.to_csv(
    output / "active_checkpoint_transfer.csv",
    index=False
)

transition.to_csv(
    output / "utility_transition_matrix.csv"
)

summary.to_csv(
    output / "encoder_dataset_transfer.csv"
)

variant.to_csv(
    output / "variant_transfer.csv"
)

print("\nUTILITY_TRANSFER_PASS")
