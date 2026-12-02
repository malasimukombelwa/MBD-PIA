import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

out = root / "reports/utility_transfer"
out.mkdir(parents=True, exist_ok=True)


def collect(name, split):

    records = []

    for f in sorted(
        (root / "diagnostics" / name)
        .glob("*/native_summary.json")
    ):

        r = json.loads(f.read_text())
        m = r.pop("source_metadata")

        assert m["split"] == split

        records.append({
            **r,
            "configuration": f.parent.name,
            "checkpoint_sha256": m["checkpoint_sha256"],
            "encoder": m["encoder"],
            "dataset": m["dataset"],
            "method": m["method"],
            "architecture": m["architecture"],
            "seed": m["seed"]
        })

    df = pd.DataFrame(records)

    assert len(df) == 102
    assert df.checkpoint_sha256.is_unique
    assert (df.threshold_mismatches == 0).all()

    return df


val = collect("cyber_complete", "validation")
test = collect("cyber_independent_test", "independent_test")

test.to_csv(
    out / "cyber_test_native_metrics.csv",
    index=False
)

keys = [
    "checkpoint_sha256",
    "encoder", "dataset", "method",
    "architecture", "seed"
]

pairs = val.merge(
    test,
    on=keys,
    suffixes=("_val", "_test"),
    validate="one_to_one"
)

assert len(pairs) == 102

active = pairs[
    pairs.architecture != "prototype_only"
].copy()

assert len(active) == 72

for metric in ["IR", "CR", "HR", "NFR", "NPU",
               "delta_macro_f1"]:

    active[f"transfer_{metric}"] = (
        active[f"{metric}_test"]
        - active[f"{metric}_val"]
    )


def category(npu, ir):

    return np.select(
        [npu > 1e-12,
         npu < -1e-12,
         ir > 0],
        ["beneficial", "harmful", "balanced"],
        default="inactive"
    )


for split in ["val", "test"]:

    active[f"utility_{split}"] = category(
        active[f"NPU_{split}"],
        active[f"IR_{split}"]
    )

active["sign_reversal"] = (
    active.NPU_val * active.NPU_test < 0
)

active["benefit_lost"] = (
    (active.NPU_val > 1e-12)
    & (active.NPU_test <= 1e-12)
)

active["benefit_preserved"] = (
    (active.NPU_val > 1e-12)
    & (active.NPU_test > 1e-12)
)

active["new_benefit"] = (
    (active.NPU_val <= 1e-12)
    & (active.NPU_test > 1e-12)
)

order = [
    "beneficial", "harmful",
    "balanced", "inactive"
]

transition = pd.crosstab(
    active.utility_val,
    active.utility_test
).reindex(
    index=order,
    columns=order,
    fill_value=0
)

assert transition.to_numpy().sum() == 72

summary = active.groupby(
    ["encoder", "dataset", "architecture"]
)[[
    "IR_val", "IR_test",
    "NPU_val", "NPU_test",
    "transfer_NPU",
    "transfer_delta_macro_f1"
]].mean()

print("===== CYBER UTILITY TRANSITION =====")
print(transition.to_string())

print("\n===== TRANSFER SUMMARY =====")
print(summary.round(6).to_string())

print("\n===== TEST UTILITY DISTRIBUTION =====")
print(active.utility_test.value_counts())

print("\n===== GLOBAL TRANSFER =====")
print("Sign reversals:", active.sign_reversal.sum())
print("Benefits lost:", active.benefit_lost.sum())
print("Benefits preserved:", active.benefit_preserved.sum())
print("New benefits:", active.new_benefit.sum())
print("USR:", active.sign_reversal.mean())

pairs.to_csv(
    out / "all_checkpoint_pairs.csv",
    index=False
)

active.to_csv(
    out / "active_checkpoint_transfer.csv",
    index=False
)

transition.to_csv(
    out / "utility_transition_matrix.csv"
)

summary.to_csv(
    out / "transfer_summary.csv"
)

print("\nCYBER_FINAL_TRANSFER_PASS")
