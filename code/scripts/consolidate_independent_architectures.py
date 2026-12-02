import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (
    Path(os.environ["SCRATCH"])
    / "MBD_PIA_2026"
    / "reports/independent_architectures"
)

folders = sorted(
    p for p in ROOT.iterdir()
    if (p / "metadata.json").is_file()
)

assert len(folders) == 12

classification = []
interventions = []

for folder in folders:

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    assert meta["selection_on_test"] is False
    assert meta["primary_frozen"] is True
    assert meta["n_beta_conditions"] == 91

    a = pd.read_csv(
        folder / "classification_metrics.csv"
    )

    b = pd.read_csv(
        folder / "intervention_metrics.csv"
    )

    assert len(a) == 8
    assert len(b) == 91

    assert (
        b.threshold_mismatches == 0
    ).all()

    classification.append(a)
    interventions.append(b)

    print("TASK_INTEGRITY_PASS", folder.name)

a = pd.concat(
    classification,
    ignore_index=True
)

b = pd.concat(
    interventions,
    ignore_index=True
)

assert len(a) == 96
assert len(b) == 1092

a.to_csv(
    ROOT / "all_classification_metrics.csv",
    index=False
)

b.to_csv(
    ROOT / "all_intervention_metrics.csv",
    index=False
)

classification_summary = (
    a.groupby([
        "encoder",
        "dataset",
        "method",
        "split"
    ])[[
        "accuracy",
        "macro_f1",
        "balanced_accuracy"
    ]].agg(["mean", "std"]).reset_index()
)

classification_summary.columns = [
    "_".join(
        str(v) for v in col if v
    )
    for col in classification_summary.columns
]

classification_summary.to_csv(
    ROOT / "classification_summary.csv",
    index=False
)

native = b[b.beta == 1].copy()

assert len(native) == 156

metrics = [
    "IR", "CR", "HR", "NFR",
    "NPU", "IY", "delta_f1"
]

summary = (
    native.groupby([
        "encoder",
        "dataset",
        "split"
    ])[metrics]
    .mean()
    .reset_index()
)

summary.to_csv(
    ROOT / "native_intervention_summary.csv",
    index=False
)

# Clean validation-to-test utility transfer.

val = native[
    native.split == "val"
].copy()

test = native[
    native.split == "test"
].copy()

keys = ["encoder", "dataset", "seed"]

transfer = val.merge(
    test,
    on=keys,
    suffixes=("_val", "_test"),
    validate="one_to_one"
)

assert len(transfer) == 12

transfer["delta_NPU"] = (
    transfer.NPU_test
    - transfer.NPU_val
)

transfer["sign_reversal"] = (
    transfer.NPU_val
    * transfer.NPU_test < 0
)

transfer.to_csv(
    ROOT / "utility_transfer.csv",
    index=False
)

# Compare matched clean and corrupted utility.

corrupt = native[
    native.split == "test_corrupted"
].copy()

assert len(corrupt) == 132

paired = corrupt.merge(
    test[keys+["NPU", "delta_f1"]],
    on=keys,
    suffixes=("_corrupted", "_clean"),
    validate="many_to_one"
)

paired["delta_NPU"] = (
    paired.NPU_corrupted
    - paired.NPU_clean
)

paired.to_csv(
    ROOT / "corruption_utility.csv",
    index=False
)

# Count-weighted intervention yield.

pooled = []

for name, group in native.groupby(
    ["encoder", "dataset", "split"]
):

    flips = group.flips.sum()

    corrections = group.corrections.sum()
    harms = group.harms.sum()

    pooled.append({
        "encoder": name[0],
        "dataset": name[1],
        "split": name[2],

        "flips": flips,
        "corrections": corrections,
        "harms": harms,

        "pooled_IY": (
            (corrections-harms)/flips
            if flips else np.nan
        )
    })

pd.DataFrame(pooled).to_csv(
    ROOT / "pooled_intervention_yield.csv",
    index=False
)

print("\n===== CLEAN CLASSIFICATION =====")

print(
    classification_summary[
        classification_summary.split == "test"
    ].round(6).to_string(index=False)
)

print("\n===== NATIVE INTERVENTION SUMMARY =====")

print(
    summary.round(6).to_string(index=False)
)

print("\n===== UTILITY TRANSFER =====")

print(
    transfer[
        keys+[
            "NPU_val",
            "NPU_test",
            "delta_NPU",
            "sign_reversal"
        ]
    ].round(6).to_string(index=False)
)

print("\n===== POOLED INTERVENTION YIELD =====")

print(
    pd.DataFrame(pooled)
    .round(6).to_string(index=False)
)

print("\n===== FINAL COUNTS =====")

print("Tasks:", len(folders))
print("Classification evaluations:", len(a))
print("MBD-PIA conditions:", len(b))
print("Native fusion conditions:", len(native))
print("Corrupted conditions:", len(corrupt))
print("Eligible threshold checks:",
      b.threshold_eligible.sum())
print("Threshold mismatches:",
      b.threshold_mismatches.sum())

print("\nINDEPENDENT_ARCHITECTURE_CONSOLIDATION_PASS")
