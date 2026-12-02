import os
import json
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

CYBER = (
    Path(os.environ["SCRATCH"])
    / "RODA_VLM_CYBER_2026"
)

SOURCE = ROOT / "reports/independent_ood"

HIST = (
    CYBER
    / "results/jisa_generalization_parallel_v1"
    / "final_test_v1/results"
)

files = sorted(SOURCE.glob("*.json"))

print("NEW BASELINE RESULTS:", len(files))

assert len(files) == 18

records = []

for path in files:

    d = json.loads(path.read_text())

    assert d["selection_on_test"] is False

    records.append({
        "dataset": d["dataset"],
        "seed": d["seed"],
        "method": d["method"],
        "score": d["method"],
        "source": "independent_baseline",
        **d["results"]["test"]
    })

new = pd.DataFrame(records)

assert not new.duplicated([
    "dataset", "method", "seed"
]).any()

for dataset in ["malevis", "malimg"]:

    for method in [
        "linear", "mlp",
        "proto", "residual", "rvq"
    ]:

        for seed in [42, 43, 44]:

            path = (
                HIST
                / f"{dataset}_{method}_seed{seed}_k2.json"
            )

            d = json.loads(path.read_text())

            for score in ["msp", "energy"]:

                records.append({
                    "dataset": dataset,
                    "seed": seed,
                    "method": method,
                    "score": score,
                    "source": "historical",
                    "known_macro_f1": d[
                        "known_macro_f1"
                    ],
                    **d["detection"][score]
                })

all_results = pd.DataFrame(records)

assert len(all_results) == 78

metrics = [
    "known_macro_f1",
    "auroc",
    "aupr",
    "fpr95",
    "known_fpr",
    "unknown_tpr"
]

summary = (
    all_results.groupby([
        "dataset", "method", "score"
    ])[metrics]
    .agg(["mean", "std"])
    .reset_index()
)

summary.columns = [
    "_".join(
        str(x) for x in col if x
    )
    for col in summary.columns
]

assert len(summary) == 26

all_results.to_csv(
    SOURCE / "all_ood_results_per_partition.csv",
    index=False
)

summary.to_csv(
    SOURCE / "all_ood_summary.csv",
    index=False
)

print("\n===== OOD COMPARISON =====")

columns = [
    "dataset", "method", "score",
    "known_macro_f1_mean",
    "auroc_mean", "auroc_std",
    "aupr_mean", "fpr95_mean",
    "known_fpr_mean", "unknown_tpr_mean"
]

print(
    summary[columns]
    .round(6)
    .to_string(index=False)
)

print("\nINDEPENDENT_OOD_CONSOLIDATION_PASS")
