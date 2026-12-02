import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (
    Path(os.environ["SCRATCH"])
    / "MBD_PIA_2026/reports"
)

OLD = ROOT / "independent_ood"
VIM = ROOT / "independent_ood_vim_controlled"
OUT = ROOT / "ood_final_complete"

OUT.mkdir(parents=True, exist_ok=True)

base = pd.read_csv(
    OLD / "all_ood_results_per_partition.csv"
)

assert len(base) == 78

base.loc[
    base.method == "vim", "method"
] = "vim_v1"

records = []

for dataset in ["malevis", "malimg"]:

    for seed in [42, 43, 44]:

        path = VIM / f"{dataset}_seed{seed}.json"

        d = json.loads(path.read_text())

        assert d["validation_reproduced"] is True
        assert d["selection_on_test"] is False

        assert d["dataset"] == dataset
        assert d["seed"] == seed

        t = d["test"]

        linear = base[
            (base.dataset == dataset)
            & (base.seed == seed)
            & (base.method == "linear")
            & (base.score == "msp")
        ]

        assert len(linear) == 1

        np.testing.assert_allclose(
            t["known_macro_f1"],
            linear.known_macro_f1.iloc[0],
            atol=2e-5,
            rtol=0
        )

        records.append({
            "dataset": dataset,
            "seed": seed,
            "method": "vim_controlled",
            "score": "vim",
            "source": "historical_linear_controlled",
            "known_macro_f1": t["known_macro_f1"],
            **t["detection"]
        })

        print("CONTROLLED_VIM_PASS", dataset, seed)

df = pd.concat(
    [base, pd.DataFrame(records)],
    ignore_index=True
)

assert len(df) == 84

assert not df.duplicated([
    "dataset", "method", "score", "seed"
]).any()

metrics = [
    "known_macro_f1",
    "auroc",
    "aupr",
    "fpr95",
    "known_fpr",
    "unknown_tpr"
]

summary = (
    df.groupby([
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

assert len(summary) == 28

df.to_csv(
    OUT / "ood_all_partitions.csv",
    index=False
)

summary.to_csv(
    OUT / "ood_final_summary.csv",
    index=False
)

# Main manuscript table:
# retain ViM-v1 in the complete archive.

main = summary[
    summary.method != "vim_v1"
].copy()

assert len(main) == 26

main.to_csv(
    OUT / "ood_manuscript_summary.csv",
    index=False
)

# Paired descriptive AUROC comparisons
# against controlled ViM and Mahalanobis.

contrasts = []

for dataset in ["malevis", "malimg"]:

    group = df[df.dataset == dataset]

    reference = group[
        (group.method == "residual")
        & (group.score == "energy")
    ][["seed", "auroc"]]

    for method in [
        "vim_controlled",
        "mahalanobis",
        "knn_ood"
    ]:

        baseline = group[
            group.method == method
        ][["seed", "auroc"]]

        paired = reference.merge(
            baseline,
            on="seed",
            suffixes=("_roda", "_baseline"),
            validate="one_to_one"
        )

        assert len(paired) == 3

        for row in paired.itertuples():

            contrasts.append({
                "dataset": dataset,
                "baseline": method,
                "seed": row.seed,
                "roda_auroc": row.auroc_roda,
                "baseline_auroc": row.auroc_baseline,
                "delta_roda_minus_baseline":
                    row.auroc_roda-row.auroc_baseline
            })

pd.DataFrame(contrasts).to_csv(
    OUT / "paired_auroc_contrasts.csv",
    index=False
)

print("\n===== FINAL OOD RESULTS =====")

print(
    main[[
        "dataset",
        "method",
        "score",
        "known_macro_f1_mean",
        "auroc_mean",
        "auroc_std",
        "aupr_mean",
        "fpr95_mean",
        "known_fpr_mean",
        "unknown_tpr_mean"
    ]].round(6).to_string(index=False)
)

print("\n===== FINAL COUNTS =====")
print("Partition-level records:", len(df))
print("Complete summary:", len(summary))
print("Manuscript summary:", len(main))

print("\nOOD_FINAL_CONSOLIDATION_PASS")
