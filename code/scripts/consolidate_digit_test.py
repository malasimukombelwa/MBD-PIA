import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "diagnostics/digit_adv_test"
predictions = root / "predictions/digit_adv_test"
output = root / "reports/digit_target_test"

output.mkdir(parents=True, exist_ok=True)

records = []
sweeps = []

for path in sorted(source.glob("*/native_summary.json")):

    row = json.loads(path.read_text())
    meta = row.pop("source_metadata")

    row.update({
        "configuration": path.parent.name,
        "target": meta["target"],
        "seed": int(meta["seed"]),
        "method": meta["method"],
        "split": meta["split"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "selection_sha256": meta["selection_sha256"],
    })

    records.append(row)

    curve = pd.read_csv(
        path.parent / "intervention_metrics.csv"
    )

    for key in [
        "configuration", "target",
        "seed", "method", "split"
    ]:
        curve[key] = row[key]

    sweeps.append(curve)

df = pd.DataFrame(records)

assert len(df) == 46
assert df.configuration.is_unique
assert df.checkpoint_sha256.is_unique
assert (df.split == "target_test").all()

assert not df.duplicated([
    "target", "seed", "method"
]).any()

assert (df.threshold_mismatches == 0).all()

assert np.allclose(
    df.NPU,
    df.CR - df.HR
)

assert np.allclose(
    df.IR,
    df.CR + df.HR + df.NFR
)

df.to_csv(
    output / "native_metrics_all_runs.csv",
    index=False
)

curves = pd.concat(
    sweeps,
    ignore_index=True
)

assert len(curves) == 46 * 7

curves.to_csv(
    output / "beta_sweep_all_runs.csv",
    index=False
)

metrics = [
    "semantic_macro_f1",
    "fused_macro_f1",
    "delta_macro_f1",
    "IR",
    "CR",
    "HR",
    "NFR",
    "NPU",
    "oracle_gain_over_fusion"
]

summary = (
    df.groupby(["target", "method"])[metrics]
    .agg(["mean", "std"])
)

summary.to_csv(
    output / "domain_method_summary.csv"
)

print("===== DOMAIN / METHOD SUMMARY =====")

print(
    df.groupby(["target", "method"])[metrics]
    .mean()
    .round(6)
    .to_string()
)

print("\n===== GLOBAL METHOD SUMMARY =====")

global_summary = (
    df.groupby("method")[metrics]
    .mean()
)

global_summary.to_csv(
    output / "global_method_summary.csv"
)

print(global_summary.round(6).to_string())

# Equal weighting of the five target domains.
balanced = (
    df.groupby(["method", "target"])[metrics]
    .mean()
    .groupby("method")
    .mean()
)

balanced.to_csv(
    output / "domain_balanced_summary.csv"
)

print("\n===== DOMAIN-BALANCED SUMMARY =====")
print(balanced.round(6).to_string())

# Paired ADV vs ADV-PS comparison.
adv = df[df.method == "roda_adv"]

ps = df[df.method == "roda_adv_ps"]

pairs = adv.merge(
    ps,
    on=["target", "seed"],
    suffixes=("_adv", "_ps"),
    validate="one_to_one"
)

assert len(pairs) == 23

# Verify that paired models use identical observations.
assert (
    pairs.selection_sha256_adv
    == pairs.selection_sha256_ps
).all(), "Paired sample selections differ"

assert (pairs.n_adv == pairs.n_ps).all()

# Check labels and observation positions independently.
for row in pairs.itertuples():

    a = predictions / row.configuration_adv
    b = predictions / row.configuration_ps

    with np.load(
        a / "components.npz",
        allow_pickle=False
    ) as da, np.load(
        b / "components.npz",
        allow_pickle=False
    ) as db:

        assert np.array_equal(
            da["positions"], db["positions"]
        )

        assert np.array_equal(
            da["labels"], db["labels"]
        )

for metric in metrics:

    pairs[f"diff_{metric}"] = (
        pairs[f"{metric}_ps"]
        - pairs[f"{metric}_adv"]
    )

pairs.to_csv(
    output / "paired_adv_vs_ps.csv",
    index=False
)

diff_cols = [
    f"diff_{m}" for m in metrics
]

print("\n===== PAIRED ADV-PS MINUS ADV =====")

print(
    pairs.groupby("target")[diff_cols]
    .mean()
    .round(6)
    .to_string()
)

print("\n===== DOMAIN-BALANCED PAIRED DIFFERENCES =====")

print(
    pairs.groupby("target")[diff_cols]
    .mean()
    .mean()
    .round(6)
    .to_string()
)

print("\n===== UTILITY DISTRIBUTION =====")

for method, g in df.groupby("method"):

    print(
        method,
        "positive:", int((g.NPU > 0).sum()),
        "negative:", int((g.NPU < 0).sum()),
        "zero:", int((g.NPU == 0).sum()),
        "inactive:", int((g.IR == 0).sum())
    )

print("\nTOTAL CHECKPOINTS:", len(df))
print("PAIRED COMPARISONS:", len(pairs))
print("TOTAL BETA CONFIGURATIONS:", len(curves))

print("\nDIGIT_TARGET_TEST_CONSOLIDATION_PASS")
