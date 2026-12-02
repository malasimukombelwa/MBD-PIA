import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "diagnostics/cyber_complete"
output = root / "reports/cyber_complete_validation"

output.mkdir(parents=True, exist_ok=True)

records = []
sweeps = []

for path in sorted(source.glob("*/native_summary.json")):

    row = json.loads(path.read_text())
    meta = row.pop("source_metadata")

    row.update({
        "configuration": path.parent.name,
        "encoder": meta["encoder"],
        "dataset": meta["dataset"],
        "method": meta["method"],
        "architecture": meta["architecture"],
        "seed": meta["seed"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
    })

    records.append(row)

    curve = pd.read_csv(
        path.parent / "intervention_metrics.csv"
    )

    for key in [
        "configuration", "encoder", "dataset",
        "method", "architecture", "seed"
    ]:
        curve[key] = row[key]

    sweeps.append(curve)

df = pd.DataFrame(records)

assert not df.empty
assert df.configuration.is_unique
assert df.checkpoint_sha256.is_unique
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

curves = pd.concat(sweeps, ignore_index=True)

curves.to_csv(
    output / "beta_sweep_all_runs.csv",
    index=False
)

# Preserve K1, K2 and K4 configurations separately.
df["variant"] = df.configuration.str.extract(
    r"(roda_.+)_seed\d+$"
)[0]

assert df.variant.notna().all()

group_keys = [
    "encoder", "dataset", "variant"
]

summary = (
    df.groupby(group_keys)
    .agg(
        runs=("seed", "count"),
        semantic_f1=("semantic_macro_f1", "mean"),
        native_f1=("fused_macro_f1", "mean"),
        delta_f1=("delta_macro_f1", "mean"),
        delta_f1_std=("delta_macro_f1", "std"),
        IR=("IR", "mean"),
        CR=("CR", "mean"),
        HR=("HR", "mean"),
        NFR=("NFR", "mean"),
        NPU=("NPU", "mean"),
        NPU_std=("NPU", "std"),
        oracle_gain=("oracle_gain_over_fusion", "mean"),
        threshold_mismatches=("threshold_mismatches", "sum"),
    )
    .reset_index()
)

summary.to_csv(
    output / "multiseed_summary.csv",
    index=False
)

print("===== CYBER MULTISEED SUMMARY =====")
print(summary.round(6).to_string(index=False))

print("\n===== ARCHITECTURE SUMMARY =====")

print(
    df.groupby("architecture")[
        ["IR", "CR", "HR", "NPU", "delta_macro_f1"]
    ].mean().round(6).to_string()
)

print("\n===== UTILITY DISTRIBUTION =====")

print("Positive:", (df.NPU > 0).sum())
print("Negative:", (df.NPU < 0).sum())
print("Zero:", (df.NPU == 0).sum())
print("No interventions:", (df.IR == 0).sum())

print("\n===== COMPLETENESS =====")
print("Completed:", len(df))
print("Expected:", 102)
print("Remaining:", 102-len(df))

print("\nOUTPUT:", output)
print("CYBER_CONSOLIDATION_PASS")
