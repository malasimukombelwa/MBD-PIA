#!/usr/bin/env python3

import os
from pathlib import Path
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "RODA_VLM_CYBER_2026"

output = (
    Path(os.environ["SCRATCH"])
    / "MBD_PIA_2026"
    / "manifests"
)

output.mkdir(parents=True, exist_ok=True)

source = (
    root
    / "results/jisa_final_nov2026"
    / "multiseed_validation_raw.csv"
)

df = pd.read_csv(source)

required = {
    "encoder",
    "dataset",
    "method",
    "seed",
    "val_macro_f1",
    "path",
}

assert required.issubset(df.columns), df.columns

df["result_path"] = df["path"].map(
    lambda p: str(root / p)
)

df["checkpoint_path"] = df["result_path"].map(
    lambda p: str(Path(p).parent / "best.pt")
)

df["checkpoint_exists"] = df["checkpoint_path"].map(
    lambda p: Path(p).is_file()
)

df["result_exists"] = df["result_path"].map(
    lambda p: Path(p).is_file()
)

df.to_csv(
    output / "cyber_checkpoint_manifest.csv",
    index=False,
)

valid = df[
    df["checkpoint_exists"]
    & df["result_exists"]
].copy()

summary = (
    valid.groupby(
        ["encoder", "dataset", "method"],
        as_index=False,
    )
    .agg(
        n_checkpoints=("checkpoint_path", "nunique"),
        n_seeds=("seed", "nunique"),
        val_f1_mean=("val_macro_f1", "mean"),
        val_f1_std=("val_macro_f1", "std"),
    )
    .sort_values(
        ["encoder", "dataset", "val_f1_mean"],
        ascending=[True, True, False],
    )
)

summary.to_csv(
    output / "cyber_validation_inventory.csv",
    index=False,
)

print("===== CHECKPOINT INVENTORY =====")
print("Recorded:", len(df))
print("Available:", len(valid))
print("Missing:", int((~df.checkpoint_exists).sum()))

print("\n===== VALIDATION INVENTORY =====")
print(summary.to_string(index=False))

print("\n===== MISSING CHECKPOINTS =====")
print(
    df.loc[
        ~df.checkpoint_exists,
        "checkpoint_path"
    ].to_string(index=False)
)

assert len(valid) > 0, "No reusable checkpoint"

print("\nCYBER_MANIFEST_PASS")
