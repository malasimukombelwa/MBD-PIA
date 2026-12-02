import os
import hashlib
from pathlib import Path

import pandas as pd
import torch

root = Path(os.environ["CYBER"])

output = (
    Path(os.environ["DATA"])
    / "manifests"
)

output.mkdir(parents=True, exist_ok=True)

records = []

for method in [
    "proto", "residual", "rvq", "pair", "ps"
]:

    folder = (
        root / "results"
        / f"roda_{method}_malevis"
    )

    if not folder.exists():
        print("MISSING DIRECTORY:", folder)
        continue

    for cp in sorted(folder.rglob("best.pt")):

        # Load only trusted historical project checkpoints.
        ck = torch.load(
            cp,
            map_location="cpu",
            weights_only=False
        )

        cfg = ck["head_config"]

        train = ck["train_contract"]
        val = ck["val_contract"]

        assert ck["dimension"] == 2048
        assert cfg["classes"] == 26

        assert "qwen" in str(
            train["model"]
        ).lower()

        assert train["model"] == val["model"]

        assert train["revision"] == val["revision"]

        assert ck["normalization"] == (
            "l2_then_train_mean_std"
        )

        assert ck.get(
            "encoder", "qwen25vl3b"
        ) == "qwen25vl3b"

        assert ck.get(
            "dataset", "malevis"
        ) == "malevis"

        assert ck.get(
            "method", method
        ) == method

        k = int(cfg["prototypes_per_class"])

        seed = int(ck["seed"])

        if seed not in [42, 43, 44]:
            continue

        allowed_k = (
            [1, 2, 4]
            if method == "proto"
            else [2, 4]
        )

        if k not in allowed_k:
            continue

        records.append({
            "encoder": "qwen25vl3b",
            "dataset": "malevis",
            "method": f"roda_{method}_k{k}",
            "family": method,
            "k": k,
            "seed": seed,
            "dimension": ck["dimension"],
            "classes": cfg["classes"],
            "kind": ck["kind"],
            "val_macro_f1": ck["val_macro_f1"],
            "checkpoint_path": str(cp.resolve()),
            "checkpoint_sha256": hashlib.sha256(
                cp.read_bytes()
            ).hexdigest(),

            "has_encoder_metadata": "encoder" in ck,
            "has_dataset_metadata": "dataset" in ck,
            "has_method_metadata": "method" in ck,
        })

df = pd.DataFrame(records)

assert not df.empty

assert not df.duplicated([
    "method", "seed"
]).any()

df = df.sort_values(
    ["method", "seed"]
).reset_index(drop=True)

df.insert(0, "task_id", range(len(df)))

df.to_csv(
    output / "qwen_malevis_roda_manifest.csv",
    index=False
)

print("===== QWEN MALEVIS INVENTORY =====")

print(df[[
    "method",
    "seed",
    "dimension",
    "classes",
    "val_macro_f1"
]].to_string(index=False))

print("\n===== COVERAGE =====")

print(pd.crosstab(
    df.method,
    df.seed
).to_string())

print("\n===== MULTISEED PERFORMANCE =====")

print(
    df.groupby("method").val_macro_f1
    .agg(["count", "mean", "std"])
    .round(6)
    .to_string()
)

print("\nTOTAL:", len(df))
print("EXPECTED:", 33)
print("MISSING:", 33-len(df))

print("\nQWEN_MALEVIS_MANIFEST_PASS")
