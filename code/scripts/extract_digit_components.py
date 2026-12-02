#!/usr/bin/env python3
"""Extract frozen RODA components for MBD-PIA."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "legacy/digit")
)

sys.path.insert(
    0, str(ROOT / "legacy/diagnostics")
)

from roda_vlm.cache import read_cache

from roda_fusion_sensitivity import (
    load_model,
    branch_forward,
)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint", required=True
    )

    parser.add_argument(
        "--output", required=True
    )

    parser.add_argument(
        "--split",
        choices=["source_val", "target_test"],
        default="source_val",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--cap",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if args.batch_size <= 0 or args.cap < 0:
        parser.error("Invalid batch size or cap")

    torch.set_num_threads(2)

    cp = Path(args.checkpoint)

    if not cp.is_file():
        raise FileNotFoundError(cp)

    model, ck = load_model(cp)

    if ck.get("target_test_used") is not False:
        raise RuntimeError(
            "Invalid target-test leakage flag"
        )

    target = ck["target"]
    seed = int(ck["seed"])
    method = ck["method"]

    print("CHECKPOINT:", cp)
    print("TARGET:", target)
    print("SEED:", seed)
    print("METHOD:", method)
    print("CACHE:", ck["cache_path"])

    z, _, rows, contract = read_cache(
        Path(ck["cache_path"])
    )

    if contract != ck["cache_contract"]:
        raise RuntimeError(
            "Feature extraction contract mismatch"
        )

    if len(z) != len(rows):
        raise RuntimeError(
            "Feature and metadata length mismatch"
        )

    print("FEATURE SHAPE:", z.shape)

    print("AVAILABLE ROLES:")
    print(rows["role"].value_counts())

    if args.split == "source_val":

        mask = (
            (rows.role == "source_val")
            & (rows.domain != target)
        )

    else:

        mask = (
            (rows.role == "target_test")
            & (rows.domain == target)
        )

    positions = np.flatnonzero(
        mask.to_numpy()
    )

    if len(positions) == 0:
        raise RuntimeError(
            "No samples match the required split"
        )

    if args.cap and len(positions) > args.cap:

        rng = np.random.default_rng(42)

        positions = np.sort(
            rng.choice(
                positions,
                args.cap,
                replace=False,
            )
        )

    selected = rows.iloc[positions]

    labels = selected.label.to_numpy(
        dtype=np.int64
    )

    semantic_parts = []
    complementary_parts = []
    native_parts = []
    gates = []
    affinities = []
    codes = []

    with torch.inference_mode():

        for start in range(
            0, len(positions), args.batch_size
        ):

            ids = positions[
                start:start + args.batch_size
            ]

            x = torch.as_tensor(
                np.asarray(
                    z[ids], dtype=np.float32
                )
            )

            out, semantic, residual = (
                branch_forward(model, x)
            )

            native = out["logits"]

            torch.testing.assert_close(
                semantic + residual,
                native,
                atol=3e-5,
                rtol=3e-5,
            )

            semantic_parts.append(
                semantic.cpu().numpy()
            )

            complementary_parts.append(
                residual.cpu().numpy()
            )

            native_parts.append(
                native.cpu().numpy()
            )

            gates.append(
                out["gate"].cpu().numpy()
            )

            affinities.append(
                out["affinities"].cpu().numpy()
            )

            codes.append(
                out["codes"].cpu().numpy()
            )

    semantic = np.concatenate(semantic_parts)

    complementary = np.concatenate(
        complementary_parts
    )

    native = np.concatenate(native_parts)

    for array in (
        semantic, complementary, native
    ):
        if not np.isfinite(array).all():
            raise RuntimeError("Non-finite logits")

    pred_native = native.argmax(axis=1)

    pred_reconstructed = (
        semantic + complementary
    ).argmax(axis=1)

    mismatches = int(np.sum(
        pred_native != pred_reconstructed
    ))

    if mismatches:
        raise RuntimeError(
            f"Native prediction mismatches: "
            f"{mismatches}"
        )

    output = Path(args.output)

    output.mkdir(
        parents=True, exist_ok=False
    )

    np.savez_compressed(
        output / "components.npz",
        semantic=semantic,
        complementary=complementary,
        native=native,
        gate=np.concatenate(gates),
        affinities=np.concatenate(affinities),
        codes=np.concatenate(codes),
        labels=labels,
        positions=positions,
    )

    selected.to_csv(
        output / "samples.csv",
        index=False,
    )

    metadata = {
        "checkpoint": str(cp.resolve()),
        "checkpoint_sha256": sha256_file(cp),
        "cache_path": str(ck["cache_path"]),
        "target": str(target),
        "seed": seed,
        "method": str(method),
        "split": args.split,
        "sample_cap": args.cap,
        "n_samples": len(labels),
        "n_classes": semantic.shape[1],
        "native_prediction_mismatches": mismatches,
        "native_accuracy": float(
            (pred_native == labels).mean()
        ),
        "semantic_accuracy": float(
            (semantic.argmax(1) == labels).mean()
        ),
        "complementary_includes_gate": True,
        "selection_sha256": hashlib.sha256(
            positions.astype("<i8").tobytes()
        ).hexdigest(),
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(json.dumps(metadata, indent=2))
    print("MBD_COMPONENT_EXTRACTION_PASS")


if __name__ == "__main__":
    main()
