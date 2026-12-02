#!/usr/bin/env python3
"""MBD-PIA: frozen Cyber classifier component extraction."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "legacy/cyber")
)

sys.path.insert(
    0, str(ROOT / "legacy/cyber/scripts")
)

from roda_vlm.models import (
    RODAHead,
    FeatureClassifier,
)

from unquantized_roda_head import (
    ContinuousResidualHead,
)

CYBER = (
    Path(os.environ["SCRATCH"])
    / "RODA_VLM_CYBER_2026"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_checkpoint(path):

    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    cfg = ck["head_config"]
    kind = ck["kind"]
    method = ck["method"]

    assert kind in {"proto", "roda"}

    assert (
        ck["normalization"]
        == "l2_then_train_mean_std"
    )

    if (
        method == "residual"
        or ck.get("ablation") == "continuous_residual"
    ):

        head = ContinuousResidualHead(
            ck["dimension"], cfg, kind=kind
        )

        architecture = "continuous_residual"

    elif kind == "proto":

        head = RODAHead(
            ck["dimension"], cfg, kind="proto"
        )

        architecture = "prototype_only"

    elif method in {"rvq", "pair", "ps"}:

        head = RODAHead(
            ck["dimension"], cfg, kind="roda"
        )

        architecture = "quantized_residual"

    else:

        raise ValueError(
            f"Unverified architecture: {method}"
        )

    sd = ck["state_dict"]

    model = FeatureClassifier(
        head,
        sd["mean"],
        sd["std"],
    )

    model.load_state_dict(
        sd, strict=True
    )

    model.eval()
    model.requires_grad_(False)

    print("ARCHITECTURE:", architecture)
    print("ENCODER:", ck["encoder"])
    print("DATASET:", ck["dataset"])
    print("METHOD:", method)
    print("SEED:", ck["seed"])

    return model, ck, architecture


def resolve_validation_cache(ck):

    folder = CYBER / "cache" / ck["encoder"]

    candidates = []

    for path in sorted(
        folder.glob(f'{ck["dataset"]}_val*')
    ):

        contract_file = path / "contract.json"

        if not contract_file.is_file():
            continue

        contract = json.loads(
            contract_file.read_text()
        )

        if contract == ck["val_contract"]:
            candidates.append(path)

    if len(candidates) != 1:

        raise RuntimeError(
            "Expected exactly one validation cache "
            f"matching checkpoint contract: {candidates}"
        )

    return candidates[0]


def read_blocks(folder):

    blocks = sorted(folder.glob("block_*.npz"))

    assert blocks, f"No blocks: {folder}"

    features = []
    labels = []
    paths = []

    cursor = 0

    for block in blocks:

        start, end = map(
            int, block.stem.split("_")[-2:]
        )

        assert start == cursor, (
            "BLOCK_GAP_OR_OVERLAP",
            block,
            cursor,
        )

        with np.load(
            block, allow_pickle=False
        ) as data:

            x = data["features"]
            y = data["labels"].reshape(-1)
            p = data["paths"].reshape(-1)

            assert x.ndim == 2

            assert (
                len(x) == len(y) == len(p)
                == end - start
            )

            assert np.isfinite(x).all()

            features.append(x.astype(np.float32))
            labels.append(y.astype(np.int64))
            paths.append(p.astype(str))

        cursor = end

    z = np.concatenate(features)
    y = np.concatenate(labels)
    p = np.concatenate(paths)

    assert len(set(p.tolist())) == len(p)

    contract = json.loads(
        (folder / "contract.json").read_text()
    )

    if "labels" in contract:

        assert np.array_equal(
            y, np.asarray(contract["labels"])
        )

    print("CACHE:", folder)
    print("BLOCKS:", len(blocks))
    print("FEATURE_SHAPE:", z.shape)

    return z, y, p, contract


@torch.inference_mode()
def extract(model, features, batch_size):

    collected = {
        "semantic": [],
        "complementary": [],
        "native": [],
        "gate": [],
        "affinities": [],
        "codes": [],
    }

    head = model.head
    max_error = 0.0
    mismatches = 0

    prototypes = F.normalize(
        head.prototypes.float(), dim=-1
    )

    for start in range(
        0, len(features), batch_size
    ):

        x = torch.as_tensor(
            features[start:start + batch_size],
            dtype=torch.float32
        )

        out = model(x)

        latent = out["latent"].float()

        sim = torch.einsum(
            "bh,cph->bcp",
            latent,
            prototypes,
        ) / head.cfg["temperature"]

        semantic = torch.logsumexp(
            sim, dim=2
        )

        native = out["logits"].float()

        if head.kind == "proto":

            complementary = torch.zeros_like(
                semantic
            )

            gate = torch.zeros(
                len(x), 1
            )

        else:

            gate = out["gate"].float()

            # Continuous head: quantized stores h - semantic.
            # RVQ head: quantized stores the codebook vector.

            residual_vector = out["quantized"]

            residual_logits = (
                head.residual_classifier(
                    residual_vector.float()
                )
            )

            complementary = (
                gate * residual_logits
            )

        reconstructed = semantic + complementary

        error = float(
            (native - reconstructed)
            .abs().max()
        )

        max_error = max(max_error, error)

        torch.testing.assert_close(
            reconstructed,
            native,
            atol=3e-5,
            rtol=3e-5,
        )

        mismatches += int(
            (
                native.argmax(1)
                != reconstructed.argmax(1)
            ).sum()
        )

        values = {
            "semantic": semantic,
            "complementary": complementary,
            "native": native,
            "gate": gate,
            "affinities": out["affinities"],
            "codes": out["codes"],
        }

        for key, value in values.items():

            assert torch.isfinite(value).all()

            collected[key].append(
                value.cpu().numpy()
            )

    assert mismatches == 0

    arrays = {
        key: np.concatenate(value)
        for key, value in collected.items()
    }

    return arrays, max_error, mismatches


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint", required=True
    )

    parser.add_argument(
        "--output", required=True
    )

    parser.add_argument(
        "--batch-size", type=int, default=256
    )

    args = parser.parse_args()

    assert args.batch_size > 0

    torch.set_num_threads(2)

    checkpoint = Path(args.checkpoint)

    assert checkpoint.is_file()

    model, ck, architecture = (
        load_checkpoint(checkpoint)
    )

    cache = resolve_validation_cache(ck)

    z, y, paths, contract = read_blocks(cache)

    assert contract == ck["val_contract"]

    assert z.shape[1] == ck["dimension"]

    n_classes = ck["head_config"]["classes"]

    assert y.min() >= 0
    assert y.max() < n_classes

    arrays, error, mismatches = extract(
        model, z, args.batch_size
    )

    native = arrays["native"].argmax(1)

    semantic = arrays["semantic"].argmax(1)

    native_f1 = f1_score(
        y, native,
        labels=np.arange(n_classes),
        average="macro",
        zero_division=0,
    )

    semantic_f1 = f1_score(
        y, semantic,
        labels=np.arange(n_classes),
        average="macro",
        zero_division=0,
    )

    reference_f1 = float(
        ck["val_macro_f1"]
    )

    reference_delta = abs(
        native_f1 - reference_f1
    )

    print("HISTORICAL_F1:", reference_f1)
    print("REPRODUCED_F1:", native_f1)
    print("F1_REPRODUCTION_ERROR:", reference_delta)

    # Fail closed: investigate any discrepancy
    # before accepting the exported components.

    assert reference_delta <= 1e-6, (
        "HISTORICAL_F1_MISMATCH",
        reference_f1,
        native_f1,
    )

    positions = np.arange(len(y))

    output = Path(args.output)

    output.mkdir(
        parents=True, exist_ok=False
    )

    np.savez_compressed(
        output / "components.npz",
        **arrays,
        labels=y,
        positions=positions,
    )

    pd.DataFrame({
        "position": positions,
        "label": y,
        "path": paths,
    }).to_csv(
        output / "samples.csv",
        index=False,
    )

    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "cache_path": str(cache.resolve()),
        "cache_contract_sha256": sha256(
            cache / "contract.json"
        ),
        "encoder": ck["encoder"],
        "dataset": ck["dataset"],
        "method": ck["method"],
        "architecture": architecture,
        "seed": int(ck["seed"]),
        "split": "validation",
        "n_samples": len(y),
        "n_classes": n_classes,
        "native_accuracy": float(
            (native == y).mean()
        ),
        "semantic_accuracy": float(
            (semantic == y).mean()
        ),
        "native_macro_f1": float(native_f1),
        "semantic_macro_f1": float(semantic_f1),
        "historical_macro_f1": reference_f1,
        "historical_f1_error": reference_delta,
        "max_reconstruction_error": error,
        "native_prediction_mismatches": mismatches,
        "complementary_includes_gate": True,
        "residual_active": head_is_active(model),
        "codes_meaningful": (
            architecture == "quantized_residual"
        ),
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(json.dumps(metadata, indent=2))

    print("MBD_CYBER_EXTRACTION_PASS")


def head_is_active(model):

    return model.head.kind == "roda"


if __name__ == "__main__":
    main()
