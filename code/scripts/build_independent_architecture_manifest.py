#!/usr/bin/env python3

import os
import json
import hashlib
from pathlib import Path

import torch
import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

CYBER = (
    Path(os.environ["SCRATCH"])
    / "RODA_VLM_CYBER_2026"
)

MANIFEST = (
    ROOT / "manifests/cyber_independent_test_tasks.csv"
)

PRED = ROOT / "predictions/cyber_independent_test"

OUT = (
    ROOT / "manifests"
    / "independent_architecture_tasks.csv"
)

manifest = pd.read_csv(MANIFEST)

assert len(manifest) == 102

records = []

EXPECTED = {
    "malevis": {
        "train": 7372,
        "val": 1301,
        "test": 5042,
        "classes": 26
    },
    "malimg": {
        "train": 5085,
        "val": 1291,
        "test": 1642,
        "classes": 24
    }
}


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def inventory(encoder, dataset):

    root = CYBER / "cache" / encoder

    result = []

    for path in sorted(
        root.glob(f"{dataset}_*/contract.json")
    ):

        contract = json.loads(
            path.read_text()
        )

        result.append({
            "path": path,
            "contract": contract
        })

        print(
            "CACHE_CANDIDATE",
            path.parent.name,
            "schema=", contract.get("schema"),
            "role=", contract.get("role"),
            "n=", len(contract.get("labels", []))
        )

    return result


def resolve_exact(candidates, reference, role):

    matched = [
        c for c in candidates
        if c["contract"] == reference
    ]

    assert len(matched) == 1, (
        "EXACT_CONTRACT_MATCH_FAILED",
        role,
        [str(c["path"]) for c in matched]
    )

    return matched[0]["path"]


def verify_cache(contract_path, expected_n):

    contract = json.loads(
        contract_path.read_text()
    )

    labels = np.asarray(
        contract["labels"], dtype=np.int64
    )

    paths = list(
        map(str, contract["input_paths"])
    )

    hashes = list(
        map(str, contract["input_hashes"])
    )

    assert len(labels) == expected_n
    assert len(paths) == expected_n
    assert len(hashes) == expected_n

    assert len(set(paths)) == expected_n
    assert len(set(hashes)) == expected_n

    blocks = []

    for f in contract_path.parent.glob(
        "block_*.npz"
    ):

        start, end = map(
            int, f.stem.split("_")[-2:]
        )

        blocks.append((start, end, f))

    blocks.sort()

    assert blocks

    cursor = 0
    dimension = None

    for start, end, f in blocks:

        assert start == cursor

        with np.load(
            f, allow_pickle=False
        ) as d:

            x = d["features"]
            y = d["labels"].reshape(-1)
            p = d["paths"].astype(str).reshape(-1)

            assert x.ndim == 2

            assert len(x) == end-start

            np.testing.assert_array_equal(
                y, labels[start:end]
            )

            np.testing.assert_array_equal(
                p, paths[start:end]
            )

            assert np.isfinite(x).all()

            if dimension is None:

                dimension = x.shape[1]

            assert x.shape[1] == dimension

        cursor = end

    assert cursor == expected_n

    assert not list(
        contract_path.parent.glob("*.partial")
    )

    print(
        "CACHE_INTEGRITY_PASS",
        contract_path.parent.name,
        "n=", expected_n,
        "dim=", dimension
    )

    return {
        "labels": labels,
        "paths": paths,
        "hashes": set(hashes),
        "dimension": dimension
    }


for (encoder, dataset), group in manifest.groupby(
    ["encoder", "dataset"]
):

    print("\n===== GROUP =====")
    print(encoder, dataset)

    expected = EXPECTED[dataset]

    candidates = inventory(
        encoder, dataset
    )

    reference = group[
        (group.method == "roda_pair_k2")
        & (group.seed == 42)
    ]

    assert len(reference) == 1, (
        "REFERENCE_CHECKPOINT_NOT_UNIQUE",
        encoder, dataset
    )

    row = reference.iloc[0]

    checkpoint_path = Path(
        row.checkpoint_path
    )

    assert sha256(checkpoint_path) == (
        row.checkpoint_sha256
    )

    ck = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    print(
        "TRAIN_REFERENCE_SCHEMA:",
        ck["train_contract"].get("schema")
    )

    print(
        "VAL_REFERENCE_SCHEMA:",
        ck["val_contract"].get("schema")
    )

    train = resolve_exact(
        candidates,
        ck["train_contract"],
        "train"
    )

    val = resolve_exact(
        candidates,
        ck["val_contract"],
        "val"
    )

    # Recover the independent test identity
    # from the previously evaluated checkpoint.

    pred_folder = PRED / row.output_id

    metadata = json.loads(
        (pred_folder / "metadata.json").read_text()
    )

    samples = pd.read_csv(
        pred_folder / "samples.csv"
    )

    assert len(samples) == expected["test"]
    assert samples.path.is_unique

    assert metadata["checkpoint_sha256"] == (
        row.checkpoint_sha256
    )

    test_matches = []

    for candidate in candidates:

        c = candidate["contract"]

        if c.get("role") not in {
            "test", "test_final"
        }:
            continue

        paths = list(
            map(str, c.get("input_paths", []))
        )

        labels = np.asarray(
            c.get("labels", [])
        )

        if len(paths) != expected["test"]:
            continue

        if paths != samples.path.astype(str).tolist():
            continue

        if not np.array_equal(
            labels,
            samples.label.to_numpy()
        ):
            continue

        test_matches.append(
            candidate["path"]
        )

    assert len(test_matches) == 1, (
        "TEST_CONTRACT_NOT_UNIQUE",
        encoder,
        dataset,
        [str(p) for p in test_matches]
    )

    test = test_matches[0]

    train_data = verify_cache(
        train, expected["train"]
    )

    val_data = verify_cache(
        val, expected["val"]
    )

    test_data = verify_cache(
        test, expected["test"]
    )

    # Verify exact hash separation across roles.

    assert not (
        train_data["hashes"]
        & val_data["hashes"]
    )

    assert not (
        train_data["hashes"]
        & test_data["hashes"]
    )

    assert not (
        val_data["hashes"]
        & test_data["hashes"]
    )

    assert (
        train_data["dimension"]
        == val_data["dimension"]
        == test_data["dimension"]
        == ck["dimension"]
    )

    classes = np.arange(
        expected["classes"]
    )

    np.testing.assert_array_equal(
        np.unique(train_data["labels"]),
        classes
    )

    for d in [val_data, test_data]:

        assert np.isin(
            d["labels"], classes
        ).all()

    print(
        "SPLIT_DISJOINTNESS_PASS",
        encoder, dataset
    )

    for seed in [42, 43, 44]:

        records.append({
            "task_id": len(records),
            "encoder": encoder,
            "dataset": dataset,
            "seed": seed,
            "dimension": ck["dimension"],
            "n_classes": expected["classes"],
            "train_cache": str(train.parent),
            "val_cache": str(val.parent),
            "test_cache": str(test.parent),
            "train_contract_sha256": sha256(train),
            "val_contract_sha256": sha256(val),
            "test_contract_sha256": sha256(test),
            "reference_checkpoint": str(
                checkpoint_path
            ),
            "reference_checkpoint_sha256": (
                row.checkpoint_sha256
            )
        })

    print(
        "INDEPENDENT_GROUP_PASS",
        encoder, dataset
    )

df = pd.DataFrame(records)

assert len(df) == 12

assert not df.duplicated([
    "encoder", "dataset", "seed"
]).any()

df.to_csv(OUT, index=False)

print("\n===== FINAL TASK MANIFEST =====")

print(
    df[[
        "task_id",
        "encoder",
        "dataset",
        "seed",
        "dimension",
        "n_classes"
    ]].to_string(index=False)
)

print("\nMANIFEST:", OUT)
print("TASKS:", len(df))

print("\nEXP23_MANIFEST_CREATION_PASS")
