#!/usr/bin/env python3

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score

from extract_cyber_components import (
    CYBER,
    load_checkpoint,
    read_blocks,
    extract,
    sha256
)


import sys

HISTORICAL_SCRIPTS = (
    Path(__file__).resolve().parent.parent
    / "legacy/cyber/training"
)

sys.path.insert(0, str(HISTORICAL_SCRIPTS))

from evaluate_roda_locked_test import (
    verified_test,
    validate_ck,
    sha as historical_sha
)

TEST_CACHES = {
    ("internvl3_2b", "malevis"): (
        "malevis_test_final_journal_cf8429a97a88d88cbf93",
        5042
    ),

    ("internvl3_2b", "malimg"): (
        "malimg_test_journal_8bf44cf90eed65d8b020",
        1642
    ),

    ("qwen25vl3b", "malevis"): (
        "malevis_test_final_929ed374db641598c6b4",
        5042
    ),

    ("qwen25vl3b", "malimg"): (
        "malimg_test_journal_950e859f7dd2620de52c",
        1642
    ),
}


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=512)

    args = p.parse_args()

    torch.set_num_threads(2)

    cp = Path(args.checkpoint)

    model, ck, architecture = load_checkpoint(cp)

    key = ck["encoder"], ck["dataset"]

    folder, expected_n = TEST_CACHES[key]

    cache = (
        CYBER / "cache"
        / ck["encoder"]
        / folder
    )


    # Reuse the original verified test protocol.
    z, y, paths, contract = verified_test(
        CYBER,
        ck["encoder"],
        ck["dataset"],
        ck["dimension"],
        expected_n
    )

    assert len(z) == expected_n
    assert z.shape[1] == ck["dimension"]

    k = ck["head_config"]["prototypes_per_class"]

    validate_ck(
        ck,
        ck["encoder"],
        ck["dataset"],
        ck["method"],
        k,
        ck["seed"],
        ck["dimension"],
        contract
    )

    test_hashes = set(contract["input_hashes"])
    test_paths = set(contract["input_paths"])

    class_map = (
        CYBER / "configs"
        / f'{ck["dataset"]}_class_map.json'
    )

    expected_class_map = historical_sha(class_map)

    for split in ["train_contract", "val_contract"]:

        previous = ck[split]

        assert not (
            set(previous["input_hashes"])
            & test_hashes
        ), ("IMAGE_HASH_OVERLAP", split)

        assert not (
            set(previous["input_paths"])
            & test_paths
        ), ("IMAGE_PATH_OVERLAP", split)

        for current in [previous, contract]:

            if "dataset" in current:

                assert (
                    current["dataset"]
                    == ck["dataset"]
                )

            if current.get("class_map_sha256"):

                assert (
                    current["class_map_sha256"]
                    == expected_class_map
                )

        for field in [
            "visual_max_pixels",
            "visual_min_pixels"
        ]:

            if field in previous or field in contract:

                assert (
                    previous.get(field)
                    == contract.get(field)
                ), ("PREPROCESSING_MISMATCH", field)

    print("TEST_CONTRACT_COMPATIBILITY_PASS")
    print("TRAIN_VALIDATION_TEST_DISJOINT_PASS")

    classes = ck["head_config"]["classes"]

    assert np.isin(
        y, np.arange(classes)
    ).all()

    arrays, error, mismatches = extract(
        model, z, args.batch_size
    )

    native = arrays["native"].argmax(1)
    semantic = arrays["semantic"].argmax(1)

    assert mismatches == 0

    k = ck["head_config"]["prototypes_per_class"]

    method = f'roda_{ck["method"]}_k{k}'

    reference_path = (
        CYBER / "results/journal_tables"
        / "locked_independent_test_v1"
        / "test_predictions.csv"
    )

    ref = pd.read_csv(
        reference_path,
        dtype={"seed": str, "path": str}
    )

    ref = ref[
        (ref.encoder == ck["encoder"])
        & (ref.dataset == ck["dataset"])
        & (ref.method == method)
        & (ref.seed == str(ck["seed"]))
    ]

    checked = False
    reference_mismatches = None

    if len(ref):

        assert len(ref) == len(y)

        assert ref.path.is_unique

        current = pd.DataFrame({
            "path": paths,
            "current_true": y,
            "current_pred": native
        })

        joined = current.merge(
            ref[["path", "y_true", "y_pred"]],
            on="path",
            validate="one_to_one"
        )

        assert len(joined) == len(y)

        assert np.array_equal(
            joined.current_true,
            joined.y_true
        )

        reference_mismatches = int(
            (
                joined.current_pred
                != joined.y_pred
            ).sum()
        )

        assert reference_mismatches == 0, (
            "LOCKED_TEST_PREDICTION_MISMATCH",
            reference_mismatches
        )

        checked = True

    positions = np.arange(len(y))

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    np.savez_compressed(
        output / "components.npz",
        **arrays,
        labels=y,
        positions=positions
    )

    pd.DataFrame({
        "position": positions,
        "label": y,
        "path": paths
    }).to_csv(
        output / "samples.csv",
        index=False
    )

    metadata = {
        "checkpoint": str(cp.resolve()),
        "checkpoint_sha256": sha256(cp),
        "cache_path": str(cache.resolve()),

        "cache_contract_sha256": sha256(
            cache / "contract.json"
        ),

        "encoder": ck["encoder"],
        "dataset": ck["dataset"],
        "method": ck["method"],
        "variant": method,
        "architecture": architecture,
        "seed": int(ck["seed"]),
        "split": "independent_test",

        "n_samples": len(y),
        "n_classes": classes,

        "native_accuracy": float(
            (native == y).mean()
        ),

        "semantic_accuracy": float(
            (semantic == y).mean()
        ),

        "native_macro_f1": float(
            f1_score(
                y, native,
                labels=np.arange(classes),
                average="macro",
                zero_division=0
            )
        ),

        "semantic_macro_f1": float(
            f1_score(
                y, semantic,
                labels=np.arange(classes),
                average="macro",
                zero_division=0
            )
        ),

        "native_prediction_mismatches": mismatches,
        "max_reconstruction_error": error,
        "complementary_includes_gate": True,

        "residual_active": (
            architecture != "prototype_only"
        ),

        "codes_meaningful": (
            architecture == "quantized_residual"
        ),

        "historical_test_reference_checked": checked,

        "historical_test_prediction_mismatches":
            reference_mismatches,

        "exact_image_split_overlap": 0,
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print(json.dumps(metadata, indent=2))

    print("MBD_CYBER_TEST_EXTRACTION_PASS")


if __name__ == "__main__":
    main()
