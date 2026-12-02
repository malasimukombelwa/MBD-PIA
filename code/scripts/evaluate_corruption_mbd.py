import os
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score

from extract_cyber_components import (
    load_checkpoint,
    read_blocks,
    extract
)

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"
CYBER = Path(os.environ["SCRATCH"]) / "RODA_VLM_CYBER_2026"

BETAS = [0, .25, .5, 1, 2, 4, 8]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f1(y, p, k):
    return f1_score(
        y, p,
        labels=np.arange(k),
        average="macro",
        zero_division=0
    )


def intervention(y, a, b):

    flip = a != b
    correction = (a != y) & (b == y)
    harm = (a == y) & (b != y)
    neutral = flip & (a != y) & (b != y)

    ir = flip.mean()
    cr = correction.mean()
    hr = harm.mean()
    nfr = neutral.mean()

    assert np.isclose(ir, cr+hr+nfr)

    npu = cr-hr

    assert np.isclose(
        npu,
        (b == y).mean() - (a == y).mean()
    )

    return dict(
        IR=ir,
        CR=cr,
        HR=hr,
        NFR=nfr,
        NPU=npu,
        IY=npu/ir if ir else np.nan,
        oracle_gain_over_fusion=hr
    )


def verify_cache(task, ck, contract):

    assert contract["role"] == task.role

    assert contract["ood_schema"] == (
        "roda_cyber_controlled_shift_v1"
    )

    assert contract["ood_shift"] == task.corruption

    assert np.isclose(
        float(contract["ood_level"]),
        float(str(task.level).replace("p", "."))
    )

    protocol = CYBER / "configs/ood_v1/protocol.json"

    assert contract["ood_protocol_sha256"] == sha(protocol)

    for field in [
        "model", "revision", "prompt",
        "pooling", "dtype", "processor_fast",
        "manifest_sha256"
    ]:

        assert (
            ck["train_contract"][field]
            == ck["val_contract"][field]
            == contract[field]
        ), field

    for field in ["visual_max_pixels",
                  "visual_min_pixels"]:

        for split in ["train_contract", "val_contract"]:

            previous = ck[split]

            if field in previous or field in contract:

                assert (
                    previous.get(field)
                    == contract.get(field)
                ), field

    manifest_path = CYBER / "manifests" / (
        "malevis_final_splits.csv"
        if task.dataset == "malevis"
        else "malimg_clean24_v1.csv"
    )

    assert sha(manifest_path) == contract["manifest_sha256"]

    cm_path = (
        CYBER / "configs"
        / f"{task.dataset}_class_map.json"
    )

    cm = json.loads(cm_path.read_text())

    if contract.get("class_map_sha256"):
        assert contract["class_map_sha256"] == sha(cm_path)

    truth = pd.read_csv(manifest_path)

    truth = truth[
        truth.role == task.role
    ].set_index("path")

    assert truth.index.is_unique

    paths = contract["input_paths"]

    assert len(paths) == task.n_samples
    assert set(paths) == set(truth.index)

    ordered = truth.loc[paths]

    assert np.array_equal(
        ordered.sha256.to_numpy(),
        np.asarray(contract["input_hashes"])
    )

    assert np.array_equal(
        ordered.class_name.map(cm).to_numpy(),
        np.asarray(contract["labels"])
    )


def load_clean(task):

    name = (
        "cyber_complete"
        if task.split == "validation"
        else "cyber_independent_test"
    )

    folder = ROOT / "predictions" / name / task.checkpoint_id

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    assert meta["checkpoint_sha256"] == task.checkpoint_sha256

    samples = pd.read_csv(folder / "samples.csv")

    assert samples.path.is_unique

    with np.load(
        folder / "components.npz",
        allow_pickle=False
    ) as d:

        arrays = {key: d[key] for key in d.files}

    assert np.array_equal(
        samples.label.to_numpy(),
        arrays["labels"].reshape(-1)
    )

    return samples, arrays


def affinity_js(a, b):

    a = a.reshape(len(a), -1).astype(float)
    b = b.reshape(len(b), -1).astype(float)

    assert a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (a >= 0).all() and (b >= 0).all()

    a = np.clip(a, 1e-12, None)
    b = np.clip(b, 1e-12, None)

    a /= a.sum(1, keepdims=True)
    b /= b.sum(1, keepdims=True)

    m = (a+b)/2

    return .5*(
        (a*np.log(a/m)).sum(1)
        + (b*np.log(b/m)).sum(1)
    )


def evaluate(task, model, ck, architecture):

    cache = Path(task.cache_path)

    assert sha(
        cache / "contract.json"
    ) == task.cache_contract_sha256

    assert not list(cache.glob("*.partial"))

    z, y, paths, contract = read_blocks(cache)

    verify_cache(task, ck, contract)

    assert len(z) == task.n_samples
    assert z.shape[1] == ck["dimension"]

    assert np.array_equal(
        paths, np.asarray(contract["input_paths"])
    )

    assert np.array_equal(
        y, np.asarray(contract["labels"])
    )

    samples, clean = load_clean(task)

    idx = pd.Index(
        samples.path
    ).get_indexer(paths)

    assert (idx >= 0).all()
    assert len(np.unique(idx)) == len(y)

    assert len(y) == len(samples)

    clean = {
        key: value[idx]
        for key, value in clean.items()
    }

    assert np.array_equal(
        clean["labels"].reshape(-1), y
    )

    pert, error, mismatches = extract(model, z, 512)

    assert mismatches == 0

    k = pert["semantic"].shape[1]

    js = affinity_js(
        clean["affinities"],
        pert["affinities"]
    )

    # Defined only for actual quantized residual codes.
    code_agreement = np.nan

    if architecture == "quantized_residual":

        codes_a = clean["codes"].reshape(len(y), -1)
        codes_b = pert["codes"].reshape(len(y), -1)

        assert codes_a.shape == codes_b.shape

        code_agreement = (
            codes_a == codes_b
        ).all(1).mean()

    rows = []

    semantic = pert["semantic"].argmax(1)

    clean_semantic = clean["semantic"].argmax(1)

    predictions = {}

    for beta in BETAS:

        fused = (
            pert["semantic"].astype(float)
            + beta*pert["complementary"]
        ).argmax(1)

        clean_fused = (
            clean["semantic"].astype(float)
            + beta*clean["complementary"]
        ).argmax(1)

        if beta == 1:

            assert np.array_equal(
                fused, pert["native"].argmax(1)
            )

            assert np.array_equal(
                clean_fused, clean["native"].argmax(1)
            )

        u = intervention(y, semantic, fused)

        clean_u = intervention(
            y, clean_semantic, clean_fused
        )

        fs = f1(y, semantic, k)
        ff = f1(y, fused, k)

        fc = f1(y, clean_fused, k)

        predictions[f"beta_{beta}"] = fused
        predictions[f"clean_beta_{beta}"] = clean_fused

        rows.append(dict(
            checkpoint_id=task.checkpoint_id,
            checkpoint_sha256=task.checkpoint_sha256,
            encoder=task.encoder,
            dataset=task.dataset,
            method=task.method,
            architecture=architecture,
            seed=task.seed,
            split=task.split,
            corruption=task.corruption,
            level=task.level,
            beta=beta,
            n=len(y),
            semantic_f1=fs,
            native_scaled_f1=ff,
            delta_f1=ff-fs,
            clean_f1=fc,
            f1_degradation=fc-ff,
            prediction_agreement=(
                fused == clean_fused
            ).mean(),
            semantic_agreement=(
                semantic == clean_semantic
            ).mean(),
            affinity_js_mean=js.mean(),
            exact_code_tuple_agreement=code_agreement,
            clean_NPU=clean_u["NPU"],
            delta_NPU=u["NPU"]-clean_u["NPU"],
            reconstruction_error=error,
            **u
        ))

    return rows, {
        "labels": y,
        "positions": idx,
        "semantic": semantic,
        "clean_semantic": clean_semantic,
        "affinity_js": js,
        **predictions
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--task", type=int, required=True)
    p.add_argument("--pilot", action="store_true")

    args = p.parse_args()

    torch.set_num_threads(2)

    df = pd.read_csv(
        ROOT / "manifests/cyber_corruption_tasks.csv",
        dtype={"level": str}
    )

    tasks = df[
        df.checkpoint_task_id == args.task
    ]

    assert len(tasks) == 23

    first = tasks.iloc[0]

    cp = Path(first.checkpoint_path)

    assert sha(cp) == first.checkpoint_sha256

    model, ck, architecture = load_checkpoint(cp)

    if args.pilot:

        tasks = tasks[
            (tasks.corruption == "identity")
            | (
                (tasks.corruption == "gaussian_noise")
                & (tasks.level == "0p05")
            )
        ]

        assert len(tasks) == 3

    output = (
        ROOT / "reports"
        / ("corruption_pilot" if args.pilot else "corruption_full")
        / first.checkpoint_id
    )

    output.mkdir(parents=True, exist_ok=True)

    records = []

    for task in tasks.itertuples():

        rows, predictions = evaluate(
            task, model, ck, architecture
        )

        records.extend(rows)

        np.savez_compressed(
            output / f"{task.output_id}.npz",
            **predictions
        )

        print(
            "CONDITION_PASS",
            task.output_id,
            flush=True
        )

    result = pd.DataFrame(records)

    assert len(result) == len(tasks)*len(BETAS)

    result.to_csv(
        output / "metrics.csv",
        index=False
    )

    print("TOTAL CONDITIONS:", len(tasks))
    print("TOTAL BETA CONFIGURATIONS:", len(result))
    print("MBD_CORRUPTION_PASS")


if __name__ == "__main__":
    main()
