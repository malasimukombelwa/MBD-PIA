#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

SOURCE = ROOT / "reports/independent_architectures"

OUT = (
    ROOT / "reports/statistical_inference"
    / "independent_architectures"
)

OUT.mkdir(parents=True, exist_ok=True)

B = 20000
BF1 = 2000
BATCH = 100
SEED = 2026
FAMILY = 12

rng = np.random.default_rng(SEED)

DATASETS = ["malevis", "malimg"]
ENCODERS = ["internvl3_2b", "qwen25vl3b"]
SEEDS = [42, 43, 44]

EXPECTED_N = {
    "malevis": 5042,
    "malimg": 1642
}

CLASSES = {
    "malevis": 26,
    "malimg": 24
}

ALL_RESULTS = []
AUDIT = []


def load_components(path, reference_paths=None):

    with np.load(path, allow_pickle=False) as d:

        y = d["labels"].astype(np.int64)
        paths = d["paths"].astype(str)

        s = d["semantic"].astype(np.float64)
        q = d["complementary"].astype(np.float64)
        f = d["native"].astype(np.float64)

    assert len(set(paths)) == len(paths)

    np.testing.assert_allclose(
        s+q, f, atol=3e-5, rtol=3e-5
    )

    assert np.array_equal(
        (s+q).argmax(1), f.argmax(1)
    )

    if reference_paths is not None:

        idx = pd.Index(paths).get_indexer(
            reference_paths
        )

        assert len(paths) == len(reference_paths)
        assert (idx >= 0).all()
        assert len(np.unique(idx)) == len(idx)

        y = y[idx]
        paths = paths[idx]
        s = s[idx]
        f = f[idx]

    primary = s.argmax(1)
    fused = f.argmax(1)

    correction = (
        (primary != y) & (fused == y)
    ).astype(np.float64)

    harm = (
        (primary == y) & (fused != y)
    ).astype(np.float64)

    flip = (primary != fused).astype(np.float64)

    npu = correction-harm

    return {
        "y": y,
        "paths": paths,
        "primary": primary,
        "fused": fused,
        "IR": flip,
        "CR": correction,
        "HR": harm,
        "NPU": npu
    }


def confusion_operator(y, pred, classes):

    n = len(y)

    return csr_matrix(
        (
            np.ones(n, dtype=np.float64),
            (
                y*classes+pred,
                np.arange(n)
            )
        ),
        shape=(classes*classes, n)
    )


def f1_from_confusion(cm):

    tp = np.diagonal(
        cm, axis1=-2, axis2=-1
    )

    denominator = (
        cm.sum(-1)+cm.sum(-2)
    )

    scores = np.divide(
        2*tp,
        denominator,
        out=np.zeros_like(tp),
        where=denominator > 0
    )

    return scores.mean(-1)


def weighted_f1(op, weights, classes):

    cm = (
        op @ weights.T
    ).T.reshape(-1, classes, classes)

    return f1_from_confusion(cm)


def interval(values, family=1):

    values = np.asarray(values)

    assert np.isfinite(values).all()

    alpha = .05/family

    return np.quantile(
        values,
        [alpha/2, 1-alpha/2]
    )


def add_result(
    encoder, dataset, phase, metric,
    point, dist, adjusted_family=None
):

    low, high = interval(dist)

    row = {
        "encoder": encoder,
        "dataset": dataset,
        "phase": phase,
        "metric": metric,
        "effect": float(point),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "bootstrap_repetitions": len(dist)
    }

    if adjusted_family:

        low_a, high_a = interval(
            dist, adjusted_family
        )

        row.update({
            "adjusted_ci_low": float(low_a),
            "adjusted_ci_high": float(high_a),
            "family_size": adjusted_family
        })

    ALL_RESULTS.append(row)


for dataset in DATASETS:

    print(
        "\n===== DATASET =====",
        dataset, flush=True
    )

    n = EXPECTED_N[dataset]
    classes = CLASSES[dataset]

    reference_paths = None
    reference_y = None

    groups = {}

    for encoder in ENCODERS:

        groups[encoder] = {
            "clean": [],
            "corrupted": []
        }

        for seed in SEEDS:

            name = f"{encoder}_{dataset}_seed{seed}"
            folder = SOURCE / name

            assert (folder / "metadata.json").is_file()

            metrics = pd.read_csv(
                folder / "intervention_metrics.csv",
                dtype={"level": str}
            )

            metrics = metrics[
                metrics.beta == 1
            ]

            assert len(metrics) == 13

            clean_path = (
                folder / "test__identity_0.npz"
            )

            clean = load_components(
                clean_path, reference_paths
            )

            if reference_paths is None:

                reference_paths = clean["paths"]
                reference_y = clean["y"]

            np.testing.assert_array_equal(
                clean["y"], reference_y
            )

            assert len(clean["y"]) == n

            conditions = [
                ("clean", clean_path, clean)
            ]

            corrupted_paths = sorted(
                folder.glob("test_corrupted__*.npz")
            )

            assert len(corrupted_paths) == 11

            for path in corrupted_paths:

                d = load_components(
                    path, reference_paths
                )

                np.testing.assert_array_equal(
                    d["y"], reference_y
                )

                conditions.append(
                    ("corrupted", path, d)
                )

            for phase, path, d in conditions:

                if phase == "clean":

                    ref = metrics[
                        metrics.split == "test"
                    ]

                else:

                    ref = metrics[
                        metrics.split
                        == "test_corrupted"
                    ]

                    match = ref.apply(
                        lambda r: (
                            path.stem
                            == f"test_corrupted__"
                               f"{r.corruption}_{r.level}"
                        ),
                        axis=1
                    )

                    ref = ref[match]

                assert len(ref) == 1, path

                ref = ref.iloc[0]

                for metric in [
                    "IR", "CR", "HR", "NPU"
                ]:

                    np.testing.assert_allclose(
                        d[metric].mean(),
                        ref[metric],
                        atol=1e-10
                    )

                d["primary_op"] = confusion_operator(
                    d["y"],
                    d["primary"],
                    classes
                )

                d["fused_op"] = confusion_operator(
                    d["y"],
                    d["fused"],
                    classes
                )

                ones = np.ones((1, n))

                point_f1 = (
                    weighted_f1(
                        d["fused_op"], ones, classes
                    )
                    - weighted_f1(
                        d["primary_op"], ones, classes
                    )
                )[0]

                np.testing.assert_allclose(
                    point_f1,
                    ref.delta_f1,
                    atol=1e-10
                )

                d["point_f1"] = point_f1

                groups[encoder][phase].append(d)

                AUDIT.append({
                    "encoder": encoder,
                    "dataset": dataset,
                    "seed": seed,
                    "phase": phase,
                    "file": str(path),
                    "n_images": n,
                    "aligned": True
                })

            print(
                "ALIGNMENT_PASS",
                name,
                flush=True
            )

    vectors = {}
    distributions = {}
    f1_distributions = {}

    metrics_linear = ["IR", "CR", "HR", "NPU"]

    for encoder, phases in groups.items():

        assert len(phases["clean"]) == 3
        assert len(phases["corrupted"]) == 33

        for phase, conditions in phases.items():

            key = (encoder, phase)

            vectors[key] = np.stack([
                np.mean(
                    [d[m] for d in conditions],
                    axis=0
                )
                for m in metrics_linear
            ])

            distributions[key] = np.zeros(
                (B, len(metrics_linear))
            )

            f1_distributions[key] = np.zeros(BF1)

    strata = [
        np.flatnonzero(reference_y == c)
        for c in range(classes)
    ]

    for start in range(0, B, BATCH):

        stop = min(start+BATCH, B)
        size = stop-start

        weights = np.zeros(
            (size, n), dtype=np.float64
        )

        for ids in strata:

            if not len(ids):
                continue

            weights[:, ids] = rng.multinomial(
                len(ids),
                np.full(len(ids), 1/len(ids)),
                size=size
            )

        assert (
            weights.sum(1) == n
        ).all()

        for key, v in vectors.items():

            distributions[key][start:stop] = (
                weights @ v.T
            ) / n

        if start < BF1:

            end = min(stop, BF1)
            w = weights[:end-start]

            for key in f1_distributions:

                encoder, phase = key

                conditions = groups[encoder][phase]

                diffs = np.zeros(len(w))

                for d in conditions:

                    diffs += (
                        weighted_f1(
                            d["fused_op"], w, classes
                        )
                        - weighted_f1(
                            d["primary_op"], w, classes
                        )
                    )

                f1_distributions[key][start:end] = (
                    diffs/len(conditions)
                )

        if stop % 1000 == 0:

            print(
                "BOOTSTRAP_PROGRESS",
                dataset, stop, "/", B,
                flush=True
            )

    for encoder in ENCODERS:

        for phase in ["clean", "corrupted"]:

            key = (encoder, phase)

            point = vectors[key].mean(1)
            dist = distributions[key]

            for j, metric in enumerate(
                metrics_linear
            ):

                add_result(
                    encoder,
                    dataset,
                    phase,
                    metric,
                    point[j],
                    dist[:, j],
                    FAMILY if metric == "NPU" else None
                )

            # Ratio of pooled counts, not mean IY.

            assert (dist[:, 0] > 0).all()

            add_result(
                encoder,
                dataset,
                phase,
                "pooled_IY",
                point[3]/point[0],
                dist[:, 3]/dist[:, 0]
            )

            add_result(
                encoder,
                dataset,
                phase,
                "delta_f1",
                np.mean([
                    d["point_f1"]
                    for d in groups[encoder][phase]
                ]),
                f1_distributions[key]
            )

        clean = (encoder, "clean")
        corrupt = (encoder, "corrupted")

        delta = (
            distributions[corrupt][:, 3]
            - distributions[clean][:, 3]
        )

        delta_point = (
            vectors[corrupt][3].mean()
            - vectors[clean][3].mean()
        )

        add_result(
            encoder,
            dataset,
            "corrupted_minus_clean",
            "NPU",
            delta_point,
            delta,
            FAMILY
        )

    print(
        "DATASET_BOOTSTRAP_PASS",
        dataset,
        flush=True
    )

results = pd.DataFrame(ALL_RESULTS)
audit = pd.DataFrame(AUDIT)

assert len(audit) == 144

assert len(results) == 52

adjusted = results[
    results.metric == "NPU"
].copy()

assert len(adjusted) == 12

assert adjusted.adjusted_ci_low.notna().all()
assert adjusted.adjusted_ci_high.notna().all()

adjusted["conclusion"] = np.select(
    [
        adjusted.adjusted_ci_low > 0,
        adjusted.adjusted_ci_high < 0
    ],
    [
        "positive",
        "negative"
    ],
    default="includes_zero"
)

results.to_csv(
    OUT / "independent_bootstrap_all.csv",
    index=False
)

adjusted.to_csv(
    OUT / "independent_npu_adjusted.csv",
    index=False
)

audit.to_csv(
    OUT / "alignment_audit.csv",
    index=False
)

print("\n===== ADJUSTED NPU RESULTS =====")

print(
    adjusted.round(8)
    .to_string(index=False)
)

print("\n===== NOMINAL RESULTS =====")

print(
    results[
        results.metric.isin([
            "delta_f1", "pooled_IY", "IR"
        ])
    ].round(8).to_string(index=False)
)

print("\nALIGNED CONDITIONS:", len(audit))

print(
    "\nINDEPENDENT_ARCHITECTURE_BOOTSTRAP_PASS",
    flush=True
)
