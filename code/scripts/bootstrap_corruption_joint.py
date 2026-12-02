#!/usr/bin/env python3

import os
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

SOURCE = ROOT / "reports/corruption_full"
CLEAN = ROOT / "predictions/cyber_independent_test"
OUT = ROOT / "reports/statistical_inference/corruption_joint"

OUT.mkdir(parents=True, exist_ok=True)

B = 20000
B_F1 = 2000
BATCH = 100
ALPHA = 0.05

manifest = pd.read_csv(
    ROOT / "manifests/cyber_corruption_tasks.csv",
    dtype={"level": str}
)

metrics = pd.read_csv(
    ROOT / "reports/corruption_summary/active_corrupted_test.csv",
    dtype={"level": str}
)

assert len(manifest) == 2346
assert len(metrics) == 792
assert metrics.checkpoint_id.nunique() == 72
assert (metrics.beta == 1).all()

active_ids = set(metrics.checkpoint_id)

tasks = manifest[
    (manifest.split == "independent_test")
    & manifest.checkpoint_id.isin(active_ids)
].copy()

assert len(tasks) == 792

tasks = tasks.merge(
    metrics,
    on=[
        "checkpoint_id",
        "checkpoint_sha256",
        "encoder",
        "dataset",
        "method",
        "seed",
        "split",
        "corruption",
        "level"
    ],
    validate="one_to_one"
)

assert len(tasks) == 792

LINEAR = [
    "IR", "CR", "HR", "NFR",
    "NPU", "clean_NPU", "delta_NPU"
]

dataset_results = {}
audit = []

total_interventions = 0
total_corrections = 0
total_harms = 0
total_neutral = 0


def macro_f1(y, pred, k, weights=None):

    cm = np.bincount(
        y*k + pred,
        weights=weights,
        minlength=k*k
    ).reshape(k, k)

    den = cm.sum(0) + cm.sum(1)

    return np.divide(
        2*np.diag(cm),
        den,
        out=np.zeros(k),
        where=den > 0
    ).mean()


def intervals(values, alpha=.05):

    values = np.asarray(values)

    valid = values[np.isfinite(values)]

    if not len(valid):
        return np.nan, np.nan

    return tuple(
        np.quantile(valid, [
            alpha/2, 1-alpha/2
        ])
    )


def safe_ratio(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    return np.divide(
        a, b,
        out=np.full_like(a, np.nan),
        where=b > 0
    )


for dataset_id, (dataset, dt) in enumerate(
    sorted(tasks.groupby("dataset"))
):

    reference_paths = None
    reference_y = None
    conditions = []

    vectors = defaultdict(list)
    f1_conditions = defaultdict(list)

    clean_data = {}

    for checkpoint_id, ct in dt.groupby(
        "checkpoint_id"
    ):

        assert len(ct) == 11

        folder = CLEAN / checkpoint_id

        meta = json.loads(
            (folder / "metadata.json").read_text()
        )

        assert meta["checkpoint_sha256"] == (
            ct.checkpoint_sha256.iloc[0]
        )

        samples = pd.read_csv(
            folder / "samples.csv"
        )

        assert samples.path.is_unique

        with np.load(
            folder / "components.npz",
            allow_pickle=False
        ) as data:

            y = data["labels"].astype(
                np.int64
            ).reshape(-1)

            s = data["semantic"].argmax(1)
            f = data["native"].argmax(1)

            k = data["semantic"].shape[1]

        assert len(samples) == len(y)

        assert np.array_equal(
            samples.label.to_numpy(), y
        )

        if reference_paths is None:

            reference_paths = pd.Index(
                samples.path
            )

            reference_y = y.copy()

        local_to_ref = reference_paths.get_indexer(
            samples.path
        )

        assert (local_to_ref >= 0).all()
        assert len(local_to_ref) == len(reference_y)
        assert len(np.unique(local_to_ref)) == len(y)

        assert np.array_equal(
            reference_y[local_to_ref], y
        )

        clean_data[checkpoint_id] = {
            "y": y,
            "s": s,
            "f": f,
            "k": k,
            "local_to_ref": local_to_ref
        }

        for row in ct.itertuples():

            path = (
                SOURCE
                / checkpoint_id
                / f"{row.output_id}.npz"
            )

            assert path.is_file(), path

            with np.load(
                path, allow_pickle=False
            ) as d:

                labels = d["labels"].astype(
                    np.int64
                ).reshape(-1)

                positions = d["positions"].astype(
                    np.int64
                ).reshape(-1)

                sem = d["semantic"].astype(
                    np.int64
                ).reshape(-1)

                fused = d["beta_1"].astype(
                    np.int64
                ).reshape(-1)

                cs = d["clean_semantic"].astype(
                    np.int64
                ).reshape(-1)

                cf = d["clean_beta_1"].astype(
                    np.int64
                ).reshape(-1)

                assert np.array_equal(
                    sem, d["beta_0"]
                )

            n = len(labels)

            assert n == row.n_samples == row.n
            assert n == len(y)

            assert np.array_equal(
                np.sort(positions),
                np.arange(n)
            )

            # Verify clean-reference reconstruction.

            assert np.array_equal(
                labels, y[positions]
            )

            assert np.array_equal(
                cs, s[positions]
            )

            assert np.array_equal(
                cf, f[positions]
            )

            # Align all conditions with shared image IDs.

            ref_idx = local_to_ref[positions]

            order = np.argsort(ref_idx)

            assert np.array_equal(
                ref_idx[order],
                np.arange(n)
            )

            labels = labels[order]
            sem = sem[order]
            fused = fused[order]
            cs = cs[order]
            cf = cf[order]

            assert np.array_equal(
                labels, reference_y
            )

            for pred in [sem, fused, cs, cf]:

                assert np.isin(
                    pred, np.arange(k)
                ).all()

            flip = sem != fused

            correction = (
                (sem != labels)
                & (fused == labels)
            )

            harm = (
                (sem == labels)
                & (fused != labels)
            )

            neutral = (
                flip
                & (sem != labels)
                & (fused != labels)
            )

            ir = flip.astype(float)
            cr = correction.astype(float)
            hr = harm.astype(float)
            nr = neutral.astype(float)

            npu = cr-hr

            clean_npu = (
                (cf == labels).astype(float)
                - (cs == labels).astype(float)
            )

            delta_npu = npu-clean_npu

            values = np.stack([
                ir, cr, hr, nr,
                npu, clean_npu, delta_npu
            ], axis=1)

            np.testing.assert_array_equal(
                ir, cr+hr+nr
            )

            observed = values.mean(0)

            expected = np.array([
                getattr(row, m)
                for m in LINEAR
            ])

            np.testing.assert_allclose(
                observed,
                expected,
                atol=1e-9,
                rtol=1e-7
            )

            delta_f1 = (
                macro_f1(labels, fused, k)
                - macro_f1(labels, sem, k)
            )

            np.testing.assert_allclose(
                delta_f1,
                row.delta_f1,
                atol=1e-8,
                rtol=1e-6
            )

            total_interventions += int(ir.sum())
            total_corrections += int(cr.sum())
            total_harms += int(hr.sum())
            total_neutral += int(nr.sum())

            group_names = [
                "all",
                f"dataset::{dataset}",

                f"group::{row.encoder}"
                f"::{dataset}::{row.architecture}",

                f"family::{row.corruption}"
            ]

            condition = {
                "semantic": sem,
                "fused": fused,
                "k": k,
                "delta_f1": delta_f1
            }

            index = len(conditions)
            conditions.append(condition)

            for name in group_names:

                vectors[name].append(values)
                f1_conditions[name].append(index)

            audit.append({
                "checkpoint_id": checkpoint_id,
                "dataset": dataset,
                "corruption": row.corruption,
                "level": row.level,
                "n": n,
                "alignment": "PASS",
                "clean_reference": "PASS",
                "metric_reproduction": "PASS"
            })

        print(
            "CHECKPOINT_ALIGNMENT_PASS",
            checkpoint_id,
            flush=True
        )

    y = reference_y
    n = len(y)

    expected_conditions = {
        "malevis": 528,
        "malimg": 264
    }

    assert len(conditions) == (
        expected_conditions[dataset]
    )

    assert n == {
        "malevis": 5042,
        "malimg": 1642
    }[dataset]

    names = sorted(vectors)

    counts = {
        name: len(vectors[name])
        for name in names
    }

    # Average condition-level effects per image.
    # This makes linear bootstrap metrics efficient.

    aggregated = {
        name: np.mean(
            vectors[name], axis=0
        )
        for name in names
    }

    del vectors

    linear_matrix = np.concatenate(
        [aggregated[name] for name in names],
        axis=1
    )

    observed_linear = {
        name: aggregated[name].mean(0)
        for name in names
    }

    observed_f1 = {
        name: np.mean([
            conditions[i]["delta_f1"]
            for i in f1_conditions[name]
        ])
        for name in names
    }

    linear_dist = {
        name: np.zeros((B, len(LINEAR)))
        for name in names
    }

    f1_dist = {
        name: np.zeros(B_F1)
        for name in names
    }

    strata = [
        np.flatnonzero(y == c)
        for c in np.unique(y)
    ]

    rng = np.random.default_rng(
        2026+dataset_id
    )

    print(
        "BOOTSTRAP_START",
        dataset,
        "images=", n,
        "conditions=", len(conditions),
        flush=True
    )

    for start in range(0, B, BATCH):

        size = min(BATCH, B-start)

        weights = np.zeros(
            (size, n),
            dtype=np.int32
        )

        for ids in strata:

            weights[:, ids] = rng.multinomial(
                len(ids),
                np.full(
                    len(ids), 1/len(ids)
                ),
                size=size
            )

        # Shared weights for all groups and conditions.

        values = (
            weights @ linear_matrix
        ) / n

        for j, name in enumerate(names):

            a = j*len(LINEAR)
            b = a+len(LINEAR)

            linear_dist[name][
                start:start+size
            ] = values[:, a:b]

        # Macro-F1 is nonlinear:
        # recompute it for each individual condition.

        f1_size = max(
            0, min(size, B_F1-start)
        )

        if f1_size:

            condition_f1 = np.empty(
                (f1_size, len(conditions))
            )

            for j, c in enumerate(conditions):

                k = c["k"]

                a = y*k+c["semantic"]
                b = y*k+c["fused"]

                for r, w in enumerate(
                    weights[:f1_size]
                ):

                    ca = np.bincount(
                        a, weights=w,
                        minlength=k*k
                    ).reshape(k, k)

                    cb = np.bincount(
                        b, weights=w,
                        minlength=k*k
                    ).reshape(k, k)

                    da = ca.sum(0)+ca.sum(1)
                    db = cb.sum(0)+cb.sum(1)

                    fa = np.divide(
                        2*np.diag(ca), da,
                        out=np.zeros(k),
                        where=da > 0
                    ).mean()

                    fb = np.divide(
                        2*np.diag(cb), db,
                        out=np.zeros(k),
                        where=db > 0
                    ).mean()

                    condition_f1[r, j] = fb-fa

            for name in names:

                f1_dist[name][
                    start:start+f1_size
                ] = condition_f1[
                    :, f1_conditions[name]
                ].mean(1)

        if (start+size) % 1000 == 0:

            print(
                "BOOTSTRAP_PROGRESS",
                dataset,
                start+size, "/", B,
                flush=True
            )

    dataset_results[dataset] = {
        "n": n,
        "counts": counts,
        "observed_linear": observed_linear,
        "observed_f1": observed_f1,
        "linear_dist": linear_dist,
        "f1_dist": f1_dist
    }

    print(
        "DATASET_BOOTSTRAP_PASS",
        dataset,
        flush=True
    )

# Validate all archived intervention counts.

assert len(audit) == 792

assert total_interventions == 82824
assert total_corrections == 13205
assert total_harms == 20219
assert total_neutral == 49400

print("HISTORICAL_COUNTS_REPRODUCED")

pd.DataFrame(audit).to_csv(
    OUT / "alignment_audit.csv",
    index=False
)

# --------------------------------------------------
# Combine dataset-level results.
# --------------------------------------------------

all_names = sorted({
    name
    for result in dataset_results.values()
    for name in result["counts"]
})

records = []

for name in all_names:

    parts = [
        result
        for result in dataset_results.values()
        if name in result["counts"]
    ]

    n_conditions = sum(
        d["counts"][name]
        for d in parts
    )

    # Condition-weighted averages.
    # All model-corruption conditions receive equal weight.

    condition_weights = np.array([
        d["counts"][name]
        for d in parts
    ], dtype=float)

    condition_weights /= condition_weights.sum()

    obs = sum(
        w*d["observed_linear"][name]
        for w, d in zip(
            condition_weights, parts
        )
    )

    dist = sum(
        w*d["linear_dist"][name]
        for w, d in zip(
            condition_weights, parts
        )
    )

    obs_f1 = sum(
        w*d["observed_f1"][name]
        for w, d in zip(
            condition_weights, parts
        )
    )

    dist_f1 = sum(
        w*d["f1_dist"][name]
        for w, d in zip(
            condition_weights, parts
        )
    )

    for j, metric in enumerate(LINEAR):

        lo, hi = intervals(dist[:, j])

        records.append({
            "group": name,
            "metric": metric,
            "effect": obs[j],
            "ci95_low": lo,
            "ci95_high": hi,
            "n_conditions": n_conditions,
            "bootstrap_repetitions": B,
            "aggregation": "condition_weighted"
        })

    lo, hi = intervals(dist_f1)

    records.append({
        "group": name,
        "metric": "delta_f1",
        "effect": obs_f1,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_conditions": n_conditions,
        "bootstrap_repetitions": B_F1,
        "aggregation": "condition_weighted"
    })

    # Intervention-weighted yield:
    # use decision counts, not a mean of condition ratios.

    ir_count = sum(
        d["observed_linear"][name][0]
        * d["n"] * d["counts"][name]
        for d in parts
    )

    utility_count = sum(
        d["observed_linear"][name][4]
        * d["n"] * d["counts"][name]
        for d in parts
    )

    ir_dist = sum(
        d["linear_dist"][name][:, 0]
        * d["n"] * d["counts"][name]
        for d in parts
    )

    utility_dist = sum(
        d["linear_dist"][name][:, 4]
        * d["n"] * d["counts"][name]
        for d in parts
    )

    iy = (
        utility_count/ir_count
        if ir_count > 0 else np.nan
    )

    iy_dist = safe_ratio(
        utility_dist, ir_dist
    )

    lo, hi = intervals(iy_dist)

    records.append({
        "group": name,
        "metric": "pooled_IY",
        "effect": iy,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_conditions": n_conditions,
        "bootstrap_repetitions": B,
        "aggregation": "intervention_weighted"
    })

    if name == "all":

        np.testing.assert_allclose(
            iy,
            -0.08468559837728194,
            atol=1e-10
        )

        # Primary family of four decision-level endpoints.
        primary = {
            "NPU": (obs[4], dist[:, 4]),
            "delta_NPU": (obs[6], dist[:, 6]),
            "IR": (obs[0], dist[:, 0]),
            "pooled_IY": (iy, iy_dist)
        }

        adjusted = []

        for metric, (effect, distribution) in (
            primary.items()
        ):

            lo, hi = intervals(
                distribution, ALPHA/4
            )

            adjusted.append({
                "metric": metric,
                "effect": effect,
                "adjusted_ci_low": lo,
                "adjusted_ci_high": hi,
                "family_size": 4,
                "bootstrap_repetitions": B
            })

        adjusted = pd.DataFrame(adjusted)

        adjusted.to_csv(
            OUT / "global_adjusted_intervals.csv",
            index=False
        )

df = pd.DataFrame(records)

df.to_csv(
    OUT / "corruption_joint_intervals.csv",
    index=False
)

print("\n===== GLOBAL RESULTS =====")

print(
    df[df.group == "all"]
    .round(8).to_string(index=False)
)

print("\n===== GLOBAL ADJUSTED INTERVALS =====")

print(
    adjusted.round(8).to_string(index=False)
)

print("\n===== ARCHITECTURE RESULTS =====")

print(
    df[
        df.group.str.startswith("group::")
        & df.metric.isin([
            "delta_f1",
            "NPU",
            "delta_NPU",
            "pooled_IY"
        ])
    ].round(8).to_string(index=False)
)

print("\n===== CORRUPTION FAMILY RESULTS =====")

print(
    df[
        df.group.str.startswith("family::")
        & df.metric.isin([
            "delta_f1",
            "NPU",
            "delta_NPU",
            "pooled_IY"
        ])
    ].round(8).to_string(index=False)
)

print("\n===== VALIDATION SUMMARY =====")
print("Active checkpoints:", len(active_ids))
print("Conditions:", len(audit))
print("Interventions:", total_interventions)
print("Corrections:", total_corrections)
print("Harms:", total_harms)
print("Neutral flips:", total_neutral)
print("Linear bootstrap:", B)
print("Macro-F1 bootstrap:", B_F1)

print("\nCORRUPTION_JOINT_BOOTSTRAP_PASS")
