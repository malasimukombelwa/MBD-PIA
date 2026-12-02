import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"
SOURCE = ROOT / "predictions/cyber_independent_test"
OUT = ROOT / "reports/statistical_inference"

OUT.mkdir(parents=True, exist_ok=True)

B = 20000
BATCH = 100
ALPHA = .05

groups = {}

for folder in sorted(SOURCE.iterdir()):

    if not (folder / "components.npz").is_file():
        continue

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    if meta["architecture"] == "prototype_only":
        continue

    variant = folder.name.rsplit("_seed", 1)[0]

    groups.setdefault(
        meta["dataset"], {}
    ).setdefault(
        variant, []
    ).append((folder, meta))

assert sum(
    len(g) for g in groups.values()
) == 24

assert sum(
    len(v)
    for g in groups.values()
    for v in g.values()
) == 72

records = []
contrast_records = []

def f1_from_counts(counts, k):

    cm = counts.reshape(-1, k, k)

    den = cm.sum(1) + cm.sum(2)

    diagonal = np.diagonal(
        cm, axis1=1, axis2=2
    )

    return np.divide(
        2*diagonal,
        den,
        out=np.zeros_like(den, dtype=float),
        where=den > 0
    ).mean(1)


def interval(dist, alpha):

    return np.quantile(
        dist,
        [alpha/2, 1-alpha/2]
    )


for dataset_id, (dataset, variants) in enumerate(
    sorted(groups.items())
):

    paths = None
    y = None
    k = None

    prepared = {}

    for variant, items in sorted(variants.items()):

        assert len(items) == 3

        assert {
            int(m["seed"]) for _, m in items
        } == {42, 43, 44}

        runs = []

        for folder, meta in items:

            samples = pd.read_csv(
                folder / "samples.csv"
            )

            assert samples.path.is_unique

            with np.load(
                folder / "components.npz",
                allow_pickle=False
            ) as d:

                labels = d["labels"].astype(
                    int
                ).reshape(-1)

                a = d["semantic"].argmax(1)
                b = d["native"].argmax(1)

                classes = d["semantic"].shape[1]

            assert len(samples) == len(labels)

            assert np.array_equal(
                samples.label.to_numpy(), labels
            )

            if paths is None:

                paths = pd.Index(samples.path)
                y = labels.copy()
                k = classes

            assert classes == k
            assert len(labels) == len(y)

            idx = pd.Index(
                samples.path
            ).get_indexer(paths)

            assert (idx >= 0).all()

            assert np.array_equal(
                labels[idx], y
            )

            a = a[idx]
            b = b[idx]

            runs.append((a, b))

        prepared[variant] = runs

    strata = [
        np.flatnonzero(y == c)
        for c in np.unique(y)
    ]

    names = sorted(prepared)

    n = len(y)

    observed = np.zeros((len(names), 2))
    dist = np.zeros((B, len(names), 2))

    # Precompute confusion-matrix cell indices.
    encodings = {}

    for j, name in enumerate(names):

        encoded = []

        for a, b in prepared[name]:

            ca = y*k + a
            cb = y*k + b

            delta = (
                (b == y).astype(float)
                - (a == y).astype(float)
            )

            fa = f1_from_counts(
                np.bincount(
                    ca, minlength=k*k
                )[None, :], k
            )[0]

            fb = f1_from_counts(
                np.bincount(
                    cb, minlength=k*k
                )[None, :], k
            )[0]

            observed[j] += [
                (fb-fa)/3,
                delta.mean()/3
            ]

            encoded.append((ca, cb, delta))

        encodings[name] = encoded

    rng = np.random.default_rng(42+dataset_id)

    # The same bootstrap weights are applied to
    # every variant and training seed in the dataset.
    for start in range(0, B, BATCH):

        size = min(BATCH, B-start)

        weights = np.zeros(
            (size, n), dtype=np.int32
        )

        for ids in strata:

            weights[:, ids] = rng.multinomial(
                len(ids),
                np.full(len(ids), 1/len(ids)),
                size=size
            )

        for j, name in enumerate(names):

            effects = np.zeros((size, 2))

            for ca, cb, delta in encodings[name]:

                ac = np.stack([
                    np.bincount(
                        ca,
                        weights=w,
                        minlength=k*k
                    )
                    for w in weights
                ])

                bc = np.stack([
                    np.bincount(
                        cb,
                        weights=w,
                        minlength=k*k
                    )
                    for w in weights
                ])

                effects[:, 0] += (
                    f1_from_counts(bc, k)
                    - f1_from_counts(ac, k)
                )/3

                effects[:, 1] += (
                    weights @ delta
                )/(3*n)

            dist[start:start+size, j] = effects

        if (start+size) % 2000 == 0:
            print(
                "BOOTSTRAP_PROGRESS",
                dataset, start+size, "/", B,
                flush=True
            )

    # Family: 24 variants x 2 endpoints.
    adjusted_alpha = ALPHA / 48

    for j, name in enumerate(names):

        for m, metric in enumerate(
            ["delta_f1", "NPU"]
        ):

            low, high = interval(
                dist[:, j, m], ALPHA
            )

            alow, ahigh = interval(
                dist[:, j, m],
                adjusted_alpha
            )

            records.append({
                "dataset": dataset,
                "variant": name,
                "metric": metric,
                "effect": observed[j, m],
                "ci95_low": low,
                "ci95_high": high,
                "adjusted_ci_low": alow,
                "adjusted_ci_high": ahigh,
                "adjusted_alpha": adjusted_alpha,
                "bootstrap_repetitions": B
            })

    # Direct K4 minus K2 contrasts.
    # Eight method-encoder pairs on MaleVis,
    # each evaluated with two endpoints.
    for name in names:

        if not name.endswith("_k4"):
            continue

        other = name[:-3] + "_k2"

        if other not in names:
            continue

        i = names.index(name)
        j = names.index(other)

        obs = observed[i] - observed[j]
        delta_dist = dist[:, i] - dist[:, j]

        for m, metric in enumerate(
            ["delta_f1", "NPU"]
        ):

            low, high = interval(
                delta_dist[:, m], ALPHA
            )

            alow, ahigh = interval(
                delta_dist[:, m],
                ALPHA/16
            )

            contrast_records.append({
                "dataset": dataset,
                "variant_k4": name,
                "variant_k2": other,
                "metric": metric,
                "effect": obs[m],
                "ci95_low": low,
                "ci95_high": high,
                "adjusted_ci_low": alow,
                "adjusted_ci_high": ahigh,
                "bootstrap_repetitions": B
            })

    np.savez_compressed(
        OUT / f"cyber_joint_bootstrap_{dataset}.npz",
        variants=np.asarray(names),
        observed=observed,
        distribution=dist
    )

    print("DATASET_PASS", dataset, flush=True)

results = pd.DataFrame(records)
contrasts = pd.DataFrame(contrast_records)

assert len(results) == 48
assert len(contrasts) == 16

# Validate observed effects against the earlier bootstrap.
reference = pd.read_csv(
    OUT / "cyber_multiseed_shared_bootstrap.csv"
)

for metric in ["delta_f1", "NPU"]:

    a = results[
        results.metric == metric
    ].merge(
        reference[["variant", metric]],
        on="variant",
        validate="one_to_one"
    )

    assert len(a) == 24

    np.testing.assert_allclose(
        a.effect,
        a[metric],
        atol=1e-10,
        rtol=1e-8
    )


def classify(d):

    d["adjusted_outcome"] = np.select(
        [
            d.adjusted_ci_low > 0,
            d.adjusted_ci_high < 0
        ],
        [
            "positive",
            "negative"
        ],
        default="includes_zero"
    )

    return d


results = classify(results)
contrasts = classify(contrasts)

results.to_csv(
    OUT / "cyber_bonferroni_intervals.csv",
    index=False
)

contrasts.to_csv(
    OUT / "cyber_k4_minus_k2_contrasts.csv",
    index=False
)

print("\n===== ADJUSTED CYBER EFFECTS =====")
print(results.round(8).to_string(index=False))

print("\n===== K4 MINUS K2 CONTRASTS =====")
print(contrasts.round(8).to_string(index=False))

print("\n===== MULTIPLICITY SUMMARY =====")
print(
    results.groupby(
        ["metric", "adjusted_outcome"]
    ).size().to_string()
)

print("\nCYBER_JOINT_INFERENCE_PASS")
