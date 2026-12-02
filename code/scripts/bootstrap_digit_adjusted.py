import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"
SOURCE = ROOT / "predictions/digit_adv_test"
OUT = ROOT / "reports/statistical_inference"
OUT = OUT / "digit_adjusted"
OUT.mkdir(parents=True, exist_ok=True)

B = 20000
METHODS = ["roda_adv", "roda_adv_ps"]
groups = {}
hashes = set()

for folder in sorted(SOURCE.iterdir()):

    if not (folder / "components.npz").is_file():
        continue

    m = json.loads(
        (folder / "metadata.json").read_text()
    )

    assert m["split"] == "target_test"

    digest = m["checkpoint_sha256"]
    assert digest not in hashes
    hashes.add(digest)

    key = (
        str(m["target"]),
        int(m["seed"]),
        m["method"]
    )

    assert key not in groups

    with np.load(
        folder / "components.npz",
        allow_pickle=False
    ) as d:

        groups[key] = {
            "y": d["labels"].astype(int).reshape(-1),
            "positions": d["positions"].reshape(-1),
            "semantic": d["semantic"].argmax(1),
            "native": d["native"].argmax(1),
            "k": d["semantic"].shape[1],
            "cache_path": str(m["cache_path"]),
            "samples": pd.read_csv(folder / "samples.csv")
        }

assert len(groups) == 46
assert len(hashes) == 46

domains = sorted({key[0] for key in groups})

assert len(domains) == 5
assert {key[2] for key in groups} == set(METHODS)

print("CHECKPOINTS:", len(groups))
print("DOMAINS:", domains)


def macro_f1(y, pred, k):

    cm = np.bincount(
        y*k + pred,
        minlength=k*k
    ).reshape(k, k)

    den = cm.sum(0) + cm.sum(1)

    return np.divide(
        2*np.diag(cm),
        den,
        out=np.zeros(k),
        where=den > 0
    ).mean()


def effects(y, semantic, native, k, idx):

    f1 = np.mean([
        macro_f1(y[idx], b[idx], k)
        - macro_f1(y[idx], a[idx], k)
        for a, b in zip(semantic, native)
    ])

    npu = np.mean(
        (native[:, idx] == y[idx]).astype(float)
        - (semantic[:, idx] == y[idx]).astype(float)
    )

    return np.array([f1, npu])


def interval_row(obs, dist, family_size=20):

    lo, hi = np.quantile(
        dist, [.025, .975], axis=0
    )

    alpha = .05 / family_size

    adjusted_lo, adjusted_hi = np.quantile(
        dist,
        [alpha/2, 1-alpha/2],
        axis=0
    )

    return {
        "delta_f1": obs[0],
        "delta_f1_ci_low": lo[0],
        "delta_f1_ci_high": hi[0],
        "NPU": obs[1],
        "NPU_ci_low": lo[1],
        "NPU_ci_high": hi[1],
        "delta_f1_adjusted_low": adjusted_lo[0],
        "delta_f1_adjusted_high": adjusted_hi[0],
        "NPU_adjusted_low": adjusted_lo[1],
        "NPU_adjusted_high": adjusted_hi[1],
        "family_size": family_size,
        "bootstrap_repetitions": B
    }


records = []
contrasts = []
all_obs = []
all_dist = []

for domain_id, target in enumerate(domains):

    seeds_by_method = {
        method: {
            seed for t, seed, m in groups
            if t == target and m == method
        }
        for method in METHODS
    }

    assert (
        seeds_by_method[METHODS[0]]
        == seeds_by_method[METHODS[1]]
    )

    seeds = sorted(seeds_by_method[METHODS[0]])

    assert len(seeds) in [4, 5]

    ref = groups[(target, seeds[0], METHODS[0])]

    y = ref["y"]
    k = ref["k"]
    positions = ref["positions"]

    assert len(np.unique(positions)) == len(y)
    assert len(ref["samples"]) == len(y)

    arrays = {}

    for method in METHODS:

        semantic = []
        native = []

        for seed in seeds:

            d = groups[(target, seed, method)]

            assert d["k"] == k
            assert len(d["positions"]) == len(y)
            assert len(np.unique(d["positions"])) == len(y)
            assert len(d["samples"]) == len(y)

            idx = pd.Index(
                d["positions"]
            ).get_indexer(positions)

            assert (idx >= 0).all()

            assert np.array_equal(
                d["y"][idx], y
            )

            # Verify shared sample identity, not labels alone.
            a = ref["samples"].reset_index(drop=True)
            b = d["samples"].iloc[idx].reset_index(drop=True)

            assert list(a.columns) == list(b.columns)

            pd.testing.assert_frame_equal(
                a, b, check_dtype=False
            )

            semantic.append(d["semantic"][idx])
            native.append(d["native"][idx])

        arrays[method] = (
            np.stack(semantic),
            np.stack(native)
        )

    strata = [
        np.flatnonzero(y == c)
        for c in np.unique(y)
    ]

    rng = np.random.default_rng(42 + domain_id)

    obs = np.stack([
        effects(
            y, *arrays[m], k,
            np.arange(len(y))
        )
        for m in METHODS
    ])

    dist = np.zeros((B, 2, 2))

    for i in range(B):

        idx = np.concatenate([
            rng.choice(g, len(g), replace=True)
            for g in strata
        ])

        for j, method in enumerate(METHODS):

            dist[i, j] = effects(
                y, *arrays[method], k, idx
            )

    for j, method in enumerate(METHODS):

        records.append({
            "target": target,
            "method": method,
            "n_seeds": len(seeds),
            "n_images": len(y),
            **interval_row(obs[j], dist[:, j])
        })

    contrasts.append({
        "target": target,
        "contrast": "ADV_PS_minus_ADV",
        **interval_row(
            obs[1] - obs[0],
            dist[:, 1] - dist[:, 0],
            family_size=10
        )
    })

    all_obs.append(obs)
    all_dist.append(dist)

    print(
        "DOMAIN_PASS", target,
        "seeds=", seeds,
        "n=", len(y),
        flush=True
    )

results = pd.DataFrame(records)
paired = pd.DataFrame(contrasts)

assert len(results) == 10
assert len(paired) == 5

global_obs = np.mean(all_obs, axis=0)
global_dist = np.mean(all_dist, axis=0)

global_results = pd.DataFrame([
    {
        "method": method,
        **interval_row(
            global_obs[j],
            global_dist[:, j],
            family_size=4
        )
    }
    for j, method in enumerate(METHODS)
])

global_contrast = pd.DataFrame([{
    "contrast": "ADV_PS_minus_ADV",
    **interval_row(
        global_obs[1] - global_obs[0],
        global_dist[:, 1] - global_dist[:, 0],
        family_size=2
    )
}])

outputs = {
    "digit_multiseed_shared_bootstrap.csv": results,
    "digit_multiseed_paired_contrasts.csv": paired,
    "digit_domain_balanced_bootstrap.csv": global_results,
    "digit_domain_balanced_contrast.csv": global_contrast
}

for filename, df in outputs.items():

    df.to_csv(OUT / filename, index=False)

    print("\n=====", filename, "=====")
    print(df.round(7).to_string(index=False))

print("\nDIGIT_ADJUSTED_BOOTSTRAP_PASS")
