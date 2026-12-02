import os
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "predictions/cyber_independent_test"

output = root / "reports/statistical_inference"
output.mkdir(parents=True, exist_ok=True)

B = 2000
SEED = 42

groups = {}

for folder in sorted(source.iterdir()):

    if not (folder / "components.npz").is_file():
        continue

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    assert meta["split"] == "independent_test"

    variant = re.sub(
        r"_seed\d+$", "", folder.name
    )

    groups.setdefault(variant, []).append(
        (folder, meta)
    )

assert len(groups) == 34
assert sum(map(len, groups.values())) == 102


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


records = []

for variant, items in sorted(groups.items()):

    assert len(items) == 3

    assert {
        int(m["seed"]) for _, m in items
    } == {42, 43, 44}

    reference_paths = None
    reference_y = None

    semantic = []
    native = []

    for folder, meta in items:

        samples = pd.read_csv(
            folder / "samples.csv"
        )

        assert samples.path.is_unique

        with np.load(
            folder / "components.npz",
            allow_pickle=False
        ) as d:

            y = d["labels"].astype(
                np.int64
            ).reshape(-1)

            a = d["semantic"].argmax(1)
            b = d["native"].argmax(1)

            k = d["semantic"].shape[1]

        assert len(samples) == len(y)

        assert np.array_equal(
            samples.label.to_numpy(), y
        )

        if reference_paths is None:

            reference_paths = pd.Index(
                samples.path
            )

            reference_y = y.copy()

        idx = pd.Index(
            samples.path
        ).get_indexer(reference_paths)

        assert (idx >= 0).all()
        assert len(idx) == len(y)

        assert np.array_equal(
            y[idx], reference_y
        )

        semantic.append(a[idx])
        native.append(b[idx])

    y = reference_y

    semantic = np.stack(semantic)
    native = np.stack(native)

    sample_groups = [
        np.flatnonzero(y == c)
        for c in np.unique(y)
    ]

    def effects(idx):

        delta_f1 = np.mean([
            macro_f1(y[idx], b[idx], k)
            - macro_f1(y[idx], a[idx], k)
            for a, b in zip(semantic, native)
        ])

        npu = np.mean(
            (native[:, idx] == y[idx]).astype(float)
            - (semantic[:, idx] == y[idx]).astype(float)
        )

        return delta_f1, npu

    observed = effects(
        np.arange(len(y))
    )

    rng = np.random.default_rng(SEED)

    distribution = np.zeros((B, 2))

    if not np.array_equal(semantic, native):

        for j in range(B):

            idx = np.concatenate([
                rng.choice(
                    g, size=len(g), replace=True
                )
                for g in sample_groups
            ])

            distribution[j] = effects(idx)

    lo, hi = np.quantile(
        distribution,
        [.025, .975],
        axis=0
    )

    m = items[0][1]

    row = {
        "variant": variant,
        "encoder": m["encoder"],
        "dataset": m["dataset"],
        "architecture": m["architecture"],
        "method": m["method"],
        "n_seeds": len(items),
        "n_images": len(y),
        "delta_f1": observed[0],
        "delta_f1_ci_low": lo[0],
        "delta_f1_ci_high": hi[0],
        "NPU": observed[1],
        "NPU_ci_low": lo[1],
        "NPU_ci_high": hi[1],
        "bootstrap_repetitions": B,
        "bootstrap_seed": SEED
    }

    records.append(row)

    print(
        variant,
        "F1:", round(observed[0], 6),
        "CI:", [round(lo[0], 6), round(hi[0], 6)],
        "NPU:", round(observed[1], 6),
        flush=True
    )

df = pd.DataFrame(records)

assert len(df) == 34

df.to_csv(
    output / "cyber_multiseed_shared_bootstrap.csv",
    index=False
)

active = df[
    df.architecture != "prototype_only"
].copy()

assert len(active) == 24

for metric in ["delta_f1", "NPU"]:

    lower = active[f"{metric}_ci_low"]
    upper = active[f"{metric}_ci_high"]

    print(f"\n===== {metric} =====")
    print("Positive:", (lower > 0).sum())
    print("Negative:", (upper < 0).sum())
    print("Includes zero:", (
        (lower <= 0) & (upper >= 0)
    ).sum())

print("\nMULTISEED_SHARED_BOOTSTRAP_PASS")
