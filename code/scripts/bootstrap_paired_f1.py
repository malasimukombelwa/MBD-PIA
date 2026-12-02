import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def macro_f1(y, pred, k):
    cm = np.bincount(
        y * k + pred,
        minlength=k*k
    ).reshape(k, k)

    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)

    return np.divide(
        2*tp, den,
        out=np.zeros(k),
        where=den > 0
    ).mean()


def evaluate(folder, repetitions, seed):

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    with np.load(
        folder / "components.npz",
        allow_pickle=False
    ) as d:

        y = d["labels"].astype(np.int64).reshape(-1)

        a = d["semantic"].argmax(1)
        b = d["native"].argmax(1)

        k = d["semantic"].shape[1]

    assert len(y) == len(a) == len(b)
    assert np.isin(y, np.arange(k)).all()

    f1a = macro_f1(y, a, k)
    f1b = macro_f1(y, b, k)

    groups = [
        np.flatnonzero(y == c)
        for c in np.unique(y)
    ]

    rng = np.random.default_rng(seed)

    distribution = np.zeros(repetitions)

    if not np.array_equal(a, b):

        for i in range(repetitions):

            idx = np.concatenate([
                rng.choice(
                    g, size=len(g), replace=True
                )
                for g in groups
            ])

            distribution[i] = (
                macro_f1(y[idx], b[idx], k)
                - macro_f1(y[idx], a[idx], k)
            )

    lo, hi = np.quantile(
        distribution, [0.025, 0.975]
    )

    return {
        "configuration": folder.name,
        "checkpoint_sha256":
            meta["checkpoint_sha256"],
        "encoder": meta.get("encoder", ""),
        "dataset": meta.get("dataset", "digit_five"),
        "target": meta.get("target", ""),
        "method": meta["method"],
        "architecture": meta.get("architecture", ""),
        "seed": meta["seed"],
        "split": meta["split"],
        "n": len(y),
        "semantic_macro_f1": f1a,
        "native_macro_f1": f1b,
        "delta_macro_f1": f1b-f1a,
        "ci95_low": lo,
        "ci95_high": hi,
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed
    }


p = argparse.ArgumentParser()

p.add_argument("--input", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--expected", type=int, required=True)
p.add_argument("--bootstrap", type=int, default=2000)
p.add_argument("--seed", type=int, default=42)

args = p.parse_args()

folders = sorted(
    f for f in args.input.iterdir()
    if (f / "components.npz").is_file()
    and (f / "metadata.json").is_file()
)

assert len(folders) == args.expected

records = []

for folder in folders:

    row = evaluate(
        folder,
        args.bootstrap,
        args.seed
    )

    records.append(row)

    print(
        folder.name,
        "delta:", round(row["delta_macro_f1"], 6),
        "CI:", [
            round(row["ci95_low"], 6),
            round(row["ci95_high"], 6)
        ],
        flush=True
    )

df = pd.DataFrame(records)

assert df.checkpoint_sha256.is_unique

args.output.parent.mkdir(
    parents=True, exist_ok=True
)

df.to_csv(args.output, index=False)

print("\nTOTAL:", len(df))
print("POSITIVE CI:", (df.ci95_low > 0).sum())
print("NEGATIVE CI:", (df.ci95_high < 0).sum())

print("CI INCLUDES ZERO:", (
    (df.ci95_low <= 0)
    & (df.ci95_high >= 0)
).sum())

print("PAIRED_F1_BOOTSTRAP_PASS")
