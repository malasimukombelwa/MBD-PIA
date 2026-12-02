import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

OUT = ROOT / "reports/test_margin_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

sources = [
    ("Cyber", "cyber_independent_test", 102),
    ("Digit-Five", "digit_adv_test", 46)
]

records = []
hashes = set()

def median_or_nan(x):
    return float(np.median(x)) if len(x) else np.nan

for benchmark, name, expected in sources:

    base = ROOT / "predictions" / name

    folders = sorted(
        p for p in base.iterdir()
        if (p / "components.npz").is_file()
    )

    assert len(folders) == expected

    for folder in folders:

        meta = json.loads(
            (folder / "metadata.json").read_text()
        )

        digest = meta["checkpoint_sha256"]

        assert digest not in hashes
        hashes.add(digest)

        diagnostic = (
            ROOT / "diagnostics" / name
            / folder.name / "sample_diagnostics.csv"
        )

        df = pd.read_csv(diagnostic)

        df = df[df.beta == 1].copy()

        assert df.position.is_unique

        with np.load(
            folder / "components.npz",
            allow_pickle=False
        ) as d:

            s = d["semantic"].astype(np.float64)
            q = d["complementary"].astype(np.float64)
            y = d["labels"].reshape(-1)
            positions = d["positions"].reshape(-1)

        n = len(y)

        assert len(df) == n
        assert len(np.unique(positions)) == n

        df = df.set_index("position").loc[positions]

        assert np.array_equal(
            df.label.to_numpy(), y
        )

        ref = s.argmax(1)

        assert np.array_equal(
            df.semantic_prediction.to_numpy(),
            ref
        )

        fused = (s + q).argmax(1)

        assert np.array_equal(
            df.fused_prediction.to_numpy(),
            fused
        )

        scores = s.copy()
        scores[np.arange(n), ref] = -np.inf
        runner_up = scores.argmax(1)

        margin = df.semantic_margin.to_numpy()
        threshold = df.critical_beta.to_numpy()
        rival = df.critical_rival.to_numpy()

        finite = np.isfinite(threshold)

        non_runner_up = (
            finite & (rival != runner_up)
        )

        flip = fused != ref

        correction = (ref != y) & (fused == y)
        harm = (ref == y) & (fused != y)
        neutral = flip & (ref != y) & (fused != y)

        assert flip.sum() == (
            correction.sum()
            + harm.sum()
            + neutral.sum()
        )

        boundary = np.isclose(
            threshold, 1.,
            rtol=1e-7, atol=1e-9
        )

        eligible = (margin > 0) & ~boundary

        mismatch = np.sum(
            (flip != (threshold < 1))[eligible]
        )

        assert mismatch == 0

        architecture = meta.get(
            "architecture", "digit_residual"
        )

        row = {
            "benchmark": benchmark,
            "configuration": folder.name,
            "checkpoint_sha256": digest,
            "encoder": meta.get("encoder", ""),
            "dataset": meta.get("dataset", "digit_five"),
            "target": meta.get("target", ""),
            "architecture": architecture,
            "method": meta["method"],
            "seed": meta["seed"],
            "n": n,

            "median_semantic_margin": np.median(margin),

            "finite_threshold_rate": finite.mean(),
            "directional_lock_rate": (~finite).mean(),

            "median_finite_threshold":
                median_or_nan(threshold[finite]),

            "threshold_below_one_rate":
                (threshold < 1).mean(),

            "threshold_below_eight_rate":
                (threshold < 8).mean(),

            "non_runner_up_rate":
                non_runner_up.mean(),

            "non_runner_up_given_finite":
                (
                    non_runner_up.sum()/finite.sum()
                    if finite.any() else np.nan
                ),

            "non_runner_up_given_flip":
                (
                    (non_runner_up & flip).sum()/flip.sum()
                    if flip.any() else np.nan
                ),

            "IR": flip.mean(),

            "NPU":
                (correction.sum()-harm.sum())/n,

            "median_margin_correction":
                median_or_nan(margin[correction]),

            "median_margin_harm":
                median_or_nan(margin[harm]),

            "median_margin_neutral":
                median_or_nan(margin[neutral]),

            "median_margin_no_flip":
                median_or_nan(margin[~flip]),

            "n_corrections": correction.sum(),
            "n_harms": harm.sum(),
            "n_neutral": neutral.sum(),
            "n_flips": flip.sum(),

            "threshold_eligible": eligible.sum(),
            "threshold_excluded": (~eligible).sum(),
            "threshold_mismatches": mismatch
        }

        records.append(row)

        print(
            "MARGIN_TEST_PASS",
            benchmark, folder.name,
            flush=True
        )

df = pd.DataFrame(records)

assert len(df) == 148
assert df.checkpoint_sha256.is_unique
assert (df.threshold_mismatches == 0).all()

active = df[
    df.architecture != "prototype_only"
].copy()

assert len(active) == 118

metrics = [
    "median_semantic_margin",
    "finite_threshold_rate",
    "directional_lock_rate",
    "median_finite_threshold",
    "threshold_below_one_rate",
    "threshold_below_eight_rate",
    "non_runner_up_given_finite",
    "non_runner_up_given_flip",
    "IR",
    "NPU",
    "median_margin_correction",
    "median_margin_harm",
    "median_margin_neutral",
    "median_margin_no_flip"
]

summary = active.groupby([
    "benchmark",
    "encoder",
    "dataset",
    "architecture"
], dropna=False)[metrics].mean()

print("\n===== TEST MARGIN SUMMARY =====")
print(summary.round(6).to_string())

print("\n===== THRESHOLD VERIFICATION =====")
print("Checkpoints:", len(df))
print("Active checkpoints:", len(active))
print("Eligible:", df.threshold_eligible.sum())
print("Excluded:", df.threshold_excluded.sum())
print("Mismatches:", df.threshold_mismatches.sum())

df.to_csv(
    OUT / "test_margin_all_checkpoints.csv",
    index=False
)

active.to_csv(
    OUT / "test_margin_active_checkpoints.csv",
    index=False
)

summary.to_csv(
    OUT / "test_margin_summary.csv"
)

print("\nTEST_MARGIN_DIAGNOSTICS_PASS")
