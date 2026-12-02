#!/usr/bin/env python3
"""MBD-PIA: Margin-Based Diagnostics and Predictive Intervention Analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


BETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def critical_thresholds(s, q):

    n = len(s)
    rows = np.arange(n)

    reference = s.argmax(axis=1)

    margins = s[rows, reference, None] - s

    advantages = q - q[rows, reference, None]

    eligible = advantages > 0
    eligible[rows, reference] = False

    ratios = np.full_like(s, np.inf)

    np.divide(
        margins,
        advantages,
        out=ratios,
        where=eligible,
    )

    critical = ratios.min(axis=1)

    rival = ratios.argmin(axis=1)
    rival[~np.isfinite(critical)] = -1

    margins[rows, reference] = np.inf

    semantic_margin = margins.min(axis=1)

    return reference, critical, rival, semantic_margin


def bootstrap_ci(delta, y, repetitions=2000):

    rng = np.random.default_rng(42)

    groups = [
        np.flatnonzero(y == label)
        for label in np.unique(y)
    ]

    values = np.empty(repetitions)

    for b in range(repetitions):

        indices = np.concatenate([
            rng.choice(
                g,
                size=len(g),
                replace=True
            )
            for g in groups
        ])

        values[b] = delta[indices].mean()

    return np.quantile(values, [0.025, 0.975])


def macro_f1(y, pred, classes):

    return float(f1_score(
        y,
        pred,
        labels=np.arange(classes),
        average="macro",
        zero_division=0,
    ))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)

    args = parser.parse_args()

    assert args.bootstrap > 0

    source = Path(args.input)
    output = Path(args.output)

    archive = source / "components.npz"

    assert archive.is_file(), f"Missing: {archive}"

    with np.load(archive, allow_pickle=False) as data:

        s = data["semantic"].astype(np.float64)
        q = data["complementary"].astype(np.float64)
        native = data["native"].astype(np.float64)

        y = data["labels"].reshape(-1)
        positions = data["positions"].reshape(-1)
        gate = data["gate"].reshape(-1)

    assert s.ndim == 2
    assert s.shape == q.shape == native.shape

    n, classes = s.shape

    assert n > 0 and classes >= 2
    assert len(y) == len(positions) == len(gate) == n
    assert np.isfinite(s).all()
    assert np.isfinite(q).all()
    assert np.isfinite(native).all()
    assert np.isfinite(gate).all()
    assert np.isin(y, np.arange(classes)).all()

    np.testing.assert_allclose(
        s + q,
        native,
        atol=3e-5,
        rtol=3e-5
    )

    native_pred = native.argmax(axis=1)

    assert np.array_equal(
        (s + q).argmax(axis=1),
        native_pred
    ), "Native prediction reconstruction failed"

    reference, critical, rival, margin = (
        critical_thresholds(s, q)
    )

    ref_correct = reference == y

    ref_acc = float(ref_correct.mean())

    ref_f1 = macro_f1(
        y, reference, classes
    )

    records = []
    samples = []

    print("===== MBD-PIA ANALYSIS =====")
    print("INPUT:", source)
    print("SAMPLES:", n)
    print("CLASSES:", classes)
    print("SEMANTIC_ACCURACY:", ref_acc)

    for beta in BETAS:

        pred = (s + beta * q).argmax(axis=1)

        correct = pred == y

        changed = pred != reference

        corrections = ~ref_correct & correct

        harms = ref_correct & ~correct

        neutral = changed & ~ref_correct & ~correct

        ir = int(changed.sum())
        cr = int(corrections.sum())
        hr = int(harms.sum())
        nr = int(neutral.sum())

        assert ir == cr + hr + nr

        delta = (
            correct.astype(np.int8)
            - ref_correct.astype(np.int8)
        )

        npu = float(delta.mean())

        assert np.isclose(
            npu, (cr - hr) / n
        )

        assert np.isclose(
            npu, correct.mean() - ref_acc
        )

        boundary = np.isclose(
            critical,
            beta,
            rtol=1e-7,
            atol=1e-9
        )

        eligible = (
            (margin > 0)
            & ~boundary
        )

        predicted_flip = beta > critical

        mismatches = int((
            predicted_flip[eligible]
            != changed[eligible]
        ).sum())

        assert mismatches == 0, (
            "THRESHOLD_MISMATCH",
            beta,
            mismatches
        )

        if beta == 0:

            assert ir == 0
            assert npu == 0

        if beta == 1:

            assert np.array_equal(
                pred, native_pred
            )

        low, high = bootstrap_ci(
            delta,
            y,
            args.bootstrap
        )

        f1 = macro_f1(
            y, pred, classes
        )

        record = {
            "beta": beta,
            "n": n,
            "semantic_accuracy": ref_acc,
            "fused_accuracy": float(correct.mean()),
            "semantic_macro_f1": ref_f1,
            "fused_macro_f1": f1,
            "delta_macro_f1": f1 - ref_f1,

            "flips": ir,
            "corrections": cr,
            "harms": hr,
            "neutral_flips": nr,

            "IR": ir / n,
            "CR": cr / n,
            "HR": hr / n,
            "NFR": nr / n,

            "NPU": npu,

            "IY": (
                (cr - hr) / ir
                if ir else None
            ),

            "NPU_ci95_low": float(low),
            "NPU_ci95_high": float(high),

            "oracle_accuracy": ref_acc + cr / n,
            "oracle_gain_over_fusion": hr / n,

            "threshold_eligible": int(eligible.sum()),
            "threshold_excluded": int((~eligible).sum()),
            "threshold_mismatches": mismatches,
        }

        records.append(record)

        samples.append(pd.DataFrame({
            "position": positions,
            "label": y,
            "beta": beta,
            "semantic_prediction": reference,
            "fused_prediction": pred,
            "semantic_margin": margin,
            "critical_beta": critical,
            "critical_rival": rival,
            "gate": gate,
            "flip": changed,
            "correction": corrections,
            "harm": harms,
            "neutral_flip": neutral,
        }))

    df = pd.DataFrame(records)

    output.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output / "intervention_metrics.csv",
        index=False
    )

    pd.concat(
        samples,
        ignore_index=True
    ).to_csv(
        output / "sample_diagnostics.csv",
        index=False
    )

    native_summary = next(
        r for r in records
        if r["beta"] == 1.0
    )

    metadata_file = source / "metadata.json"

    if metadata_file.exists():

        metadata = json.loads(
            metadata_file.read_text()
        )

        native_summary["source_metadata"] = metadata

    (output / "native_summary.json").write_text(
        json.dumps(
            native_summary,
            indent=2,
            allow_nan=False
        )
    )

    print("\n===== INTERVENTION METRICS =====")

    print(df[[
        "beta",
        "flips",
        "corrections",
        "harms",
        "neutral_flips",
        "NPU",
        "fused_macro_f1",
        "oracle_accuracy",
        "threshold_mismatches",
    ]].round(6).to_string(index=False))

    print("\n===== NATIVE FUSION SUMMARY =====")

    print(json.dumps(
        native_summary,
        indent=2,
        allow_nan=False
    ))

    print("\nOUTPUT:", output)
    print("MBD_ANALYSIS_PASS")


if __name__ == "__main__":
    main()
