#!/usr/bin/env python3

import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ["DATA"])

OUT = DATA / "reports/exp26_margin_flip"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = OUT / "sample_level"
SAMPLES.mkdir(exist_ok=True)

BETAS = [0., .25, .5, 1., 2., 4., 8.]

ATOL = 1e-6
RTOL = 1e-6

summaries = []
validations = []
provenance = []


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def discover():

    groups = [
        (
            "Cyber",
            DATA / "predictions/cyber_independent_test",
            "components.npz",
            102
        ),
        (
            "Digit-Five",
            DATA / "predictions/digit_adv_test",
            "components.npz",
            46
        ),
        (
            "Independent",
            DATA / "reports/independent_architectures",
            "test__identity_0.npz",
            12
        )
    ]

    tasks = []

    for group, folder, filename, expected in groups:

        files = sorted(folder.rglob(filename))

        assert len(files) == expected, (
            group, len(files), expected
        )

        for p in files:

            tasks.append(
                (group, p.parent.name, p)
            )

    assert len(tasks) == 160

    return tasks


def identify_dataset(group, name):

    if group == "Digit-Five":
        return name.split("_")[0]

    if "malevis" in name.lower():
        return "MaleVis"

    if "malimg" in name.lower():
        return "Malimg"

    raise ValueError(name)


def analyze(group, name, path):

    with np.load(path, allow_pickle=False) as z:

        s = z["semantic"].astype(np.float64)
        q = z["complementary"].astype(np.float64)
        native = z["native"].astype(np.float64)

        y = z["labels"].astype(np.int64)

        positions = (
            z["positions"]
            if "positions" in z.files
            else np.arange(len(y))
        )

        saved_threshold = (
            z["critical_beta"].copy()
            if "critical_beta" in z.files
            else None
        )

    assert s.shape == q.shape == native.shape
    assert len(s) == len(y)

    assert np.isfinite(s).all()
    assert np.isfinite(q).all()
    assert np.isfinite(native).all()

    n, C = s.shape

    assert C >= 2
    assert ((y >= 0) & (y < C)).all()

    rows = np.arange(n)

    dataset = identify_dataset(group, name)

    prototype_only = (
        group == "Cyber"
        and "_proto_" in name
    )

    active = not prototype_only

    if prototype_only:
        assert np.allclose(q, 0, atol=ATOL)

    # Verify the additive decomposition.

    np.testing.assert_allclose(
        native,
        s + q,
        atol=ATOL,
        rtol=RTOL
    )

    native_error = np.max(
        np.abs(native - (s + q))
    )

    primary = s.argmax(axis=1)

    native_pred = native.argmax(axis=1)

    native_flip = native_pred != primary

    # Primary runner-up.

    competitors = s.copy()

    competitors[rows, primary] = -np.inf

    runner = competitors.argmax(axis=1)

    primary_margin = (
        s[rows, primary] - s[rows, runner]
    )

    # Margins against every competitor.

    margins = (
        s[rows, primary][:, None] - s
    )

    advantages = (
        q - q[rows, primary][:, None]
    )

    admissible = advantages > 0

    admissible[rows, primary] = False

    ratios = np.full_like(
        margins, np.inf
    )

    np.divide(
        margins,
        advantages,
        out=ratios,
        where=admissible
    )

    critical = ratios.argmin(axis=1)

    threshold = ratios[rows, critical]

    finite = np.isfinite(threshold)

    critical_margin = np.full(n, np.nan)

    critical_advantage = np.full(n, np.nan)

    critical_margin[finite] = margins[
        rows[finite], critical[finite]
    ]

    critical_advantage[finite] = advantages[
        rows[finite], critical[finite]
    ]

    non_runner = finite & (critical != runner)

    critical[~finite] = -1

    # Primary numerical ties are excluded
    # using a fixed, explicit tolerance.

    primary_tol = ATOL + RTOL * np.maximum(
        1.,
        np.abs(s).max(axis=1)
    )

    primary_tie = primary_margin <= primary_tol

    # Check agreement with archived predictions
    # for the historical test configurations.

    legacy = None

    if group != "Independent":

        folder = (
            "cyber_independent_test"
            if group == "Cyber"
            else "digit_adv_test"
        )

        csv_path = (
            ROOT / "diagnostics"
            / folder / name
            / "sample_diagnostics.csv"
        )

        assert csv_path.is_file(), csv_path

        legacy = pd.read_csv(csv_path)

        assert len(legacy) == n * len(BETAS)

        assert not legacy.duplicated(
            ["position", "beta"]
        ).any()

        provenance.append({
            "group": group,
            "checkpoint": name,
            "source": str(csv_path),
            "sha256": digest(csv_path)
        })

    native_eligible = None
    native_predicted_flip = None

    for beta in BETAS:

        # Reconstruct scaled fusion from fixed logits.

        fused_scores = s + beta*q

        fused = fused_scores.argmax(axis=1)

        observed = fused != primary

        observation_source = "reconstructed_scores"

        if legacy is not None:

            recorded = legacy.loc[
                np.isclose(legacy.beta, beta)
            ].set_index("position")

            recorded = recorded.reindex(positions)

            assert not recorded[
                "fused_prediction"
            ].isna().any()

            np.testing.assert_array_equal(
                recorded.label.to_numpy(), y
            )

            np.testing.assert_array_equal(
                recorded.semantic_prediction.to_numpy(),
                primary
            )

            archived_pred = recorded[
                "fused_prediction"
            ].to_numpy(dtype=np.int64)

            observed = archived_pred != primary

            observation_source = "recorded_predictions"

        # At native scale, use actual stored fused logits.

        if beta == 1.:

            if legacy is not None:
                assert np.array_equal(
                    observed, native_flip
                ), ("Native flip disagreement", name)

            observed = native_flip

            observation_source = "stored_native_logits"

        predicted = threshold < beta

        # Distance to the decision boundary:
        # max_k [beta*a_k - m_k].

        difference = (
            beta*advantages - margins
        )

        difference[rows, primary] = -np.inf

        boundary_gap = difference.max(axis=1)

        scale = np.maximum(
            1.,
            np.maximum(
                np.abs(s).max(axis=1),
                np.abs(beta*q).max(axis=1)
            )
        )

        tolerance = ATOL + RTOL*scale

        boundary_tie = (
            np.abs(boundary_gap) <= tolerance
        )

        eligible = ~(
            primary_tie | boundary_tie
        )

        mismatch = eligible & (
            predicted != observed
        )

        tp = int(
            (eligible & predicted & observed).sum()
        )

        tn = int(
            (eligible & ~predicted & ~observed).sum()
        )

        fp = int(
            (eligible & predicted & ~observed).sum()
        )

        fn = int(
            (eligible & ~predicted & observed).sum()
        )

        validations.append({
            "group": group,
            "dataset": dataset,
            "checkpoint": name,
            "active": active,
            "beta": beta,
            "n": n,
            "eligible": int(eligible.sum()),
            "excluded": int((~eligible).sum()),
            "primary_ties": int(primary_tie.sum()),
            "boundary_ties": int(boundary_tie.sum()),
            "predicted_flips": int(predicted.sum()),
            "observed_flips": int(observed.sum()),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "mismatches": int(mismatch.sum()),
            "observation_source": observation_source
        })

        if beta == 1.:

            native_eligible = eligible.copy()

            native_predicted_flip = predicted.copy()

    # Intervention decomposition at native scale.

    correction = (
        (primary != y)
        & (native_pred == y)
    )

    harm = (
        (primary == y)
        & (native_pred != y)
    )

    neutral = (
        native_flip
        & (primary != y)
        & (native_pred != y)
    )

    assert np.array_equal(
        native_flip,
        correction | harm | neutral
    )

    IR = native_flip.mean()
    CR = correction.mean()
    HR = harm.mean()
    NFR = neutral.mean()

    NPU = CR - HR

    np.testing.assert_allclose(
        IR,
        CR + HR + NFR,
        atol=1e-12
    )

    np.testing.assert_allclose(
        NPU,
        (native_pred == y).mean()
        - (primary == y).mean(),
        atol=1e-12
    )

    sample = pd.DataFrame({
        "group": group,
        "dataset": dataset,
        "checkpoint": name,
        "active": active,
        "position": positions,
        "label": y,
        "primary_prediction": primary,
        "native_prediction": native_pred,
        "primary_margin": primary_margin,
        "critical_margin": critical_margin,
        "critical_advantage": critical_advantage,
        "critical_beta": threshold,
        "runner_up": runner,
        "critical_rival": critical,
        "finite_threshold": finite,
        "non_runner_up": non_runner,
        "observed_flip": native_flip,
        "predicted_flip": native_predicted_flip,
        "eligible": native_eligible,
        "correction": correction,
        "harm": harm,
        "neutral_flip": neutral
    })

    sample.to_csv(
        SAMPLES / f"{group}__{name}.csv.gz",
        index=False,
        compression="gzip"
    )

    if saved_threshold is not None:

        np.testing.assert_allclose(
            threshold,
            saved_threshold,
            atol=1e-6,
            rtol=1e-5
        )

    summaries.append({
        "group": group,
        "dataset": dataset,
        "checkpoint": name,
        "active": active,
        "n": n,
        "native_additivity_error": native_error,
        "median_primary_margin": np.median(
            primary_margin
        ),
        "median_margin_flip": (
            np.median(primary_margin[native_flip])
            if native_flip.any()
            else np.nan
        ),
        "median_margin_no_flip": (
            np.median(primary_margin[~native_flip])
            if (~native_flip).any()
            else np.nan
        ),
        "finite_thresholds": int(finite.sum()),
        "median_finite_threshold": (
            np.median(threshold[finite])
            if finite.any()
            else np.nan
        ),
        "non_runner_up_count": int(non_runner.sum()),
        "non_runner_up_rate": (
            non_runner.sum()/finite.sum()
            if finite.any()
            else np.nan
        ),
        "non_runner_up_flips": int(
            (non_runner & native_flip).sum()
        ),
        "IR": IR,
        "CR": CR,
        "HR": HR,
        "NFR": NFR,
        "NPU": NPU,
        "IY": NPU/IR if IR > 0 else np.nan
    })

    provenance.append({
        "group": group,
        "checkpoint": name,
        "source": str(path),
        "sha256": digest(path)
    })

    print(
        "CHECKPOINT_PASS",
        group, name,
        "n=", n,
        "flips=", int(native_flip.sum()),
        "NPU=", round(NPU, 6),
        flush=True
    )


tasks = discover()

for group, name, path in tasks:
    analyze(group, name, path)

summary = pd.DataFrame(summaries)

validation = pd.DataFrame(validations)

summary.to_csv(
    OUT / "checkpoint_summary.csv",
    index=False
)

validation.to_csv(
    OUT / "threshold_validation.csv",
    index=False
)

pd.DataFrame(provenance).to_csv(
    OUT / "source_provenance.csv",
    index=False
)

assert len(summary) == 160
assert summary.active.sum() == 130
assert len(validation) == 160 * 7

assert (
    validation.eligible + validation.excluded
    == validation.n
).all()

assert (
    validation.TP + validation.TN
    + validation.FP + validation.FN
    == validation.eligible
).all()

active = validation[validation.active]

aggregate = active.groupby(
    ["group", "beta"]
)[[
    "n", "eligible", "excluded",
    "TP", "TN", "FP", "FN",
    "mismatches"
]].sum().reset_index()

aggregate.to_csv(
    OUT / "threshold_validation_summary.csv",
    index=False
)

print("\n===== CHECKPOINT COVERAGE =====")

print(
    summary.groupby(
        ["group", "active"]
    ).size().to_string()
)

print("\n===== THRESHOLD VALIDATION =====")

print(aggregate.to_string(index=False))

print("\n===== NATIVE SCALE SUMMARY =====")

print(
    summary[summary.active].groupby("group")[
        ["IR", "CR", "HR", "NFR", "NPU"]
    ].mean().to_string()
)

print("\nTOTAL CHECKPOINTS:", len(summary))

print(
    "TOTAL ELIGIBLE ACTIVE COMPARISONS:",
    int(active.eligible.sum())
)

print(
    "TOTAL EXCLUDED ACTIVE COMPARISONS:",
    int(active.excluded.sum())
)

print(
    "TOTAL MISMATCHES:",
    int(validation.mismatches.sum())
)

assert validation.mismatches.sum() == 0, (
    "Threshold mismatch detected. "
    "Inspect threshold_validation.csv."
)

print("\nEXP26_EMPIRICAL_VALIDATION_PASS")
