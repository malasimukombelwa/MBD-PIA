#!/usr/bin/env python3

import os
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT / "scripts"))

from analyze_components import critical_thresholds, BETAS

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

OUT = ROOT / "diagnostics/multiclass_controls"
OUT.mkdir(parents=True, exist_ok=True)

K = 5
N = 2000
SEEDS = [42, 43, 44, 45, 46]

records = []
checks = []


def check(name, condition):

    assert bool(condition), name

    checks.append({
        "test": name,
        "status": "PASS"
    })

    print("PASS:", name, flush=True)


def run_engine(name, s, q, y, seed=42):

    s = np.asarray(s, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    assert s.shape == q.shape
    assert len(s) == len(y)

    folder = OUT / name

    source = folder / "components"
    diagnostic = folder / "diagnostics"

    source.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        source / "components.npz",
        semantic=s,
        complementary=q,
        native=s + q,
        labels=y,
        positions=np.arange(len(y)),
        gate=np.ones(len(y))
    )

    (source / "metadata.json").write_text(
        json.dumps({
            "experiment": name,
            "seed": seed,
            "n_samples": len(y),
            "n_classes": s.shape[1],
            "synthetic": True
        }, indent=2)
    )

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/analyze_components.py"),
            "--input", str(source),
            "--output", str(diagnostic),
            "--bootstrap", "500"
        ],
        capture_output=True,
        text=True
    )

    (folder / "engine.log").write_text(
        result.stdout + "\n" + result.stderr
    )

    assert result.returncode == 0, result.stderr
    assert "MBD_ANALYSIS_PASS" in result.stdout

    metrics = pd.read_csv(
        diagnostic / "intervention_metrics.csv"
    )

    assert len(metrics) == len(BETAS)

    assert (metrics.threshold_mismatches == 0).all()

    np.testing.assert_allclose(
        metrics.IR,
        metrics.CR + metrics.HR + metrics.NFR
    )

    np.testing.assert_allclose(
        metrics.NPU,
        metrics.CR - metrics.HR
    )

    metrics["experiment"] = name
    metrics["seed"] = seed

    records.append(metrics)

    print("ENGINE_PASS:", name, flush=True)

    return metrics


# -------------------------------------------------------
# T01–T05: stochastic multiclass positive/negative controls
# -------------------------------------------------------

for seed in SEEDS:

    rng = np.random.default_rng(seed)

    y = rng.integers(0, K, N)

    truth = np.eye(K)[y]

    s = truth + rng.normal(
        0, 1.5, size=(N, K)
    )

    controls = {
        "zero": np.zeros_like(s),

        "uniform": np.broadcast_to(
            rng.normal(0, 3, size=(N, 1)),
            s.shape
        ).copy(),

        "informative": (
            3 * truth
            + rng.normal(0, .5, size=(N, K))
        ),

        "misleading": (
            -3 * truth
            + rng.normal(0, .5, size=(N, K))
        ),

        "random": rng.normal(
            0, 1, size=(N, K)
        )
    }

    for name, q in controls.items():

        result = run_engine(
            f"{name}_seed{seed}",
            s, q, y, seed
        )

        native = result[
            result.beta == 1
        ].iloc[0]

        if name in ["zero", "uniform"]:

            check(
                f"{name}_no_intervention_seed{seed}",
                (result.IR == 0).all()
            )

        elif name == "informative":

            check(
                f"informative_positive_seed{seed}",
                native.NPU > 0
            )

        elif name == "misleading":

            check(
                f"misleading_negative_seed{seed}",
                native.NPU < 0
            )

        else:

            check(
                f"random_finite_seed{seed}",
                np.isfinite(native.NPU)
            )


# -------------------------------------------------------
# T06: directional locking
# -------------------------------------------------------

s = np.array([
    [4., 2., 1., 0., -1.]
])

q = np.array([
    [3., 1., 2., 0., -2.]
])

ref, critical, rival, margin = critical_thresholds(s, q)

check(
    "directional_lock_infinite_threshold",
    np.isinf(critical[0])
)

check(
    "directional_lock_no_rival",
    rival[0] == -1
)

result = run_engine(
    "directional_locking",
    s, q, np.array([0])
)

check(
    "directional_lock_no_flip",
    (result.IR == 0).all()
)


# -------------------------------------------------------
# T07: the critical rival is not the semantic runner-up
# -------------------------------------------------------

s = np.array([
    [5., 4., 2., 0., -1.]
])

q = np.array([
    [0., .1, 6., 0., -1.]
])

ref, critical, rival, margin = critical_thresholds(s, q)

check(
    "non_runner_up_reference",
    ref[0] == 0
)

check(
    "non_runner_up_critical_rival",
    rival[0] == 2
)

check(
    "non_runner_up_threshold",
    np.isclose(critical[0], .5)
)

check(
    "non_runner_up_semantic_margin",
    np.isclose(margin[0], 1.)
)

run_engine(
    "non_runner_up",
    s, q, np.array([2])
)


# -------------------------------------------------------
# T08: boundary ties and baseline ties
# -------------------------------------------------------

s = np.array([
    [2., 1., 0., -1., -2.],
    [1., 2., 0., -1., -2.],
    [2., 2., 0., -1., -2.]
])

q = np.array([
    [0., 1., 0., 0., 0.],
    [1., 0., 0., 0., 0.],
    [0., 1., 0., 0., 0.]
])

ref, critical, rival, margin = critical_thresholds(s, q)

check(
    "boundary_threshold",
    np.allclose(critical, [1., 1., 0.])
)

check(
    "baseline_tie_detected",
    margin[2] == 0
)

result = run_engine(
    "boundary_ties",
    s, q, np.array([0, 1, 0])
)

native = result[result.beta == 1].iloc[0]

check(
    "boundary_cases_excluded",
    native.threshold_excluded == 3
)

# At beta=1, NumPy argmax resolves ties by first index.
check(
    "boundary_actual_flip_count",
    native.flips == 2
)


# -------------------------------------------------------
# T09: common positive scaling
# -------------------------------------------------------

rng = np.random.default_rng(2026)

s = rng.normal(size=(N, K))
q = rng.normal(size=(N, K))

ref, critical, rival, margin = critical_thresholds(s, q)

for scale in [.01, .1, 10., 100.]:

    ref2, critical2, rival2, margin2 = (
        critical_thresholds(scale*s, scale*q)
    )

    check(
        f"scale_reference_{scale}",
        np.array_equal(ref, ref2)
    )

    check(
        f"scale_critical_threshold_{scale}",
        np.allclose(critical, critical2)
    )

    check(
        f"scale_rival_{scale}",
        np.array_equal(rival, rival2)
    )


# -------------------------------------------------------
# T10: random multiclass threshold stress test
# -------------------------------------------------------

comparisons = 0
excluded = 0

for classes in [3, 5, 10, 24, 26]:

    s = rng.normal(size=(N, classes))
    q = rng.normal(size=(N, classes))

    ref, critical, rival, margin = (
        critical_thresholds(s, q)
    )

    for beta in np.linspace(0, 10, 101):

        actual = (
            (s + beta*q).argmax(1) != ref
        )

        predicted = beta > critical

        boundary = np.isclose(
            critical, beta,
            rtol=1e-7,
            atol=1e-9
        )

        eligible = (
            (margin > 0) & ~boundary
        )

        check(
            f"threshold_k{classes}_beta{beta:.2f}",
            np.array_equal(
                actual[eligible],
                predicted[eligible]
            )
        )

        comparisons += int(eligible.sum())
        excluded += int((~eligible).sum())


# -------------------------------------------------------
# T11: neutral intervention
# -------------------------------------------------------

s = np.array([
    [3., 2., 1., 0., -1.]
])

q = np.array([
    [0., 3., 0., 0., 0.]
])

result = run_engine(
    "neutral_intervention",
    s, q, np.array([2])
)

native = result[result.beta == 1].iloc[0]

check("neutral_flip_exists", native.flips == 1)
check("neutral_flip_count", native.neutral_flips == 1)
check("neutral_flip_no_utility", native.NPU == 0)
check("neutral_flip_zero_yield", native.IY == 0)


# -------------------------------------------------------
# T12: corrections, harms and neutral flips
# -------------------------------------------------------

s = np.tile(
    [3., 2., 1., 0., -1.],
    (4, 1)
)

q = np.array([
    [0., 3., 0., 0., 0.],
    [0., 3., 0., 0., 0.],
    [0., 3., 0., 0., 0.],
    [0., 0., 0., 0., 0.]
])

y = np.array([1, 0, 2, 0])

result = run_engine(
    "intervention_decomposition",
    s, q, y
)

native = result[result.beta == 1].iloc[0]

check("decomposition_flips", native.flips == 3)
check("decomposition_corrections", native.corrections == 1)
check("decomposition_harms", native.harms == 1)
check("decomposition_neutral", native.neutral_flips == 1)

check(
    "decomposition_zero_utility",
    native.NPU == 0
)


# -------------------------------------------------------
# Consolidation
# -------------------------------------------------------

df = pd.concat(records, ignore_index=True)

df.to_csv(
    OUT / "multiclass_control_metrics.csv",
    index=False
)

pd.DataFrame(checks).to_csv(
    OUT / "multiclass_validation_checks.csv",
    index=False
)

native = df[df.beta == 1].copy()

native.to_csv(
    OUT / "native_control_summary.csv",
    index=False
)

print("\n===== NATIVE CONTROL SUMMARY =====")

print(native[[
    "experiment",
    "IR", "CR", "HR", "NFR",
    "NPU", "IY"
]].round(6).to_string(index=False))

print("\n===== VALIDATION SUMMARY =====")
print("Engine experiments:", len(records))
print("Engine beta configurations:", len(df))
print("Passing assertions:", len(checks))
print("Multiclass threshold comparisons:", comparisons)
print("Boundary exclusions:", excluded)

print("\nMULTICLASS_CONTROLS_PASS")
