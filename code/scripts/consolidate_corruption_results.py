import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "reports/corruption_full"

output = root / "reports/corruption_summary"
output.mkdir(parents=True, exist_ok=True)

files = sorted(source.glob("*/metrics.csv"))

print("COMPLETED CHECKPOINTS:", len(files))

assert len(files) == 102, "INCOMPLETE_CAMPAIGN"

frames = []

for f in files:

    d = pd.read_csv(f, dtype={"level": str})

    assert len(d) == 161, f

    assert d.checkpoint_id.nunique() == 1

    assert d.checkpoint_sha256.nunique() == 1

    frames.append(d)

df = pd.concat(frames, ignore_index=True)

assert len(df) == 16422

keys = [
    "checkpoint_id",
    "split",
    "corruption",
    "level",
    "beta"
]

assert not df.duplicated(keys).any()

assert df.checkpoint_id.nunique() == 102

assert df.checkpoint_sha256.nunique() == 102

assert np.allclose(
    df.IR,
    df.CR + df.HR + df.NFR
)

assert np.allclose(
    df.NPU,
    df.CR - df.HR
)

assert np.allclose(
    df.delta_NPU,
    df.NPU - df.clean_NPU
)

manifest = pd.read_csv(
    root / "manifests/cyber_corruption_tasks.csv",
    dtype={"level": str}
)

condition_keys = [
    "checkpoint_id",
    "checkpoint_sha256",
    "split",
    "corruption",
    "level"
]

expected = set(
    manifest[condition_keys].itertuples(
        index=False, name=None
    )
)

observed = set(
    df[condition_keys].itertuples(
        index=False, name=None
    )
)

assert expected == observed

native = df[df.beta == 1].copy()

assert len(native) == 2346

identity = native[
    native.corruption == "identity"
].copy()

assert len(identity) == 102

identity["identity_pass"] = (
    np.isclose(identity.prediction_agreement, 1)
    & np.isclose(identity.semantic_agreement, 1)
    & np.isclose(identity.affinity_js_mean, 0, atol=1e-8)
    & np.isclose(identity.f1_degradation, 0)
    & np.isclose(identity.delta_NPU, 0)
)

quantized = (
    identity.architecture == "quantized_residual"
)

identity.loc[quantized, "identity_pass"] &= (
    np.isclose(
        identity.loc[
            quantized,
            "exact_code_tuple_agreement"
        ],
        1
    )
)

identity.to_csv(
    output / "identity_controls.csv",
    index=False
)

assert identity.identity_pass.all(), (
    "IDENTITY_CONTROL_FAILED"
)

active = native[
    (native.architecture != "prototype_only")
    & (native.corruption != "identity")
].copy()

assert len(active) == 1584

test = active[
    active.split == "independent_test"
].copy()

assert len(test) == 792


def category(x):

    return np.select(
        [x > 1e-12, x < -1e-12],
        ["positive", "negative"],
        default="zero"
    )


test["clean_utility"] = category(
    test.clean_NPU
)

test["corrupted_utility"] = category(
    test.NPU
)

test["compensatory_utility"] = (
    (test.clean_NPU < -1e-12)
    & (test.NPU > 1e-12)
)

test["harm_amplification"] = (
    (test.NPU < -1e-12)
    & (test.delta_NPU < -1e-12)
)

test["benefit_preserved"] = (
    (test.clean_NPU > 1e-12)
    & (test.NPU > 1e-12)
)

test["benefit_lost"] = (
    (test.clean_NPU > 1e-12)
    & (test.NPU <= 1e-12)
)

test["sign_reversal"] = (
    test.clean_NPU * test.NPU < 0
)

order = ["negative", "zero", "positive"]

transition = pd.crosstab(
    test.clean_utility,
    test.corrupted_utility
).reindex(
    index=order,
    columns=order,
    fill_value=0
)

metrics = [
    "semantic_f1",
    "native_scaled_f1",
    "delta_f1",
    "f1_degradation",
    "prediction_agreement",
    "semantic_agreement",
    "IR", "CR", "HR", "NFR",
    "NPU", "clean_NPU", "delta_NPU",
    "affinity_js_mean",
    "exact_code_tuple_agreement"
]

summary = test.groupby([
    "encoder",
    "dataset",
    "architecture",
    "corruption",
    "level"
])[metrics].mean()

family = test.groupby([
    "encoder",
    "dataset",
    "architecture",
    "corruption"
])[metrics].mean()

behavior = test.groupby([
    "encoder",
    "dataset",
    "architecture"
])[[
    "compensatory_utility",
    "harm_amplification",
    "benefit_preserved",
    "benefit_lost",
    "sign_reversal"
]].mean()

print("\n===== IDENTITY CONTROLS =====")
print("Passed:", identity.identity_pass.sum())

print("\n===== UTILITY TRANSITION =====")
print(transition.to_string())

print("\n===== CORRUPTION FAMILY SUMMARY =====")
print(family.round(6).to_string())

print("\n===== COMPLEMENTARY BEHAVIOR =====")
print(behavior.round(6).to_string())

print("\n===== GLOBAL TEST COUNTS =====")

for field in [
    "compensatory_utility",
    "harm_amplification",
    "benefit_preserved",
    "benefit_lost",
    "sign_reversal"
]:

    print(
        field,
        int(test[field].sum()),
        "/", len(test)
    )

df.to_csv(
    output / "all_beta_metrics.csv",
    index=False
)

native.to_csv(
    output / "native_fusion_metrics.csv",
    index=False
)

test.to_csv(
    output / "active_corrupted_test.csv",
    index=False
)

transition.to_csv(
    output / "corruption_utility_transition.csv"
)

summary.to_csv(
    output / "corruption_level_summary.csv"
)

family.to_csv(
    output / "corruption_family_summary.csv"
)

behavior.to_csv(
    output / "complementary_behavior_summary.csv"
)

print("\nTOTAL CONFIGURATIONS:", len(df))
print("TOTAL CONDITIONS:", len(native))
print("ACTIVE TEST CONDITIONS:", len(test))

print("CORRUPTION_CONSOLIDATION_PASS")
