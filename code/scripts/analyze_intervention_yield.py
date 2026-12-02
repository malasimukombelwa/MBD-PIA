import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

out = root / "reports/intervention_yield"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    root / "reports/corruption_summary/active_corrupted_test.csv"
)

assert len(df) == 792
assert df.checkpoint_id.nunique() == 72

assert np.allclose(
    df.IR, df.CR + df.HR + df.NFR
)

assert np.allclose(
    df.NPU, df.CR - df.HR
)

active = df[df.IR > 0].copy()

active["correction_probability"] = (
    active.CR / active.IR
)

active["harm_probability"] = (
    active.HR / active.IR
)

active["neutral_probability"] = (
    active.NFR / active.IR
)

active["intervention_yield"] = (
    active.NPU / active.IR
)

active["affinity_stability"] = (
    1 - active.affinity_js_mean / np.log(2)
)

assert np.allclose(
    active.correction_probability
    + active.harm_probability
    + active.neutral_probability,
    1
)

assert active.intervention_yield.between(
    -1-1e-8, 1+1e-8
).all()

assert np.allclose(
    active.NPU,
    active.IR * active.intervention_yield
)

metrics = [
    "IR", "NPU",
    "intervention_yield",
    "correction_probability",
    "harm_probability",
    "neutral_probability"
]

summary = active.groupby([
    "encoder", "dataset", "architecture"
])[metrics].mean()

family = active.groupby([
    "encoder", "dataset",
    "architecture", "corruption"
])[metrics].mean()

print("===== INTERVENTION COVERAGE =====")
print("Total conditions:", len(df))
print("Effective interventions:", len(active))
print("Inactive conditions:", len(df)-len(active))

print("\n===== GLOBAL INTERVENTION QUALITY =====")
print(active[metrics].mean().round(6).to_string())

print("\n===== ARCHITECTURE SUMMARY =====")
print(summary.round(6).to_string())

print("\n===== CORRUPTION FAMILY SUMMARY =====")
print(family.round(6).to_string())

# Recover the number of decisions in each category.
# Counts are pooled over repeated model-condition evaluations.
counts = {}

for name in ["IR", "CR", "HR", "NFR"]:

    raw = df[name] * df.n
    rounded = np.rint(raw)

    assert np.allclose(raw, rounded, atol=1e-6)

    counts[name] = int(rounded.sum())

assert counts["IR"] == (
    counts["CR"] + counts["HR"] + counts["NFR"]
)

print("\n===== POOLED INTERVENTION COUNTS =====")

for name, value in counts.items():
    print(name, value)

if counts["IR"] > 0:

    print("Correction probability:",
          counts["CR"]/counts["IR"])

    print("Harm probability:",
          counts["HR"]/counts["IR"])

    print("Neutral probability:",
          counts["NFR"]/counts["IR"])

    print("Pooled yield:",
          (counts["CR"]-counts["HR"])/counts["IR"])

# Correlations with conditional intervention quality.
records = []

for predictor in [
    "affinity_stability",
    "exact_code_tuple_agreement",
    "IR",
    "f1_degradation",
    "semantic_agreement"
]:

    d = active[
        [predictor, "intervention_yield"]
    ].dropna()

    records.append({
        "predictor": predictor,
        "outcome": "intervention_yield",
        "n": len(d),
        "spearman": d[predictor].rank().corr(
            d.intervention_yield.rank()
        )
    })

corr = pd.DataFrame(records)

print("\n===== STABILITY VERSUS INTERVENTION QUALITY =====")
print(corr.round(6).to_string(index=False))

active.to_csv(
    out / "intervention_yield_per_condition.csv",
    index=False
)

summary.to_csv(
    out / "architecture_yield_summary.csv"
)

family.to_csv(
    out / "corruption_yield_summary.csv"
)

corr.to_csv(
    out / "yield_correlations.csv",
    index=False
)

pd.DataFrame([counts]).to_csv(
    out / "pooled_intervention_counts.csv",
    index=False
)

print("\nINTERVENTION_YIELD_ANALYSIS_PASS")
