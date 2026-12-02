import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

out = root / "reports/statistical_inference"

cyber = pd.read_csv(
    out / "cyber_test_f1_ci95.csv"
)

digit = pd.read_csv(
    out / "digit_test_f1_ci95.csv"
)

assert len(cyber) == 102
assert len(digit) == 46

cyber["benchmark"] = "Cyber"
digit["benchmark"] = "Digit-Five"

df = pd.concat(
    [cyber, digit],
    ignore_index=True
)

assert len(df) == 148
assert df.checkpoint_sha256.is_unique

df["ci_category"] = np.select(
    [
        df.ci95_low > 0,
        df.ci95_high < 0
    ],
    [
        "positive",
        "negative"
    ],
    default="includes_zero"
)

active = df[
    df.architecture != "prototype_only"
].copy()

assert len(active) == 118

for field in [
    "semantic_macro_f1",
    "native_macro_f1",
    "delta_macro_f1",
    "ci95_low",
    "ci95_high"
]:
    active[field + "_pp"] = active[field] * 100

cols = [
    "benchmark",
    "configuration",
    "delta_macro_f1_pp",
    "ci95_low_pp",
    "ci95_high_pp"
]

print("===== POSITIVE INTERVALS =====")

positive = active[
    active.ci_category == "positive"
].sort_values(
    "delta_macro_f1",
    ascending=False
)

print(positive[cols].to_string(index=False))

print("\n===== NEGATIVE INTERVALS =====")

negative = active[
    active.ci_category == "negative"
].sort_values("delta_macro_f1")

print(negative[cols].to_string(index=False))

print("\n===== BENCHMARK SUMMARY =====")

summary = pd.crosstab(
    active.benchmark,
    active.ci_category
)

print(summary.to_string())

print("\n===== ARCHITECTURE SUMMARY =====")

print(pd.crosstab(
    active.architecture.fillna("digit_residual"),
    active.ci_category
))

active.to_csv(
    out / "all_active_test_f1_intervals.csv",
    index=False
)

positive.to_csv(
    out / "positive_f1_intervals.csv",
    index=False
)

negative.to_csv(
    out / "negative_f1_intervals.csv",
    index=False
)

summary.to_csv(
    out / "bootstrap_benchmark_summary.csv"
)

print("\nBOOTSTRAP_CONSOLIDATION_PASS")
