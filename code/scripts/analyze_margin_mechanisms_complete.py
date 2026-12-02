import os
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

source = root / "predictions/cyber_complete"
output = root / "reports/margin_mechanisms_complete"

output.mkdir(parents=True, exist_ok=True)

records = []

for folder in sorted(source.iterdir()):

    if not (folder / "metadata.json").exists():
        continue

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    with np.load(
        folder / "components.npz",
        allow_pickle=False
    ) as data:

        s = data["semantic"].astype(np.float64)
        q = data["complementary"].astype(np.float64)
        y = data["labels"].reshape(-1)
        gate = data["gate"].reshape(-1)

    n = len(s)
    rows = np.arange(n)
    pred = s.argmax(1)

    margins = s[rows, pred, None] - s
    advantages = q - q[rows, pred, None]

    eligible = advantages > 0
    eligible[rows, pred] = False

    ratios = np.full_like(s, np.inf)

    np.divide(
        margins,
        advantages,
        out=ratios,
        where=eligible
    )

    critical = ratios.min(1)

    margins[rows, pred] = np.inf
    margin = margins.min(1)

    s_centered = s - s.mean(1, keepdims=True)
    q_centered = q - q.mean(1, keepdims=True)

    s_norm = np.linalg.norm(s_centered, axis=1)
    q_norm = np.linalg.norm(q_centered, axis=1)

    relative = q_norm / np.maximum(s_norm, 1e-12)

    finite = np.isfinite(critical)

    records.append({
        "configuration": folder.name,
        "encoder": meta["encoder"],
        "dataset": meta["dataset"],
        "architecture": meta["architecture"],
        "seed": meta["seed"],
        "n": n,

        "margin_mean": margin.mean(),
        "margin_median": np.median(margin),

        "semantic_norm_mean": s_norm.mean(),
        "complementary_norm_mean": q_norm.mean(),
        "relative_norm_mean": relative.mean(),

        "gate_mean": (
            gate.mean()
            if meta["residual_active"]
            else np.nan
        ),

        "zero_complementary_rate": (
            q_norm <= 1e-12
        ).mean(),

        "finite_threshold_rate": finite.mean(),

        "critical_beta_median_finite": (
            np.median(critical[finite])
            if finite.any()
            else np.nan
        ),

        "threshold_below_1": (critical < 1).mean(),
        "threshold_below_2": (critical < 2).mean(),
        "threshold_below_4": (critical < 4).mean(),
        "threshold_below_8": (critical < 8).mean(),

        "native_IR": (
            (s + q).argmax(1) != pred
        ).mean(),
    })

df = pd.DataFrame(records)

assert len(df) == 102

df["variant"] = df.configuration.str.extract(
    r"(roda_.+)_seed\d+$"
)[0]

assert df.variant.notna().all()

df.to_csv(
    output / "margin_mechanisms_per_run.csv",
    index=False
)

active = df[
    df.architecture != "prototype_only"
]

metrics = [
    "margin_median",
    "complementary_norm_mean",
    "relative_norm_mean",
    "gate_mean",
    "finite_threshold_rate",
    "critical_beta_median_finite",
    "threshold_below_1",
    "threshold_below_8",
    "native_IR"
]

summary = active.groupby([
    "encoder",
    "dataset",
    "architecture"
])[metrics].mean()

summary.to_csv(
    output / "margin_mechanisms_summary.csv"
)

print("===== MARGIN MECHANISMS =====")
print(summary.round(6).to_string())

print("\n===== VARIANT SUMMARY =====")

print(
    active.groupby([
        "encoder",
        "dataset",
        "variant"
    ])[metrics].mean().round(6).to_string()
)

print("\nMARGIN_MECHANISMS_PASS")
