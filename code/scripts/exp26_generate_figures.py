#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ["DATA"])

OUT = DATA / "reports/exp26_margin_flip"

FIG = OUT / "figures"

for fmt in ["pdf", "svg", "png", "source_data"]:
    (FIG / fmt).mkdir(
        parents=True, exist_ok=True
    )

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600
})

BLUE = "#315D89"
RED = "#B84D45"
ORANGE = "#C47D32"
GRAY = "#9299A1"

GROUPS = [
    "Cyber",
    "Digit-Five",
    "Independent"
]

TITLES = {
    "Cyber": "Malware prototype-residual",
    "Digit-Five": "Digit-Five targets",
    "Independent": "Independent additive heads"
}


def save(fig, name):

    for fmt in ["pdf", "svg", "png"]:

        fig.savefig(
            FIG / fmt / f"{name}.{fmt}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print("FIGURE_PASS", name, flush=True)


files = sorted(
    (OUT / "sample_level").glob("*.csv.gz")
)

assert len(files) == 160

d = pd.concat(
    [pd.read_csv(p) for p in files],
    ignore_index=True
)

d = d[d.active].copy()

assert d.checkpoint.nunique() == 130

print("ACTIVE SAMPLE-CHECKPOINT RECORDS:", len(d))


# =========================================
# F15: empirical decision boundary
# =========================================

z = d[
    d.finite_threshold & d.eligible
].copy()

fig, axes = plt.subplots(
    1, 3,
    figsize=(7.5, 3.1),
    sharex=True,
    sharey=True,
    layout="constrained"
)

maximum = max(
    z.critical_margin.max(),
    z.critical_advantage.max()
)

linthresh = 1e-3

for ax, group in zip(axes, GROUPS):

    g = z[z.group == group]

    assert len(g) > 0

    for changed, color, label in [
        (False, BLUE, "No flip"),
        (True, RED, "Observed flip")
    ]:

        r = g[g.observed_flip == changed]

        ax.scatter(
            r.critical_margin,
            r.critical_advantage,
            s=2,
            alpha=.18 if not changed else .65,
            color=color,
            edgecolors="none",
            rasterized=True,
            label=label
        )

    ax.plot(
        [0, maximum],
        [0, maximum],
        "--",
        color="black",
        linewidth=.8,
        label="Decision boundary"
    )

    ax.set_xscale(
        "symlog", linthresh=linthresh
    )

    ax.set_yscale(
        "symlog", linthresh=linthresh
    )

    ax.set_xlim(0, maximum*1.05)
    ax.set_ylim(0, maximum*1.05)

    ax.set_title(
        TITLES[group]
        + f"\n(n={len(g):,})"
    )

    ax.set_xlabel("Critical-rival margin")

    ax.set_aspect("equal", adjustable="box")

axes[0].set_ylabel(
    "Complementary advantage"
)

axes[0].legend(
    frameon=False,
    loc="upper left",
    markerscale=3
)

save(fig, "F15_empirical_margin_flip_boundary")

# Complete sample-level data remain available
# in sample_level/*.csv.gz.


# =========================================
# F16: primary margin and observed flips
# =========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(7.5, 5.1),
    layout="constrained"
)

bins_summary = []

for j, group in enumerate(GROUPS):

    g = d[d.group == group].copy()

    ax = axes[0, j]

    for changed, color, label in [
        (False, BLUE, "No flip"),
        (True, RED, "Observed flip")
    ]:

        v = np.sort(
            g.loc[
                g.observed_flip == changed,
                "primary_margin"
            ].to_numpy()
        )

        if len(v):

            ax.step(
                v,
                np.arange(1, len(v)+1)/len(v),
                where="post",
                color=color,
                linewidth=1.4,
                label=label
            )

    ax.set_xlabel("Primary margin")

    ax.set_ylabel(
        "Empirical CDF" if j == 0 else ""
    )

    ax.set_title(TITLES[group])

    ax.legend(frameon=False)

    # Descriptive margin bins. Binning is
    # performed separately for each group.

    g["margin_bin"] = pd.qcut(
        g.primary_margin,
        q=10,
        duplicates="drop"
    )

    b = g.groupby(
        "margin_bin",
        observed=True
    ).agg(
        n=("observed_flip", "size"),
        flips=("observed_flip", "sum"),
        median_margin=("primary_margin", "median")
    ).reset_index()

    b["flip_rate"] = b.flips / b.n

    b["group"] = group

    bins_summary.append(b)

    ax = axes[1, j]

    ax.plot(
        b.median_margin,
        100*b.flip_rate,
        marker="o",
        color=BLUE,
        linewidth=1.3,
        markersize=4
    )

    ax.set_xlabel("Median margin in decile")

    ax.set_ylabel(
        "Observed flip rate (%)"
        if j == 0 else ""
    )

    ax.grid(alpha=.15)

pd.concat(bins_summary).to_csv(
    FIG / "source_data/F16_margin_bins.csv",
    index=False
)

save(fig, "F16_primary_margin_and_flip_rate")


# =========================================
# F17: critical competitors
# =========================================

records = []

for group in GROUPS:

    g = d[d.group == group]

    for population, r in [
        ("Finite thresholds", g[g.finite_threshold]),
        (
            "Observed flips",
            g[g.finite_threshold & g.observed_flip]
        )
    ]:

        records.append({
            "group": group,
            "population": population,
            "n": len(r),
            "non_runner_up": int(
                r.non_runner_up.sum()
            ),
            "rate": (
                r.non_runner_up.mean()
                if len(r)
                else np.nan
            )
        })

r = pd.DataFrame(records)

r.to_csv(
    FIG / "source_data/F17_critical_rivals.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(6.7, 3.3),
    layout="constrained"
)

x = np.arange(len(GROUPS))

for i, (pop, color) in enumerate([
    ("Finite thresholds", BLUE),
    ("Observed flips", ORANGE)
]):

    g = r[
        r.population == pop
    ].set_index("group").reindex(GROUPS)

    ax.bar(
        x + (i-.5)*.34,
        100*g.rate,
        width=.34,
        color=color,
        label=pop
    )

ax.set_xticks(
    x, [TITLES[g] for g in GROUPS]
)

ax.set_ylabel(
    "Non-runner-up critical rivals (%)"
)

ax.set_ylim(0, 100)

ax.legend(frameon=False)

save(fig, "F17_critical_competitor_analysis")


# =========================================
# F18: synthetic controls
# =========================================

binary = pd.read_csv(
    ROOT / "diagnostics/controls/synthetic_controls.csv"
)

multi = pd.read_csv(
    ROOT / "diagnostics/multiclass_controls/"
    "multiclass_control_metrics.csv"
)

binary = binary[
    np.isclose(binary.beta, 1.)
].copy()

multi = multi[
    np.isclose(multi.beta, 1.)
].copy()

multi["control"] = multi.experiment.astype(
    str
).str.replace(
    r"_seed\d+$", "", regex=True
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(7.1, 3.3),
    layout="constrained"
)

records = []

for ax, source, title in [
    (axes[0], binary, "Binary controls"),
    (axes[1], multi, "Multiclass controls")
]:

    available = source.groupby(
        "control"
    ).seed.nunique()

    controls = [
        c for c in available.index
        if available[c] >= 5
    ]

    g = source[
        source.control.isin(controls)
    ].groupby("control").agg(
        mean_NPU=("NPU", "mean"),
        std_NPU=("NPU", "std"),
        n_seeds=("seed", "nunique")
    ).reset_index()

    assert len(g) > 0

    g = g.sort_values("mean_NPU")

    colors = [
        BLUE if v > 0
        else RED if v < 0
        else GRAY
        for v in g.mean_NPU
    ]

    ax.barh(
        g.control,
        100*g.mean_NPU,
        xerr=100*g.std_NPU.fillna(0),
        color=colors,
        capsize=2
    )

    ax.axvline(
        0, color="black",
        linestyle="--",
        linewidth=.8
    )

    ax.set_xlabel("Net predictive utility (pp)")

    ax.set_title(title)

    g["benchmark"] = title

    records.append(g)

pd.concat(records).to_csv(
    FIG / "source_data/F18_positive_controls.csv",
    index=False
)

save(fig, "F18_synthetic_positive_controls")

print("\nEXP26_PUBLICATION_FIGURES_PASS")
