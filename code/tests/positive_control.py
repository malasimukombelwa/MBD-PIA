import numpy as np
import pandas as pd
from pathlib import Path
import os

records = []

for seed in range(42, 47):

    rng = np.random.default_rng(seed)

    n = 10000

    # Synthetic latent class.
    truth = rng.choice([-1, 1], size=n)

    y = (truth == 1).astype(int)

    # Independent noisy observations of the latent class.
    primary = truth + rng.normal(0, 1.5, n)
    auxiliary = truth + rng.normal(0, 0.8, n)

    s = np.column_stack([-primary, primary])

    signals = {
        "informative": auxiliary,
        "misleading": -auxiliary,
        "random": rng.normal(0, 1, n),
        "absent": np.zeros(n),
    }

    ref = s.argmax(1)
    ref_ok = ref == y

    for name, signal in signals.items():

        q = np.column_stack([-signal, signal])

        rows = np.arange(n)

        rival = 1 - ref

        margin = (
            s[rows, ref] - s[rows, rival]
        )

        advantage = (
            q[rows, rival] - q[rows, ref]
        )

        critical = np.full(n, np.inf)

        np.divide(
            margin,
            advantage,
            out=critical,
            where=advantage > 0
        )

        for beta in [0, 0.25, 0.5, 1, 2, 4, 8]:

            pred = (s + beta*q).argmax(1)

            correct = pred == y

            flips = pred != ref

            cr = (~ref_ok & correct).sum()
            hr = (ref_ok & ~correct).sum()
            nr = (flips & ~ref_ok & ~correct).sum()

            npu = (cr-hr)/n

            mask = (
                (margin > 0)
                & ~np.isclose(critical, beta)
            )

            mismatch = (
                (beta > critical)[mask]
                != flips[mask]
            ).sum()

            assert mismatch == 0

            assert flips.sum() == cr + hr + nr

            assert np.isclose(
                npu,
                correct.mean()-ref_ok.mean()
            )

            if beta == 1:

                if name == "informative":
                    assert npu > 0

                elif name == "misleading":
                    assert npu < 0

            if name == "absent":
                assert flips.sum() == 0
                assert npu == 0

            records.append({
                "seed": seed,
                "control": name,
                "beta": beta,
                "n": n,
                "semantic_accuracy": ref_ok.mean(),
                "fused_accuracy": correct.mean(),
                "IR": flips.mean(),
                "CR": cr/n,
                "HR": hr/n,
                "NFR": nr/n,
                "NPU": npu,
                "threshold_mismatches": mismatch,
            })

df = pd.DataFrame(records)

out = (
    Path(os.environ["SCRATCH"])
    / "MBD_PIA_2026/diagnostics/controls"
)

out.mkdir(parents=True, exist_ok=True)

df.to_csv(
    out / "synthetic_controls.csv",
    index=False
)

summary = (
    df[df.beta == 1]
    .groupby("control")
    [["semantic_accuracy", "fused_accuracy",
      "IR", "CR", "HR", "NPU"]]
    .mean()
)

print("===== SYNTHETIC CONTROLS =====")
print(summary.round(6).to_string())

print("CONFIGURATIONS:", len(df))
print("SYNTHETIC_CONTROLS_PASS")
