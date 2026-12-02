import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from extract_cyber_components import (
    load_checkpoint,
    resolve_validation_cache,
    read_blocks,
    extract
)

torch.set_num_threads(2)

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

manifest = pd.read_csv(
    root / "manifests/cyber_checkpoint_manifest.csv"
)

selected = manifest[
    (manifest.seed == 42)
    & (
        (
            (manifest.encoder == "internvl3_2b")
            & (manifest.dataset == "malevis")
            & (manifest.method == "roda_residual_k4")
        )
        |
        (
            (manifest.encoder == "internvl3_2b")
            & (manifest.dataset == "malimg")
            & (manifest.method == "roda_proto_k1")
        )
        |
        (
            (manifest.encoder == "qwen25vl3b")
            & (manifest.dataset == "malimg")
            & (manifest.method == "roda_rvq_k2")
        )
    )
]

assert len(selected) == 3

records = []

for row in selected.itertuples():

    model, ck, architecture = load_checkpoint(
        Path(row.checkpoint_path)
    )

    cache = resolve_validation_cache(ck)
    z, y, paths, contract = read_blocks(cache)

    arrays, error, mismatches = extract(
        model, z, 256
    )

    s = arrays["semantic"].astype(np.float64)
    q = arrays["complementary"].astype(np.float64)

    reference = s.argmax(1)
    n = len(s)
    idx = np.arange(n)

    margins = s[idx, reference, None] - s
    advantages = q - q[idx, reference, None]

    valid = advantages > 0
    valid[idx, reference] = False

    ratios = np.full_like(s, np.inf)

    np.divide(
        margins, advantages,
        out=ratios,
        where=valid
    )

    critical = ratios.min(1)

    margins[idx, reference] = np.inf
    margin = margins.min(1)

    classifier = model.head.residual_classifier

    assert classifier.bias is None

    original_weight = (
        classifier.weight.detach().clone()
    )

    try:

        for beta in [0, .25, .5, 1, 2, 4, 8]:

            with torch.no_grad():

                classifier.weight.copy_(
                    original_weight * beta
                )

                parts = []

                for start in range(0, n, 256):

                    x = torch.as_tensor(
                        z[start:start+256],
                        dtype=torch.float32
                    )

                    parts.append(
                        model(x)["logits"]
                        .cpu().numpy()
                    )

            direct = np.concatenate(parts)
            expected = s + beta*q

            np.testing.assert_allclose(
                direct,
                expected,
                atol=1e-4,
                rtol=1e-4
            )

            actual_pred = direct.argmax(1)
            changed = actual_pred != reference

            # Exclude numerically ambiguous decisions.
            ordered = np.sort(expected, axis=1)
            gap = ordered[:, -1] - ordered[:, -2]

            eligible = (
                (margin > 1e-5)
                & (gap > 1e-5)
                & ~np.isclose(critical, beta)
            )

            mismatch = int((
                (beta > critical)[eligible]
                != changed[eligible]
            ).sum())

            assert mismatch == 0

            records.append({
                "encoder": row.encoder,
                "dataset": row.dataset,
                "method": row.method,
                "beta": beta,
                "n": n,
                "eligible": int(eligible.sum()),
                "excluded": int((~eligible).sum()),
                "direct_flips": int(changed.sum()),
                "threshold_mismatches": mismatch,
                "max_logit_error": float(
                    np.abs(direct-expected).max()
                )
            })

    finally:

        with torch.no_grad():
            classifier.weight.copy_(original_weight)

df = pd.DataFrame(records)

output = root / "diagnostics/direct_interventions"
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "verification.csv",
    index=False
)

print(df.to_string(index=False))

print("\nTOTAL CONFIGURATIONS:", len(df))
print("TOTAL VERIFIED:", df.eligible.sum())
print("TOTAL EXCLUDED:", df.excluded.sum())
print("TOTAL MISMATCHES:", df.threshold_mismatches.sum())

print("\nDIRECT_INTERVENTIONS_PASS")
