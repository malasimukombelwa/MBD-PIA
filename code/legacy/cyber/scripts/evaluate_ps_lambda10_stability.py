import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from roda_vlm.models import RODAHead, FeatureClassifier

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/qwen25vl3b"
RESULTS = ROOT / "results"

torch.set_num_threads(4)

# Validation seulement : le test final reste intact.
found = []
for file in CACHE.glob("malevis_val_*/contract.json"):
    contract = json.loads(file.read_text())
    if contract.get("role") == "val" and contract.get("all_images") is True:
        found.append((file.parent, contract))

assert len(found) == 1
folder, contract = found[0]

parts = []
cursor = 0
for path in sorted(folder.glob("block_*.npz")):
    fields = path.stem.split("_")
    assert len(fields) == 3
    start, end = int(fields[1]), int(fields[2])
    assert start == cursor
    with np.load(path, allow_pickle=False) as d:
        z = d["features"].copy()
        assert np.isfinite(z).all()
        assert np.array_equal(d["labels"], contract["labels"][start:end])
        assert np.array_equal(d["paths"], contract["input_paths"][start:end])
    parts.append(z)
    cursor = end

assert cursor == 1301
X = torch.from_numpy(np.concatenate(parts)).float()
Y = np.asarray(contract["labels"], dtype=np.int64)

# Même bruit de validation pour toutes les méthodes et graines.
sigmas = (0.05, 0.10, 0.20)
noise = {}
for sigma in sigmas:
    generator = torch.Generator().manual_seed(
        2026000 + int(round(sigma * 1000))
    )
    noise[sigma] = (
        sigma * torch.randn(X.shape, generator=generator)
    )

def predict_and_affinity(model, standardized):
    predictions = []
    affinities = []
    with torch.inference_mode():
        for batch in standardized.split(256):
            out = model.head(batch)
            predictions.append(out["logits"].argmax(-1).cpu())
            affinities.append(out["affinities"].cpu())

    return (
        torch.cat(predictions).numpy(),
        torch.cat(affinities)
    )

records = []

for method in ("ps_l10",):
    for k in (2, 4):
        for seed in (42, 43, 44):
            run = (
                RESULTS / "roda_ps_lambda10_malevis"
                / f"ps_k{k}_seed{seed}"
            )
            ck = torch.load(
                run / "best.pt",
                map_location="cpu",
                weights_only=True
            )

            assert ck["kind"] == "roda"
            assert ck["seed"] == seed
            assert ck["head_config"]["prototypes_per_class"] == k
            assert ck["val_contract"] == contract
            assert ck["training_objective"] == "roda_ps"
            assert ck["ps_weight"] == 10.0

            model = FeatureClassifier(
                RODAHead(2048, ck["head_config"], kind="roda"),
                ck["state_dict"]["mean"],
                ck["state_dict"]["std"]
            )
            model.load_state_dict(ck["state_dict"], strict=True)
            model.eval()

            # Standardisation identique à celle de l'entraînement.
            standardized = (
                F.normalize(X, dim=-1, eps=1e-12)
                - model.mean
            ) / model.std

            clean_pred, clean_aff = predict_and_affinity(
                model, standardized
            )
            clean_f1 = f1_score(
                Y, clean_pred, average="macro",
                zero_division=0
            )
            assert abs(clean_f1 - ck["val_macro_f1"]) < 1e-6

            for sigma in sigmas:
                pert_pred, pert_aff = predict_and_affinity(
                    model, standardized + noise[sigma]
                )

                pert_f1 = f1_score(
                    Y, pert_pred, average="macro",
                    zero_division=0
                )

                p = clean_aff.clamp_min(1e-8)
                q = pert_aff.clamp_min(1e-8)
                m = (p + q) / 2

                js = (
                    (
                        (p * (p.log() - m.log())).sum(-1)
                        + (q * (q.log() - m.log())).sum(-1)
                    ) / 2
                ).mean().item()

                correct_clean = clean_pred == Y
                lost = np.logical_and(
                    correct_clean, pert_pred != Y
                ).sum()

                record = dict(
                    method=method,
                    k=k,
                    seed=seed,
                    sigma=sigma,
                    clean_f1=clean_f1,
                    perturbed_f1=pert_f1,
                    f1_drop=clean_f1 - pert_f1,
                    affinity_js=js,
                    prediction_flip_rate=float(
                        np.mean(clean_pred != pert_pred)
                    ),
                    lost_correct_rate=float(
                        lost / max(correct_clean.sum(), 1)
                    ),
                )
                records.append(record)

                print(
                    f"{method.upper()} K={k} SEED={seed} "
                    f"SIGMA={sigma:.2f} "
                    f"CLEAN={clean_f1:.4f} "
                    f"PERT={pert_f1:.4f} "
                    f"JS={js:.7f}",
                    flush=True
                )

output = RESULTS / "ps_lambda10_stability_malevis.csv"
temp = output.with_suffix(".csv.partial")

with temp.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

temp.replace(output)

print("\n===== MOYENNES SUR 3 GRAINES =====")
for k in (2, 4):
    for sigma in sigmas:
        for method in ("ps_l10",):
            rows = [
                r for r in records
                if r["method"] == method
                and r["k"] == k
                and r["sigma"] == sigma
            ]
            print(
                f"K={k} SIGMA={sigma:.2f} "
                f"METHOD={method} "
                f"PERT_F1={np.mean([r['perturbed_f1'] for r in rows]):.4f} "
                f"JS={np.mean([r['affinity_js'] for r in rows]):.7f} "
                f"FLIP={np.mean([r['prediction_flip_rate'] for r in rows]):.4f}",
                flush=True
            )

assert len(records) == 18
print("\nRODA_CYBER_PS_LAMBDA10_STABILITY_PASS")
print("OUTPUT:", output)
