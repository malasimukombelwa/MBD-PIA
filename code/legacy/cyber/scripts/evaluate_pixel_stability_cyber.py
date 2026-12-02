import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
from roda_vlm.models import RODAHead, FeatureClassifier

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/qwen25vl3b"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "pixel_stability_malevis_gauss4.csv"

torch.set_num_threads(4)
PATTERN = re.compile(r"block_(\d+)_(\d+)\.npz$")

def find_cache(pattern, role):
    matches = []
    for file in CACHE.glob(pattern + "/contract.json"):
        contract = json.loads(file.read_text())
        if contract.get("role") == role:
            matches.append((file.parent, contract))
    assert len(matches) == 1, (pattern, len(matches))
    return matches[0]

def load_cache(folder, contract):
    paths = contract["input_paths"]
    labels = contract["labels"]
    hashes = contract["input_hashes"]

    expected = len(paths)
    assert len(labels) == len(hashes) == expected
    assert len(set(paths)) == expected

    blocks = []
    for file in folder.glob("block_*.npz"):
        match = PATTERN.fullmatch(file.name)
        assert match, file.name
        blocks.append((int(match[1]), int(match[2]), file))
    blocks.sort()

    arrays = []
    cursor = 0

    for start, end, file in blocks:
        assert start == cursor, f"Gap at {file}"
        with np.load(file, allow_pickle=False) as d:
            z = d["features"].copy()
            assert z.shape == (end-start, 2048)
            assert np.isfinite(z).all()
            assert np.array_equal(d["labels"], labels[start:end])
            assert np.array_equal(d["paths"], paths[start:end])
        arrays.append(z)
        cursor = end

    assert cursor == expected
    return np.concatenate(arrays), paths, labels, hashes

clean_folder = CACHE / "malevis_val_b213dcc1ea1987e3b00b"
assert clean_folder.is_dir(), "CLEAN_CACHE_MISSING"
cc = json.loads((clean_folder / "contract.json").read_text())
assert cc["role"] == "val"
assert cc.get("all_images") is True
assert len(cc["input_paths"]) == 1301

pixel_folder = CACHE / "malevis_val_pixelgauss_a277be322bcd8fb7e066"
assert pixel_folder.is_dir(), "PIXEL_CACHE_MISSING"
pc = json.loads((pixel_folder / "contract.json").read_text())
assert pc["role"] == "val"
assert pc["transformation"] == "independent_gaussian_rgb_pixel_noise"
assert pc["sigma_pixel_255"] == 4.0
assert pc["transform_seed"] == 2026
assert len(pc["input_paths"]) == 260

for key in (
    "model", "revision", "prompt", "pooling",
    "dtype", "processor_fast", "manifest_sha256"
):
    assert cc[key] == pc[key], key

Xc, cp, cy, ch = load_cache(clean_folder, cc)
Xp, pp, py, ph = load_cache(pixel_folder, pc)

index = {p: i for i, p in enumerate(cp)}
assert all(p in index for p in pp)

indices = np.array([index[p] for p in pp])
Xc = Xc[indices]

assert np.array_equal(np.asarray(cy)[indices], py)
assert np.array_equal(np.asarray(ch)[indices], ph)
assert len(set(py)) == 26
assert all(np.sum(np.asarray(py) == c) == 10 for c in range(26))

cosine = F.cosine_similarity(
    torch.from_numpy(Xc),
    torch.from_numpy(Xp),
    dim=-1
).numpy()

print("===== FEATURE ALIGNMENT =====", flush=True)
print("PAIRS:", len(pp), flush=True)
print("COSINE_MEAN:", float(cosine.mean()), flush=True)
print("COSINE_MIN:", float(cosine.min()), flush=True)
print(
    "CHANGED_FEATURES:",
    int(np.sum(np.max(np.abs(Xc-Xp), axis=1) > 1e-6)),
    flush=True
)
print("PIXEL_FEATURE_ALIGNMENT_PASS", flush=True)

def load_model(method, k, seed):
    if method == "proto":
        folder = RESULTS / "roda_proto_malevis" / f"proto_k{k}_seed{seed}"
        kind = "proto"
    elif method == "rvq":
        folder = RESULTS / "roda_rvq_malevis" / f"rvq_k{k}_seed{seed}"
        kind = "roda"
    elif method in ("pair", "ps"):
        folder = RESULTS / f"roda_{method}_malevis" / f"{method}_k{k}_seed{seed}"
        kind = "roda"
    elif method == "ps10":
        folder = RESULTS / "roda_ps_lambda10_malevis" / f"ps_k{k}_seed{seed}"
        kind = "roda"
    else:
        raise ValueError(method)

    ck = torch.load(
        folder / "best.pt",
        map_location="cpu",
        weights_only=True
    )
    assert ck["kind"] == kind
    assert ck["seed"] == seed
    assert ck["head_config"]["prototypes_per_class"] == k
    assert ck["train_contract"]["manifest_sha256"] == pc["manifest_sha256"]
    assert ck["train_contract"]["revision"] == pc["revision"]
    assert ck["train_contract"]["prompt"] == pc["prompt"]

    model = FeatureClassifier(
        RODAHead(2048, ck["head_config"], kind=kind),
        ck["state_dict"]["mean"],
        ck["state_dict"]["std"]
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model

def inference(model, data):
    preds, affinities = [], []

    with torch.inference_mode():
        for chunk in torch.from_numpy(data).float().split(128):
            out = model(chunk)
            preds.append(out["logits"].argmax(-1))
            affinities.append(out["affinities"])

    return (
        torch.cat(preds).numpy(),
        torch.cat(affinities)
    )

records = []
y = np.asarray(py, dtype=np.int64)

for method in ("proto", "rvq", "pair", "ps", "ps10"):
    for k in (2, 4):
        for seed in (42, 43, 44):
            model = load_model(method, k, seed)

            pred_c, affinity_c = inference(model, Xc)
            pred_p, affinity_p = inference(model, Xp)

            clean_f1 = f1_score(
                y, pred_c, labels=list(range(26)),
                average="macro", zero_division=0
            )
            pixel_f1 = f1_score(
                y, pred_p, labels=list(range(26)),
                average="macro", zero_division=0
            )

            p = affinity_c.clamp_min(1e-8)
            q = affinity_p.clamp_min(1e-8)
            m = (p + q) / 2

            js = (
                (p * (p.log() - m.log())).sum(-1)
                + (q * (q.log() - m.log())).sum(-1)
            ).mean().item() / 2

            correct = pred_c == y
            lost = np.logical_and(correct, pred_p != y)

            record = dict(
                method=method,
                k=k,
                seed=seed,
                clean_macro_f1=float(clean_f1),
                pixel_macro_f1=float(pixel_f1),
                delta_macro_f1=float(pixel_f1-clean_f1),
                clean_accuracy=float(accuracy_score(y, pred_c)),
                pixel_accuracy=float(accuracy_score(y, pred_p)),
                prediction_flip_rate=float(np.mean(pred_c != pred_p)),
                lost_correct_rate=float(
                    lost.sum() / max(correct.sum(), 1)
                ),
                affinity_js=float(js),
                mean_feature_cosine=float(cosine.mean()),
                n=260,
                transform="pixel_gaussian_sigma4_255",
            )
            records.append(record)

            print(
                f"MODEL={method} K={k} SEED={seed} "
                f"CLEAN={clean_f1:.4f} PIXEL={pixel_f1:.4f} "
                f"FLIP={record['prediction_flip_rate']:.4f} "
                f"JS={js:.7f}",
                flush=True
            )

assert len(records) == 30

if OUTPUT.exists():
    raise RuntimeError(f"RESULT_ALREADY_EXISTS: {OUTPUT}")

temp = OUTPUT.with_suffix(".csv.partial")
with temp.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
temp.replace(OUTPUT)

print("\n===== SUMMARY =====")
for method in ("proto", "rvq", "pair", "ps", "ps10"):
    for k in (2, 4):
        r = [v for v in records if v["method"] == method and v["k"] == k]
        print(
            f"METHOD={method} K={k} "
            f"CLEAN_F1={np.mean([v['clean_macro_f1'] for v in r]):.4f} "
            f"PIXEL_F1={np.mean([v['pixel_macro_f1'] for v in r]):.4f} "
            f"JS={np.mean([v['affinity_js'] for v in r]):.7f} "
            f"FLIP={np.mean([v['prediction_flip_rate'] for v in r]):.4f}",
            flush=True
        )

print("RODA_CYBER_PIXEL_STABILITY_EVALUATION_PASS")
print("OUTPUT:", OUTPUT)
