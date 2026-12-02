import argparse
import copy
import hashlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from roda_vlm.models import RODAHead, FeatureClassifier
from unquantized_roda_head import ContinuousResidualHead

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/qwen25vl3b"
OUTPUT = ROOT / "results/roda_residual_malevis"
PATTERN = re.compile(r"block_(\d+)_(\d+)\.npz$")

def cache_read(role, n_expected):
    candidates = []
    for file in CACHE.glob(f"malevis_{role}_*/contract.json"):
        contract = json.loads(file.read_text())
        if contract.get("role") == role and contract.get("all_images") is True:
            candidates.append((file.parent, contract))
    assert len(candidates) == 1, (role, len(candidates))
    folder, contract = candidates[0]
    assert len(contract["input_paths"]) == n_expected

    items = []
    for path in folder.glob("block_*.npz"):
        m = PATTERN.fullmatch(path.name)
        assert m, path.name
        items.append((int(m[1]), int(m[2]), path))
    items.sort()

    xs = []
    cursor = 0
    for start, end, file in items:
        assert start == cursor
        with np.load(file, allow_pickle=False) as d:
            x = d["features"].copy()
            y = d["labels"]
            paths = d["paths"]
        assert x.shape == (end-start, 2048)
        assert np.isfinite(x).all()
        assert np.array_equal(y, contract["labels"][start:end])
        assert np.array_equal(paths, contract["input_paths"][start:end])
        xs.append(x)
        cursor = end

    assert cursor == n_expected
    assert not list(folder.glob("*.partial"))
    return (
        np.concatenate(xs).astype(np.float32),
        np.asarray(contract["labels"], dtype=np.int64),
        contract
    )

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.001)
    args = ap.parse_args()

    assert len(set(args.seeds)) == len(args.seeds)
    torch.set_num_threads(4)

    x_train, y_train, c_train = cache_read("train", 7372)
    x_val, y_val, c_val = cache_read("val", 1301)

    for field in (
        "manifest_sha256", "model", "revision", "prompt",
        "processor_fast", "dtype", "pooling"
    ):
        assert c_train[field] == c_val[field], field

    assert set(c_train["input_paths"]).isdisjoint(c_val["input_paths"])
    assert set(c_train["input_hashes"]).isdisjoint(c_val["input_hashes"])
    assert set(np.unique(y_train)) == set(range(26))
    assert set(np.unique(y_val)) == set(range(26))

    # Normalisation dérivée de l'entraînement uniquement.
    zn_train = F.normalize(torch.from_numpy(x_train), dim=-1)
    zn_val = F.normalize(torch.from_numpy(x_val), dim=-1)
    mean = zn_train.mean(0)
    std = zn_train.std(0, unbiased=False).clamp_min(1e-6)
    xt = (zn_train - mean) / std
    xv = (zn_val - mean) / std
    yt = torch.from_numpy(y_train)
    yv = torch.from_numpy(y_val)

    assert torch.isfinite(xt).all()
    assert torch.isfinite(xv).all()

    cfg_base = dict(
        classes=26,
        hidden=args.hidden,
        levels=1,
        codes=16,
        temperature=0.1,
        code_temperature=0.1,
        commitment=0.25,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = []

    for k in (2, 4):
        for seed in args.seeds:
            set_seed(seed)
            cfg = dict(cfg_base, prototypes_per_class=k)

            head = ContinuousResidualHead(2048, cfg, kind="roda")
            # Initialiser KMeans avec les seules données train.
            head.initialize(xt, yt, seed)

            model = FeatureClassifier(head, mean, std)
            optimizer = torch.optim.AdamW(
                (p for p in model.parameters() if p.requires_grad),
                lr=args.lr,
                weight_decay=1e-4
            )

            run = OUTPUT / f"residual_k{k}_seed{seed}"
            if run.exists():
                raise RuntimeError(f"RUN_ALREADY_EXISTS: {run}")
            run.mkdir(parents=True, exist_ok=False)
            checkpoint = run / "best.pt"

            best_f1 = -1.0
            best_epoch = -1
            stale = 0
            history = []

            for epoch in range(1, args.epochs + 1):
                model.train()
                generator = torch.Generator().manual_seed(seed * 10000 + epoch)
                indices = torch.randperm(len(yt), generator=generator)
                losses = []

                for ids in indices.split(args.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    out = model(torch.from_numpy(x_train[ids.numpy()]))
                    loss = F.cross_entropy(out["logits"], yt[ids])
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        (p for p in model.parameters() if p.requires_grad),
                        max_norm=5.0
                    )
                    optimizer.step()
                    losses.append(float(loss.detach()))

                model.eval()
                with torch.no_grad():
                    # Evaluer par minibatch pour limiter la mémoire CPU.
                    predictions = []
                    for indices_val in torch.arange(len(yv)).split(512):
                        result = model(
                            torch.from_numpy(x_val[indices_val.numpy()])
                        )
                        predictions.extend(
                            result["logits"].argmax(-1).cpu().tolist()
                        )

                pred = np.asarray(predictions)
                macro = float(f1_score(
                    y_val, pred, labels=list(range(26)),
                    average="macro", zero_division=0
                ))
                accuracy = float(accuracy_score(y_val, pred))
                history.append(dict(
                    epoch=epoch,
                    train_ce=float(np.mean(losses)),
                    macro_f1=macro,
                    accuracy=accuracy
                ))

                if macro > best_f1 + 1e-8:
                    best_f1 = macro
                    best_epoch = epoch
                    stale = 0
                    payload = dict(
                        state_dict=copy.deepcopy(model.state_dict()),
                        head_config=cfg,
                        kind="roda",
                        ablation="continuous_residual",
                        dimension=2048,
                        seed=seed,
                        epoch=epoch,
                        val_macro_f1=macro,
                        normalization="l2_then_train_mean_std",
                        train_contract=c_train,
                        val_contract=c_val,
                    )
                    tmp = run / "best.pt.partial"
                    torch.save(payload, tmp)
                    os.replace(tmp, checkpoint)
                else:
                    stale += 1

                if epoch == 1 or epoch % 5 == 0 or stale >= args.patience:
                    print(
                        f"PROTO K={k} SEED={seed} "
                        f"EPOCH={epoch} MACRO_F1={macro:.4f} "
                        f"BEST={best_f1:.4f}",
                        flush=True
                    )

                if stale >= args.patience:
                    break

            (run / "history.json").write_text(
                json.dumps(history, indent=2) + "\n"
            )
            result = dict(
                method=f"roda_residual_k{k}",
                seed=seed,
                best_epoch=best_epoch,
                val_macro_f1=best_f1,
                train_n=len(y_train),
                val_n=len(y_val),
                parameters=sum(
                    p.numel() for p in model.parameters()
                    if p.requires_grad
                ),
                config=cfg,
            )
            (run / "result.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            summary.append(result)
            print(
                f"RUN_PASS K={k} SEED={seed} "
                f"BEST_MACRO_F1={best_f1:.4f}",
                flush=True
            )

    for k in (2, 4):
        values = [
            r["val_macro_f1"]
            for r in summary if r["method"] == f"roda_rvq_k{k}"
        ]
        print(
            f"SUMMARY K={k} MACRO_F1_MEAN={np.mean(values):.4f} "
            f"STD={np.std(values, ddof=1):.4f}",
            flush=True
        )

    print("RODA_CYBER_RVQ_K24_PASS", flush=True)

if __name__ == "__main__":
    main()
