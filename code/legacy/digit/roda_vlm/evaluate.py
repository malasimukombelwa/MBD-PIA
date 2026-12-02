"""Fixed paired targets. Attack records are one atomic file per image/head/budget suite."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from .attacks import PixelClassifier, evaluate_image, preflight
from .bpda import CalibratedBPDA
from .cache import read_cache
from .data import Images, stratified_indices
from .io import digest, exclusive, file_hash, write_json
from .train import load_classifier
from .vlm import Extractor, require_features


def clean_test(root, cache_dir, checkpoint):
    z, zp, rows, contract = read_cache(cache_dir)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ck["cache_contract"] == contract
    target = ck["target"]
    mask = (rows.domain == target) & (rows.role == "target_test")
    model = load_classifier(ck, "cpu")
    output = []
    for condition, features in [("clean", z[mask]), ("corrupted", zp[mask])]:
        with torch.no_grad():
            preds = torch.cat([model(torch.tensor(b))["logits"].argmax(1) for b in np.array_split(features, max(1, int(np.ceil(len(features) / 512))))]).numpy()
        output.append(dict(model=ck["model"], target=target, seed=ck["seed"], method=ck["method"], condition=condition,
            n=len(preds), accuracy=float(accuracy_score(rows.loc[mask, "label"], preds)),
            macro_f1=float(f1_score(rows.loc[mask, "label"], preds, labels=list(range(10)), average="macro", zero_division=0))))
    folder = Path(checkpoint).parent
    write_json(folder / "clean_results.json", output)
    print(pd.DataFrame(output).to_string(index=False), flush=True)
    return output


def attack_test(root, data_dir, cache_dir, checkpoint, cfg):
    z, _, rows, cc = read_cache(cache_dir)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ck["cache_contract"] == cc and ck["target_test_used"] is False
    selected = rows[(rows.domain == ck["target"]) & (rows.role == "target_test")].copy()
    subset = stratified_indices(selected.label.to_numpy(), cfg["attack"]["cap"], cfg["attack"]["selection_seed"])
    selected = selected.iloc[subset].copy()
    positions = selected.index.to_numpy()
    selected = selected.reset_index(drop=True)
    identity = dict(checkpoint_sha256=file_hash(checkpoint), attack=cfg["attack"], cache=digest(cc),
                    rows=selected.to_dict("records"), code_version=2)
    out = Path(checkpoint).parent / "attacks" / digest(identity)[:20]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "contract.json", identity)
    write_json(out / "selection.json", selected.to_dict("records"))
    with exclusive(out / ".lock"):
        pending = [i for i in range(len(selected)) if not (out / f"image_{i:06d}.json").exists()]
        committed = [i for i in range(len(selected)) if i not in pending]
        if committed: validate_records(out, ck, selected, cfg["attack"], committed)
        if not pending:
            validate_records(out, ck, selected, cfg["attack"])
            print("completed attacks reused; no VLM loaded", out, flush=True)
            return out
        e = Extractor(root, ck["model"], cfg)
        try:
            # Preserve original cache provenance while allowing
            # separately versioned classifier/training/evaluation code.
            from copy import deepcopy

            expected = deepcopy(cc["engine"])
            actual = deepcopy(e.contract)
            allowed = ("models.py", "train.py", "evaluate.py")
            differences = {}

            for name in allowed:
                old_hash = expected["runtime"]["implementation"][name]
                new_hash = actual["runtime"]["implementation"][name]
                if old_hash != new_hash:
                    differences[name] = {
                        "cache": old_hash,
                        "current": new_hash,
                    }

            for contract in (expected, actual):
                for name in allowed:
                    contract["runtime"]["implementation"].pop(name)

            if expected != actual:
                raise RuntimeError(
                    "Attack extraction contract mismatch beyond "
                    "the two permitted implementation hashes"
                )

            write_json(
                out / "cache_compatibility.json",
                {
                    "policy": "strict_extraction_contract_v1",
                    "original_cache_contract_preserved": True,
                    "allowed_hash_differences": differences,
                    "feature_and_clean_decision_parity_required": True,
                },
            )
            print(
                "ATTACK_EXTRACTION_CONTRACT_COMPATIBLE",
                flush=True,
            )
            model = load_classifier(ck, e.device)
            model.requires_grad_(False)
            adapter = CalibratedBPDA(e)
            pixel = PixelClassifier(adapter, model)
            ds = Images(data_dir, selected)
            probes = sorted(set([0, len(selected) - 1]))
            for i in probes:
                x, y = ds[i]
                current = e.encode(x)
                require_features(z[positions[i]], current)
                with torch.no_grad():
                    cached = model(torch.tensor(z[positions[i]:positions[i] + 1], device=e.device))["logits"].argmax(1)
                    direct = pixel(x.to(e.device))["logits"].argmax(1)
                if int(cached) != int(direct): raise RuntimeError("Clean decision parity failed; cache not reproducible")
            write_json(out / "preflight.json", preflight(pixel, ds, probes))
            bpda_path = out / "bpda.json"
            signature = dict(signature=adapter.signature, version=adapter.version, engine=e.contract)
            if bpda_path.exists() and json.loads(bpda_path.read_text()) != signature:
                raise RuntimeError("BPDA signature changed; cannot resume mixed attacks")
            write_json(bpda_path, signature)
            start = time.time()
            for done, i in enumerate(pending, 1):
                x, y = ds[i]
                task_seed = int(digest(dict(seed=cfg["attack"]["seed"], row=selected.iloc[i].to_dict(), head_seed=ck["seed"]))[:15], 16)
                records = evaluate_image(pixel, x, y, cfg["attack"], task_seed)
                for r in records:
                    r.update(model=ck["model"], target=ck["target"], seed=ck["seed"], method=ck["method"], index=int(selected.iloc[i]["index"]))
                write_json(out / f"image_{i:06d}.json", records)
                if done == 1 or done % 10 == 0 or done == len(pending):
                    seconds = (time.time() - start) / done
                    print(ck["model"], ck["target"], ck["method"], done, "/", len(pending), "new tasks", round(seconds, 2), "s/task", "remaining hours", round((len(pending) - done) * seconds / 3600, 2), flush=True)
            validate_records(out, ck, selected, cfg["attack"])
            write_json(out / "complete.json", dict(n=len(selected), seconds=time.time() - start))
            return out
        finally: e.close()


def validate_records(out, ck, rows, cfg, indices=None):
    expected = {(a, e) for a in ["FGSM_BPDA", f"PGD{cfg['steps']}_BPDA", "random", "union"] for e in cfg["eps"]}
    for i, row in rows.iterrows():
        if indices is not None and i not in indices: continue
        records = json.loads((out / f"image_{i:06d}.json").read_text())
        assert len(records) == len(expected) and {(r["attack"], r["eps"]) for r in records} == expected
        for r in records:
            assert r["index"] == int(row["index"]) and r["label"] == int(row.label)
            assert all(r[k] == ck[k] for k in ["model", "target", "seed", "method"])
            assert np.isfinite(r["ce"]) and 0 <= r["linf"] <= r["eps"] / 255 + 2e-7
        for eps in cfg["eps"]:
            group = [r for r in records if r["eps"] == eps]
            u = next(r for r in group if r["attack"] == "union")
            assert int(u["prediction"] == u["label"]) <= min(int(r["prediction"] == r["label"]) for r in group)
    return True
