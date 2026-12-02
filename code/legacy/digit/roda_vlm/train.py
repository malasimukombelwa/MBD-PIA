"""Paired, source-only fitting. Online robust methods attack the current pixel classifier."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .attacks import PixelClassifier, preflight, train_attack
from .bpda import CalibratedBPDA
from .cache import read_cache
from .data import Images, stratified_indices
from .io import digest, exclusive, runtime, save_pt, seed_all, write_json
from .models import FeatureClassifier, KINDS, METHODS, ONLINE, RODAHead, objective
from .vlm import Extractor, require_features



def select_source_positions(rows, cap, seed):
    """Unique deterministic source subset, relative to rows."""
    if cap is None:
        return np.arange(len(rows), dtype=np.int64)

    cap = int(cap)
    if cap < 10:
        raise ValueError("source_cap must be >= 10")

    domains = rows.domain.astype(str).to_numpy()
    labels = rows.label.to_numpy()
    selected = []

    for domain_number, domain in enumerate(sorted(set(domains))):
        positions = np.flatnonzero(domains == domain)
        domain_labels = labels[positions]

        if set(domain_labels.tolist()) != set(range(10)):
            raise ValueError(
                f"Missing source classes in {domain}"
            )

        budget = min(cap, len(positions))

        local = stratified_indices(
            domain_labels,
            budget,
            seed + domain_number,
        )

        chosen = positions[local]

        if len(chosen) != budget:
            raise RuntimeError("Source quota mismatch")

        selected.extend(chosen.tolist())

    result = np.asarray(sorted(selected), dtype=np.int64)

    if len(np.unique(result)) != len(result):
        raise RuntimeError("Duplicate source indices")

    return result


def balanced_batches(rows, batch_size, seed, source_cap=None, subset_seed=None):
    # Balanced sampling over source domains/classes.
    # Returned indices always refer to the original rows/features.
    if source_cap is None:
        selected = np.arange(len(rows), dtype=np.int64)
    else:
        cap = int(source_cap)
        if cap < 10:
            raise ValueError("source_cap must be >= 10")

        rng = np.random.default_rng(
            seed if subset_seed is None else subset_seed
        )
        selected_parts = []

        domains = rows.domain.astype(str).to_numpy()
        labels = rows.label.to_numpy()

        for domain in sorted(set(domains)):
            domain_idx = np.flatnonzero(domains == domain)
            classes = sorted(set(labels[domain_idx]))

            if len(classes) != 10:
                raise ValueError(
                    f"Expected 10 classes in {domain}, found {classes}"
                )

            chosen = []
            quota, remainder = divmod(
                min(cap, len(domain_idx)), len(classes)
            )

            for j, cls in enumerate(classes):
                candidates = domain_idx[
                    labels[domain_idx] == cls
                ]
                n = min(
                    len(candidates),
                    quota + (1 if j < remainder else 0)
                )
                chosen.extend(
                    rng.choice(
                        candidates, size=n, replace=False
                    ).tolist()
                )

            remaining = min(cap, len(domain_idx)) - len(chosen)

            if remaining > 0:
                pool = np.setdiff1d(
                    domain_idx,
                    np.asarray(chosen, dtype=np.int64),
                    assume_unique=True
                )
                chosen.extend(
                    rng.choice(
                        pool, size=remaining, replace=False
                    ).tolist()
                )

            selected_parts.extend(chosen)

        selected = np.asarray(selected_parts, dtype=np.int64)

    subset = rows.iloc[selected]
    cells = (
        subset.domain.astype(str)
        + ":"
        + subset.label.astype(str)
    )
    weights = torch.tensor(
        (1 / cells.map(cells.value_counts())).to_numpy(),
        dtype=torch.double
    )

    gen = torch.Generator().manual_seed(seed)
    local_order = torch.multinomial(
        weights, len(selected), replacement=True, generator=gen
    )

    original_indices = torch.as_tensor(
        selected, dtype=torch.long
    )[local_order]

    return list(original_indices.split(batch_size))


@torch.no_grad()
def source_score(model, features, labels, domains):
    pred = torch.cat([model(b)["logits"].argmax(1).cpu() for b in features.split(512)]).numpy()
    scores = {d: float(f1_score(labels[domains == d], pred[domains == d], labels=list(range(10)), average="macro", zero_division=0)) for d in sorted(set(domains))}
    return float(np.mean(list(scores.values()))), scores


def load_classifier(checkpoint, device):
    head = RODAHead(checkpoint["dimension"], checkpoint["head_config"], checkpoint["kind"])
    m = FeatureClassifier(head, checkpoint["mean"], checkpoint["std"]).to(device)
    m.load_state_dict(checkpoint["state_dict"])
    return m.eval()



def capture_rng_state():
    import random
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
    }


def restore_rng_state(state):
    import random
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    cpu_state = state["torch_cpu"].detach().to(
        device="cpu", dtype=torch.uint8
    )
    torch.set_rng_state(cpu_state)

    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG restoration requires CUDA")

        cuda_states = [
            item.detach().to(device="cpu", dtype=torch.uint8)
            for item in state["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def study_identity(config, cache_contract):
    return digest(dict(version=4, config=config, cache=cache_contract))[:20]


def fit(root, data_dir, cache_dir, cfg, key, target, seed, method):
    if method not in METHODS: raise ValueError(method)
    z, zp, rows, cc = read_cache(cache_dir)
    assert cc["data_id"] == data_dir.name
    train_mask = (rows.role == "source_train") & (rows.domain != target)
    val_mask = (rows.role == "source_val") & (rows.domain != target)
    assert target not in set(rows.loc[train_mask | val_mask, "domain"])
    assert set(rows.loc[train_mask, "label"]) == set(range(10))
    train_positions = np.flatnonzero(train_mask.to_numpy())
    tr_full = rows.iloc[train_positions].reset_index(drop=True)
    cap = cfg["data"].get("source_cap") if method in ONLINE else None
    source_local = select_source_positions(tr_full, cap, seed)
    train_positions = train_positions[source_local]
    tr = tr_full.iloc[source_local].reset_index(drop=True)
    va = rows.loc[val_mask].reset_index(drop=True)
    assert len(tr) == len(train_positions)
    assert target not in set(tr.domain)
    assert set(tr.label) == set(range(10))
    normalized = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    mean, std = normalized[train_positions].mean(0), normalized[train_positions].std(0).clip(1e-4)
    study = study_identity(cfg, cc)
    folder = root / "runs" / study / key / target / str(seed) / method
    write_json(root / "runs" / study / "config.json", cfg)
    with exclusive(folder / ".lock"):
        final = folder / "best.pt"
        if (folder / "complete.json").exists():
            assert final.exists()
            print("reused head", key, target, seed, method, flush=True)
            return final
        device = torch.device("cuda:0" if method in ONLINE else "cpu")
        seed_all(seed)
        head = RODAHead(z.shape[1], cfg["head"], KINDS.get(method, "roda"))
        xt_standard = torch.tensor((normalized[train_positions] - mean) / std)
        ytr = torch.tensor(tr.label.to_numpy(), dtype=torch.long)
        head.initialize(xt_standard, ytr, seed)
        model = FeatureClassifier(head, mean, std).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
        clean_features = torch.tensor(z[train_positions], device=device)
        paired_features = torch.tensor(zp[train_positions], device=device)
        val_features = torch.tensor(z[val_mask], device=device)
        ytr = ytr.to(device)
        domain_map = {d: i for i, d in enumerate(sorted(set(tr.domain)))}
        domains = torch.tensor(tr.domain.map(domain_map).to_numpy(), device=device)
        best, stale, history = -1., 0, []
        start_epoch, start_batch, global_step = 0, 0, 0
        resume_rng = None
        last = folder / "last.pt"
        if last.exists():
            ck = torch.load(last, map_location=device, weights_only=False)
            assert ck["study"] == study
            model.load_state_dict(ck["state_dict"])
            optimizer.load_state_dict(ck["optimizer"])
            best, stale, history = ck["best"], ck["stale"], ck["history"]
            start_epoch, start_batch, global_step = ck["epoch"], ck["next_batch"], ck["global_step"]
            if "rng_state" not in ck:
                raise RuntimeError("Checkpoint lacks RNG state: exact resume unsupported")
            resume_rng = ck["rng_state"]
        provenance = dict(study=study, model=key, target=target, seed=seed, method=method,
            cache_path=str(cache_dir), cache_contract=cc, source_domains=sorted(set(tr.domain)), target_test_used=False,
            kind=KINDS.get(method, "roda"), dimension=z.shape[1], head_config=cfg["head"], mean=mean, std=std,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), runtime=runtime())
        e = None
        try:
            if method in ONLINE:
                e = Extractor(root, key, cfg)
                # Controlled compatibility check: preserve the original
                # cache contract; only separately versioned training/head
                # implementation hashes may differ.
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
                        "Feature extraction contract differs beyond "
                        "the two explicitly allowed implementation hashes"
                    )

                audit = {
                    "policy": "strict_extraction_contract_v1",
                    "allowed_hash_differences": differences,
                    "original_cache_contract_preserved": True,
                    "current_runtime": runtime(),
                    "feature_parity_required": True,
                }
                (folder / "cache_compatibility.json").write_text(
                    json.dumps(audit, indent=2, default=str)
                )
                print("EXTRACTION_CONTRACT_COMPATIBLE", flush=True)
                print("CODE_HASH_DIFFERENCES", differences, flush=True)
                ds = Images(data_dir, tr)
                parity_positions = sorted(set([
                    0,
                    len(tr) // 4,
                    len(tr) // 2,
                    (3 * len(tr)) // 4,
                    len(tr) - 1,
                ]))
                for i in parity_positions:
                    require_features(
                        z[train_positions[i]],
                        e.encode(ds[i][0])
                    )
                print(
                    "TRAIN_FEATURE_PARITY_PASS",
                    len(parity_positions),
                    flush=True
                )
                adapter = CalibratedBPDA(e)
                pixel = PixelClassifier(adapter, model)
                write_json(folder / "preflight.json", preflight(pixel, ds, [0, 1]))
            if resume_rng is not None:
                restore_rng_state(resume_rng)
                print("EXACT_RNG_RESTORED", flush=True)
            batch_size = cfg["train"]["online_batch_size"] if method in ONLINE else cfg["train"]["batch_size"]
            final_epoch = start_epoch if stale >= cfg["train"]["patience"] else cfg["train"]["epochs"]
            for epoch in range(start_epoch, final_epoch):
                batches = balanced_batches(
                    tr,
                    batch_size,
                    seed + epoch,
                    source_cap=None,
                    subset_seed=seed,
                )
                model.train()
                for b, indices in enumerate(batches):
                    if epoch == start_epoch and b < start_batch: continue
                    indices = indices.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    out = None if method in ONLINE else model(clean_features[indices])
                    paired = None
                    if method in ONLINE:
                        # Microbatch one image through VLM; accumulate outer head gradients.
                        loss_sum = 0.
                        for idx in indices.tolist():
                            x, y = ds[idx]
                            x = x.to(device)
                            adv_seed = int(digest(dict(seed=seed, epoch=epoch, batch=b, idx=idx))[:15], 16)
                            adv = train_attack(pixel, x, y, cfg["attack"], adv_seed, trades=method == "trades")
                            # VLM weights fixed, outer update only needs detached clean/adv features.
                            with torch.no_grad():
                                zclean = adapter.encode(x, False)
                                zadv = adapter.encode(adv, False)
                            c, a = model(zclean), model(zadv)
                            loss = objective(method, c, a, torch.tensor([y], device=device), domains[idx:idx + 1], cfg["loss"]) / len(indices)
                            loss.backward()
                            loss_sum += float(loss.detach())
                        loss_value = loss_sum
                    else:
                        if method in ["roda_pair", "roda_ps", "roda_code", "roda_code_div", "roda_classdiv", "roda_classmi"]: paired = model(paired_features[indices])
                        loss = objective(method, out, paired, ytr[indices], domains[indices], cfg["loss"])
                        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
                        loss.backward()
                        loss_value = float(loss.detach())
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"], error_if_nonfinite=True)
                    optimizer.step()
                    global_step += 1
                    if global_step % cfg["train"]["save_every_steps"] == 0:
                        save_pt(last, dict(study=study, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                            epoch=epoch, next_batch=b + 1, global_step=global_step, best=best, stale=stale, history=history, rng_state=capture_rng_state()))
                        print(key, target, seed, method, "epoch", epoch + 1, "batch", b + 1, "/", len(batches), "loss", round(loss_value, 4), flush=True)
                model.eval()
                score, per_domain = source_score(model, val_features, va.label.to_numpy(), va.domain.to_numpy())
                history.append(dict(epoch=epoch + 1, source_val_macro_f1=score, per_domain=per_domain))
                if score > best + 1e-6:
                    best, stale = score, 0
                    best_record = {**provenance, "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "best_epoch": epoch + 1, "source_val_macro_f1": best}
                    save_pt(final, best_record)
                else: stale += 1
                save_pt(last, dict(study=study, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                    epoch=epoch + 1, next_batch=0, global_step=global_step, best=best, stale=stale, history=history, rng_state=capture_rng_state()))
                print(key, target, seed, method, "source val", round(score, 4), flush=True)
                if stale >= cfg["train"]["patience"]: break
            write_json(folder / "history.json", history)
            write_json(folder / "complete.json", dict(study=study, best=best, epochs=len(history)))
            return final
        finally:
            if e is not None: e.close()
