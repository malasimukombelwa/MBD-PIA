#!/usr/bin/env python3

import os
import json
import hashlib
import argparse
import copy
import random

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

from analyze_components import (
    critical_thresholds,
    macro_f1
)

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

MANIFEST = (
    ROOT / "manifests/independent_architecture_tasks.csv"
)

CORRUPTION_MANIFEST = (
    ROOT / "manifests/cyber_corruption_tasks.csv"
)

OUT = ROOT / "reports/independent_architectures"

BETAS = [0, .25, .5, 1, 2, 4, 8]

EPOCHS = 100
PATIENCE = 15
BATCH_SIZE = 256

LR = 1e-3
WEIGHT_DECAY = 1e-4

HIDDEN = 256

ST_CENTERS = 2
ST_GAMMA = .1
ST_SCALE = 20.
ST_MARGIN = .01
ST_REG = .2


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_cache(folder, expected_hash):

    folder = Path(folder)

    path = folder / "contract.json"

    assert sha256(path) == expected_hash

    contract = json.loads(
        path.read_text()
    )

    labels = np.asarray(
        contract["labels"],
        dtype=np.int64
    )

    paths = np.asarray(
        contract["input_paths"],
        dtype=str
    )

    blocks = []

    for f in folder.glob("block_*.npz"):

        a, b = map(
            int,
            f.stem.split("_")[-2:]
        )

        blocks.append((a, b, f))

    blocks.sort()

    assert blocks

    cursor = 0
    features = []

    for a, b, f in blocks:

        assert a == cursor

        with np.load(
            f, allow_pickle=False
        ) as d:

            x = d["features"].astype(
                np.float32
            )

            y = d["labels"].reshape(-1)

            p = d["paths"].astype(
                str
            ).reshape(-1)

            assert len(x) == b-a

            np.testing.assert_array_equal(
                y, labels[a:b]
            )

            np.testing.assert_array_equal(
                p, paths[a:b]
            )

            assert np.isfinite(x).all()

            features.append(x)

        cursor = b

    assert cursor == len(labels)
    assert len(set(paths)) == len(paths)

    return (
        torch.from_numpy(
            np.concatenate(features)
        ),
        labels,
        paths,
        contract
    )


class Transform:

    def fit(self, x):

        z = F.normalize(x.float(), dim=1)

        self.mean = z.mean(0)

        self.std = z.std(
            0, unbiased=False
        ).clamp_min(1e-6)

        return self

    def __call__(self, x):

        return (
            F.normalize(x.float(), dim=1)
            - self.mean
        ) / self.std


class NearestPrototype(nn.Module):

    def __init__(self, x, y, classes):

        super().__init__()

        z = F.normalize(x, dim=1)

        centers = torch.stack([
            z[y == c].mean(0)
            for c in range(classes)
        ])

        self.register_buffer(
            "centers",
            F.normalize(centers, dim=1)
        )

    def forward(self, x):

        return (
            F.normalize(x, dim=1)
            @ self.centers.T
        )


class SoftTriple(nn.Module):

    def __init__(self, dim, classes):

        super().__init__()

        self.projector = nn.Sequential(
            nn.Linear(dim, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN)
        )

        self.centers = nn.Parameter(
            torch.randn(
                classes,
                ST_CENTERS,
                HIDDEN
            ) * .02
        )

    def forward(self, x):

        z = F.normalize(
            self.projector(x),
            dim=1
        )

        w = F.normalize(
            self.centers,
            dim=-1
        )

        similarities = torch.einsum(
            "bd,ckd->bck", z, w
        )

        weights = (
            similarities / ST_GAMMA
        ).softmax(-1)

        scores = (
            weights * similarities
        ).sum(-1)

        return ST_SCALE * scores

    def loss(self, x, y):

        logits = self(x)

        margin = torch.zeros_like(logits)

        margin[
            torch.arange(len(y)), y
        ] = ST_SCALE * ST_MARGIN

        ce = F.cross_entropy(
            logits-margin, y
        )

        # Within-class center regularizer.

        w = F.normalize(
            self.centers, dim=-1
        )

        similarity = torch.einsum(
            "ckd,cld->ckl", w, w
        )

        i, j = torch.triu_indices(
            ST_CENTERS,
            ST_CENTERS,
            offset=1
        )

        reg = torch.sqrt(
            (
                2-2*similarity[:, i, j]
            ).clamp_min(1e-6)
        ).mean()

        return ce + ST_REG * reg


class AdditiveModel(nn.Module):

    def __init__(self, dim, classes):

        super().__init__()

        self.primary = nn.Linear(
            dim, classes
        )

        self.complementary = nn.Sequential(
            nn.Linear(dim, HIDDEN),
            nn.GELU(),
            nn.Linear(HIDDEN, classes)
        )

        # Initial fusion equals primary logits.
        nn.init.zeros_(
            self.complementary[-1].weight
        )

        nn.init.zeros_(
            self.complementary[-1].bias
        )

    def components(self, x):

        return (
            self.primary(x),
            self.complementary(x)
        )

    def forward(self, x):

        s, q = self.components(x)

        return s+q


@torch.inference_mode()
def predict(model, x):

    model.eval()

    return torch.cat([
        model(batch)
        for batch in x.split(512)
    ]).cpu().numpy()


def train(
    model,
    xtrain,
    ytrain,
    xval,
    yval,
    classes,
    seed,
    loss_fn=None
):

    seed_all(seed)

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    best_f1 = -np.inf
    best_state = None
    best_epoch = None

    stale = 0

    history = []

    for epoch in range(1, EPOCHS+1):

        model.train()

        generator = (
            torch.Generator()
            .manual_seed(seed*10000+epoch)
        )

        perm = torch.randperm(
            len(ytrain),
            generator=generator
        )

        losses = []

        for ids in perm.split(BATCH_SIZE):

            optimizer.zero_grad(
                set_to_none=True
            )

            xb = xtrain[ids]
            yb = ytrain[ids]

            if loss_fn is None:

                loss = F.cross_entropy(
                    model(xb), yb
                )

            else:

                loss = loss_fn(xb, yb)

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                [
                    p for p in model.parameters()
                    if p.requires_grad
                ],
                5.
            )

            optimizer.step()

            losses.append(
                float(loss.detach())
            )

        pred = predict(
            model, xval
        ).argmax(1)

        score = macro_f1(
            yval, pred, classes
        )

        history.append({
            "epoch": epoch,
            "train_loss": np.mean(losses),
            "val_macro_f1": score
        })

        if score > best_f1+1e-8:

            best_f1 = score

            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            stale = 0

        else:

            stale += 1

        if stale >= PATIENCE:
            break

    assert best_state is not None

    model.load_state_dict(best_state)
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "history": history
    }


def classification_metrics(y, pred, classes):

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),

        "macro_f1": macro_f1(
            y, pred, classes
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        )
    }


@torch.inference_mode()
def extract_components(model, x):

    model.eval()

    semantic = []
    complementary = []
    native = []

    for batch in x.split(512):

        s, q = model.components(batch)

        semantic.append(s.cpu().numpy())
        complementary.append(q.cpu().numpy())
        native.append(model(batch).cpu().numpy())

    s = np.concatenate(semantic)
    q = np.concatenate(complementary)
    f = np.concatenate(native)

    np.testing.assert_allclose(
        s+q, f,
        atol=1e-6,
        rtol=1e-6
    )

    np.testing.assert_array_equal(
        (s+q).argmax(1),
        f.argmax(1)
    )

    assert np.isfinite(s).all()
    assert np.isfinite(q).all()

    return s, q, f


def diagnose(s, q, y, classes):

    s = s.astype(np.float64)
    q = q.astype(np.float64)

    base, critical, rival, margin = (
        critical_thresholds(s, q)
    )

    records = []

    base_f1 = macro_f1(
        y, base, classes
    )

    for beta in BETAS:

        pred = (
            s+beta*q
        ).argmax(1)

        flips = pred != base

        corrections = (
            (base != y)
            & (pred == y)
        )

        harms = (
            (base == y)
            & (pred != y)
        )

        neutral = (
            flips
            & (base != y)
            & (pred != y)
        )

        ir = flips.mean()
        cr = corrections.mean()
        hr = harms.mean()
        nfr = neutral.mean()

        npu = cr-hr

        iy = (
            npu/ir
            if ir > 0 else np.nan
        )

        np.testing.assert_allclose(
            ir, cr+hr+nfr,
            atol=1e-12
        )

        np.testing.assert_allclose(
            npu,
            (pred == y).mean()
            - (base == y).mean(),
            atol=1e-12
        )

        # Exclude exact baseline ties and
        # numerically ambiguous threshold boundaries.

        eligible = (
            (margin > 0)
            & ~np.isclose(
                critical,
                beta,
                atol=1e-9,
                rtol=1e-7
            )
        )

        predicted_flip = critical < beta

        mismatch = (
            predicted_flip != flips
        ) & eligible

        assert not mismatch.any(), (
            "CRITICAL_THRESHOLD_MISMATCH",
            beta,
            int(mismatch.sum())
        )

        records.append({
            "beta": beta,
            "n": len(y),

            "primary_accuracy": (
                (base == y).mean()
            ),

            "fused_accuracy": (
                (pred == y).mean()
            ),

            "primary_macro_f1": base_f1,

            "fused_macro_f1": macro_f1(
                y, pred, classes
            ),

            "delta_f1": (
                macro_f1(y, pred, classes)
                - base_f1
            ),

            "IR": ir,
            "CR": cr,
            "HR": hr,
            "NFR": nfr,
            "NPU": npu,
            "IY": iy,

            "flips": int(flips.sum()),
            "corrections": int(corrections.sum()),
            "harms": int(harms.sum()),
            "neutral_flips": int(neutral.sum()),

            "threshold_eligible": int(
                eligible.sum()
            ),

            "threshold_excluded": int(
                (~eligible).sum()
            ),

            "threshold_mismatches": int(
                mismatch.sum()
            ),

            "finite_threshold_rate": float(
                np.isfinite(critical).mean()
            ),

            "median_primary_margin": float(
                np.median(margin)
            )
        })

    return records, critical, rival, margin


def run(task_id):

    tasks = pd.read_csv(MANIFEST)

    assert len(tasks) == 12

    row = tasks[
        tasks.task_id == task_id
    ]

    assert len(row) == 1

    row = row.iloc[0]

    encoder = row.encoder
    dataset = row.dataset
    seed = int(row.seed)
    classes = int(row.n_classes)
    dim = int(row.dimension)

    seed_all(seed)

    name = f"{encoder}_{dataset}_seed{seed}"

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)

    data = {}

    for role in ["train", "val", "test"]:

        x, y, p, contract = read_cache(
            row[f"{role}_cache"],
            row[f"{role}_contract_sha256"]
        )

        assert x.shape[1] == dim

        assert np.isin(
            y, np.arange(classes)
        ).all()

        data[role] = {
            "x": x,
            "y": y,
            "paths": p,
            "contract": contract
        }

    transform = Transform().fit(
        data["train"]["x"]
    )

    for d in data.values():

        d["z"] = transform(d["x"])

    xt = data["train"]["z"]

    yt = torch.from_numpy(
        data["train"]["y"]
    )

    xv = data["val"]["z"]
    yv = data["val"]["y"]

    assert np.array_equal(
        np.unique(yt.numpy()),
        np.arange(classes)
    )

    models = {}
    training = {}

    # =====================================
    # EXP23A: nearest class prototype
    # =====================================

    models["nearest_prototype"] = (
        NearestPrototype(
            xt, yt, classes
        )
    )

    print(
        "NEAREST_PROTOTYPE_FIT_PASS",
        name, flush=True
    )

    # =====================================
    # EXP23B: SoftTriple
    # =====================================

    seed_all(seed)

    softtriple = SoftTriple(
        dim, classes
    )

    training["softtriple"] = train(
        model=softtriple,
        xtrain=xt,
        ytrain=yt,
        xval=xv,
        yval=yv,
        classes=classes,
        seed=seed,
        loss_fn=softtriple.loss
    )

    models["softtriple"] = softtriple

    print(
        "SOFTTRIPLE_TRAIN_PASS",
        name,
        training["softtriple"][
            "best_val_macro_f1"
        ],
        flush=True
    )

    # =====================================
    # EXP23C: independent additive model
    # =====================================

    seed_all(seed)

    additive = AdditiveModel(
        dim, classes
    )

    training["primary"] = train(
        model=additive.primary,
        xtrain=xt,
        ytrain=yt,
        xval=xv,
        yval=yv,
        classes=classes,
        seed=seed
    )

    additive.primary.requires_grad_(False)

    primary_state = copy.deepcopy(
        additive.primary.state_dict()
    )

    # Train complementary component while
    # keeping primary classifier unchanged.

    training["complementary"] = train(
        model=additive,
        xtrain=xt,
        ytrain=yt,
        xval=xv,
        yval=yv,
        classes=classes,
        seed=seed
    )

    for key, value in (
        additive.primary.state_dict().items()
    ):

        assert torch.equal(
            value, primary_state[key]
        )

    models["linear_plus_mlp"] = additive

    models["linear_primary"] = (
        additive.primary
    )

    print(
        "INDEPENDENT_ADDITIVE_TRAIN_PASS",
        name,
        flush=True
    )

    # Save validation-selected checkpoints
    # before performing test evaluation.

    torch.save({
        "encoder": encoder,
        "dataset": dataset,
        "seed": seed,

        "mean": transform.mean,
        "std": transform.std,

        "softtriple_state_dict": (
            softtriple.state_dict()
        ),

        "additive_state_dict": (
            additive.state_dict()
        ),

        "nearest_prototype_state_dict": (
            models[
                "nearest_prototype"
            ].state_dict()
        ),

        "training": training,

        "manifest": row.to_dict()

    }, out / "models.pt")

    # =====================================
    # Clean evaluation
    # =====================================

    comparison = []

    for role in ["val", "test"]:

        d = data[role]

        for method, model in models.items():

            logits = predict(
                model, d["z"]
            )

            pred = logits.argmax(1)

            comparison.append({
                "encoder": encoder,
                "dataset": dataset,
                "seed": seed,
                "method": method,
                "split": role,
                "n": len(pred),

                **classification_metrics(
                    d["y"], pred, classes
                )
            })

    pd.DataFrame(comparison).to_csv(
        out / "classification_metrics.csv",
        index=False
    )

    intervention_records = []

    def evaluate_components(
        x, y, paths, split,
        corruption="identity",
        level="0"
    ):

        s, q, f = extract_components(
            additive, x
        )

        diagnostics, critical, rival, margin = (
            diagnose(s, q, y, classes)
        )

        for record in diagnostics:

            intervention_records.append({
                "encoder": encoder,
                "dataset": dataset,
                "seed": seed,

                "method": "linear_plus_mlp",

                "split": split,
                "corruption": corruption,
                "level": str(level),

                **record
            })

        np.savez_compressed(
            out / (
                f"{split}__"
                f"{corruption}_{level}.npz"
            ),

            semantic=s,
            complementary=q,
            native=f,

            labels=y,
            paths=paths,

            critical_beta=critical,
            critical_rival=rival,
            primary_margin=margin
        )

        print(
            "MBD_DIAGNOSTICS_PASS",
            name, split, corruption, level,
            flush=True
        )

    for role in ["val", "test"]:

        d = data[role]

        evaluate_components(
            d["z"],
            d["y"],
            d["paths"],
            role
        )

    # =====================================
    # Historical corruption evaluation
    # =====================================

    cm = pd.read_csv(
        CORRUPTION_MANIFEST,
        dtype={"level": str}
    )

    cm = cm[
        (cm.encoder == encoder)
        & (cm.dataset == dataset)
        & (cm.split == "independent_test")
    ]

    cm = cm[[
        "corruption",
        "level",
        "cache_path",
        "cache_contract_sha256"
    ]].drop_duplicates()

    assert len(cm) == 11

    assert not cm.duplicated([
        "corruption", "level"
    ]).any()

    clean = data["test"]

    for r in cm.itertuples():

        x, y, paths, contract = read_cache(
            r.cache_path,
            r.cache_contract_sha256
        )

        assert x.shape[1] == dim

        # Align corrupted observations using
        # exact historical sample identities.

        idx = pd.Index(paths).get_indexer(
            clean["paths"]
        )

        assert len(paths) == len(
            clean["paths"]
        )

        assert (idx >= 0).all()

        assert len(np.unique(idx)) == len(idx)

        np.testing.assert_array_equal(
            y[idx], clean["y"]
        )

        x = transform(x[idx])

        evaluate_components(
            x,
            clean["y"],
            clean["paths"],
            "test_corrupted",
            r.corruption,
            r.level
        )

    diagnostics = pd.DataFrame(
        intervention_records
    )

    assert len(diagnostics) == 91

    assert (
        diagnostics.threshold_mismatches
        == 0
    ).all()

    diagnostics.to_csv(
        out / "intervention_metrics.csv",
        index=False
    )

    pd.DataFrame([
        {
            "stage": stage,
            "best_epoch": result["best_epoch"],
            "best_val_macro_f1": result[
                "best_val_macro_f1"
            ]
        }
        for stage, result in training.items()
    ]).to_csv(
        out / "training_summary.csv",
        index=False
    )

    metadata = {
        "task_id": task_id,
        "encoder": encoder,
        "dataset": dataset,
        "seed": seed,

        "architectures": [
            "nearest_prototype",
            "softtriple",
            "linear_plus_mlp"
        ],

        "selection_on_test": False,
        "primary_frozen": True,

        "n_train": len(yt),
        "n_validation": len(yv),
        "n_test": len(clean["y"]),

        "n_corruptions": 11,
        "n_beta_conditions": 91,

        "softtriple": {
            "centers_per_class": ST_CENTERS,
            "gamma": ST_GAMMA,
            "scale": ST_SCALE,
            "margin": ST_MARGIN,
            "center_regularization": ST_REG
        },

        "training_parameters": {
            "hidden": HIDDEN,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY
        }
    }

    path = out / "metadata.json"

    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(metadata, indent=2)+"\n"
    )

    os.replace(tmp, path)

    print("\n===== CLASSIFICATION RESULTS =====")

    print(
        pd.DataFrame(comparison)
        .round(6).to_string(index=False)
    )

    print("\n===== NATIVE FUSION DIAGNOSTICS =====")

    print(
        diagnostics[
            diagnostics.beta == 1
        ][[
            "split",
            "corruption",
            "level",
            "IR",
            "NPU",
            "IY",
            "delta_f1"
        ]].round(6).to_string(index=False)
    )

    print(
        "\nINDEPENDENT_ARCHITECTURE_TASK_PASS",
        name,
        flush=True
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task-id",
        type=int,
        choices=range(12),
        required=True
    )

    args = p.parse_args()

    torch.set_num_threads(4)

    run(args.task_id)
