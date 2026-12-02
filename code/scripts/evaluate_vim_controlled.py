#!/usr/bin/env python3

import os
import sys
import json
import hashlib
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scipy.linalg import eigh
from scipy.special import logsumexp
from sklearn.metrics import f1_score

CYBER = Path(os.environ["SCRATCH"]) / "RODA_VLM_CYBER_2026"
ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

os.environ["CYBER_ROOT"] = str(CYBER)

sys.path.insert(
    0,
    str(CYBER / "scripts/jisa_open_set_final_test_v1")
)

import final_test as hist

ex = hist.ex

OUT = ROOT / "reports/independent_ood_vim_controlled"
OUT.mkdir(parents=True, exist_ok=True)

ENCODER = "internvl3_2b"


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def transform(model, x):

    with torch.inference_mode():

        z = (
            F.normalize(
                torch.from_numpy(x).float(),
                dim=-1,
                eps=1e-12
            )
            - model.mean
        ) / model.std

    return z.cpu().numpy().astype(np.float64)


def verify_logits(model, x, z, W, b):

    _, native = ex.predict(
        model, torch.from_numpy(x)
    )

    rebuilt = z @ W.T + b

    np.testing.assert_allclose(
        native,
        rebuilt,
        atol=1e-4,
        rtol=1e-5
    )

    assert np.array_equal(
        native.argmax(1),
        rebuilt.argmax(1)
    )

    return native


def verify_reference(value, reference, label, atol):

    delta = abs(float(value)-float(reference))

    assert delta <= atol, (
        "REFERENCE_MISMATCH",
        label,
        value,
        reference,
        delta
    )


class ControlledViM:

    def fit(self, z, W, b):

        self.W = W
        self.b = b

        self.origin = -np.linalg.pinv(W) @ b

        centered = z-self.origin

        dim = z.shape[1]

        self.principal_dim = min(
            1000 if dim > 1500 else 512,
            dim-1,
            len(z)-1
        )

        covariance = (
            centered.T @ centered
        ) / len(centered)

        _, basis = eigh(
            covariance,
            check_finite=True
        )

        self.residual_basis = basis[
            :, :dim-self.principal_dim
        ]

        residual = self.residual_norm(z)

        logits = z @ W.T+b

        assert residual.mean() > 1e-12

        self.alpha = float(
            logits.max(1).mean()
            / residual.mean()
        )

        assert np.isfinite(self.alpha)
        assert self.alpha > 0

        return self

    def residual_norm(self, z):

        return np.linalg.norm(
            (z-self.origin)
            @ self.residual_basis,
            axis=1
        )

    def score(self, z):

        logits = z @ self.W.T+self.b

        return (
            self.alpha*self.residual_norm(z)
            - logsumexp(logits, axis=1)
        )


def run(dataset, seed):

    result_root = (
        CYBER / "results/jisa_generalization_parallel_v1"
    )

    reference_path = (
        result_root / "open_set"
        / f"open_set_{dataset}_{ENCODER}_linear_k2_seed{seed}.json"
    )

    ref = json.loads(
        reference_path.read_text()
    )

    tr = ex.read_cache(
        ENCODER, dataset, "train"
    )

    va = ex.read_cache(
        ENCODER, dataset, "val"
    )

    split = hist.fixed_split(
        tr, dataset, seed, 2, ref
    )

    fit = split["fit"]
    es = split["es"]
    cal = split["cal"]

    known = split["known"]
    unknown = split["unknown"]
    mapping = split["known_map"]

    xfit = split["tx"][fit]
    yfit = split["ty"][fit]

    xes = split["tx"][es]
    yes = split["ty"][es]

    xcal = split["tx"][cal]

    # Reproduce the original linear head.

    model, training = ex.train_classifier(
        xfit,
        yfit,
        xes,
        yes,
        "linear",
        seed,
        2
    )

    assert model.head.kind == "linear"

    assert training["epoch"] == (
        ref["training"]["epoch"]
    )

    verify_reference(
        training["val_macro_f1"],
        ref["training"]["val_macro_f1"],
        "early_stopping_f1",
        2e-5
    )

    # Exact input space of the historical direct layer.

    W = (
        model.head.direct.weight
        .detach().cpu().numpy()
        .astype(np.float64)
    )

    b = (
        model.head.direct.bias
        .detach().cpu().numpy()
        .astype(np.float64)
    )

    zfit = transform(model, xfit)
    zcal = transform(model, xcal)

    verify_logits(model, xfit, zfit, W, b)
    verify_logits(model, xcal, zcal, W, b)

    # Fit ViM using known training examples only.

    vim = ControlledViM().fit(
        zfit, W, b
    )

    calibration_scores = vim.score(zcal)

    assert np.isfinite(calibration_scores).all()

    threshold = float(
        np.quantile(calibration_scores, .95)
    )

    def evaluate(data):

        mk = np.isin(data["y"], known)
        mu = np.isin(data["y"], unknown)

        assert mk.any() and mu.any()

        x = np.concatenate([
            data["x"][mk],
            data["x"][mu]
        ])

        yknown = np.asarray([
            mapping[int(v)]
            for v in data["y"][mk]
        ])

        z = transform(model, x)

        logits = verify_logits(
            model, x, z, W, b
        )

        pred = logits[:len(yknown)].argmax(1)

        known_f1 = float(
            f1_score(
                yknown,
                pred,
                labels=np.arange(len(known)),
                average="macro",
                zero_division=0
            )
        )

        novelty_labels = np.concatenate([
            np.zeros(mk.sum(), dtype=int),
            np.ones(mu.sum(), dtype=int)
        ])

        historical_scores = ex.novelty_scores(
            model, x
        )

        historical_calibration = ex.novelty_scores(
            model, xcal
        )

        controls = {
            name: ex.metric_novelty(
                historical_scores[name],
                novelty_labels,
                historical_calibration[name]
            )
            for name in ["msp", "energy"]
        }

        scores = vim.score(z)

        assert np.isfinite(scores).all()

        detection = ex.metric_novelty(
            scores,
            novelty_labels,
            calibration_scores
        )

        np.testing.assert_allclose(
            detection["threshold"],
            threshold,
            atol=1e-10
        )

        return {
            "known_macro_f1": known_f1,
            "detection": detection,
            "historical_controls": controls,
            "n_known": int(mk.sum()),
            "n_unknown": int(mu.sum()),
            "n_excluded": int((~(mk | mu)).sum())
        }, scores, novelty_labels

    # Validation replay before final-test scoring.

    val, val_scores, val_labels = evaluate(va)

    assert val["n_known"] == ref["n_eval_known"]
    assert val["n_unknown"] == ref["n_eval_unknown"]

    verify_reference(
        val["known_macro_f1"],
        ref["known_macro_f1"],
        "validation_f1",
        2e-5
    )

    for score in ["msp", "energy"]:

        for metric in [
            "auroc", "aupr", "fpr95",
            "threshold", "known_fpr",
            "unknown_tpr"
        ]:

            tolerance = (
                5e-4
                if metric in ["auroc", "aupr", "fpr95"]
                else 2e-5
            )

            verify_reference(
                val["historical_controls"][score][metric],
                ref["detection"][score][metric],
                f"{score}_{metric}",
                tolerance
            )

    print(
        "VIM_VALIDATION_REPLAY_PASS",
        dataset, seed,
        flush=True
    )

    # Final test is evaluated only after validation replay.

    te, role = hist.cache_test(
        ENCODER, dataset, verbose=True
    )

    ex.verify_contracts(tr, va, te)

    historical_test_path = (
        result_root / "final_test_v1/results"
        / f"{dataset}_linear_seed{seed}_k2.json"
    )

    test_ref = json.loads(
        historical_test_path.read_text()
    )

    assert test_ref["unknown_families"] == (
        ref["unknown_families"]
    )

    assert test_ref["excluded_rare_families"] == (
        ref["excluded_rare_families"]
    )

    test, test_scores, test_labels = evaluate(te)

    assert test["n_known"] == test_ref["n_test_known"]
    assert test["n_unknown"] == test_ref["n_test_unknown"]
    assert test["n_excluded"] == test_ref["n_test_excluded"]

    verify_reference(
        test["known_macro_f1"],
        test_ref["known_macro_f1"],
        "test_f1",
        2e-5
    )

    for score in ["msp", "energy"]:

        for metric in [
            "auroc", "aupr", "fpr95",
            "threshold", "known_fpr",
            "unknown_tpr"
        ]:

            tolerance = (
                5e-4
                if metric in ["auroc", "aupr", "fpr95"]
                else 2e-5
            )

            verify_reference(
                test["historical_controls"][score][metric],
                test_ref["detection"][score][metric],
                f"test_{score}_{metric}",
                tolerance
            )

    record = {
        "experiment": "EXP22D",
        "method": "vim_controlled",
        "dataset": dataset,
        "encoder": ENCODER,
        "seed": seed,
        "classifier": "historical_linear",
        "normalization": "l2_then_fit_mean_std",
        "principal_dim": vim.principal_dim,
        "alpha": vim.alpha,
        "training": training,
        "validation_reproduced": True,
        "selection_on_test": False,
        "reference_sha256": sha256(reference_path),
        "test_reference_sha256": sha256(
            historical_test_path
        ),
        "test_cache_contract": te["contract_path"],
        "unknown_families": ref["unknown_families"],
        "excluded_rare_families": ref[
            "excluded_rare_families"
        ],
        "validation": val,
        "test": test
    }

    np.savez_compressed(
        OUT / f"{dataset}_seed{seed}_scores.npz",
        validation_scores=val_scores,
        validation_labels=val_labels,
        test_scores=test_scores,
        test_labels=test_labels,
        calibration_scores=calibration_scores
    )

    path = OUT / f"{dataset}_seed{seed}.json"

    tmp = path.with_suffix(".partial")

    tmp.write_text(
        json.dumps(record, indent=2) + "\n"
    )

    os.replace(tmp, path)

    print(
        "VIM_CONTROLLED_PASS",
        dataset,
        seed,
        "F1=", test["known_macro_f1"],
        "AUROC=", test["detection"]["auroc"],
        "AUPR=", test["detection"]["aupr"],
        "FPR95=", test["detection"]["fpr95"],
        "alpha=", vim.alpha,
        flush=True
    )


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--dataset",
        choices=["malevis", "malimg"],
        required=True
    )

    p.add_argument(
        "--seed",
        type=int,
        choices=[42, 43, 44],
        required=True
    )

    a = p.parse_args()

    torch.set_num_threads(2)

    run(a.dataset, a.seed)
