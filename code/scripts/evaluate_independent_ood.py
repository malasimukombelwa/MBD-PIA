#!/usr/bin/env python3

import os
import sys
import json
import hashlib
import argparse

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import logsumexp
from scipy.linalg import eigh

from sklearn.preprocessing import normalize
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

CYBER = (
    Path(os.environ["SCRATCH"])
    / "RODA_VLM_CYBER_2026"
)

os.environ["CYBER_ROOT"] = str(CYBER)

sys.path.insert(
    0,
    str(
        CYBER / "scripts"
        / "jisa_open_set_final_test_v1"
    )
)

import final_test as historical

ex = historical.ex

OUT = ROOT / "reports/independent_ood"
OUT.mkdir(parents=True, exist_ok=True)

ENCODER = "internvl3_2b"
DATASETS = ["malevis", "malimg"]
SEEDS = [42, 43, 44]

KNN_K = 10
LOGREG_C = 1.0

METHODS = [
    "mahalanobis",
    "knn_ood",
    "vim"
]


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def feature_transform(x):

    x = np.asarray(x, dtype=np.float64)

    assert x.ndim == 2
    assert np.isfinite(x).all()
    assert (np.linalg.norm(x, axis=1) > 0).all()

    return normalize(x, norm="l2")


class Mahalanobis:

    def fit(self, x, y):

        self.classes = np.unique(y)

        self.means = np.stack([
            x[y == c].mean(0)
            for c in self.classes
        ])

        residuals = x-self.means[y]

        self.covariance = LedoitWolf(
            assume_centered=True
        ).fit(residuals)

        self.precision = (
            self.covariance.precision_
        )

        return self

    def distances(self, x):

        xp = x @ self.precision

        xpx = np.sum(xp*x, axis=1)

        mp = self.means @ self.precision

        mpm = np.sum(
            mp*self.means, axis=1
        )

        d = (
            xpx[:, None]
            - 2*xp @ self.means.T
            + mpm[None, :]
        )

        return np.maximum(d, 0)

    def score(self, x):

        return self.distances(x).min(1)

    def predict(self, x):

        return self.classes[
            self.distances(x).argmin(1)
        ]


class KNNOOD:

    def fit(self, x, y):

        assert len(x) >= KNN_K

        self.y = y.copy()

        self.model = NearestNeighbors(
            n_neighbors=KNN_K,
            algorithm="brute",
            metric="euclidean",
            n_jobs=1
        ).fit(x)

        return self

    def score(self, x):

        distances, _ = self.model.kneighbors(x)

        return distances[:, -1]

    def predict(self, x):

        _, ids = self.model.kneighbors(x)

        return np.asarray([
            np.bincount(self.y[i]).argmax()
            for i in ids
        ])


class ViM:

    def fit(self, x, y):

        self.model = LogisticRegression(
            C=LOGREG_C,
            solver="lbfgs",
            max_iter=2000,
            tol=1e-6
        ).fit(x, y)

        assert (
            self.model.n_iter_.max() < 2000
        ), "LOGREG_NOT_CONVERGED"

        W = self.model.coef_
        b = self.model.intercept_

        # Origin induced by the linear classifier.

        self.origin = -np.linalg.pinv(W) @ b

        centered = x-self.origin

        dim = x.shape[1]

        # Fixed rule; no OOD-test-based selection.
        principal_dim = (
            1000 if dim > 1500 else 512
        )

        self.principal_dim = min(
            principal_dim,
            dim-1,
            len(x)-1
        )

        assert self.principal_dim > 0

        # Uncentered second moment around
        # the classifier-induced origin.

        covariance = (
            centered.T @ centered
        ) / len(centered)

        eigenvalues, eigenvectors = eigh(
            covariance,
            check_finite=True
        )

        self.residual_basis = eigenvectors[
            :, :dim-self.principal_dim
        ]

        residual = self.residual_norm(x)

        logits = self.model.decision_function(x)

        denominator = residual.mean()

        assert denominator > 1e-12

        self.alpha = float(
            logits.max(1).mean()
            / denominator
        )

        assert np.isfinite(self.alpha)
        assert self.alpha > 0

        return self

    def residual_norm(self, x):

        return np.linalg.norm(
            (x-self.origin)
            @ self.residual_basis,
            axis=1
        )

    def score(self, x):

        logits = self.model.decision_function(x)

        return (
            self.alpha*self.residual_norm(x)
            - logsumexp(logits, axis=1)
        )

    def predict(self, x):

        return self.model.predict(x)


def make_models():

    return {
        "mahalanobis": Mahalanobis(),
        "knn_ood": KNNOOD(),
        "vim": ViM()
    }


def evaluate(
    model,
    known_x,
    known_y,
    unknown_x,
    cal_x,
    n_classes
):

    assert len(known_x) > 0
    assert len(unknown_x) > 0
    assert len(cal_x) > 0

    pred = model.predict(known_x)

    known_f1 = float(
        f1_score(
            known_y,
            pred,
            labels=np.arange(n_classes),
            average="macro",
            zero_division=0
        )
    )

    sk = model.score(known_x)
    su = model.score(unknown_x)
    sc = model.score(cal_x)

    scores = np.concatenate([sk, su])

    labels = np.concatenate([
        np.zeros(len(sk), dtype=int),
        np.ones(len(su), dtype=int)
    ])

    assert np.isfinite(scores).all()
    assert np.isfinite(sc).all()

    detection = ex.metric_novelty(
        scores,
        labels,
        sc
    )

    required = {
        "auroc", "aupr", "fpr95",
        "threshold", "known_fpr",
        "unknown_tpr"
    }

    assert required.issubset(detection)

    assert all(
        np.isfinite(detection[k])
        for k in required
    )

    return {
        "known_macro_f1": known_f1,
        **{
            key: float(value)
            for key, value in detection.items()
        }
    }, sk, su, sc


def run(dataset, seed):

    reference_path = (
        CYBER
        / "results/jisa_generalization_parallel_v1"
        / "open_set"
        / (
            f"open_set_{dataset}_{ENCODER}"
            f"_linear_k2_seed{seed}.json"
        )
    )

    reference = json.loads(
        reference_path.read_text()
    )

    assert reference["dataset"] == dataset
    assert reference["encoder"] == ENCODER
    assert reference["seed"] == seed
    assert reference["k"] == 2
    assert reference["head"] == "linear"

    tr = ex.read_cache(
        ENCODER, dataset, "train"
    )

    va = ex.read_cache(
        ENCODER, dataset, "val"
    )

    te, role = historical.cache_test(
        ENCODER, dataset, verbose=True
    )

    ex.verify_contracts(tr, va, te)

    split = historical.fixed_split(
        tr, dataset, seed, 2, reference
    )

    known = split["known"]
    unknown = split["unknown"]

    assert not set(known) & set(unknown)

    known_map = split["known_map"]

    fit = split["fit"]
    cal = split["cal"]
    es = split["es"]

    assert len(set(fit) & set(cal)) == 0
    assert len(set(fit) & set(es)) == 0

    xfit = feature_transform(
        split["tx"][fit]
    )

    yfit = split["ty"][fit]

    xcal = feature_transform(
        split["tx"][cal]
    )

    assert np.array_equal(
        np.unique(yfit),
        np.arange(len(known))
    )

    masks = {}

    for name, data in [
        ("validation", va),
        ("test", te)
    ]:

        mk = np.isin(data["y"], known)
        mu = np.isin(data["y"], unknown)

        assert not (mk & mu).any()

        yknown = np.asarray([
            known_map[int(v)]
            for v in data["y"][mk]
        ], dtype=int)

        masks[name] = {
            "known_x": feature_transform(
                data["x"][mk]
            ),
            "unknown_x": feature_transform(
                data["x"][mu]
            ),
            "known_y": yknown,
            "known_indices": np.flatnonzero(mk),
            "unknown_indices": np.flatnonzero(mu),
            "excluded": int((~(mk | mu)).sum())
        }

    assert len(
        masks["validation"]["known_y"]
    ) == reference["n_eval_known"]

    assert len(
        masks["validation"]["unknown_x"]
    ) == reference["n_eval_unknown"]

    # Verify against the corresponding historical
    # final-test evaluation.

    historical_test_path = (
        CYBER
        / "results/jisa_generalization_parallel_v1"
        / "final_test_v1/results"
        / f"{dataset}_linear_seed{seed}_k2.json"
    )

    historical_test = json.loads(
        historical_test_path.read_text()
    )

    assert historical_test[
        "unknown_families"
    ] == reference["unknown_families"]

    assert historical_test[
        "excluded_rare_families"
    ] == reference["excluded_rare_families"]

    assert len(
        masks["test"]["known_y"]
    ) == historical_test["n_test_known"]

    assert len(
        masks["test"]["unknown_x"]
    ) == historical_test["n_test_unknown"]

    assert masks["test"][
        "excluded"
    ] == historical_test["n_test_excluded"]

    print(
        "LOCKED_PARTITION_PASS",
        dataset, seed,
        "fit=", len(fit),
        "calibration=", len(cal),
        flush=True
    )

    # All methods are fitted using known-only
    # fit observations. Validation and test never
    # determine model parameters.

    models = make_models()

    for method, model in models.items():

        model.fit(xfit, yfit)

        results = {}

        for phase in ["validation", "test"]:

            d = masks[phase]

            result, sk, su, sc = evaluate(
                model=model,
                known_x=d["known_x"],
                known_y=d["known_y"],
                unknown_x=d["unknown_x"],
                cal_x=xcal,
                n_classes=len(known)
            )

            results[phase] = result

            score_path = (
                OUT
                / f"{dataset}_{seed}_{method}_{phase}.npz"
            )

            np.savez_compressed(
                score_path,
                known_scores=sk,
                unknown_scores=su,
                calibration_scores=sc,
                known_indices=d["known_indices"],
                unknown_indices=d["unknown_indices"]
            )

        np.testing.assert_allclose(
            results["validation"]["threshold"],
            results["test"]["threshold"],
            atol=1e-10,
            rtol=1e-10
        )

        parameters = {
            "feature_transform": "L2_normalized",
            "fit_only": True
        }

        if method == "mahalanobis":

            parameters.update({
                "covariance": "LedoitWolf",
                "shrinkage": float(
                    model.covariance.shrinkage_
                )
            })

        elif method == "knn_ood":

            parameters["neighbors"] = KNN_K

        elif method == "vim":

            parameters.update({
                "classifier": (
                    "multinomial_logistic_regression"
                ),
                "C": LOGREG_C,
                "principal_dim": model.principal_dim,
                "alpha": model.alpha
            })

        record = {
            "experiment": "EXP22",
            "dataset": dataset,
            "encoder": ENCODER,
            "seed": seed,
            "method": method,
            "parameters": parameters,
            "unknown_families": (
                reference["unknown_families"]
            ),
            "excluded_rare_families": (
                reference["excluded_rare_families"]
            ),
            "n_fit": len(fit),
            "n_calibration": len(cal),
            "n_early_stop_unused": len(es),
            "n_test_known": len(
                masks["test"]["known_y"]
            ),
            "n_test_unknown": len(
                masks["test"]["unknown_x"]
            ),
            "reference_sha256": sha256(
                reference_path
            ),
            "historical_test_sha256": sha256(
                historical_test_path
            ),
            "test_cache_role": role,
            "test_cache_contract": str(
                te["contract_path"]
            ),
            "results": results,
            "selection_on_test": False
        }

        path = (
            OUT
            / f"{dataset}_{seed}_{method}.json"
        )

        temporary = path.with_suffix(".partial")

        temporary.write_text(
            json.dumps(
                record,
                indent=2,
                default=str
            ) + "\n"
        )

        os.replace(temporary, path)

        print(
            "OOD_BASELINE_PASS",
            dataset, seed, method,
            "AUROC=",
            round(results["test"]["auroc"], 6),
            "AUPR=",
            round(results["test"]["aupr"], 6),
            flush=True
        )

    print(
        "OOD_PARTITION_COMPLETE",
        dataset, seed,
        flush=True
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True
    )

    args = parser.parse_args()

    run(args.dataset, args.seed)
