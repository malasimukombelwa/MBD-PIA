"""Recompute metrics from per-image records; never pool incompatible attack suites."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from .io import atomic, digest, write_json


def summarize(study_dir, output_dir=None):
    study_dirs = [Path(p) for p in study_dir] if isinstance(study_dir, (list, tuple)) else [Path(study_dir)]
    if len(study_dirs) > 1:
        configs = [json.loads((p / "config.json").read_text()) for p in study_dirs]
        assert all(c == configs[0] for c in configs), "Consolidation requires identical study configurations"
    paths = lambda pattern: sorted(p for folder in study_dirs for p in folder.rglob(pattern))
    clean, attack_rows = [], []
    for p in paths("clean_results.json"):
        clean.extend(json.loads(p.read_text()))
    for contract_path in paths("attacks/*/contract.json"):
        folder = contract_path.parent
        contract = json.loads(contract_path.read_text())
        suite = digest(contract["attack"])[:20]
        expected_rows = json.loads((folder / "selection.json").read_text())
        files = sorted(folder.glob("image_*.json"))
        for p in files:
            records = json.loads(p.read_text())
            for r in records:
                r.update(suite=suite, expected_n=len(expected_rows), selection_hash=digest(expected_rows))
            attack_rows.extend(records)
    out = Path(output_dir) if output_dir else study_dirs[0] / "reports"
    out.mkdir(parents=True, exist_ok=True)
    if clean:
        df = pd.DataFrame(clean)
        assert not df.duplicated(["model", "target", "seed", "method", "condition"]).any()
        atomic(out / "clean.csv", lambda p: df.to_csv(p, index=False))
    metrics = []
    if attack_rows:
        df = pd.DataFrame(attack_rows)
        group_keys = ["suite", "model", "target", "seed", "method", "attack", "eps"]
        assert not df.duplicated(group_keys + ["index"]).any(), "Duplicate attack suites; do not merge incompatible runs"
        for keys, g in df.groupby(group_keys):
            clean_ok = g.clean_pred.eq(g.label)
            ok = g.prediction.eq(g.label)
            metrics.append({**dict(zip(group_keys, keys)), "n": len(g), "complete": len(g) == g.expected_n.iloc[0],
                "selection_hash": g.selection_hash.iloc[0], "clean_accuracy": float(clean_ok.mean()),
                "accuracy": float(ok.mean()), "macro_f1": float(f1_score(g.label, g.prediction, labels=list(range(10)), average="macro", zero_division=0)),
                "asr_clean_correct": float((~ok[clean_ok]).mean()) if clean_ok.any() else np.nan, "n_clean_correct": int(clean_ok.sum())})
        atomic(out / "predictions.csv", lambda p: df.to_csv(p, index=False))
        m = pd.DataFrame(metrics)
        atomic(out / "attack_metrics.csv", lambda p: m.to_csv(p, index=False))
        full = m[m.complete].copy()
        if len(full):
            summary = full.groupby(["suite", "model", "target", "method", "attack", "eps"])[["accuracy", "macro_f1", "asr_clean_correct"]].agg(["mean", "std", "count"])
            atomic(out / "attack_mean_std.csv", lambda p: summary.to_csv(p))
            paired = []
            for base, ps in [("roda_pair", "roda_ps"), ("roda_adv", "roda_adv_ps"), ("roda_ce", "roda_ps")]:
                a = full[full.method == base]
                b = full[full.method == ps]
                keys = ["suite", "model", "target", "seed", "attack", "eps", "selection_hash", "n"]
                merged = a.merge(b, on=keys, suffixes=("_base", "_ps"), validate="one_to_one")
                for _, r in merged.iterrows():
                    paired.append({**{k: r[k] for k in keys}, "contrast": f"{ps}-{base}", "delta_macro_f1": r.macro_f1_ps - r.macro_f1_base, "delta_accuracy": r.accuracy_ps - r.accuracy_base})
            if paired: atomic(out / "paired_deltas.csv", lambda p: pd.DataFrame(paired).to_csv(p, index=False))
            # Diagnostic comparisons use accuracy, not Macro-F1, which is non-monotonic per sample.
            piv = full.pivot(index=["suite", "model", "target", "seed", "method", "eps"], columns="attack", values="accuracy")
            flags = []
            pgd_cols = [c for c in piv.columns if c.startswith("PGD")]
            for p in pgd_cols:
                for a in ["FGSM_BPDA", "random"]:
                    if a in piv:
                        bad = piv[piv[p] > piv[a] + 1e-12].copy()
                        for index, row in bad.iterrows(): flags.append(dict(configuration=list(index), diagnostic=f"{a} stronger than {p}"))
            write_json(out / "attack_diagnostics.json", flags)
            plot(full, out)
    coverage = {}
    config_path = study_dirs[0] / "config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        expected_clean = len(cfg["models"]) * len(cfg["targets"]) * len(cfg["seeds"]) * len(cfg["methods"]) * 2
        expected_attack = expected_clean // 2 * len(cfg["attack"]["eps"]) * 4
        coverage = dict(expected_clean_rows_full_profile=expected_clean, clean_full_profile_complete=len(clean) == expected_clean,
            expected_attack_cells_full_profile=expected_attack, complete_attack_cells=sum(int(m["complete"]) for m in metrics),
            attack_full_profile_complete=sum(int(m["complete"]) for m in metrics) == expected_attack)
    write_json(out / "status.json", dict(**coverage, clean_rows=len(clean), attack_records=len(attack_rows), attack_metric_cells=len(metrics),
        interpretation="Partial results are marked. Three seeds describe training variation; repeated images and budgets are not independent samples."))
    print("Reports:", out)
    return out


def plot(frame, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (suite, model, eps), g in frame[frame.attack == "union"].groupby(["suite", "model", "eps"]):
        table = g.groupby(["target", "method"]).accuracy.mean().unstack()
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        table.plot.bar(ax=ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy under union of evaluated attacks")
        ax.set_xlabel("Held-out domain")
        ax.set_title(f"{model} · L∞ ε={eps}/255 · mean across available head seeds")
        ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.savefig(out / f"{suite}_{model}_{eps}_robust.png", dpi=180)
        plt.close(fig)
