import argparse
import json
from pathlib import Path

from .io import load_config, root, runtime


def main(argv=None):
    p = argparse.ArgumentParser(description="RODA VLM consolidated pipeline — each stage is explicit")
    p.add_argument("stage", choices=["doctor", "prepare", "prefetch", "extract", "train", "clean", "attack", "discrete", "report", "inventory"])
    p.add_argument("--config", default="configs/pilot.json")
    p.add_argument("--model", choices=["qwen25vl3b", "internvl3_2b", "smolvlm2_22b"])
    p.add_argument("--target", default="MNIST-M")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--method", default="roda_ps")
    p.add_argument("--data-id")
    p.add_argument("--cache-id")
    p.add_argument("--checkpoint")
    p.add_argument("--study-id")
    p.add_argument("--study-ids", nargs="+")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    r = root()
    if a.stage == "doctor":
        print(json.dumps(runtime(), indent=2))
        import importlib.metadata as m
        assert m.version("transformers") == cfg["transformers"], "Restore exact Transformers requirement before extraction"
        assert m.version("num2words")
        import torch, torchvision
        assert hasattr(torchvision.ops, "nms"), "torch/torchvision binary pairing broken"
        print("Environment imports passed; real GPU preflight still required")
        return
    if a.stage == "inventory":
        print(json.dumps({"data": [p.name for p in (r / "data").glob("*/complete.json") for p in [p.parent]],
            "caches": [str(p.parent.relative_to(r)) for p in (r / "features").glob("*/*/complete.json")],
            "checkpoints": [str(p.relative_to(r)) for p in (r / "runs").rglob("best.pt")]}, indent=2))
        return
    if a.stage == "prepare":
        from .data import prepare
        print("DATA_ID", prepare(r, cfg).name)
        return
    if a.stage == "prefetch":
        from .vlm import prefetch
        prefetch(r, cfg, [a.model] if a.model else cfg["models"])
        return
    if a.stage == "report":
        if not a.study_id and not a.study_ids: p.error("report requires explicit --study-id or --study-ids")
        from .report import summarize
        if a.study_ids:
            from .io import digest
            summarize([r / "runs" / s for s in a.study_ids], r / "consolidated" / digest(sorted(a.study_ids))[:20])
        else:
            summarize(r / "runs" / a.study_id)
        return
    if not a.data_id: p.error("--data-id required; use the DATA_ID printed by prepare")
    data_dir = r / "data" / a.data_id
    if a.stage == "extract":
        if not a.model: p.error("extract requires --model")
        from .cache import extract
        extract(r, data_dir, cfg, a.model)
        return
    if not a.cache_id or not a.model: p.error("--cache-id and --model required; no ambiguous cache discovery")
    cache_dir = r / "features" / a.model / a.cache_id
    if a.stage == "train":
        from .train import fit
        print("CHECKPOINT", fit(r, data_dir, cache_dir, cfg, a.model, a.target, a.seed, a.method))
        return
    if not a.checkpoint: p.error("--checkpoint required")
    if a.stage == "clean":
        from .evaluate import clean_test
        clean_test(r, cache_dir, Path(a.checkpoint))
    elif a.stage == "attack":
        from .evaluate import attack_test
        attack_test(r, data_dir, cache_dir, Path(a.checkpoint), cfg)
    elif a.stage == "discrete":
        from .discrete import export
        print(export(cache_dir, Path(a.checkpoint)))


if __name__ == "__main__": main()
