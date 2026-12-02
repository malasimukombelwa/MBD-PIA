import json
import numpy as np
import pandas as pd

from .data import Images, corruption, validate_data
from .io import digest, exclusive, runtime, save_npz, write_json, file_hash, atomic
from .vlm import Extractor, require_features


def extract(root, data_dir, config, key):
    rows = validate_data(data_dir)
    # A complete exact-runtime cache is read without loading multi-GB VLM weights.
    matches = []
    revision = json.loads((root / "models" / "revisions.json").read_text())[key]
    for meta in (root / "features" / key).glob("*/contract.json"):
        c = json.loads(meta.read_text())
        engine = c["engine"]
        if (c["data_id"] == data_dir.name and c["corruption"] == config["corruption"]
                and c["chunk"] == config["cache_chunk"] and engine["runtime"] == runtime()
                and engine["revision"] == revision and engine["dtype"] == config["dtype"]
                and engine["processor_fast"] == config["processor_fast"]
                and engine["runtime"]["packages"]["transformers"] == config["transformers"]
                and (meta.parent / "complete.json").exists()):
            matches.append(meta.parent)
    if len(matches) > 1: raise RuntimeError("Multiple compatible complete caches; select explicit cache ID")
    if matches:
        read_cache(matches[0])
        print("CACHE_ID", matches[0].name, "complete; zero VLM loads", flush=True)
        return matches[0]
    e = Extractor(root, key, config)
    try:
        contract = dict(engine=e.contract, data_id=data_dir.name, rows=rows.to_dict("records"), corruption=config["corruption"], chunk=config["cache_chunk"])
        folder = root / "features" / key / digest(contract)[:20]
        with exclusive(folder / ".lock"):
            write_json(folder / "contract.json", contract)
            ds = Images(data_dir, rows)
            # Audit complete/partial reuse on existing raw images before computing or mixing blocks.
            existing = sorted(folder.glob("block_*.npz"))
            for p in existing:
                if not p.with_suffix(".sha256").exists():
                    continue
                checksum = p.with_suffix(".sha256")
                assert checksum.exists() and checksum.read_text() == file_hash(p), f"Corrupt/uncommitted block: {p}"
            existing = [p for p in existing if p.with_suffix(".sha256").exists()]
            for p in existing[:1] + existing[-1:] if existing else []:
                with np.load(p) as b:
                    for local in sorted(set([0, len(b["clean"]) - 1])):
                        i = int(b["start"]) + local
                        require_features(b["clean"][local], e.encode(ds[i][0]))
            reused = computed = 0
            for start in range(0, len(rows), config["cache_chunk"]):
                end = min(start + config["cache_chunk"], len(rows))
                p = folder / f"block_{start:08d}_{end:08d}.npz"
                if p.exists() and p.with_suffix(".sha256").exists():
                    with np.load(p) as b:
                        assert int(b["start"]) == start and int(b["end"]) == end
                        assert len(b["clean"]) == end - start and np.isfinite(b["clean"]).all() and np.isfinite(b["corrupted"]).all()
                    reused += 1
                    continue
                clean, paired = [], []
                for i in range(start, end):
                    x, y = ds[i]
                    clean.append(e.encode(x))
                    paired.append(e.encode(corruption(x, rows.iloc[i].to_dict(), config["corruption"])))
                save_npz(p, clean=np.stack(clean), corrupted=np.stack(paired), start=start, end=end)
                atomic(p.with_suffix(".sha256"), lambda q: __import__("pathlib").Path(q).write_text(file_hash(p)))
                computed += 1
                print(key, end, "/", len(rows), "paired features; blocks", reused, computed, flush=True)
            write_json(folder / "complete.json", dict(n=len(rows), identity=digest(contract), blocks={p.name:file_hash(p) for p in sorted(folder.glob("block_*.npz"))}))
        print("CACHE_ID", folder.name, flush=True)
        return folder
    finally: e.close()


def read_cache(folder):
    contract = json.loads((folder / "contract.json").read_text())
    completion = json.loads((folder / "complete.json").read_text())
    assert completion["identity"] == digest(contract)
    rows = pd.DataFrame(contract["rows"])
    arrays, paired, cursor = [], [], 0
    assert {p.name for p in folder.glob("block_*.npz")} == set(completion["blocks"]), "Missing or unexpected blocks"
    for p in sorted(folder.glob("block_*.npz")):
        assert file_hash(p) == completion["blocks"][p.name], f"Corrupt cache block: {p}"
        with np.load(p, allow_pickle=False) as b:
            assert int(b["start"]) == cursor
            cursor = int(b["end"])
            arrays.append(b["clean"].copy())
            paired.append(b["corrupted"].copy())
    assert cursor == len(rows) == completion["n"]
    a, b = np.concatenate(arrays), np.concatenate(paired)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return a.astype("float32"), b.astype("float32"), rows, contract
