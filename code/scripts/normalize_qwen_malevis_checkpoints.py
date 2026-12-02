import os
import json
import hashlib
from pathlib import Path

import pandas as pd
import torch

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

manifest = pd.read_csv(
    root / "manifests/qwen_malevis_roda_manifest.csv"
)

assert len(manifest) == 33

output = root / "checkpoints/qwen_malevis_compatible"

output.mkdir(parents=True, exist_ok=True)

records = []

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for row in manifest.itertuples(index=False):

    source = Path(row.checkpoint_path)

    assert source.is_file()

    assert sha256(source) == row.checkpoint_sha256

    ck = torch.load(
        source,
        map_location="cpu",
        weights_only=False
    )

    assert ck["dimension"] == 2048
    assert ck["head_config"]["classes"] == 26
    assert ck["seed"] == row.seed

    assert ck["head_config"]["prototypes_per_class"] == row.k

    assert "qwen" in str(
        ck["train_contract"]["model"]
    ).lower()

    ck.setdefault("encoder", "qwen25vl3b")
    ck.setdefault("dataset", "malevis")
    ck.setdefault("method", row.family)

    if row.family == "residual":
        ck.setdefault(
            "ablation",
            "continuous_residual"
        )

    assert ck["encoder"] == "qwen25vl3b"
    assert ck["dataset"] == "malevis"
    assert ck["method"] == row.family

    name = f"{row.method}_seed{row.seed}"

    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)

    target = folder / "best.pt"
    temporary = folder / "best.pt.partial"

    torch.save(ck, temporary)

    restored = torch.load(
        temporary,
        map_location="cpu",
        weights_only=False
    )

    original = torch.load(
        source,
        map_location="cpu",
        weights_only=False
    )

    assert (
        original["state_dict"].keys()
        == restored["state_dict"].keys()
    )

    for key in original["state_dict"]:

        assert torch.equal(
            original["state_dict"][key],
            restored["state_dict"][key]
        ), key

    temporary.replace(target)

    provenance = {
        "source": str(source),
        "source_sha256": sha256(source),
        "compatible_checkpoint": str(target),
        "compatible_sha256": sha256(target),
        "model_weights_modified": False,
        "metadata_normalization_only": True,
    }

    (folder / "provenance.json").write_text(
        json.dumps(provenance, indent=2)
    )

    record = row._asdict()

    record["original_checkpoint_path"] = str(source)
    record["original_checkpoint_sha256"] = sha256(source)
    record["checkpoint_path"] = str(target)
    record["checkpoint_sha256"] = sha256(target)

    records.append(record)

    print("COMPATIBILITY_PASS:", name, flush=True)

df = pd.DataFrame(records)

assert len(df) == 33
assert not df.duplicated(["method", "seed"]).any()

df.to_csv(
    root / "manifests/qwen_malevis_compatible.csv",
    index=False
)

print("\nTOTAL NORMALIZED:", len(df))
print("QWEN_MALEVIS_COMPATIBILITY_PASS")
