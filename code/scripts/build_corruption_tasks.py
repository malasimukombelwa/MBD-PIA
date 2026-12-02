import os
import re
import json
import hashlib
from pathlib import Path
from collections import Counter

import pandas as pd

scratch = Path(os.environ["SCRATCH"])
cyber = scratch / "RODA_VLM_CYBER_2026"
root = scratch / "MBD_PIA_2026"

manifest = pd.read_csv(
    root / "manifests/cyber_independent_test_tasks.csv"
)

assert len(manifest) == 102

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

expected = {
    ("contrast", "0p75"),
    ("contrast", "1p25"),
    ("gaussian_blur", "0p5"),
    ("gaussian_blur", "1"),
    ("gaussian_blur", "2"),
    ("gaussian_noise", "0p02"),
    ("gaussian_noise", "0p05"),
    ("gaussian_noise", "0p1"),
    ("jpeg", "50"),
    ("jpeg", "70"),
    ("jpeg", "90")
}

pattern = re.compile(
    r"^(malevis|malimg)_"
    r"(test_final|test|val)_"
    r"(contrast|gaussian_blur|gaussian_noise|jpeg|identity)_"
    r"([0-9p]+)_([0-9a-f]+)$"
)

caches = []

for encoder in ["internvl3_2b", "qwen25vl3b"]:

    base = cyber / "cache" / encoder / "ood_v1"

    for path in sorted(base.rglob("contract.json")):

        match = pattern.fullmatch(path.parent.name)

        assert match, path

        dataset, role, corruption, level, digest = (
            match.groups()
        )

        c = json.loads(path.read_text())

        assert c["role"] == role

        if c.get("dataset"):
            assert c["dataset"] == dataset

        assert role in (
            ["val", "test_final"]
            if dataset == "malevis"
            else ["val", "test"]
        )

        expected_n = {
            ("malevis", "val"): 1301,
            ("malevis", "test_final"): 5042,
            ("malimg", "val"): 1291,
            ("malimg", "test"): 1642
        }[dataset, role]

        assert len(c["labels"]) == expected_n
        assert len(c["input_paths"]) == expected_n
        assert len(c["input_hashes"]) == expected_n

        assert len(set(c["input_paths"])) == expected_n

        source_manifest = cyber / "manifests" / (
            "malevis_final_splits.csv"
            if dataset == "malevis"
            else "malimg_clean24_v1.csv"
        )

        assert c["manifest_sha256"] == sha256(
            source_manifest
        )

        caches.append({
            "encoder": encoder,
            "dataset": dataset,
            "role": role,
            "split": (
                "validation"
                if role == "val"
                else "independent_test"
            ),
            "corruption": corruption,
            "level": level,
            "n_samples": expected_n,
            "cache_path": str(path.parent.resolve()),
            "cache_contract_sha256": sha256(path)
        })

cache_df = pd.DataFrame(caches)

assert len(cache_df) == 92

assert not cache_df.duplicated([
    "encoder", "dataset", "role",
    "corruption", "level"
]).any()

for key, group in cache_df.groupby([
    "encoder", "dataset", "role"
]):

    observed = set(zip(
        group.corruption,
        group.level
    ))

    required = expected.copy()

    if key[2] == "val":
        required.add(("identity", "0"))

    assert observed == required, (
        key, observed ^ required
    )

tasks = manifest.merge(
    cache_df,
    on=["encoder", "dataset"],
    validate="many_to_many"
)

assert len(tasks) == 2346

tasks = tasks.rename(columns={
    "task_id": "checkpoint_task_id",
    "output_id": "checkpoint_id"
})

tasks["output_id"] = (
    tasks.checkpoint_id + "__"
    + tasks.split + "__"
    + tasks.corruption + "_"
    + tasks.level
)

assert tasks.output_id.is_unique

tasks.insert(0, "task_id", range(len(tasks)))

cache_df.to_csv(
    root / "manifests/cyber_corruption_verified_inventory.csv",
    index=False
)

tasks.to_csv(
    root / "manifests/cyber_corruption_tasks.csv",
    index=False
)

print("===== CACHE COVERAGE =====")

print(cache_df.groupby([
    "encoder", "dataset", "role"
]).size().to_string())

print("\n===== TASK COVERAGE =====")

print(tasks.groupby([
    "encoder", "dataset", "split"
]).size().to_string())

print("\n===== CORRUPTION COUNTS =====")

print(tasks.corruption.value_counts())

print("\nTOTAL CACHES:", len(cache_df))
print("TOTAL TASKS:", len(tasks))

print("CORRUPTION_TASK_MANIFEST_PASS")
