"""Manifest-based image loading for RODA-VLM Cyber."""

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

MANIFESTS = {
    "malimg": "malimg_clean24_v1.csv",
    "malevis": "malevis_final_splits.csv",
}

EXPECTED_CLASSES = {
    "malimg": 24,
    "malevis": 26,
}


class CyberImages:
    def __init__(self, root, dataset, role, verify_hashes=False):
        self.root = Path(root).resolve()

        if dataset not in MANIFESTS:
            raise ValueError(f"Unknown dataset: {dataset}")

        self.dataset = dataset
        self.base = (
            self.root / "data" / dataset / "extracted"
        ).resolve()

        manifest = (
            self.root / "manifests" / MANIFESTS[dataset]
        )

        class_file = (
            self.root / "configs" /
            f"{dataset}_class_map.json"
        )

        self.class_map = json.loads(
            class_file.read_text()
        )

        assert len(self.class_map) == EXPECTED_CLASSES[dataset]
        assert sorted(self.class_map.values()) == list(
            range(EXPECTED_CLASSES[dataset])
        )

        with manifest.open(newline="") as f:
            all_rows = list(csv.DictReader(f))

        self.rows = [
            row for row in all_rows
            if row["role"] == role
        ]

        if not self.rows:
            raise ValueError(
                f"Empty dataset: {dataset}/{role}"
            )

        self.manifest_sha256 = hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest()

        if verify_hashes:
            for row in self.rows:
                path = self._path(row)
                digest = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                if digest != row["sha256"]:
                    raise RuntimeError(
                        f"Image hash mismatch: {path}"
                    )

    def _path(self, row):
        path = (self.base / row["path"]).resolve()
        if not path.is_relative_to(self.base):
            raise RuntimeError("Unsafe image path")
        return path

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        with Image.open(self._path(row)) as image:
            rgb = image.convert("RGB").copy()

        label = self.class_map[row["class_name"]]

        return {
            "image": rgb,
            "label": label,
            "class_name": row["class_name"],
            "path": row["path"],
            "role": row["role"],
            "sha256": row["sha256"],
        }
