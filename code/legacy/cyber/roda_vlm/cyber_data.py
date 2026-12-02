"""Dataset inventory for RODA-VLM Cyber."""

from collections import Counter
from pathlib import Path
import csv
import hashlib

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

EXPECTED = {
    "malimg": {"classes": 25, "images": 9339},
    "malevis": {"classes": 26, "images": 14226},
}


def inspect_dataset(root, dataset):
    root = Path(root).resolve()
    if dataset not in EXPECTED:
        raise ValueError(f"Unknown dataset: {dataset}")

    images = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise RuntimeError(
            f"DATASET_MISSING: {dataset} at {root}"
        )

    records = []
    counts = Counter()
    labels = set()

    for p in images:
        relative = p.relative_to(root)
        parts = relative.parts

        if dataset == "malevis":
            if len(parts) < 3:
                raise RuntimeError(
                    f"Unexpected MaleVis path: {relative}"
                )

            split = parts[0].lower()
            if split not in {"train", "training",
                             "val", "validation", "test"}:
                raise RuntimeError(
                    f"Unrecognized split: {relative}"
                )
            label = parts[1]
        else:
            if len(parts) < 2:
                raise RuntimeError(
                    f"Unexpected Malimg path: {relative}"
                )
            split = "unsplit"
            label = parts[0]

        labels.add(label)
        counts[(split, label)] += 1

        records.append({
            "dataset": dataset,
            "path": str(relative),
            "split": split,
            "class_name": label,
        })

    expected = EXPECTED[dataset]

    print("DATASET:", dataset)
    print("IMAGES:", len(images))
    print("CLASSES:", len(labels))

    for (split, label), count in sorted(counts.items()):
        print(split, label, count)

    assert len(images) == expected["images"], (
        f"Expected {expected['images']} images"
    )
    assert len(labels) == expected["classes"], (
        f"Expected {expected['classes']} classes"
    )

    return records


def save_manifest(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fields = ["dataset", "path", "split", "class_name"]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    print("MANIFEST:", path)
    print("MANIFEST_SHA256:", sha256)


if __name__ == "__main__":
    import sys

    dataset, root, output = sys.argv[1:4]
    records = inspect_dataset(root, dataset)
    save_manifest(records, output)

    print("RODA_CYBER_DATA_INVENTORY_PASS")
