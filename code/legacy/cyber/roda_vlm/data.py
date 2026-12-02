"""Prepare immutable canonical RGB32 arrays once. Train/validation never use official test."""
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

from .io import atomic, digest, exclusive, file_hash, write_json

DOMAINS = ["MNIST", "MNIST-M", "SVHN", "SYN", "USPS"]
RAW = {
    "MNIST-M.zip": ("https://github.com/mashaan14/MNIST-M/raw/refs/heads/main/MNIST-M.zip", "bd899e2c286f1267955a73f6a374f31fc98764380bb8928dbfee37d8ab0393d6"),
    "synth_train_32x32.mat": ("https://github.com/domainadaptation/datasets/raw/refs/heads/master/synth/synth_train_32x32.mat", "e0e0924ecd0c0b5a55ed6485aaa7d39937af982397717b89a3d91777aca9433c"),
    "synth_test_32x32.mat": ("https://github.com/domainadaptation/datasets/raw/refs/heads/master/synth/synth_test_32x32.mat", "6285fe9a1c6f27b379a47263907a37899b59ce86948fd343a5b904435cde5bcc"),
}


def fetch(root, name):
    url, sha = RAW[name]
    p = root / name
    if not p.exists():
        atomic(p, lambda q: urllib.request.urlretrieve(url, q))
    if file_hash(p) != sha:
        raise RuntimeError(f"Invalid SHA256 for {p}; no dataset substitution")
    return p


def rgb32(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    return np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8).transpose(2, 0, 1).copy()


def stratified_indices(labels, cap, seed):
    labels = np.asarray(labels)
    if cap is None or cap >= len(labels):
        return np.arange(len(labels))
    if cap < len(np.unique(labels)):
        raise ValueError("Cap must include at least one image per represented class")
    selected, _ = train_test_split(np.arange(len(labels)), train_size=cap, stratify=labels, random_state=seed)
    return np.sort(selected)


def raw_dataset(raw, domain, split):
    # Lazy import: inventory, summaries and core tests do not require torchvision.
    from torchvision.datasets import MNIST, USPS, SVHN, ImageFolder
    train = split == "train"
    if domain == "MNIST":
        ds = MNIST(raw, train=train, download=True)
        return ds, np.asarray(ds.targets, dtype=np.int64)
    if domain == "USPS":
        ds = USPS(raw, train=train, download=True)
        return ds, np.asarray(ds.targets, dtype=np.int64)
    if domain == "SVHN":
        ds = SVHN(raw, split="train" if train else "test", download=True)
        return ds, np.asarray(ds.labels, dtype=np.int64) % 10
    if domain == "MNIST-M":
        archive = fetch(raw, "MNIST-M.zip")
        folder = raw / "mnist_m_extracted"
        if not (folder / ".complete").exists():
            folder.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    dest = (folder / member.filename).resolve()
                    if not dest.is_relative_to(folder.resolve()):
                        raise RuntimeError("Unsafe archive path")
                z.extractall(folder)
            (folder / ".complete").touch()
        candidates = list(folder.rglob("training" if train else "testing"))
        candidates = [p for p in candidates if p.is_dir() and (p / "0").is_dir()]
        if len(candidates) != 1:
            raise RuntimeError(f"Ambiguous MNIST-M folder: {candidates}")
        ds = ImageFolder(candidates[0])
        assert ds.class_to_idx == {str(i): i for i in range(10)}
        return ds, np.asarray(ds.targets, dtype=np.int64)
    p = fetch(raw, "synth_train_32x32.mat" if train else "synth_test_32x32.mat")
    data = loadmat(p)
    x = data["X"].transpose(3, 0, 1, 2)
    y = data["y"].reshape(-1).astype(np.int64) % 10
    class ArrayDS:
        def __len__(self): return len(y)
        def __getitem__(self, i): return Image.fromarray(x[i]), int(y[i])
    return ArrayDS(), y


def prepare(root, config):
    cfg = config["data"]
    # Includes exact preprocessing and split algorithm version. Separate new study identity.
    contract = dict(version=2, config=cfg, preprocessing="PIL_RGB_bilinear_RGB32_uint8", raw_hashes={k: v[1] for k, v in RAW.items()})
    out = root / "data" / digest(contract)[:20]
    with exclusive(out / ".prepare.lock"):
        manifest = out / "manifest.csv"
        if (out / "complete.json").exists():
            validate_data(out)
            return out
        raw = root / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        records = []
        for d, domain in enumerate(DOMAINS):
            for split in ["train", "test"]:
                p = out / f"{domain}_{split}.npy"
                yp = out / f"{domain}_{split}_labels.npy"
                meta = out / f"{domain}_{split}_meta.json"
                if meta.exists():
                    m = json.loads(meta.read_text())
                    assert file_hash(p) == m["x_sha256"] and file_hash(yp) == m["y_sha256"]
                    y = np.load(yp)
                else:
                    ds, y = raw_dataset(raw, domain, split)
                    assert set(y.tolist()) == set(range(10))
                    def save(q):
                        x = np.lib.format.open_memmap(q, mode="w+", dtype=np.uint8, shape=(len(y), 3, 32, 32))
                        for i in range(len(y)):
                            x[i] = rgb32(ds[i][0])
                        x.flush()
                        del x
                    atomic(p, save)
                    atomic(yp, lambda q: save_npy(q, y))
                    write_json(meta, dict(n=len(y), x_sha256=file_hash(p), y_sha256=file_hash(yp)))
                    del ds
                if split == "train":
                    pool = stratified_indices(y, cfg["source_cap"], cfg["seed"] + d)
                    train, val = train_test_split(pool, test_size=cfg["val_fraction"], stratify=y[pool], random_state=cfg["seed"] + d)
                    roles = [("source_train", np.sort(train)), ("source_val", np.sort(val))]
                else:
                    roles = [("target_test", np.arange(len(y)))]
                for role, indices in roles:
                    for i in indices:
                        records.append(dict(domain=domain, split=split, role=role, index=int(i), label=int(y[i])))
                print(domain, split, len(y), "prepared", flush=True)
        frame = pd.DataFrame(records).sort_values(["domain", "split", "index"]).reset_index(drop=True)
        atomic(manifest, lambda q: frame.to_csv(q, index=False))
        write_json(out / "complete.json", dict(contract=contract, manifest_sha256=file_hash(manifest)))
        validate_data(out)
    return out


def save_npy(path, array):
    with open(path, "wb") as f: np.save(f, array)


def validate_data(out):
    m = json.loads((out / "complete.json").read_text())
    assert file_hash(out / "manifest.csv") == m["manifest_sha256"]
    rows = pd.read_csv(out / "manifest.csv")
    assert not rows.duplicated(["domain", "split", "index"]).any()
    for (d, s), group in rows.groupby(["domain", "split"]):
        meta = json.loads((out / f"{d}_{s}_meta.json").read_text())
        assert file_hash(out / f"{d}_{s}.npy") == meta["x_sha256"]
        assert file_hash(out / f"{d}_{s}_labels.npy") == meta["y_sha256"]
        x = np.load(out / f"{d}_{s}.npy", mmap_mode="r")
        y = np.load(out / f"{d}_{s}_labels.npy", mmap_mode="r")
        assert x.dtype == np.uint8 and x.shape == (len(y), 3, 32, 32)
        assert np.array_equal(y[group["index"]], group.label)
    return rows


class Images:
    def __init__(self, data_dir, rows):
        self.rows = rows.reset_index(drop=True)
        self.arrays = {(d, s): np.load(data_dir / f"{d}_{s}.npy", mmap_mode="r") for d, s in self.rows[["domain", "split"]].drop_duplicates().itertuples(index=False, name=None)}
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows.iloc[i]
        x = torch.from_numpy(self.arrays[(row.domain, row.split)][int(row["index"])].copy()).float() / 255
        return x, int(row.label)


def corruption(x, identity, config):
    g = torch.Generator(device="cpu").manual_seed(int(digest(dict(identity=identity, config=config))[:15], 16))
    blur = F.avg_pool2d(F.pad(x[None], (1, 1, 1, 1), mode="reflect"), 3, stride=1)[0]
    brightness = config["brightness_min"] + (config["brightness_max"] - config["brightness_min"]) * torch.rand((), generator=g)
    noise = torch.randn(x.shape, generator=g) * config["noise_std"]
    out = ((1 - config["blur_mix"]) * x + config["blur_mix"] * blur) * brightness + noise
    return (out.clamp(0, 1) * 255).round() / 255
