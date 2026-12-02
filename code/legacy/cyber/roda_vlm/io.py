"""Durable atomic files, semantic experiment identities and exclusive task ownership."""
import contextlib
import hashlib
import json
import os
import platform
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def json_default(value):
    if isinstance(value, np.generic): return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=json_default).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(name)
        with open(name, "rb") as f:
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic(path, lambda p: Path(p).write_text(json.dumps(value, indent=2, allow_nan=False, default=json_default)))


def save_pt(path, value):
    atomic(path, lambda p: torch.save(value, p))


def save_npz(path, **arrays):
    def writer(p):
        with open(p, "wb") as f:
            np.savez_compressed(f, **arrays)
    atomic(path, writer)


@contextlib.contextmanager
def exclusive(path):
    """POSIX advisory lock, released automatically on death. Supported by Linux/Colab."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {path}; do not run the same task twice") from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def runtime():
    import importlib.metadata as m
    versions = {}
    for key in ["torch", "torchvision", "transformers", "numpy", "pandas", "pillow", "scikit-learn", "num2words"]:
        try:
            versions[key] = m.version(key)
        except m.PackageNotFoundError:
            versions[key] = "missing"
    return dict(python=platform.python_version(), packages=versions, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                implementation={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def load_config(path):
    c = json.loads(Path(path).read_text())
    assert c["schema"] == 2
    assert c["head"]["classes"] == 10
    from .models import METHODS
    assert set(c["methods"]) <= set(METHODS)
    assert c["train"]["epochs"] >= 1 and c["train"]["patience"] >= 1
    assert c["train"]["save_every_steps"] >= 1
    assert c["attack"]["cap"] >= 10
    assert c["attack"]["train_steps"] >= 1 and c["attack"]["step_divisor"] > 0
    assert c["dtype"] in ["bfloat16", "float16", "float32"]
    assert c["data"]["val_fraction"] > 0 and c["data"]["val_fraction"] < 1
    assert c["attack"]["steps"] >= 1 and c["attack"]["restarts"] >= 1
    assert all(isinstance(e, int) and 0 < e <= 255 for e in c["attack"]["eps"])
    torch.set_num_threads(c.get("cpu_threads", 4))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return c


def root():
    if not os.environ.get("RODA_ROOT"):
        raise RuntimeError("Set RODA_ROOT to a persistent project directory before execution")
    p = Path(os.environ["RODA_ROOT"]).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p
