import os
import hashlib
from pathlib import Path
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

folder = root / "manifests"

historical = pd.read_csv(
    folder / "cyber_checkpoint_manifest.csv"
)

qwen = pd.read_csv(
    folder / "qwen_malevis_compatible.csv"
)

assert len(historical) == 69
assert len(qwen) == 33

columns = [
    "encoder",
    "dataset",
    "method",
    "seed",
    "checkpoint_path"
]

df = pd.concat([
    historical[columns],
    qwen[columns]
], ignore_index=True)

assert len(df) == 102

assert not df.duplicated([
    "encoder", "dataset", "method", "seed"
]).any()

assert df.checkpoint_path.map(
    lambda p: Path(p).is_file()
).all()

df["checkpoint_sha256"] = [
    hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()
    for p in df.checkpoint_path
]

df["output_id"] = (
    df.encoder + "_"
    + df.dataset + "_"
    + df.method + "_seed"
    + df.seed.astype(str)
)

assert df.output_id.is_unique

df.insert(0, "task_id", range(len(df)))

out = folder / "cyber_independent_test_tasks.csv"

df.to_csv(out, index=False)

print("===== CYBER TEST COVERAGE =====")

print(
    pd.crosstab(
        df.encoder,
        df.dataset
    )
)

print("\nTOTAL:", len(df))

print("MANIFEST:", out)

print("CYBER_TEST_MANIFEST_PASS")
