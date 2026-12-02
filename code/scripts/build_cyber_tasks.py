import os
from pathlib import Path
import pandas as pd

root = Path(os.environ["SCRATCH"]) / "MBD_PIA_2026"

df = pd.read_csv(
    root / "manifests/cyber_checkpoint_manifest.csv"
)

assert df["checkpoint_exists"].all()
assert df["result_exists"].all()

assert not df.duplicated(
    ["encoder", "dataset", "method", "seed"]
).any()

tasks = []

for row in df.itertuples(index=False):

    family = row.method.split("_")[1]

    for split in ["validation", "test"]:

        tasks.append({
            "encoder": row.encoder,
            "dataset": row.dataset,
            "method": row.method,
            "family": family,
            "seed": int(row.seed),
            "split": split,
            "checkpoint": row.checkpoint_path,
            "val_macro_f1": row.val_macro_f1,
            "task_type": (
                "prototype_reference"
                if family == "proto"
                else "branch_diagnostics"
            ),
            "output_id": (
                f"{row.encoder}_{row.dataset}_"
                f"{row.method}_seed{row.seed}_{split}"
            )
        })

out = pd.DataFrame(tasks)

assert out.output_id.is_unique

out.insert(0, "task_id", range(len(out)))

path = root / "manifests/cyber_tasks.csv"

out.to_csv(path, index=False)

print("===== CAMPAIGN PLAN =====")

print(out.groupby(
    ["encoder", "dataset", "family", "split"]
).size().to_string())

print("\nTOTAL TASKS:", len(out))
print("SAVED:", path)
print("CYBER_TASKS_PASS")
