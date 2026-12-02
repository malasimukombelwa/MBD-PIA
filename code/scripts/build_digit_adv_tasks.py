import os
from pathlib import Path
import pandas as pd

root = Path(
    "/project/def-missro01/RODA_VLM/runs/"
    "d343d6c21ee8a8f39711/qwen25vl3b"
)

output = (
    Path(os.environ["SCRATCH"])
    / "MBD_PIA_2026/manifests"
)

output.mkdir(parents=True, exist_ok=True)

records = []

for cp in sorted(root.rglob("best.pt")):

    parts = cp.relative_to(root).parts

    if len(parts) != 4:
        continue

    target, seed, method, filename = parts

    if method not in {"roda_adv", "roda_adv_ps"}:
        continue

    records.append({
        "encoder": "qwen25vl3b",
        "target": target,
        "seed": int(seed),
        "method": method,
        "checkpoint": str(cp),
        "output_id": f"{target}_{seed}_{method}"
    })

df = pd.DataFrame(records)

assert len(df) > 0
assert df.output_id.is_unique

df.insert(0, "task_id", range(len(df)))

df.to_csv(
    output / "digit_adv_tasks.csv",
    index=False
)

print("===== DIGIT ADV CAMPAIGN =====")

print(pd.crosstab(
    [df.target, df.seed],
    df.method
).to_string())

print("\nTOTAL CHECKPOINTS:", len(df))
print("DIGIT_ADV_TASKS_PASS")
