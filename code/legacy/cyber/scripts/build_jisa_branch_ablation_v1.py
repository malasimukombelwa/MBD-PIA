from pathlib import Path

CONFIGS = [
    "qwen25vl3b_malimg_roda_rvq_k2",
    "internvl3_2b_malevis_roda_residual_k4",
    "internvl3_2b_malimg_roda_proto_k1",
]

INJECTION = r'''
# Clean-only diagnostic: no PGD trajectories.
import torch.nn as _nn
import torch.nn.functional as _F
import pandas as _pd
from pathlib import Path as _Path

CONFIG_NAME = __CONFIG__
OUTPUT_ROOT = _Path("results/jisa_branch_ablation_v1")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

index = int(os.environ["SLURM_ARRAY_TASK_ID"])
captured = []
heads = []
visited = set()

# Discover heads already loaded by the validated evaluator.
for obj in list(globals().values()):
    if not isinstance(obj, _nn.Module):
        continue

    for mod in obj.modules():
        if id(mod) in visited:
            continue
        visited.add(id(mod))

        if mod.__class__.__name__ in (
            "RODAHead", "ContinuousResidualHead"
        ):
            heads.append(mod)

heads = [
    h for h in heads
    if getattr(h, "kind", None) ==
       ("proto" if "proto_k1" in CONFIG_NAME else "roda")
]

assert len(heads) == 1, (
    "EXPECTED_ONE_ACTIVE_RODA_HEAD",
    [(type(h).__name__, getattr(h, "kind", None))
     for h in heads],
)

head = heads[0]
head.eval()


def capture_branches(module, inputs, output):
    with torch.no_grad():
        latent = output["latent"].float()
        prototypes = _F.normalize(
            module.prototypes.float(), dim=-1
        )

        sim = torch.einsum(
            "bh,cph->bcp",
            latent, prototypes
        ) / module.cfg["temperature"]

        semantic_logits = torch.logsumexp(sim, dim=2)

        actual_logits = output["logits"].float()

        gate = output["gate"].float()

        is_proto = getattr(module, "kind", "") == "proto"

        if is_proto:
            # Proto-K1 never adds its residual branch.
            residual_logits = torch.zeros_like(semantic_logits)
            reconstructed = semantic_logits
        else:
            residual_vector = output["quantized"].float()
            residual_logits = module.residual_classifier(
                residual_vector
            ).float()
            reconstructed = semantic_logits + gate * residual_logits

        max_error = float(
            (reconstructed - actual_logits).abs().max()
        )

        assert max_error < 2e-3, (
            "LOGIT_RECONSTRUCTION_FAILED", max_error
        )

        original_pred = int(actual_logits.argmax(-1).item())
        semantic_pred = int(semantic_logits.argmax(-1).item())

        if is_proto:
            residual_pred = -1
            gate1_pred = semantic_pred
            weighted_delta = torch.zeros_like(semantic_logits)
        else:
            residual_pred = int(
                residual_logits.argmax(-1).item()
            )
            gate1_pred = int(
                (semantic_logits + residual_logits)
                .argmax(-1).item()
            )
            weighted_delta = gate * residual_logits

        record = {
            "configuration": CONFIG_NAME,
            "task_index": index,
            "true_label": int(true_label),
            "original_pred": original_pred,
            "semantic_pred": semantic_pred,
            "residual_pred": residual_pred,
            "gate1_pred": gate1_pred,
            "original_correct": int(
                original_pred == int(true_label)
            ),
            "semantic_correct": int(
                semantic_pred == int(true_label)
            ),
            "residual_correct": (
                int(residual_pred == int(true_label))
                if not is_proto else -1
            ),
            "gate1_correct": int(
                gate1_pred == int(true_label)
            ),
            "semantic_changes_original": int(
                semantic_pred != original_pred
            ),
            "gate1_changes_original": int(
                gate1_pred != original_pred
            ),
            "gate_mean": float(gate.mean()),
            "semantic_logit_norm": float(
                semantic_logits.norm(dim=-1).mean()
            ),
            "residual_logit_norm": float(
                residual_logits.norm(dim=-1).mean()
            ),
            "weighted_residual_logit_norm": float(
                weighted_delta.norm(dim=-1).mean()
            ),
            "max_reconstruction_error": max_error,
            "residual_active": int(not is_proto),
            "head_class": type(module).__name__,
            "seed": 42,
        }

        captured.append(record)


handle = head.register_forward_hook(capture_branches)

try:
    # The reference evaluator enforces the established eager path.
    reference_loss, reference_prediction = reference_evaluate(x0)
finally:
    handle.remove()

assert len(captured) == 1, (
    "HEAD_FORWARD_NOT_CAPTURED", len(captured)
)

row = captured[0]

assert row["original_pred"] == int(reference_prediction), (
    "REFERENCE_PREDICTION_MISMATCH",
    row["original_pred"], reference_prediction
)

expected_clean = int(__CLEAN_VAR__)

assert row["original_pred"] == expected_clean, (
    "LOCKED_CLEAN_PREDICTION_MISMATCH",
    row["original_pred"], expected_clean
)

outfile = OUTPUT_ROOT / (
    f"{CONFIG_NAME}_idx{index}.csv"
)

assert not outfile.exists(), (
    "OUTPUT_ALREADY_EXISTS", str(outfile)
)

_pd.DataFrame([row]).to_csv(outfile, index=False)

print(
    "BRANCH_ABLATION_RESULT:",
    json.dumps(row),
    flush=True
)
print("BRANCH_ABLATION_PASS", flush=True)
print("RESULT_FILE:", outfile, flush=True)
'''

for config in CONFIGS:
    source_path = Path(
        f"scripts/jisa_pgd_v2_{config}.py"
    )

    assert source_path.is_file(), source_path

    source = source_path.read_text()

    # Retain all tested model loading, checkpoint checks,
    # eager evaluation and helper definitions.
    anchor = "\nrows = []"
    assert source.count(anchor) == 1, (
        "UNEXPECTED_OUTPUT_ANCHOR", source_path
    )

    prefix = source.split(anchor)[0]

    assert "def reference_evaluate(" in prefix
    assert "def run_pgd(" in prefix

    clean_var = (
        "checked_pred"
        if config.startswith("internvl3_2b_malimg")
        else "fresh_pred"
    )

    code = (
        prefix + "\n"
        + INJECTION
            .replace("__CONFIG__", repr(config))
            .replace("__CLEAN_VAR__", clean_var)
    )

    destination = Path(
        f"scripts/jisa_branch_v1_{config}.py"
    )

    compile(code, str(destination), "exec")
    destination.write_text(code)

    print("CREATED:", destination)

print("THREE_BRANCH_ABLATION_SCRIPTS_COMPILE_PASS")
