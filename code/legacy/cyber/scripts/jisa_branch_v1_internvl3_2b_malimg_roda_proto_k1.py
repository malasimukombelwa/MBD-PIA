import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
)

ROOT = Path(os.environ["CYBER_ROOT"])
MODEL_ID = "OpenGVLab/InternVL3-2B-hf"
REV = "cb57a075cb75a2e6d1b668b128d48bb00ae321d2"

PROMPT = (
    "Describe the visual structure, texture and spatial "
    "patterns in this binary visualization. "
    "Do not infer malware family or executable behavior."
)

MANIFEST = ROOT / "manifests/malimg_attack_final_96.csv"
BASE = (ROOT / "data/malimg/extracted").resolve()

EXPECTED_SHA = (
    "b77ab1f371d0f9f3bab39e816207d8d6"
    "aedc961f9bea567374351f212723fda0"
)

assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == EXPECTED_SHA
assert torch.cuda.is_available()

df = pd.read_csv(MANIFEST, dtype=str)
assert len(df) == 96

r = df.loc[df["task_index"].astype(int) == int(os.environ["SLURM_ARRAY_TASK_ID"])].iloc[0]
path = (BASE / r["path"]).resolve()

assert path.is_relative_to(BASE)
assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]

with Image.open(path) as im:
    image = im.convert("RGB").copy()

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    revision=REV,
    local_files_only=True,
    use_fast=False,
)

ip = processor.image_processor
assert not ip.crop_to_patches
assert ip.size == {"height": 448, "width": 448}
assert ip.resample == 3

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": PROMPT},
    ],
}]

official = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
)

original = np.asarray(image, dtype=np.uint8).copy()
x = (
    torch.from_numpy(original)
    .permute(2, 0, 1)
    .unsqueeze(0)
    .float()
    .div(255.0)
    .to("cuda")
    .requires_grad_(True)
)

mean = torch.tensor(
    ip.image_mean, device="cuda", dtype=torch.float32
).view(1, 3, 1, 1)

std = torch.tensor(
    ip.image_std, device="cuda", dtype=torch.float32
).view(1, 3, 1, 1)


def preprocess_bpda(rgb):
    from transformers.models.got_ocr2.image_processing_pil_got_ocr2 import (
        get_optimal_tiled_canvas,
    )

    assert rgb.ndim == 4
    assert rgb.shape[0] == 1
    assert rgb.shape[1] == 3

    _, _, height, width = rgb.shape

    # The actual multimodal path uses dynamic cropping.
    cols, rows = get_optimal_tiled_canvas(
        (height, width),
        (448, 448),
        ip.min_patches,
        ip.max_patches,
    )

    n_regions = rows * cols
    assert 1 <= n_regions <= ip.max_patches

    # Exact PIL forward:
    # RGB uint8 -> dynamic patches -> official normalization.
    array = (
        rgb.detach()
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .cpu()
        .squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    pil = Image.fromarray(array, mode="RGB")

    exact = ip(
        images=pil,
        crop_to_patches=True,
        return_tensors="pt",
    )["pixel_values"].to(
        device=rgb.device,
        dtype=torch.float32,
    )

    # Differentiable approximation of the same tiled geometry.
    tiled = F.interpolate(
        rgb,
        size=(rows * 448, cols * 448),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)

    tiled = (
        tiled.reshape(1, 3, rows, 448, cols, 448)
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .reshape(n_regions, 3, 448, 448)
    )

    # The official processor adds a thumbnail when
    # the image is divided into more than one region.
    if n_regions > 1:
        thumbnail = F.interpolate(
            rgb,
            size=(448, 448),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0, 1)

        tiled = torch.cat([tiled, thumbnail], dim=0)

    surrogate = (
        tiled - mean.to(dtype=tiled.dtype)
    ) / std.to(dtype=tiled.dtype)

    assert exact.shape == surrogate.shape, (
        exact.shape,
        surrogate.shape,
    )

    assert exact.shape[0] == (
        n_regions + int(n_regions > 1)
    )

    print(
        "PATCH_GRID:",
        f"{cols}x{rows}",
        flush=True,
    )

    print(
        "PATCH_COUNT:",
        exact.shape[0],
        flush=True,
    )

    # BPDA:
    # Forward = exact processor output.
    # Backward = differentiable tiled surrogate.
    return surrogate + (exact - surrogate).detach()

pixels = preprocess_bpda(x)

official_pixels = official["pixel_values"].to(
    "cuda", dtype=torch.float32
)

forward_error = (
    pixels.detach() - official_pixels
).abs().max().item()

print("BPDA_FORWARD_MAX_ERROR:", forward_error, flush=True)

assert forward_error <= 1e-6, "BPDA_FORWARD_MISMATCH"

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    revision=REV,
    local_files_only=True,
    dtype=torch.bfloat16,
    attn_implementation="eager",
    low_cpu_mem_usage=True,
).to("cuda").eval()

print("ATTENTION_MODE: sdpa", flush=True)
model.requires_grad_(False)

inputs = {
    key: (
        value.to(
            "cuda",
            dtype=(
                torch.bfloat16
                if value.is_floating_point()
                else value.dtype
            ),
        )
        if torch.is_tensor(value) else value
    )
    for key, value in dict(official).items()
}

inputs["pixel_values"] = pixels.to(torch.bfloat16)

torch.set_grad_enabled(False)
output = model(
    **inputs,
    output_hidden_states=True,
    use_cache=False,
    return_dict=True,
)

hidden = getattr(output, "hidden_states", None)
if hidden is None:
    lm = getattr(output, "language_model_output", None)
    hidden = getattr(lm, "hidden_states", None)

assert hidden is not None

mask = inputs["attention_mask"]
positions = torch.arange(
    mask.shape[1], device=mask.device
).expand_as(mask)

last = positions.masked_fill(
    mask == 0, -1
).max(1).values

z = hidden[-1][
    torch.arange(mask.shape[0], device=mask.device),
    last,
].float()

assert tuple(z.shape) == (1, 1536)

# Preprocessing + encoder gradient connectivity check.
# The classifier loss is audited separately.

# Actual trained Linear classifier on frozen InternVL features.
linear_path = (
    ROOT / "results/journal_tables/"
    "frozen_feature_baselines_v1/"
    "internvl3_2b_malimg_linear.npz"
)

with np.load(linear_path, allow_pickle=False) as data:
    coef = torch.as_tensor(
        data["coef"].copy(),
        dtype=torch.float64,
        device="cuda",
    )
    intercept = torch.as_tensor(
        data["intercept"].copy(),
        dtype=torch.float64,
        device="cuda",
    )
    train_mean = torch.as_tensor(
        data["mean"].copy(),
        dtype=torch.float32,
        device="cuda",
    )
    train_std = torch.as_tensor(
        data["std"].copy(),
        dtype=torch.float32,
        device="cuda",
    )
    classes = data["classes"].copy()

assert coef.shape == (24, 1536)
assert train_mean.shape == (1536,)
assert train_std.shape == (1536,)
assert bool((train_std > 0).all())

# Ground truth and locked clean prediction from independent test.
predictions_path = (
    ROOT / "results/journal_tables/"
    "locked_independent_test_v1/test_predictions.csv"
)
assert predictions_path.is_file(), predictions_path

reference = pd.read_csv(predictions_path)

required = {
    "encoder", "dataset", "method", "path",
    "y_true", "y_pred"
}
assert required.issubset(reference.columns)

selected = reference.loc[
    (reference["encoder"] == "internvl3_2b")
    & (reference["dataset"] == "malimg")
    & (reference["method"] == "linear_logreg_C1")
    & (reference["seed"].astype(str) == "deterministic")
    & reference["path"].astype(str).str.endswith(
        str(r["path"])
    )
]

assert len(selected) >= 1, (
    "Locked prediction not found for image: " + str(r["path"])
)

assert selected["y_true"].nunique() == 1
assert selected["y_pred"].nunique() == 1

true_label = int(selected.iloc[0]["y_true"])
locked_pred = int(selected.iloc[0]["y_pred"])

class_matches = np.flatnonzero(classes == true_label)
assert len(class_matches) == 1

target_index = int(class_matches[0])

# Identical normalization contract:
# L2 -> training mean/std -> trained linear classifier.
normalized = F.normalize(
    z.float(), dim=-1, eps=1e-12
)
features = (normalized - train_mean) / train_std

logits = (
    features.to(torch.float64) @ coef.T
    + intercept
)

pred_index = int(logits.argmax(dim=1).item())
pred_label = int(classes[pred_index])

target = torch.tensor(
    [target_index],
    device="cuda",
    dtype=torch.long,
)

loss = F.cross_entropy(logits, target)

print("TRUE_LABEL:", true_label, flush=True)
print("LOCKED_LINEAR_PRED:", locked_pred, flush=True)
print("CURRENT_LINEAR_PRED:", pred_label, flush=True)
print("CLASSIFICATION_LOSS:", float(loss.item()), flush=True)

assert pred_label == locked_pred, (
    "CLEAN_PREDICTION_MISMATCH: "
    f"current={pred_label}, locked={locked_pred}"
)

print("INTERNVL_LINEAR_CLEAN_PREDICTION_PASS", flush=True)


# ===========================================================
# InternVL–Malimg hybrid attack: eager forward, SDPA gradient
# ===========================================================
import gc
import json
from roda_vlm.models import RODAHead, FeatureClassifier

checkpoint_path = (
    ROOT / "results/journal_vlm_v1/internvl3_2b/"
    "malimg/proto/proto_k1_seed42/best.pt"
)

ck = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

assert ck["encoder"] == "internvl3_2b"
assert ck["dataset"] == "malimg"
assert ck["method"] == "proto"
assert ck["kind"] == "proto"
assert ck["dimension"] == 1536
assert ck["seed"] == 42

classifier = FeatureClassifier(
    RODAHead(
        1536,
        ck["head_config"],
        kind="proto",
    ),
    ck["state_dict"]["mean"],
    ck["state_dict"]["std"],
)

classifier.load_state_dict(ck["state_dict"], strict=True)
classifier = classifier.to("cuda").eval()
classifier.requires_grad_(False)

predictions = pd.read_csv(
    ROOT /
    "results/journal_tables/locked_independent_test_v1/"
    "test_predictions.csv",
    dtype=str,
)

reference = predictions.loc[
    (predictions["encoder"] == "internvl3_2b")
    & (predictions["dataset"] == "malimg")
    & (predictions["method"] == "roda_proto_k1")
    & (predictions["seed"] == "42")
    & (predictions["path"] == str(r["path"]))
]

assert len(reference) == 1, (
    "PROTO_REFERENCE_NOT_FOUND",
    r["path"],
)

locked_roda_pred = int(reference.iloc[0]["y_pred"])
assert int(reference.iloc[0]["y_true"]) == int(true_label)

with torch.no_grad():
    clean_roda_pred = int(
        classifier(z)["logits"].argmax(dim=1).item()
    )

print("LOCKED_RODA_PRED:", locked_roda_pred, flush=True)
print("EAGER_RODA_PRED:", clean_roda_pred, flush=True)

assert clean_roda_pred == locked_roda_pred, (
    "EAGER_RODA_CLEAN_MISMATCH",
    clean_roda_pred,
    locked_roda_pred,
)

print("EAGER_RODA_CLEAN_PASS", flush=True)

x0 = x.detach().clone().float()

base_inputs = {
    key: value
    for key, value in inputs.items()
    if key != "pixel_values"
}

for name in (
    "output", "hidden", "z", "pixels",
    "loss", "logits", "grad",
):
    if name in globals():
        del globals()[name]

gc.collect()
torch.cuda.empty_cache()

assert callable(
    getattr(model, "set_attn_implementation", None)
), "INSTANCE_ATTENTION_SWITCH_UNAVAILABLE"

model.eval()
model.requires_grad_(False)


def forward(rgb, mode, gradients=False):
    # Never retain an eager graph with 13 image patches.
    assert mode in ("eager", "sdpa")
    assert not (mode == "eager" and gradients)

    model.set_attn_implementation(mode)

    with torch.set_grad_enabled(gradients):
        values = dict(base_inputs)
        values["pixel_values"] = (
            preprocess_bpda(rgb).to(torch.bfloat16)
        )

        result = model(
            **values,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        states = result.hidden_states[-1]
        mask = values["attention_mask"]

        last = (
            torch.arange(
                mask.shape[1],
                device=mask.device,
            )
            .expand_as(mask)
            .masked_fill(mask == 0, -1)
            .max(1).values
        )

        embedding = states[
            torch.arange(
                mask.shape[0],
                device=mask.device,
            ),
            last,
        ].float()

        scores = classifier(embedding)["logits"]

        target = torch.tensor(
            [int(true_label)],
            device=scores.device,
            dtype=torch.long,
        )

        objective = F.cross_entropy(scores, target)

    return objective, scores


def eager_evaluate(rgb):
    with torch.no_grad():
        loss, scores = forward(rgb, "eager", False)

    return (
        float(loss.detach()),
        int(scores.argmax(1).item()),
    )


clean_loss, checked_pred = eager_evaluate(x0)

assert checked_pred == locked_roda_pred, (
    "EAGER_RECOMPUTED_CLEAN_MISMATCH",
    checked_pred,
    locked_roda_pred,
)

print("EAGER_RECOMPUTED_CLEAN_PASS", flush=True)


def hybrid_step_gradient(rgb):
    candidate = rgb.detach().requires_grad_(True)

    # SDPA is only used to estimate the attack direction.
    substitute_loss, substitute_scores = forward(
        candidate,
        "sdpa",
        True,
    )

    gradient = torch.autograd.grad(
        substitute_loss,
        candidate,
        allow_unused=False,
    )[0]

    assert torch.isfinite(gradient).all()
    assert bool((gradient != 0).any())

    direction = gradient.sign().detach()

    del substitute_loss, substitute_scores, gradient

    return direction


# Validate model switching and the real RODA gradient.
direction = hybrid_step_gradient(x0)

assert torch.isfinite(direction).all()
assert bool((direction != 0).any())

print("SDPA_SUBSTITUTE_GRADIENT_PASS", flush=True)

# Return to the reference model and validate that
# switching the attention did not change its clean output.
post_switch_loss, post_switch_pred = eager_evaluate(x0)

assert post_switch_pred == locked_roda_pred, (
    "ATTENTION_SWITCH_RESTORE_MISMATCH",
    post_switch_pred,
    locked_roda_pred,
)

print("EAGER_RESTORE_PASS", flush=True)
del direction



import json as _json
from pathlib import Path as _Path

SWEEP_BUDGETS = (0.5, 1.0, 2.0, 3.0, 4.0)
SWEEP_RESTARTS = 3
SWEEP_STEPS = 10

SWEEP_CONFIG = 'internvl3_2b_malimg_roda_proto_k1'
SWEEP_MODE = 'hybrid'
SWEEP_CLEAN_VAR = checked_pred

image_index = int(os.environ["SLURM_ARRAY_TASK_ID"])


def reference_evaluate(candidate):
    # Evaluation authoritative: eager, sans gradient.
    if SWEEP_MODE == "hybrid":
        loss, pred = eager_evaluate(candidate)
        return float(loss), int(pred)

    with torch.no_grad():
        loss, logits = evaluate(candidate, False)

    return (
        float(loss.detach().item()),
        int(logits.argmax(dim=1).item()),
    )


def pgd_direction(candidate):
    # Gradient exact eager pour InternVL MaleVis.
    # Gradient substitut SDPA pour Qwen et InternVL Malimg.
    if SWEEP_MODE == "hybrid":
        direction = hybrid_step_gradient(candidate)
        assert torch.isfinite(direction).all()
        assert bool((direction != 0).any())
        return direction.detach().sign()

    x = candidate.detach().requires_grad_(True)
    objective, scores = evaluate(x, True)
    grad = torch.autograd.grad(
        objective, x, allow_unused=False
    )[0]

    assert torch.isfinite(grad).all()
    assert bool((grad != 0).any())

    direction = grad.detach().sign()
    del objective, scores, grad, x
    return direction


def run_pgd(budget_index, epsilon_255):
    epsilon = float(epsilon_255) / 255.0
    alpha = epsilon / 4.0

    global_best = None

    for restart in range(SWEEP_RESTARTS):
        seed = (
            20261128
            + image_index * 101
            + budget_index * 1009
            + restart * 10007
        )

        generator = torch.Generator(
            device=x0.device
        ).manual_seed(int(seed))

        noise = (
            torch.rand(
                x0.shape,
                generator=generator,
                device=x0.device,
                dtype=x0.dtype,
            ) * 2.0 - 1.0
        ) * epsilon

        candidate = (
            x0.detach() + noise
        ).clamp(0.0, 1.0).detach()

        for step in range(SWEEP_STEPS + 1):
            # Tous les candidats, même intermédiaires,
            # sont évalués avec le modèle de référence.
            ref_loss, ref_pred = reference_evaluate(
                candidate
            )

            linf = float(
                (candidate.detach() - x0)
                .abs().max().item()
            )

            assert linf <= epsilon + 1e-6
            assert np.isfinite(ref_loss)

            wrong = int(ref_pred != int(true_label))

            row = {
                "attack": "pgd10",
                "epsilon_255": float(epsilon_255),
                "restart": restart,
                "step": step,
                "prediction": ref_pred,
                "wrong": wrong,
                "loss": ref_loss,
                "linf": linf,
                "seed": seed,
            }

            if (
                global_best is None
                or (wrong, ref_loss)
                > (
                    global_best["wrong"],
                    global_best["loss"],
                )
            ):
                global_best = row

            if step == SWEEP_STEPS:
                break

            direction = pgd_direction(candidate)

            with torch.no_grad():
                candidate = (
                    candidate + alpha * direction
                )

                candidate = torch.maximum(
                    torch.minimum(
                        candidate,
                        x0 + epsilon,
                    ),
                    x0 - epsilon,
                ).clamp(0.0, 1.0).detach()

            del direction

    assert global_best is not None

    return global_best



# Clean-only diagnostic: no PGD trajectories.
import torch.nn as _nn
import torch.nn.functional as _F
import pandas as _pd
from pathlib import Path as _Path

CONFIG_NAME = 'internvl3_2b_malimg_roda_proto_k1'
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

expected_clean = int(checked_pred)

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
