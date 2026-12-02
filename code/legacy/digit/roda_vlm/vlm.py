"""Pinned frozen VLM, explicit precision and processor mode. No silent hardware fallback."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .io import digest, exclusive, runtime, write_json

MODEL_IDS = {"qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct", "internvl3_2b": "OpenGVLab/InternVL3-2B-hf", "smolvlm2_22b": "HuggingFaceTB/SmolVLM2-2.2B-Instruct"}
PROMPT = "Identify the digit shown in this image. Focus on its shape."


def last_hidden(output, mask):
    hidden = getattr(output, "hidden_states", None)
    if hidden is None:
        hidden = getattr(getattr(output, "language_model_output", None), "hidden_states", None)
    if hidden is None: raise RuntimeError("Language hidden states absent")
    h = hidden[-1]
    assert h.shape[:2] == mask.shape
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(1).values
    assert (last >= 0).all()
    z = h[torch.arange(len(h), device=h.device), last.to(h.device)].float()
    if not torch.isfinite(z).all(): raise RuntimeError("Nonfinite VLM features")
    return z


def prefetch(root, config, keys):
    from huggingface_hub import model_info, snapshot_download
    path = root / "models" / "revisions.json"
    with exclusive(path.with_suffix(".lock")):
        revs = json.loads(path.read_text()) if path.exists() else {}
        for key in keys:
            if key not in revs:
                revs[key] = model_info(MODEL_IDS[key]).sha
                write_json(path, revs)
            snapshot_download(MODEL_IDS[key], revision=revs[key])
            print(key, revs[key], "prefetched", flush=True)
    return revs


class Extractor:
    def __init__(self, root, key, config):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        import transformers
        if transformers.__version__ != config["transformers"]:
            raise RuntimeError("Restore the configured Transformers version; restart the kernel if already imported")
        if not torch.cuda.is_available(): raise RuntimeError("GPU needed for real VLM extraction/attacks")
        self.key = key
        self.device = torch.device("cuda:0")
        self.dtype = getattr(torch, config["dtype"])
        if self.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Configured BF16 unavailable. Select a compatible GPU or create a distinct FP16 study")
        revs = json.loads((root / "models" / "revisions.json").read_text())
        revision = revs[key]
        self.processor = AutoProcessor.from_pretrained(MODEL_IDS[key], revision=revision, use_fast=config["processor_fast"], local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL_IDS[key], revision=revision, dtype=self.dtype,
                    attn_implementation="eager", local_files_only=True, low_cpu_mem_usage=True).to(self.device).eval()
        self.model.requires_grad_(False)
        self.contract = dict(schema=2, model=MODEL_IDS[key], revision=revision, dtype=config["dtype"],
            processor_fast=config["processor_fast"], prompt=PROMPT, pooling="last_nonpadding_language_hidden",
            attention="eager", input="RGB32_uint8", runtime=runtime())
        # Full runtime identity: cross GPU/software extraction never silently shares caches.
        self.engine_id = digest(self.contract)[:20]
    @torch.no_grad()
    def encode(self, x):
        image = Image.fromarray((x.detach().cpu().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype("uint8"))
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
        inputs = dict(self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"))
        inputs = {k: v.to(self.device, dtype=self.dtype) if torch.is_tensor(v) and v.is_floating_point() else v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        out = self.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        return last_hidden(out, inputs["attention_mask"]).cpu().numpy()[0]
    def close(self):
        del self.model, self.processor
        gc.collect()
        torch.cuda.empty_cache()


def feature_error(a, b):
    a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
    return dict(relative=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)),
                cosine=float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))


def require_features(a, b):
    report = feature_error(a, b)
    if report["relative"] > .005 or report["cosine"] < .9999 or not np.isfinite(list(report.values())).all():
        raise RuntimeError(f"Feature reproduction failed: {report}. Historical cache stays immutable; restore extraction environment")
    return report
