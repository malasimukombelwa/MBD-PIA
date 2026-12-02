"""Pixel L-infinity BPDA attacks. Success union is kept independently of CE ranking."""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .models import kl


class PixelClassifier(nn.Module):
    def __init__(self, adapter, classifier):
        super().__init__()
        self.adapter = adapter
        self.classifier = classifier
    def forward(self, x, gradient=False):
        return self.classifier(self.adapter.encode(x, gradient))


def canonical(x): return (x.float().clamp(0, 1) * 255).round() / 255


def project(x, base, eps):
    x = canonical(x)
    x = torch.maximum((base - eps / 255).clamp(0, 1), torch.minimum((base + eps / 255).clamp(0, 1), x))
    if (x - base).abs().max() > eps / 255 + 2e-7: raise RuntimeError("Pixel budget exceeded")
    return x.detach()


def gradient(model, x, y, natural=None):
    with torch.enable_grad():
        leaf = x.detach().clone().requires_grad_(True)
        out = model(leaf, gradient=True)["logits"]
        loss = F.cross_entropy(out, torch.tensor([y], device=x.device)) if natural is None else kl(natural.detach(), out)
        g, = torch.autograd.grad(loss, leaf)
    if not torch.isfinite(g).all() or not g.abs().max() > 0:
        raise RuntimeError("Zero/nonfinite attack gradient; robustness cannot be inferred")
    return g.detach()


@torch.no_grad()
def score(model, x, y):
    logits = model(x)["logits"]
    loss = F.cross_entropy(logits, torch.tensor([y], device=x.device))
    if not torch.isfinite(logits).all(): raise RuntimeError("Nonfinite logits")
    return float(loss), int(logits.argmax(1))


class Worst:
    def __init__(self, model, base, y, initial=None):
        self.model, self.base, self.y = model, base, y
        self.ce, self.pred = score(model, base, y) if initial is None else (initial.ce, initial.pred)
        self.x, self.name = base.clone(), "clean"
    def update(self, x, name):
        ce, pred = score(self.model, x, self.y)
        if (pred != self.y, ce) > (self.pred != self.y, self.ce):
            self.ce, self.pred, self.x, self.name = ce, pred, x.clone(), name
    def merge(self, other):
        if (other.pred != self.y, other.ce) > (self.pred != self.y, self.ce):
            self.ce, self.pred, self.x, self.name = other.ce, other.pred, other.x.clone(), other.name


def train_attack(model, base, y, cfg, rng_seed, trades=False):
    """Online source pixel attack recomputed for the current head; no frozen surrogate cache."""
    base = canonical(base)
    g = torch.Generator(device=base.device).manual_seed(rng_seed)
    eps = cfg["train_eps"]
    x = project(base + torch.randint(-eps, eps + 1, base.shape, generator=g, device=base.device) / 255, base, eps)
    natural = model(base)["logits"].detach() if trades else None
    for _ in range(cfg["train_steps"]):
        grad = gradient(model, x, y, natural)
        x = project(x + cfg["train_step_size"] / 255 * grad.sign(), base, eps)
    return x


def evaluate_image(model, x, y, cfg, seed):
    base = canonical(x).to(model.adapter.e.device)
    clean = Worst(model, base, y)
    clean_grad = gradient(model, base, y)
    records = []
    for eps in cfg["eps"]:
        generator = torch.Generator(device=base.device).manual_seed(seed + eps)
        fgsm = Worst(model, base, y, clean)
        fgsm.update(project(base + eps / 255 * clean_grad.sign(), base, eps), "fgsm")
        pgd = Worst(model, base, y, clean)
        random = Worst(model, base, y, clean)
        for j in range(cfg["random_candidates"]):
            noise = torch.randint(-eps, eps + 1, base.shape, generator=generator, device=base.device) / 255
            random.update(project(base + noise, base, eps), f"random_{j}")
        for restart in range(cfg["restarts"]):
            noise = torch.randint(-eps, eps + 1, base.shape, generator=generator, device=base.device) / 255
            adv = project(base + noise, base, eps)
            pgd.update(adv, f"pgd{restart}_init")
            for step in range(cfg["steps"]):
                grad = gradient(model, adv, y)
                adv = project(adv + eps / cfg["step_divisor"] / 255 * grad.sign(), base, eps)
                pgd.update(adv, f"pgd{restart}_step{step + 1}")
        union = Worst(model, base, y, clean)
        for candidate in [fgsm, pgd, random]: union.merge(candidate)
        for attack, candidate in [("FGSM_BPDA", fgsm), (f"PGD{cfg['steps']}_BPDA", pgd), ("random", random), ("union", union)]:
            records.append(dict(attack=attack, eps=eps, label=y, clean_pred=clean.pred, prediction=candidate.pred,
                                ce=candidate.ce, linf=float((candidate.x - base).abs().max()), winner=candidate.name))
        assert int(union.pred == y) <= int(clean.pred == y)
    return records


def preflight(model, ds, positions):
    reports = []
    for i in positions:
        x, y = ds[i]
        x = canonical(x).to(model.adapter.e.device)
        with torch.no_grad():
            a = model(x)["logits"]
            b = model(x, gradient=True)["logits"]
            if not torch.allclose(a, b, atol=1e-4, rtol=1e-4): raise RuntimeError("BPDA changed exact forward")
            exact = model.adapter.prepare(x)["pixel_values"].float().to(x.device)
            approx = model.adapter.surrogate(x)
            fit = float((exact - approx).norm() / exact.norm().clamp_min(1e-12))
            if fit > .25: raise RuntimeError("BPDA spatial fit inadequate")
        g = gradient(model, x, y)
        plus = score(model, canonical(x + g.sign() / 255), y)[0]
        minus = score(model, canonical(x - g.sign() / 255), y)[0]
        reports.append(dict(position=int(i), gradient_abs=float(g.abs().mean()), surrogate_relative=fit, ce_direction=plus - minus))
    if not any(r["ce_direction"] > 0 for r in reports): raise RuntimeError("BPDA direction failed both exact-forward probes")
    return reports
