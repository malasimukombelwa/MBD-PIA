"""Explicit semantic prototype distribution, hard residual codes and learned residual gate."""
import torch
from torch import nn
import torch.nn.functional as F


def js(p, q):
    p = p.clamp_min(1e-8)
    q = q.clamp_min(1e-8)
    m = (p + q) / 2
    return ((p * (p.log() - m.log())).sum(-1) + (q * (q.log() - m.log())).sum(-1)).mean() / 2


def kl(clean_logits, adv_logits):
    # KL(p_clean || p_adv), natural branch participates in the outer TRADES gradient.
    return F.kl_div(F.log_softmax(adv_logits, -1), F.softmax(clean_logits, -1), reduction="batchmean")


class RODAHead(nn.Module):
    def __init__(self, dimension, cfg, kind="roda"):
        super().__init__()
        self.cfg = cfg
        self.kind = kind
        h, c, p = cfg["hidden"], cfg["classes"], cfg["prototypes_per_class"]
        self.adapter = nn.Sequential(nn.Linear(dimension, h), nn.GELU(), nn.LayerNorm(h))
        self.classifier = nn.Linear(h, c)
        self.prototypes = nn.Parameter(torch.randn(c, p, h) * 0.02)
        self.books = nn.Parameter(torch.randn(cfg["levels"], cfg["codes"], h) * 0.02)
        self.gate = nn.Linear(h, 1)
        self.residual_classifier = nn.Linear(h, c, bias=False)
        if kind == "linear":
            self.direct = nn.Linear(dimension, c)
        # Count only parameters used by the chosen architecture as trainable.
        self.classifier.requires_grad_(kind == "mlp")
        self.prototypes.requires_grad_(kind in ["proto", "roda"])
        self.books.requires_grad_(kind == "roda")
        self.gate.requires_grad_(kind == "roda")
        self.residual_classifier.requires_grad_(kind == "roda")
        self.adapter.requires_grad_(kind != "linear")

    def forward(self, x):
        h = F.normalize(self.adapter(x), dim=-1)
        sim = torch.einsum("bh,cph->bcp", h, F.normalize(self.prototypes, dim=-1)) / self.cfg["temperature"]
        semantic_logits = torch.logsumexp(sim, 2)
        affinities = sim.flatten(1).softmax(-1)
        semantic = affinities @ F.normalize(self.prototypes.flatten(0, 1), dim=-1)
        residual = h - semantic
        quantized = torch.zeros_like(h)
        codes, soft_codes = [], []
        aux = h.new_zeros(())
        for book in self.books:
            dist = residual.square().sum(-1, keepdim=True) + book.square().sum(-1)[None] - 2 * residual @ book.T
            indices = dist.argmin(-1)
            q = book[indices]
            codes.append(indices)
            soft_codes.append((-dist / self.cfg["code_temperature"]).softmax(-1))
            aux = aux + F.mse_loss(q, residual.detach()) + self.cfg["commitment"] * F.mse_loss(residual, q.detach())
            quantized = quantized + q
            residual = residual - q.detach()
        # Exact hard-code forward; identity surrogate derivative for latent residual.
        original_residual = h - semantic
        straight = original_residual + (quantized - original_residual).detach()
        gate = torch.sigmoid(self.gate(h))
        logits = semantic_logits + gate * self.residual_classifier(straight)
        if self.kind == "linear": logits = self.direct(x)
        if self.kind == "mlp": logits = self.classifier(h)
        if self.kind == "proto": logits = semantic_logits
        if self.kind != "roda": aux = aux * 0
        return dict(logits=logits, affinities=affinities, codes=torch.stack(codes, 1),
                    soft_codes=torch.stack(soft_codes, 1), latent=h, quantized=quantized,
                    gate=gate, vq_loss=aux)

    @torch.no_grad()
    def initialize(self, x, y, seed):
        from sklearn.cluster import MiniBatchKMeans
        import numpy as np
        h = F.normalize(self.adapter(x), dim=-1).cpu().numpy()
        centers = []
        for label in range(self.cfg["classes"]):
            subset = h[y.cpu().numpy() == label]
            if len(subset) < self.cfg["prototypes_per_class"]:
                raise ValueError("Too few source images for class prototype initialization")
            km = MiniBatchKMeans(n_clusters=self.cfg["prototypes_per_class"], n_init=3, batch_size=512, random_state=seed).fit(subset)
            centers.append(km.cluster_centers_)
        self.prototypes.copy_(torch.as_tensor(np.stack(centers), device=x.device))
        # Residual geometry must match the actual forward, not quantize the entire latent.
        sim = torch.einsum("bh,cph->bcp", torch.as_tensor(h, device=x.device), F.normalize(self.prototypes, dim=-1)) / self.cfg["temperature"]
        semantic = sim.flatten(1).softmax(-1) @ F.normalize(self.prototypes.flatten(0, 1), dim=-1)
        residual = (torch.as_tensor(h, device=x.device) - semantic).cpu().numpy()
        if len(residual) < self.cfg["codes"]: raise ValueError("Too few source samples for codebook")
        for level, book in enumerate(self.books):
            km = MiniBatchKMeans(n_clusters=self.cfg["codes"], n_init=3, batch_size=512, random_state=seed + level).fit(residual)
            book.copy_(torch.as_tensor(km.cluster_centers_, device=x.device))
            residual -= km.cluster_centers_[km.predict(residual)]


class FeatureClassifier(nn.Module):
    def __init__(self, head, mean, std):
        super().__init__()
        self.head = head
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
    def forward(self, z):
        return self.head((F.normalize(z.float(), dim=-1, eps=1e-12) - self.mean) / self.std)


def coral(features, domains):
    covariances = []
    for d in torch.unique(domains):
        x = features[domains == d]
        if len(x) > 1:
            x = x - x.mean(0)
            covariances.append(x.T @ x / (len(x) - 1))
    if len(covariances) < 2: return features.sum() * 0
    losses = [(a - b).square().mean() / 4 for i, a in enumerate(covariances) for b in covariances[i + 1:]]
    return torch.stack(losses).mean()



def diversity_loss(soft_codes):
    """Encourage diverse soft-code utilization across a batch."""
    mean_probs = soft_codes.mean(dim=0)
    mean_probs = mean_probs.clamp_min(1e-8)
    entropy = -(mean_probs * mean_probs.log()).sum(-1)
    return -entropy.mean()



def class_code_diversity(soft_codes, y):
    losses = []
    for c in torch.unique(y):
        q = soft_codes[y == c].mean(dim=0).clamp_min(1e-8)
        entropy = -(q * q.log()).sum(-1).mean()
        losses.append(-entropy)
    return torch.stack(losses).mean()


def class_code_mi(soft_codes, y):
    # I(Y; C) = H(C) - H(C | Y)
    marginal = soft_codes.mean(dim=0).clamp_min(1e-8)
    h_marginal = -(marginal * marginal.log()).sum(-1).mean()

    h_conditional = []
    for c in torch.unique(y):
        q = soft_codes[y == c].mean(dim=0).clamp_min(1e-8)
        h = -(q * q.log()).sum(-1).mean()
        h_conditional.append((y == c).float().mean() * h)

    return -(h_marginal - torch.stack(h_conditional).sum())


def objective(method, clean, paired, y, domains, cfg):
    ce = F.cross_entropy(clean["logits"], y)
    if method in ["roda_pair", "roda_ps", "roda_code", "roda_code_div", "roda_classdiv", "roda_classmi", "roda_adv", "roda_adv_ps"]:
        if paired is None: raise ValueError("Paired representation required")
        ce = (ce + F.cross_entropy(paired["logits"], y)) / 2
    if method == "pgdat": ce = F.cross_entropy(paired["logits"], y)
    if method == "trades": ce = ce + cfg["trades_beta"] * kl(clean["logits"], paired["logits"])
    if method in ["roda_ps", "roda_adv_ps"]: ce = ce + cfg["ps_weight"] * js(clean["affinities"], paired["affinities"])
    if method == "roda_code": ce = ce + cfg["ps_weight"] * js(clean["soft_codes"], paired["soft_codes"])
    if method == "roda_code_div":
        ce = ce + cfg["ps_weight"] * js(
            clean["soft_codes"], paired["soft_codes"]
        )
        ce = ce + cfg.get("div_weight", 0.05) * (
            diversity_loss(clean["soft_codes"])
            + diversity_loss(paired["soft_codes"])
        ) / 2
    if method in ["roda_classdiv", "roda_classmi"]:
        ce = ce + cfg["ps_weight"] * js(
            clean["soft_codes"], paired["soft_codes"]
        )
        diversity_fn = (
            class_code_diversity
            if method == "roda_classdiv"
            else class_code_mi
        )
        ce = ce + cfg.get("div_weight", 0.01) * (
            diversity_fn(clean["soft_codes"], y)
            + diversity_fn(paired["soft_codes"], y)
        ) / 2
    if method == "coral": ce = ce + cfg["dg_weight"] * coral(clean["latent"], domains)
    if method == "vrex":
        risks = torch.stack([F.cross_entropy(clean["logits"][domains == d], y[domains == d]) for d in torch.unique(domains)])
        ce = ce + cfg["dg_weight"] * risks.var(unbiased=False)
    aux = clean["vq_loss"] if paired is None else (clean["vq_loss"] + paired["vq_loss"]) / 2
    return ce + cfg["vq_weight"] * aux


KINDS = {"linear": "linear", "mlp": "mlp", "proto": "proto", "pgdat": "mlp", "trades": "mlp", "coral": "mlp", "vrex": "mlp"}
METHODS = ["linear", "mlp", "proto", "roda_ce", "roda_pair", "roda_ps", "roda_code", "roda_code_div", "roda_classdiv", "roda_classmi", "coral", "vrex", "pgdat", "trades", "roda_adv", "roda_adv_ps"]
ONLINE = {"pgdat", "trades", "roda_adv", "roda_adv_ps"}
