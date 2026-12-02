import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from roda_vlm.models import RODAHead


class ContinuousResidualHead(RODAHead):
    """
    RODA with continuous residual instead of RVQ.
    Same semantic prototypes, adapter, gate and residual classifier.
    No trainable codebook and no VQ auxiliary loss.
    """

    def __init__(self, dimension, cfg, kind="roda"):
        assert kind == "roda"
        super().__init__(dimension, cfg, kind=kind)

        self.books.requires_grad_(False)

    def forward(self, x):
        h = F.normalize(self.adapter(x), dim=-1)

        prototypes = F.normalize(
            self.prototypes, dim=-1
        )

        sim = torch.einsum(
            "bh,cph->bcp", h, prototypes
        ) / self.cfg["temperature"]

        semantic_logits = torch.logsumexp(sim, dim=2)
        affinities = sim.flatten(1).softmax(-1)

        semantic = affinities @ prototypes.flatten(0, 1)
        residual = h - semantic

        gate = torch.sigmoid(self.gate(h))

        logits = (
            semantic_logits
            + gate * self.residual_classifier(residual)
        )

        batch = h.shape[0]
        levels = self.cfg["levels"]
        codes = self.cfg["codes"]

        return {
            "logits": logits,
            "affinities": affinities,
            "latent": h,
            "quantized": residual,
            "gate": gate,
            "vq_loss": h.new_zeros(()),
            "codes": torch.zeros(
                batch, levels,
                dtype=torch.long,
                device=h.device,
            ),
            "soft_codes": torch.zeros(
                batch, levels, codes,
                dtype=h.dtype,
                device=h.device,
            ),
        }

    @torch.no_grad()
    def initialize(self, x, y, seed):
        # Same prototype initialization as RODAHead.initialize.
        h = F.normalize(
            self.adapter(x), dim=-1
        ).cpu().numpy()

        labels = y.cpu().numpy()
        centers = []

        for label in range(self.cfg["classes"]):
            subset = h[labels == label]
            k = self.cfg["prototypes_per_class"]

            assert len(subset) >= k

            km = MiniBatchKMeans(
                n_clusters=k,
                n_init=3,
                batch_size=512,
                random_state=seed,
            ).fit(subset)

            centers.append(km.cluster_centers_)

        self.prototypes.copy_(
            torch.as_tensor(
                np.stack(centers),
                device=x.device,
            )
        )
