"""Loss functions: supervised contrastive (SupCon), focal loss, class weights."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def supcon_loss(z: torch.Tensor, y: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss, L_out variant (Khosla et al., NeurIPS 2020).

    z: [n, d] embeddings (normalised inside), y: [n] integer labels.
    Anchors without any positive in the batch are ignored.
    """
    z = F.normalize(z.float(), dim=1)
    n = z.size(0)
    sim = z @ z.t() / tau
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y.view(-1, 1) == y.view(1, -1)) & ~self_mask
    pos_cnt = pos.sum(1)
    valid = pos_cnt > 0
    if not valid.any():
        return z.sum() * 0.0
    mean_log_pos = (log_prob * pos.float()).sum(1)[valid] / pos_cnt[valid].float()
    return -mean_log_pos.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target.view(-1, 1)).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum().clamp(min=1e-8)
        return loss.mean()


def class_weights(labels, n_classes, mode="balanced") -> np.ndarray:
    """'balanced' = n / (C * n_c) (sklearn convention, as in the original paper);
    'sqrt' = square root of the balanced weights; classes absent -> weight 0."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = counts.sum() / (present.sum() * counts[present])
    if mode == "sqrt":
        w = np.sqrt(w)
    return w
