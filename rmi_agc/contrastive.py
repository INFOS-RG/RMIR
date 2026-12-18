"""
Modality-Consistent Contrastive Learning (Sec. 3.4; Fig. 5; Proposition 2).

Implements:
  - the InfoNCE-style L_MCCL between two independently-masked views of the
    same sample (a positive pair, Fig. 5a) against every other sample in
    the batch (negatives), matching Sec. 3.4 and its InfoNCE lower bound on
    cross-view mutual information (Proposition 2);
  - the label-guided term L_label, which anchors a view's representation to
    a bank of intent-label embeddings z_label_c (Sec. 3.4, Fig. 5b);
  - the intent-aware entropy weight w_i and entropy regulariser L_entropy
    (Sec. 3.4).
"""
from typing import Optional
import torch
import torch.nn.functional as F


def info_nce_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float,
                   sample_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    z_i, z_j: (B, D), representations of the same B samples under two
    independently-sampled missing-modality masks (Fig. 5a). Concatenated
    into a 2B-sample batch where (i, i+B) is the only positive pair for row
    i and every other row is a negative (Sec. 3.4's denominator sums over
    all k != i, i.e. N = 2B - 1 candidates, matching Proposition 2).
    """
    B = z_i.shape[0]
    z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=-1)      # (2B, D)
    sim = torch.matmul(z, z.t()) / temperature                  # (2B, 2B)
    sim.fill_diagonal_(float("-inf"))                            # exclude k == i
    targets = (torch.arange(2 * B, device=z.device) + B) % (2 * B)  # i's positive is i+B (mod 2B)
    loss_per_sample = F.cross_entropy(sim, targets, reduction="none")
    if sample_weights is not None:
        w = torch.cat([sample_weights, sample_weights], dim=0)
        return (loss_per_sample * w).sum() / w.sum().clamp(min=1e-8)
    return loss_per_sample.mean()


def label_guided_loss(z: torch.Tensor, label_bank: torch.Tensor, labels: torch.Tensor,
                       temperature: float) -> torch.Tensor:
    """
    z: (B, D) a view's representation; label_bank: (C, D) one embedding per
    intent class (z_label_c, Sec. 3.4); labels: (B,) ground-truth indices.
    A softmax cross-entropy over all C label embeddings (Eq. for L_label).
    """
    z_n = F.normalize(z, dim=-1)
    bank_n = F.normalize(label_bank, dim=-1)
    logits = torch.matmul(z_n, bank_n.t()) / temperature        # (B, C)
    return F.cross_entropy(logits, labels)


def entropy_weight(probs: torch.Tensor) -> torch.Tensor:
    """w_i = 1 - H(p_i) / log(C), clipped to [0, 1] (Sec. 3.4). probs: (B, C) -> (B,)."""
    C = probs.shape[-1]
    safe = probs.clamp_min(1e-12)
    ent = -(safe * safe.log()).sum(dim=-1)
    log_c = torch.log(torch.tensor(float(C), device=probs.device))
    return (1.0 - ent / log_c).clamp(0.0, 1.0)


def entropy_regularization(log_probs: torch.Tensor, labels: torch.Tensor,
                            weights: torch.Tensor) -> torch.Tensor:
    """L_entropy = -1/B * sum_i w_i * log p(y_i | z_i) (Sec. 3.4)."""
    nll_per_sample = F.nll_loss(log_probs, labels, reduction="none")  # = -log p(y_i | z_i)
    return (weights * nll_per_sample).mean()
