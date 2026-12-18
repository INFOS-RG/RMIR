"""
Assembles the end-to-end training objective (Sec. 3.5, Fig. 6):

    L_total    = L_cls + lambda1 * L_contrast + lambda2 * L_comp
    L_contrast = L_MCCL + lambda_label * L_label + lambda_ent * L_entropy
"""
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from .contrastive import info_nce_loss, label_guided_loss, entropy_weight, entropy_regularization


@dataclass
class LossBreakdown:
    total: torch.Tensor
    cls: torch.Tensor
    contrast: torch.Tensor
    mccl: torch.Tensor
    label: torch.Tensor
    entropy: torch.Tensor
    comp: torch.Tensor

    def as_dict(self) -> Dict[str, float]:
        return {name: float(getattr(self, name).detach()) for name in
                ("total", "cls", "contrast", "mccl", "label", "entropy", "comp")}


def compute_total_loss(view_i: dict, view_j: dict, labels: torch.Tensor,
                        label_bank: torch.Tensor, cfg) -> LossBreakdown:
    """
    view_i, view_j: two calls to `RMIAGC.forward(batch)` on the *same* batch
        under two independently-sampled missing-modality masks (Fig. 5a).
        Each is the dict returned by the model: {"logits", "z", "comp_loss", ...}.
    """
    logits_i, logits_j = view_i["logits"], view_j["logits"]
    z_i, z_j = view_i["z"], view_j["z"]

    l_cls = 0.5 * (F.cross_entropy(logits_i, labels) + F.cross_entropy(logits_j, labels))

    probs_i = F.softmax(logits_i, dim=-1)
    log_probs_i = F.log_softmax(logits_i, dim=-1)
    w_i = entropy_weight(probs_i)

    l_mccl = info_nce_loss(z_i, z_j, cfg.temperature,
                            sample_weights=w_i if cfg.weight_infonce_by_entropy else None)
    l_label = 0.5 * (label_guided_loss(z_i, label_bank, labels, cfg.temperature)
                      + label_guided_loss(z_j, label_bank, labels, cfg.temperature))
    l_entropy = entropy_regularization(log_probs_i, labels, w_i)
    l_contrast = l_mccl + cfg.lambda_label * l_label + cfg.lambda_entropy * l_entropy

    comp_terms = [v for v in (view_i.get("comp_loss"), view_j.get("comp_loss")) if v is not None]
    l_comp = torch.stack(comp_terms).mean() if comp_terms else logits_i.new_zeros(())

    l_total = l_cls + cfg.lambda1 * l_contrast + cfg.lambda2 * l_comp
    return LossBreakdown(total=l_total, cls=l_cls, contrast=l_contrast, mccl=l_mccl,
                          label=l_label, entropy=l_entropy, comp=l_comp)
