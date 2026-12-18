r"""
Adaptive Graph Completion (Sec. 3.3.2; Fig. 3; Algorithm 1).

Given the masked graph (available modalities' real features + [MASK] tokens
for missing ones), AGC:
  1. computes a confidence score c_{k->l}^{(i)} for every ordered pair of
     modalities *from the source modality's own features only*, so it is
     safe to compute at inference with no access to the missing target
     (Sec. 3.3.2: "our confidence mechanism is designed to be fully
     operational at inference time");
  2. propagates every modality's (possibly masked) features through a
     graph-attention layer over the full heterogeneous-temporal graph;
  3. aggregates, for each missing modality l, the propagated features of
     every other modality k with a softmax over {c_{k->l}} (Eq. for
     \hat F_l^{(i)}, Sec. 3.3.2) to produce the completion.
"""
from itertools import permutations
from typing import Dict, Tuple
import torch
import torch.nn as nn

from .config import MODALITIES
from .graph_layers import (DenseGATLayer, stack_modalities, unstack_modalities,
                            temporal_structural_mask, heterogeneous_structural_mask,
                            temporal_similarity_bias)


class _ConfidenceMLP(nn.Module):
    """MLP_{k,l} in c_{k->l}^{(i)} = sigmoid(MLP_{k,l}(F_k^{(i)})) (Sec. 3.3.2)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, L, 1)
        return torch.sigmoid(self.net(x))


class AdaptiveGraphCompletion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.L = cfg.seq_len
        # one confidence MLP per *ordered* pair (k -> l), k != l (Sec. 3.3.2)
        self.confidence_mlps = nn.ModuleDict({
            f"{k}->{l}": _ConfidenceMLP(cfg.hidden_dim)
            for k, l in permutations(MODALITIES, 2)
        })
        self.propagation_gat = DenseGATLayer(cfg.hidden_dim, cfg.hidden_dim, cfg.num_gat_heads,
                                              dropout=cfg.dropout)

    def forward(self, masked_features: Dict[str, torch.Tensor], missing: torch.Tensor
                ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        r"""
        masked_features: dict modality -> (B, L, D), [MASK] tokens already
            substituted in for modalities marked missing.
        missing: (B, 3) bool, True = that modality is missing for that sample.
        returns:
            completed: dict modality -> (B, L, D). Equal to `masked_features`
                for available modalities; equal to \hat F_l (Sec. 3.3.2) for
                missing ones.
            confidences: dict "k->l" -> (B, L) confidence *before* softmax,
                returned only for the (k, l) pairs actually needed by this
                batch (useful for analysis / plots such as Fig. 3).
        """
        device = missing.device
        node_feats = stack_modalities(masked_features)                         # (B, 3L, D)
        struct_mask = (temporal_structural_mask(self.L, len(MODALITIES), device)
                       + heterogeneous_structural_mask(self.L, len(MODALITIES), device))
        edge_bias = temporal_similarity_bias(node_feats, self.L)               # (B, 3L, 3L)

        propagated_nodes = self.propagation_gat(node_feats, struct_mask, edge_bias)  # H_prop for every node
        propagated = unstack_modalities(propagated_nodes, self.L)

        completed = dict(masked_features)
        confidences: Dict[str, torch.Tensor] = {}
        for li, l in enumerate(MODALITIES):
            is_missing_l = missing[:, li]                                       # (B,)
            if not bool(is_missing_l.any()):
                continue
            sources = [k for k in MODALITIES if k != l]
            raw_conf = []
            for k in sources:
                c = self.confidence_mlps[f"{k}->{l}"](masked_features[k]).squeeze(-1)  # (B, L)
                raw_conf.append(c)
                confidences[f"{k}->{l}"] = c
            conf_stack = torch.stack(raw_conf, dim=0)                           # (num_sources, B, L)
            weights = torch.softmax(conf_stack, dim=0)                          # softmax over k != l, Sec. 3.3.2
            f_hat_l = sum(w.unsqueeze(-1) * propagated[k] for w, k in zip(weights, sources))  # (B, L, D)

            mask_l = is_missing_l.view(-1, 1, 1).float()
            completed[l] = completed[l] * (1 - mask_l) + f_hat_l * mask_l
        return completed, confidences
