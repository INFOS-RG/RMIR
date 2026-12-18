"""
Text-interactive Fusion + classification head (Fig. 1: "... -> Text-
interactive Fusion -> Intent Classes"). This module implements a
standard, well-motivated design: cross-attention with the *text* nodes as
queries and the whole (rewired) graph as keys/values -- consistent with
text being treated as the anchor modality elsewhere in the framework (the
label-guided contrastive term, and text consistently being the modality
whose absence hurts accuracy the most, Sec. 4.5). The text-attended vector
is combined with the mean-pooled graph representation \bar z (the quantity
`L_cls`'s definition in Sec. 3.5 calls "the mean-pooled representation from
the AGC module") before the final linear classifier.
"""
import torch
import torch.nn as nn


def masked_mean_pool(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B, N, D), (B, N) bool -> (B, D), averaging only over valid nodes (denom clamped to avoid /0)."""
    valid_f = valid.unsqueeze(-1).to(x.dtype)
    summed = (x * valid_f).sum(dim=1)
    denom = valid_f.sum(dim=1).clamp(min=1.0)
    return summed / denom


class TextInteractiveFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.L = cfg.seq_len
        self.cross_attn = nn.MultiheadAttention(cfg.hidden_dim, num_heads=cfg.num_gat_heads,
                                                 dropout=cfg.dropout, batch_first=True)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.combine = nn.Sequential(
            nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout),
        )

    def forward(self, propagated_nodes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """propagated_nodes, valid: (B, 3L, D), (B, 3L) -> fused representation z (B, D)."""
        text_nodes = propagated_nodes[:, : self.L, :]
        text_valid = valid[:, : self.L]

        # nn.MultiheadAttention's key_padding_mask must not mask out an
        # entire row; guard the (degenerate) case where every node is invalid.
        all_invalid = (~valid).all(dim=1)
        key_padding_mask = (~valid).clone()
        key_padding_mask[all_invalid] = False

        attended, _ = self.cross_attn(text_nodes, propagated_nodes, propagated_nodes,
                                       key_padding_mask=key_padding_mask, need_weights=False)
        attended = self.norm(attended)

        text_pool = masked_mean_pool(attended, text_valid)     # zero vector if text is missing for a sample
        graph_pool = masked_mean_pool(propagated_nodes, valid)  # \bar z
        return self.combine(torch.cat([graph_pool, text_pool], dim=-1))


class IntentClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Linear(cfg.hidden_dim, cfg.num_intent_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
