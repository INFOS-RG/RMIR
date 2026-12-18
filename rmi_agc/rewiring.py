r"""
Adaptive Graph Rewiring (Sec. 3.3.3; Fig. 4; Eq. for \tilde A and s_ij).

After AGC produces \hat F for the missing modalities, the *classification*
pathway does not reuse those imputed node values: Fig. 6 / Sec. 3.5 mark the
completion loss L_comp as "(AGC, Sec. 3.3, training only)", and Algorithm 2
builds the final graph G' only from nodes whose modality was actually
present (stage 4, "Remove missing nodes"), then runs the last GCN/GAT
layers on G' (stage 5). So \hat F is a training-time signal (supervised via
L_comp) that shapes the encoders/confidence weights; it is not concatenated
into the classification graph.

Rather than physically shrinking the node tensor per sample (awkward to
batch, since different samples can have different missing patterns), we
keep the fixed 3L-node layout and zero out every edge touching an invalid
node -- exactly what \tilde A = A \odot (M_post M_post^T) already specifies
-- and track node validity with a boolean mask used for masked pooling
downstream. New auxiliary edges are then added only between pairs of valid
nodes above a similarity threshold.
"""
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODALITIES
from .graph_layers import stack_modalities, temporal_structural_mask, heterogeneous_structural_mask


def node_validity_mask(missing: torch.Tensor, L: int) -> torch.Tensor:
    """(B, 3) missing-modality mask -> (B, 3L) per-node validity (True = keep)."""
    return (~missing).repeat_interleave(L, dim=1)


class AdaptiveRewiring(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.L = cfg.seq_len
        self.alpha = cfg.rewire_alpha
        self.theta = cfg.rewire_theta
        self.similarity_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)  # W_s, Sec. 3.3.3

    def forward(self, original_features: Dict[str, torch.Tensor], missing: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        original_features: dict modality -> (B, L, D), the *un-masked*
            encoder outputs. Content for modalities marked missing is never
            read (their nodes are pruned below regardless of content).
        missing: (B, 3) bool.
        returns:
            node_feats:  (B, 3L, D) original features.
            rewired_adj: (B, 3L, 3L) = pruned base graph + auxiliary edges,
                         suitable as the `struct_mask` for `DenseGATLayer`.
            valid:       (B, 3L) bool node-validity mask.
        """
        device = missing.device
        L = self.L
        node_feats = stack_modalities(original_features)                          # (B, 3L, D)
        valid = node_validity_mask(missing, L)                                    # (B, 3L)

        base_struct = (temporal_structural_mask(L, len(MODALITIES), device)
                       + heterogeneous_structural_mask(L, len(MODALITIES), device))
        pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)                       # M_post M_post^T, Sec. 3.3.3
        pruned_adj = base_struct.unsqueeze(0) * pair_valid.float()                 # \tilde A = A o (M_post M_post^T)

        h = self.similarity_proj(node_feats)
        h_unit = F.normalize(h, dim=-1)
        sim = torch.bmm(h_unit, h_unit.transpose(1, 2))                           # s_ij, Sec. 3.3.3
        N = sim.shape[1]
        eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        blocked = (~pair_valid) | eye | (pruned_adj > 0)  # invalid pairs, self-loops, and already-existing edges
        sim = sim.masked_fill(blocked, float("-inf"))

        n_remaining = valid.sum(dim=1)                                             # (B,) |V_remaining|
        k_budget = torch.minimum((self.alpha * n_remaining).long(), 3 * n_remaining)
        k_budget = k_budget.clamp(min=0, max=N * N)

        
        aux_adj = torch.zeros_like(pruned_adj)
        max_k = int(k_budget.max().item()) if k_budget.numel() else 0
        if max_k > 0:
            flat_sim = sim.reshape(sim.shape[0], -1)
            topk_val, topk_idx = torch.topk(flat_sim, k=max_k, dim=1)
            above_theta = topk_val > self.theta
            rank = torch.arange(max_k, device=device).unsqueeze(0)
            keep = above_theta & (rank < k_budget.unsqueeze(1)) & torch.isfinite(topk_val)
            rows, cols = topk_idx // N, topk_idx % N
            b_idx = torch.arange(sim.shape[0], device=device).unsqueeze(1).expand(-1, max_k)
            b_sel, r_sel, c_sel = b_idx[keep], rows[keep], cols[keep]
            aux_adj[b_sel, r_sel, c_sel] = 1.0
            aux_adj[b_sel, c_sel, r_sel] = 1.0  # keep the graph symmetric

        rewired_adj = torch.clamp(pruned_adj + aux_adj, max=1.0)
        return node_feats, rewired_adj, valid
