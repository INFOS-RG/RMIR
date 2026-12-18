"""
Heterogeneous-temporal graph construction (Sec. 3.3.1, Fig. 2) and a dense
multi-head graph-attention layer used throughout the AGC module and the
final propagation stack.

Node ordering: the 3L graph nodes for one sample are laid out as
    [ text_0 .. text_{L-1}, visual_0 .. visual_{L-1}, audio_0 .. audio_{L-1} ]
so modality index of node n is `n // L` and timestep is `n % L`.

Design note on edge weights vs. structure. We have specifies two kinds of
edges with different origins:
  - temporal edges: dense within a modality, weighted by cosine similarity
    w_ij^(k) (Eq. in Sec. 3.3.1) -- a *fixed*, data-dependent weight;
  - heterogeneous edges: connect same-timestep cross-modal pairs,
    "initialize with unit weights" and then get a *learned* attention score
    alpha_ij (Eq. in Sec. 3.3.1).
We implement both edge types inside a single, consistent multi-head graph
attention layer (`DenseGATLayer`): a boolean structural mask says which
pairs may exchange information (dense-within-modality for temporal,
same-timestep-cross-modality for heterogeneous), and an optional additive
`edge_bias` carries the fixed cosine-similarity weight into the attention
logits for temporal edges only (heterogeneous edges get bias 0, matching
their "unit weight" initialisation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODALITIES


def stack_modalities(features: dict, order=MODALITIES) -> torch.Tensor:
    """dict modality -> (B, L, D)  =>  (B, 3L, D)."""
    return torch.cat([features[m] for m in order], dim=1)


def unstack_modalities(nodes: torch.Tensor, L: int, order=MODALITIES) -> dict:
    """(B, 3L, D) -> dict modality -> (B, L, D)."""
    return {m: nodes[:, i * L:(i + 1) * L, :] for i, m in enumerate(order)}


def temporal_structural_mask(L: int, num_modalities: int, device=None) -> torch.Tensor:
    """(3L, 3L) with 1 for same-modality, i != j pairs; 0 elsewhere (dense within-modality graph, Fig. 2a)."""
    N = L * num_modalities
    mask = torch.zeros(N, N, device=device)
    for k in range(num_modalities):
        mask[k * L:(k + 1) * L, k * L:(k + 1) * L] = 1.0
    mask.fill_diagonal_(0.0)
    return mask


def heterogeneous_structural_mask(L: int, num_modalities: int, device=None) -> torch.Tensor:
    """
    (3L, 3L) with 1 iff node i and node j belong to different modalities
    *and* share the same timestep (Sec. 3.3.1, "connect tokens across
    different modalities at the same time step").
    """
    N = L * num_modalities
    idx = torch.arange(N, device=device)
    timestep = idx % L
    modality = idx // L
    same_time = timestep.unsqueeze(0) == timestep.unsqueeze(1)
    diff_modality = modality.unsqueeze(0) != modality.unsqueeze(1)
    return (same_time & diff_modality).float()


def temporal_similarity_bias(nodes: torch.Tensor, L: int) -> torch.Tensor:
    """
    w_ij^(k): cosine similarity between token features, nonzero only within
    each modality's dense block, zero on the diagonal and off-block
    (Eq. in Sec. 3.3.1). nodes: (B, 3L, D) -> (B, 3L, 3L).
    """
    B, N, D = nodes.shape
    num_modalities = N // L
    unit = F.normalize(nodes, dim=-1)
    sim = torch.bmm(unit, unit.transpose(1, 2))
    struct = temporal_structural_mask(L, num_modalities, nodes.device)
    return sim * struct.unsqueeze(0)


class DenseGATLayer(nn.Module):
    """
    Multi-head graph attention over a dense structural mask, with an
    optional additive edge bias (Sec. 3.3.1's alpha_ij; also used as the
    propagation network inside AGC, Sec. 3.3.2, and as the final GCN/GAT
    stack in Algorithm 2, stage 5).

    forward(x, struct_mask, edge_bias=None):
        x:           (B, N, D_in)
        struct_mask: (N, N) or (B, N, N) in {0, 1}; 1 = edge allowed
        edge_bias:   optional (B, N, N) additive bias on the attention
                     logits (e.g. the fixed cosine-similarity weight of a
                     temporal edge); ignored for masked-out entries.
    returns (B, N, D_out).
    """

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 8, dropout: float = 0.1,
                 residual: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim  # each head independently predicts an out_dim vector; heads are averaged
        self.W = nn.Linear(in_dim, num_heads * self.head_dim, bias=False)
        self.a_l = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_r = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_l)
        nn.init.xavier_uniform_(self.a_r)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.residual = residual and in_dim == out_dim
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, struct_mask: torch.Tensor, edge_bias: torch.Tensor = None,
                return_attention: bool = False):
        B, N, _ = x.shape
        H, Dh = self.num_heads, self.head_dim
        x_proj = self.W(x).view(B, N, H, Dh)                        # \tilde x_i^{(n)}, Sec. 3.3.1

        el = torch.einsum("bnhd,hd->bnh", x_proj, self.a_l)         # a_l^T \tilde x_i
        er = torch.einsum("bnhd,hd->bnh", x_proj, self.a_r)         # a_r^T \tilde x_j
        e = self.leaky_relu(el.unsqueeze(2) + er.unsqueeze(1))      # (B, N, N, H)

        if edge_bias is not None:
            e = e + edge_bias.unsqueeze(-1)

        if struct_mask.dim() == 2:
            struct_mask = struct_mask.unsqueeze(0)
        keep = (struct_mask > 0).unsqueeze(-1)                       # (B or 1, N, N, 1)
        e = e.masked_fill(~keep.expand_as(e), float("-inf"))

        # rows with literally no valid neighbour would soft-max to NaN; give
        # such (degenerate) nodes a self-loop so the layer stays well-defined.
        no_neighbours = (~keep.squeeze(-1)).all(dim=2)                # (B or 1, N)
        eye = torch.eye(N, dtype=torch.bool, device=x.device).unsqueeze(0)
        rescue = no_neighbours.unsqueeze(2) & eye
        e = e.masked_fill(rescue.unsqueeze(-1).expand_as(e), 0.0)

        alpha = self.dropout(torch.softmax(e, dim=2))                 # softmax over neighbours j
        out = torch.einsum("bijh,bjhd->bihd", alpha, x_proj).mean(dim=2)  # average across heads
        out = self.out_norm(out + x) if self.residual else self.out_norm(out)
        if return_attention:
            return out, alpha
        return out
