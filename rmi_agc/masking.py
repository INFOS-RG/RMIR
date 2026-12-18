"""
Modality-masked training (Sec. 3.2) and the three missing-modality
evaluation patterns from Sec. 4.1 / Fig. 7 (single-modality / random /
structured missing).
"""
from typing import Dict
import torch
import torch.nn as nn

from .config import MODALITIES


class ModalityMasking(nn.Module):
    """
    Replaces a modality's features with a learnable [MASK] token (Sec. 3.2,
    Eq. for \tilde F_k) and fuses in a modality-availability embedding
    (Sec. 3.2: "a modality availability embedding that encodes which
    modalities are present. This embedding is concatenated with the
    feature representations before subsequent processing").
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mask_tokens = nn.ParameterDict({
            m: nn.Parameter(torch.randn(hidden_dim) * 0.02) for m in MODALITIES
        })
        self.availability_embedding = nn.Embedding(2, hidden_dim)  # 0=missing, 1=present
        self.avail_proj = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, features: Dict[str, torch.Tensor], missing: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        features: dict modality -> (B, L, D) encoder outputs (the "ground truth").
        missing:  (B, 3) bool, True where that modality is dropped for that
                  sample; columns ordered as `MODALITIES`.
        returns:  dict modality -> (B, L, D), [MASK] substituted for missing
                  modalities and availability information fused in for all.
        """
        out = {}
        for idx, m in enumerate(MODALITIES):
            feat = features[m]
            B, L, D = feat.shape
            is_missing = missing[:, idx].view(B, 1, 1).to(feat.dtype)
            mask_tok = self.mask_tokens[m].view(1, 1, D).expand(B, L, D)
            masked_feat = feat * (1 - is_missing) + mask_tok * is_missing

            avail_idx = (~missing[:, idx]).long().view(B, 1).expand(B, L)
            avail_emb = self.availability_embedding(avail_idx)
            out[m] = self.avail_proj(torch.cat([masked_feat, avail_emb], dim=-1))
        return out

    @staticmethod
    def sample_random_missing(batch_size: int, rho: float, device=None) -> torch.Tensor:
        """Each modality dropped independently w.p. rho (Sec. 3.2, Sec. 4.1)."""
        return torch.rand(batch_size, len(MODALITIES), device=device) < rho

    @staticmethod
    def sample_single_missing(batch_size: int, modality: str, device=None) -> torch.Tensor:
        """One fixed modality missing for every sample (Sec. 4.1 / Fig. 7, left panel)."""
        mask = torch.zeros(batch_size, len(MODALITIES), dtype=torch.bool, device=device)
        mask[:, MODALITIES.index(modality)] = True
        return mask

    @staticmethod
    def sample_structured_missing(batch_size: int, device=None) -> torch.Tensor:
        """
        Rule-based pattern (Sec. 4.1 / Fig. 7, right panel): "audio missing
        whenever visual is present". Visual is always present under this
        rule, text is always present, and audio is therefore always absent.
        """
        mask = torch.zeros(batch_size, len(MODALITIES), dtype=torch.bool, device=device)
        mask[:, MODALITIES.index("audio")] = True
        return mask
