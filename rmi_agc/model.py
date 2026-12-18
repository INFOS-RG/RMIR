"""
Full RMI-AGC model (Fig. 1): modality encoders -> modality-masked training-> heterogeneous-temporal graph -> Adaptive Graph Completion -> adaptive rewiring -> text-interactive fusion -> intent classifier. Mirrors the staged pipeline in Algorithm 2.
"""
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODALITIES
from .encoders import TextEncoder, VisualEncoder, AudioEncoder
from .masking import ModalityMasking
from .agc import AdaptiveGraphCompletion
from .rewiring import AdaptiveRewiring
from .graph_layers import DenseGATLayer
from .fusion import TextInteractiveFusion, IntentClassifier


class RMIAGC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.text_encoder = TextEncoder(cfg)
        self.visual_encoder = VisualEncoder(cfg)
        self.audio_encoder = AudioEncoder(cfg)

        self.masking = ModalityMasking(cfg.hidden_dim)
        self.agc = AdaptiveGraphCompletion(cfg)
        self.rewiring = AdaptiveRewiring(cfg)
        self.final_gnn = nn.ModuleList([
            DenseGATLayer(cfg.hidden_dim, cfg.hidden_dim, cfg.num_gat_heads, dropout=cfg.dropout)
            for _ in range(cfg.num_gcn_layers)
        ])
        self.fusion = TextInteractiveFusion(cfg)
        self.classifier = IntentClassifier(cfg)

    def encode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Raw multimodal input -> per-modality (B, L, hidden_dim) features (Sec. 3.2)."""
        return {
            "text": self.text_encoder(batch["text_input_ids"], batch.get("text_attention_mask")),
            "visual": self.visual_encoder(batch["visual_feats"]),
            "audio": self.audio_encoder(batch["audio_feats"]),
        }

    def forward(self, batch: Dict[str, torch.Tensor], missing: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """
        batch: dict with "text_input_ids" (B,T_text) [, "text_attention_mask"],
               "visual_feats" (B,T_vis,raw_visual_dim), "audio_feats" (B,T_aud,raw_audio_dim).
        missing: optional (B,3) bool availability mask (True=missing). If
               None: a fresh random mask is drawn at rate cfg.missing_rate
               when self.training (Sec. 3.2); otherwise no modality is
               masked (standard full-modality evaluation). Pass an explicit
               mask (see `rmi_agc.masking.ModalityMasking.sample_*`) to
               evaluate a specific missing-modality regime (Sec. 4.1/4.5-4.7).
        returns: dict(logits, z, comp_loss, missing, confidences)
        """
        device = batch["visual_feats"].device
        B = batch["visual_feats"].shape[0]
        ground_truth = self.encode(batch)                                    # dict -> (B, L, D)

        if missing is None:
            missing = (ModalityMasking.sample_random_missing(B, self.cfg.missing_rate, device)
                       if self.training else torch.zeros(B, 3, dtype=torch.bool, device=device))

        masked_features = self.masking(ground_truth, missing)                # dict -> (B, L, D)
        completed, confidences = self.agc(masked_features, missing)

        comp_loss = None
        if bool(missing.any()):
            terms = []
            for i, m in enumerate(MODALITIES):
                sel = missing[:, i]
                if bool(sel.any()):
                    terms.append(F.mse_loss(completed[m][sel], ground_truth[m][sel]))
            if terms:
                comp_loss = torch.stack(terms).mean()                        # L_comp, Sec. 3.5

        # Classification pathway: original (unmasked) features, defensively
        # zeroed for modalities marked missing so no leakage is possible even
        # if the graph-pruning logic downstream were ever changed (Sec. 3.3.3).
        avail_features = {}
        for i, m in enumerate(MODALITIES):
            zero_if_missing = (~missing[:, i]).view(-1, 1, 1).to(ground_truth[m].dtype)
            avail_features[m] = ground_truth[m] * zero_if_missing

        node_feats, rewired_adj, valid = self.rewiring(avail_features, missing)
        h = node_feats
        for layer in self.final_gnn:
            h = layer(h, rewired_adj)
        z = self.fusion(h, valid)
        logits = self.classifier(z)

        return {"logits": logits, "z": z, "comp_loss": comp_loss, "missing": missing,
                "confidences": confidences}
