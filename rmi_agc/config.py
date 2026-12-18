"""
Configuration for RMI-AGC. Default values mirror the hyperparameters
reported in the paper's Implementation Details (Section 4.1).
"""
from dataclasses import dataclass
from typing import Tuple

# Fixed node ordering used everywhere a modality index is needed: the 3L
# graph nodes are laid out as [text_0..text_{L-1}, visual_0..visual_{L-1},
# audio_0..audio_{L-1}].
MODALITIES: Tuple[str, str, str] = ("text", "visual", "audio")


@dataclass
class RMIAGCConfig:
    # ---- sequence / feature dims --------------------------------------
    seq_len: int = 8                 # L: per-modality length after alignment (=> 3L graph nodes)
    num_intent_classes: int = 20     # MIntRec: 20 intent classes (MIntRec2.0: 30, MELD-DA: dialogue acts)

    raw_text_vocab_size: int = 30522        # bert-base-uncased vocab size
    raw_text_max_len: int = 32
    raw_visual_dim: int = 256               # dim of pre-extracted per-frame visual features
    raw_audio_dim: int = 256                # dim of pre-extracted per-frame acoustic features
    raw_visual_len: int = 50
    raw_audio_len: int = 50

    text_encoder_dim: int = 768             # BERT hidden size (bert-base-uncased)
    hidden_dim: int = 256                   # D: shared projected dimension for graph/AGC/fusion

    # ---- modality encoders (Sec. 3.2) ----------------------------------
    use_pretrained_bert: bool = False       # Enable for real-data runs; requires `transformers` + cached/downloadable weights
    bert_model_name: str = "bert-base-uncased"
    text_fallback_layers: int = 4
    text_fallback_heads: int = 8

    visual_num_layers: int = 4              # paper: "Transformer encoder with 4 layers and 8 attention heads"
    visual_num_heads: int = 8

    audio_hidden_size: int = 256            # paper: "BiPeephole LSTM with hidden size 256"

    # ---- modality-masked training (Sec. 3.2) ---------------------------
    missing_rate: float = 0.3               # rho

    # ---- heterogeneous-temporal graph & AGC (Sec. 3.3) -----------------
    num_gat_heads: int = 8
    num_gcn_layers: int = 2                 # paper: "2 GCN layers and 1 GAT layer"; both roles are filled
                                             # here by the same DenseGATLayer, stacked `num_gcn_layers` times
    dropout: float = 0.1

    rewire_alpha: float = 0.2               # K = min(alpha * |V_remaining|, 3 |V_remaining|)
    rewire_theta: float = 0.7               # similarity threshold for auxiliary edges

    # ---- Modality-Consistent Contrastive Learning (Sec. 3.4) -----------
    temperature: float = 0.5                # tau
    lambda_label: float = 0.1
    lambda_entropy: float = 0.05
    weight_infonce_by_entropy: bool = False # see contrastive.py: the paper's prose and its Eq. for
                                             # L_contrast disagree on whether w_i also reweights L_MCCL
                                             # itself; off by default to match the literal equation.

    # ---- total loss (Sec. 3.5) ------------------------------------------
    lambda1: float = 0.5                    # weight on L_contrast
    lambda2: float = 0.3                    # weight on L_comp

    # ---- optimization (Sec. 4.1) -----------------------------------------
    batch_size: int = 16
    lr: float = 2e-5
    weight_decay: float = 0.2

    def modality_raw_dims(self):
        return {"text": self.text_encoder_dim, "visual": self.raw_visual_dim, "audio": self.raw_audio_dim}
