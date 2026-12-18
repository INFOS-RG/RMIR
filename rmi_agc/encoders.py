"""
Modality-specific encoders (Sec. 3.2):
  - Text:   pretrained BERT or a small randomly-initialised
            Transformer fallback operating directly on token ids.
  - Visual: Transformer encoder (paper: 4 layers, 8 attention heads).
  - Audio:  Bidirectional Peephole LSTM (paper: hidden size 256).

Every encoder maps a raw per-modality sequence of arbitrary native length to
a fixed L-timestep sequence of `hidden_dim`-dimensional features, i.e.
(B, T_native, D_native) -> (B, L, hidden_dim), "L is the sequence length after alignment" (Sec. 3.1).
Alignment here uses adaptive average pooling over time -- a simple stand-in
for the forced-alignment / feature-extraction pipelines used to build the
original MIntRec / MIntRec2.0 / MELD-DA features.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings


def _align_to_L(x: torch.Tensor, L: int) -> torch.Tensor:
    """(B, T, D) -> (B, L, D) via adaptive average pooling over time."""
    x = x.transpose(1, 2)                       # (B, D, T)
    x = F.adaptive_avg_pool1d(x, L)              # (B, D, L)
    return x.transpose(1, 2)                     # (B, L, D)


class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TextEncoder(nn.Module):
    """BERT encoder for text (Sec. 3.2, 4.1: 'bert-base-uncased')."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = None
        if cfg.use_pretrained_bert:
            try:
                from transformers import BertModel  # optional dependency
                self.backbone = BertModel.from_pretrained(cfg.bert_model_name)
                enc_dim = self.backbone.config.hidden_size
            except Exception as e:  # pragma: no cover - depends on network/environment
                warnings.warn(
                    f"Could not load pretrained BERT '{cfg.bert_model_name}' ({e}); "
                    "using the randomly initialised fallback Transformer. This is suitable "
                    "for smoke tests, not a pretrained-text reproduction.",
                    RuntimeWarning,
                )
        if self.backbone is None:
            enc_dim = cfg.text_encoder_dim
            self.embedding = nn.Embedding(cfg.raw_text_vocab_size, enc_dim, padding_idx=0)
            self.pos_encoding = _SinusoidalPositionalEncoding(enc_dim, cfg.raw_text_max_len)
            layer = nn.TransformerEncoderLayer(
                d_model=enc_dim, nhead=cfg.text_fallback_heads,
                dim_feedforward=4 * enc_dim, dropout=cfg.dropout, batch_first=True,
            )
            self.fallback = nn.TransformerEncoder(layer, num_layers=cfg.text_fallback_layers)
        self.project = nn.Linear(enc_dim, cfg.hidden_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """input_ids: (B, T_text) [, attention_mask: (B, T_text)] -> (B, L, hidden_dim)."""
        if self.backbone is not None:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        else:
            key_padding_mask = None if attention_mask is None else attention_mask == 0
            x = self.pos_encoding(self.embedding(input_ids))
            out = self.fallback(x, src_key_padding_mask=key_padding_mask)
        return _align_to_L(self.project(out), self.cfg.seq_len)


class VisualEncoder(nn.Module):
    """Transformer encoder for pre-extracted visual features (Sec. 3.2, 4.1)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.raw_visual_dim, cfg.hidden_dim)
        self.pos_encoding = _SinusoidalPositionalEncoding(cfg.hidden_dim, cfg.raw_visual_len)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim, nhead=cfg.visual_num_heads,
            dim_feedforward=4 * cfg.hidden_dim, dropout=cfg.dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.visual_num_layers)

    def forward(self, visual_feats: torch.Tensor) -> torch.Tensor:
        """visual_feats: (B, T_vis, raw_visual_dim) -> (B, L, hidden_dim)."""
        x = self.pos_encoding(self.input_proj(visual_feats))
        return _align_to_L(self.encoder(x), self.cfg.seq_len)


class AudioEncoder(nn.Module):
    """BiPeephole LSTM encoder for pre-extracted acoustic features (Sec. 3.2, 4.1)."""

    def __init__(self, cfg):
        super().__init__()
        from .peephole_lstm import BiPeepholeLSTM
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.raw_audio_dim, cfg.hidden_dim)
        self.lstm = BiPeepholeLSTM(cfg.hidden_dim, cfg.audio_hidden_size)
        self.project = nn.Linear(self.lstm.output_dim, cfg.hidden_dim)

    def forward(self, audio_feats: torch.Tensor) -> torch.Tensor:
        """audio_feats: (B, T_aud, raw_audio_dim) -> (B, L, hidden_dim)."""
        x = self.input_proj(audio_feats)
        return _align_to_L(self.project(self.lstm(x)), self.cfg.seq_len)
