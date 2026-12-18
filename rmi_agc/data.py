"""

Dataset utilities for synthetic smoke tests and preprocessed real data.

"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import torch
from torch.utils.data import Dataset


class SyntheticIntentDataset(Dataset):
    """Random tensors for unit tests and pipeline smoke tests only."""

    def __init__(self, cfg, num_samples: int = 256, seed: Optional[int] = 0):
        self.cfg = cfg
        self.num_samples = num_samples
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        self.text_ids = torch.randint(1, cfg.raw_text_vocab_size,
                                      (num_samples, cfg.raw_text_max_len), generator=g)
        self.text_mask = torch.ones(num_samples, cfg.raw_text_max_len, dtype=torch.long)
        self.visual = torch.randn(num_samples, cfg.raw_visual_len, cfg.raw_visual_dim, generator=g)
        self.audio = torch.randn(num_samples, cfg.raw_audio_len, cfg.raw_audio_dim, generator=g)
        self.labels = torch.randint(0, cfg.num_intent_classes, (num_samples,), generator=g)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        return {
            "text_input_ids": self.text_ids[idx],
            "text_attention_mask": self.text_mask[idx],
            "visual_feats": self.visual[idx],
            "audio_feats": self.audio[idx],
            "label": self.labels[idx],
        }


def _load_split_file(path: Path) -> Mapping[str, object]:
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth"}:
        # preprocessing pipeline and therefore must be trusted inputs.
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  
            payload = torch.load(path, map_location="cpu")
    elif suffix == ".npz":
        try:
            import numpy as np
        except ImportError as exc:  
            raise ImportError("Loading .npz datasets requires numpy. Install it with `pip install numpy`.") from exc
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files}
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}' for {path.name}; use .pt, .pth or .npz.")

    if not isinstance(payload, Mapping):
        raise TypeError(f"{path} must contain a mapping/dictionary of batched tensors or arrays.")
    return payload


def _to_tensor(value, name: str) -> torch.Tensor:
    try:
        return value if torch.is_tensor(value) else torch.as_tensor(value)
    except Exception as exc:
        raise TypeError(f"Dataset field '{name}' cannot be converted to a tensor: {exc}") from exc


class MultimodalIntentDataset(Dataset):
    """Load one preprocessed MIntRec/MIntRec2.0/MELD-DA split.

    Args:
        cfg: ``RMIAGCConfig``. Feature dimensions and maximum sequence lengths
            are checked against this configuration.
        data_dir: Directory containing ``<split>.pt`` (or .pth/.npz) and an
            optional ``label_map.json``.
        split: Commonly ``train``, ``val`` or ``test``.
        label_to_id: Optional explicit mapping for string-valued labels. When
            omitted, ``label_map.json`` is used.

    Each item returns the four model input fields consumed by
    ``RMIAGC.encode()`` plus the integer ``label`` used by the losses.
    """

    FILE_EXTENSIONS = (".pt", ".pth", ".npz")

    def __init__(self, cfg, data_dir: Union[str, Path], split: str = "train",
                 label_to_id: Optional[Mapping[str, int]] = None):
        self.cfg = cfg
        source = Path(data_dir).expanduser()
        if source.is_file():
            split_path = source
            self.data_dir = source.parent
        else:
            self.data_dir = source
            split_path = next((source / f"{split}{ext}" for ext in self.FILE_EXTENSIONS
                               if (source / f"{split}{ext}").is_file()), None)
            if split_path is None:
                expected = ", ".join(f"{split}{ext}" for ext in self.FILE_EXTENSIONS)
                raise FileNotFoundError(
                    f"No '{split}' split found in {source}. Expected one of: {expected}. "
                    "See README.md, 'Preprocessed dataset file format'."
                )

        payload = _load_split_file(split_path)
        required = ("text_input_ids", "visual_feats", "audio_feats")
        missing = [key for key in required if key not in payload]
        label_key = "labels" if "labels" in payload else "label" if "label" in payload else None
        if label_key is None:
            missing.append("labels (or label)")
        if missing:
            raise KeyError(f"{split_path} is missing required dataset fields: {', '.join(missing)}")

        self.text_ids = _to_tensor(payload["text_input_ids"], "text_input_ids").long()
        self.visual = _to_tensor(payload["visual_feats"], "visual_feats").float()
        self.audio = _to_tensor(payload["audio_feats"], "audio_feats").float()
        labels_value = payload[label_key]
        try:
            labels_raw = _to_tensor(labels_value, label_key)
        except TypeError:
            # NumPy unicode/byte arrays and Python string lists are valid class
            # labels, but cannot be represented by a PyTorch numeric tensor.
            labels_raw = labels_value

        if self.text_ids.ndim != 2:
            raise ValueError(f"text_input_ids must have shape [N, T], got {tuple(self.text_ids.shape)}")
        if self.visual.ndim != 3:
            raise ValueError(f"visual_feats must have shape [N, T_visual, D_visual], got {tuple(self.visual.shape)}")
        if self.audio.ndim != 3:
            raise ValueError(f"audio_feats must have shape [N, T_audio, D_audio], got {tuple(self.audio.shape)}")

        n = self.text_ids.shape[0]
        if n == 0:
            raise ValueError(f"Dataset split {split_path} is empty.")
        for name, tensor in (("visual_feats", self.visual), ("audio_feats", self.audio)):
            if tensor.shape[0] != n:
                raise ValueError(f"{name} has {tensor.shape[0]} samples; expected {n} from text_input_ids.")
        label_count = labels_raw.shape[0] if torch.is_tensor(labels_raw) else len(labels_raw)
        if label_count != n:
            raise ValueError(f"{label_key} has {label_count} samples; expected {n} from text_input_ids.")

        if "text_attention_mask" in payload:
            self.text_mask = _to_tensor(payload["text_attention_mask"], "text_attention_mask").long()
            if self.text_mask.shape != self.text_ids.shape:
                raise ValueError("text_attention_mask must have the same [N, T] shape as text_input_ids.")
        else:
            self.text_mask = (self.text_ids != 0).long()

        if self.text_ids.shape[1] == 0 or self.visual.shape[1] == 0 or self.audio.shape[1] == 0:
            raise ValueError("Text, visual, and audio sequences must each contain at least one timestep.")
        if self.text_ids.shape[1] > cfg.raw_text_max_len:
            raise ValueError(f"Text sequence length {self.text_ids.shape[1]} exceeds cfg.raw_text_max_len="
                             f"{cfg.raw_text_max_len}.")
        if self.visual.shape[1] > cfg.raw_visual_len:
            raise ValueError(f"Visual sequence length {self.visual.shape[1]} exceeds cfg.raw_visual_len="
                             f"{cfg.raw_visual_len}.")
        if self.audio.shape[1] > cfg.raw_audio_len:
            raise ValueError(f"Audio sequence length {self.audio.shape[1]} exceeds cfg.raw_audio_len="
                             f"{cfg.raw_audio_len}.")
        if self.visual.shape[2] != cfg.raw_visual_dim:
            raise ValueError(f"visual_feats feature dimension is {self.visual.shape[2]}, but "
                             f"cfg.raw_visual_dim={cfg.raw_visual_dim}.")
        if self.audio.shape[2] != cfg.raw_audio_dim:
            raise ValueError(f"audio_feats feature dimension is {self.audio.shape[2]}, but "
                             f"cfg.raw_audio_dim={cfg.raw_audio_dim}.")

        if torch.is_tensor(labels_raw) and (labels_raw.dtype.is_floating_point or labels_raw.dtype in {
                torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}):
            if labels_raw.dtype.is_floating_point and not torch.equal(labels_raw, labels_raw.round()):
                raise ValueError("Numeric class labels must be integer-valued.")
            self.labels = labels_raw.long().view(-1)
        else:
            mapping = dict(label_to_id) if label_to_id is not None else self._read_label_mapping()
            if mapping is None:
                raise ValueError(
                    "String labels require label_to_id or a label_map.json containing "
                    "a 'label_to_id' object."
                )
            raw_names = labels_raw.view(-1).tolist() if torch.is_tensor(labels_raw) else list(labels_raw)
            names = [str(x) for x in raw_names]
            unknown = sorted(set(names) - set(mapping))
            if unknown:
                raise ValueError(f"Labels not present in label_to_id mapping: {unknown[:10]}")
            self.labels = torch.tensor([int(mapping[name]) for name in names], dtype=torch.long)

        if self.labels.min().item() < 0 or self.labels.max().item() >= cfg.num_intent_classes:
            raise ValueError("Labels must be integer class IDs in [0, cfg.num_intent_classes). "
                             f"Observed range [{self.labels.min().item()}, {self.labels.max().item()}], "
                             f"configured classes={cfg.num_intent_classes}.")
        for name, tensor in (("text_input_ids", self.text_ids), ("visual_feats", self.visual),
                             ("audio_feats", self.audio)):
            if not torch.isfinite(tensor.float()).all():
                raise ValueError(f"{name} contains NaN or infinite values.")

        self.split_path = split_path

    def _read_label_mapping(self):
        metadata_path = self.data_dir / "label_map.json"
        if not metadata_path.is_file():
            return None
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        mapping = metadata.get("label_to_id")
        if not isinstance(mapping, dict):
            raise ValueError(f"{metadata_path} must contain a 'label_to_id' object.")
        return {str(name): int(index) for name, index in mapping.items()}

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        return {
            "text_input_ids": self.text_ids[idx],
            "text_attention_mask": self.text_mask[idx],
            "visual_feats": self.visual[idx],
            "audio_feats": self.audio[idx],
            "label": self.labels[idx],
        }



def infer_num_classes(data_dir: Union[str, Path]) -> int:
    """Infer class count from ``label_map.json`` for CLI configuration."""
    path = Path(data_dir).expanduser() / "label_map.json"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot infer class count: {path} does not exist.")
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    mapping = metadata.get("label_to_id")
    descriptions = metadata.get("label_descriptions")
    if isinstance(mapping, dict) and mapping:
        ids = sorted(int(value) for value in mapping.values())
        if ids != list(range(len(ids))):
            raise ValueError("label_to_id values must be contiguous class IDs starting at zero.")
        return len(ids)
    if isinstance(descriptions, list) and descriptions:
        return len(descriptions)
    if isinstance(descriptions, dict) and descriptions:
        return len(descriptions)
    raise ValueError(f"{path} must define label_to_id or label_descriptions.")


def load_label_descriptions(data_dir: Union[str, Path], num_classes: int) -> Sequence[str]:
    """Return label descriptions in class-ID order from ``label_map.json``.

    ``label_descriptions`` may be a list ordered by class ID, a mapping keyed
    by label name (using ``label_to_id``), or a mapping keyed by numeric ID.
    If descriptions are omitted, label names themselves are used with a
    warning; richer natural-language descriptions are recommended.
    """
    path = Path(data_dir).expanduser() / "label_map.json"
    if not path.is_file():
        raise FileNotFoundError(f"Real-data training requires {path} with label names/descriptions.")
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    mapping = metadata.get("label_to_id", {})
    descriptions = metadata.get("label_descriptions")
    if isinstance(descriptions, list):
        if len(descriptions) != num_classes:
            raise ValueError(f"label_descriptions has {len(descriptions)} entries; expected {num_classes}.")
        return [str(item) for item in descriptions]

    if isinstance(descriptions, dict):
        ordered = [None] * num_classes
        for key, value in descriptions.items():
            class_id = int(key) if str(key).isdigit() else mapping.get(key)
            if class_id is None:
                continue
            class_id = int(class_id)
            if 0 <= class_id < num_classes:
                ordered[class_id] = str(value)
        if all(item is not None for item in ordered):
            return ordered
        raise ValueError("label_descriptions must provide one description for every class ID.")

    if isinstance(mapping, dict) and mapping:
        ordered_names = [None] * num_classes
        for name, class_id in mapping.items():
            class_id = int(class_id)
            if 0 <= class_id < num_classes:
                ordered_names[class_id] = str(name)
        if all(item is not None for item in ordered_names):
            warnings.warn("label_descriptions is absent; using class names as label text. Add natural-language "
                          "descriptions to label_map.json for stronger label embeddings.", UserWarning)
            return ordered_names
    raise ValueError("label_map.json must contain label_descriptions or a complete label_to_id mapping.")


def make_label_bank(cfg, label_texts: Optional[Sequence[str]] = None,
                    text_encoder: Optional[torch.nn.Module] = None, tokenizer=None,
                    *, input_ids: Optional[torch.Tensor] = None,
                    attention_mask: Optional[torch.Tensor] = None,
                    device: Optional[Union[str, torch.device]] = None,
                    max_length: Optional[int] = None) -> torch.Tensor:
    """Encode one real text description per class into ``(C, hidden_dim)``.

    Pass either ``label_texts`` plus a compatible tokenizer, or already
    tokenized ``input_ids`` (and optionally ``attention_mask``). The supplied
    ``text_encoder`` is typically ``model.text_encoder``. Encoding is performed
    once without gradients and the encoder's prior train/eval state is restored.
    No random placeholder is created when required inputs are missing.
    """
    if text_encoder is None:
        raise ValueError("make_label_bank requires text_encoder=model.text_encoder.")
    if input_ids is None:
        if label_texts is None or tokenizer is None:
            raise ValueError("Pass label_texts and tokenizer, or pre-tokenized input_ids.")
        if len(label_texts) != cfg.num_intent_classes:
            raise ValueError(f"Expected {cfg.num_intent_classes} label descriptions, got {len(label_texts)}.")
        tokenized = tokenizer(
            list(label_texts), padding=True, truncation=True,
            max_length=max_length or cfg.raw_text_max_len, return_tensors="pt",
        )
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized.get("attention_mask")
    else:
        input_ids = _to_tensor(input_ids, "label_input_ids").long()
        if attention_mask is not None:
            attention_mask = _to_tensor(attention_mask, "label_attention_mask").long()

    if input_ids.ndim != 2 or input_ids.shape[0] != cfg.num_intent_classes or input_ids.shape[1] == 0:
        raise ValueError(f"Label input_ids must have shape [{cfg.num_intent_classes}, T] with T > 0.")
    if input_ids.shape[1] > cfg.raw_text_max_len:
        raise ValueError(f"Label token sequence length {input_ids.shape[1]} exceeds "
                         f"cfg.raw_text_max_len={cfg.raw_text_max_len}.")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("Label attention_mask must have the same shape as label input_ids.")

    try:
        encoder_device = next(text_encoder.parameters()).device
    except StopIteration:
        encoder_device = torch.device(device or "cpu")
    target_device = torch.device(device) if device is not None else encoder_device
    input_ids = input_ids.to(target_device)
    attention_mask = attention_mask.to(target_device) if attention_mask is not None else None

    was_training = text_encoder.training
    text_encoder.eval()
    try:
        with torch.no_grad():
            # Encode each description at its own unpadded length. This prevents
            # batch padding from diluting short label descriptions during pooling.
            vectors = []
            for row in range(input_ids.shape[0]):
                if attention_mask is None:
                    valid_length = input_ids.shape[1]
                else:
                    valid_length = int(attention_mask[row].sum().item())
                if valid_length < 1:
                    raise ValueError(f"Label description at class ID {row} has no unmasked tokens.")
                row_ids = input_ids[row:row + 1, :valid_length]
                row_mask = torch.ones_like(row_ids)
                sequence_embeddings = text_encoder(row_ids, row_mask)
                vectors.append(sequence_embeddings.mean(dim=1))
            bank = torch.cat(vectors, dim=0)
    finally:
        text_encoder.train(was_training)
    if bank.shape != (cfg.num_intent_classes, cfg.hidden_dim):
        raise RuntimeError(f"Text encoder produced label bank shape {tuple(bank.shape)}; expected "
                           f"({cfg.num_intent_classes}, {cfg.hidden_dim}).")
    return bank.detach()


def make_random_label_bank(cfg, seed: Optional[int] = 0) -> torch.Tensor:
    
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.randn(cfg.num_intent_classes, cfg.hidden_dim, generator=generator)
