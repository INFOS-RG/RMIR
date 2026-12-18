# RMI-AGC — PyTorch implementation

A PyTorch implementation of **RMI-AGC** (*Robust Multimodal Intent Recognition with Adaptive Graph Completion for Missing Modalities*). The repository contains the model, training/evaluation entry point, tests, and a loader for preprocessed MIntRec, MIntRec2.0, and MELD-DA features. Dataset contents are intentionally not included; the corresponding directories are committed as empty placeholders.
All benchmark datasets used in this study are publicly available and could be downloaded alongside the released code for reproducability[MIntRec:https://github.com/thuiar/MIntRec; MIntRec2.0 https://github.com/thuiar/MIntRec2.0}; MELD https://affective-meld.github.io; also it could be downloaded directly via https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz or https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz]


## Repository layout

```text
rmi_agc_impl/
├── datasets/
│   ├── MIntRec/       # upload train/val/test feature files here
│   ├── MIntRec2.0/    # upload train/val/test feature files here
│   └── MELD-DA/       # upload train/val/test feature files here
├── rmi_agc/
│   ├── data.py        # synthetic test data + preprocessed-data loader
│   ├── encoders.py    # BERT/fallback text, visual Transformer, audio LSTM
│   ├── model.py       # RMI-AGC end-to-end model
│   └── ...
├── tests/
│   └── test_components.py
├── train.py
├── requirements.txt
├── requirements-real.txt
└── README.md
```

## Installation

For the core model and tests:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

For real-data training with pretrained BERT and text tokenization:

```bash
pip install -r requirements-real.txt
```

`transformers` downloads `bert-base-uncased` the first time it is used unless the model is already cached locally. `TextEncoder` attempts to load the configured pretrained model and emits a warning before falling back to a randomly initialized Transformer if loading fails. The fallback keeps the code runnable for offline smoke tests; it is **not equivalent to pretrained BERT** and should not be used when reporting pretrained-BERT benchmark results. If the tokenizer cannot be downloaded or loaded, supply pre-tokenized label descriptions with
`--label-token-file` (format below).

## Run tests and a smoke test

```bash
python tests/test_components.py
python train.py --dataset synthetic
```

The synthetic path uses random input features, random class labels, and a random label bank. It verifies that forward/backward training works; its accuracy is not a meaningful measure of intent recognition.

## Preprocessed dataset file format

The loader expects one file per split directly inside the selected dataset folder. The recommended format is a PyTorch dictionary saved with `torch.save`:

```text
datasets/MIntRec/
├── train.pt
├── val.pt
├── test.pt                 # optional for this training script
└── label_map.json
```

`train.pt` and `val.pt` must contain a **batched mapping** with these fields:

| Field | Shape | Type | Description |
|---|---|---|---|
| `text_input_ids` | `[N, T_text]` | integer | Token IDs produced by the tokenizer used with BERT. |
| `text_attention_mask` | `[N, T_text]` | integer, optional | `1` for valid tokens and `0` for padding. If absent, the loader derives it from `text_input_ids != 0`. |
| `visual_feats` | `[N, T_visual, D_visual]` | float | Pre-extracted visual feature sequence. |
| `audio_feats` | `[N, T_audio, D_audio]` | float | Pre-extracted audio feature sequence. |
| `labels` or `label` | `[N]` | integer or string | Class ID, or class name resolvable through `label_map.json`. |

The text, visual, and audio dimensions must be consistent within each split so the default PyTorch `DataLoader` can batch samples. Pad sequences to a consistent length during preprocessing. Set the corresponding `--*-max-len` and `--*-dim` arguments to match the uploaded tensors. The loader checks feature dimensions, sequence-length limits, sample counts, finite values, and class-ID range before
training.

`.pth` and `.npz` split files are also supported. `.npz` loading requires NumPy. For `.npz`, use the same field names and store numeric label IDs or Unicode string labels (object arrays are not loaded).

### Label mapping and descriptions

Every real dataset directory must include `label_map.json`. Class IDs must be contiguous and start at zero. A recommended file looks like this:

```json
{
  "label_to_id": {
    "greeting": 0,
    "request": 1,
    "inform": 2
  },
  "label_descriptions": {
    "greeting": "The speaker greets or welcomes another person.",
    "request": "The speaker asks someone to do something or provide information.",
    "inform": "The speaker provides information or states a fact."
  }
}
```

The example labels above are illustrative only. Replace them with the exact classes and definitions for the dataset/version being used. `label_to_id` maps string labels in the split files to integer targets. Numeric labels in split files are treated as IDs directly. `label_descriptions` may be a mapping keyed by class name or numeric class ID, or a list ordered by class ID. If descriptions are omitted, the loader can use class names, but natural-language descriptions are recommended for the label-guided contrastive objective.

### Dataset directories

The repository creates these directories for data inclusion:

- `datasets/MIntRec/`
- `datasets/MIntRec2.0/`
- `datasets/MELD-DA/`

Place `train.pt` and `val.pt` (and optionally `test.pt`) plus `label_map.json` in the folder for the dataset you want to run. Raw source media and preprocessing scripts are not required by this loader; it consumes the preprocessed tensors described above.

## Train on a real dataset

Example for MIntRec:

```bash
python train.py \
  --dataset mintrec \
  --use-pretrained-bert \
  --batch-size 16 \
  --epochs 10 \
  --text-max-len 32 \
  --visual-dim 256 --visual-max-len 50 \
  --audio-dim 256 --audio-max-len 50
```

Choose the dataset with `--dataset mintrec`, `--dataset mintrec2`, or `--dataset meld-da`. The default directories are respectively
`datasets/MIntRec`, `datasets/MIntRec2.0`, and `datasets/MELD-DA`. Override the location with `--data-dir /path/to/preprocessed/dataset`. The number of classes is inferred from `label_map.json`; use `--num-classes` only when you need to override it. Set the visual/audio feature dimensions and maximum sequence lengths to the actual uploaded arrays; the example values above are not assumptions about every feature extractor. For a non-default tokenizer/model, also set `--bert-model-name` and, when the fallback encoder may be used, `--text-vocab-size` to that tokenizer's vocabulary size.

The script trains on `train.pt`, evaluates on `val.pt`, and reports accuracy under several simulated missing-modality rates. A `test.pt` file is accepted by the data loader for use in custom evaluation scripts but is not automatically run by the reference training script.

## Data loader API

The model interface `MultimodalIntentDataset` returns the four input fields used by `RMIAGC.encode()` plus the target `label` used by training:

```python
from torch.utils.data import DataLoader
from rmi_agc.config import RMIAGCConfig
from rmi_agc.data import MultimodalIntentDataset

cfg = RMIAGCConfig(
    num_intent_classes=3,
    use_pretrained_bert=True,
    raw_visual_dim=256,
    raw_audio_dim=256,
    raw_visual_len=50,
    raw_audio_len=50,
    raw_text_max_len=32,
)
train_set = MultimodalIntentDataset(cfg, "datasets/MIntRec", split="train")
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
```

`RMIAGC.encode()` still consumes `text_input_ids`, optional `text_attention_mask`, `visual_feats`, and `audio_feats`. The loader additionally returns `label`; no changes to the encoder/model/graph/fusion pipeline are required when switching from synthetic data to data in this format.

## Real intent-label embeddings

The label-guided contrastive loss uses one vector per class. The previous random placeholder is no longer the default real-data API. `make_label_bank` encodes the label descriptions using the same `TextEncoder` used by the model, then returns a fixed `[num_intent_classes, hidden_dim]` tensor:

```python
from transformers import AutoTokenizer
from rmi_agc.data import load_label_descriptions, make_label_bank

label_texts = load_label_descriptions("datasets/MIntRec", cfg.num_intent_classes)
tokenizer = AutoTokenizer.from_pretrained(cfg.bert_model_name)
label_bank = make_label_bank(
    cfg,
    label_texts=label_texts,
    text_encoder=model.text_encoder,
    tokenizer=tokenizer,
    device=device,
)
```

This is computed once, without gradients, and the text encoder's prior train/eval state is restored. You can instead pass pre-tokenized descriptions using `input_ids` and `attention_mask`. For the CLI, `--label-token-file` accepts a trusted `.pt` dictionary containing `input_ids` shaped `[C, T_label]` and an optional `attention_mask` of the same shape. Keep the rows in class-ID order.

`make_random_label_bank` is retained only for synthetic tests and smoke runs; do not use it for real experiments.

## Paper section → code map

| Paper section | Implementation |
|---|---|
| 3.1 | Problem formulation and modality availability mask: `config.py`, `masking.py` |
| 3.2 | Modality encoders and masked training: `encoders.py`, `peephole_lstm.py`, `masking.py` |
| 3.3.1 | Heterogeneous-temporal graph: `graph_layers.py` |
| 3.3.2 | Adaptive Graph Completion: `agc.py` |
| 3.3.3 | Adaptive Graph Rewiring: `rewiring.py` |
| 3.4 | Modality-Consistent Contrastive Learning: `contrastive.py` |
| 3.5 | Combined training objective: `losses.py` |
| Fig. 1 / Algorithm 2 | End-to-end model and text-interactive fusion: `model.py`, `fusion.py` |

## Tests

`tests/test_components.py` checks the individual encoders, graph construction, AGC completion, rewiring, fusion and losses, a full forward/backward pass, the preprocessed split loader (including string labels), and text-derived label embeddings. The tests do not require downloading BERT or the benchmark datasets.
