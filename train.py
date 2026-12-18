"""Train/evaluate RMI-AGC on synthetic tensors or preprocessed real datasets.

Synthetic smoke test:
    python train.py --dataset synthetic

Real dataset (example):
    python train.py --dataset mintrec --use-pretrained-bert \
        --visual-dim 256 --audio-dim 256 --visual-max-len 50 --audio-max-len 50
"""
import argparse
import time
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rmi_agc.config import RMIAGCConfig
from rmi_agc.model import RMIAGC
from rmi_agc.masking import ModalityMasking
from rmi_agc.losses import compute_total_loss
from rmi_agc.data import (
    MultimodalIntentDataset,
    SyntheticIntentDataset,
    infer_num_classes,
    load_label_descriptions,
    make_label_bank,
    make_random_label_bank,
)


DATASET_DIRS = {
    "mintrec": "MIntRec",
    "mintrec2": "MIntRec2.0",
    "meld-da": "MELD-DA",
}


def parse_args():
    parser = argparse.ArgumentParser(description="RMI-AGC training script")
    parser.add_argument("--dataset", choices=["synthetic", *DATASET_DIRS], default="synthetic",
                        help="Use synthetic smoke-test tensors or one of the preprocessed datasets.")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Dataset folder containing train.pt, val.pt and label_map.json.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=10,
                        help="Only controls the size of the synthetic demo dataset.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Override class count. For real datasets, inferred from label_map.json by default.")
    parser.add_argument("--text-max-len", type=int, default=32)
    parser.add_argument("--text-vocab-size", type=int, default=30522,
                        help="Fallback text embedding vocabulary size (bert-base-uncased: 30522).")
    parser.add_argument("--visual-dim", type=int, default=256)
    parser.add_argument("--audio-dim", type=int, default=256)
    parser.add_argument("--visual-max-len", type=int, default=50)
    parser.add_argument("--audio-max-len", type=int, default=50)
    parser.add_argument("--use-pretrained-bert", action="store_true",
                        help="Load cfg.bert_model_name via transformers (recommended/required for real runs).")
    parser.add_argument("--bert-model-name", type=str, default="bert-base-uncased")
    parser.add_argument("--label-token-file", type=Path, default=None,
                        help="Optional .pt file with tokenized label descriptions: input_ids and optional attention_mask.")
    parser.add_argument("--missing-rate", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def move_to_device(batch, device):
    return {key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in batch.items()}


@torch.no_grad()
def evaluate(model: RMIAGC, loader: DataLoader, device,
             rhos=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    """Accuracy at several random missing-modality rates."""
    was_training = model.training
    model.eval()
    results = {}
    for rho in rhos:
        correct, total = 0, 0
        for batch in loader:
            batch = move_to_device(batch, device)
            labels = batch["label"]
            mask = ModalityMasking.sample_random_missing(labels.shape[0], rho, device)
            logits = model(batch, missing=mask)["logits"]
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.shape[0]
        results[rho] = correct / max(total, 1)
    model.train(was_training)
    return results


def build_label_bank(args, cfg, model, data_dir, device):
    """Encode the real intent names/descriptions once for label-guided loss."""
    if args.dataset == "synthetic":
        return make_random_label_bank(cfg, seed=args.seed).to(device)

    if args.label_token_file is not None:
        token_path = args.label_token_file
        try:
            payload = torch.load(token_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(token_path, map_location="cpu")
        if not isinstance(payload, dict) or "input_ids" not in payload:
            raise ValueError("--label-token-file must contain a dict with 'input_ids' and optional 'attention_mask'.")
        return make_label_bank(
            cfg, text_encoder=model.text_encoder, input_ids=payload["input_ids"],
            attention_mask=payload.get("attention_mask"), device=device,
        ).to(device)

    descriptions = load_label_descriptions(data_dir, cfg.num_intent_classes)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Real-data label embeddings need a tokenizer. Install `transformers`, or provide "
            "--label-token-file with pre-tokenized label descriptions."
        ) from exc
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.bert_model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load tokenizer '{cfg.bert_model_name}'. Check network/cache, or provide "
            "--label-token-file with pre-tokenized label descriptions."
        ) from exc
    return make_label_bank(
        cfg, label_texts=descriptions, text_encoder=model.text_encoder,
        tokenizer=tokenizer, device=device,
    ).to(device)


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    project_root = Path(__file__).resolve().parent

    if args.dataset == "synthetic":
        data_dir = None
        num_classes = args.num_classes or 20
    else:
        if not args.use_pretrained_bert:
            raise ValueError("Real-data training requires --use-pretrained-bert. "
                             "The encoder will still fall back gracefully if BERT cannot be loaded.")
        data_dir = args.data_dir or (project_root / "datasets" / DATASET_DIRS[args.dataset])
        num_classes = args.num_classes or infer_num_classes(data_dir)

    cfg = RMIAGCConfig(
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        num_intent_classes=num_classes,
        raw_text_max_len=args.text_max_len,
        raw_text_vocab_size=args.text_vocab_size,
        raw_visual_dim=args.visual_dim,
        raw_audio_dim=args.audio_dim,
        raw_visual_len=args.visual_max_len,
        raw_audio_len=args.audio_max_len,
        use_pretrained_bert=args.use_pretrained_bert,
        bert_model_name=args.bert_model_name,
        missing_rate=args.missing_rate,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    if args.dataset == "synthetic":
        train_set = SyntheticIntentDataset(cfg, num_samples=args.batch_size * args.steps_per_epoch,
                                           seed=args.seed)
        val_set = SyntheticIntentDataset(cfg, num_samples=args.batch_size * 4, seed=args.seed + 1)
    else:
        train_set = MultimodalIntentDataset(cfg, data_dir, split="train")
        val_set = MultimodalIntentDataset(cfg, data_dir, split="val")

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    model = RMIAGC(cfg).to(device)
    label_bank = build_label_bank(args, cfg, model, data_dir, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"Dataset: {args.dataset} | train={len(train_set)} val={len(val_set)} | "
          f"classes={cfg.num_intent_classes}")
    print(f"RMI-AGC initialised: {n_params:,} parameters "
          f"(hidden_dim={cfg.hidden_dim}, seq_len={cfg.seq_len}, missing_rate={cfg.missing_rate})")
    if args.dataset == "synthetic":
        warnings.warn("Synthetic data and a random label bank are for smoke tests only; "
                      "they do not produce meaningful benchmark accuracy.", UserWarning)

    step = 0
    for epoch in range(args.epochs):
        model.train()
        start = time.time()
        for batch in train_loader:
            batch = move_to_device(batch, device)
            labels = batch["label"]
            view_i = model(batch)
            view_j = model(batch)
            losses = compute_total_loss(view_i, view_j, labels, label_bank, cfg)

            optimizer.zero_grad(set_to_none=True)
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            if step % 5 == 0:
                values = losses.as_dict()
                print(f"epoch {epoch} step {step:4d} | L_total={values['total']:.4f}  "
                      f"L_cls={values['cls']:.4f}  L_contrast={values['contrast']:.4f}  "
                      f"L_comp={values['comp']:.4f}")
            step += 1
        print(f"epoch {epoch} finished in {time.time() - start:.1f}s")

    print("\nEvaluating across missing rates (random missing-modality protocol)...")
    for rho, accuracy in evaluate(model, val_loader, device).items():
        print(f"  rho={rho:.1f}   acc={accuracy:.3f}")


if __name__ == "__main__":
    main()
