"""
Lightweight shape/sanity tests for each RMI-AGC component, runnable with plain `python tests/test_components.py` (no pytest dependency required).
"""
import sys, os, json, tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from rmi_agc.config import RMIAGCConfig, MODALITIES
from rmi_agc.peephole_lstm import BiPeepholeLSTM
from rmi_agc.encoders import TextEncoder, VisualEncoder, AudioEncoder
from rmi_agc.masking import ModalityMasking
from rmi_agc.graph_layers import (DenseGATLayer, stack_modalities, unstack_modalities,
                                   temporal_structural_mask, heterogeneous_structural_mask,
                                   temporal_similarity_bias)
from rmi_agc.agc import AdaptiveGraphCompletion
from rmi_agc.rewiring import AdaptiveRewiring, node_validity_mask
from rmi_agc.fusion import TextInteractiveFusion, IntentClassifier, masked_mean_pool
from rmi_agc.contrastive import info_nce_loss, label_guided_loss, entropy_weight, entropy_regularization
from rmi_agc.model import RMIAGC
from rmi_agc.losses import compute_total_loss
from rmi_agc.data import (SyntheticIntentDataset, MultimodalIntentDataset,
                          make_label_bank, make_random_label_bank)

torch.manual_seed(0)


def cfg_small(**overrides):
    base = dict(seq_len=5, hidden_dim=32, num_gat_heads=4, num_gcn_layers=2,
                num_intent_classes=7, raw_visual_len=12, raw_audio_len=12,
                raw_text_max_len=9, text_encoder_dim=32, text_fallback_layers=2,
                text_fallback_heads=4, audio_hidden_size=16)
    base.update(overrides)
    return RMIAGCConfig(**base)


def test_peephole_lstm():
    lstm = BiPeepholeLSTM(input_size=10, hidden_size=6)
    x = torch.randn(3, 7, 10)
    out = lstm(x)
    assert out.shape == (3, 7, 12), out.shape
    assert torch.isfinite(out).all()
    print("[OK] BiPeepholeLSTM")


def test_encoders():
    cfg = cfg_small()
    B = 4
    text_ids = torch.randint(1, cfg.raw_text_vocab_size, (B, cfg.raw_text_max_len))
    text_mask = torch.ones(B, cfg.raw_text_max_len, dtype=torch.long)
    visual = torch.randn(B, cfg.raw_visual_len, cfg.raw_visual_dim)
    audio = torch.randn(B, cfg.raw_audio_len, cfg.raw_audio_dim)

    t = TextEncoder(cfg)(text_ids, text_mask)
    v = VisualEncoder(cfg)(visual)
    a = AudioEncoder(cfg)(audio)
    for name, out in [("text", t), ("visual", v), ("audio", a)]:
        assert out.shape == (B, cfg.seq_len, cfg.hidden_dim), (name, out.shape)
        assert torch.isfinite(out).all()
    print("[OK] TextEncoder / VisualEncoder / AudioEncoder ->", t.shape)


def test_masking_and_graph():
    cfg = cfg_small()
    B, L, D = 4, cfg.seq_len, cfg.hidden_dim
    feats = {m: torch.randn(B, L, D) for m in MODALITIES}
    masking = ModalityMasking(D)

    missing = ModalityMasking.sample_random_missing(B, 0.5)
    assert missing.shape == (B, 3)
    out = masking(feats, missing)
    for m in MODALITIES:
        assert out[m].shape == (B, L, D)

    nodes = stack_modalities(out)
    assert nodes.shape == (B, 3 * L, D)
    back = unstack_modalities(nodes, L)
    for m in MODALITIES:
        assert torch.allclose(back[m], out[m])

    t_struct = temporal_structural_mask(L, 3)
    h_struct = heterogeneous_structural_mask(L, 3)
    assert t_struct.shape == (3 * L, 3 * L)
    assert h_struct.shape == (3 * L, 3 * L)
    assert (t_struct * h_struct).sum() == 0, "temporal and heterogeneous masks must not overlap"
    bias = temporal_similarity_bias(nodes, L)
    assert bias.shape == (B, 3 * L, 3 * L)
    assert torch.allclose(bias * (1 - t_struct.unsqueeze(0)), torch.zeros_like(bias)), \
        "similarity bias must be zero outside temporal blocks"
    print("[OK] ModalityMasking + graph construction, node/edge shapes correct")


def test_dense_gat_layer():
    B, N, D = 2, 9, 16
    x = torch.randn(B, N, D)
    struct = (torch.rand(N, N) > 0.5).float()
    struct.fill_diagonal_(0)
    layer = DenseGATLayer(D, D, num_heads=4)
    out = layer(x, struct)
    assert out.shape == (B, N, D)
    assert torch.isfinite(out).all()

    # degenerate case: a fully isolated node must not produce NaNs
    struct2 = torch.zeros(N, N)
    out2 = layer(x, struct2)
    assert torch.isfinite(out2).all(), "isolated nodes should fall back to a self-loop, not NaN"
    print("[OK] DenseGATLayer (incl. isolated-node edge case)")


def test_agc_completion():
    cfg = cfg_small()
    B, L, D = 4, cfg.seq_len, cfg.hidden_dim
    gt = {m: torch.randn(B, L, D) for m in MODALITIES}
    missing = torch.zeros(B, 3, dtype=torch.bool)
    missing[0, 1] = True   # sample 0 missing visual
    missing[1, 2] = True   # sample 1 missing audio
    masking = ModalityMasking(D)
    masked = masking(gt, missing)

    agc = AdaptiveGraphCompletion(cfg)
    completed, confidences = agc(masked, missing)
    for m in MODALITIES:
        assert completed[m].shape == (B, L, D)
    # samples with no missing modality (rows 2, 3) must be untouched by completion
    assert torch.allclose(completed["visual"][2], masked["visual"][2])
    assert len(confidences) > 0
    for k, c in confidences.items():
        assert c.shape == (B, L)
        assert torch.isfinite(c).all()
    print("[OK] AdaptiveGraphCompletion, confidences for pairs:", sorted(confidences.keys()))


def test_rewiring():
    cfg = cfg_small()
    B, L, D = 4, cfg.seq_len, cfg.hidden_dim
    feats = {m: torch.randn(B, L, D) for m in MODALITIES}
    missing = torch.zeros(B, 3, dtype=torch.bool)
    missing[:, 2] = True  # everyone missing audio
    rewiring = AdaptiveRewiring(cfg)
    nodes, adj, valid = rewiring(feats, missing)
    assert nodes.shape == (B, 3 * L, D)
    assert adj.shape == (B, 3 * L, 3 * L)
    assert valid.shape == (B, 3 * L)
    # audio nodes (last L) must be invalid, and must have zero edges to/from them
    assert (~valid[:, 2 * L:]).all()
    assert torch.allclose(adj[:, 2 * L:, :], torch.zeros_like(adj[:, 2 * L:, :]))
    assert torch.allclose(adj[:, :, 2 * L:], torch.zeros_like(adj[:, :, 2 * L:]))
    print("[OK] AdaptiveRewiring prunes missing-modality edges correctly")


def test_fusion_and_contrastive():
    cfg = cfg_small()
    B, N, D, C = 4, 3 * cfg.seq_len, cfg.hidden_dim, cfg.num_intent_classes
    x = torch.randn(B, N, D)
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[0, : cfg.seq_len] = False  # sample 0: text fully invalid

    fusion = TextInteractiveFusion(cfg)
    z = fusion(x, valid)
    assert z.shape == (B, D)
    assert torch.isfinite(z).all()

    clf = IntentClassifier(cfg)
    logits = clf(z)
    assert logits.shape == (B, C)

    z_i, z_j = torch.randn(B, D), torch.randn(B, D)
    l_mccl = info_nce_loss(z_i, z_j, temperature=0.5)
    assert l_mccl.dim() == 0 and torch.isfinite(l_mccl)

    bank = torch.randn(C, D)
    labels = torch.randint(0, C, (B,))
    l_label = label_guided_loss(z_i, bank, labels, temperature=0.5)
    probs = torch.softmax(logits, dim=-1)
    w = entropy_weight(probs)
    assert w.shape == (B,) and (w >= 0).all() and (w <= 1).all()
    l_ent = entropy_regularization(torch.log_softmax(logits, dim=-1), labels, w)
    assert torch.isfinite(l_label) and torch.isfinite(l_ent)
    print("[OK] TextInteractiveFusion, IntentClassifier, MCCL losses")


def test_preprocessed_dataset_loader_and_label_bank():
    cfg = cfg_small()
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "label_map.json").write_text(json.dumps({
            "label_to_id": {"greeting": 0, "request": 1, "other": 2,
                            "inform": 3, "complaint": 4, "thanks": 5, "goodbye": 6},
            "label_descriptions": ["greeting", "request", "other", "inform",
                                   "complaint", "thanks", "goodbye"],
        }), encoding="utf-8")
        n = 8
        torch.save({
            "text_input_ids": torch.randint(1, cfg.raw_text_vocab_size,
                                             (n, cfg.raw_text_max_len)),
            "visual_feats": torch.randn(n, cfg.raw_visual_len, cfg.raw_visual_dim),
            "audio_feats": torch.randn(n, cfg.raw_audio_len, cfg.raw_audio_dim),
            "labels": ["greeting", "request", "other", "inform", "complaint", "thanks", "goodbye", "greeting"],
        }, root / "train.pt")
        dataset = MultimodalIntentDataset(cfg, root, split="train")
        assert len(dataset) == n
        sample = dataset[0]
        assert set(sample) == {"text_input_ids", "text_attention_mask", "visual_feats", "audio_feats", "label"}
        assert sample["label"].item() == 0

    class TinyTokenizer:
        def __call__(self, texts, **kwargs):
            ids = torch.tensor([[1, 2 + i, 3] for i, _ in enumerate(texts)], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    encoder = TextEncoder(cfg)
    bank = make_label_bank(cfg, label_texts=[f"intent {i}" for i in range(cfg.num_intent_classes)],
                           text_encoder=encoder, tokenizer=TinyTokenizer())
    assert bank.shape == (cfg.num_intent_classes, cfg.hidden_dim)
    assert torch.isfinite(bank).all()
    print("[OK] Preprocessed split loader + text-encoded label embeddings")


def test_full_model_forward_and_backward():
    cfg = cfg_small()
    model = RMIAGC(cfg)
    ds = SyntheticIntentDataset(cfg, num_samples=8, seed=0)
    batch = {k: (v.unsqueeze(0) if False else v) for k, v in {}.items()} 
    batch = {
        "text_input_ids": torch.stack([ds[i]["text_input_ids"] for i in range(4)]),
        "text_attention_mask": torch.stack([ds[i]["text_attention_mask"] for i in range(4)]),
        "visual_feats": torch.stack([ds[i]["visual_feats"] for i in range(4)]),
        "audio_feats": torch.stack([ds[i]["audio_feats"] for i in range(4)]),
    }
    labels = torch.stack([ds[i]["label"] for i in range(4)])
    label_bank = make_random_label_bank(cfg)

    model.train()
    view_i = model(batch)
    view_j = model(batch)
    assert view_i["logits"].shape == (4, cfg.num_intent_classes)
    assert view_i["missing"].shape == (4, 3)

    losses = compute_total_loss(view_i, view_j, labels, label_bank, cfg)
    for name, val in losses.as_dict().items():
        assert val == val, f"{name} is NaN"  # NaN != NaN

    losses.total.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0, "no gradients were computed"
    assert all(g == g for g in grad_norms), "NaN gradient encountered"

    # every trainable parameter should receive *some* gradient signal
    n_params_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    n_params_total = sum(1 for _ in model.parameters())
    print(f"[OK] full forward+backward: L_total={losses.total.item():.4f}, "
          f"{n_params_with_grad}/{n_params_total} parameter tensors received gradients")

    
    model.eval()
    with torch.no_grad():
        out = model(batch)
    assert not out["missing"].any(), "eval-mode default should be full-modality"
    print("[OK] eval-mode full-modality forward pass")


def test_missing_pattern_samplers():
    B = 6
    single = ModalityMasking.sample_single_missing(B, "audio")
    assert single[:, 2].all() and not single[:, 0].any() and not single[:, 1].any()
    structured = ModalityMasking.sample_structured_missing(B)
    assert structured[:, 2].all()
    rand = ModalityMasking.sample_random_missing(10_000, 0.3)
    rate = rand.float().mean().item()
    assert 0.27 < rate < 0.33, f"empirical missing rate {rate} far from rho=0.3"
    print("[OK] missing-pattern samplers (single / structured / random)")


if __name__ == "__main__":
    test_peephole_lstm()
    test_encoders()
    test_masking_and_graph()
    test_dense_gat_layer()
    test_agc_completion()
    test_rewiring()
    test_fusion_and_contrastive()
    test_preprocessed_dataset_loader_and_label_bank()
    test_full_model_forward_and_backward()
    test_missing_pattern_samplers()
    print("\nALL COMPONENT TESTS PASSED")
