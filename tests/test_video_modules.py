# Smoke tests for video_embed.py, masked_feature_loss.py and feature_contrastive_loss.py.
# Run:  python test_video_modules.py
# Uses a small stand-in for the HOPE block (causal running mean + MLP) so it does not need titans_pytorch.
# If titans_pytorch is installed it also runs the repo's HOPE block through hope_training.pretrain_step.

import sys
from pathlib import Path
import torch
import torch.nn as nn

new_path = str(Path(__file__).resolve().parent.parent / "model_architecture")
sys.path.insert(0, new_path)
from video_embed import VideoEmbedding, VideoEncoder, collate_features, padding_mask, token_presence
from masked_video_loss import pick_hidden_spans, MaskedFeatureLoss
from video_contrastive_loss import FeatureContrastiveLoss
from hope_training import make_pretraining_optimizers, pretrain_step
from video_models import VideoConfig, build_video_encoder
sys.path.remove(new_path)

FV, FA, D = 24, 8, 32
 
 
class StandInHope(nn.Module):
    # Causal running mean + MLP: mixes tokens like a memory would, ignores store_mask. Shape (B, L, D) -> (B, L, D).
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
 
    def forward(self, tokens, store_mask=None):
        steps = torch.arange(1, tokens.shape[1] + 1, device=tokens.device)[None, :, None]
        running = tokens.cumsum(dim=1) / steps
        return self.mlp(torch.cat([tokens, running], dim=-1))
 
 
def make_batch(lengths, max_len=40, audio_missing=()):
    items = []
    for i, n in enumerate(lengths):
        item = torch.randn(n, FV + FA)
        if i in audio_missing:
            item[:, FV:] = 0
        items.append(item)
    return collate_features(items, max_tokens=max_len, train=False)
 
 
def test_embedding():
    torch.manual_seed(0)
    emb = VideoEmbedding(FV, FA, D, max_tokens=64).eval()
    x, vl = make_batch([5, 12, 30], audio_missing=(1,))
    tokens, targets = emb(x, vl)
    assert tokens.shape == (3, x.shape[1] + 1, D)
    assert targets.shape == x.shape and not targets.requires_grad
    # Same video padded to a longer length gives identical real-token embeddings (end-aligned positions)
    short = x[0, -5:][None]
    pad_to_30 = torch.cat([torch.zeros(1, 25, FV + FA), short], dim=1)
    t_a, _ = emb(short, torch.tensor([5]))
    t_b, _ = emb(pad_to_30, torch.tensor([5]))
    assert torch.allclose(t_a[0, -6:], t_b[0, -6:], atol=1e-6), "end alignment broken"
    # Missing audio is detected
    _, has_a = token_presence(x, FV)
    assert not has_a[1].any() and has_a[0, -5:].all()
    # hidden replaces with the mask token
    hidden = torch.zeros(3, x.shape[1], dtype=torch.bool)
    hidden[2, -3:] = True
    t_h, _ = emb(x, vl, hidden)
    pos = emb.positions[-(x.shape[1] + 1):]
    assert torch.allclose(t_h[2, -4:-1] - pos[-4:-1], emb.mask_token.expand(3, -1), atol=1e-6)
    print("embedding ok")
 
 
def test_collate():
    items = [torch.randn(10, 4), torch.randn(300, 4)]
    x, vl = collate_features(items, max_tokens=64, train=True)
    assert x.shape == (2, 64, 4) and vl.tolist() == [10, 64]
    assert (x[0, :54] == 0).all() and torch.equal(x[0, 54:], items[0])
    print("collate ok")
 
 
def test_span_picker():
    torch.manual_seed(0)
    L = 64
    vl = torch.tensor([0, 1, 2, 3, 7, 20, 40, 64])
    fractions = []
    for _ in range(200):
        hidden = pick_hidden_spans(vl, L, ratio=0.4, span_len=(2, 6))
        real = torch.arange(L)[None, :] >= (L - vl)[:, None]
        assert not (hidden & ~real).any(), "hid padding"
        assert not hidden[0].any() and not hidden[1].any()
        for i in range(2, len(vl)):
            h = int(hidden[i].sum())
            assert 1 <= h <= int(vl[i]) - 1, (i, h)
        fractions.append(hidden[-1].float().mean().item())
    mean_fraction = sum(fractions) / len(fractions)
    assert 0.3 < mean_fraction < 0.5, mean_fraction
    # Hidden timesteps come in runs, longer than 1 on average for span_len >= 2
    hidden = pick_hidden_spans(torch.tensor([64]), L, ratio=0.4, span_len=4)[0]
    runs = (hidden.int().diff(prepend=torch.tensor([0])) == 1).sum().item()
    assert hidden.sum().item() / max(runs, 1) >= 3, "spans not contiguous"
    assert not pick_hidden_spans(vl, L, ratio=0.0).any()
    print(f"span picker ok (mean hidden fraction {mean_fraction:.2f})")
 
 
def test_contrastive_augment():
    torch.manual_seed(0)
    loss = FeatureContrastiveLoss(FV, FA, D, modality_dropout=1.0, frame_dropout=0.2)
    x, vl = make_batch([5, 12, 30, 40], max_len=40, audio_missing=(3,))
    xa, la = loss.augment(x, vl)
    assert xa.shape == x.shape and (la <= vl).all() and (la >= torch.minimum(vl, torch.tensor(8))).all()
    L = x.shape[1]
    for i in range(4):
        assert (xa[i, : L - int(la[i])] == 0).all(), "padding not exactly zero"
    has_v, has_a = token_presence(xa, FV)
    # modality_dropout=1.0: every video that has both modalities loses exactly one of them
    for i in range(3):
        assert bool(has_v[i].any()) != bool(has_a[i].any()), f"video {i}: expected exactly one modality left"
    assert has_v[3].any(), "video without audio must keep its visual features"
    # Noise never creates present features in missing slots
    assert not has_a[3].any()
    # Crop is a contiguous slice of the original (no noise/dropout so compare structure)
    clean = FeatureContrastiveLoss(FV, FA, D, noise_ratio=0, feature_dropout=0, modality_dropout=0, frame_dropout=0)
    xc, lc = clean.augment(x, vl)
    for i in range(4):
        n, m = int(vl[i]), int(lc[i])
        orig = x[i, L - n:]
        crop = xc[i, L - m:]
        found = any(torch.equal(orig[s:s + m], crop) for s in range(n - m + 1))
        assert found, "crop is not a contiguous slice"
    print("augment ok")
 
 
def test_losses_backward():
    torch.manual_seed(0)
    enc = VideoEncoder(StandInHope(D), FV, FA, D, max_tokens=64)
    x, vl = make_batch([5, 12, 30, 40, 18, 25])
    masked = MaskedFeatureLoss(FV, FA, D, kind="cosine")
    smooth = MaskedFeatureLoss(FV, FA, D, kind="smooth_l1")
    contrast = FeatureContrastiveLoss(FV, FA, D)
    for name, loss in [("masked-cos", masked), ("masked-sl1", smooth), ("contrastive", contrast)]:
        enc.zero_grad()
        value = loss(enc, x, vl)
        assert torch.isfinite(value), name
        value.backward()
        assert enc.embed.visual_proj.weight.grad is not None and enc.embed.visual_proj.weight.grad.abs().sum() > 0, name
        print(f"{name}: {value.item():.4f}")
    # All-too-short batch must not produce NaN
    tiny, tvl = make_batch([1, 1, 1])
    assert torch.isfinite(masked(enc, tiny, tvl))
    print("losses ok")
 
 
def test_real_hope():
    torch.manual_seed(0)
    config = VideoConfig(dim=D, memory_chunk_size=8, cms_intervals=(1, 2, 4), cms_hidden_dims=(64,),
                         visual_dim=FV, audio_dim=FA, max_tokens=64)
    enc = build_video_encoder(config)
    losses = {
        "masked": MaskedFeatureLoss(FV, FA, D),
        "contrastive": FeatureContrastiveLoss(FV, FA, D),
    }
    main_opt, cms_opt = make_pretraining_optimizers(enc, losses, lr=1e-3, weight_decay=0.0)
    x, vl = make_batch([5, 12, 30, 40, 18, 25])
    for step in range(5):
        values = pretrain_step(enc, losses, x, vl, main_opt, cms_opt)    # no weights= argument in the new repo
    print("real HopeBlock pretrain_step ok", {k: round(float(v), 3) for k, v in values.items()})
    assert enc.tokens(x, vl).shape == (6, x.shape[1] + 1, D)               # what finetune()/Classifier would call
 
 
if __name__ == "__main__":
    test_embedding()
    test_collate()
    test_span_picker()
    test_contrastive_augment()
    test_losses_backward()
    test_real_hope()
    print("ALL PASSED")