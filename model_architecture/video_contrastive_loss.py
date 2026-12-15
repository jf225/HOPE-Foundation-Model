# Contrastive pretraining for video features: the counterpart of contrastive_loss.py.
# Two augmented views of each video are built in FEATURE space (x is (B, L, Fv + Fa), front-padded),
# both go through the encoder, and the CLS outputs of the same video are pulled together (symmetric InfoNCE).
#
# Augmentations, applied in this order to every view:
#   1. temporal crop        keep a random contiguous window of 50-100% of the real timesteps, re-front-padded
#   2. feature noise        Gaussian, scaled by each video's own per-feature std (like the time-series version)
#   3. feature dropout      element-wise, rescaled
#   4. modality dropout     with probability modality_dropout, zero the audio OR the visual features of the
#                           whole video (never both, and only if the other modality is actually present)
#   5. frame dropout        zero a few timesteps entirely (both modalities)
# Zeroed features are read by VideoEmbedding as "missing" and replaced by learned missing-modality embeddings,
# so 4 and 5 need no extra plumbing. Noise (2) is only added where a modality is present, so it never turns a
# missing modality into a present one.
#
# Caveat: videos of the same class in the batch are treated as negatives (false negatives). With 6 classes and
# 42% of videos labelled Excitation this is substantial; the effect is worth ablating against a larger
# temperature or a supervised-contrastive variant later.

import torch
import torch.nn as nn
import torch.nn.functional as F

from video_embed import token_presence


class FeatureContrastiveLoss(nn.Module):
    """
    Called as loss(encoder, x, valid_length); returns one scalar InfoNCE loss.

    encoder(x, valid_length, hidden=None) must return (output, targets) with the CLS token LAST in output.
    """

    def __init__(
        self,
        visual_dim,
        audio_dim=0,
        embed_dim=128,
        projection_dim=128,        # None = use the CLS output directly (like contrastive_loss.py)
        temperature=0.1,
        min_crop=0.5,
        min_tokens=8,              # never crop a video below this many timesteps (or below its own length)
        noise_ratio=0.1,
        feature_dropout=0.1,
        modality_dropout=0.3,
        frame_dropout=0.1,
    ):
        super().__init__()
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.temperature = temperature
        self.min_crop = min_crop
        self.min_tokens = min_tokens
        self.noise_ratio = noise_ratio
        self.feature_dropout = feature_dropout
        self.modality_dropout = modality_dropout if audio_dim > 0 else 0.0
        self.frame_dropout = frame_dropout

        # Small projection head, as in SimCLR. Trained alongside the encoder; thrown away afterwards.
        if projection_dim is None:
            self.projector = nn.Identity()
        else:
            self.projector = nn.Sequential(
                nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.Linear(embed_dim, projection_dim)
            )

    @torch.no_grad()
    def augment(self, x, valid_length):
        """
        x: (B, L, F) front-padded, valid_length: (B,). Returns (x_aug, new_valid_length).
        """
        batch, length, feat = x.shape
        device = x.device
        n = valid_length
        positions = torch.arange(length, device=device)[None, :]

        # 1. Temporal crop: keep m of the n real timesteps, starting at a random offset ---------------
        fraction = torch.empty(batch, device=device).uniform_(self.min_crop, 1.0)
        floor = torch.clamp(n, max=self.min_tokens)                              # keep short videos whole
        m = torch.maximum((n.float() * fraction).round().long(), floor)
        m = torch.minimum(m, n)
        start = (torch.rand(batch, device=device) * (n - m + 1).float()).long()
        start = torch.minimum(start, n - m)                                      # guard the rand()==1 edge

        new_real = positions >= (length - m)[:, None]                            # (B, L)
        source = (length - n + start)[:, None] + (positions - (length - m)[:, None])
        source = source.clamp(0, length - 1)
        x = x.gather(1, source[:, :, None].expand(-1, -1, feat))
        x = torch.where(new_real[:, :, None], x, torch.zeros_like(x))            # padding stays exactly zero

        has_visual, has_audio = token_presence(x, self.visual_dim)
        is_visual_dim = torch.arange(feat, device=device) < self.visual_dim      # (F,)
        present = torch.where(is_visual_dim[None, None, :], has_visual[:, :, None], has_audio[:, :, None])

        # 2. Feature noise, scaled by this video's own per-feature spread -----------------------------
        if self.noise_ratio > 0:
            real = (new_real & (has_visual | has_audio)).to(x.dtype)[:, :, None]
            count = real.sum(dim=1, keepdim=True).clamp_min(1)
            mean = (x * real).sum(dim=1, keepdim=True) / count
            std = torch.sqrt((((x - mean) ** 2) * real).sum(dim=1, keepdim=True) / count)
            x = x + torch.randn_like(x) * (self.noise_ratio * std) * present

        # 3. Feature dropout (rescaled) ----------------------------------------------------------------
        if self.feature_dropout > 0:
            keep = (torch.rand_like(x) >= self.feature_dropout).to(x.dtype)
            x = x * keep / (1.0 - self.feature_dropout)

        # 4. Modality dropout: one modality for the whole video, never both --------------------------
        if self.modality_dropout > 0:
            both = has_visual.any(dim=1) & has_audio.any(dim=1)                  # (B,) both modalities exist
            draw = torch.rand(batch, device=device)
            drop_audio = (draw < self.modality_dropout / 2) & both
            drop_visual = (draw >= self.modality_dropout / 2) & (draw < self.modality_dropout) & both
            x = x.masked_fill(drop_visual[:, None, None] & is_visual_dim[None, None, :], 0.0)
            x = x.masked_fill(drop_audio[:, None, None] & ~is_visual_dim[None, None, :], 0.0)

        # 5. Frame dropout: zero whole real timesteps ---------------------------------------------------
        if self.frame_dropout > 0:
            drop = (torch.rand(batch, length, device=device) < self.frame_dropout) & new_real
            x = x.masked_fill(drop[:, :, None], 0.0)

        return x, m

    def forward(self, encoder, x, valid_length):
        batch = x.size(0)
        if batch < 2:
            raise ValueError("Contrastive loss requires at least 2 videos in a batch to provide negative examples.")

        x1, length1 = self.augment(x, valid_length)
        x2, length2 = self.augment(x, valid_length)

        # One encoder pass over both views (same weights, one larger batch)
        output, _ = encoder(torch.cat([x1, x2], dim=0), torch.cat([length1, length2], dim=0), hidden=None)

        # CLS token is appended at the end by the embedding layer
        z = F.normalize(self.projector(output[:, -1, :]).float(), dim=1)
        similarities = z @ z.T / self.temperature

        # Exclude self-similarity
        self_mask = torch.eye(2 * batch, dtype=torch.bool, device=x.device)
        similarities = similarities.masked_fill(self_mask, float("-inf"))

        # z[i] matches z[i + batch] and vice versa
        targets = torch.cat([
            torch.arange(batch, 2 * batch, device=x.device),
            torch.arange(batch, device=x.device),
        ])
        return F.cross_entropy(similarities, targets)
