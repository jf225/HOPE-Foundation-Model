# Loads the per-video .npz files written by extract_features.py and turns them into batches for VideoEncoder.
#
#   compute_standardizer(feature_dir, train_ids)   per-dimension mean/std, from TRAIN videos only
#   EmotionFeatureDataset                           (T, Fv + Fa) float tensor per video, standardised
#   make_collate(max_tokens, train)                 -> x (B, L, F) front-padded, valid_length (B,), labels, stats, ids
#
# Why standardise at all when VideoEmbedding already LayerNorms each token: the MFCC block is [mean(32), std(32)],
# and c0 (log-energy, roughly -300 .. 0) is orders of magnitude larger than the other coefficients, so a per-token
# LayerNorm alone would be dominated by it. A per-dimension z-score first puts every channel on the same scale.
#
# Missing audio stays EXACTLY zero after standardising (VideoEmbedding treats an all-zero audio slice as missing).

import numpy as np
import torch
from torch.utils.data import Dataset


def load_record(feature_dir, video_id):
    with np.load(f"{feature_dir}/{video_id}.npz") as z:
        return {k: z[k] for k in z.files}


def audio_present(audio):
    return np.any(audio != 0, axis=1)


def compute_standardizer(feature_dir, train_ids, out_path=None):
    # Visual statistics over every step; audio statistics only over steps that have audio.
    sums = {}
    for video_id in train_ids:
        rec = load_record(feature_dir, video_id)
        v = rec["visual"].astype(np.float64)
        a = rec["audio"].astype(np.float64)
        a = a[audio_present(a)]
        for name, x in (("visual", v), ("audio", a)):
            n, s, ss = sums.get(name, (0, 0.0, 0.0))
            sums[name] = (n + x.shape[0], s + x.sum(axis=0), ss + (x ** 2).sum(axis=0))

    stats = {}
    for name, (n, s, ss) in sums.items():
        if n == 0:
            stats[name] = (np.zeros_like(s, dtype=np.float32), np.ones_like(s, dtype=np.float32))
            continue
        mean = s / n
        std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
        stats[name] = (mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32))
    if out_path:
        np.savez(out_path, visual_mean=stats["visual"][0], visual_std=stats["visual"][1],
                 audio_mean=stats["audio"][0], audio_std=stats["audio"][1])
    return stats


def load_standardizer(path):
    with np.load(path) as z:
        return {"visual": (z["visual_mean"], z["visual_std"]), "audio": (z["audio_mean"], z["audio_std"])}


def stat_features(rec):
    # Four video-level numbers for HybridClassificationHead(num_stat_features=4).
    steps = rec["visual"].shape[0]
    motion = rec["motion"].astype(np.float32)
    return np.array([np.log1p(steps), motion.mean(), motion.std(), audio_present(rec["audio"]).mean()], dtype=np.float32)


class EmotionFeatureDataset(Dataset):
    """
    ids        list of video ids (files feature_dir/<id>.npz)
    labels     dict id -> int class index  (None for unlabelled pretraining data)
    standardizer   from compute_standardizer / load_standardizer, or None to skip standardising
    modalities ("visual", "audio"), ("visual",) or ("audio",)  -> use VideoEncoder(visual_dim=..., audio_dim=...) to match
    """

    def __init__(self, feature_dir, ids, labels=None, standardizer=None, modalities=("visual", "audio")):
        if not modalities or any(m not in ("visual", "audio") for m in modalities):
            raise ValueError("modalities must be a non-empty subset of ('visual', 'audio')")
        self.feature_dir, self.ids, self.labels = feature_dir, list(ids), labels
        self.standardizer, self.modalities = standardizer, tuple(modalities)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        video_id = self.ids[i]
        rec = load_record(self.feature_dir, video_id)
        parts = []
        if "visual" in self.modalities:
            v = rec["visual"].astype(np.float32)
            if self.standardizer is not None:
                v = (v - self.standardizer["visual"][0]) / self.standardizer["visual"][1]
            parts.append(v)
        if "audio" in self.modalities:
            a = rec["audio"].astype(np.float32)
            present = audio_present(a)
            if self.standardizer is not None:
                a = (a - self.standardizer["audio"][0]) / self.standardizer["audio"][1]
            parts.append(a * present[:, None])                 # missing steps stay exactly zero
        label = -1 if self.labels is None else int(self.labels[video_id])
        return {"x": torch.from_numpy(np.concatenate(parts, axis=1)), "label": label,
                "stats": torch.from_numpy(stat_features(rec)), "id": video_id}

def fit_to_length(features, max_tokens, train):
    # features: (T, F). Longer than max_tokens: random contiguous window while training,
    # uniform subsample at evaluation (so the whole video is covered deterministically).
    # NOTE: a uniform subsample changes the effective seconds-per-token, which the learned positions
    # cannot know about. If many videos exceed max_tokens, consider also giving the head a log-duration feature.
    steps = features.shape[0]
    if steps > max_tokens:
        if train:
            start = int(torch.randint(0, steps - max_tokens + 1, (1,)))
            features = features[start:start + max_tokens]
        else:
            index = torch.linspace(0, steps - 1, max_tokens).round().long()
            features = features[index]
    return features


def collate_features(batch, max_tokens=128, train=True):
    # batch: list of (T_i, F) tensors, already concatenated [visual | audio] at a shared timestep rate.
    # Returns x (B, L, F) front-padded with zeros, and valid_length (B,), with L = the batch's longest video
    # (capped at max_tokens), so short videos do not pay for a global maximum length.
    fitted = [fit_to_length(item, max_tokens, train) for item in batch]
    length = max(item.shape[0] for item in fitted)
    feat = fitted[0].shape[1]

    x = fitted[0].new_zeros(len(fitted), length, feat)
    valid_length = torch.zeros(len(fitted), dtype=torch.long)
    for i, item in enumerate(fitted):
        x[i, length - item.shape[0]:] = item
        valid_length[i] = item.shape[0]
    return x, valid_length


def make_collate(max_tokens=128, train=True):
    def collate(items):
        x, valid_length = collate_features([it["x"] for it in items], max_tokens=max_tokens, train=train)
        return {"x": x, "valid_length": valid_length,
                "labels": torch.tensor([it["label"] for it in items]),
                "stats": torch.stack([it["stats"] for it in items]),
                "ids": [it["id"] for it in items]}
    return collate
