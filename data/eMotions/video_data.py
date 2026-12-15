# Everything between the eMotions annotation JSON, the per-video .npz files from extract_features.py and the
# DataLoaders the pretraining and evaluation scripts use.
#
# JSON shape:  {"labels": [...], "database": {"<video id>": {"subset": "...", "annotations": {"label": "..."}}}}
#
# Splits. Pretraining and every choice made along the way use train + dev. The test split is only scored at the end.
#   train  subsets default ["training"]
#   test   subsets default ["testing"] if the JSON has one, otherwise ["validation"]
#   dev    subsets default ["validation"] if the JSON has BOTH "testing" and "validation", otherwise a stratified
#          share (dev_fraction) of the training videos is carved out. Pass explicit subset names to override any of them.

import json
import os
from pathlib import Path
import sys

import numpy as np
from torch.utils.data import DataLoader

if sys.path[-1] == str(Path(__file__).resolve().parent.parent.parent):
	from data.eMotions.feature_dataset import (EmotionFeatureDataset, audio_present, compute_standardizer, load_record, make_collate,
                             stat_features)
else:
	from feature_dataset import (EmotionFeatureDataset, audio_present, compute_standardizer, load_record, make_collate, stat_features)

STAT_CLIP = 5.0     # same limit hope_stats.standardize uses


# ---------------------------------------------------------------------------------------------
# JSON and splits
# ---------------------------------------------------------------------------------------------

def load_spec(json_path):
    with open(json_path) as f:
        spec = json.load(f)
    if "labels" not in spec or "database" not in spec:
        raise ValueError(f"{json_path} needs top-level 'labels' and 'database' entries")
    return list(spec["labels"]), spec["database"]


def subset_names(database):
    return sorted({entry["subset"] for entry in database.values()})


def resolve_subsets(available, train=None, dev=None, test=None):
    available = set(available)
    train = list(train) if train else ["training"]
    test = list(test) if test else (["testing"] if "testing" in available else ["validation"])
    if dev is None:
        dev = ["validation"] if {"testing", "validation"} <= available else []
    dev = list(dev)

    groups = {"train": train, "dev": dev, "test": test}
    for group, names in groups.items():
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"{group} subsets {unknown} are not in the JSON, which has {sorted(available)}")
    names = train + dev + test
    if len(set(names)) != len(names):
        raise ValueError(f"a subset is used for more than one split: train {train}, dev {dev}, test {test}")
    return train, dev, test


def feature_files(feature_dir):
    # ids that have a finished .npz (extract_features.py writes <id>.tmp.npz first, those are not finished)
    return {name[:-4] for name in os.listdir(feature_dir) if name.endswith(".npz") and not name.endswith(".tmp.npz")}


def candidate_ids(database, subsets, files):
    present, missing = [], []
    for vid in sorted(v for v, e in database.items() if e["subset"] in subsets):
        (present if vid in files else missing).append(vid)
    return present, missing


def scan_features(feature_dir, ids):
    # Opens every file once. Returns steps per id, the files that cannot be used (and why), the feature sizes
    # and how many videos have any audio.
    steps, bad, dims, with_audio = {}, {}, None, 0
    for vid in ids:
        try:
            rec = load_record(feature_dir, vid)
            visual, audio = rec["visual"], rec["audio"]
            if visual.ndim != 2 or audio.ndim != 2 or visual.shape[0] != audio.shape[0] or visual.shape[0] < 1:
                raise ValueError(f"bad shapes {visual.shape} {audio.shape}")
            if not (np.isfinite(visual.astype(np.float32)).all() and np.isfinite(audio.astype(np.float32)).all()):
                raise ValueError("non-finite values")
            size = (int(visual.shape[1]), int(audio.shape[1]))
            if dims is None:
                dims = size
            elif size != dims:
                raise ValueError(f"feature sizes {size} differ from the first file's {dims}")
            steps[vid] = int(visual.shape[0])
            with_audio += bool(audio_present(audio).any())
        except Exception as err:
            bad[vid] = f"{type(err).__name__}: {err}"
    return steps, bad, dims, with_audio


def build_splits(labels, database, usable, train_subsets=None, dev_subsets=None, test_subsets=None,
                 dev_fraction=0.1, seed=0):
    """
    usable: set of ids with a good feature file.
    Returns {"ids": {"train", "dev", "test"}, "label_index": {id: int}, "dropped": {split: [ids]},
             "subsets": {"train": [...], "dev": [...] or "carved from train", "test": [...]}}
    """
    label_index = {name: i for i, name in enumerate(labels)}
    train_s, dev_s, test_s = resolve_subsets(subset_names(database), train_subsets, dev_subsets, test_subsets)

    ids, dropped = {}, {}
    for split, names in (("train", train_s), ("dev", dev_s), ("test", test_s)):
        ids[split], dropped[split] = candidate_ids(database, names, usable)

    # Labels for every id that is kept
    label_of = {}
    for split, split_ids in ids.items():
        for vid in split_ids:
            name = database[vid].get("annotations", {}).get("label")
            if name is None:
                raise ValueError(f"video {vid} (subset {database[vid]['subset']}) has no annotations.label")
            if name not in label_index:
                raise ValueError(f"video {vid} has label {name!r}, which is not in labels {labels}")
            label_of[vid] = label_index[name]

    # No dev subset: carve a stratified share out of the training videos
    if not dev_s:
        rng = np.random.default_rng(seed)
        by_class = {}
        for vid in ids["train"]:
            by_class.setdefault(label_of[vid], []).append(vid)
        dev_ids = []
        for c in sorted(by_class):
            members = sorted(by_class[c])
            if len(members) < 2:
                continue                                    # a class with one video stays in train
            n_dev = min(max(1, int(round(dev_fraction * len(members)))), len(members) - 1)
            dev_ids += [members[i] for i in rng.permutation(len(members))[:n_dev]]
        dev_set = set(dev_ids)
        ids["train"] = [v for v in ids["train"] if v not in dev_set]
        ids["dev"] = sorted(dev_set)

    return {"ids": ids, "label_index": label_of, "dropped": dropped,
            "subsets": {"train": train_s, "dev": dev_s or f"carved from train ({dev_fraction:.0%}, stratified)",
                        "test": test_s}}


def class_table(labels, splits):
    # Plain-text table of videos per class and split, with warnings for classes that cannot be evaluated
    label_of = splits["label_index"]
    counts = {s: np.bincount([label_of[v] for v in ids], minlength=len(labels)) for s, ids in splits["ids"].items()}
    width = max(len(name) for name in labels)
    lines = [f"{'class':{width}s} {'train':>7s} {'dev':>7s} {'test':>7s}"]
    for c, name in enumerate(labels):
        lines.append(f"{name:{width}s} {counts['train'][c]:7d} {counts['dev'][c]:7d} {counts['test'][c]:7d}")
    lines.append(f"{'total':{width}s} {sum(counts['train']):7d} {sum(counts['dev']):7d} {sum(counts['test']):7d}")
    warnings = []
    for c, name in enumerate(labels):
        if counts["train"][c] == 0 and counts["test"][c] > 0:
            warnings.append(f"{name}: in test but never in train, it can never be predicted")
        elif counts["train"][c] == 0 and counts["test"][c] == 0:
            warnings.append(f"{name}: in no split, metrics ignore it")
        elif counts["test"][c] == 0:
            warnings.append(f"{name}: not in the test split, metrics ignore it")
        elif counts["test"][c] < 10:
            warnings.append(f"{name}: only {counts['test'][c]} test videos, its per-class numbers will be noisy")
    return "\n".join(lines), warnings


def save_splits(path, labels, splits, feature_dir, dims, extra=None):
    out = {"labels": labels, "feature_dir": str(Path(feature_dir).resolve()),
           "feature_dims": {"visual": dims[0], "audio": dims[1]}, **splits}
    if extra:
        out.update(extra)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def load_splits(data_dir):
    with open(Path(data_dir) / "splits.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------
# Standardising
# ---------------------------------------------------------------------------------------------

def fit_standardizers(feature_dir, train_ids, out_path):
    # Per-dimension mean/std for the visual and audio features, and for the 4 video-level stat features.
    # Always from training videos only.
    stdz = compute_standardizer(feature_dir, train_ids)
    stats = np.stack([stat_features(load_record(feature_dir, v)) for v in train_ids])
    std = stats.std(axis=0)
    std[std == 0] = 1.0
    np.savez(out_path, visual_mean=stdz["visual"][0], visual_std=stdz["visual"][1],
             audio_mean=stdz["audio"][0], audio_std=stdz["audio"][1], stat_mean=stats.mean(axis=0), stat_std=std)


def load_standardizers(path):
    with np.load(path) as z:
        feature = {"visual": (z["visual_mean"], z["visual_std"]), "audio": (z["audio_mean"], z["audio_std"])}
        stat = (z["stat_mean"], z["stat_std"])
    return feature, stat


def standardize_stats(stats, stat_standardizer):
    mean, std = stat_standardizer
    return np.clip((np.asarray(stats) - mean) / std, -STAT_CLIP, STAT_CLIP).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------------

def make_loader(splits, split, feature_standardizer, use_audio, batch_size, max_tokens, train,
                num_workers=0, feature_dir=None, shuffle=None, drop_last=False):
    """
    train=True  random window for videos longer than max_tokens (augmentation), for pretraining
    train=False uniform subsample for them, deterministic, for dev loss and evaluation
    """
    ids = splits["ids"][split]
    labels = {v: splits["label_index"][v] for v in ids}
    dataset = EmotionFeatureDataset(feature_dir or splits["feature_dir"], ids, labels, feature_standardizer,
                                    modalities=("visual", "audio") if use_audio else ("visual",))
    return DataLoader(dataset, batch_size=batch_size, shuffle=train if shuffle is None else shuffle,
                      drop_last=drop_last, num_workers=num_workers, collate_fn=make_collate(max_tokens, train))
    # Workers restart every epoch on purpose, so seeding each epoch (as hope_training.pretrain does) also fixes the
    # random crops and a resumed run behaves like one that was never stopped
