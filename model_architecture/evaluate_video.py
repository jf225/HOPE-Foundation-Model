# Tests a pretrained HOPE encoder on eMotions emotion classification WITHOUT changing the encoder, run with
#   python model_architecture/evaluate_video.py --encoder models/pretrained/video_baseline_best
# The encoder is frozen. Every video in train, dev and test is turned into one vector, then a small probe is fit
# on the TRAIN vectors and scored on the TEST vectors. The DEV vectors only choose the probe's regularisation.
#
# Vectors (--features):  cls         the CLS token, the one the repo's classification head reads
#                        mean        average of the real-timestep output tokens
#                        input_mean  average of the standardised INPUT features, no model at all (a control)
# Probes:   logreg    multinomial logistic regression (L-BFGS), L2 strength picked on dev UAR, class-balanced
#           centroid  nearest class mean by cosine similarity, nothing to tune
# Controls worth running next to the pretrained encoder:
#   --encoder ... --random_init       same architecture and seed, no pretraining
#   --features input_mean             does the model add anything over simply averaging the Swin/MFCC features?
# Rows are saved in runs/probe_results.csv (one row per name, features and probe, re-running replaces it) and the
# details (per-class scores, confusion matrices, predictions) in runs/probe/<name>.json and <name>_predictions.npz.
#
# Metrics: accuracy and UAR are percent, F1 is 0-1. UAR (unweighted average recall) and macro-F1 average over the
# classes that actually occur in the test split, hope_metrics.f1_scores would count missing classes as 0.
# Bootstrap intervals resample the test videos.

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from hope_config import pick_device

new_path = str(Path(__file__).resolve().parent.parent)
sys.path.append(new_path)
from data.eMotions.video_data import load_splits, load_standardizers, make_loader, standardize_stats
sys.path.remove(new_path)

from video_models import load_video_encoder

L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


# ---------------------------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def extract(loader, encoder, device, wanted):
    # Returns {name: (n, d) tensor}, labels (n,), stat features (n, 4) and ids, in loader order
    out = {name: [] for name in wanted}
    labels, stats, ids = [], [], []
    if encoder is not None:
        encoder.eval()
    for batch in loader:
        x, valid_length = batch["x"].to(device), batch["valid_length"].to(device)
        length = x.shape[1]
        real = (torch.arange(length, device=device)[None, :] >= (length - valid_length[:, None])).to(x.dtype)
        count = real.sum(dim=1, keepdim=True).clamp(min=1)
        if encoder is not None:
            output, _ = encoder(x, valid_length)
            if "cls" in wanted:
                out["cls"].append(output[:, -1].float().cpu())
            if "mean" in wanted:
                out["mean"].append(((output[:, :-1] * real[..., None]).sum(dim=1) / count).float().cpu())
        if "input_mean" in wanted:
            out["input_mean"].append(((x * real[..., None]).sum(dim=1) / count).cpu())
        labels.append(batch["labels"])
        stats.append(batch["stats"])
        ids += batch["ids"]
    return ({k: torch.cat(v) for k, v in out.items()}, torch.cat(labels).numpy(), torch.cat(stats).numpy(), ids)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------

def confusion(y_true, y_pred, k):
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def scores_from_confusion(conf):
    support, predicted, hits = conf.sum(axis=1), conf.sum(axis=0), np.diag(conf)
    present = support > 0
    recall = hits / np.maximum(support, 1)
    precision = hits / np.maximum(predicted, 1)
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    return {"accuracy": 100 * hits.sum() / conf.sum(), "uar": 100 * recall[present].mean(),
            "macro_f1": f1[present].mean(), "weighted_f1": (f1 * support).sum() / conf.sum(),
            "recall": recall, "precision": precision, "f1": f1, "support": support}


def bootstrap(y_true, y_pred, k, n_resamples, seed):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc, uar = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        s = scores_from_confusion(confusion(y_true[idx], y_pred[idx], k))
        acc.append(s["accuracy"]); uar.append(s["uar"])
    return np.percentile(acc, [2.5, 97.5]), np.percentile(uar, [2.5, 97.5])


# ---------------------------------------------------------------------------------------------
# Probes. Both only ever predict classes that occur in the training split.
# ---------------------------------------------------------------------------------------------

def fit_logreg(x, y, l2, iterations=100):
    present = np.unique(y)
    index = {int(c): i for i, c in enumerate(present)}
    target = torch.tensor([index[int(c)] for c in y])
    k = len(present)
    counts = torch.bincount(target, minlength=k).float()
    class_weight = counts.sum() / (k * counts)                                   # "balanced"
    w = torch.zeros(x.shape[1], k, requires_grad=True)
    b = torch.zeros(k, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ w + b, target, weight=class_weight) + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach(), b.detach(), present


def predict_logreg(model, x):
    w, b, present = model
    return present[(x @ w + b).argmax(dim=1).numpy()]


def fit_centroid(x, y):
    present = np.unique(y)
    x = F.normalize(x, dim=1)
    centroids = torch.stack([x[torch.from_numpy(y == c)].mean(dim=0) for c in present])
    return F.normalize(centroids, dim=1), present


def predict_centroid(model, x):
    centroids, present = model
    return present[(F.normalize(x, dim=1) @ centroids.T).argmax(dim=1).numpy()]


def run_probes(train, dev, test, probes, k):
    # train, dev, test are (x, y) with x already standardised. Returns {probe: (predictions, info)}
    results = {}
    if "majority" in probes:
        majority = np.bincount(train[1], minlength=k).argmax()
        results["majority"] = (np.full(len(test[1]), majority), {"l2": None, "dev_uar": None})
    if "centroid" in probes:
        model = fit_centroid(*train)
        dev_uar = scores_from_confusion(confusion(dev[1], predict_centroid(model, dev[0]), k))["uar"] if len(dev[1]) else None
        results["centroid"] = (predict_centroid(model, test[0]), {"l2": None, "dev_uar": dev_uar})
    if "logreg" in probes:
        best = None
        for l2 in L2_GRID:
            model = fit_logreg(*train, l2)
            dev_uar = (scores_from_confusion(confusion(dev[1], predict_logreg(model, dev[0]), k))["uar"]
                       if len(dev[1]) else 0.0)
            if best is None or dev_uar >= best[0]:                  # ties go to the stronger regularisation
                best = (dev_uar, l2, model)
        results["logreg"] = (predict_logreg(best[2], test[0]), {"l2": best[1], "dev_uar": best[0]})
    return results


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------

def parse_args(argv=None):
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", default=None, help="path without extension, like models/pretrained/video_baseline_best")
    p.add_argument("--random_init", action="store_true", help="same architecture as --encoder, untrained weights")
    p.add_argument("--name", default=None, help="label for the rows, defaults to the encoder's file name")
    p.add_argument("--data_dir", default=str(root / "data" / "emotions"))
    p.add_argument("--root", default=str(root))
    p.add_argument("--feature_dir", default=None)
    p.add_argument("--features", nargs="+", default=["cls", "mean"], choices=["cls", "mean", "cls+mean", "input_mean"])
    p.add_argument("--probes", nargs="+", default=["logreg", "centroid", "majority"],
                   choices=["logreg", "centroid", "majority"])
    p.add_argument("--stats", action="store_true", help="also give the probe the 4 video-level stat features")
    p.add_argument("--visual_only", action="store_true", help="only for --features input_mean without an encoder")
    p.add_argument("--max_tokens", type=int, default=128, help="only used when there is no --encoder")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def run(args):
    root = Path(args.root)
    device = torch.device(pick_device(args.device))
    need_encoder = any(f != "input_mean" for f in args.features)
    if need_encoder and not args.encoder:
        raise SystemExit("--encoder is needed for cls / mean features")

    splits = load_splits(args.data_dir)
    labels = splits["labels"]
    k = len(labels)
    feature_standardizer, stat_standardizer = load_standardizers(Path(args.data_dir) / "stats.npz")

    encoder, tag = None, "input_mean"
    if args.encoder:
        torch.manual_seed(args.seed)
        encoder = load_video_encoder(args.encoder, device, load_weights=not args.random_init)
        tag = "random_init" if args.random_init else "pretrained"
    use_audio = encoder.config.audio_dim > 0 if encoder is not None else not args.visual_only
    max_tokens = encoder.config.max_tokens if encoder is not None else args.max_tokens
    name = args.name or ((Path(args.encoder).name + ("_random" if args.random_init else "")) if args.encoder
                         else "input_mean")

    wanted = {f for f in args.features for f in (f.split("+") if f == "cls+mean" else [f])}
    data = {}
    for split in ("train", "dev", "test"):
        if not splits["ids"][split]:
            data[split] = None
            continue
        loader = make_loader(splits, split, feature_standardizer, use_audio, args.batch_size, max_tokens, train=False,
                             num_workers=args.num_workers, feature_dir=args.feature_dir)
        data[split] = extract(loader, encoder if need_encoder else None, device, wanted)
        print(f"embedded {split}: {len(data[split][1]):,} videos", flush=True)
    if data["test"] is None or data["train"] is None:
        raise SystemExit("train or test split is empty")

    rows, details, predictions = [], {}, {}
    for features in args.features:
        def build(split):
            if data[split] is None:
                return None, np.zeros(0, dtype=int), []
            vectors, y, stats, ids = data[split]
            x = torch.cat([vectors[p] for p in features.split("+")], dim=1) if features == "cls+mean" else vectors[features]
            if args.stats:
                x = torch.cat([x, torch.from_numpy(standardize_stats(stats, stat_standardizer))], dim=1)
            return x, y, ids

        x_train, y_train, _ = build("train")
        x_dev, y_dev, _ = build("dev")
        x_test, y_test, ids_test = build("test")
        mean, std = x_train.mean(dim=0), x_train.std(dim=0).clamp(min=1e-6)
        z = lambda v: None if v is None else (v - mean) / std
        results = run_probes((z(x_train), y_train), (z(x_dev), y_dev) if x_dev is not None else (None, y_dev),
                             (z(x_test), y_test), args.probes, k)

        for probe, (y_pred, info) in results.items():
            conf = confusion(y_test, y_pred, k)
            s = scores_from_confusion(conf)
            (acc_lo, acc_hi), (uar_lo, uar_hi) = bootstrap(y_test, y_pred, k, args.bootstrap, args.seed)
            rows.append({"name": name, "encoder": tag, "features": features + ("+stats" if args.stats else ""),
                         "probe": probe, "l2": info["l2"], "dev_uar": info["dev_uar"], "n_test": len(y_test),
                         "accuracy": s["accuracy"], "acc_lo": acc_lo, "acc_hi": acc_hi, "uar": s["uar"],
                         "uar_lo": uar_lo, "uar_hi": uar_hi, "macro_f1": s["macro_f1"], "weighted_f1": s["weighted_f1"]})
            key = f"{rows[-1]['features']}|{probe}"
            details[key] = {"confusion": conf.tolist(), "per_class": {
                labels[c]: {"support": int(s["support"][c]), "recall": float(s["recall"][c]),
                            "precision": float(s["precision"][c]), "f1": float(s["f1"][c])} for c in range(k)}}
            predictions[key] = y_pred

    # Print and save
    print(f"\n{name} ({tag}), {rows[0]['n_test']} test videos, classes present in test: "
          f"{[labels[c] for c in np.unique(data['test'][1])]}")
    print(f"{'features':16s} {'probe':9s} {'acc':>6s} {'(95% CI)':>15s} {'UAR':>6s} {'(95% CI)':>15s} {'macroF1':>8s} {'wF1':>6s}")
    for r in rows:
        print(f"{r['features']:16s} {r['probe']:9s} {r['accuracy']:6.1f} [{r['acc_lo']:5.1f},{r['acc_hi']:5.1f}] "
              f"{r['uar']:6.1f} [{r['uar_lo']:5.1f},{r['uar_hi']:5.1f}] {r['macro_f1']:8.3f} {r['weighted_f1']:6.3f}")

    out = root / "runs" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"labels": labels, "rows": rows, "details": details}, indent=1,
                                                 default=float))
    np.savez(out / f"{name}_predictions.npz", ids=np.array(data["test"][3]), y_true=data["test"][1],
             **{key.replace("|", "__"): v for key, v in predictions.items()})
    update_csv(root / "runs" / "probe_results.csv", rows)


def update_csv(path, new_rows):
    columns = ["name", "encoder", "features", "probe", "l2", "dev_uar", "n_test", "accuracy", "acc_lo", "acc_hi",
               "uar", "uar_lo", "uar_hi", "macro_f1", "weighted_f1"]
    rows = []
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
    keys = {(r["name"], r["features"], r["probe"]) for r in new_rows}
    rows = [r for r in rows if (r["name"], r["features"], r["probe"]) not in keys]

    def fmt(v):
        return "" if v is None else (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v)

    rows += [{c: fmt(r[c]) for c in columns} for r in new_rows]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(parse_args())
