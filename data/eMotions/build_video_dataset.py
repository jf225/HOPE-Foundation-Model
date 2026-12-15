# Prepares the eMotions features for pretraining and evaluation, run with
#   python model_architecture/build_video_dataset.py --json eMotions.json --feature_dir feats
# Reads the annotation JSON and the .npz files extract_features.py made, then writes in data/eMotions
#   splits.json   the train / dev / test video ids, class indices (from the JSON's "labels" order), feature sizes
#   stats.npz     per-dimension mean and spread from the TRAIN videos only
#   report.txt    what was found, what was dropped and why, class counts per split
# Run it again after changing the split options, it overwrites those three files.

import argparse
from pathlib import Path

import numpy as np

from video_data import (build_splits, candidate_ids, class_table, feature_files, fit_standardizers, load_spec,
                        resolve_subsets, save_splits, scan_features, subset_names)


def parse_args(argv=None):
    root = Path(__file__).resolve().parent.parent       # Overall data folder is one folder up from this file
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", required=True, help="annotation file with labels and the subset of every video")
    p.add_argument("--feature_dir", required=True, help="folder of <video id>.npz files from extract_features.py")
    p.add_argument("--out_dir", default=str(root / "eMotions"))
    p.add_argument("--train_subsets", nargs="+", default=None, help='default: training')
    p.add_argument("--dev_subsets", nargs="*", default=None,
                   help='default: validation if the JSON also has testing, else carve --dev_fraction out of train. '
                        'Pass --dev_subsets with no names to force carving.')
    p.add_argument("--test_subsets", nargs="+", default=None, help='default: testing if present, else validation')
    p.add_argument("--dev_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_tokens", type=int, default=128, help="only used to report how many videos get cut")
    return p.parse_args(argv)


def run(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    labels, database = load_spec(args.json)
    say(f"{len(database):,} videos in the JSON, subsets {subset_names(database)}, labels {labels}")

    # An explicit empty --dev_subsets means "carve it", resolve_subsets reads [] as that
    train_s, dev_s, test_s = resolve_subsets(subset_names(database), args.train_subsets, args.dev_subsets,
                                             args.test_subsets)
    files = feature_files(args.feature_dir)
    wanted, missing = [], {}
    for split, names in (("train", train_s), ("dev", dev_s), ("test", test_s)):
        present, absent = candidate_ids(database, names, files)
        wanted += present
        missing[split] = absent
    say(f"{len(files):,} feature files in {args.feature_dir}; {sum(len(v) for v in missing.values())} listed videos "
        f"have none: " + ", ".join(f"{s} {len(v)}" for s, v in missing.items()))

    say("checking every feature file ...")
    steps, bad, dims, with_audio = scan_features(args.feature_dir, wanted)
    if dims is None:
        raise SystemExit("no usable feature files")
    if bad:
        say(f"{len(bad)} unusable feature files, dropped (first 5): {dict(list(bad.items())[:5])}")
    say(f"feature sizes: visual {dims[0]}, audio {dims[1]}; {with_audio}/{len(steps)} videos have audio")

    splits = build_splits(labels, database, set(steps), args.train_subsets, args.dev_subsets, args.test_subsets,
                          args.dev_fraction, args.seed)
    say(f"splits: train {splits['subsets']['train']}, dev {splits['subsets']['dev']}, test {splits['subsets']['test']}")
    table, warnings = class_table(labels, splits)
    say(table)
    for w in warnings:
        say(f"WARNING {w}")

    lengths = np.array([steps[v] for s in ("train", "dev", "test") for v in splits["ids"][s]])
    say(f"steps per video: median {int(np.median(lengths))}, 95th percentile {int(np.percentile(lengths, 95))}, "
        f"max {int(lengths.max())}; {np.mean(lengths > args.max_tokens):.1%} are over {args.max_tokens} and get cut")

    if not splits["ids"]["train"] or not splits["ids"]["test"]:
        raise SystemExit("train or test split is empty, nothing to write")
    fit_standardizers(args.feature_dir, splits["ids"]["train"], out_dir / "stats.npz")
    extra = {"missing": missing, "unusable": bad, "steps_median": int(np.median(lengths)),
             "options": {k: v for k, v in vars(args).items()}}
    save_splits(out_dir / "splits.json", labels, splits, args.feature_dir, dims, extra)
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    say(f"wrote splits.json, stats.npz and report.txt in {out_dir}")


if __name__ == "__main__":
    run(parse_args())
