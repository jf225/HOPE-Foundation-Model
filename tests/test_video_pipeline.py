# End-to-end test of build_video_dataset.py -> pretrain_video.py -> evaluate_video.py on synthetic features.
# Run:  python test_video_pipeline.py        (a minute or two on CPU, uses a temporary folder)
#
# The fake videos have class-dependent feature means, so a working probe must beat chance, plus deliberate problems:
# ids in the JSON with no .npz, a corrupt .npz, a class absent from training, videos longer than max_tokens, a video
# with no audio.

import sys
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

new_path = str(Path(__file__).resolve().parent.parent / "model_architecture")
sys.path.insert(0, new_path)
import evaluate_video
import pretrain_video
sys.path.remove(new_path)

new_path = str(Path(__file__).resolve().parent.parent / "data" / "eMotions")
sys.path.insert(0, new_path)
import build_video_dataset
from video_data import load_splits
sys.path.remove(new_path)

LABELS = ["Excitation", "Fear", "Neutral", "Relaxation", "Sadness", "Tension"]
FV, FA, DIM, MAX_TOKENS = 24, 8, 32, 32
MODEL = ["--dim", str(DIM), "--cms_intervals", "1,2,4", "--hidden_dims", "48", "--memory_chunk_size", "8",
         "--max_tokens", str(MAX_TOKENS), "--num_workers", "0", "--print_every", "0"]
 
 
def make_data(root, with_testing, seed=0):
    rng = np.random.default_rng(seed)
    feats = root / "feats"
    feats.mkdir()
    class_means = rng.normal(size=(len(LABELS), FV + FA)) * 1.5
    database, n = {}, 0
    # (subset, label counts). Fear never appears in training; Sadness has exactly one training video.
    plan = {"training": {0: 24, 2: 20, 3: 14, 4: 1, 5: 14}, "validation": {0: 6, 1: 2, 2: 5, 3: 4, 5: 4}}
    if with_testing:
        plan["testing"] = {0: 8, 1: 3, 2: 6, 3: 5, 4: 2, 5: 5}
    for subset, counts in plan.items():
        for label, count in counts.items():
            for _ in range(count):
                vid = f"{10000000 + n:08d}"
                n += 1
                T = int(rng.integers(5, 60))                         # some longer than MAX_TOKENS
                visual = rng.normal(size=(T, FV)) + class_means[label, :FV]
                audio = rng.normal(size=(T, FA)) + class_means[label, FV:]
                if n % 7 == 0:
                    audio[:] = 0                                      # no audio track
                np.savez(feats / f"{vid}.npz", visual=visual.astype(np.float16), audio=audio.astype(np.float16),
                         motion=rng.random(T).astype(np.float32), fps=np.float32(30), n_frames=np.int32(T * 30),
                         step=np.float32(1.0), has_audio=np.bool_(n % 7 != 0))
                database[vid] = {"subset": subset, "annotations": {"label": LABELS[label]}}
    ids = sorted(database)
    # the first training video loses its file, the second gets a corrupt one, and one JSON entry never had a file
    train_ids = [v for v in ids if database[v]["subset"] == "training"]
    (feats / f"{train_ids[0]}.npz").unlink()
    bad = np.load(feats / f"{train_ids[1]}.npz")
    np.savez(feats / f"{train_ids[1]}.npz", **{**{k: bad[k] for k in bad.files},
                                                "visual": np.full(bad["visual"].shape, np.nan, dtype=np.float32)})
    database["99999999"] = {"subset": "validation", "annotations": {"label": "Neutral"}}
    spec = root / ("with_testing.json" if with_testing else "no_testing.json")
    spec.write_text(json.dumps({"labels": LABELS, "database": database}))
    return spec, feats
 
 
def build(root, spec, feats, name, *extra):
    out = root / "data" / name
    build_video_dataset.run(build_video_dataset.parse_args(
        ["--json", str(spec), "--feature_dir", str(feats), "--out_dir", str(out), "--max_tokens", str(MAX_TOKENS), *extra]))
    return out, load_splits(out)
 
 
def check_splits(root):
    spec, feats = make_data(root, with_testing=False)
    out, s = build(root, spec, feats, "a")
    ids = s["ids"]
    all_ids = ids["train"] + ids["dev"] + ids["test"]
    assert len(all_ids) == len(set(all_ids)), "splits overlap"
    assert s["subsets"]["test"] == ["validation"] and "carved" in s["subsets"]["dev"]
    assert "99999999" in s["missing"]["test"], s["missing"]
    assert len(s["unusable"]) == 1, s["unusable"]
    missing_train = [v for v in s["missing"]["train"]]
    assert len(missing_train) == 1
    lab = s["label_index"]
    train_classes = sorted({lab[v] for v in ids["train"]})
    assert train_classes == [0, 2, 3, 4, 5], train_classes        # Sadness's single video stays in train
    assert 4 not in {lab[v] for v in ids["dev"]}
    assert ids["dev"] and all(lab[v] in train_classes for v in ids["dev"])
    again = load_splits(build(root, spec, feats, "a2")[0])
    assert again["ids"] == ids, "carving the dev split is not deterministic"
    # statistics come from the train ids only
    z = np.load(out / "stats.npz")
    recs = [np.load(feats / f"{v}.npz") for v in ids["train"]]
    visual = np.concatenate([r["visual"].astype(np.float64) for r in recs])
    assert np.allclose(z["visual_mean"], visual.mean(axis=0), atol=1e-3)
    assert (out / "report.txt").read_text().count("WARNING") >= 1                # Fear is in test but not in train
    print("splits (training+validation JSON) ok")
 
    spec2, feats2 = make_data(root / "b", with_testing=True, seed=1)
    out2, s2 = build(root / "b", spec2, feats2, "b")
    assert s2["subsets"] == {"train": ["training"], "dev": ["validation"], "test": ["testing"]}, s2["subsets"]
    lab2 = s2["label_index"]
    assert {lab2[v] for v in s2["ids"]["test"]} == set(range(6))
    # explicit override: validation as the test split, dev carved from train
    _, s3 = build(root / "b", spec2, feats2, "c", "--test_subsets", "validation", "--dev_subsets")
    assert s3["subsets"]["test"] == ["validation"] and "carved" in s3["subsets"]["dev"]
    try:
        build(root / "b", spec2, feats2, "d", "--test_subsets", "training")
    except ValueError as err:
        assert "more than one split" in str(err)
    else:
        raise AssertionError("overlapping subsets were accepted")
    print("splits (training+validation+testing JSON, overrides, overlap guard) ok")
    return out, out2
 
 
def pretrain(root, data_dir, run, *extra):
    pretrain_video.run(pretrain_video.parse_args(
        ["--run_name", run, "--data_dir", str(data_dir), "--root", str(root), *MODEL, *extra]))
 
 
def check_pretrain(root, data_dir):
    n_train = len(load_splits(data_dir)["ids"]["train"])
    try:
        pretrain(root, data_dir, "toobig", "--epochs", "1", "--batch_size", str(n_train + 1))
    except SystemExit as err:
        assert "larger than" in str(err)
    else:
        raise AssertionError("zero-step guard did not trigger")
 
    pretrain(root, data_dir, "run1", "--epochs", "2", "--batch_size", "8", "--lr", "1e-3")
    rows = list(csv.DictReader(open(root / "runs" / "run1" / "losses.csv")))
    assert [r["epoch"] for r in rows] == ["1", "2"], rows
    for r in rows:
        assert all(np.isfinite(float(r[k])) for k in ("masked", "contrastive", "dev_masked", "dev_contrastive", "dev_total"))
    models = root / "models" / "pretrained"
    assert (models / "run1.pt").exists() and (models / "run1.json").exists() and (models / "run1_best.pt").exists()
 
    # Resume: asking for more epochs continues from epoch 3, it does not restart
    pretrain(root, data_dir, "run1", "--epochs", "3", "--batch_size", "8", "--lr", "1e-3")
    rows = list(csv.DictReader(open(root / "runs" / "run1" / "losses.csv")))
    assert [r["epoch"] for r in rows] == ["1", "2", "3"], rows
 
    # Inverted CMS, one loss only, weighted, visual only
    pretrain(root, data_dir, "inv", "--epochs", "1", "--batch_size", "8", "--visual_only", "--losses", "masked",
             "--loss_weights", "masked=2")
    cfg = json.loads((models / "inv.json").read_text())
    assert cfg["audio_dim"] == 0 and cfg["visual_dim"] == FV
    print("pretrain (zero-step guard, losses.csv, resume, best/last encoders, visual-only) ok")
 
 
def check_evaluate(root, data_dir, tag):
    models = root / "models" / "pretrained"
    common = ["--data_dir", str(data_dir), "--root", str(root), "--num_workers", "0", "--bootstrap", "100"]
    evaluate_video.run(evaluate_video.parse_args(["--encoder", str(models / "run1_best"), *common]))
    evaluate_video.run(evaluate_video.parse_args(["--encoder", str(models / "run1_best"), "--random_init", *common]))
    evaluate_video.run(evaluate_video.parse_args(["--features", "input_mean", "--name", "input_mean", *common]))
    evaluate_video.run(evaluate_video.parse_args(["--encoder", str(models / "run1_best"), "--features", "cls+mean",
                                                  "--stats", "--probes", "logreg", "--name", "stats", *common]))
    evaluate_video.run(evaluate_video.parse_args(["--encoder", str(models / "inv"), "--name", "inv", *common]))
 
    rows = list(csv.DictReader(open(root / "runs" / "probe_results.csv")))
    by = {(r["name"], r["features"], r["probe"]): r for r in rows}
    assert ("run1_best", "cls", "logreg") in by and ("run1_best_random", "mean", "centroid") in by
    assert ("input_mean", "input_mean", "logreg") in by and ("stats", "cls+mean+stats", "logreg") in by
    for r in rows:
        assert 0 <= float(r["accuracy"]) <= 100 and float(r["acc_lo"]) <= float(r["acc_hi"])
    # Features carry the class, so averaging the inputs and a linear probe has to do far better than chance (16.7%)
    assert float(by[("input_mean", "input_mean", "logreg")]["uar"]) > 50, by[("input_mean", "input_mean", "logreg")]
    assert float(by[("input_mean", "input_mean", "majority")]["uar"]) < 40       # always-one-class scores about 1/classes
    # rerunning replaces rows instead of adding them
    n = len(rows)
    evaluate_video.run(evaluate_video.parse_args(["--features", "input_mean", "--name", "input_mean", *common]))
    assert len(list(csv.DictReader(open(root / "runs" / "probe_results.csv")))) == n
    details = json.loads((root / "runs" / "probe" / "input_mean.json").read_text())
    confusion = np.array(details["details"]["input_mean|logreg"]["confusion"])
    assert confusion.sum() == int(by[("input_mean", "input_mean", "logreg")]["n_test"])
    print(f"evaluate ({tag}) ok")
    for r in rows:
        print(f"   {r['name']:12s} {r['features']:16s} {r['probe']:9s} acc {float(r['accuracy']):5.1f}  UAR {float(r['uar']):5.1f}")
 
 
def test_pipeline():
    tmp = Path(tempfile.mkdtemp(prefix="video_pipeline_"))
    try:
        (tmp / "b").mkdir()
        data_a, data_b = check_splits(tmp)
        check_pretrain(tmp, data_a)
        check_evaluate(tmp, data_a, "training+validation JSON")
        # The same trained encoder on the dataset that has a real test split (feature dims match)
        sub = tmp / "b"
        shutil.copytree(tmp / "models", sub / "models")
        check_evaluate(sub, data_b, "training+validation+testing JSON")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
 
 
if __name__ == "__main__":
    test_pipeline()
