# Fine-tunes the pretrained encoders on every UCR dataset and compares the results with KairosHope
# Run with python model_architecture/finetune.py
# head_type "plain" reads only the CLS token, "stats" also reads the statistical features
# Results go in runs/<encoder name> or runs/stat_head/<encoder name>, and anything already there is skipped


import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from hope_config import FinetuneConfig, pick_device
from hope_models import load_encoder, save_classifier
from hope_data import load_classification_data
from hope_metrics import accuracy, f1_scores
from hope_stats import load_stat_features, standardize
from hope_training import finetune, predict_classes


# Settings
# Models in models/pretrained, results go in runs/ under the same name
encoder_names = ["adaptive_gating/adaptive", "adaptive_gating/adaptive_inverted",
                 "adaptive_gating/baseline_more", "adaptive_gating/inverted_more"]
head_type = "plain"                        # "plain" or "stats"
finetune_config = FinetuneConfig()
seeds = [0, 1, 2]
datasets = None                            # None runs every dataset, or a list like ["GunPoint", "Coffee"]
save_models = False                        # saves every fine-tuned model in models/finetuned

# KairosHope's Table 5: test accuracy in percent and F1 for each dataset
paper = {
    "ArrowHead": (56.57, .56), "CBF": (67.78, .66), "ChlorineConcentration": (56.04, .44),
    "Coffee": (96.43, .96), "DistalPhalanxOutlineAgeGroup": (73.38, .74),
    "DistalPhalanxOutlineCorrect": (76.81, .76), "DistalPhalanxTW": (69.78, .61),
    "Earthquakes": (75.54, .66), "ECG200": (76.00, .75), "ECG5000": (93.51, .92),
    "ECGFiveDays": (66.90, .66), "ElectricDevices": (68.55, .68), "FaceFour": (57.95, .52),
    "GunPoint": (91.33, .91), "ItalyPowerDemand": (93.59, .94), "Lightning7": (67.12, .65),
    "MiddlePhalanxOutlineAgeGroup": (60.39, .57), "MiddlePhalanxOutlineCorrect": (73.54, .72),
    "MiddlePhalanxTW": (58.44, .56), "MoteStrain": (87.14, .87),
    "NonInvasiveFetalECGThorax1": (84.78, .85), "NonInvasiveFetalECGThorax2": (87.43, .88),
    "PhalangesOutlinesCorrect": (78.90, .78), "Plane": (100.00, 1.00),
    "ProximalPhalanxOutlineAgeGroup": (84.39, .85), "ProximalPhalanxOutlineCorrect": (81.44, .80),
    "ProximalPhalanxTW": (75.61, .72), "SonyAIBORobotSurface1": (85.52, .86),
    "SonyAIBORobotSurface2": (85.41, .86), "Strawberry": (91.62, .92), "SyntheticControl": (95.33, .95),
    "ToeSegmentation1": (85.53, .86), "ToeSegmentation2": (77.69, .79), "Trace": (99.00, .99),
    "TwoLeadECG": (80.60, .80), "TwoPatterns": (98.73, .99), "UWaveGestureLibraryAll": (88.81, .89),
    "UWaveGestureLibraryX": (76.47, .76), "UWaveGestureLibraryY": (65.52, .65),
    "UWaveGestureLibraryZ": (66.97, .66), "Wafer": (99.01, .99), "Wine": (62.96, .57),
    "Worms": (68.83, .66), "WormsTwoClass": (77.92, .78), "Yoga": (70.90, .69),
}


# data, runs and models are one folder up from this file
root = Path(__file__).resolve().parent.parent
device = pick_device(finetune_config.device)
names = datasets or sorted(path.stem for path in (root / "data" / "ucr").glob("*.npz"))


def fine_tune_encoder(encoder_name):
    # Fine-tunes one pretrained encoder on every dataset and seed, then prints a summary
    subfolder = encoder_name if head_type == "plain" else f"stat_head/{encoder_name}"
    run_folder = root / "runs" / subfolder
    models_folder = root / "models" / "finetuned" / subfolder

    # The file names still say cls so they match our earlier results
    results_path = run_folder / "finetune_cls.csv"
    predictions_folder = run_folder / "predictions_cls"

    print(f"\n{encoder_name}, {head_type} head, running on {device}")
    starting_encoder = load_encoder(root / "models" / "pretrained" / encoder_name, device)

    # Skip anything already in the results file, or start a new one
    predictions_folder.mkdir(parents=True, exist_ok=True)
    done = set()
    if results_path.exists():
        with open(results_path) as f:
            done = {(row["dataset"], int(row["seed"])) for row in csv.DictReader(f)}
    else:
        with open(results_path, "w", newline="") as f:
            csv.writer(f).writerow(["dataset", "seed", "accuracy", "f1_macro", "f1_weighted"])

    for dataset in names:
        if all((dataset, seed) in done for seed in seeds):
            continue
        ucr_path = root / "data" / "ucr" / f"{dataset}.npz"
        x_train, y_train, x_test, y_test = load_classification_data(ucr_path)
        num_classes = int(y_train.max()) + 1

        # The statistical features scaled using only the training series
        stats_train, stats_test = None, None
        if head_type == "stats":
            features_train, features_test = load_stat_features(ucr_path, root / "data" / "ucr_features")
            stats_train, stats_test = standardize(features_train, features_test)

        for seed in seeds:
            if (dataset, seed) in done:
                continue

            # finetune() trains a copy so every dataset and seed starts from the same pretrained weights
            config = replace(finetune_config, seed=seed)
            classifier = finetune(starting_encoder, x_train, y_train, config,
                                  head_inputs=stats_train, num_classes=num_classes)
            predictions = predict_classes(classifier, x_test, head_inputs=stats_test).cpu()

            # Keep the predictions so other scores can be worked out later
            np.save(predictions_folder / f"{dataset}_seed{seed}.npy", predictions.numpy())
            if save_models:
                save_classifier(classifier, models_folder / f"{dataset}_seed{seed}")

            score = accuracy(predictions, y_test)
            macro_f1, weighted_f1 = f1_scores(predictions, y_test, num_classes)
            print(f"{dataset:32s} seed {seed}: accuracy {score:6.2f}, "
                  f"macro F1 {macro_f1:.3f}, weighted F1 {weighted_f1:.3f}")
            with open(results_path, "a", newline="") as f:
                csv.writer(f).writerow([dataset, seed, f"{score:.4f}", f"{macro_f1:.6f}", f"{weighted_f1:.6f}"])

    print_summary(results_path)


def print_summary(results_path):
    # Our results averaged over the seeds next to the papers
    with open(results_path) as f:
        rows = [row for row in csv.DictReader(f) if row["dataset"] in names]

    print(f"\n{'Dataset':32s} {'Ours':>7s} {'Spread':>7s} {'Paper':>7s} "
          f"{'Macro F1':>9s} {'Weighted F1':>12s} {'Paper F1':>9s}")
    ours_all, paper_all = [], []
    for dataset in names:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        if not dataset_rows:
            continue
        accuracies = [float(row["accuracy"]) for row in dataset_rows]
        macro_f1s = [float(row["f1_macro"]) for row in dataset_rows]
        weighted_f1s = [float(row["f1_weighted"]) for row in dataset_rows]
        paper_accuracy, paper_f1 = paper.get(dataset, (float("nan"), float("nan")))
        print(f"{dataset:32s} {np.mean(accuracies):7.2f} {np.std(accuracies):7.2f} {paper_accuracy:7.2f} "
              f"{np.mean(macro_f1s):9.3f} {np.mean(weighted_f1s):12.3f} {paper_f1:9.3f}")

        if dataset in paper:
            ours_all.append(np.mean(accuracies))
            paper_all.append(paper_accuracy)

    print(f"\nMean over {len(ours_all)} datasets: ours {np.mean(ours_all):.2f}, paper {np.mean(paper_all):.2f}")


# tsfeatures starts extra processes and each one runs this file from the top
# so the fine-tuning only starts when the file is run directly
if __name__ == "__main__":
    # Model names can also go on the command line, and --stats switches to the statistical head, like
    # python model_architecture/finetune.py --stats adaptive_gating/adaptive
    arguments = sys.argv[1:]
    if "--stats" in arguments:
        head_type = "stats"
        arguments.remove("--stats")
    for encoder_name in arguments or encoder_names:
        fine_tune_encoder(encoder_name)
