# Trains a classifier on only the 20 statistical features, with no HOPE model at all
# It's the baseline for the statistical head: how far the statistics get on their own
# Same head and same training as the statistical head runs (LayerNorm, dropout, linear layer, 15 + 30 epochs),
# just without the CLS token
# Run with python model_architecture/stats_only.py, results go in runs/stat_head/stats_only


import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from classification_head import HybridClassificationHead
from hope_config import FinetuneConfig, pick_device
from hope_data import load_classification_data
from hope_metrics import accuracy, f1_scores
from hope_stats import load_stat_features, standardize
from timeseries_finetuning import cosine_schedules, classification_loss
from finetune import names, seeds, print_summary


config = FinetuneConfig()
root = Path(__file__).resolve().parent.parent
device = pick_device(config.device)


def train_head(x, y, num_classes, config):
    # The same two phases as fine-tuning, but the head is the only thing there is to train
    torch.manual_seed(config.seed)
    head = HybridClassificationHead(0, x.shape[1], num_classes, config.dropout).to(device)
    loss_fn = classification_loss(config.label_smoothing)
    steps_per_epoch = math.ceil(len(x) / config.batch_size)
    phases = [(config.head_epochs, config.head_lr, config.head_weight_decay),
              (config.full_epochs, config.full_head_lr, config.full_weight_decay)]

    head.train()
    for epochs, lr, weight_decay in phases:
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        schedule = cosine_schedules([optimizer], epochs * steps_per_epoch, config.min_lr)[0]
        for _ in range(epochs):
            order = torch.randperm(len(x), device=device)
            for start in range(0, len(x), config.batch_size):
                batch = order[start:start + config.batch_size]
                no_cls = x.new_zeros(len(batch), 0)
                loss = loss_fn(head(no_cls, x[batch]), y[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
    return head


if __name__ == "__main__":
    run_folder = root / "runs" / "stat_head" / "stats_only"
    results_path = run_folder / "finetune_cls.csv"
    predictions_folder = run_folder / "predictions_cls"
    predictions_folder.mkdir(parents=True, exist_ok=True)
    print(f"statistics only, running on {device}")

    # Skip anything already in the results file, or start a new one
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
        _, y_train, _, y_test = load_classification_data(ucr_path)
        num_classes = int(y_train.max()) + 1

        # The same scaled features the statistical head gets
        features_train, features_test = load_stat_features(ucr_path, root / "data" / "ucr_features")
        stats_train, stats_test = standardize(features_train, features_test)
        x_train = torch.as_tensor(stats_train, device=device)
        x_test = torch.as_tensor(stats_test, device=device)
        y_train_tensor = torch.as_tensor(y_train, device=device).long()

        for seed in seeds:
            if (dataset, seed) in done:
                continue
            head = train_head(x_train, y_train_tensor, num_classes, replace(config, seed=seed))
            head.eval()
            with torch.no_grad():
                predictions = head(x_test.new_zeros(len(x_test), 0), x_test).argmax(dim=1).cpu()

            np.save(predictions_folder / f"{dataset}_seed{seed}.npy", predictions.numpy())
            score = accuracy(predictions, y_test)
            macro_f1, weighted_f1 = f1_scores(predictions, y_test, num_classes)
            print(f"{dataset:32s} seed {seed}: accuracy {score:6.2f}, "
                  f"macro F1 {macro_f1:.3f}, weighted F1 {weighted_f1:.3f}")
            with open(results_path, "a", newline="") as f:
                csv.writer(f).writerow([dataset, seed, f"{score:.4f}", f"{macro_f1:.6f}", f"{weighted_f1:.6f}"])

    print_summary(results_path)
