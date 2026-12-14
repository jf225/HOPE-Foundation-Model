# The training loops for pretraining and fine-tuning
# pretrain() saves a checkpoint every epoch so a stopped run can pick up where it left off
# finetune() trains only the head first, then everything, like KairosHope
# Both work with any encoder, pretrain() takes any losses and finetune() takes any head


import copy
import csv
import math
import time
from pathlib import Path

import torch

from hope_config import PretrainConfig, FinetuneConfig, pick_device
from hope_models import TimeSeriesEncoder, HopeModel, Classifier, make_hope_optimizers
from CMS_Adaptive_Gating_1 import AdaptiveCMSOptimizer
from hope_timeseries import PatchRebuildLoss
from contrastive_loss import ContrastiveLoss
from timeseries_finetuning import start_head_phase, start_full_phase, classification_loss, finetune_step


def to_tensor(x, device):
    # Floats become float32 and integers like class labels or token ids stay as they are
    x = torch.as_tensor(x)
    if x.is_floating_point():
        x = x.float()
    return x.to(device)


# Pretraining
# A pretraining loss is called as loss(encoder, x, valid_length) and returns one number

def default_losses(model_config, config=None):
    # The two KairosHope losses for time series
    config = config or PretrainConfig()
    return {
        "rebuild": PatchRebuildLoss(model_config.dim, model_config.patch_length, config.mask_ratio),
        "contrastive": ContrastiveLoss(),
    }


def make_pretraining_optimizers(encoder, losses, lr=1e-4, weight_decay=1e-2, gate_every=0, gate_tolerance=0.0):
    # The embedding and the heads inside the losses train along with the HOPE block
    max_interval = getattr(encoder.config, "max_cms_interval", None)
    return make_hope_optimizers(encoder.hope, [encoder.embed, *losses.values()], lr, weight_decay, adapt_gates=True,
                                gate_every=gate_every, gate_tolerance=gate_tolerance, max_interval=max_interval)


def pretrain_step(encoder, losses, x, valid_length, main_opt, cms_opt):
    # Only clear the gradients outside the CMS, the CMS keeps adding up gradients until each level is due
    main_opt.zero_grad(set_to_none=True)

    values = {}
    for name, loss in losses.items():
        # Backpropagating each loss straight away frees its memory before the next one runs,
        # which cuts peak memory by about a quarter and gives the same gradients as their sum
        value = loss(encoder, x, valid_length)
        value.backward()
        values[name] = value.detach()

    main_opt.step()

    # The adaptive gates judge each trial interval by the loss, so they need it every step
    if isinstance(cms_opt, AdaptiveCMSOptimizer):
        cms_opt.step(loss=sum(value.item() for value in values.values()))
    else:
        cms_opt.step()
    return values


def gate_state(encoder, cms_opt):
    # The adaptive CMS intervals that have been kept, and the change still being tried if there is one
    # (the current intervals include that change, but it hasn't been judged yet)
    kept = encoder.hope.cms.update_rates.tolist()
    trying = ""
    if cms_opt.trial is not None:
        level, old = cms_opt.trial
        trying = f"level {level + 1} at {kept[level]}"
        kept[level] = int(old)
    return kept, trying


def save_checkpoint(path, epoch, encoder, losses, main_opt, cms_opt):
    torch.save({
        "epoch": epoch,
        "encoder": encoder.state_dict(),
        "losses": {name: loss.state_dict() for name, loss in losses.items()},
        "main_opt": main_opt.state_dict(),
        "cms_opt": cms_opt.state_dict(),
    }, path)


def load_checkpoint(path, encoder, losses, main_opt, cms_opt, device):
    checkpoint = torch.load(path, map_location=device)
    encoder.load_state_dict(checkpoint["encoder"])
    for name, loss in losses.items():
        loss.load_state_dict(checkpoint["losses"][name])
    main_opt.load_state_dict(checkpoint["main_opt"])
    cms_opt.load_state_dict(checkpoint["cms_opt"])
    return checkpoint["epoch"]


def pretrain(encoder, x, valid_length=None, config=None, losses=None, run_folder=None):
    # x has one example per row, for time series that's a window of readings padded at the front
    # valid_length is how many real readings each row has, None means they're all real
    # losses is a dict of pretraining losses, None uses the time series ones
    # run_folder is where the checkpoint and losses.csv go
    config = config or PretrainConfig()
    device = pick_device(config.device)
    encoder = encoder.to(device)
    x = to_tensor(x, device)

    # The time series losses need valid_length, so without one every reading counts as real
    if valid_length is None and isinstance(encoder, TimeSeriesEncoder):
        valid_length = torch.full((len(x),), x.shape[1])
    if valid_length is not None:
        valid_length = torch.as_tensor(valid_length).long().to(device)

    if losses is None:
        if not isinstance(encoder, TimeSeriesEncoder):
            raise ValueError("the default losses only work for time series, pass in losses for other data")
        losses = default_losses(encoder.config, config)
    losses = {name: loss.to(device) for name, loss in losses.items()}
    main_opt, cms_opt = make_pretraining_optimizers(encoder, losses, config.lr, config.weight_decay,
                                                    config.gate_every, config.gate_tolerance)
    adaptive = isinstance(cms_opt, AdaptiveCMSOptimizer)

    # Pick up after the last finished epoch if this run was stopped before, otherwise start a new loss log
    start_epoch = 1
    if run_folder is not None:
        run_folder = Path(run_folder)
        run_folder.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_folder / "checkpoint.pt"
        if checkpoint_path.exists():
            start_epoch = load_checkpoint(checkpoint_path, encoder, losses, main_opt, cms_opt, device) + 1
            print(f"Resuming from epoch {start_epoch}")
        else:
            with open(run_folder / "losses.csv", "w", newline="") as f:
                csv.writer(f).writerow(["epoch", *losses, "minutes"])

    steps_per_epoch = len(x) // config.batch_size
    print(f"Running on {device}: {len(x):,} examples, {steps_per_epoch:,} steps per epoch")

    encoder.train()
    for epoch in range(start_epoch, config.epochs + 1):
        # Seeding each epoch means a resumed run shuffles and masks the same way it would have
        torch.manual_seed(config.seed + epoch)
        order = torch.randperm(len(x), device=device)
        totals = {name: torch.zeros((), device=device) for name in losses}
        started = time.time()

        # Every example once per epoch, the last batch is skipped if it isn't full
        for step in range(steps_per_epoch):
            batch = order[step * config.batch_size:(step + 1) * config.batch_size]
            batch_valid_length = None if valid_length is None else valid_length[batch]
            values = pretrain_step(encoder, losses, x[batch], batch_valid_length, main_opt, cms_opt)
            for name in losses:
                totals[name] += values[name]

            # Every gate_every steps the adaptive CMS judges the interval it's trying and maybe tries another
            step_number = (epoch - 1) * steps_per_epoch + step + 1
            if adaptive and config.gate_every and step_number % config.gate_every == 0:
                cms_opt.gates_step()

            if config.print_every and (step + 1) % config.print_every == 0:
                print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch}")

        averages = {name: (totals[name] / steps_per_epoch).item() for name in losses}
        minutes = (time.time() - started) / 60
        loss_text = ", ".join(f"{name} {value:.4f}" for name, value in averages.items())
        print(f"Epoch {epoch}/{config.epochs}: {loss_text} ({minutes:.1f} min)")
        if adaptive:
            kept, trying = gate_state(encoder, cms_opt)
            print(f"  CMS intervals kept so far {kept}" + (f", still trying {trying}" if trying else ""))

        if run_folder is not None:
            with open(run_folder / "losses.csv", "a", newline="") as f:
                row = [epoch] + [f"{value:.6f}" for value in averages.values()] + [f"{minutes:.2f}"]
                csv.writer(f).writerow(row)
            save_checkpoint(run_folder / "checkpoint.pt", epoch, encoder, losses, main_opt, cms_opt)

            # Keep a record of the intervals after every epoch
            if adaptive:
                intervals_path = run_folder / "intervals.csv"
                is_new = not intervals_path.exists()
                with open(intervals_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    if is_new:
                        levels = [f"level_{i + 1}" for i in range(len(encoder.hope.cms.blocks))]
                        writer.writerow(["epoch", *levels, "still_trying"])
                    writer.writerow([epoch, *kept, trying])

    # A change that was still being tried when training ended is dropped, so the saved model
    # only uses intervals that were kept
    if adaptive and cms_opt.trial is not None:
        level, old = cms_opt.trial
        cms_opt.set_rate(level, int(old))
        cms_opt.trial = None


# Fine-tuning

def train_epochs(model, x, y, head_inputs, loss_fn, epochs, batch_size, main_opt, schedules, cms_opt):
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), device=x.device)
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            batch_head_inputs = None if head_inputs is None else head_inputs[batch]
            finetune_step(model, x[batch], y[batch], loss_fn, main_opt, schedules, cms_opt, batch_head_inputs)


def finetune(encoder, x, y, config=None, head=None, loss_fn=None, head_inputs=None, num_classes=None):
    # Trains a copy of the encoder with a head and returns it, the encoder passed in isn't changed
    # head is any module that takes the last token, None uses the KairosHope classification head
    # loss_fn(output, y) returns one number, None uses cross entropy for classification
    # head_inputs are extra inputs for the head with one row per example, like the statistical features
    config = config or FinetuneConfig()
    device = pick_device(config.device)
    torch.manual_seed(config.seed)

    x = to_tensor(x, device)
    y = to_tensor(y, device)
    if head_inputs is not None:
        head_inputs = to_tensor(head_inputs, device)

    if head is None:
        y = y.long()
        num_classes = num_classes or int(y.max()) + 1
        num_stat_features = 0 if head_inputs is None else head_inputs.shape[1]
        model = Classifier(copy.deepcopy(encoder), num_classes, num_stat_features, config.dropout)
        loss_fn = loss_fn or classification_loss(config.label_smoothing)
    else:
        if loss_fn is None:
            raise ValueError("a custom head needs a loss_fn too")
        model = HopeModel(copy.deepcopy(encoder), head)
    model = model.to(device)
    steps_per_epoch = math.ceil(len(x) / config.batch_size)

    # Phase 1: only the head trains
    head_opt, schedules = start_head_phase(model, config.head_epochs * steps_per_epoch,
                                           config.head_lr, config.head_weight_decay, config.min_lr)
    train_epochs(model, x, y, head_inputs, loss_fn, config.head_epochs, config.batch_size, head_opt, schedules, None)

    # Phase 2: everything trains together
    main_opt, cms_opt, schedules = start_full_phase(model, config.full_epochs * steps_per_epoch, config.encoder_lr,
                                                    config.full_head_lr, config.full_weight_decay, config.min_lr)
    train_epochs(model, x, y, head_inputs, loss_fn, config.full_epochs, config.batch_size, main_opt, schedules, cms_opt)

    return model


def predict(model, x, head_inputs=None, batch_size=256):
    # The model's output for every example, for a classifier that's one score per class
    device = next(model.parameters()).device
    x = to_tensor(x, device)
    if head_inputs is not None:
        head_inputs = to_tensor(head_inputs, device)

    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = x[start:start + batch_size]
            if head_inputs is None:
                outputs.append(model(batch))
            else:
                outputs.append(model(batch, head_inputs[start:start + batch_size]))
    return torch.cat(outputs)


def predict_classes(model, x, head_inputs=None, batch_size=256):
    return predict(model, x, head_inputs, batch_size).argmax(dim=1)
