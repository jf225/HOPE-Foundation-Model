# One fine-tuning step and the optimizers for the two fine-tuning phases
# Phase 1 only trains the head, phase 2 trains everything with the encoder learning more slowly


import warnings

import torch
import torch.nn.functional as F

from hope_models import make_hope_optimizers


def cosine_schedules(optimizers, total_steps, min_lr=1e-6):
    # Learning rates follow a cosine curve down to min_lr by the end of the phase
    return [torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps, eta_min=min_lr) for opt in optimizers]


def start_head_phase(model, total_steps, lr=1e-3, weight_decay=1e-3, min_lr=1e-6):
    # Freeze the pretrained encoder so only the head trains
    model.encoder.requires_grad_(False)

    # Clear out CMS gradients left over from pretraining
    model.encoder.zero_grad(set_to_none=True)

    head_opt = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=weight_decay)
    return head_opt, cosine_schedules([head_opt], total_steps, min_lr)


def start_full_phase(model, total_steps, encoder_lr=1e-5, head_lr=1e-4, weight_decay=1e-2, min_lr=1e-6):
    # Unfreeze the encoder, it learns 10 times slower than the head so it keeps what pretraining taught it
    encoder = model.encoder
    encoder.requires_grad_(True)
    encoder.zero_grad(set_to_none=True)

    main_opt, cms_opt = make_hope_optimizers(encoder.hope, [encoder.embed], encoder_lr, weight_decay)
    main_opt.add_param_group({"params": model.head.parameters(), "lr": head_lr})
    return main_opt, cms_opt, cosine_schedules([main_opt, *cms_opt.optimizers], total_steps, min_lr)


def classification_loss(label_smoothing=0.1):
    # Cross entropy with label smoothing
    def loss_fn(scores, y):
        return F.cross_entropy(scores, y, label_smoothing=label_smoothing)
    return loss_fn


def finetune_step(model, x, y, loss_fn, main_opt, schedules, cms_opt=None, head_inputs=None):
    main_opt.zero_grad(set_to_none=True)

    if head_inputs is None:
        output = model(x)
    else:
        output = model(x, head_inputs)
    loss = loss_fn(output, y)

    loss.backward()
    main_opt.step()

    # No CMS optimizer in phase 1 since the encoder is frozen
    if cms_opt is not None:
        cms_opt.step()

    # PyTorch warns when a schedule steps before its optimizer has, which is normal
    # for the slow CMS levels that haven't updated yet
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Detected call of")
        for schedule in schedules:
            schedule.step()
    return loss.detach()
