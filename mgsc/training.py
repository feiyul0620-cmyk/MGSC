"""MGSC training schedule and scalar diagnostics."""

import math

import numpy as np
import torch


def balanced_batches(days, limit):
    """Partition an already shuffled vector once, preserving its order and coverage."""
    if limit < 1 or len(days) == 0:
        raise ValueError("Need a positive limit and at least one training date")
    return np.array_split(days, (len(days) + limit - 1) // limit)


def epoch_lr(epoch, epochs, peak, constant_epochs, min_lr_ratio):
    """One-based rate applied at the beginning of an epoch, without restarts."""
    if not 1 <= epoch <= epochs or constant_epochs < 0 or not 0 < min_lr_ratio <= 1:
        raise ValueError("Invalid epoch, plateau or learning-rate ratio")
    if epoch <= constant_epochs:
        return peak
    progress = (epoch - constant_epochs) / (epochs - constant_epochs)
    return peak * (min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def prediction_stats(y, pred):
    x = np.asarray(pred, dtype=np.float64)
    # Spatial dispersion is computed within a date/category, before averaging.
    return dict(
        mean=float(x.mean()),
        sd=float(x.std()),
        mean_pos=float(x[y > 0].mean()) if (y > 0).any() else None,
        mean_zero=float(x[y == 0].mean()) if (y == 0).any() else None,
        spatial_sd=float(x.std(axis=1).mean()),
    )


@torch.no_grad()
def gradient_norms(model):
    """Pre-clip L2 per module and scale. Unused parameters are excluded."""
    groups = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] in ("graphs", "heads") else parts[0]
        groups.setdefault(key, []).append(p.grad.detach().norm())
    return {key: torch.stack(norms).norm() for key, norms in groups.items()}


class EpochStats:
    """Accumulate detached scalars, retaining no model outputs or autograd graphs."""

    def __init__(self):
        self.losses = {}
        self.gradients = {}
        self.total_norms = []
        self.sizes = []

    @torch.no_grad()
    def add(self, batch_days, terms, gradients, total_norm):
        self.sizes.append(batch_days)
        for k, value in terms.items():
            self.losses[k] = self.losses.get(k, 0.0) + value.detach().double() * batch_days
        for k, value in gradients.items():
            self.gradients.setdefault(k, []).append(value)
        self.total_norms.append(total_norm.detach())

    def result(self, clip):
        n = sum(self.sizes)
        norms = torch.stack(self.total_norms).cpu().numpy()
        return dict(
            days=n,
            steps=len(self.sizes),
            batch_sizes=self.sizes,
            loss_terms={k: float(t / n) for k, t in self.losses.items()},
            grad_l2_preclip=dict(
                mean=float(norms.mean()),
                maximum=float(norms.max()),
                clipped_steps=int((norms > clip).sum()),
                module_mean={k: float(torch.stack(g).mean()) for k, g in self.gradients.items()},
            ),
        )
