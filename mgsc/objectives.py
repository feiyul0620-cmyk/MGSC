"""Raw-count forecasts and the all-cell, multi-resolution objective."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class CountLaw:
    """A Poisson mixture, optionally including a structural zero."""

    rates: Tensor
    log_weights: Tensor
    log_active: Optional[Tensor] = None
    log_inactive: Optional[Tensor] = None

    @property
    def mean(self):
        mean = (self.log_weights.exp() * self.rates).sum(-1)
        return mean if self.log_active is None else self.log_active.exp() * mean

    @property
    def p_event(self):
        p = (self.log_weights.exp() * -torch.expm1(-self.rates)).sum(-1)
        return p if self.log_active is None else self.log_active.exp() * p

    def nll(self, target):
        if target.shape != self.rates.shape[:-1]:
            raise ValueError("Count target must match [batch, node, category]")
        counts = target.to(self.rates.dtype).unsqueeze(-1)
        poisson = torch.xlogy(counts, self.rates) - self.rates - torch.lgamma(counts + 1)
        log_mass = torch.logsumexp(self.log_weights + poisson, dim=-1)
        if self.log_active is not None:
            log_mass = self.log_active + log_mass
            log_mass = torch.where(
                counts.squeeze(-1) == 0, torch.logaddexp(self.log_inactive, log_mass), log_mass
            )
        return -log_mass


@dataclass
class LevelForecast:
    point: Tensor
    law: Optional[CountLaw]

    @property
    def mean(self):
        return None if self.law is None else self.law.mean

    @property
    def p_event(self):
        return None if self.law is None else self.law.p_event


@dataclass
class Forecast:
    levels: Tuple[LevelForecast, ...]

    @property
    def point(self):
        return self.levels[0].point

    @property
    def mean(self):
        return self.levels[0].mean

    @property
    def p_event(self):
        return self.levels[0].p_event


class ParentMap(nn.Module):
    """An adjacent-level map with size-weighted state means and exact count sums."""

    def __init__(self, ids, fine_members):
        super().__init__()
        nparents = int(ids.max()) + 1
        members = torch.zeros(nparents, dtype=torch.long).index_add_(0, ids, fine_members)
        self.nparents = nparents
        self.register_buffer("ids", ids)
        self.register_buffer("members", members)
        self.register_buffer("weights", fine_members.float() / members[ids])

    def pool(self, values, axis, average=False):
        aligned = values.movedim(axis, 0)
        if aligned.size(0) != self.ids.numel():
            raise ValueError("Node axis does not match child-to-parent assignment")
        if average:
            weights = self.weights.view((-1,) + (1,) * (aligned.ndim - 1))
            aligned = aligned * weights.to(aligned.dtype)
        result = aligned.new_zeros((self.nparents,) + aligned.shape[1:])
        return result.index_add_(0, self.ids, aligned).movedim(0, axis)


class Hierarchy(nn.Module):
    def __init__(self, fine_to_levels, train_mean):
        super().__init__()
        stats = torch.as_tensor(train_mean, dtype=torch.float32)
        if stats.ndim != 2 or not torch.isfinite(stats).all() or (stats < 0).any():
            raise ValueError("Expected finite training-prefix means [fine node, category]")
        fine_count = len(stats)
        prev = torch.arange(fine_count)
        members = torch.ones_like(prev)
        self.maps = nn.ModuleList()
        for index, direct in enumerate(fine_to_levels):
            direct = torch.as_tensor(direct, device="cpu")
            if (
                direct.shape != prev.shape
                or direct.dtype != torch.long
                or not torch.equal(direct.unique(), torch.arange(len(direct.unique())))
            ):
                raise ValueError("Each level must map every fine node to a contiguous integer ID")
            parent = torch.empty(len(members), dtype=torch.long)
            # Choose one representative per child, then verify the full nested partition.
            representatives = torch.argsort(prev, stable=True)[torch.cumsum(members, 0) - members]
            parent.copy_(direct[representatives])
            if not torch.equal(parent[prev], direct):
                raise ValueError("Child-to-parent partitions must be nested")
            mapping = ParentMap(parent, members)
            self.maps.append(mapping)
            stats = mapping.pool(stats, axis=0)
            self.register_buffer("scale_" + str(index), stats.mean(0).clamp_min(1))
            members = mapping.members
            prev = direct

    def levels(self, values, axis, average=False):
        output = [values]
        for mapping in self.maps:
            output.append(mapping.pool(output[-1], axis, average=average))
        return output


class DirectHead(nn.Module):
    """One structural-zero logit, K mixing logits and K log-rates per crime."""

    def __init__(self, width, categories, k=8):
        super().__init__()
        self.k = k
        self.heads = nn.ModuleList()
        for _ in range(categories):
            hidden = nn.Linear(width, 32)
            out = nn.Linear(32, 2 * k + 1)
            nn.init.normal_(out.weight, std=0.01)
            nn.init.zeros_(out.bias)
            with torch.no_grad():
                out.bias[1 + k :].copy_(torch.linspace(-1.3, 1.3, k))
            self.heads.append(nn.Sequential(hidden, nn.SiLU(), out))

    def forward(self, state):
        raw = torch.stack([head(state[..., i, :]) for i, head in enumerate(self.heads)], -2).float()
        zero, logits, log_rate = raw.split([1, self.k, self.k], -1)
        zero = zero.squeeze(-1)
        law = CountLaw(
            log_rate.clamp(-10, 8).exp(),
            logits.log_softmax(-1),
            F.logsigmoid(-zero),
            F.logsigmoid(zero),
        )
        return LevelForecast(law.mean, law)


def objective(output, target, hierarchy, gamma, coarse_weight, eta):
    """All cells participate. The consistency paths pass gradients to both endpoints."""
    if target.shape != output.point.shape or len(output.levels) != 3:
        raise ValueError("Expected native targets and all three prediction scales")
    if not all(math.isfinite(v) and v >= 0 for v in (gamma, coarse_weight, eta)):
        raise ValueError("Loss coefficients must be finite and nonnegative")
    truth = hierarchy.levels(target.float(), axis=1)
    terms = {}
    per_scale, consistency = [], []
    for i, (level, y) in enumerate(zip(output.levels, truth)):
        scale = 1.0 if i == 0 else getattr(hierarchy, "scale_" + str(i - 1))
        mse = ((level.point - y) / scale).square().mean()
        nll = level.law.nll(y).mean()
        terms[f"mse_{i}"] = mse
        terms[f"nll_{i}"] = nll
        per_scale.append(mse + gamma * nll)
        if i:
            children = hierarchy.maps[i - 1].pool(output.levels[i - 1].point, axis=1)
            pair = ((children - level.point) / scale).square().mean()
            terms[f"consistency_{i - 1}_{i}"] = pair
            consistency.append(pair)
    terms["main"] = per_scale[0]
    terms["coarse"] = sum(per_scale[1:]) / 2
    terms["consistency"] = sum(consistency) / 2
    terms["total"] = terms["main"] + coarse_weight * terms["coarse"] + eta * terms["consistency"]
    return terms
