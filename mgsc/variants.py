"""Structural ablations of MGSC."""

import torch
from torch import nn

from .config import CONFIG
from .model import MGSC
from .objectives import Forecast, LevelForecast


class Single(MGSC):
    def __init__(self, city):
        super().__init__(city)
        self.graphs = self.graphs[:1]
        self.heads = self.heads[:1]
        self.hierarchy.maps = nn.ModuleList()
        # Empty parent maps also make FixedExchange an identity.
        del self.static_1, self.static_2

    def loss(self, output, target, *, gamma=None, coarse_weight=None, eta=None):
        assert len(output.levels) == 1 and output.point.shape == target.shape
        mse = (output.point - target.float()).square().mean()
        nll = output.levels[0].law.nll(target.float()).mean()
        weight = CONFIG["loss"]["gamma"] if gamma is None else gamma
        return dict(mse_0=mse, nll_0=nll, total=mse + weight * nll)


class ScalarHead(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.heads = original.heads
        for head in self.heads:
            final = nn.Linear(head[-1].in_features, 1)
            nn.init.normal_(final.weight, std=0.01)
            nn.init.zeros_(final.bias)
            head[-1] = final

    def forward(self, state):
        raw = torch.cat([head(state[..., i, :]) for i, head in enumerate(self.heads)], -1)
        return LevelForecast(torch.nn.functional.softplus(raw.float()), None)


class Scalar(MGSC):
    def __init__(self, city):
        super().__init__(city)
        self.heads = nn.ModuleList(ScalarHead(h) for h in self.heads)

    def loss(self, output, target, *, gamma=None, coarse_weight=None, eta=None):
        assert len(output.levels) == 3 and output.point.shape == target.shape
        cfg = CONFIG["loss"]
        coarse_weight = cfg["lambda"] if coarse_weight is None else coarse_weight
        eta = cfg["eta"] if eta is None else eta
        truth = self.hierarchy.levels(target.float(), axis=1)
        mse, consistency = [], []
        for i, (lev, y) in enumerate(zip(output.levels, truth)):
            scale = 1.0 if not i else getattr(self.hierarchy, "scale_" + str(i - 1))
            mse.append(((lev.point - y) / scale).square().mean())
            if i:
                children = self.hierarchy.maps[i - 1].pool(output.levels[i - 1].point, axis=1)
                consistency.append(((children - lev.point) / scale).square().mean())
        total = mse[0] + coarse_weight * (sum(mse[1:]) / 2) + eta * (sum(consistency) / 2)
        return dict(
            mse_0=mse[0],
            mse_1=mse[1],
            mse_2=mse[2],
            consistency_0_1=consistency[0],
            consistency_1_2=consistency[1],
            main=mse[0],
            coarse=sum(mse[1:]) / 2,
            consistency=sum(consistency) / 2,
            total=total,
        )


class CrimeMLP(MGSC):
    def __init__(self, city):
        super().__init__(city)
        self.input_fusion = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 16))
        del self.context_encoder

    def forward(self, batch, *, return_routes=False):
        counts = self.hierarchy.levels(batch["x"].float(), axis=2)
        daily = [g(self.input_fusion(x.log1p().unsqueeze(-1))) for g, x in zip(self.graphs, counts)]
        states = self.exchange(daily, self.hierarchy.maps)
        sizes = [s.shape[2] for s in states]
        slots = torch.cat(states, dim=2).permute(0, 2, 3, 1, 4)
        # Retain identical projection dimensions with no target-day information.
        features = self.temporal_readout(slots, slots.new_zeros((len(slots), 64))).split(
            sizes, dim=1
        )
        out = Forecast(tuple(h(s) for h, s in zip(self.heads, features)))
        return (out, {}) if return_routes else out


class TimeMean(MGSC):
    def __init__(self, city):
        super().__init__(city)
        del self.temporal_readout, self.context_encoder

    def forward(self, batch, *, return_routes=False):
        from .fusion import pool_covariates

        maps = self.hierarchy.maps
        counts = self.hierarchy.levels(batch["x"].float(), axis=2)
        local = pool_covariates(batch["x_local"], maps, 2)
        daily = []
        for i, (graph, x, fields) in enumerate(zip(self.graphs, counts, local)):
            extent = x.shape[:3]
            external = torch.cat(
                (
                    fields,
                    batch["x_global"].unsqueeze(2).expand(*extent, -1),
                    getattr(self, f"static_{i}").expand(*extent, -1),
                ),
                dim=-1,
            )
            daily.append(graph(self.input_fusion(x.log1p(), external)))
        states = self.exchange(daily, maps)
        out = Forecast(tuple(h(s.mean(1)) for h, s in zip(self.heads, states)))
        return (out, {}) if return_routes else out
