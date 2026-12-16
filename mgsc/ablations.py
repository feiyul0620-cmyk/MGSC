"""Construct MGSC and its ablation models."""

import torch
from torch import nn

from .model import MGSC
from .variants import CrimeMLP, Scalar, Single, TimeMean

VARIANTS = (
    "full",
    "neighbor",
    "matrix",
    "single",
    "no_exchange",
    "scalar",
    "crime_mlp",
    "time_mean",
    "k1",
    "equal",
    "no_graph",
    "dynamic_matrix",
)


class Independent(nn.Module):
    def forward(self, states, maps, return_routes=False):
        return (states, {}) if return_routes else states


class Neighbor(nn.Module):
    def __init__(self, rows):
        super().__init__()
        distance = (rows[:, None, :] - rows[None, :, :]).abs().sum(-1)
        adj = (distance == 1).float()
        adj.diagonal().copy_((adj.sum(1) == 0).float())
        self.register_buffer("weights", adj / adj.sum(1, keepdim=True))

    def forward(self, x, return_gates=False):
        # Compute the arithmetic mean in fp32 even during BF16 training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = torch.einsum("ij,btjcd->bticd", self.weights, x.float()).to(x.dtype)
        return (y, {}) if return_gates else y


class Matrix(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.transform = nn.Linear(size, size, bias=False)

    def forward(self, x, return_gates=False):
        y = self.transform(x.flatten(2, 3).transpose(-1, -2)).transpose(-1, -2).reshape_as(x)
        y = torch.nn.functional.leaky_relu(y)
        return (y, {}) if return_gates else y


class NoGraph(nn.Module):
    """Pass each fused grid/category feature directly to cross-scale exchange."""

    def forward(self, x, return_gates=False):
        return (x, {}) if return_gates else x


class DynamicMatrix(nn.Module):
    """One input-dependent adjacency per day and level, shared across channels."""

    def __init__(self, width=16):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)

    def forward(self, x, return_gates=False):
        # One sequence per (sample, day). Joint nodes are (grid, crime).
        values = x.flatten(0, 1).flatten(1, 2).unsqueeze(1)
        q, k = self.query(values), self.key(values)
        # SDPA computes softmax(Q K^T / sqrt(width)) X. Limit temporary
        # storage for the fp32 evaluation path on large grids.
        chunk = 16 if q.dtype == torch.float32 else 128
        y = torch.cat(
            [
                torch.nn.functional.scaled_dot_product_attention(qi, ki, vi.to(qi.dtype))
                for qi, ki, vi in zip(q.split(chunk), k.split(chunk), values.split(chunk))
            ],
            dim=0,
        )
        y = torch.nn.functional.leaky_relu(y.reshape_as(x))
        return (y, {}) if return_gates else y


def build(city, *, variant="full"):
    models = {"time_mean": TimeMean, "crime_mlp": CrimeMLP, "single": Single, "scalar": Scalar}
    if variant in models:
        return models[variant](city)
    model = MGSC(city)
    if variant == "no_exchange":
        model.exchange = Independent()
    elif variant == "k1":
        # Keep the zero-inflation gate, hidden layer and initial mixture mean
        # (at zero hidden input). K=1 removes only the nontrivial mixture.
        for level in model.heads:
            k = level.k
            for head in level.heads:
                old = head[-1]
                new = nn.Linear(old.in_features, 3)
                with torch.no_grad():
                    new.weight[0].copy_(old.weight[0])
                    new.bias[0].copy_(old.bias[0])
                    new.weight[1].zero_()
                    new.bias[1].zero_()
                    rate_bias = old.bias[1 + k :]
                    new.bias[2].copy_(rate_bias.exp().mean().log())
                    new.weight[2].copy_(rate_bias.softmax(0) @ old.weight[1 + k :])
                head[-1] = new
            level.k = 1
    elif variant in ("no_graph", "dynamic_matrix"):
        layer = NoGraph if variant == "no_graph" else DynamicMatrix
        model.graphs = nn.ModuleList(layer() for _ in model.graphs)
    elif variant == "equal":
        for graph in model.graphs:
            graph.graph_mode = "equal"
            del graph.outer_context, graph.outer_similarity
    elif variant in ("neighbor", "matrix"):
        rows = (city.row_col, *city.parent_rows)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() + 500000)
            model.graphs = nn.ModuleList(
                Neighbor(r) if variant == "neighbor" else Matrix(len(r) * city.n_types)
                for r in rows
            )
    elif variant != "full":
        raise ValueError(variant)
    return model
