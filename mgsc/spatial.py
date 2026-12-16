"""Daily propagation over joint grid/category nodes with four aligned sources."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SOURCES = ("geography", "poi", "socioeconomic", "history")
SOCIOECONOMIC = (
    "population_density_per_km2",
    "unemployment_rate",
    "median_household_income_usd",
    "low_education_share",
)


def _profile(values, observed=None):
    """Center each field over observed grids, then normalize each grid's vector."""
    if observed is None:
        observed = torch.ones_like(values, dtype=torch.bool)
    count = observed.sum(dim=0).clamp_min(1)
    mean = values.masked_fill(~observed, 0).sum(dim=0) / count
    centered = (values - mean).masked_fill(~observed, 0)
    scale = (centered.square().sum(dim=0) / count).sqrt().clamp_min(1e-6)
    return F.normalize(centered / scale, dim=-1, eps=1e-6)


def _geography(row_col):
    # Grid coordinates are on the city's regular projected lattice. Choose up to
    # eight representative centers by deterministic farthest-point sampling.
    coords = row_col.float()
    nearest = torch.full((len(coords),), float("inf"), device=coords.device)
    landmark = (coords - coords.mean(0)).square().sum(-1).argmin()
    columns = []
    for _ in range(min(8, len(coords))):
        distance2 = (coords - coords[landmark]).square().sum(-1)
        columns.append(distance2)
        nearest = torch.minimum(nearest, distance2)
        landmark = nearest.argmax()
    distances2 = torch.stack(columns, -1)
    bandwidth2 = distances2.median().clamp_min(1.0)
    return _profile(torch.exp(-distances2 / (2 * bandwidth2)))


def make_level_priors(city):
    """Return four source descriptors [N,C,P] per level, finest level first.

    CityData exposes a label-only warmup prefix strictly before the first
    eligible training target. Freeze this prefix for all model inputs.
    """
    history = torch.tensor(np.array(city.warmup_counts, copy=True), dtype=torch.float32)
    dates = np.asarray(city.dates[: len(history)], dtype="datetime64[D]")
    weekdays = torch.tensor((dates.astype(np.int64) + 3) % 7, dtype=torch.long)
    if len(history) < 7:
        raise ValueError("Weekly history profiles require at least seven warmup days.")
    poi = [i for i, name in enumerate(city.static_names) if name.startswith("poi_")]
    if not poi:
        raise ValueError("The static feature schema has no POI density fields.")
    socio = [city.static_names.index(name) for name in SOCIOECONOMIC]
    categories = history.shape[-1]
    descriptors = []
    levels = zip((None, *city.parent_index), (city.row_col, *city.parent_rows))
    for parent, rows in levels:
        fields, observed, counts = city.static, city.static_mask, history
        if parent is not None:
            size = len(rows)
            weights = observed * city.area_m2.to(fields).reshape(-1, 1)
            observed_area = fields.new_zeros(size, fields.shape[-1]).index_add_(0, parent, weights)
            sums = torch.zeros_like(observed_area).index_add_(
                0, parent, fields.masked_fill(~observed, 0) * weights
            )
            fields, observed = sums / observed_area.clamp_min(1e-12), observed_area > 0
            counts = history.new_zeros(len(history), size, categories).index_add_(
                1, parent, history
            )

        daily = counts.log1p()
        by_weekday = torch.stack([daily[weekdays == d].mean(0) for d in range(7)], dim=-1)
        shared = {
            "geography": _geography(rows),
            "poi": _profile(fields[:, poi], observed[:, poi]),
            "socioeconomic": _profile(fields[:, socio], observed[:, socio]),
        }
        priors = {k: value.unsqueeze(1).expand(-1, categories, -1) for k, value in shared.items()}
        priors["history"] = _profile(by_weekday)
        descriptors.append(priors)
    return tuple(descriptors)


def _unit_rms_gain(gram_norm, nodes):
    """Scale the initial output RMS to one for unit-variance white input."""
    return torch.where(
        gram_norm > 1e-6, math.sqrt(nodes) / gram_norm.clamp_min(1e-6), torch.ones_like(gram_norm)
    )


class SourceGraph(nn.Module):
    """Shared node residuals, source-specific static/learned graphs, two gates.

    Inputs and outputs are [batch, chronological history, grids, types, width].
    The optional gates end in the source axis defined by self.sources.
    'single' joins source descriptors before building a single pair of operators.
    'dynamic', 'equal' and 'mlp' differ only in the outer weighting of experts.
    """

    def __init__(self, priors, width=16, rank=16, *, graph_mode="dynamic", inner_init=0.8):
        super().__init__()
        if width < 1 or rank < 1:
            raise ValueError("Message width and graph rank must both be positive.")
        if graph_mode not in ("dynamic", "equal", "single", "mlp"):
            raise ValueError(f"Unknown graph mode: {graph_mode}")
        if not 0 < inner_init < 1:
            raise ValueError("Initial learned-graph weight must be strictly between 0 and 1.")
        self.graph_mode = graph_mode
        self.width = width
        n, c, _ = priors[SOURCES[0]].shape
        if graph_mode == "single":
            # Equal source norms keep wide descriptors from dominating the joint graph.
            blocks = [F.normalize(priors[key].float(), dim=-1, eps=1e-6) for key in SOURCES]
            priors = {"joint": torch.cat(blocks, dim=-1) / math.sqrt(len(SOURCES))}
        self.sources = ("joint",) if graph_mode == "single" else SOURCES
        n_sources = len(self.sources)
        self.residual = nn.Parameter(torch.empty(8, n, c, rank))
        nn.init.normal_(self.residual, std=1 / math.sqrt(rank))
        self.projections = nn.ParameterDict()
        learned_gains, static_gains = [], []
        for name in self.sources:
            p = priors[name].detach().to(dtype=torch.float32).contiguous()
            if p.ndim != 3 or p.shape[:2] != (n, c) or not torch.isfinite(p).all():
                raise ValueError(f"Invalid [grid,type,field] descriptor for {name}")
            self.register_buffer(name, p)
            w = nn.Parameter(torch.empty(8, c, p.shape[-1], rank))
            nn.init.normal_(w, std=1 / math.sqrt(rank))
            self.projections[name] = w
            with torch.no_grad():
                # ||H H^T||_F = ||H^T H||_F. The static operator is block
                # diagonal by category. No dense joint adjacency is needed.
                h = self.node_factors(name).flatten(1, 2)
                norm = (h.transpose(-1, -2) @ h).square().sum((-1, -2)).sqrt()
                learned_gains.append(_unit_rms_gain(norm, n * c))
                gram = torch.einsum("ncp,ncq->cpq", p, p)
                static_gains.append(_unit_rms_gain(torch.linalg.vector_norm(gram), n * c))
        self.register_buffer("learned_gain", torch.stack(learned_gains, dim=1))
        self.register_buffer("static_gain", torch.stack(static_gains))
        self.inner_context = nn.Parameter(torch.zeros(8, width, n_sources))
        initial_logit = math.log(inner_init / (1 - inner_init))
        self.inner_bias = nn.Parameter(torch.full((8, c, n_sources), initial_logit))
        if graph_mode == "dynamic":
            self.outer_context = nn.Parameter(torch.zeros(width, n_sources))
            self.outer_similarity = nn.Parameter(torch.zeros(n_sources))
        elif graph_mode == "mlp":
            # Preserve downstream CPU initialization across paired graph variants.
            with torch.random.fork_rng(devices=[]):
                self.router_hidden = nn.Linear(2 * width, width)
                self.router_score = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.router_score.weight)

    def node_factors(self, source):
        """Joint node factor rows [8,N,C,rank] before the fixed branch gain."""
        p = getattr(self, source)
        return self.residual + torch.einsum("ncp,kcpq->kncq", p, self.projections[source])

    def _route(self, q, stacked):
        if self.graph_mode == "dynamic":
            similarity = F.cosine_similarity(q.unsqueeze(-2), stacked, dim=-1, eps=1e-6)
            return (q @ self.outer_context + similarity * self.outer_similarity).softmax(-1)
        if self.graph_mode == "mlp":
            # Factor the first layer on [q, message] to avoid replicating q for each source.
            query_weight, message_weight = self.router_hidden.weight.chunk(2, dim=1)
            query = F.linear(q, query_weight, self.router_hidden.bias)
            hidden = F.gelu(query.unsqueeze(-2) + F.linear(stacked, message_weight))
            return self.router_score(hidden).squeeze(-1).float().softmax(-1)
        return q.new_full(stacked.shape[:-1], 1.0 / len(self.sources))

    def forward(self, x, return_gates=False):
        """Optionally return the gates and the gain-adjusted messages they mix."""
        if x.ndim != 5 or x.shape[2:] != (*self.residual.shape[1:3], self.width):
            raise ValueError("Expected [batch,history,grid,category,width] matching graph priors.")
        t = x.shape[1]
        if t not in (7, 30):
            raise ValueError("Expected 30 days or the recent 7 days, oldest first.")
        groups = torch.cat(
            (
                torch.zeros(t - 7, device=x.device, dtype=torch.long),
                torch.arange(1, 8, device=x.device),
            )
        )
        q = F.layer_norm(x, (self.width,))
        inner = torch.sigmoid(
            torch.einsum("btncd,tdr->btncr", q, self.inner_context[groups])
            + self.inner_bias[groups][None, :, None]
        )
        messages = []
        if return_gates:
            static_messages, learned_messages = [], []
        for r, name in enumerate(self.sources):
            p = getattr(self, name)
            features = torch.einsum("ncp,btncd->btcpd", p, x)
            static = torch.einsum("ncp,btcpd->btncd", p, features)
            static = static * self.static_gain[r].to(static.dtype)

            h = self.node_factors(name)[groups]
            features = torch.einsum("tnck,btncd->btkd", h, x)
            learned = torch.einsum("tnck,btkd->btncd", h, features)
            gain = self.learned_gain[groups, r].to(learned.dtype)
            learned = learned * gain[None, :, None, None, None]
            gate = inner[..., r : r + 1].to(learned.dtype)
            static = static.to(learned.dtype)
            messages.append(torch.lerp(static, learned, gate))
            if return_gates:
                static_messages.append(static)
                learned_messages.append(learned)
        stacked = torch.stack(messages, dim=-2)
        outer = self._route(q, stacked)
        output = F.leaky_relu((stacked * outer.to(stacked.dtype).unsqueeze(-1)).sum(-2))
        if return_gates:
            return output, {
                "inner": inner,
                "outer": outer,
                "static_message": torch.stack(static_messages, dim=-2),
                "learned_message": torch.stack(learned_messages, dim=-2),
                "output": output,
            }
        return output


def make_graphs(city):
    return nn.ModuleList(
        SourceGraph(priors, width=16, rank=16, graph_mode="dynamic", inner_init=0.8)
        for priors in make_level_priors(city)
    )
