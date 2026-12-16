"""Daily independent spatial layers, two-way residual exchange and shared time encoding."""

import torch
from torch import nn

from .config import CONFIG
from .fusion import DailyFeatureFusion, pool_covariates
from .objectives import DirectHead, Forecast, Hierarchy, objective
from .spatial import make_graphs
from .temporal_readout import TemporalSlotReadout


class FixedExchange(nn.Module):
    """Two directional residual sweeps. Each edge contributes once per direction."""

    def forward(self, states, maps, return_routes=False):
        # Propagate upward using each child's number of native cells as its mass.
        # Downward messages use the original states to avoid self-echo via a parent.
        fused = list(states)
        up, down = [], []
        for i, mapping in enumerate(maps):
            message = mapping.pool(fused[i], axis=2, average=True)
            fused[i + 1] = states[i + 1] + 0.8 * message
            if return_routes:
                up.append(message)
        parent = states[-1]
        for i in reversed(range(len(maps))):
            message = parent.index_select(2, maps[i].ids)
            fused[i] = fused[i] + 0.2 * message
            parent = states[i] + 0.2 * message
            if return_routes:
                down.append(message)
        if return_routes:
            return fused, {"up": tuple(up), "down": tuple(reversed(down))}
        return fused


class MGSC(nn.Module):
    def __init__(self, city):
        super().__init__()
        if city.history != 30 or city.resolution != CONFIG["resolution_m"]:
            raise ValueError("Model and input history/resolution do not match")
        self.n_nodes = city.n_nodes
        self.n_types = city.n_types
        width = 16
        self.hierarchy = Hierarchy(city.parent_index, city.train_counts.mean(axis=0))
        self.local_dim = city.local_dim
        self.global_dim = city.global_dim
        self.register_buffer("context_lookup", torch.tensor(city.target_context), persistent=False)
        fields = torch.cat((city.static, city.static_mask.float()), dim=-1)
        for level, static in enumerate(
            pool_covariates(fields, self.hierarchy.maps, 0, area=city.area_m2)
        ):
            self.register_buffer(f"static_{level}", static)
        self.input_fusion = DailyFeatureFusion(
            city.local_dim + city.global_dim + fields.size(-1), self.n_types, width
        )
        self.exchange = FixedExchange()
        self.context_encoder = nn.Sequential(nn.Linear(city.target_context.shape[1], 64), nn.SiLU())
        self.heads = nn.ModuleList(DirectHead(width, self.n_types, CONFIG["k"]) for _ in range(3))
        self.temporal_readout = TemporalSlotReadout(
            self.n_types, slots=30, depth=1, readout="flatten"
        )
        # Common layers are initialized before variant-dependent parameters.
        self.graphs = make_graphs(city)

    def _decode(self, states, context):
        sizes = [state.size(2) for state in states]
        slots = torch.cat(states, dim=2).permute(0, 2, 3, 1, 4)
        decoded = self.temporal_readout(slots, self.context_encoder(context))
        return decoded.split(sizes, dim=1)

    def forward(self, batch, *, return_routes=False):
        x = batch["x"]
        if x.ndim != 4 or tuple(x.shape[-2:]) != (self.n_nodes, self.n_types):
            raise ValueError("Expected x [batch, history, grid, category] for the configured city")
        b, t, n, _ = x.shape
        local, global_inputs = batch["x_local"], batch["x_global"]
        if local.shape != (b, t, n, self.local_dim) or global_inputs.shape != (
            b,
            t,
            self.global_dim,
        ):
            raise ValueError("Historical covariates must align with the crime window")
        if t != 30:
            raise ValueError("Expected a 30-day history")
        counts = self.hierarchy.levels(x.float(), axis=2)
        maps = self.hierarchy.maps
        local_levels = pool_covariates(local, maps, 2)
        daily, graph_routes = [], []
        for level, (graph, count, local_fields) in enumerate(
            zip(self.graphs, counts, local_levels)
        ):
            extent = count.shape[:3]
            external = torch.cat(
                (
                    local_fields,
                    global_inputs.unsqueeze(2).expand(*extent, -1),
                    getattr(self, f"static_{level}").expand(*extent, -1),
                ),
                dim=-1,
            )
            state = self.input_fusion(count.log1p(), external)
            if return_routes:
                state, routes = graph(state, return_gates=True)
                graph_routes.append(routes)
            else:
                state = graph(state)
            daily.append(state)
        if return_routes:
            states, exchange_routes = self.exchange(daily, maps, return_routes=True)
        else:
            states = self.exchange(daily, maps)
        context = batch.get("target_context")
        if context is None:
            # Batches saved before the target-context branch still carry the target date.
            target = batch.get("target_t")
            if (
                target is None
                or target.shape != (b,)
                or target.dtype != torch.long
                or (target < 0).any()
                or (target >= len(self.context_lookup)).any()
            ):
                raise ValueError("Supply target_context [B,24] or a valid target_t [B]")
            context = self.context_lookup[target]
        if context.shape != (b, self.context_encoder[0].in_features):
            raise ValueError("Expected one target-day context vector per batch item")
        features = self._decode(states, context)
        levels = tuple(head(state) for head, state in zip(self.heads, features))
        result = Forecast(levels)
        if return_routes:
            return result, {"graph": tuple(graph_routes), "exchange": exchange_routes}
        return result

    def loss(self, output, target, *, gamma=None, coarse_weight=None, eta=None):
        cfg = CONFIG["loss"]
        return objective(
            output,
            target,
            self.hierarchy,
            cfg["gamma"] if gamma is None else gamma,
            cfg["lambda"] if coarse_weight is None else coarse_weight,
            cfg["eta"] if eta is None else eta,
        )
