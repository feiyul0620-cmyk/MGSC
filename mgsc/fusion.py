"""ST-HHOL's pointwise scalar lifts and category-specific external-field fusion."""

import torch
from torch import nn
from torch.nn import functional as F


def pool_covariates(packed, maps, node_axis, area=None):
    """For each field return the observed-value mean and the observed fraction."""
    levels = [packed]
    if not maps:
        return levels
    value, observed = packed.chunk(2, dim=-1)
    mass = torch.ones_like(observed[..., :1]) if area is None else area[:, None]
    weight = observed * mass
    totals = torch.cat((weight * value, weight, mass), dim=-1)
    for mapping in maps:
        totals = mapping.pool(totals, node_axis)
        numerator, valid_mass, total_mass = totals.split(
            (value.size(-1), value.size(-1), 1), dim=-1
        )
        mean = numerator / torch.where(valid_mass > 0, valid_mass, torch.ones_like(valid_mass))
        levels.append(torch.cat((mean, valid_mass / total_mass), dim=-1))
    return levels


class DailyFeatureFusion(nn.Module):
    """For each day, grid and category, apply ST-HHOL Hypergraph1 to the supplied fields."""

    def __init__(self, n_fields, categories, width=16):
        super().__init__()
        self.crime_in = nn.Conv3d(1, width, kernel_size=1)
        self.external_in = nn.Conv3d(1, width, kernel_size=1)
        self.attention = nn.ModuleList(nn.Linear(width, 1) for _ in range(categories))
        self.fusion = nn.ModuleList(
            nn.Sequential(nn.Linear(1 + n_fields, width), nn.LeakyReLU(), nn.Linear(width, 1))
            for _ in range(categories)
        )

    def forward(self, crime, external):
        # crime [B,T,N,C], external [B,T,N,F]. A scalar field z is lifted to a*z+b.
        crime = self.crime_in(crime.unsqueeze(1)).movedim(1, -1)
        slope = self.external_in.weight.flatten()
        intercept = self.external_in.bias
        states = []
        for c, (attention, net) in enumerate(zip(self.attention, self.fusion)):
            # attention(a*z+b) equals (w@a)*z + attention(b).
            gates = torch.sigmoid(
                external * (attention.weight.flatten() @ slope) + attention(intercept)
            )
            first, activation, last = net
            weights = first.weight[:, 1:]
            # The field sum of w*g*(a*z+b) factors into two smaller linear maps.
            # This avoids a [B,T,N,F,16] copy per category on the large grid.
            weighted_values = F.linear(gates * external, weights)
            weighted_gates = F.linear(gates, weights)
            dtype = weighted_values.dtype
            hidden = (
                weighted_values.unsqueeze(-2) * slope.to(dtype)[:, None]
                + weighted_gates.unsqueeze(-2) * intercept.to(dtype)[:, None]
                + crime[..., c, :].unsqueeze(-1) * first.weight[:, 0].to(dtype)
                + first.bias.to(dtype)
            )
            states.append(last(activation(hidden)).squeeze(-1))
        return torch.stack(states, dim=-2)
