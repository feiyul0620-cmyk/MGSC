"""Per-grid, per-category temporal encoding of daily or compressed histories."""

import torch
from torch import nn


class TemporalSlotReadout(nn.Module):
    """Share the temporal encoder across grids, keeping a projection per crime type."""

    def __init__(self, n_types=4, slots=30, depth=1, readout="flatten"):
        super().__init__()
        if slots not in (8, 30) or depth not in (1, 2):
            raise ValueError("Expected 8 or 30 temporal slots and 1 or 2 encoder layers")
        if readout not in ("flatten", "attention", "mean"):
            raise ValueError("Expected flatten, attention or mean readout")
        self.n_types = n_types
        self.slots = slots
        self.readout = readout
        self.slot_embedding = nn.Parameter(torch.empty(slots, 16))
        nn.init.normal_(self.slot_embedding, std=0.02)
        # Keep the first layer's name and initialization compatible with the 8-slot model.
        self.temporal = self._layer()
        self.second_temporal = self._layer() if depth == 2 else None
        if readout == "attention":
            self.slot_score = nn.Linear(16, 1, bias=False)
        history_width = slots * 16 if readout == "flatten" else 16
        self.history_projection = nn.ModuleList(
            nn.Linear(history_width, 64) for _ in range(n_types)
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 64)
        )
        self.output = nn.Linear(64, 16)

    @staticmethod
    def _layer():
        return nn.TransformerEncoderLayer(
            d_model=16,
            nhead=2,
            dim_feedforward=64,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def _encode(self, tokens):
        # Split independent sequences only. With batch 32 NYC 1.5 km
        # has 85,248 sequences, too many for some CUDA attention kernels.
        if tokens.shape[0] > 32768:
            return torch.cat([self._encode(chunk) for chunk in tokens.split(32768)], dim=0)
        encoded = self.temporal(tokens)
        if self.second_temporal is not None:
            encoded = self.second_temporal(encoded)
        return encoded

    def forward(self, slots, day):
        if slots.ndim != 5 or slots.shape[2:] != (self.n_types, self.slots, 16):
            raise ValueError(f"Expected slots [batch, grid, crime type, {self.slots}, 16]")
        batch, grids, categories = slots.shape[:3]
        if day.shape != (batch, 64):
            raise ValueError("Expected encoded target-day context [batch, 64]")
        tokens = slots.reshape(batch * grids * categories, self.slots, 16)
        tokens = tokens + self.slot_embedding.to(tokens.dtype)
        if tokens.device.type == "cpu" and not self.training and torch.is_autocast_enabled("cpu"):
            # The PyTorch 2.4 fused CPU eval encoder requires matching tensor dtypes.
            with torch.autocast("cpu", enabled=False):
                attended = self._encode(tokens.to(self.temporal.linear1.weight.dtype))
        else:
            attended = self._encode(tokens)
        if self.readout == "attention":
            weights = self.slot_score(attended).softmax(dim=1)
            attended = (attended * weights).sum(dim=1)
        elif self.readout == "mean":
            attended = attended.mean(dim=1)
        history_input = attended.reshape(batch, grids, categories, -1)
        history = torch.stack(
            [proj(history_input[:, :, c]) for c, proj in enumerate(self.history_projection)], dim=2
        )
        context = day[:, None, None, :].expand_as(history)
        features = torch.cat((history, context), dim=-1)
        return self.output(self.fusion(features))
