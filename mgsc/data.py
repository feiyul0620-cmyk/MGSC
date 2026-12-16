"""Read aligned, rolling one-day-ahead samples from city-level arrays."""

import csv
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from .config import CONFIG, ROOT

DEFAULT_ROOT = ROOT / "data"
SPLITS = ("train", "val", "test")
CALENDAR_NAMES = [f"weekday_{day}" for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")] + [
    "is_holiday"
]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _array(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def _group_grid(row_col, factor):
    # Keep the geographic ordering of the source grid: north to south, west to east.
    pairs = [tuple(cell) for cell in row_col // factor]
    parents = sorted(set(pairs), key=lambda pair: (-pair[0], pair[1]))
    position = {pair: i for i, pair in enumerate(parents)}
    return torch.tensor([position[pair] for pair in pairs]), torch.tensor(parents)


def _masked_history(values, observed, days):
    mask = observed[days]
    sample = np.where(mask, values[days], 0.0).astype(np.float32, copy=False)
    if not np.isfinite(sample).all():
        raise ValueError("Nonfinite dynamic input marked as observed")
    return torch.from_numpy(np.concatenate([sample, mask], axis=-1))


class CityData:
    """One city and one native grid. Target-day inputs are known calendar fields and optional as-issued weather forecasts."""

    def __init__(
        self,
        city,
        root=None,
        resolution=CONFIG["resolution_m"],
        history=CONFIG["history"],
        *,
        weather_forecasts=None,
    ):
        self.city = str(city).upper()
        if self.city not in ("CHI", "NYC"):
            raise ValueError("city must be CHI or NYC")
        if resolution != CONFIG["resolution_m"]:
            raise ValueError("Requested resolution differs from this release")
        if isinstance(history, bool) or not isinstance(history, Integral) or history < 1:
            raise ValueError("history must be a positive integer")
        self.root = DEFAULT_ROOT if root is None else Path(root)
        self.resolution = int(resolution)
        self.history = int(history)
        directory = self.root / self.city / f"{self.resolution}m"
        if not (directory / "dataset.json").is_file():
            raise FileNotFoundError(
                f"Missing dataset.json in {directory}. See docs/data.md or run "
                "'python3 demo.py' and supply --data-root demo_data."
            )
        meta = _json(directory / "dataset.json")
        self.counts = _array(directory / "counts.npy")
        if (
            (meta["city"], meta["resolution_m"], tuple(meta["shape"]))
            != (self.city, self.resolution, self.counts.shape)
            or self.counts.ndim != 3
            or not np.issubdtype(self.counts.dtype, np.integer)
        ):
            raise ValueError("Crime metadata, dimensions or dtype do not match counts.npy")
        days, self.n_nodes, self.n_types = self.counts.shape
        self.crime_types = tuple(meta["crime_types"])
        if len(self.crime_types) != self.n_types:
            raise ValueError("Crime category axis does not match crime_types")
        self.split_bounds = {
            split: (meta["splits"][split]["t_start"], meta["splits"][split]["t_end_exclusive"])
            for split in SPLITS
        }
        time_rows = _rows(directory / "time_index.csv")
        self.dates = np.array([r["date"] for r in time_rows], dtype="datetime64[D]")
        if len(time_rows) != days or not (np.diff(self.dates) == np.timedelta64(1, "D")).all():
            raise ValueError("Expected one crime index row per consecutive local calendar day")
        cursor = 0
        for split, (start, end) in self.split_bounds.items():
            if start != cursor or not start < end <= days:
                raise ValueError("Expected consecutive chronological train/val/test splits")
            for t in range(start, end):
                r = time_rows[t]
                if (int(r["t"]), r["split"], int(r["split_t"])) != (t, split, t - start):
                    raise ValueError(f"Unexpected time index at day {t}")
            cursor = end
        if cursor != days or self.history >= self.split_bounds["train"][1]:
            raise ValueError(
                "The splits must cover all days and leave at least one training target"
            )
        self.train_counts = self.counts[: self.split_bounds["train"][1]]
        self.warmup_counts = self.counts[: self.history]

        grid = _rows(directory / "grid_index.csv")
        self.grid_ids = tuple(r["grid_id"] for r in grid)
        coords = np.array([(int(r["row"]), int(r["col"])) for r in grid], dtype=np.int64)
        area = np.array([float(r["valid_area_m2"]) for r in grid], dtype=np.float32)
        if not np.all(np.isfinite(area) & (area > 0)):
            raise ValueError("Expected a positive finite in-city area for every active grid cell")
        self.area_m2 = torch.from_numpy(area)
        if (
            len(grid) != self.n_nodes
            or len(set(self.grid_ids)) != self.n_nodes
            or len(np.unique(coords, axis=0)) != self.n_nodes
            or any(int(r["node_index"]) != i for i, r in enumerate(grid))
        ):
            raise ValueError("Crime grid and node indices do not match")
        self.row_col = torch.from_numpy(coords)
        edge_index = _array(directory / "edge_index.npy")
        if (
            edge_index.ndim != 2
            or edge_index.shape[0] != 2
            or not np.issubdtype(edge_index.dtype, np.integer)
            or (edge_index < 0).any()
            or (edge_index >= self.n_nodes).any()
        ):
            raise ValueError("Invalid four-neighbor edge index")
        self.edge_index = torch.tensor(edge_index, dtype=torch.long)
        levels = [_group_grid(coords, factor) for factor in (2, 4)]
        self.parent_index = tuple(index for index, _ in levels)
        self.parent_rows = tuple(rows for _, rows in levels)

        self.static_names = tuple(_json(directory / "static_feature_names.json"))
        values = _array(directory / "static_features.npy")
        observed = _array(directory / "static_observed_mask.npy")
        if (
            values.shape != (self.n_nodes, len(self.static_names))
            or observed.shape != values.shape
            or observed.dtype != np.bool_
            or not np.array_equal(observed, np.isfinite(values))
        ):
            raise ValueError("Static features or observed mask do not match the grid")
        # Fit over this fixed city's observed nodes, independently per feature.
        n = observed.sum(axis=0).clip(min=1)
        mean = np.where(observed, values, 0).sum(axis=0) / n
        centered = np.where(observed, values - mean, 0)
        std = np.sqrt(np.square(centered).sum(axis=0) / n)
        self.static = torch.from_numpy((centered / np.where(std > 0, std, 1)).astype(np.float32))
        self.static_mask = torch.from_numpy(np.array(observed))

        local = self.root / "dynamic_local_features" / self.city / directory.name
        global_dir = self.root / "dynamic_global_features" / self.city
        if _rows(local / "grid_index.csv") != grid:
            raise ValueError("Crime and local feature node indices differ")
        for path in (local, global_dir):
            if _rows(path / "time_index.csv") != time_rows:
                raise ValueError(f"Crime and dynamic dates differ in {path}")
            norm = _json(path / "normalization.json")
            if (
                norm["fit_split"] != "train"
                or tuple(norm["fit_t_range"]) != self.split_bounds["train"]
            ):
                raise ValueError(f"Unexpected dynamic normalization fit range in {path}")
        self.local_names = tuple(_json(local / "features_names.json"))
        self.global_names = tuple(_json(global_dir / "features_names.json"))
        if list(self.global_names[:8]) != CALENDAR_NAMES:
            raise ValueError("Expected the first eight global features to be the known calendar")
        self.local_dim = 2 * len(self.local_names)
        self.global_dim = 2 * len(self.global_names)
        self._local = _array(local / "features_normalized.npy")
        self._local_mask = _array(local / "features_observed_mask.npy")
        self._global = _array(global_dir / "features_normalized.npy")
        self._global_mask = _array(global_dir / "features_observed_mask.npy")
        for a, mask, shape in (
            (self._local, self._local_mask, (days, self.n_nodes, len(self.local_names))),
            (self._global, self._global_mask, (days, len(self.global_names))),
        ):
            if a.shape != shape or mask.shape != shape or mask.dtype != np.bool_:
                raise ValueError("Dynamic feature or mask dimensions do not match the indices")
        raw_global = _array(global_dir / "features.npy")
        if raw_global.shape != self._global.shape or not self._global_mask[:, :8].all():
            raise ValueError("Calendar input is incomplete")
        self._calendar = raw_global[:, :8]
        self.calendar_index = np.array(
            [(day.weekday(), day.month - 1) for day in self.dates.tolist()], dtype=np.int64
        )
        weekdays = np.eye(7, dtype=np.uint8)[self.calendar_index[:, 0]]
        if (
            not np.array_equal(self._calendar[:, :7], weekdays)
            or not np.isin(self._calendar[:, 7], [0, 1]).all()
        ):
            raise ValueError(
                "Source calendar columns must match local dates and a binary holiday flag"
            )

        # Caller supplies forecasts available before the target day, in raw °C and mm.
        weather = np.zeros((days, 4), dtype=np.float32)
        if weather_forecasts is not None:
            raw = np.asarray(weather_forecasts, dtype=np.float32)
            if raw.shape != (days, 2) or np.isinf(raw).any():
                raise ValueError(
                    "Expected weather_forecasts [day,2] in Celsius/mm, NaN for unavailable"
                )
            stats = _json(global_dir / "normalization.json")
            columns = [
                stats["feature_names"].index(k)
                for k in ("temperature_2m_mean_c", "precipitation_sum_mm")
            ]
            offset = np.asarray(stats["offset"])[columns]
            scale = np.asarray(stats["scale"])[columns]
            valid = np.isfinite(raw)
            weather[:, :2] = np.where(valid, (raw - offset) / scale, 0)
            weather[:, 2:] = valid
        months = np.eye(12, dtype=np.float32)[self.calendar_index[:, 1]]
        self.target_context = np.concatenate([self._calendar, months, weather], axis=-1).astype(
            np.float32
        )

    def targets(self, split):
        """Global target dates with a complete history, in chronological order."""
        if split not in self.split_bounds:
            raise ValueError(f"split must be one of {SPLITS}")
        start, end = self.split_bounds[split]
        return np.arange(max(self.history, start), end, dtype=np.int64)

    def batch(self, target_t):
        """Load CPU tensors for one or more target days; x axes are B,L,N,C."""
        t = np.atleast_1d(np.asarray(target_t))
        if (
            t.ndim != 1
            or not t.size
            or not np.issubdtype(t.dtype, np.integer)
            or (t < self.history).any()
            or (t >= len(self.counts)).any()
        ):
            raise ValueError("Expected integer target indices with sufficient previous days")
        t = t.astype(np.int64, copy=True)
        history_t = t[:, None] - np.arange(self.history, 0, -1)
        return {
            "x": torch.from_numpy(self.counts[history_t].astype(np.float32)),
            "x_local": _masked_history(self._local, self._local_mask, history_t),
            "x_global": _masked_history(self._global, self._global_mask, history_t),
            "target_context": torch.from_numpy(self.target_context[t]),
            "calendar": torch.from_numpy(self._calendar[t].astype(np.float32)),
            "last_calendar_index": torch.from_numpy(self.calendar_index[history_t[:, -1]]),
            "y": torch.from_numpy(self.counts[t].astype(np.float32)),
            "history_t": torch.from_numpy(history_t),
            "target_t": torch.from_numpy(t),
        }

    def iter_batches(self, split, batch_size=16, shuffle=False, seed=0):
        """Iterate every eligible date once, including the final partial batch."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        t = self.targets(split)
        if shuffle:
            np.random.default_rng(seed).shuffle(t)
        for start in range(0, len(t), batch_size):
            yield self.batch(t[start : start + batch_size])
