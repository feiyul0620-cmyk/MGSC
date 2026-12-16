"""Generate two small, entirely synthetic datasets for testing MGSC on CPU."""

import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

SPLITS = {"train": (0, 608), "val": (608, 638), "test": (638, 730)}
DATES = [date(2022, 1, 1) + timedelta(days=t) for t in range(730)]
STATIC = (
    [f"poi_demo_{i}" for i in range(15)]
    + [
        "population_density_per_km2",
        "unemployment_rate",
        "median_household_income_usd",
        "low_education_share",
    ]
    + [f"static_demo_{i}" for i in range(4)]
)
CALENDAR = [f"weekday_{d}" for d in "mon tue wed thu fri sat sun".split()] + ["is_holiday"]


def _json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _features(path, names, values, calendar_cols=0):
    # Fit each continuous channel over the training days and all available cells.
    start, end = SPLITS["train"]
    train = values[start:end].reshape(-1, len(names))
    offset, scale = train.mean(0), train.std(0)
    offset[:calendar_cols], scale[:calendar_cols] = 0, 1
    _json(path / "features_names.json", names)
    _json(
        path / "normalization.json",
        {
            "fit_split": "train",
            "fit_t_range": [start, end],
            "feature_names": names,
            "offset": offset.tolist(),
            "scale": scale.tolist(),
        },
    )
    np.save(path / "features.npy", values)
    np.save(path / "features_normalized.npy", (values - offset) / scale)
    np.save(path / "features_observed_mask.npy", np.isfinite(values))


def _city(root, name, columns, rng):
    base = root / name / "1500m"
    local = root / "dynamic_local_features" / name / "1500m"
    global_dir = root / "dynamic_global_features" / name
    for path in (base, local, global_dir):
        path.mkdir(parents=True)
        _csv(
            path / "time_index.csv",
            ["t", "date", "split", "split_t"],
            (
                (t, DATES[t], split, t - start)
                for split, (start, end) in SPLITS.items()
                for t in range(start, end)
            ),
        )

    coords = np.array([(r, c) for r in range(2, -1, -1) for c in range(columns)])
    n = len(coords)
    for path in (base, local):
        _csv(
            path / "grid_index.csv",
            ["node_index", "grid_id", "row", "col", "valid_area_m2"],
            ((i, f"demo_{name}_{i}", r, c, 1500**2) for i, (r, c) in enumerate(coords)),
        )
    distance = np.abs(coords[:, None] - coords[None, :]).sum(-1)
    np.save(base / "edge_index.npy", np.array(np.nonzero(distance == 1)))

    counts = rng.poisson([0.1, 0.3, 0.5, 0.7], size=(len(DATES), n, 4)).astype(np.int32)
    _json(
        base / "dataset.json",
        {
            "synthetic": True,
            "city": name,
            "resolution_m": 1500,
            "shape": counts.shape,
            "crime_types": [f"category_{i}" for i in range(4)],
            "splits": {k: {"t_start": a, "t_end_exclusive": b} for k, (a, b) in SPLITS.items()},
        },
    )
    np.save(base / "counts.npy", counts)
    static = rng.random((n, len(STATIC))).astype(np.float32)
    _json(base / "static_feature_names.json", STATIC)
    np.save(base / "static_features.npy", static)
    np.save(base / "static_observed_mask.npy", np.isfinite(static))

    _features(
        local,
        [f"local_demo_{i}" for i in range(3)],
        rng.poisson(2, (len(DATES), n, 3)).astype(np.float32),
    )
    weather = rng.normal(size=(len(DATES), 10)).astype(np.float32)
    weather[:, :7] = np.eye(7)[[d.weekday() for d in DATES]]
    weather[:, 7] = np.arange(len(DATES)) % 30 == 0  # Synthetic holiday flag.
    weather[:, 9] = np.abs(weather[:, 9])
    _features(
        global_dir,
        CALENDAR + ["temperature_2m_mean_c", "precipitation_sum_mm"],
        weather,
        calendar_cols=8,
    )


def generate(root):
    """Populate an empty or new directory, leaving existing datasets untouched."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(
            f"Choose an empty directory for synthetic data. Found files in {root}"
        )
    _city(root, "CHI", 5, np.random.default_rng(1))
    _city(root, "NYC", 6, np.random.default_rng(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo_data"))
    args = parser.parse_args()
    try:
        generate(args.out)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f"Synthetic CHI and NYC data written to {args.out}")
