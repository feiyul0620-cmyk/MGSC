# MGSC input data

Generate a synthetic example from the repository root with `python3 demo.py --out demo_data`.
Pass `--data-root demo_data` to `train.py` to use it. For your own data, use the same
layout under a single data root. Replace `<city>` with `CHI` or `NYC`.

Use UTF-8 for CSV and JSON files and numeric or Boolean NumPy arrays for `.npy` files.
The dimensions below are days (`T`), active cells (`N`), categories (`C`), edges (`E`),
and static, local and global features (`S`, `L`, `G`).

## Counts and grid

Place these files in `<city>/1500m/`.

| File | Required contents |
| --- | --- |
| `counts.npy` | Nonnegative integer counts of shape `[T, N, C]` |
| `dataset.json` | `city`, `resolution_m` (1500), `shape` matching the counts, `crime_types` in category order and `splits` |
| `time_index.csv` | One row per consecutive local day with `t`, `date` (YYYY-MM-DD), `split` and `split_t`. Both indices start at zero and only `split_t` resets per split. |
| `grid_index.csv` | `N` rows in zero-based `node_index` order, each with a unique `grid_id`, unique integer pair `(row, col)` and finite positive `valid_area_m2` |
| `edge_index.npy` | Integer array of shape `[2, E]` with pairs of four-neighbor node indices in `[0, N)` |
| `static_feature_names.json` | Ordered list of `S` column names |
| `static_features.npy` | Raw values of shape `[N, S]` with NaN for missing values |
| `static_observed_mask.npy` | Boolean array equal to `np.isfinite(static_features)` |

Define `train`, `val` and `test` in `splits` using `t_start` and `t_end_exclusive`.
The three nonempty intervals must cover all days in order without gaps or overlaps.
MGSC uses the previous 30 days to predict each target, so training needs at least
31 days. For per-category error metrics, each category needs at least one positive
count in validation and one in testing.

MGSC derives coarser cells by floor-dividing both grid coordinates by 2 and 4.
It standardizes each static field across observed cells. Include at least one
point-of-interest density field prefixed with `poi_` and all four fields
`population_density_per_km2`, `unemployment_rate`, `median_household_income_usd`
and `low_education_share`.

## Dynamic features

Use `dynamic_local_features/<city>/1500m/` for local features and
`dynamic_global_features/<city>/` for global features.

| File | Local | Global |
| --- | --- | --- |
| `time_index.csv` | Copy of the counts index | Copy of the counts index |
| `grid_index.csv` | Copy of the counts grid | Unused |
| `features_names.json` | Ordered list of `L` names | Ordered list of `G` names |
| `features_normalized.npy` | `[T, N, L]` | `[T, G]` |
| `features_observed_mask.npy` | Boolean `[T, N, L]` | Boolean `[T, G]` |
| `features.npy` | Unused | Raw values `[T, G]` |
| `normalization.json` | Training fit metadata | Training fit metadata |

Fit dynamic normalization on training days only. In each metadata file set
`fit_split` to `"train"` and `fit_t_range` to `[0, train_end_exclusive]`.
Observed normalized values must be finite. The loader fills missing values
with zero and appends the masks.

The first eight global fields must be fully observed and named, in order,
`weekday_mon`, `weekday_tue`, `weekday_wed`, `weekday_thu`, `weekday_fri`,
`weekday_sat`, `weekday_sun` and `is_holiday`. Use a one-hot weekday matching
each date and a binary holiday flag in the raw array.

The CLI uses the calendar and month for target-day context. The Python
`CityData` API also accepts `weather_forecasts` of shape `[T, 2]` issued before
each target day. Supply mean temperature in °C and precipitation in mm,
using NaN for missing forecasts. For this option, include aligned
`feature_names`, `offset` and `scale` arrays in the global normalization file
with entries for `temperature_2m_mean_c` and `precipitation_sum_mm`.
