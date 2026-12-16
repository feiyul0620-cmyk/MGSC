<p align="center">
  <img src="assets/MGSC.png" width="144" height="144" alt="MGSC logo">
</p>

<h1 align="center">MGSC</h1>

[简体中文](README.zh-CN.md) · [Model](docs/model.md) · [Input format](docs/data.md) · [Configuration](config.json)

MGSC forecasts daily crime counts for each grid cell and category. It takes 30 days of observations and predicts the next day on a 1.5 km grid. Four graph experts combine information from geography, points of interest, socioeconomic features and historical counts. The model exchanges information across 1.5, 3 and 6 km grids before a shared Transformer encodes the daily sequence.

This repository includes the PyTorch implementation, ablations, training and evaluation scripts, and a synthetic data generator. City datasets, trained weights and experimental results are excluded.

## Quick start

Run these commands from a terminal with Python 3.8 or later. The reference environment used Python 3.8.10, NumPy 1.20.3 and PyTorch 2.4.1.

```sh
git clone https://github.com/feiyul0620-cmyk/MGSC.git
cd MGSC
python3 -m pip install -r requirements.txt
python3 verify.py --ablations
```

Verification generates two small datasets in a temporary directory. It checks the training schedule, grid hierarchy, forecast distribution, loss, gradients and metrics on CPU. Use `--device cuda` for a CUDA check.

### Train and test on synthetic data

```sh
python3 demo.py --out demo_data
python3 train.py train --city CHI --data-root demo_data --seed 42 --epochs 1 --device cpu --out smoke
python3 train.py test  --city CHI --data-root demo_data --seed 42 --device cpu --out smoke
```

Open `smoke/MGSC/CHI/42/test.json` for the metrics. Both city codes in this example refer to generated inputs. The example exercises the full pipeline and has no benchmark value.

## Train with prepared data

Follow the [input specification](docs/data.md) to populate `data/`, or pass `--data-root PATH` to both commands. The following commands train a separate model for every city and seed, then evaluate the selected checkpoints.

```sh
python3 train.py train --city both --seed all
python3 train.py test  --city both --seed all
```

| City | Code | Seeds used by `--seed all` |
| --- | --- | --- |
| Chicago | `CHI` | 5980, 32271, 35579 |
| New York City | `NYC` | 456, 2024, 10475 |

These seed sets were selected during exploratory analysis. To run an independently specified seed, pass an integer to `--seed`. Use the same seed for every variant in a paired comparison.

- The reference protocol uses 30 warm-up days starting on 2022-01-01. Training targets span 2022-01-31 through 2023-08-31, validation covers September 2023 and testing covers October through December 2023. Each forecast uses the preceding 30 observed days.
- [Training](mgsc/training.py) uses Adam for 60 epochs. The 578 training dates are shuffled and split into 19 balanced batches each epoch. The learning rate is 0.001 for 20 epochs and then decays to 0.00005 on a cosine schedule.
- The CLI selects CUDA when available and uses BF16 for training on supported GPUs. Use `--precision fp32` or `--device cpu` to override the defaults. Run `python3 train.py --help` for all options.

## Evaluation and outputs

The checkpoint with the lowest validation MAE₊ + √MSE₊ is retained. Ties favor the earliest epoch. The [metrics](mgsc/metrics.py) below use the expected count from the finest scale.

| Field in `test.json` | Definition |
| --- | --- |
| `pooled.mae_pos`, `pooled.mse_pos` | Mean absolute and squared errors over observations with positive counts |
| `pooled.mape_pos_pct` | Mean absolute percentage error on the same observations, expressed as a percentage |
| `macro.f1` | Mean of the category F1 scores over all cells and days. The event threshold is an observed count above zero and a predicted mean of at least 0.5. |
| `pooled.mae_all`, `pooled.mse_all` | Errors over all observations, including zero counts |

Full runs use `runs/MGSC/<city>/<seed>/`. Ablations use `runs/MGSC/ablations/<variant>/<city>/<seed>/`. Training writes `settings.json`, `epochs.jsonl`, `best_validation.json` and `best.pt`. Testing writes `test.json` and `test.npz`. The latter contains predictions, targets, day indices and category names. Keep these artifacts local. To repeat training, choose a new `--out` directory and use it again for testing.

## Ablations

Pass the same `--variant` to training and testing. The default is `full`. See [model construction](mgsc/ablations.py) and [structural changes](mgsc/variants.py).

| Variant | Change |
| --- | --- |
| `neighbor` | Average same-category features over four neighbors |
| `matrix` | Learn a dense graph per scale shared across time |
| `single` | Use the native grid alone |
| `no_exchange` | Disable cross-scale messages while keeping consistency supervision |
| `scalar` | Replace the count distribution with scalar regression |
| `equal` | Give the four experts equal weights |
| `no_graph` | Skip within-scale graph propagation |
| `dynamic_matrix` | Use one input-dependent graph per scale and day |
| `crime_mlp` | Encode counts alone and retain graph priors |
| `time_mean` | Average daily states in place of the temporal encoder and target-day readout |
| `k1` | Use one Poisson component and retain zero inflation |
