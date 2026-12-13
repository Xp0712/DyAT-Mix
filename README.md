# Extreme-event forecasting with adaptive thresholds

This benchmark tests whether adapting the point where a forecasting distribution switches from its body to its tail improves forecasts of extreme observations. It covers hourly counts and three rainfall datasets. The full run produces 880 test-score records for 15 baselines, P and six P controls or sensitivity settings across four datasets and ten paired seed labels.

## Project layout

| Directory | Contents |
|---|---|
| `data/` | Original observation CSVs in `raw/`, the four fixed model-ready panels, normalization metadata, temporal splits and SHA-256 fingerprints. |
| `models/` | One directory per baseline. Each contains the model definition or its configuration of a shared backbone and a runnable module. Shared fitting, distribution and scoring code sits directly under `models/`. |
| `experiment/` | P and its controls in `threshold/`, stability and forecast-sensitivity analyses in `stability/`, plus the training configuration and command-line runner. |
| `result/` | Published CSV scores, statistical comparisons, threshold checks and stability analyses. |

Start with [the baseline comparison](result/baseline_comparison.csv) for the 15 baselines or [the metric summary](result/metric_summary.csv) for the full set of models. Filter the latter to `group=all_ten` for all ten seed labels.

## Run the project

Extract the entire project and open a terminal in the directory containing this README. The original training environment used Python 3.11.5, PyTorch 2.5.0 with CUDA 12.1, and an NVIDIA RTX 4090. Training the full benchmark and running the gradient checks require a CUDA-capable installation. The rule baselines and the event-threshold check can run on CPU. All input data ships with the project. Paths are resolved from the source files.

Install the runtime dependencies into a Python 3.11 environment. For the original GPU configuration, install the CUDA build first.

```sh
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Run a quick baseline, validate the four panels, train a single model or reproduce the complete experiment.

```sh
python -B -m models.zero --dataset hourly_users --seed 1
python -B experiment/run.py validate
python -B experiment/run.py event-thresholds
python -B -m models.deepar --dataset australia --seed 1
python -B experiment/run.py model P --dataset hourly_users --seed 1
python -B experiment/run.py full
```

Use `python -B experiment/run.py full --replace-results` to replace the original CSVs in `result/` after training, scoring and stability analyses finish.

Each baseline also runs through `python -B experiment/run.py baseline <name>`. Omit `--dataset` or `--seed` to use every configured dataset or seed. The full run uses all four datasets and seeds 1 through 10, fits each deterministic rule once per dataset, and computes the stability and sensitivity results.

New scores are written to `result/reproduced/`, grouped by command, model, dataset and seed selection. Training uses a temporary working directory for weights and diagnostic inputs and clears it when the run exits normally. To retain per-sample forecasts, add `--predictions` to a baseline, model or full run. For example, `python -B -m models.persistence --dataset america --seed 1 --predictions` exports one CSV with the test observation IDs, targets, forecast means and event scores. All reported scores are available in the project before training.

## Baseline reproductions

| Directory under `models/` | Forecast used in this benchmark |
|---|---|
| `demm/` | Zero mass, truncated lognormal body and generalized Pareto tail. Training samples a positive-train quantile as the splice point. Validation and testing use the positive-train 90th percentile. |
| `demm_fixed/` | The DEMM-F comparison uses a fixed splice point during training and evaluation. |
| `hurdle/` | Zero-inflated hurdle distribution with a positive lognormal component. |
| `dcnn/` | Convolutional point forecast. The continuous forecast supplies the event ranking. |
| `ding/` | Recurrent memory model with point and event heads. |
| `vandal/` | Convolutional hurdle model with learned Concrete dropout and Monte Carlo prediction. |
| `deepar/` | One-step recurrent likelihood model with a negative binomial distribution for counts or a Gaussian censored at zero for rainfall. |
| `det/` | Attention model with a Tweedie likelihood, learned global power and conditional mean and dispersion. |
| `zidf/` | One-step diffusion adaptation with an attention forecast and a scalar denoising model. Its output supplies a point score. |
| `bqn/` | Bernstein quantile network with a monotone forecast quantile curve. |
| `eqrn/` | Cross-fitted conditional quantile threshold and a neural generalized Pareto tail. |
| `gbex/` | Cross-fitted conditional quantile threshold and a gradient-boosted generalized Pareto tail. |
| `zero/` | Constant zero forecast. |
| `persistence/` | Last scheduled observation, with the training series mean as the fallback for a missing value. |
| `climatology/` | Training series mean and training event frequency, with pooled fallbacks for unseen series. |

These are project adaptations trained on the same temporal evaluation populations. The literature baselines retain their own optimization and validation criteria. Background papers cover the mixture forecast, autoregressive likelihoods, Tweedie attention, diffusion, conditional extremes and Bernstein quantiles. [DEMM](https://www.cse.msu.edu/~ptan/papers/kdd2022.pdf) · [DeepAR](https://doi.org/10.1016/j.ijforecast.2019.07.001) · [DET](https://ojs.aaai.org/index.php/AAAI/article/view/41189) · [ZIDF](https://arxiv.org/abs/2509.10501) · [EQRN](https://arxiv.org/html/2208.07590v4) · [GBEX](https://arxiv.org/abs/2103.00808) · [BQN](https://arxiv.org/abs/2106.09512)

## Proposed models and experiments

**P** updates DEMM's internal splice point using seven historical steps. The two-state observer uses a learned damped rotation with radius between 0.10 and 0.96. Its forcing depends on observed positives and recent changes. The bounded readout shrinks toward the training anchor when few positive observations are available.

DEMM minimizes a weighted sum of negative log-likelihood and RMSE. The proposed arms share a loss combining negative log-likelihood, normalized overall and extreme RMSE, binary cross-entropy at the external threshold, and a positive-observation quantile loss. The validation checkpoint minimizes extreme RMSE divided by the external threshold plus one minus event F1. The four controls are loss-only, static, unconstrained and recurrent. Two sensitivity runs vary P's threshold bound. A separate test-time intervention fixes the trained P model's splice point. [Configuration](experiment/config.py) · [Threshold models](experiment/threshold/model.py) · [Training and scoring](experiment/threshold/training.py)

## Data and evaluation

| Dataset identifier | Temporal train / validation / test split | Positive-train P90 | Unit |
|---|---|---:|---|
| `hourly_users` | 65 / 15 / 20 | 444 | modified hourly count |
| `australia` | 70 / 10 / 20 | 17.2 | mm |
| `america` | 70 / 10 / 20 | 22.86 | mm |
| `stations_local` | 65 / 15 / 20 | 29 | mm |

A test event requires an observation strictly above the training threshold. All stations at one timestamp share the same split. The decision cutoff is the smallest validation score that maximizes binary F1. It is fixed for test scoring. Extreme RMSE uses every observed test event, including missed events. Average precision uses stepwise integration. Blank likelihood and ROC AUC cells identify metrics unavailable for that run.

The public panels record the target, timestamp, series identifier, split and seven lags. The local panel includes station coordinates, targets and a two-channel raster. Raster row order is time, channel, latitude index, then longitude across columns. The baseline loader reconstructs the seven historical values, observation masks and six calendar features directly from these panels. The packaged checksums cover both the source and model-ready CSVs.

The supplied hourly series has an unverified source and zero-generation process. The Australian date match retained 142,130 uniquely matched source rows and excluded 63 ambiguous rows. US rainfall is expressed in millimeters after conversion. These test periods had been used in earlier development, which limits claims about generalization.

## Interpreting the results

| Result | What it contains |
|---|---|
| [Baseline comparison](result/baseline_comparison.csv) | One row per dataset and baseline with independent-run counts, mean scores and sample standard deviations. |
| [Per-seed scores](result/per_seed_scores.csv) | Scores for each dataset, method and seed, including event counts, decision thresholds, confusion counts and available metrics. Deterministic rules reuse the same forecast across seed labels for pairing. |
| [Metric summary](result/metric_summary.csv) and [paired gains](result/paired_gains.csv) | Means, sample standard deviations and eligible 95% Student t intervals. A positive paired gain denotes lower error or higher F1. |
| [Seed selection](result/seed_selection.csv) and [selected-seed scores](result/selected_seed_scores.csv) | Display IDs and the five seeds chosen by P's average test gain over DEMM across datasets. This group is exploratory. The prespecified group uses seeds 1 through 5. |
| [Per-seed paired gains](result/per_seed_paired_gains.csv) and [fixed-threshold intervention](result/fixed_threshold_intervention.csv) | Paired method comparisons and the effect of fixing P's trained splice point. |
| [Input diagnostics](result/preflight.csv) and [event-threshold checks](result/event_thresholds.csv) | Training event prevalence, parameter counts and validation results for P85, P90 and P95. |
| [Stability](result/stability/matrices.csv) and [forecast sensitivity](result/stability/forecast_sensitivity/paired_extreme.csv) | Transition matrices, state trajectories, perturbation responses, chronological and seed intervals, and US probability calibration. |

Across the five prespecified seeds, P reduced extreme RMSE relative to DEMM by 5.42 mm in Australia and 9.61 mm in the US. The paired 95% intervals were 4.90 to 5.95 mm and 8.30 to 10.93 mm, respectively. The corresponding F1 intervals both included zero. All 40 constrained P transitions contracted. Eleven of the 40 unconstrained transitions had spectral radius at least one. The seed intervals characterize training variability on this historical split. The stability analysis also uses 2,000 paired chronological block resamples to measure test-period variability. The reported comparisons use unadjusted intervals. [Paired gains](result/paired_gains.csv) · [Transition matrices](result/stability/matrices.csv) · [Time-block intervals](result/stability/paired_time_intervals.csv)
