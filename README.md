# AMOC reconstruction from surface fields (CMIP6 / CMIP5 + deep learning)

Deep learning (DL) pipeline for reconstructing the Atlantic Meridional Overturning Circulation (AMOC) at 26.5°N from gridded sea-surface temperature (SST) and sea-surface height (SSH), trained on an ensemble of CMIP6 models. The DL models are heteroscedastic, predicting both the AMOC anomaly and its uncertainty, and are evaluated with leave-one-model-out cross-validation. During training, AMOC anomalies are computed relative to each model's piControl mean. For observations, SST anomalies are computed relative to the 1880–1940 mean and SSH anomalies relative to the 1993–2023 mean.

## Purpose of the code

This repository reproduces the end-to-end workflow used in our analyses: **obtain model output → preprocess to a common Zarr layout → climatology / normalization steps → train the DL models → evaluate on held-out models and on observations**.

A note on naming. File and script names that contain `BNN` (for example `train/train_weights_BNN.py`, `conf/config_bnn.yaml`, `bnn_real_world_rec/`) refer to the heteroscedastic DL models described above, not to Bayesian neural networks. The aleatoric uncertainty is the variance predicted by each model, and the epistemic uncertainty is the spread of the mean prediction across the cross-validation fold models.

## Reconstructions

The observation-based AMOC reconstructions are in `bnn_real_world_rec/` (NetCDF, monthly, Sv).

| File | Input | Period | Variables |
|------|-------|--------|-----------|
| `amoc_from_sst.nc` | HadISST, 10-year low-pass | 1870–2025 | `amoc_from_sst_mu` (mean), `amoc_from_sst_sigma_aleatoric`, `amoc_from_sst_sigma_epistemic`, `amoc_from_sst_sigma_total` |
| `amoc_from_ssh.nc` | DUACS SSH, 2-year low-pass | 1993–2023 | `amoc_from_ssh_mu_no_ekman` (non-Ekman component), `ekman_added` (Ekman transport from reanalysis winds), `amoc_from_ssh_mu` (full AMOC, non-Ekman plus Ekman anomaly), `amoc_from_ssh_sigma_aleatoric`, `amoc_from_ssh_sigma_epistemic`, `amoc_from_ssh_sigma_total` |
| `amoc_anom_from_cobe-sst2_lpf10.nc` | COBE-SST2, 10-year low-pass | 1870–2025 | `amoc_mean`, `amoc_anomaly` (relative to 1900–1930), `amoc_alea_std`, `amoc_epi_std`, `amoc_tot_std` |

The total uncertainty combines the aleatoric and epistemic terms in quadrature.

## Basic instructions

Work in the **main directory of the clone** (the folder that contains `train/`, `conf/`, and `requirements.txt`). All example commands below assume your shell’s current working directory is that folder.

```
amoc/                models, datasets, model lists
preprocess/          CMIP and DUACS preprocessing
train/               Hydra training entry points
inference/           held-out and observational inference
figures/             paper figures and tables
notebooks/           figure notebooks
conf/                Hydra config
bnn_real_world_rec/  observation-based AMOC reconstructions (NetCDF)
artifacts/           saved runs and result tables
```

### Installation

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Data locations

Scripts read processed data from the directory given by the environment variable `AMOC_DATA_ROOT`. If it is not set, they fall back to the paths on the original workstation. Set it to the directory that holds your copy of the processed data, for example

```bash
export AMOC_DATA_ROOT=/path/to/amoc_data
```

### Data: CMIP6 / CMIP5 from ESGF

1. **Download** the variables and experiments you need from the [ESGF](https://esgf-node.llnl.gov/) (or your node mirror). These are typically monthly `tos`, sea surface height (`zos`), the overturning streamfunction (`msftmz` or `msftyz`) and zonal wind stress (`tauu`), for the scenarios used in the config (e.g. `historical`, `piControl` and SSPs for CMIP6, or `historical` / `rcp85` for CMIP5).
2. **Place** raw or staging data under `AMOC_DATA_ROOT` in the layout expected by the preprocessing scripts (see `preprocess/preprocess_cmip6_stream_zarr.py`, `preprocess/preprocess_cmip5_stream_zarr.py`, and related scripts).

### Data: observations

- **SST.** HadISST from the UK Met Office Hadley Centre and COBE-SST2 from the Japan Meteorological Agency.
- **SSH.** DUACS L4 sea level anomalies from the Copernicus Marine Service. The SSH input file is not included in this repository. Create it with `preprocess/ssh_data_duacs.py` (requires a Copernicus Marine account).
- **RAPID.** AMOC observations at 26.5°N from the RAPID-AMOC programme.

### Preprocessing to Zarr

- **`preprocess/preprocess_cmip6_stream_zarr.py`** and **`preprocess/preprocess_cmip5_stream_zarr.py`** stream monthly fields onto a regular grid, apply masks / regridding as configured, and write **`output_<model>.zarr`** (or the template set in each script) under your chosen output root. This produces the **multi-model Zarr stores** the dataset classes expect. **`preprocess/preprocess_cmip5_climatology.py`** covers the CMIP5 climatology step.
- **`preprocess/preprocess_climatology_zarr.py`** computes climatologies and performs additional grid / scenario processing in the same chain. Run it after the raw CMIP data are on disk.
- **`amoc/datasets_cmip_zarr.py`** contains the PyTorch `Dataset` classes and sequence helpers; see the Zarr group layout (`scenario` / `x` / `y` / `piControl_stats`, etc.).

### Training

Run the two-stage heteroscedastic trainer (Hydra + optional Weights & Biases):

```bash
python train/train_weights_BNN.py
```

Checkpoints are written under **`weights/<save_name>/`** by default (`weights_root` in **`conf/config_bnn.yaml`**).

### Inference

- **Across climate models (held-out folds, evaluation):**
  `python inference/inference.py`

- **Observation-based inference and figures:**
  `python inference/inference_obs_rw.py`

- **CMIP5-specific inference:**
  `python inference/inference_cmip5.py`

### Figures and tables

| Script | Role |
|--------|------|
| **`figures/trend_tables.py`** | Observational trend tables. The trends and uncertainties reported in the paper are computed here (generalised least squares with AR(1) errors). |
| **`figures/gls_ar1.py`** | GLS trend fit with AR(1) errors and heteroscedastic uncertainty, and the autocorrelation estimators it uses. |
| **`figures/plot_trend_violins.py`** | Trend-error violins; **`plot_per_model_reconstructions(..., tag="LPF120")`** writes **`per_model_reconstructions_LPF120.png`** from `series.parquet` / `metrics.parquet` under an artifact run directory. |
| **`figures/plot_ssh_rapid_ecco.py`** | SSH / RAPID / ECCO comparison panels. |
| **`figures/scatter_figure.py`** | MSE vs number of training models. |

Other trend estimators in `inference/inference_obs_rw.py` (WLS with HAC errors, moving-block bootstrap) are diagnostics and are not used for the results reported in the paper.
