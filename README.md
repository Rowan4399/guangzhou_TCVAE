# Guangzhou TCVAE

This folder is self-contained: it contains the Guangzhou landing-trajectory TCVAE notebook, the preprocessing script, model input, and trained checkpoint. It does not reference files from other generation projects.

## Structure

- `Guangzhou_tcvae.ipynb`: training, checkpoint loading, reconstruction, and generation notebook.
- `preprocessing.py`: traffic-library preprocessing and common-endpoint alignment for the cleaned Guangzhou arrival table.
- `data/raw/landing_guangzhou.parquet`: required input to `preprocessing.py`; copy the already-cleaned 10,558-arrival table here. This file is intentionally not versioned.
- `results/landing_guangzhou_traffic_aligned.parquet`: endpoint-aligned, 200-sample output from `preprocessing.py`.
- `data/guangzhou_tcvae_landing_X.npz`: preprocessed training tensor used by the notebook.
- `results/tcvae_guangzhou.pt`: trained model checkpoint.
- `results/*.png`: saved reconstruction, latent-space, and generation figures.
- `results/normalization_stats.npz`: feature normalization statistics saved from the current dataset.

## Rebuild on another computer

1. Install the dependencies below, including `traffic`.
2. Copy the already-cleaned `landing_guangzhou.parquet` into `data/raw/` in this project.
3. Run `preprocessing.py` from this project. It uses `traffic` to filter, identify, resample to 200 points, unwrap track, project with `EuroPP`, and align every final point to ZGGG. Its output remains in this project's `results/` directory.
4. Open `Guangzhou_tcvae.ipynb` and run the cells in order. `SOURCE_PARQUET` already points to the aligned Parquet in `results/`, and `REBUILD_NPZ = True` regenerates `data/guangzhou_tcvae_landing_X.npz`.

From an activated Python environment containing the dependencies:

```bash
python -m pip install -r requirements.txt
python preprocessing.py
```

## Default Workflow

Open `Guangzhou_tcvae.ipynb` and run the cells in order. By default:

- `REBUILD_NPZ = True`, so the notebook rebuilds `data/guangzhou_tcvae_landing_X.npz` from this project's aligned Parquet in `results/`.
- `RUN_TRAINING = False`, so it loads `results/tcvae_guangzhou.pt` instead of retraining.
- `USE_PARQUET_ENDPOINTS = False`, so reconstruction plots do not require the raw parquet.

Set `RUN_TRAINING = True` only if you intentionally want to train a new model.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build that matches your CUDA version from the official PyTorch instructions.
