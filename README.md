# Guangzhou TCVAE

This folder contains the Guangzhou landing-trajectory TCVAE notebook, the preprocessed model input, and the trained checkpoint.

## Structure

- `Guangzhou_tcvae.ipynb`: training, checkpoint loading, reconstruction, and generation notebook.
- `data/guangzhou_tcvae_landing_X.npz`: preprocessed training tensor used by the notebook.
- `results/tcvae_guangzhou.pt`: trained model checkpoint.
- `results/*.png`: saved reconstruction, latent-space, and generation figures.
- `results/normalization_stats.npz`: feature normalization statistics saved from the current dataset.

The raw parquet file is not required for the shared workflow and is not included. If you want to rebuild `data/guangzhou_tcvae_landing_X.npz`, put the raw file at `data/raw/landing_guangzhou_only.parquet` and set `REBUILD_NPZ = True` in the notebook.

## Default Workflow

Open `Guangzhou_tcvae.ipynb` and run the cells in order. By default:

- `REBUILD_NPZ = False`, so the notebook loads `data/guangzhou_tcvae_landing_X.npz`.
- `RUN_TRAINING = False`, so it loads `results/tcvae_guangzhou.pt` instead of retraining.
- `USE_PARQUET_ENDPOINTS = False`, so reconstruction plots do not require the raw parquet.

Set `RUN_TRAINING = True` only if you intentionally want to train a new model.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build that matches your CUDA version from the official PyTorch instructions.
