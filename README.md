# Next-Day Wildfire Spread Prediction

Machine learning and deep learning pipeline for predicting next-day wildfire spread (`FireMask`) using remote sensing, meteorological, and topographical features.

Based on the dataset and benchmark introduced by Huot et al.:
> **Next Day Wildfire Spread: A Machine Learning Data Set to Predict Wildfire Spreading from Remote-Sensing Data**  
> Fantine Huot, R. Lily Hu, Nita Goyal, Tharun Sankar, Matthias Ihme, and Yi-Fan Chen  
> *IEEE Transactions on Geoscience and Remote Sensing*, 2022. [Dataset on Kaggle](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)

## Project Structure

```text
├── data/                   # TFRecord dataset files (expected at ../data relative to src/)
├── src/
│   ├── Snakefile           # Snakemake workflow for full pipeline execution
│   ├── config.py           # Hyperparameters, feature definitions, and paths
│   ├── data_processing.py  # Data loading, normalization, augmentation, and 2D/3D dataset builders
│   ├── metrics.py          # Masked weighted BCE loss and Masked AUC-PR metric
│   ├── cnn.py              # Residual Autoencoder and U-Net architectures
│   ├── cnn_evaluate.py     # Training and evaluation script for CNN models
│   ├── baselines.py        # Persistence, Logistic Regression, and Random Forest baselines
│   ├── visualize.py        # Qualitative visualization (3 worst & 3 best test tiles by Jaccard similarity)
│   └── make_report.py      # Aggregates and ranks all model metrics into result.json
└── requirements.txt        # Python dependencies
```

## Setup & Data Download

1. **Start a `screen` session first** (recommended on GPU servers to initialize a clean login shell with proper CUDA library paths and keep processes alive if SSH disconnects):
   ```bash
   screen -RD wildfire
   ```

2. **Create and activate the virtual environment inside `screen`:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(The target platform is Linux; on other platforms you may need to create and activate the environment differently).*

3. **Download the dataset and extract it into the `./data` folder** (requires configured Kaggle API credentials `~/.kaggle/kaggle.json`):
   ```bash
   kaggle datasets download -d fantineh/next-day-wildfire-spread
   unzip next-day-wildfire-spread.zip -d ./data
   ```
   *(If you use a custom path instead of `./data`, update `DATA_DIR` in `src/config.py`).*

## Running the Pipeline

Make sure you are inside the `screen` session with `.venv` activated, then navigate to `src/`:

```bash
cd src
```

### 1. Full Reproducible Pipeline (Snakemake)

To train all baselines and CNN configurations (`default` Autoencoder and `unet` with batch sizes `32`, `64`, `128`), generate qualitative plots in `src/illustrations/`, and compile the final ranked report (`src/result.json`):

```bash
snakemake --cores 1
```

### 2. Running Individual Components

* **Train and evaluate baselines** (Persistence, Logistic Regression, Random Forest):
  ```bash
  python baselines.py --out-dir results
  ```
  *(Pass `--no-train` to evaluate already saved `.joblib` models without retraining).*

* **Train and evaluate a specific CNN model**:
  Available modes: `default` (Autoencoder) or `unet`.
  ```bash
  python cnn_evaluate.py --mode unet --batch-size 64 --out-dir results
  ```
  *(Pass `--no-train` to evaluate an existing `.keras` checkpoint).*

* **Generate qualitative predictions** (saves `vis_<model_name>.png` to `illustrations/`):
  ```bash
  # For CNN models (default threshold is 0.5, override with -t / --threshold)
  python visualize.py results/cnn_unet_64.keras

  # For baseline models (automatically loads the optimal threshold from baselines_metrics.json)
  python visualize.py results/rf.joblib
  ```

* **Compile the summary metrics report**:
  ```bash
  python make_report.py results/baselines_metrics.json results/cnn_unet_64_metrics.json -o result.json
  ```

## GPU Server & Environment Notes

* **Session Management:** Always activate `.venv` *after* entering `screen -RD wildfire`. Activating a virtual environment prior to launching `screen` can cause path inheritance issues.
* **CUDA Compatibility:** Running TensorFlow directly outside `screen` on some server setups may trigger CUDA version / `LD_LIBRARY_PATH` mismatches due to inherited shell environment variables. Starting a `screen` session ensures a clean environment with properly configured GPU libraries.

