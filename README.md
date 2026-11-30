# Wine Quality Detector

Train and compare scikit-learn classifiers on the [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset, with experiment tracking via [MLflow](https://mlflow.org/).

The script loads wine physicochemical features (dataset id `186`), trains **Logistic Regression** and **Random Forest**, logs hyperparameters / accuracy / model artifacts to MLflow, and plots Random Forest feature importances.

## Requirements

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/) (recommended) or a standard venv + pip

Main dependencies (see `pyproject.toml` / `uv.lock`):

| Package | Role |
| --- | --- |
| `ucimlrepo` | Fetch UCI Wine Quality data |
| `scikit-learn` | Models and train/test split |
| `mlflow` | Experiment tracking and model logging |
| `matplotlib` | Feature-importance plot |

## Setup

### With uv (recommended)

```bash
uv sync
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### With venv + pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Run MLflow tracking server

`ML.py` expects a local tracking server at `http://127.0.0.1:5000`. Start it in a separate terminal **before** training:

```bash
mlflow server --port 5000
```

Then open the UI at [http://127.0.0.1:5000](http://127.0.0.1:5000) to browse experiments, metrics, and logged models.

Runs and artifacts are written locally (`mlflow.db`, `mlartifacts/`, and related MLflow dirs). Those paths are **gitignored** — they are not part of this repository.

## Train models

With the MLflow server running and your environment activated:

```bash
python ML.py
```

What it does:

1. Sets the tracking URI to `http://127.0.0.1:5000` and experiment name `Wine_Quality_Comparison`
2. Downloads UCI Wine Quality (`id=186`) via `ucimlrepo`
3. Splits data 80/20 (`random_state=42`)
4. Trains Logistic Regression and Random Forest, logging params, accuracy, and sklearn model artifacts
5. Shows a matplotlib bar chart of Random Forest feature importances

## Project layout

```
ML.py                 # Training + MLflow logging entrypoint
pyproject.toml        # Package metadata and dependencies
uv.lock               # Locked dependency versions (uv)
src/winenn/           # Package stub
```

Local-only (not committed):

```
.venv/                # Virtual environment
mlartifacts/          # Logged model files
mlruns/               # MLflow run data (if used)
mlflow.db             # Local MLflow backend store
```

## Notes

- Internet access is required on first run to download the UCI dataset.
- Keep the MLflow server up while `ML.py` runs; otherwise tracking calls will fail.
- Model checkpoints and MLflow databases can be large — regenerate them locally with `mlflow server` + `python ML.py`.
