# Mortgage Decision Explainer

**Project members**

| Name | ERP |
|---|---|
| Fawaz Ahmed | 36193 |
| Ahsan Akhtar | 36375 |
| Muhammad Taha Majeed Khan | 36402 |

A web application that predicts whether a US home-purchase mortgage application will be **denied** and explains
*why*, using **SHAP** and **LIME**. Course project: *Introduction to Machine Learning, Project 2: Building and
Deploying an Explainable ML Application*.

- **Live app:** https://hmda-decision-explainer.onrender.com
- **Repository:** https://github.com/FawazAhmed02/ML_Project

## What it does

1. The user enters one application (loan amount, property value, income, debt-to-income, area, loan details) or
   loads one of six real example applications. Input is validated.
2. A trained XGBoost model returns the probability of denial and a predicted class.
3. The app explains that prediction with **SHAP** (exact TreeSHAP) and **LIME**, both on the same output
   (probability of denial) and in terms of the same 19 original features, and shows:
   - LIME diagnostics: local fidelity R², and the surrogate's vs the model's prediction.
   - SHAP diagnostics: baseline, reconstructed output, absolute reconstruction error, and the output scale.
   - Agreement between the methods: top-3 feature agreement and directional agreement.
   - A plain-language explanation and the limitations of these explanations.

The deployed server **only loads saved artifacts; it never trains.**

## Data

- **Source:** HMDA (Home Mortgage Disclosure Act) public data from the US CFPB Data Browser API
  (free, no login). Slice: Arizona, 2025, home-purchase loans, outcome originated or denied.
- **Size:** 106,720 applications, 11% denied; 99 raw columns reduced to 19 model features.
- **How to get it:** it is **not stored in this repository** (about 40 MB). `src/data.py` downloads it
  automatically to `data/raw/hmda_az_2025.csv` the first time the notebook runs. The query URL is in
  `src/config.py` (`DATA_URL`).
- **Note:** the API serves the current snapshot, so a later download may differ slightly in row count. The saved
  artifacts and the files in `experiments/` are the fixed record of the reported results.
- The running app does **not** need the data, only `artifacts/`.

## Repository layout

| Path | Contents |
|---|---|
| `server.py` | FastAPI server: loads artifacts, validates input, serves `/api/meta` and `/api/explain` |
| `static/` | Front end: `index.html`, `styles.css`, `app.js` (plain HTML/CSS/JavaScript, SVG charts) |
| `src/` | Code: `config.py` (features, labels), `data.py` (download, clean, split), `preprocessing.py`, `explain.py` (LIME + SHAP engine), `artifacts.py` (saves artifacts), `plots.py`, `ft_transformer.py` and `train_ft.py` (deep-learning model) |
| `notebooks/hmda_explainable_ml.ipynb` | The full executed record: EDA, leakage analysis, feature selection, tuning, model comparison, explanation evaluation, case analysis, seed stability |
| `artifacts/` | Saved model and explainer data that the app loads (`model.joblib`, `explainer_data.joblib`, `metadata.json`, `examples.json`) |
| `experiments/` | Experiment records: CV results, model comparison, feature-selection tests, FT-Transformer search, explanation evaluation (CSV/JSON/NPY) |
| `results/figures/` | Figures produced by the notebook |
| `docs/PROJECT_DECISIONS.md` | Every design decision with evidence |
| `Dockerfile`, `.dockerignore` | Container build for deployment |
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependencies and exact pinned versions, Python 3.13 |

## Setup

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs Python 3.13 and the pinned
dependencies).

```bash
git clone <repository-url>
cd <repository-folder>
uv sync                 # app + notebook dependencies (versions pinned in uv.lock)
uv sync --group dev     # optional: Jupyter kernel and nbconvert for the notebook
uv sync --group ft      # optional: PyTorch, only for the FT-Transformer experiments
```

Key pinned versions (full list in `uv.lock`; also stored in `artifacts/metadata.json`): Python 3.13,
scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1, lime 0.2.0.1, numpy 2.5.5, pandas 3.1.2.

## Run the application locally

```bash
uv run uvicorn server:app
```

Open http://127.0.0.1:8000. The first start takes about a minute because the explainers load once at start-up.
A health check is available at `/healthz` and the API docs at `/api/docs`.

## Reproduce the experiments

The saved results in `experiments/`, `results/` and `artifacts/` came from the notebook. To regenerate them:

1. *(Optional)* FT-Transformer runs in a **separate process**, because PyTorch and XGBoost deadlock together on
   macOS (conflicting OpenMP runtimes). Run these first, since the notebook reads their output:
   ```bash
   uv sync --group ft
   uv run python -m src.train_ft --pilot        # one standard configuration (about 5 minutes)
   uv run python -m src.train_ft --search 5     # 5-configuration random search
   ```
2. Open `notebooks/hmda_explainable_ml.ipynb` in VS Code or Jupyter with the `.venv` kernel and **Run All**
   (about 18 minutes). It downloads the data on first use, trains and tunes the models, evaluates the
   explanations, and overwrites `artifacts/`, `experiments/` and `results/figures/`.
   - Set the environment variable `NB_QUICK=1` for a fast smoke test that writes to a temporary folder instead.
3. Restart the app to use the new artifacts.

Random seeds are fixed (`SEED = 42` in `src/config.py`).

## Experiments and results (test set, XGBoost deployed)

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| Logistic regression (interpretable baseline) | 0.463 | 0.470 | 0.786 |
| Random forest | 0.679 | 0.689 | 0.868 |
| **XGBoost (deployed)** | **0.684** | **0.692** | **0.869** |
| FT-Transformer | holdout 0.669 | 0.674 | 0.863 |

Models were chosen by cross-validation or holdout validation, not by the test set. Preprocessing sits inside
scikit-learn pipelines so nothing is fitted on validation or test data. Explanation quality was evaluated on 50
stratified test observations (the first 30 are also reported); see notebook sections 14 to 18 and
`experiments/explanation_eval_*.csv`. Details and reasoning are in `docs/PROJECT_DECISIONS.md`.

## MLOps

- **Separation of training and serving:** the notebook trains and saves artifacts; the server loads them at
  start-up and never retrains.
- **Pinned environment:** `uv.lock` fixes every package version; `artifacts/metadata.json` records the library
  versions used for training.
- **Experiment records:** all result tables are saved under `experiments/`.
- **Containerised deployment:** the `Dockerfile` installs the locked dependencies and serves the app on the port
  given by the `PORT` environment variable (default 7860).
- **Deploy from Git:** the hosting platform builds the image straight from this repository, so pushing to `main`
  redeploys the app.

## Deployment (Render, free tier)

The live app runs as a Docker web service on [Render](https://render.com) (free instance). We first planned to use
Hugging Face Spaces, but Docker Spaces were not available to free accounts when we deployed.

1. Push this repository to GitHub.
2. On Render: **New +**, then **Web Service**, and connect the GitHub repository.
3. Settings: language **Docker**, branch `main`, instance type **Free**, health check path `/healthz`.
4. Click **Deploy Web Service**. Render builds the `Dockerfile` and starts the app; it sets `PORT` automatically.

Things to know about the free tier: the instance has 512 MB of RAM (the app uses about 410 MB), and it goes to
sleep after 15 minutes without traffic, so the first request after a pause can take a minute or more while the
model and explainers load again.

To build and run the container yourself:
```bash
docker build -t mortgage-explainer .
docker run -p 7860:7860 mortgage-explainer
```

## Limitations

The explanations describe how the model reasons, not how a bank decided, and they show association rather than
cause. The model cannot see credit history, savings or documents, which cause many real denials. Educational
project, not financial advice.
