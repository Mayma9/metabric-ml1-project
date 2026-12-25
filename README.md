# From genes to prognosis: predicting breast-cancer mortality from clinical and genomic data (METABRIC)

Machine Learning 1 capstone project — Tek-Up, ING-4 SDIA, Semester 7, 2026–2027
Instructor: Dr. Haythem Ghazouani

## Team: PrognoGen

- Oumaima Hafiane
- Imen Hichri

## Central question

Do gene expression and mutations predict breast-cancer death better than clinical data alone, and better than the Nottingham Prognostic Index (NPI) that oncologists already use?

- Task: binary classification
- Target: `y = 1` if `death_from_cancer == "Died of Disease"`, else `0`
- Methods: classical machine learning only (scikit-learn, XGBoost, LightGBM)

## Dataset

- File: `data/raw/METABRIC_RNA_Mutation.csv` (1,904 patients × 693 columns), versioned with DVC and stored in a lakeFS repository (see "Data versioning" below)
- Downloaded from Kaggle: https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric
- Original source: cBioPortal, study `brca_metabric` — https://www.cbioportal.org/study/summary?id=brca_metabric (ODbL licence)
- Patients are de-identified.

References:

- Curtis C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.
- Pereira B. et al. (2016). The somatic mutation profiles of 2,433 breast cancers refine their genomic and transcriptomic landscapes. *Nature Communications*, 7, 11479.

## Project structure

Cookiecutter-style layout: every path and setting lives in `configs/config.yaml`, and `src/` is a Python package whose scripts run from the command line or can be imported by the API.

```
metabric-ml1-project/
|-- .github/
|   |-- workflows/ci.yml      # GitHub Actions: ruff + pytest on every push and pull request
|   |-- backlog/              # Backlog (also on the GitHub Project board)
|-- configs/
|   |-- config.yaml           # Single source of truth: paths, seed, split, features, models
|   |-- final_model.yaml      # Chosen model, threshold and risk groups (src/models/selection.py)
|   |-- best_params.yaml      # Best hyperparameters found by src/models/tune.py
|-- data/
|   |-- raw/                  # Original dataset (never modified)
|   |-- processed/            # Cleaned dataset
|-- models/                   # Saved fitted pipelines
|-- notebooks/                # 04_final_pipeline.ipynb = the notebook to read; the others = work by phase
|-- src/
|   |-- config.py             # Loads configs/config.yaml
|   |-- data/                 # Ingestion & validation
|   |-- features/             # Feature engineering & preprocessing
|   |-- models/               # Training, evaluation, tuning, inference
|   |   |-- tracking.py       # MLflow experiment tracking (local SQLite store)
|   |   |-- train.py          # Phase 5: 6 models x 2 feature sets, cross-validated and logged in MLflow
|   |   |-- evaluate.py       # Phase 6: confusion matrices, curves, overfitting, threshold, errors
|   |   |-- tune.py           # Phase 7: random + grid search, writes configs/best_params.yaml
|   |   |-- selection.py      # Phase 8: final model, test set, MLflow Model Registry
|   |   |-- interpretation.py # Phase 9: coefficients, permutation importance, partial dependence, genes
|   |   |-- predict.py        # Inference: patient data -> risk score, risk group, explanation
|   |   |-- unsupervised.py   # Phase 10: PCA, K-means and DBSCAN on the gene expression
|   |-- api/                  # FastAPI serving, and the numbers shown by the interface (reference.py)
|-- frontend/                 # React interface (Vite): src/ = the code, dist/ = the built version served by the API
|-- docs/adr/                 # Architecture decisions
|-- tests/                    # Pytest suite (one file per module)
|-- report/                   # report.pdf, slides.pdf; metrics/ = main numbers of each stage
|-- dvc.yaml                  # The pipeline: 8 stages from the raw data to the interface
|-- dvc.lock                  # Hash of every input and output of the last run
|-- pyproject.toml            # pytest and ruff settings
|-- requirements.txt
|-- README.md
```

## How to run

Requires Python 3.10 or later.

```bash
# 1. Clone the repository
git clone https://github.com/Mayma9/metabric-ml1-project.git
cd metabric-ml1-project

# 2. Create and activate a virtual environment
python -m venv ml_project_env
# Windows:
ml_project_env\Scripts\activate
# macOS / Linux:
source ml_project_env/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the data and the trained models (versioned with DVC, stored in lakeFS: see "Data versioning" below)
dvc pull
```

### Data versioning (DVC + lakeFS)

The raw data, the cleaned data, the models and the figures are tracked by DVC: Git stores only their MD5 hash and size (in the `.dvc` file of the raw data and in `dvc.lock`), and the files themselves are pushed to a lakeFS repository. lakeFS exposes an S3-compatible API, so DVC uses it as an S3 remote: `s3://metabric/main/dvcstore` means lakeFS repository `metabric`, branch `main`, folder `dvcstore`.

1. Start the lakeFS server and keep this terminal open:

```bash
python -m lakefs.quickstart    # the first run downloads lakeFS; UI at http://127.0.0.1:8000
```

2. In the lakeFS UI, create the repository `metabric` (storage namespace `local://metabric`, default branch `main`).
3. Give DVC the lakeFS keys shown when lakeFS starts. They go to `.dvc/config.local`, which is never committed:

```bash
dvc remote modify --local lakefs access_key_id <ACCESS_KEY_ID>
dvc remote modify --local lakefs secret_access_key <SECRET_ACCESS_KEY>
```

4. `dvc push` uploads the data and `dvc pull` downloads it. After a push, click **Commit** in lakeFS to record the new data version.

The lakeFS server runs locally, so each team member runs their own. `dvc status` checks that the local files match the versions recorded in Git.

Check the setup and run the tests:

```bash
python -m src.config      # prints the configuration summary
pytest                    # runs the test suite
ruff check src tests      # lint
```

### The whole pipeline (DVC)

```bash
dvc repro                        # runs the stages whose inputs changed, in the right order
dvc status                       # what would run, and why
dvc metrics show report/metrics/test.json
dvc metrics diff main            # results of this branch against main
```

```mermaid
flowchart LR
    raw[(raw CSV)] --> prepare --> clean[(clean CSV)]
    clean --> train
    clean --> evaluate
    raw --> evaluate
    clean --> tune --> select
    clean --> select
    clean --> unsupervised
    select --> interpret
    select --> interface
    tune --> interpret
    tune --> interface
```

`dvc.yaml` declares, for each stage, its command, its scripts, its input files and the sections of `configs/config.yaml` that it reads. `dvc.lock` records the hash of all of them after a run. When nothing changed, `dvc repro` takes one second; a full run takes up to 35 minutes, almost all of it in `tune`. The commands of the sections below still work one by one.

- **No "featurize" stage.** The preprocessing is fitted inside the scikit-learn Pipeline, on the training folds only. Features written to a file before the split would leak information from the validation patients.
- **Results in Git.** Each stage writes its main numbers in `report/metrics/`, so a pull request shows how the results move.
- **After a change that cannot affect a result** (a comment, a print), `dvc commit <stage>` accepts the new script without running the stage.
- **MLflow.** A skipped stage adds no MLflow run: nothing new was computed.

### Reproducibility

`tests/test_reproducibility.py` checks that running the project twice gives the same results.

| Question | How it is tested |
|---|---|
| Same computer, two runs? | Two separate Python processes go from the raw file to the scores of the 6 models: same data file, same scores (tolerance 1e-10) |
| Is every random step controlled? | Each model has the seed of `configs/config.yaml`; no script in `src/` draws random numbers without a seed |
| Does a prediction change the model? | The API is called with training forbidden; the model is identical before and after |
| Another computer? | The final model is trained again and compared with `report/metrics/test.json` (tolerance 0.001). Needs the data, so it is skipped on GitHub Actions |

Windows and Linux round the last digits differently, which is why two computers are compared with a tolerance. `requirements.txt` gives the exact version of each library, because a new version can change a result with the same code and the same seed.

### Experiment tracking (MLflow)

Every training run is logged with MLflow (parameters, metrics, tags) to a local SQLite store, `mlflow.db`, at the project root. It is not committed: the runs can be recreated at any time because the code, the data (DVC) and the seed are versioned.

```bash
python -m src.models.tracking                       # logs a "setup-check" run
mlflow ui --backend-store-uri sqlite:///mlflow.db   # opens the MLflow UI at http://127.0.0.1:5000
```

### Training the baseline models (Phase 5)

```bash
python -m src.models.train                                        # all models, feature sets B and C
python -m src.models.train --sets B --models logistic_regression  # a quick run
```

Each model is one MLflow run. The best pipeline is saved in `models/baseline.joblib` (tracked by DVC, not by Git).

### Evaluation (Phase 6)

```bash
python -m src.models.evaluate   # out-of-fold evaluation of the 12 baselines, figures in report/figures, MLflow run
```

The test set is not used here: it is kept for the final model.

### Hyperparameter tuning (Phase 7)

```bash
python -m src.models.tune                                   # 6 searches (up to 30 minutes, LightGBM is the slowest)
python -m src.models.tune --searches B-logistic_regression  # a single one (under 1 minute)
```

The best settings are written in `configs/best_params.yaml`, so the next phases do not search again.

### Final model (Phase 8)

```bash
python -m src.models.selection   # chooses the model with cross-validation, then scores it on the test set
```

The fitted pipeline is saved in `models/final_model.joblib` and registered in MLflow as `prognogen-final`.

### Interpretation (Phase 9)

```bash
python -m src.models.interpretation   # what the final model learned; figures in report/figures
```

### Final notebook

`notebooks/04_final_pipeline.ipynb` is the complete project in one notebook (sections 1 to 10 of the guide and a conclusion). It runs from top to bottom with *Restart Kernel & Run All* in about 5 minutes, and needs only `data/raw/METABRIC_RNA_Mutation.csv`.

### Report

`report/report.pdf` is the summary report (8 pages). Its source is in `report/latex/`: `python report/latex/make_figures.py` redraws the figures from the data and the functions of `src/`, then `latexmk -pdf report.tex` builds the PDF.

### API (FastAPI)

```bash
python -m src.api   # needs models/final_model.joblib: run `python -m src.models.selection` once before
```

Swagger page: http://127.0.0.1:8001/docs

| Endpoint | Role |
|---|---|
| `GET /health` | Is the API running and the model loaded? |
| `POST /predict` | Risk score, risk group and explanation of one patient |
| `POST /predict_batch` | The same for up to 1,000 patients |

The inputs are checked by Pydantic v2 (`src/api/schemas.py`). The API computes the NPI itself: in the METABRIC table, the tumour size counts 10 times less than in the official formula, so a real NPI typed by a user would be on the wrong scale. A new patient comes from none of the 5 METABRIC centres, so she gets a threshold and risk groups measured with the centre hidden (cross-validated ROC-AUC 0.702 instead of 0.719). Student research project, not a medical device.

### Interface (React)

```bash
python -m src.api      # then open http://127.0.0.1:8001
```

Node.js is not needed to use the interface: FastAPI serves the built version (`frontend/dist`). See [ADR 1](docs/adr/0001-serve-the-interface-from-fastapi.md).

| Page | Content |
|---|---|
| One patient | Form, risk group with the observed death rate, position among the 1,521 training patients, explanation, NPI |
| Several patients | Ranks the patients of a CSV file (`/predict_batch`), and exports the results |
| The model | Test results and limits |

To change the interface (Node.js 22.12 or later):

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173, updated at each save (the API must be running)
npm test               # Vitest
npm run build          # writes dist/, to commit with the change
```

`python -m src.api.reference` rewrites `frontend/src/data/reference.json` (counts and test results shown on the pages). Run it, then `npm run build`, when the final model changes.

For a new patient (cohort unknown), the model is close to the official NPI: ROC-AUC 0.693 against 0.680 on the 362 test patients who have an NPI, a gain of 0.013 with a 95% interval from -0.022 to 0.049. The interface says so on the page "The model".

### Unsupervised analysis (Phase 10)

```bash
python -m src.models.unsupervised   # prints the results, saves the figures in report/figures, logs an MLflow run
```

Then open `notebooks/04_final_pipeline.ipynb` in VS Code, select the `ml_project_env` kernel, and choose **Restart Kernel and Run All**. All random seeds are set to 42.
