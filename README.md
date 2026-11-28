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

- File: `data/raw/METABRIC_RNA_Mutation.csv` (1,904 patients × 693 columns), versioned with DVC and stored on DagsHub (run `dvc pull` to download it)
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
|-- .env.example              # Template for the DagsHub / MLflow credentials (copy to .env, never committed)
|-- configs/
|   |-- config.yaml           # Single source of truth: paths, seed, split, features, models
|-- data/
|   |-- raw/                  # Original dataset (never modified)
|   |-- processed/            # Cleaned dataset
|-- models/                   # Saved fitted pipelines
|-- notebooks/                # Exploration (01-03) and the final end-to-end notebook (04)
|-- src/
|   |-- config.py             # Loads configs/config.yaml
|   |-- data/                 # Ingestion & validation
|   |-- features/             # Feature engineering & preprocessing
|   |-- models/               # Training, evaluation, tuning, inference
|   |   |-- tracking.py       # MLflow experiment tracking (DagsHub or local store)
|   |-- api/                  # FastAPI serving
|-- tests/                    # Pytest suite (one file per module)
|-- report/                   # report.pdf, slides.pdf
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

# 4. Download the data (versioned with DVC, stored on DagsHub)
dvc pull
```

Check the setup and run the tests:

```bash
python -m src.config      # prints the configuration summary
pytest                    # runs the test suite
ruff check src tests      # lint
```

### Experiment tracking (MLflow on DagsHub)

Every training run is logged with MLflow to the DagsHub server of this repository:
https://dagshub.com/Mayma9/metabric-ml1-project.mlflow

1. Copy `.env.example` to `.env` and fill in your DagsHub username and token (DagsHub > Your settings > Tokens). `.env` is ignored by Git.
2. Check the connection:

```bash
python -m src.models.tracking     # logs a "setup-check" run and prints the tracking URI
```

Without a `.env` file, runs go to a local store (`mlflow.db`), which is what the tests and CI use. To browse it: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Then open `notebooks/04_final_pipeline.ipynb` in VS Code, select the `ml_project_env` kernel, and choose **Restart Kernel and Run All**. All random seeds are set to 42.
