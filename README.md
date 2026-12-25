# PrognoGen: from genes to prognosis

[![CI](https://github.com/Mayma9/metabric-ml1-project/actions/workflows/ci.yml/badge.svg)](https://github.com/Mayma9/metabric-ml1-project/actions/workflows/ci.yml)

Predicting breast-cancer death from clinical and genomic data (METABRIC, 1,904 patients).

**Question.** Do gene expression and mutations predict breast-cancer death better than clinical data alone, and better than the Nottingham Prognostic Index (NPI) that oncologists already use?

**Answer.** The clinical model does better than the NPI. Adding 489 genes and the mutations does not improve it. For a patient from outside METABRIC, the advantage over the official NPI is not proven.

![Interface: the risk group of a patient and her position among the training patients](docs/img/interface.png)

## Results on the test set

381 patients, opened once, after the choice of the model. ROC-AUC: 0.5 = random ranking, 1 = perfect ranking.

| Model | ROC-AUC | 95% interval |
|---|---|---|
| NPI alone (column of the dataset) | 0.657 | 0.598 to 0.716 |
| **Logistic regression, 24 clinical columns (final model)** | **0.731** | 0.676 to 0.783 |
| Logistic regression, clinical + genes (PCA) + mutations | 0.730 | 0.673 to 0.781 |

| Comparison | Difference | 95% interval | Conclusion |
|---|---|---|---|
| Final model against the NPI column | +0.074 | +0.033 to +0.115 | better |
| With genes against without genes | -0.001 | -0.030 to +0.030 | no gain |
| Final model against the official NPI, for a new patient | +0.013 | -0.022 to +0.049 | not proven |

- At the chosen threshold, the final model finds 102 of the 125 deaths, with 126 false alarms.
- The NPI column of the dataset counts the tumour size 10 times less than the official formula. The last line uses the official formula, on the 362 test patients who have all three values.
- A new patient belongs to none of the METABRIC cohorts. Without this information, the ROC-AUC of the final model falls from 0.731 to 0.686.

## Quick start

Needs Python 3.12 or later (tested with 3.13).

1. Download `metabric-ml1-project-v1.0.0.zip` from the [release page](https://github.com/Mayma9/metabric-ml1-project/releases) and unzip it. It contains the code, the data and the final model.
2. In the unzipped folder:

```bash
python -m venv ml_project_env
ml_project_env\Scripts\activate          # macOS / Linux: source ml_project_env/bin/activate
pip install -r requirements.txt
python -m src.api                        # then open http://127.0.0.1:8001
```

**The notebook to read** is `notebooks/04_final_pipeline.ipynb`: the whole project, section by section. In VS Code, select the `ml_project_env` kernel and choose *Restart Kernel and Run All* (about 5 minutes).

A clone of the repository has no data: Git keeps only its fingerprint (DVC). Take `data/` and `models/` from the zip, or download the CSV from Kaggle into `data/raw/` and run `dvc repro`.

## Architecture

```mermaid
flowchart LR
    git[(Git + GitHub<br/>code, settings, metrics<br/>tested by GitHub Actions)] --> training
    subgraph versions[Versions]
        lakefs[(lakeFS<br/>data, models, figures)]
        mlflow[(MLflow<br/>experiments)]
    end
    subgraph training[Training: dvc repro]
        raw[METABRIC CSV] --> prepare[clean and check] --> models[train, tune, select]
        models --> final[final_model.joblib]
    end
    subgraph serving[Use: python -m src.api]
        api[FastAPI + Pydantic] --> react[React interface]
    end
    final --> api
    training -. dvc push .-> lakefs
    training -. each run .-> mlflow
```

The training and the use of the model share one file: the fitted scikit-learn Pipeline, preprocessing included. The API never trains. Details, diagrams and design choices: [docs/architecture.md](docs/architecture.md).

## Commands

| Command | Role |
|---|---|
| `dvc repro` | Runs the stages whose inputs changed, from the raw data to the interface |
| `python -m src.api` | Interface at http://127.0.0.1:8001, Swagger at http://127.0.0.1:8001/docs |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Experiments at http://127.0.0.1:5000 |
| `pytest` | Test suite |

Each script, the data storage and the interface are explained in the [user guide](docs/guide.md).

## Project structure

Every path and setting is in `configs/config.yaml`. The scripts of `src/` run from the command line and are also imported by the API and the notebook.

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
|-- docs/                     # architecture.md, guide.md (all the commands), adr/ (decisions)
|-- scripts/package.py        # Builds the zip of a release: code, data and final model
|-- tests/                    # Pytest suite (one file per module)
|-- report/                   # report.pdf, slides.pdf; metrics/ = main numbers of each stage
|-- dvc.yaml                  # The pipeline: 8 stages from the raw data to the interface
|-- dvc.lock                  # Hash of every input and output of the last run
|-- pyproject.toml            # pytest and ruff settings
|-- requirements.txt
|-- README.md
```

## Limits

- **Follow-up time.** Living patients were followed for different durations, and other causes of death compete with breast cancer. A classifier ignores both; survival analysis is the next step.
- **No external validation.** All the patients come from METABRIC.
- **The score ranks patients; it is not a probability.** The interface shows the observed death rate of the risk group instead.
- **Associations, not causes.** Treated patients have a higher score because their cancer was more serious.

Student project, not a medical device.

## Data and references

- Dataset: [Kaggle](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric), from the cBioPortal study [brca_metabric](https://www.cbioportal.org/study/summary?id=brca_metabric) (ODbL licence). Patients are de-identified.
- Curtis C. et al. (2012). The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature*, 486, 346–352.
- Pereira B. et al. (2016). The somatic mutation profiles of 2,433 breast cancers refine their genomic and transcriptomic landscapes. *Nature Communications*, 7, 11479.

## Team

PrognoGen: Oumaima Hafiane and Imen Hichri. Machine Learning 1 capstone project, TEK-UP, ING-4 SDIA, 2026-2027. Instructor: Dr. Haythem Ghazouani. Report: [report.pdf](report/report.pdf). Slides: [slides.pdf](report/slides.pdf).
