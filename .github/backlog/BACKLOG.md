# PrognoGen - Backlog

Final validation: end of week 4 (24 Dec 2026). Owners: Oumaima (`@Mayma9`), Imen (`@imenHi`).

**Workflow:** one branch per issue, a pull request that says `Closes #N`, green CI, review by the other team member, then merge.

## W1 - Foundations (due 2026-12-06)

Backlog, CI, cookiecutter structure, config, DVC/DagsHub, src/data and src/features with tests

| Order | Task | Owner | Labels |
|---|---|---|---|
| 1 | Set up GitHub Actions CI (lint + tests) | Oumaima | mlops, tests |
| 2 | Restructure the repo to the cookiecutter layout + configs/config.yaml | Oumaima | mlops |
| 3 | Version the data with DVC on DagsHub | Oumaima | mlops, data |
| 4 | Ingestion & validation module src/data | Imen | data, tests |
| 5 | Feature engineering functions src/features/build_features.py | Imen | features, tests |
| 6 | Preprocessor src/features/preprocessor.py | Imen | features, tests |

## W2 - Training & tracking (due 2026-12-13)

MLflow on DagsHub, training script, DVC pipeline, Phase 6 evaluation, reproducibility tests

| Order | Task | Owner | Labels |
|---|---|---|---|
| 7 | Track experiments with MLflow on DagsHub + training script | Oumaima | mlops, models |
| 8 | DVC pipeline dvc.yaml (prepare -> featurize -> train -> evaluate) | Oumaima | mlops |
| 9 | Phase 6 evaluation src/models/evaluate.py | Imen | models |
| 10 | Reproducibility tests (same input twice -> same output) | Imen | tests |

## W3 - Tuning, selection & serving (due 2026-12-20)

Phase 7 tuning, Phases 8-9 selection and interpretation, FastAPI serving, Phase 10 unsupervised

| Order | Task | Owner | Labels |
|---|---|---|---|
| 11 | Phase 7 hyperparameter tuning logged in MLflow | Oumaima | models, mlops |
| 12 | Phases 8-9: model selection, registry & interpretation | Imen | models |
| 13 | FastAPI serving with Pydantic v2 (/health, /predict, /predict_batch) | Oumaima | api, tests |
| 14 | Phase 10 unsupervised analysis | Oumaima | models |

## W4 - Interface & delivery (due 2026-12-24)

React interface, final notebook, report, slides, README, release v1.0

| Order | Task | Owner | Labels |
|---|---|---|---|
| 15 | React interface | Oumaima | frontend |
| 16 | Final notebook 04_final_pipeline.ipynb | Imen | docs |
| 17 | Report (PDF, 5-8 pages) | Imen | docs |
| 18 | Slides + live demo script | Imen | docs |
| 19 | README, architecture diagram & release v1.0 | Both | docs |
