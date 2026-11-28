# Creates the PrognoGen backlog on GitHub: labels, milestones, issues and a Project board.
# Requirements: GitHub CLI (winget install --id GitHub.cli), then: gh auth login ; gh auth refresh -s project
# Run from the project folder: powershell -ExecutionPolicy Bypass -File .github\backlog\create_backlog.ps1

$repo  = 'Mayma9/metabric-ml1-project'
$owner = 'Mayma9'

function Invoke-Gh {
    $out = & gh @args
    if ($LASTEXITCODE -ne 0) { throw "gh $($args -join ' ') failed" }
    return $out
}

Write-Host 'Labels...'
Invoke-Gh label create data --color 1D76DB --description 'Data ingestion, validation, versioning' --repo $repo --force | Out-Null
Invoke-Gh label create features --color 5319E7 --description 'Feature engineering and preprocessing' --repo $repo --force | Out-Null
Invoke-Gh label create models --color D93F0B --description 'Training, evaluation, tuning, selection' --repo $repo --force | Out-Null
Invoke-Gh label create mlops --color 0E8A16 --description 'CI, DVC, MLflow, project structure' --repo $repo --force | Out-Null
Invoke-Gh label create api --color FBCA04 --description 'FastAPI serving' --repo $repo --force | Out-Null
Invoke-Gh label create frontend --color C2E0C6 --description 'React interface' --repo $repo --force | Out-Null
Invoke-Gh label create tests --color BFDADC --description 'Unit and integration tests' --repo $repo --force | Out-Null
Invoke-Gh label create docs --color D4C5F9 --description 'Notebook, report, slides, README' --repo $repo --force | Out-Null

Write-Host 'Milestones...'
$existing = Invoke-Gh api "repos/$repo/milestones?state=all" --jq '.[].title'
if ($existing -notcontains 'W1 - Foundations') { Invoke-Gh api "repos/$repo/milestones" -f title='W1 - Foundations' -f due_on=2026-12-06T23:59:59Z -f description='Backlog, CI, cookiecutter structure, config, DVC/DagsHub, src/data and src/features with tests' | Out-Null }
if ($existing -notcontains 'W2 - Training & tracking') { Invoke-Gh api "repos/$repo/milestones" -f title='W2 - Training & tracking' -f due_on=2026-12-13T23:59:59Z -f description='MLflow on DagsHub, training script, DVC pipeline, Phase 6 evaluation, reproducibility tests' | Out-Null }
if ($existing -notcontains 'W3 - Tuning, selection & serving') { Invoke-Gh api "repos/$repo/milestones" -f title='W3 - Tuning, selection & serving' -f due_on=2026-12-20T23:59:59Z -f description='Phase 7 tuning, Phases 8-9 selection and interpretation, FastAPI serving, Phase 10 unsupervised' | Out-Null }
if ($existing -notcontains 'W4 - Interface & delivery') { Invoke-Gh api "repos/$repo/milestones" -f title='W4 - Interface & delivery' -f due_on=2026-12-24T23:59:59Z -f description='React interface, final notebook, report, slides, README, release v1.0' | Out-Null }

Write-Host 'Project board...'
$proj = Invoke-Gh project create --owner $owner --title 'PrognoGen - Backlog' --format json | ConvertFrom-Json
$num = $proj.number
Invoke-Gh project link $num --owner $owner --repo metabric-ml1-project | Out-Null

Write-Host 'Issues...'
$tmp = [System.IO.Path]::GetTempFileName()
[System.IO.File]::WriteAllText($tmp, 'Run ruff and pytest automatically on every push to main and every pull request.
- [ ] `.github/workflows/ci.yml` runs on push and pull_request
- [ ] Installs `requirements.txt`, runs `ruff check` and `pytest`
- [ ] CI badge in README
- [ ] Branch protection on `main`: pull request + green CI required')
$url = Invoke-Gh issue create --repo $repo --title 'Set up GitHub Actions CI (lint + tests)' --body-file $tmp --label mlops --label tests --milestone 'W1 - Foundations' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, 'Target layout from the course slide: data/raw, data/processed, configs/config.yaml, src/data, src/features, src/models, tests.
- [ ] `src/` and each sub-folder are packages (`__init__.py`)
- [ ] `configs/config.yaml` holds paths, seed (42), test_size, CV folds, feature lists, model parameters, MLflow URI
- [ ] `src/config.py` loads the YAML; no hard-coded path or number left in src/
- [ ] Every script runs from the command line (`python -m src....`) and can be imported by the API
- [ ] Notebooks 01-03 still run')
$url = Invoke-Gh issue create --repo $repo --title 'Restructure the repo to the cookiecutter layout + configs/config.yaml' --body-file $tmp --label mlops --milestone 'W1 - Foundations' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] DagsHub repository connected to the GitHub repo (both team members have access)
- [ ] `dvc init`; `data/raw` and `data/processed` tracked by DVC; DagsHub configured as the DVC remote
- [ ] The CSV files are removed from Git and replaced by `.dvc` files
- [ ] Credentials kept out of Git (local config / environment variables)
- [ ] README explains `dvc pull`')
$url = Invoke-Gh issue create --repo $repo --title 'Version the data with DVC on DagsHub' --body-file $tmp --label mlops --label data --milestone 'W1 - Foundations' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, 'Port Phases 2 and 4 cleaning into small functions (input -> output).
- [ ] `src/data/make_dataset.py`: load raw CSV, drop the 2 rows and 8 columns, build the binary target, save `data/processed/metabric_clean.csv`; CLI entry point
- [ ] `src/data/validate.py`: schema checks (1,904 x 693 raw, 31/489/173 column groups, target values, no leakage column left)
- [ ] Unit tests in `tests/test_data.py` on a small fixture (CI must not need the real data)')
$url = Invoke-Gh issue create --repo $repo --title 'Ingestion & validation module src/data' --body-file $tmp --label data --label tests --milestone 'W1 - Foundations' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] `add_triple_negative()`, `add_proliferation_score()`, `binarize_mutations()`
- [ ] `select_frequent_mutations()` computed on the training set only (threshold from config)
- [ ] Pure functions: no global state, same input -> same output
- [ ] Unit tests in `tests/test_features.py`')
$url = Invoke-Gh issue create --repo $repo --title 'Feature engineering functions src/features/build_features.py' --body-file $tmp --label features --label tests --milestone 'W1 - Foundations' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] `make_preprocessor(keep=None)` built from the column groups in config (Phase 4 ColumnTransformer)
- [ ] Fitted pipeline saved with joblib and reused for inference (no refit at prediction time)
- [ ] Tests: 579 output columns on the full set, no NaN after transform, fitted on train only')
$url = Invoke-Gh issue create --repo $repo --title 'Preprocessor src/features/preprocessor.py' --body-file $tmp --label features --label tests --milestone 'W1 - Foundations' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, 'Replace manual result tables with MLflow runs (traceability).
- [ ] MLflow tracking URI from config; DagsHub credentials from environment variables
- [ ] `src/models/train.py` (CLI): trains the 6 baseline models on feature sets B and C with 5-fold stratified CV
- [ ] Each run logs parameters, CV metrics (ROC-AUC, PR-AUC, recall, F1, mean +/- std), fit time, the fitted pipeline
- [ ] Reproduces the Phase 5 numbers (LR clinical 0.713 +/- 0.012, NPI alone 0.676)')
$url = Invoke-Gh issue create --repo $repo --title 'Track experiments with MLflow on DagsHub + training script' --body-file $tmp --label mlops --label models --milestone 'W2 - Training & tracking' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] Stages call the src/ CLI entry points, with their dependencies and outputs declared
- [ ] Parameters read from configs/config.yaml
- [ ] `dvc repro` runs the whole project from raw data to evaluation')
$url = Invoke-Gh issue create --repo $repo --title 'DVC pipeline dvc.yaml (prepare -> featurize -> train -> evaluate)' --body-file $tmp --label mlops --milestone 'W2 - Training & tracking' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] Confusion matrices, precision / recall / F1 (per class, macro, weighted)
- [ ] ROC and precision-recall curves; train vs validation scores (overfitting check, especially on set C)
- [ ] Error analysis: which patients are misclassified
- [ ] Figures and metrics logged to MLflow; notebook section 6 with interpretation')
$url = Invoke-Gh issue create --repo $repo --title 'Phase 6 evaluation src/models/evaluate.py' --body-file $tmp --label models --milestone 'W2 - Training & tracking' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, 'The professor''s point: running twice must not give two different results.
- [ ] Split, preprocessing and predictions identical across two runs (seed from config)
- [ ] Inference uses the saved fitted pipeline, never refits
- [ ] Tests run in CI')
$url = Invoke-Gh issue create --repo $repo --title 'Reproducibility tests (same input twice -> same output)' --body-file $tmp --label tests --milestone 'W2 - Training & tracking' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] `src/models/tune.py`: RandomizedSearchCV (n_iter=50) then GridSearchCV around the best region, top models on sets B and C
- [ ] Parameter grids in config; every trial logged in MLflow
- [ ] Validation curves for 1-2 key hyperparameters (e.g. C of Logistic Regression)
- [ ] Before / after comparison table')
$url = Invoke-Gh issue create --repo $repo --title 'Phase 7 hyperparameter tuning logged in MLflow' --body-file $tmp --label models --label mlops --milestone 'W3 - Tuning, selection & serving' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] Comparison table from MLflow runs: CV score, std, test score, training time
- [ ] Final model registered in the MLflow Model Registry; test set evaluated once
- [ ] Feature importance, permutation importance, PDPs for 2-3 features
- [ ] Paragraph linking the top features to breast-cancer biology; answer to the central question (B vs C vs NPI)')
$url = Invoke-Gh issue create --repo $repo --title 'Phases 8-9: model selection, registry & interpretation' --body-file $tmp --label models --milestone 'W3 - Tuning, selection & serving' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] `src/models/predict.py`: loads the registered model, predicts one record or a batch
- [ ] `src/api/main.py`: GET /health, POST /predict, POST /predict_batch (JSON)
- [ ] `src/api/schemas.py`: Pydantic v2 models with types, ranges and allowed categories
- [ ] Swagger docs at /docs; tests with FastAPI TestClient in CI')
$url = Invoke-Gh issue create --repo $repo --title 'FastAPI serving with Pydantic v2 (/health, /predict, /predict_batch)' --body-file $tmp --label api --label tests --milestone 'W3 - Tuning, selection & serving' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] PCA of the 489 genes in 2D, coloured by target and by PAM50; PCA as preprocessing test
- [ ] K-Means vs PAM50 (adjusted Rand index, cluster profiles); k chosen with elbow / silhouette
- [ ] DBSCAN: eps from a k-distance plot; noise points vs EDA outliers
- [ ] Code in src/, runs logged in MLflow, notebook section 10 with synthesis')
$url = Invoke-Gh issue create --repo $repo --title 'Phase 10 unsupervised analysis' --body-file $tmp --label models --milestone 'W3 - Tuning, selection & serving' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] React app (Vite) in `frontend/`
- [ ] Patient form -> POST /predict, shows the predicted risk with a clear ''academic demo, not a clinical tool'' note
- [ ] CSV/JSON upload -> POST /predict_batch, results table
- [ ] CORS configured in the API; run instructions in README')
$url = Invoke-Gh issue create --repo $repo --title 'React interface' --body-file $tmp --label frontend --milestone 'W4 - Interface & delivery' --assignee Mayma9
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] Imports the src/ functions (no copied code)
- [ ] Sections 1-10 with the guide''s exact titles, interpretation under every plot
- [ ] Restart Kernel & Run All passes')
$url = Invoke-Gh issue create --repo $repo --title 'Final notebook 04_final_pipeline.ipynb' --body-file $tmp --label docs --milestone 'W4 - Interface & delivery' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] Structure from the guide (Appendix B): introduction, data & EDA, methodology, results, conclusion & limitations, references
- [ ] Includes the MLOps architecture (DVC, MLflow, FastAPI, React) and the limitations (censoring, competing risk)')
$url = Invoke-Gh issue create --repo $repo --title 'Report (PDF, 5-8 pages)' --body-file $tmp --label docs --milestone 'W4 - Interface & delivery' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, '- [ ] 10-15 slides following the guide''s defense structure
- [ ] Demo script: MLflow UI, Swagger /predict, React form
- [ ] Both team members present')
$url = Invoke-Gh issue create --repo $repo --title 'Slides + live demo script' --body-file $tmp --label docs --milestone 'W4 - Interface & delivery' --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
[System.IO.File]::WriteAllText($tmp, 'Owners: both.
- [ ] README: setup, `dvc pull`, `dvc repro`, MLflow link, `uvicorn`, frontend, tests
- [ ] Architecture diagram (data -> DVC -> training -> MLflow -> API -> React)
- [ ] Tag release v1.0; rehearse the defense')
$url = Invoke-Gh issue create --repo $repo --title 'README, architecture diagram & release v1.0' --body-file $tmp --label docs --milestone 'W4 - Interface & delivery' --assignee Mayma9 --assignee imenHi
Invoke-Gh project item-add $num --owner $owner --url $url | Out-Null
Write-Host "  created $url"
Remove-Item $tmp

Write-Host 'Done. Open the project board on GitHub: Your profile > Projects > PrognoGen - Backlog'
