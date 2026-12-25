# Architecture

How the parts of PrognoGen fit together, and why. The commands are in the [user guide](guide.md).

## Requirements

| Requirement | Consequence |
|---|---|
| Same input, same output (project guide and instructor) | One seed, exact library versions, DVC hashes, tests that run the project twice |
| No data leakage | The preprocessing is inside the scikit-learn Pipeline, fitted on the training folds only |
| Data versioning without DagsHub (instructor) | DVC + lakeFS, MLflow in a local file |
| One computer, demo without Internet | Everything runs on `127.0.0.1` |
| Classical machine learning only (project guide) | No GPU: the longest step is the tuning, up to 30 minutes |

Out of scope: user accounts, a public server, many users at the same time.

## Training

```mermaid
flowchart LR
    raw[(raw CSV)] --> prepare --> clean[(clean CSV)]
    clean --> train & evaluate & tune & unsupervised
    raw --> evaluate
    tune -- best_params.yaml --> select & interpret & interface
    clean --> select
    select -- final_model.yaml --> interpret & interface
    select --> joblib[(final_model.joblib)]
    interface --> reference[(reference.json)]
```

Each box is a stage of `dvc.yaml`. DVC compares the hash of the inputs with `dvc.lock` and runs only what changed. The test set is opened in `select`, after the choice of the model.

## One prediction

```mermaid
sequenceDiagram
    participant B as Browser (React)
    participant A as FastAPI
    participant P as Pydantic
    participant M as Predictor
    Note over A,M: the model is loaded once, when the server starts
    B->>A: POST /predict, 250 ms after the last change
    A->>P: check types, limits, field names
    alt wrong value
        P-->>B: 422 with the name of the field
    else
        P->>M: one row with the METABRIC column names
        M->>M: compute NPI, fill the gaps, score, risk group, explanation
        M-->>B: score, group, observed death rate, NPI, contributions
    end
```

The cohort is unknown for a new patient, so she gets a threshold and risk groups that were measured on the training patients with the cohort hidden (`centre_unknown` in `configs/final_model.yaml`).

## Where each thing is stored

| What | Where | Why there |
|---|---|---|
| Code, settings, metrics, `dvc.lock` | Git | Small text files, readable in a pull request |
| Data, models, figures | lakeFS, through DVC | Large or binary files; Git keeps their hash |
| Parameters and results of every experiment | MLflow (`mlflow.db`) | A history to search and compare, not needed to run the project |
| Built interface | Git (`frontend/dist`) | The demo needs no Node.js ([ADR 1](adr/0001-serve-the-interface-from-fastapi.md)) |

## When something fails

| Problem | What happens |
|---|---|
| No trained model | The API starts, `/health` says so, `/predict` answers 503 with the command to run |
| Wrong or misspelled value | 422, and the form shows the message next to the field |
| API stopped | The interface says how to start it |
| Raw file different from the expected one | `validate.py` stops the pipeline before writing anything |
| lakeFS stopped | Only `dvc push` and `dvc pull` fail; training and predictions still work |

## Known limits of this design

- The data stored in lakeFS is on one computer. Another person takes it from the zip of the release.
- GitHub Actions has no data, so the 16 tests that need it run only on a computer that has it.
- The built interface must be rebuilt by hand after a change of `frontend/src`.
- The model is a pickle file (joblib): load only a file from this project.

For a real service, the next steps would be a shared S3 storage instead of the local lakeFS, the build and the data tests in GitHub Actions, and user accounts on the API.

## Decisions

- [ADR 1: FastAPI serves the built React interface](adr/0001-serve-the-interface-from-fastapi.md)
- [ADR 2: data, models and experiments stay on one computer](adr/0002-local-storage.md)
