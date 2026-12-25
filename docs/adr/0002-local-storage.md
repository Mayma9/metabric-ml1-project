# ADR 2: data, models and experiments stay on one computer

**Status:** accepted | **Date:** 2026-12-25 | **Issue:** #20

## Context

DVC is required for the data, and the instructor asked not to use DagsHub. DVC still needs a place to store the files, and MLflow a place to store the experiments. The project is shown on one computer, possibly without Internet.

## Decision

DVC stores the files in a lakeFS server that runs on the same computer. MLflow writes to a local SQLite file. A release also contains a zip with the data and the final model, so nobody needs our lakeFS to run the project.

## Options considered

| Option | For | Against |
|---|---|---|
| **A. Local lakeFS + local MLflow** (chosen) | Free, works offline, S3 interface identical to a cloud one, branches and commits on the data | Nobody else can pull; lost with the computer unless there is a release |
| B. DagsHub | Data and experiments online, shared | Excluded by the instructor |
| C. Amazon S3 or Google Drive | Shared, backed up | Account, keys and possible cost; needs Internet on the day of the defense |
| D. A folder as DVC remote | Simplest | No history of the data versions, nothing close to a real data lake |

## Consequences

- To move to the cloud, only the address in `.dvc/config` changes, because lakeFS uses the S3 protocol.
- The lakeFS keys stay in `.dvc/config.local`, which is never committed.
- Each release must contain the zip made by `scripts/package.py`; it is also the backup of the data.
- GitHub Actions cannot read the data, so the tests that need it are skipped there.
