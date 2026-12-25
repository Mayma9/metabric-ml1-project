"""Reference numbers shown by the React interface (aggregated: no individual patient).

    python -m src.api.reference      # writes frontend/src/data/reference.json

The interface places a new patient among the training patients. A new patient comes from none of the
METABRIC cohorts, so the scores are out-of-fold scores computed with the cohort hidden.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.config import PROJECT_ROOT, load_config
from src.data.make_dataset import load_processed, split_data
from src.models.evaluate import out_of_fold, risk_scores
from src.models.predict import NPI, UNKNOWN, nottingham_index
from src.models.selection import bootstrap_auc, final_model_path, interval
from src.models.tune import best_params_path, load_results, tuned_pipeline


def histogram(scores: np.ndarray, y: pd.Series, bins: int) -> dict[str, list[int]]:
    """Number of patients in each score interval between 0 and 1, for the two outcomes."""
    edges = np.linspace(0, 1, bins + 1)
    truth = y.to_numpy()
    return {name: np.histogram(scores[truth == value], edges)[0].tolist()
            for name, value in (("survived", 0), ("died", 1))}


def build_reference(cfg: dict[str, Any]) -> dict[str, Any]:
    """Everything the interface shows besides the answers of the API."""
    X, y = load_processed(cfg=cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    choice = yaml.safe_load(final_model_path(cfg).read_text(encoding="utf-8"))
    pipeline = tuned_pipeline(choice["model"], X_train, y_train, cfg, load_results(best_params_path(cfg)))
    centre = cfg["interpretation"]["centre_column"]
    hidden = out_of_fold(pipeline, X_train, y_train, cfg, hidden=centre)["scores"]

    pipeline.fit(X_train, y_train)
    known_test = risk_scores(pipeline, X_test)
    new_test = risk_scores(pipeline, X_test.assign(**{centre: UNKNOWN}))
    rule = choice["centre_unknown"]
    flagged = new_test >= rule["threshold"]
    died = y_test.to_numpy() == 1
    # the official NPI needs the size, the nodes and the grade: compared on the patients who have all three
    official = nottingham_index(X_test["tumor_size"], X_test["lymph_nodes_examined_positive"],
                                X_test["neoplasm_histologic_grade"], cfg["api"]["npi_size_factor_official"])
    complete = official.notna().to_numpy()
    compared = {"new": new_test[complete], "npi": official[complete].to_numpy()}
    samples = bootstrap_auc(y_test[complete], compared,
                            cfg["selection"]["n_bootstrap"], cfg["project"]["seed"])
    gain_low, gain_high = interval(samples["new"] - samples["npi"])
    return {
        "training_patients": len(X_train),
        "histogram": histogram(hidden, y_train, cfg["api"]["histogram_bins"]),
        "threshold": rule["threshold"],
        "cutpoints": rule["risk_cutpoints"],
        "death_rates": rule["risk_death_rates"],
        "test": {
            "patients": len(X_test),
            "deaths": int(died.sum()),
            "auc_known_cohort": round(float(roc_auc_score(y_test, known_test)), 3),
            "auc_new_patient": round(float(roc_auc_score(y_test, new_test)), 3),
            "auc_npi": round(float(roc_auc_score(y_test, X_test[NPI])), 3),
            "official_npi": {
                "patients": int(complete.sum()),
                "auc_npi": round(float(roc_auc_score(y_test[complete], official[complete])), 3),
                "auc_new_patient": round(float(roc_auc_score(y_test[complete], new_test[complete])), 3),
                "auc_known_cohort": round(float(roc_auc_score(y_test[complete], known_test[complete])), 3),
                "gain_interval": [round(gain_low, 3), round(gain_high, 3)],
            },
            "deaths_found": int((flagged & died).sum()),
            "false_alarms": int((flagged & ~died).sum()),
        },
    }


def main() -> None:
    cfg = load_config()
    path = PROJECT_ROOT / cfg["api"]["reference_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_reference(cfg), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Written: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
