"""Inference: from the data of a patient to a risk score, a risk group and its explanation.

It has no link with the web: the API calls it, and a script or a notebook can use it too.

    predictor = Predictor.load()
    predictor.predict([{"age_at_diagnosis": 61, "tumor_size": 23, ...}])

The saved pipeline contains the preprocessor, so a new patient goes through exactly the same
steps as the training patients, and nothing is fitted again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline

from src.config import get_path, load_config
from src.features.build_features import add_triple_negative, categories_to_str
from src.models.evaluate import risk_scores
from src.models.interpretation import explain_patients
from src.models.selection import final_model_path, risk_group

NPI = "nottingham_prognostic_index"
UNKNOWN = "unknown"


def input_columns(pipeline: Pipeline) -> list[str]:
    """The original columns that the pipeline really reads."""
    blocks = pipeline.named_steps["preprocessor"].transformers_
    return [column for name, _, columns in blocks if name != "remainder" for column in columns]


def nottingham_index(size_mm: pd.Series, nodes: pd.Series, grade: pd.Series, size_factor: float) -> pd.Series:
    """NPI = size_factor x size (mm) + grade (1-3) + node score (1: none, 2: 1 to 3, 3: 4 or more)."""
    node_score = np.select([nodes == 0, nodes <= 3], [1, 2], 3)
    return size_factor * size_mm + grade + node_score


def source_column(feature: str, columns: list[str]) -> str:
    """The original column of a transformed feature: `cohort_3.0` -> `cohort`."""
    feature = feature.removeprefix("missingindicator_")
    matches = [c for c in columns if feature == c or feature.startswith(f"{c}_")]
    return max(matches, key=len)


@dataclass
class Predictor:
    """The fitted pipeline with the choices of Phase 8 (threshold, risk groups)."""

    pipeline: Pipeline
    choice: dict[str, Any]
    cfg: dict[str, Any]

    @classmethod
    def load(cls, cfg: dict[str, Any] | None = None) -> Predictor:
        """Read the files written by `python -m src.models.selection`."""
        cfg = cfg or load_config()
        model_path = get_path("models_dir", cfg) / cfg["selection"]["model_file"]
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Run `python -m src.models.selection` first.")
        choice = yaml.safe_load(final_model_path(cfg).read_text(encoding="utf-8"))
        return cls(joblib.load(model_path), choice, cfg)

    def prepare(self, patients: list[dict[str, Any]]) -> pd.DataFrame:
        """One row per patient with the columns that the pipeline expects.

        The NPI is computed with the size factor found in METABRIC (0.002 per mm), because the
        model learned on that scale. The official factor is 0.02 per mm.
        """
        columns = input_columns(self.pipeline)
        table = pd.DataFrame(patients).reindex(
            columns=[c for c in columns if c not in (NPI, "triple_negative")])
        table[NPI] = self._npi(table, self.cfg["api"]["npi_size_factor_dataset"])
        # a new patient belongs to none of the 5 centres: "unknown" is encoded as 0 everywhere
        table["cohort"] = categories_to_str(table, self.cfg)["cohort"].astype(object).fillna(UNKNOWN)
        table = add_triple_negative(table, self.cfg)[columns]
        for column in self.cfg["features"]["nominal"] + list(self.cfg["features"]["ordinal"]):
            table[column] = table[column].astype(object).where(table[column].notna(), np.nan)
        for column in self.cfg["features"]["numerical"] + self.cfg["features"]["stage"]:
            if column in table:
                table[column] = pd.to_numeric(table[column])
        return table

    def predict(self, patients: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Risk score, risk group and explanation of each patient."""
        table = self.prepare(patients)
        scores = risk_scores(self.pipeline, table)
        rules = [self.choice["centre_unknown"] if centre == UNKNOWN else self.choice
                 for centre in table["cohort"]]
        groups = [str(risk_group(np.array([score]), rule["risk_cutpoints"])[0])
                  for score, rule in zip(scores, rules, strict=True)]
        npi = self._npi(table, self.cfg["api"]["npi_size_factor_official"])
        contributions = explain_patients(self.pipeline, table)
        shown = table.assign(**{NPI: npi.round(2)})       # the official NPI, not the internal scale
        asked = [c for c in table.columns if c not in (NPI, "triple_negative")]
        return [
            {
                "risk_score": float(scores[i]),
                "risk_group": groups[i],
                "observed_death_rate": rules[i]["risk_death_rates"][groups[i]],
                "at_risk": bool(scores[i] >= rules[i]["threshold"]),
                "npi": round(float(npi.iloc[i]), 2),
                "explanation": self._explain(contributions.iloc[i], shown.iloc[i]),
                "missing_fields": [c for c in asked if pd.isna(table[c].iloc[i])
                                   or (c == "cohort" and table[c].iloc[i] == UNKNOWN)],
            }
            for i in range(len(table))
        ]

    def _npi(self, table: pd.DataFrame, size_factor: float) -> pd.Series:
        return nottingham_index(pd.to_numeric(table["tumor_size"]),
                                pd.to_numeric(table["lymph_nodes_examined_positive"]),
                                pd.to_numeric(table["neoplasm_histologic_grade"]), size_factor)

    def _explain(self, contributions: pd.Series, patient: pd.Series) -> list[dict[str, Any]]:
        """The features that moved the score of this patient the most, strongest first."""
        columns = list(patient.index)
        by_column = contributions.groupby([source_column(f, columns) for f in contributions.index]).sum()
        by_column = by_column[by_column.abs() > 1e-9].sort_values(key=abs, ascending=False)
        return [
            {
                "feature": column,
                "value": None if pd.isna(patient[column]) else str(patient[column]),
                "contribution": round(float(value), 3),
                "effect": "raises the score" if value > 0 else "lowers the score",
            }
            for column, value in by_column.head(self.cfg["api"]["n_explanations"]).items()
        ]
