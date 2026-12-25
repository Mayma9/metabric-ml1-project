"""Format of the requests and of the answers (Pydantic v2).

Pydantic checks every value before it reaches the model. A wrong value (negative age, unknown
subtype, misspelled field) gives an error 422 that names the field.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "age_at_diagnosis": 61, "tumor_size": 45, "lymph_nodes_examined_positive": 6,
    "neoplasm_histologic_grade": 3, "pam50_subtype": "LumB", "integrative_cluster": "5", "tumor_stage": 3,
    "er_status": "Positive", "pr_status": "Negative", "her2_status": "Positive",
    "inferred_menopausal_state": "Post", "type_of_breast_surgery": "MASTECTOMY", "chemotherapy": True,
    "hormone_therapy": True, "radio_therapy": True,
}
EXAMPLE_LOW = {
    "age_at_diagnosis": 58, "tumor_size": 14, "lymph_nodes_examined_positive": 0,
    "neoplasm_histologic_grade": 1, "pam50_subtype": "LumA", "integrative_cluster": "3",
    "er_status": "Positive", "pr_status": "Positive", "her2_status": "Negative",
}
Status = Literal["Positive", "Negative"]


class Patient(BaseModel):
    """Clinical data of one patient. The first five fields are required.

    An optional field left empty is replaced by the most frequent (or median) value of the training
    patients, and it is listed in `missing_fields` of the answer.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    age_at_diagnosis: float = Field(ge=18, le=110, description="Age at diagnosis, in years")
    tumor_size: float = Field(gt=0, le=200, description="Tumour size, in mm")
    lymph_nodes_examined_positive: int = Field(ge=0, le=60, description="Number of positive lymph nodes")
    neoplasm_histologic_grade: Literal[1, 2, 3] = Field(description="Histologic grade")
    pam50_subtype: Literal["LumA", "LumB", "Her2", "Basal", "claudin-low", "Normal", "NC"] = Field(
        description="PAM50 + claudin-low subtype (NC = not classified)")

    integrative_cluster: Literal["1", "2", "3", "4ER+", "4ER-", "5", "6", "7", "8", "9", "10"] | None = None
    three_gene_subtype: Literal[
        "ER+/HER2- Low Prolif", "ER+/HER2- High Prolif", "ER-/HER2-", "HER2+"] | None = Field(
        default=None, description="3-gene classifier subtype")
    er_status: Status | None = None
    pr_status: Status | None = None
    her2_status: Status | None = None
    her2_status_measured_by_snp6: Literal["NEUTRAL", "GAIN", "LOSS", "UNDEF"] | None = None
    tumor_stage: Literal[0, 1, 2, 3, 4] | None = None
    cellularity: Literal["Low", "Moderate", "High"] | None = None
    tumor_other_histologic_subtype: Literal[
        "Ductal/NST", "Mixed", "Lobular", "Medullary", "Mucinous", "Tubular/ cribriform", "Other",
        "Metaplastic"] | None = None
    primary_tumor_laterality: Literal["Left", "Right"] | None = None
    inferred_menopausal_state: Literal["Pre", "Post"] | None = None
    type_of_breast_surgery: Literal["MASTECTOMY", "BREAST CONSERVING"] | None = None
    mutation_count: int | None = Field(default=None, ge=0, le=500, description="Number of mutations")
    chemotherapy: bool = False
    hormone_therapy: bool = False
    radio_therapy: bool = False
    cohort: Literal[1, 2, 3, 4, 5] | None = Field(
        default=None, description="METABRIC centre. Leave empty for a new patient.")

    def to_row(self) -> dict[str, Any]:
        """The same data with the column names of the METABRIC table."""
        row = self.model_dump()
        row["pam50_+_claudin-low_subtype"] = row.pop("pam50_subtype")
        row["3-gene_classifier_subtype"] = row.pop("three_gene_subtype")
        for treatment in ("chemotherapy", "hormone_therapy", "radio_therapy"):
            row[treatment] = int(row[treatment])
        return row


class Batch(BaseModel):
    """Several patients in one request."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [{"patients": [EXAMPLE, EXAMPLE_LOW]}]})

    patients: list[Patient] = Field(min_length=1, max_length=1000)


class Contribution(BaseModel):
    feature: str
    value: str | None
    contribution: float = Field(description="Effect on the log-odds of the score")
    effect: Literal["raises the score", "lowers the score"] = Field(
        description="An association, not a cause: treated patients often had a more serious cancer")


class Prediction(BaseModel):
    risk_score: float = Field(
        ge=0, le=1, description="Score that ranks the patients. It is NOT a probability of death.")
    risk_group: Literal["low", "medium", "high"]
    observed_death_rate: float = Field(
        description="Share of the training patients of this group who died of breast cancer")
    at_risk: bool = Field(description="True above the threshold that finds 80% of the deaths")
    npi: float = Field(description="Nottingham Prognostic Index, official formula, for comparison")
    explanation: list[Contribution]
    missing_fields: list[str]


class BatchPrediction(BaseModel):
    count: int
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ok", "model not loaded"]
    model_loaded: bool
    model_name: str | None = None
    api_version: str
