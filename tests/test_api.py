"""Tests of the inference module and of the API, on a small model trained on toy patients."""

import mimetypes

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.reference import histogram
from src.api.schemas import EXAMPLE, EXAMPLE_LOW, Patient
from src.config import PROJECT_ROOT
from src.features.build_features import build_features
from src.features.preprocessor import FEATURE_SET_B
from src.models.predict import NPI, Predictor, input_columns, nottingham_index, source_column
from src.models.train import make_pipeline

NEW_PATIENT = {"threshold": 0.3, "risk_cutpoints": [0.25, 0.45],
               "risk_death_rates": {"low": 0.2, "medium": 0.4, "high": 0.6}}
CHOICE = {"model": "toy", "threshold": 0.4, "risk_cutpoints": [0.35, 0.55],
          "risk_death_rates": {"low": 0.1, "medium": 0.3, "high": 0.5}, "centre_unknown": NEW_PATIENT}


@pytest.fixture
def predictor(toy_cfg, toy_patients):
    X = build_features(toy_patients, toy_cfg)
    y = pd.Series(np.tile([0, 1, 0], len(X))[: len(X)], index=X.index)
    pipeline = make_pipeline("logistic_regression", FEATURE_SET_B, X, y, toy_cfg)
    return Predictor(pipeline.fit(X, y), CHOICE, toy_cfg)


@pytest.fixture
def client(predictor):
    with TestClient(create_app(predictor)) as c:
        yield c


# ---------------------------------------------------------------- inference


def test_nottingham_index_follows_the_official_formula():
    npi = nottingham_index(pd.Series([20, 20, 50]), pd.Series([0, 3, 4]), pd.Series([1, 2, 3]), 0.02)
    assert npi.tolist() == pytest.approx([2.4, 4.4, 7.0])


def test_source_column_keeps_the_longest_match():
    columns = ["her2_status", "her2_status_measured_by_snp6", "tumor_stage"]
    assert source_column("her2_status_measured_by_snp6_GAIN", columns) == "her2_status_measured_by_snp6"
    assert source_column("her2_status_Positive", columns) == "her2_status"
    assert source_column("missingindicator_tumor_stage", columns) == "tumor_stage"


def test_prepare_gives_the_columns_of_the_model(predictor):
    table = predictor.prepare([Patient(**EXAMPLE).to_row(), Patient(**{**EXAMPLE, "cohort": 3}).to_row()])
    assert list(table.columns) == input_columns(predictor.pipeline)
    assert table["cohort"].tolist() == ["unknown", "3.0"]
    assert table[NPI].iloc[0] == pytest.approx(0.002 * 45 + 3 + 3)       # the scale the model learned


def test_every_schema_field_is_a_model_input(predictor):
    computed = {NPI, "triple_negative"}
    assert set(Patient(**EXAMPLE).to_row()) == set(input_columns(predictor.pipeline)) - computed


def test_triple_negative_is_computed(predictor):
    negative = {"er_status": "Negative", "pr_status": "Negative", "her2_status": "Negative"}
    table = predictor.prepare([Patient(**{**EXAMPLE, **negative}).to_row(), Patient(**EXAMPLE).to_row()])
    assert table["triple_negative"].tolist() == [1, 0]


def test_load_without_a_model_says_what_to_do(toy_cfg, tmp_path):
    toy_cfg["paths"]["models_dir"] = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="src.models.selection"):
        Predictor.load(toy_cfg)


def test_decision_rule_depends_on_the_centre(predictor):
    known, new = predictor.predict(
        [Patient(**{**EXAMPLE, "cohort": 3}).to_row(), Patient(**EXAMPLE).to_row()])
    assert known["observed_death_rate"] == CHOICE["risk_death_rates"][known["risk_group"]]
    assert new["observed_death_rate"] == NEW_PATIENT["risk_death_rates"][new["risk_group"]]


# ---------------------------------------------------------------- endpoints


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["model_name"] == "toy"


def test_predict_returns_a_complete_answer(client):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert body["observed_death_rate"] == NEW_PATIENT["risk_death_rates"][body["risk_group"]]
    assert body["at_risk"] == (body["risk_score"] >= NEW_PATIENT["threshold"])
    assert body["npi"] == pytest.approx(6.9)
    assert "cohort" in body["missing_fields"] and "tumor_size" not in body["missing_fields"]
    assert body["explanation"]


def test_predict_works_with_the_required_fields_only(client):
    required = {name for name, field in Patient.model_fields.items() if field.is_required()}
    response = client.post("/predict", json={k: EXAMPLE[k] for k in required})
    assert response.status_code == 200
    assert "tumor_stage" in response.json()["missing_fields"]


@pytest.mark.parametrize("change", [
    {"age_at_diagnosis": -3}, {"tumor_size": 0}, {"neoplasm_histologic_grade": 4},
    {"pam50_subtype": "LumC"}, {"cellularity": "Very high"}, {"tumour_size": 20},
])
def test_wrong_values_are_refused(client, change):
    response = client.post("/predict", json={**EXAMPLE, **change})
    assert response.status_code == 422
    assert next(iter(change)) in response.text                    # the error names the field


def test_a_missing_required_field_is_refused(client):
    patient = {k: v for k, v in EXAMPLE.items() if k != "tumor_size"}
    assert client.post("/predict", json=patient).status_code == 422


def test_batch_gives_the_same_answers_as_single_calls(client):
    body = client.post("/predict_batch", json={"patients": [EXAMPLE, EXAMPLE_LOW]}).json()
    single = [client.post("/predict", json=p).json() for p in (EXAMPLE, EXAMPLE_LOW)]
    assert body["count"] == 2
    for batch, alone in zip(body["predictions"], single, strict=True):
        assert batch["risk_score"] == pytest.approx(alone["risk_score"])
        assert batch["risk_group"] == alone["risk_group"]


def test_empty_batch_is_refused(client):
    assert client.post("/predict_batch", json={"patients": []}).status_code == 422


def test_without_a_model_the_api_answers_503(monkeypatch):
    def no_model(cfg=None):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(Predictor, "load", no_model)
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["status"] == "model not loaded"
        assert c.post("/predict", json=EXAMPLE).status_code == 503


# ---------------------------------------------------------------- interface


def test_the_interface_is_served_without_hiding_the_endpoints(predictor, tmp_path):
    mimetypes.add_type("text/plain", ".js")      # what some Windows computers declare
    (tmp_path / "index.html").write_text("<h1>PrognoGen</h1>", encoding="utf-8")
    (tmp_path / "app.js").write_text("1", encoding="utf-8")
    with TestClient(create_app(predictor, interface=tmp_path)) as c:
        assert "PrognoGen" in c.get("/").text
        assert c.get("/app.js").headers["content-type"].startswith("text/javascript")
        assert c.get("/health").json()["model_loaded"]


def test_the_api_works_without_the_interface(predictor, tmp_path):
    with TestClient(create_app(predictor, interface=tmp_path)) as c:
        assert c.get("/").status_code == 404 and c.get("/health").status_code == 200


def test_histogram_counts_every_patient_once():
    counts = histogram(np.array([0.05, 0.15, 0.95, 1.0]), pd.Series([0, 1, 1, 0]), bins=10)
    assert counts["survived"][0] == 1 and counts["died"][1] == 1
    assert sum(counts["survived"]) + sum(counts["died"]) == 4


def test_the_form_has_every_field_of_the_api():
    form = (PROJECT_ROOT / "frontend/src/fields.js").read_text(encoding="utf-8")
    missing = [name for name in Patient.model_fields if f"name: '{name}'" not in form]
    assert missing == ["cohort"]      # a new patient has no cohort, so the form does not ask for it
