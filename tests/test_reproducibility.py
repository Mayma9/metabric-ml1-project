"""Running the project twice must give the same results.

Three levels:
- same computer: the same data, and the same scores up to the rounding of the last digits;
- another computer: the same results with a small tolerance;
- a trained model: it only predicts, it never learns from the patients it scores.

Other files already check single functions (split, cross-validation, search, bootstrap, K-means).
"""

import ast
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.api.main import create_app
from src.api.schemas import EXAMPLE, EXAMPLE_LOW
from src.config import PROJECT_ROOT, get_path, load_config
from src.data.make_dataset import load_processed, make_dataset, split_data, split_xy
from src.features.preprocessor import FEATURE_SET_B, FEATURE_SET_C
from src.models.evaluate import risk_scores
from src.models.predict import Predictor
from src.models.train import MODEL_CLASSES, make_cv, make_pipeline
from src.models.tune import best_params_path, load_results, tuned_pipeline

SEED = load_config()["project"]["seed"]
ROUNDING = 1e-10        # parallel threads can add numbers in another order, which changes the 16th digit

# From the raw file to the scores of the six models, as a user would run it.
WHOLE_CHAIN = f"""
import sys
import numpy as np
from src.config import load_config
from src.data.make_dataset import load_processed, run, split_data
from src.models.train import MODEL_CLASSES, make_pipeline

raw, config, clean, scores = sys.argv[1:]
cfg = load_config(config)
run(raw, clean, cfg)
X, y = load_processed(clean, cfg)
X_train, X_test, y_train, _ = split_data(X, y, cfg)
models = {{name: make_pipeline(name, {FEATURE_SET_C!r}, X_train, y_train, cfg).fit(X_train, y_train)
          for name in MODEL_CLASSES}}
np.savez(scores, patients=X_test.index, **{{n: m.predict_proba(X_test) if hasattr(m, "predict_proba")
                                           else m.decision_function(X_test) for n, m in models.items()}})
"""


@pytest.fixture
def toy_xy(toy_patients, toy_cfg):
    return split_xy(make_dataset(toy_patients, toy_cfg), toy_cfg)


# ---------------------------------------------------------------- same computer


def test_two_separate_runs_give_the_same_data_and_the_same_scores(toy_patients, toy_cfg, tmp_path):
    """Two new Python processes: Python orders the texts of a set differently in each of them, so a
    result that depends on that order would pass a test written inside one process."""
    toy_patients.to_csv(tmp_path / "raw.csv", index=False)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(toy_cfg, sort_keys=False), encoding="utf-8")
    for run in ("1", "2"):
        files = [tmp_path / f for f in ("raw.csv", "config.yaml", f"clean{run}.csv", f"scores{run}.npz")]
        done = subprocess.run(
            [sys.executable, "-c", WHOLE_CHAIN, *map(str, files)], cwd=PROJECT_ROOT, capture_output=True,
            text=True, env={**os.environ, "PYTHONHASHSEED": run, "PYTHONPATH": str(PROJECT_ROOT)})
        assert done.returncode == 0, done.stderr

    assert (tmp_path / "clean1.csv").read_bytes() == (tmp_path / "clean2.csv").read_bytes()
    with np.load(tmp_path / "scores1.npz") as first, np.load(tmp_path / "scores2.npz") as second:
        assert set(first.files) == {"patients", *MODEL_CLASSES}
        for name in first.files:
            np.testing.assert_allclose(first[name], second[name], rtol=0, atol=ROUNDING, err_msg=name)


# ---------------------------------------------------------------- the seed


def random_states(estimator):
    return {k: v for k, v in estimator.get_params().items() if k.endswith("random_state")}


@pytest.mark.parametrize("name", [n for n in MODEL_CLASSES if n != "knn"])      # KNN has no random part
def test_every_baseline_uses_the_seed_of_the_config(name, toy_xy, cfg):
    states = random_states(make_pipeline(name, FEATURE_SET_C, *toy_xy, cfg))
    assert states and set(states.values()) == {SEED}


@pytest.mark.parametrize("name", list(load_config()["tuning"]["searches"]))
def test_every_tuned_model_uses_the_seed_of_the_config(name, toy_xy, cfg):
    states = random_states(tuned_pipeline(name, *toy_xy, cfg, load_results(best_params_path(cfg))))
    assert states and set(states.values()) == {SEED}


def test_the_seed_of_the_config_really_controls_the_split_and_the_folds(toy_xy, cfg):
    X, y = toy_xy
    test_patients, folds = split_data(X, y, cfg)[1].index, list(make_cv(cfg).split(X, y))
    cfg["project"]["seed"] = SEED + 1
    assert not test_patients.equals(split_data(X, y, cfg)[1].index)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(folds, make_cv(cfg).split(X, y)))


def unseeded_calls(code):
    """Lines that draw random numbers without a seed: default_rng(), np.random.rand(...), import random."""
    lines = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import) and any(alias.name == "random" for alias in node.names):
            lines.append(node.lineno)
        if isinstance(node, ast.Call):
            text = ast.unparse(node.func)
            no_seed = text.endswith("default_rng") and not node.args and not node.keywords
            old_style = text.startswith(("np.random.", "numpy.random.")) and not text.endswith("default_rng")
            if no_seed or old_style:
                lines.append(node.lineno)
    return sorted(lines)


def test_no_script_draws_random_numbers_without_a_seed():
    assert unseeded_calls("rng = np.random.default_rng()\nx = np.random.rand(3)\nimport random") == [1, 2, 3]
    assert unseeded_calls("rng = np.random.default_rng(seed)\nx = rng.normal()") == []
    found = {str(path.relative_to(PROJECT_ROOT)): lines for path in (PROJECT_ROOT / "src").rglob("*.py")
             if (lines := unseeded_calls(path.read_text(encoding="utf-8")))}
    assert not found


# ---------------------------------------------------------------- a trained model only predicts


@pytest.fixture
def predictor(toy_xy, toy_cfg):
    rule = {"threshold": 0.4, "risk_cutpoints": [0.35, 0.55],
            "risk_death_rates": {"low": 0.1, "medium": 0.3, "high": 0.5}}
    pipeline = make_pipeline("logistic_regression", FEATURE_SET_B, *toy_xy, toy_cfg).fit(*toy_xy)
    return Predictor(pipeline, {"model": "toy", **rule, "centre_unknown": rule}, toy_cfg)


def test_the_api_never_trains_and_never_changes_the_model(predictor, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the model was trained during a prediction")

    steps = [Pipeline, *(type(step) for _, step in predictor.pipeline.steps)]
    for step in steps:
        for method in ("fit", "fit_transform"):
            if hasattr(step, method):
                monkeypatch.setattr(step, method, forbidden)
    before = joblib.hash(predictor.pipeline)
    with TestClient(create_app(predictor)) as client:
        first = client.post("/predict", json=EXAMPLE).json()
        client.post("/predict_batch", json={"patients": [EXAMPLE_LOW] * 20})      # other patients in between
        assert client.post("/predict", json=EXAMPLE).json() == first
    assert joblib.hash(predictor.pipeline) == before


def test_a_score_does_not_depend_on_the_other_patients(predictor, toy_xy):
    X = toy_xy[0]
    together = pd.Series(risk_scores(predictor.pipeline, X), index=X.index)
    reverse = X.iloc[::-1]
    reversed_scores = risk_scores(predictor.pipeline, reverse)
    np.testing.assert_allclose(reversed_scores, together[reverse.index], rtol=0, atol=ROUNDING)
    alone = risk_scores(predictor.pipeline, X.iloc[[7]])[0]
    assert alone == pytest.approx(together.iloc[7], abs=ROUNDING)


# ---------------------------------------------------------------- another computer


def test_the_libraries_have_an_exact_version():
    lines = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [line.split("#")[0].strip() for line in lines]
    assert not [p for p in packages if p and "==" not in p]


@pytest.fixture(scope="module")
def final():
    """The final model trained again, on the real data. Skipped without the data (in CI for example)."""
    cfg = load_config()
    if not get_path("processed_data", cfg).exists():
        pytest.skip("processed data not available (run `dvc pull`)")
    choice = yaml.safe_load((PROJECT_ROOT / cfg["selection"]["choice_file"]).read_text(encoding="utf-8"))
    X_train, X_test, y_train, y_test = split_data(*load_processed(cfg=cfg), cfg)
    pipeline = tuned_pipeline(choice["model"], X_train, y_train, cfg, load_results(best_params_path(cfg)))
    scores = risk_scores(pipeline.fit(X_train, y_train), X_test)
    return {"cfg": cfg, "choice": choice, "X_test": X_test, "y_test": y_test, "scores": scores}


def test_training_again_gives_the_results_of_the_report(final):
    """report/metrics/test.json was written on another day, maybe on another computer."""
    file = get_path("metrics_dir", final["cfg"]) / "test.json"
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert roc_auc_score(final["y_test"], final["scores"]) == pytest.approx(
        saved["roc_auc"][final["choice"]["model"]], abs=1e-3)
    flagged = final["scores"] >= final["choice"]["threshold"]
    assert flagged[final["y_test"] == 1].mean() == pytest.approx(saved["at_threshold"]["recall"], abs=1e-3)


def test_the_saved_model_is_the_one_that_the_code_produces(final):
    path = get_path("models_dir", final["cfg"]) / final["cfg"]["selection"]["model_file"]
    if not path.exists():
        pytest.skip("saved model not available (run `dvc pull`)")
    saved = risk_scores(joblib.load(path), final["X_test"])
    np.testing.assert_allclose(saved, final["scores"], rtol=0, atol=1e-6)
