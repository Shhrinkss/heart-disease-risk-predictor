import pytest

from src.model import load_model, predict_risk, save_model, train_models

SAMPLE_PERSON = {
    "age": 55,
    "sex": "male",
    "chest_pain_type": "asymptomatic",
    "resting_bp": 140,
    "cholesterol": 260,
    "fasting_blood_sugar": 0,
    "max_heart_rate": 145,
    "exercise_angina": 1,
    "oldpeak": 1.5,
    "num_vessels": 1,
}


@pytest.fixture(scope="module")
def trained():
    # A smaller dataset keeps the tests quick while still being realistic.
    return train_models(n_samples=400, seed=42)


def test_training_compares_three_models_with_valid_metrics(trained):
    results, best_name, _ = trained
    assert set(results) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    assert best_name in results
    for metrics in results.values():
        assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
        for value in metrics.values():
            assert 0.0 <= value <= 1.0


def test_best_model_has_highest_roc_auc(trained):
    results, best_name, _ = trained
    best_auc = results[best_name]["roc_auc"]
    assert all(best_auc >= m["roc_auc"] for m in results.values())


def test_predict_returns_probability_between_0_and_1(trained, tmp_path):
    _, best_name, pipeline = trained
    path = save_model(pipeline, best_name, {}, tmp_path / "model.joblib")
    bundle = load_model(path)
    probability = predict_risk(bundle, SAMPLE_PERSON)
    assert 0.0 <= probability <= 1.0


def test_model_save_load_roundtrip_gives_same_prediction(trained, tmp_path):
    results, best_name, pipeline = trained
    path = save_model(
        pipeline, best_name, results[best_name], tmp_path / "nested" / "model.joblib"
    )
    assert path.exists()

    bundle = load_model(path)
    assert bundle["model_name"] == best_name
    assert bundle["metrics"] == results[best_name]

    direct = {"model": pipeline}
    assert predict_risk(bundle, SAMPLE_PERSON) == pytest.approx(
        predict_risk(direct, SAMPLE_PERSON)
    )


def test_predict_rejects_missing_features(trained):
    _, _, pipeline = trained
    incomplete = dict(SAMPLE_PERSON)
    del incomplete["age"]
    with pytest.raises(ValueError, match="age"):
        predict_risk({"model": pipeline}, incomplete)
