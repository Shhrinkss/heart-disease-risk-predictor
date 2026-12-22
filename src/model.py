"""Training, evaluation and prediction.

I kept the preprocessing inside a scikit-learn Pipeline on purpose.
That way the exact same scaling/encoding steps are applied during
training and later during prediction, so I cannot accidentally feed
the model data in a different format.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    generate_dataset,
)


def build_preprocessor():
    """Scale numeric columns and one-hot encode the text columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models(seed=42):
    """The three models I wanted to compare for this project."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }


def evaluate_model(model, X_test, y_test):
    """Return the usual classification metrics as a plain dict."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def train_models(df=None, n_samples=800, seed=42, test_size=0.2):
    """Train all three models and return (results, best_name, best_pipeline).

    ``results`` maps each model name to its test-set metrics. The best
    model is the one with the highest ROC-AUC, because for a risk
    score I care about how well it separates the two classes overall,
    not just at one fixed threshold.
    """
    if df is None:
        df = generate_dataset(n_samples=n_samples, seed=seed)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    results = {}
    pipelines = {}
    for name, estimator in build_models(seed=seed).items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        pipelines[name] = pipeline
        results[name] = evaluate_model(pipeline, X_test, y_test)

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    return results, best_name, pipelines[best_name]


def save_model(pipeline, model_name, metrics, path):
    """Save the trained pipeline together with a little metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": pipeline,
            "model_name": model_name,
            "metrics": metrics,
            "features": FEATURE_COLUMNS,
        },
        path,
    )
    return path


def load_model(path):
    """Load a model saved with :func:`save_model`."""
    return joblib.load(path)


def predict_risk(bundle, features):
    """Return the predicted probability of heart disease (0 to 1).

    ``bundle`` is the dict returned by :func:`load_model` and
    ``features`` is a dict with one value per feature column.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in features]
    if missing:
        raise ValueError(f"Missing feature values: {', '.join(missing)}")

    row = pd.DataFrame([{column: features[column] for column in FEATURE_COLUMNS}])
    probability = bundle["model"].predict_proba(row)[0, 1]
    return float(probability)
