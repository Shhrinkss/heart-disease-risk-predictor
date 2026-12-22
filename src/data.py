"""Synthetic data generation.

I made this dataset myself with NumPy instead of downloading a real one,
because I wanted to understand how each feature is created. The values are
inspired by the well-known heart disease datasets (age, cholesterol,
resting blood pressure and so on), but every row here is made up by code.
That also means the model trained on it must never be used for real
medical decisions.
"""

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "age",
    "resting_bp",
    "cholesterol",
    "fasting_blood_sugar",
    "max_heart_rate",
    "exercise_angina",
    "oldpeak",
    "num_vessels",
]

CATEGORICAL_FEATURES = ["sex", "chest_pain_type"]

FEATURE_COLUMNS = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp",
    "cholesterol",
    "fasting_blood_sugar",
    "max_heart_rate",
    "exercise_angina",
    "oldpeak",
    "num_vessels",
]

TARGET_COLUMN = "heart_disease"


def generate_dataset(n_samples=800, seed=42):
    """Create a synthetic heart-disease-like dataset as a DataFrame.

    The idea is simple: first I draw realistic-looking feature values,
    then I build a risk score from the features that usually matter
    (older age, higher cholesterol, exercise angina, ...) and turn that
    score into a probability with a sigmoid. The label is sampled from
    that probability, so the data has a real pattern for the model to
    learn, but also some noise like real life.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive number")

    rng = np.random.default_rng(seed)

    age = rng.integers(29, 78, size=n_samples)
    sex = rng.choice(["female", "male"], size=n_samples, p=[0.45, 0.55])
    chest_pain_type = rng.choice(
        ["typical", "atypical", "non-anginal", "asymptomatic"],
        size=n_samples,
        p=[0.15, 0.25, 0.30, 0.30],
    )
    resting_bp = np.clip(rng.normal(132, 18, size=n_samples), 90, 200).round()
    cholesterol = np.clip(rng.normal(245, 52, size=n_samples), 120, 420).round()
    fasting_blood_sugar = rng.choice([0, 1], size=n_samples, p=[0.85, 0.15])
    # Max heart rate tends to go down as age goes up, so I linked them.
    max_heart_rate = np.clip(
        200 - 0.8 * age + rng.normal(0, 14, size=n_samples), 70, 205
    ).round()
    exercise_angina = rng.choice([0, 1], size=n_samples, p=[0.68, 0.32])
    oldpeak = np.clip(rng.normal(1.0, 1.1, size=n_samples), 0, 6).round(1)
    num_vessels = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.55, 0.22, 0.14, 0.09])

    # Risk score: positive weights push the probability up.
    pain_weight = pd.Series(chest_pain_type).map(
        {"typical": 0.4, "atypical": -0.3, "non-anginal": -0.6, "asymptomatic": 0.9}
    ).to_numpy()
    score = (
        -4.2
        + 0.045 * age
        + 0.35 * (sex == "male")
        + pain_weight
        + 0.012 * (resting_bp - 120)
        + 0.006 * (cholesterol - 200)
        + 0.35 * fasting_blood_sugar
        - 0.018 * (max_heart_rate - 150)
        + 0.85 * exercise_angina
        + 0.45 * oldpeak
        + 0.55 * num_vessels
        + rng.normal(0, 0.55, size=n_samples)  # a bit of randomness
    )
    probability = 1 / (1 + np.exp(-score))
    heart_disease = (rng.random(n_samples) < probability).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "chest_pain_type": chest_pain_type,
            "resting_bp": resting_bp.astype(int),
            "cholesterol": cholesterol.astype(int),
            "fasting_blood_sugar": fasting_blood_sugar,
            "max_heart_rate": max_heart_rate.astype(int),
            "exercise_angina": exercise_angina,
            "oldpeak": oldpeak,
            "num_vessels": num_vessels,
            TARGET_COLUMN: heart_disease,
        }
    )
