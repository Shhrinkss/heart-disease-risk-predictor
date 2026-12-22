from src.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_dataset


def test_dataset_shape_and_columns():
    df = generate_dataset(n_samples=200, seed=42)
    assert df.shape == (200, len(FEATURE_COLUMNS) + 1)
    assert list(df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]


def test_dataset_is_reproducible_with_same_seed():
    first = generate_dataset(n_samples=50, seed=7)
    second = generate_dataset(n_samples=50, seed=7)
    assert first.equals(second)


def test_target_is_binary_and_both_classes_present():
    df = generate_dataset(n_samples=800, seed=42)
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}


def test_feature_values_stay_in_sensible_ranges():
    df = generate_dataset(n_samples=500, seed=42)
    assert df["age"].between(29, 77).all()
    assert df["cholesterol"].between(120, 420).all()
    assert set(df["sex"].unique()) <= {"female", "male"}
    assert df.isna().sum().sum() == 0
