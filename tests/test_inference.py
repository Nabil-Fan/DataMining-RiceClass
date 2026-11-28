import numpy as np
import pandas as pd
import pytest

from src import config, inference, preprocess
from src.models import build_candidates
from src.train import feature_stats


@pytest.fixture(scope="module")
def fitted(rice_df):
    X_train, X_test, y_train, _ = preprocess.split_data(rice_df)
    model = build_candidates()["KNN"]["pipeline"].fit(X_train, y_train)
    return model, feature_stats(X_train), X_test


def test_predict_adds_probability_columns(fitted):
    model, _, X_test = fitted
    out = inference.predict(model, X_test.head(10))
    assert set(out["Predicted_Class"]) <= set(config.CLASSES)
    assert (out[["Prob_Cammeo", "Prob_Osmancik"]].sum(axis=1).round(6) == 1).all()


def test_check_features_accepts_valid_rows(fitted):
    _, stats, X_test = fitted
    problems, _ = inference.check_features(X_test.head(5), stats)
    assert problems == []


def test_check_features_reports_missing_column(fitted):
    _, stats, X_test = fitted
    problems, _ = inference.check_features(X_test.drop(columns=["Area"]), stats)
    assert "Area" in problems[0]


def test_check_features_blocks_invalid_values(fitted):
    _, stats, X_test = fitted
    bad = X_test.head(3).copy()
    bad.iloc[0, bad.columns.get_loc("Eccentricity")] = 1.7
    bad.iloc[1, bad.columns.get_loc("Area")] = -5
    problems, _ = inference.check_features(bad, stats)
    assert len(problems) == 2


def test_check_features_blocks_non_numeric(fitted):
    _, stats, X_test = fitted
    bad = X_test.head(2).astype(object).copy()
    bad.iloc[0, 0] = "abc"
    problems, _ = inference.check_features(bad, stats)
    assert "bukan angka" in problems[0]


def test_out_of_range_is_a_warning_not_an_error(fitted):
    _, stats, X_test = fitted
    row = X_test.head(1).copy()
    row["Area"] = stats["Area"]["max"] * 3
    row["Convex_Area"] = row["Area"] * 1.02
    problems, warnings = inference.check_features(row, stats)
    assert problems == []
    assert any("Area" in w for w in warnings)


def test_empty_frame(fitted):
    _, stats, _ = fitted
    problems, _ = inference.check_features(pd.DataFrame(columns=config.FEATURES), stats)
    assert problems


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_check_features_blocks_infinite_values(fitted, bad_value):
    _, stats, X_test = fitted
    bad = X_test.head(3).copy()
    bad.iloc[1, bad.columns.get_loc("Perimeter")] = bad_value
    problems, _ = inference.check_features(bad, stats)
    assert problems
    assert "tak hingga" in problems[0]
    assert "baris ke-2" in problems[0]


def test_predict_refuses_infinite_values(fitted):
    model, _, X_test = fitted
    bad = X_test.head(2).copy()
    bad.iloc[0, bad.columns.get_loc("Area")] = np.inf
    with pytest.raises(ValueError):
        inference.predict(model, bad)
