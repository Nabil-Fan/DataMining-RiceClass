import numpy as np
import pandas as pd
import pytest

from src import config, preprocess
from tests.synthetic import write_arff


def test_arff_roundtrip(tmp_path, rice_df):
    path = tmp_path / "rice.arff"
    write_arff(rice_df, path)
    loaded = preprocess.load_raw(path)
    assert loaded.shape == rice_df.shape
    assert set(loaded[config.TARGET]) == set(config.CLASSES)
    assert loaded[config.FEATURES].notna().all().all()


def test_standardize_rejects_missing_column(rice_df):
    with pytest.raises(ValueError):
        preprocess.standardize(rice_df.drop(columns=["Extent"]))


def test_standardize_rejects_unknown_label(rice_df):
    bad = rice_df.copy()
    bad.loc[0, config.TARGET] = "Basmati"
    with pytest.raises(ValueError):
        preprocess.standardize(bad)


def test_clean_removes_invalid_missing_and_duplicates(rice_df):
    df = rice_df.copy()
    df.loc[0, "Area"] = None
    df.loc[1, "Eccentricity"] = 1.5
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    cleaned, log = preprocess.clean_dataset(df)
    assert log["dropped_missing"] == 1
    assert log["dropped_invalid"] == 1
    assert log["dropped_duplicates"] == 1
    assert len(cleaned) == len(rice_df) - 2


def test_split_is_stratified_and_disjoint(rice_df):
    X_train, X_test, y_train, y_test = preprocess.split_data(rice_df)
    assert len(X_train) + len(X_test) == len(rice_df)
    assert set(X_train.index).isdisjoint(X_test.index)
    share_all = (rice_df[config.TARGET] == "Cammeo").mean()
    assert abs((y_test == "Cammeo").mean() - share_all) < 0.01
    assert list(X_train.columns) == config.FEATURES


def test_infinite_values_are_treated_as_missing_and_dropped(rice_df):
    df = rice_df.copy()
    df.loc[0, "Area"] = np.inf
    df.loc[1, "Extent"] = -np.inf
    standardized = preprocess.standardize(df)
    assert standardized[config.FEATURES].isna().sum().sum() == 2
    cleaned, log = preprocess.clean_dataset(standardized)
    assert log["dropped_missing"] == 2
    assert np.isfinite(cleaned[config.FEATURES].to_numpy()).all()
