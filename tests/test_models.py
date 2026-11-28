import numpy as np
import pytest

from src import preprocess
from src.models import build_candidates


@pytest.mark.parametrize("name", list(build_candidates()))
def test_candidate_fits_and_beats_majority_baseline(rice_df, name):
    X_train, X_test, y_train, y_test = preprocess.split_data(rice_df)
    model = build_candidates()[name]["pipeline"].fit(X_train, y_train)
    accuracy = np.mean(model.predict(X_test) == y_test)
    assert accuracy > y_test.value_counts(normalize=True).max()


def test_grid_keys_match_pipeline_parameters():
    for spec in build_candidates().values():
        valid = spec["pipeline"].get_params()
        assert all(k in valid for k in spec["param_grid"])
