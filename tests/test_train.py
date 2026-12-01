import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.train import environment_info, select_best
from src.train import nested_cv_evaluate
from src import config


def _results(rows):
    return pd.DataFrame(
        rows,
        columns=["Algorithm", "CV_F1_Macro_Tuned", "CV_F1_Std", "CV_Accuracy_Tuned"],
    )


def test_select_best_uses_cv_f1_not_test_metrics():
    results = _results(
        [
            ("A", 0.9286, 0.0100, 0.93),
            ("B", 0.9256, 0.0120, 0.93),
            ("C", 0.9000, 0.0100, 0.90),
        ]
    )
    results["Test_F1_Macro"] = [0.90, 0.95, 0.80]  # tidak boleh memengaruhi pemilihan
    selected, out = select_best(results)
    assert selected == "A"
    assert out.loc[out["Algorithm"] == "A", "Selected"].item()
    assert out["Selected"].sum() == 1


def test_select_best_breaks_ties_with_cv_accuracy():
    results = _results([("A", 0.92, 0.01, 0.91), ("B", 0.92, 0.01, 0.93)])
    selected, _ = select_best(results)
    assert selected == "B"


def test_environment_info_has_core_versions():
    info = environment_info()
    assert {"python", "scikit-learn", "numpy", "pandas"} <= set(info)


def test_nested_cv_evaluates_candidates_and_selection_process(rice_df, monkeypatch):
    monkeypatch.setattr(config, "CV_FOLDS", 2)
    candidates = {
        "Decision Tree": {
            "pipeline": Pipeline([("model", DecisionTreeClassifier(random_state=42))]),
            "param_grid": {"model__max_depth": [2, 4]},
        },
        "KNN": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {"model__n_neighbors": [3]},
        },
    }

    scores, selection = nested_cv_evaluate(
        rice_df[config.FEATURES],
        rice_df[config.TARGET],
        candidates,
    )

    assert set(scores) == set(candidates)
    assert all(0 <= score["f1_macro_mean"] <= 1 for score in scores.values())
    assert 0 <= selection["f1_macro_mean"] <= 1
    assert len(selection["fold_selected_models"]) == 2
