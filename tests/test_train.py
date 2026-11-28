import pandas as pd

from src.train import environment_info, select_best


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


def test_select_best_flags_models_within_one_std():
    results = _results(
        [
            ("A", 0.9286, 0.0100, 0.93),
            ("B", 0.9256, 0.0120, 0.93),  # selisih 0.0030 <= 0.0100
            ("C", 0.9000, 0.0100, 0.90),  # selisih 0.0286 > 0.0100
        ]
    )
    _, out = select_best(results)
    flags = dict(zip(out["Algorithm"], out["Within_1_Std_Of_Best"]))
    assert flags == {"A": True, "B": True, "C": False}
    gaps = dict(zip(out["Algorithm"], out["CV_F1_Gap_To_Best"].round(4)))
    assert gaps["A"] == 0 and gaps["B"] == 0.003


def test_environment_info_has_core_versions():
    info = environment_info()
    assert {"python", "scikit-learn", "numpy", "pandas"} <= set(info)
