import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from src import config, evaluate, preprocess
from src.models import build_candidates


def feature_stats(X: pd.DataFrame) -> dict:
    return {
        col: {
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "mean": float(X[col].mean()),
            "median": float(X[col].median()),
        }
        for col in X.columns
    }


def environment_info() -> dict:
    """Versi runtime yang dipakai saat training, untuk dokumentasi reproduktibilitas."""
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def select_best(results: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Pilih model berdasarkan CV F1 macro (tie-break: CV accuracy).
    """
    ordered = results.sort_values(
        ["CV_F1_Macro_Tuned", "CV_Accuracy_Tuned"], ascending=False
    )
    best = ordered.iloc[0]
    out = results.copy()
    out["Selected"] = out["Algorithm"] == best["Algorithm"]
    return str(best["Algorithm"]), out


def nested_cv_evaluate(
    X: pd.DataFrame, y: pd.Series, candidates: dict
) -> tuple[dict, dict]:
    """Estimate tuned candidate and model-selection performance with nested CV."""
    outer_cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    candidate_scores = defaultdict(list)
    selected_scores = []
    selected_models = []

    for fold, (train_idx, valid_idx) in enumerate(outer_cv.split(X, y)):
        X_outer_train, X_outer_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_outer_train, y_outer_valid = y.iloc[train_idx], y.iloc[valid_idx]
        inner_cv = StratifiedKFold(
            n_splits=config.CV_FOLDS,
            shuffle=True,
            random_state=config.RANDOM_STATE + fold + 1,
        )
        searches = {}

        for name, spec in candidates.items():
            search = GridSearchCV(
                spec["pipeline"],
                spec["param_grid"],
                cv=inner_cv,
                scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                refit="f1_macro",
                n_jobs=-1,
            )
            search.fit(X_outer_train, y_outer_train)
            searches[name] = search
            prediction = search.best_estimator_.predict(X_outer_valid)
            candidate_scores[name].append(
                {
                    "f1_macro": f1_score(y_outer_valid, prediction, average="macro"),
                    "accuracy": accuracy_score(y_outer_valid, prediction),
                }
            )

        selected_name, selected_search = max(
            searches.items(),
            key=lambda item: (
                item[1].best_score_,
                item[1].cv_results_["mean_test_accuracy"][item[1].best_index_],
            ),
        )
        selected_prediction = selected_search.best_estimator_.predict(X_outer_valid)
        selected_models.append(selected_name)
        selected_scores.append(
            {
                "f1_macro": f1_score(
                    y_outer_valid, selected_prediction, average="macro"
                ),
                "accuracy": accuracy_score(y_outer_valid, selected_prediction),
            }
        )

    by_candidate = {
        name: {
            "f1_macro_mean": float(np.mean([score["f1_macro"] for score in scores])),
            "f1_macro_std": float(np.std([score["f1_macro"] for score in scores], ddof=1)),
            "accuracy_mean": float(np.mean([score["accuracy"] for score in scores])),
        }
        for name, scores in candidate_scores.items()
    }
    selection = {
        "f1_macro_mean": float(
            np.mean([score["f1_macro"] for score in selected_scores])
        ),
        "f1_macro_std": float(
            np.std([score["f1_macro"] for score in selected_scores], ddof=1)
        ),
        "accuracy_mean": float(
            np.mean([score["accuracy"] for score in selected_scores])
        ),
        "fold_selected_models": selected_models,
    }
    return by_candidate, selection


def run() -> None:
    for directory in (
        config.PROCESSED_DIR,
        config.MODELS_DIR,
        config.REPORTS_DIR,
        config.FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    raw = preprocess.load_raw()
    source_path = next(
        path for path in (config.RAW_ARFF, config.RAW_CSV) if path.exists()
    )
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    quality = preprocess.quality_report(raw)
    df, clean_log = preprocess.clean_dataset(raw)
    df.to_csv(config.CLEAN_CSV, index=False)

    print(f"Dataset: {quality['n_rows']} baris, {quality['n_columns']} kolom")
    print(f"Distribusi kelas: {quality['class_counts']}")
    print(f"Missing: {quality['missing_total']} | Duplikat: {quality['duplicate_rows']}")
    print(f"Setelah cleaning: {clean_log['rows_after']} baris\n")

    X_train, X_test, y_train, y_test = preprocess.split_data(df)
    pd.concat([X_train, y_train], axis=1).to_csv(config.DEMO_CSV, index=False)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy"}

    candidates = build_candidates()
    nested_results, nested_selection = nested_cv_evaluate(
        X_train, y_train, candidates
    )
    fitted, rows, reports, matrices = {}, [], [], {}

    for name, spec in candidates.items():
        baseline = cross_validate(
            spec["pipeline"], X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )

        start = time.perf_counter()
        search = GridSearchCV(
            spec["pipeline"],
            spec["param_grid"],
            cv=cv,
            scoring=scoring,
            refit="f1_macro",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        best = search.best_estimator_
        idx = search.best_index_

        row = {
            "Algorithm": name,
            "CV_F1_Macro_Baseline": baseline["test_f1_macro"].mean(),
            "CV_F1_Macro_Tuned": search.cv_results_["mean_test_f1_macro"][idx],
            "CV_F1_Std": search.cv_results_["std_test_f1_macro"][idx],
            "CV_Accuracy_Tuned": search.cv_results_["mean_test_accuracy"][idx],
            "Nested_CV_F1_Macro": nested_results[name]["f1_macro_mean"],
            "Nested_CV_F1_Std": nested_results[name]["f1_macro_std"],
            "Nested_CV_Accuracy": nested_results[name]["accuracy_mean"],
            "Tuning_Seconds": elapsed,
            "Best_Params": json.dumps(
                {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                default=str,
            ),
        }
        rows.append(row)
        fitted[name] = best

    results = pd.DataFrame(rows)
    selected, results = select_best(results)

    for name, model in fitted.items():
        y_pred = model.predict(X_test)
        metrics = evaluate.compute_metrics(model, X_test, y_test)
        for metric, value in metrics.items():
            results.loc[results["Algorithm"] == name, metric] = value
        reports.append(evaluate.class_report_table(name, y_test, y_pred))
        matrices[name] = evaluate.confusion(y_test, y_pred)

        row = results.loc[results["Algorithm"] == name].iloc[0]
        print(
            f"{name:<22} CV F1 baseline {row['CV_F1_Macro_Baseline']:.4f} -> "
            f"tuned {row['CV_F1_Macro_Tuned']:.4f} | "
            f"test acc {row['Test_Accuracy']:.4f} | test F1 {row['Test_F1_Macro']:.4f}"
        )

    results = results.round(4)

    results.to_csv(config.RESULTS_PATH, index=False)
    pd.concat(reports, ignore_index=True).round(4).to_csv(
        config.CLASS_REPORT_PATH, index=False
    )
    config.CONFUSION_PATH.write_text(json.dumps(matrices, indent=2))

    evaluate.plot_confusion_matrices(matrices, config.FIGURES_DIR / "confusion_matrices.png")
    evaluate.plot_model_comparison(results, config.FIGURES_DIR / "model_comparison.png")
    evaluate.plot_roc_curves(fitted, X_test, y_test, config.FIGURES_DIR / "roc_curves.png")
    evaluate.plot_feature_importance(fitted, config.FIGURES_DIR / "feature_importance.png")

    best_row = results[results["Algorithm"] == selected].iloc[0]
    joblib.dump(fitted[selected], config.MODEL_PATH)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "environment": environment_info(),
        "random_state": config.RANDOM_STATE,
        "features": config.FEATURES,
        "classes": list(fitted[selected].classes_),
        "positive_class": config.POSITIVE_CLASS,
        "best_model": selected,
        "best_params": json.loads(best_row["Best_Params"]),
        "selection_metric": "CV_F1_Macro_Tuned",
        "nested_cv": {
            "outer_folds": config.CV_FOLDS,
            "selection_f1_macro_mean": nested_selection["f1_macro_mean"],
            "selection_f1_macro_std": nested_selection["f1_macro_std"],
            "selection_accuracy_mean": nested_selection["accuracy_mean"],
            "fold_selected_models": nested_selection["fold_selected_models"],
        },
        "data_provenance": {
            "source_file": source_path.name,
            "source_sha256": source_sha256,
        },
        "metrics": {
            k: float(best_row[k])
            for k in (
                "CV_F1_Macro_Tuned",
                "CV_F1_Std",
                "Nested_CV_F1_Macro",
                "Nested_CV_F1_Std",
                "Nested_CV_Accuracy",
                "Test_Accuracy",
                "Test_Precision_Macro",
                "Test_Recall_Macro",
                "Test_F1_Macro",
                "Test_ROC_AUC",
            )
        },
        "dataset": {
            "n_total": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "class_counts": quality["class_counts"],
            "class_share": quality["class_share"],
            "train_class_counts": {k: int(v) for k, v in y_train.value_counts().items()},
            "test_class_counts": {k: int(v) for k, v in y_test.value_counts().items()},
        },
        "data_quality": {**quality, **clean_log},
        "feature_stats": feature_stats(X_train),
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))

    print("\nRingkasan hasil (data uji):")
    summary = results[
        ["Algorithm", "CV_F1_Macro_Tuned", "CV_F1_Std", "Nested_CV_F1_Macro",
         "Nested_CV_F1_Std", "Test_Accuracy", "Test_Precision_Macro",
         "Test_Recall_Macro", "Test_F1_Macro", "Test_ROC_AUC"]
    ]
    print(summary.to_string(index=False))
    print(f"\nModel terpilih (berdasarkan CV F1 macro): {selected}")
    print(
        "Nested CV untuk proses seleksi model: "
        f"F1 macro {nested_selection['f1_macro_mean']:.4f} "
        f"+/- {nested_selection['f1_macro_std']:.4f}"
    )
    print(f"Model disimpan di {config.MODEL_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    run()
