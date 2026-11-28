from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config

sns.set_theme(style="whitegrid")

METRIC_COLUMNS = [
    "Test_Accuracy",
    "Test_Precision_Macro",
    "Test_Recall_Macro",
    "Test_F1_Macro",
]


def positive_scores(model, X) -> np.ndarray:
    idx = list(model.classes_).index(config.POSITIVE_CLASS)
    return model.predict_proba(X)[:, idx]


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_bin = (np.asarray(y_test) == config.POSITIVE_CLASS).astype(int)
    return {
        "Test_Accuracy": accuracy_score(y_test, y_pred),
        "Test_Precision_Macro": precision_score(y_test, y_pred, average="macro"),
        "Test_Recall_Macro": recall_score(y_test, y_pred, average="macro"),
        "Test_F1_Macro": f1_score(y_test, y_pred, average="macro"),
        "Test_F1_Weighted": f1_score(y_test, y_pred, average="weighted"),
        "Test_Balanced_Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Test_ROC_AUC": roc_auc_score(y_bin, positive_scores(model, X_test)),
    }


def class_report_table(model_name: str, y_test, y_pred) -> pd.DataFrame:
    report = classification_report(
        y_test, y_pred, labels=config.CLASSES, output_dict=True, zero_division=0
    )
    rows = []
    for label in config.CLASSES + ["macro avg", "weighted avg"]:
        r = report[label]
        rows.append(
            {
                "Algorithm": model_name,
                "Class": label,
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1": r["f1-score"],
                "Support": int(r["support"]),
            }
        )
    return pd.DataFrame(rows)


def confusion(y_test, y_pred) -> list[list[int]]:
    return confusion_matrix(y_test, y_pred, labels=config.CLASSES).tolist()


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(matrices: dict, path: Path) -> None:
    n = len(matrices)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, cm) in zip(axes, matrices.items()):
        sns.heatmap(
            np.array(cm),
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=config.CLASSES,
            yticklabels=config.CLASSES,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    for ax in axes[n:]:
        ax.axis("off")
    _save(fig, path)


def plot_model_comparison(results: pd.DataFrame, path: Path) -> None:
    labels = {
        "Test_Accuracy": "Accuracy",
        "Test_Precision_Macro": "Precision (macro)",
        "Test_Recall_Macro": "Recall (macro)",
        "Test_F1_Macro": "F1 (macro)",
    }
    long = (
        results[["Algorithm"] + METRIC_COLUMNS]
        .melt(id_vars="Algorithm", var_name="Metric", value_name="Score")
        .replace({"Metric": labels})
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=long, x="Algorithm", y="Score", hue="Metric", ax=ax)
    lower = max(0.0, np.floor((long["Score"].min() - 0.02) * 50) / 50)
    upper = min(1.0, np.ceil((long["Score"].max() + 0.01) * 100) / 100)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("")
    ax.set_ylabel("Skor pada data uji (sumbu y dipotong)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    _save(fig, path)


def plot_roc_curves(models: dict, X_test, y_test, path: Path) -> None:
    y_bin = (np.asarray(y_test) == config.POSITIVE_CLASS).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        fpr, tpr, _ = roc_curve(y_bin, positive_scores(model, X_test))
        auc = roc_auc_score(y_bin, positive_scores(model, X_test))
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Kurva ROC (kelas positif: {config.POSITIVE_CLASS})")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def plot_feature_importance(models: dict, path: Path) -> None:
    tree_models = {
        name: m.named_steps["model"].feature_importances_
        for name, m in models.items()
        if hasattr(m.named_steps["model"], "feature_importances_")
    }
    if not tree_models:
        return

    fig, axes = plt.subplots(1, len(tree_models), figsize=(6 * len(tree_models), 4.5))
    axes = np.atleast_1d(axes)
    for ax, (name, values) in zip(axes, tree_models.items()):
        order = np.argsort(values)
        ax.barh(np.array(config.FEATURES)[order], values[order], color="#4C78A8")
        ax.set_title(f"Feature importance: {name}")
        ax.set_xlabel("Importance")
    _save(fig, path)
