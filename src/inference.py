import json

import joblib
import numpy as np
import pandas as pd

from src import config
from src.preprocess import BLOCKING_RULES, RULE_LABELS, SOFT_RULES, geometry_flags

REQUIRED_ARTIFACTS = (
    config.MODEL_PATH,
    config.METADATA_PATH,
    config.RESULTS_PATH,
    config.CLASS_REPORT_PATH,
    config.CONFUSION_PATH,
    config.CLEAN_CSV,
    config.TEST_CSV,
)


def missing_artifacts() -> list[str]:
    return [str(p.relative_to(config.ROOT)) for p in REQUIRED_ARTIFACTS if not p.exists()]


def load_model():
    return joblib.load(config.MODEL_PATH)


def load_metadata() -> dict:
    return json.loads(config.METADATA_PATH.read_text())


def _rows(mask: pd.Series, limit: int = 5) -> str:
    numbers = [str(i + 1) for i in mask[mask].index[:limit]]
    suffix = ", ..." if int(mask.sum()) > limit else ""
    return ", ".join(numbers) + suffix


def check_features(df: pd.DataFrame, stats: dict | None = None) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    warnings: list[str] = []

    if df.empty:
        return ["Data input tidak berisi baris."], warnings

    absent = [c for c in config.FEATURES if c not in df.columns]
    if absent:
        return [f"Kolom tidak ditemukan: {', '.join(absent)}"], warnings

    df = df[config.FEATURES].reset_index(drop=True)
    numeric = df.apply(pd.to_numeric, errors="coerce")

    invalid = numeric.isna().any(axis=1) | np.isinf(numeric).any(axis=1)
    if invalid.any():
        problems.append(
            f"{int(invalid.sum())} baris berisi nilai kosong, tak hingga (inf), "
            f"atau bukan angka (baris ke-{_rows(invalid)})."
        )
        return problems, warnings

    flags = geometry_flags(numeric)
    for rule in BLOCKING_RULES:
        if flags[rule].any():
            problems.append(
                f"{int(flags[rule].sum())} baris: {RULE_LABELS[rule]} "
                f"(baris ke-{_rows(flags[rule])})."
            )
    for rule in SOFT_RULES:
        if flags[rule].any():
            warnings.append(
                f"{int(flags[rule].sum())} baris: {RULE_LABELS[rule]} "
                f"(baris ke-{_rows(flags[rule])})."
            )

    if stats:
        for feature in config.FEATURES:
            low, high = stats[feature]["min"], stats[feature]["max"]
            outside = (numeric[feature] < low) | (numeric[feature] > high)
            if outside.any():
                warnings.append(
                    f"{int(outside.sum())} baris: {feature} berada di luar rentang data latih "
                    f"({low:.4g} - {high:.4g}); prediksi kurang dapat diandalkan."
                )
    return problems, warnings


def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    X = df[config.FEATURES].apply(pd.to_numeric)
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Input berisi nilai kosong atau tak hingga; jalankan check_features() terlebih dahulu."
        )
    out = df.copy()
    out["Predicted_Class"] = model.predict(X)
    probabilities = model.predict_proba(X)
    for i, label in enumerate(model.classes_):
        out[f"Prob_{label}"] = probabilities[:, i]
    return out


if __name__ == "__main__":
    import sys

    absent = missing_artifacts()
    if absent:
        print("Artefak hasil training belum lengkap:")
        for name in absent:
            print(f"  - {name}")
        print("\nJalankan: python -m src.train")
        sys.exit(1)
    print("Semua artefak hasil training tersedia.")
