from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

from src import config

SIZE_COLUMNS = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Convex_Area",
]

BLOCKING_RULES = (
    "nonpositive_size",
    "eccentricity_out_of_range",
    "extent_out_of_range",
)
SOFT_RULES = (
    "convex_area_below_area",
    "minor_axis_above_major_axis",
)

RULE_LABELS = {
    "nonpositive_size": "nilai ukuran (area, keliling, sumbu, convex area) tidak positif",
    "eccentricity_out_of_range": "Eccentricity di luar rentang 0-1",
    "extent_out_of_range": "Extent di luar rentang 0-1",
    "convex_area_below_area": "Convex_Area lebih kecil dari Area",
    "minor_axis_above_major_axis": "Minor_Axis_Length lebih besar dari Major_Axis_Length",
}


def _read_arff(path: Path) -> pd.DataFrame:
    records, _ = arff.loadarff(str(path))
    df = pd.DataFrame(records)
    df.columns = [str(c).strip() for c in df.columns]
    if config.TARGET in df.columns:
        df[config.TARGET] = df[config.TARGET].map(
            lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
        )
    return df


def _fetch_from_uci() -> pd.DataFrame:
    try:
        from ucimlrepo import fetch_ucirepo

        rice = fetch_ucirepo(id=config.UCI_DATASET_ID)
        df = pd.concat([rice.data.features, rice.data.targets], axis=1)
    except Exception as exc:
        raise FileNotFoundError(
            "Dataset tidak ditemukan. Unduh Rice_Cammeo_Osmancik.arff dari "
            "https://archive.ics.uci.edu/dataset/545/rice dan simpan di data/raw/."
        ) from exc
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_CSV, index=False)
    return df


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    df = df[config.FEATURES + [config.TARGET]].copy()
    df[config.FEATURES] = df[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    # Nilai tak hingga bukan hasil pengukuran yang valid; perlakukan sebagai missing
    # agar ikut terbuang pada clean_dataset().
    df[config.FEATURES] = df[config.FEATURES].replace([np.inf, -np.inf], np.nan)
    df[config.TARGET] = df[config.TARGET].astype("string").str.strip()

    unknown = set(df[config.TARGET].dropna().unique()) - set(config.CLASSES)
    if unknown:
        raise ValueError(f"Label kelas tidak dikenal: {sorted(unknown)}")
    df[config.TARGET] = df[config.TARGET].astype(object)
    return df


def load_raw(path: Path | None = None) -> pd.DataFrame:
    if path is None:
        path = next((p for p in (config.RAW_ARFF, config.RAW_CSV) if p.exists()), None)

    if path is None:
        df = _fetch_from_uci()
    elif Path(path).suffix.lower() == ".arff":
        df = _read_arff(Path(path))
    else:
        df = pd.read_csv(path)
    return standardize(df)


def geometry_flags(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nonpositive_size": (df[SIZE_COLUMNS] <= 0).any(axis=1),
            "eccentricity_out_of_range": (df["Eccentricity"] < 0) | (df["Eccentricity"] > 1),
            "extent_out_of_range": (df["Extent"] < 0) | (df["Extent"] > 1),
            "convex_area_below_area": df["Convex_Area"] < df["Area"],
            "minor_axis_above_major_axis": df["Minor_Axis_Length"] > df["Major_Axis_Length"],
        },
        index=df.index,
    )


def quality_report(df: pd.DataFrame) -> dict:
    counts = df[config.TARGET].value_counts()
    flags = geometry_flags(df)
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {k: int(counts.get(k, 0)) for k in config.CLASSES},
        "class_share": {k: round(float(counts.get(k, 0) / len(df)), 4) for k in config.CLASSES},
        "rule_violations": {k: int(v) for k, v in flags.sum().items()},
    }


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"rows_before": int(len(df))}

    n = len(df)
    df = df.dropna(subset=config.FEATURES + [config.TARGET])
    log["dropped_missing"] = n - len(df)

    n = len(df)
    invalid = geometry_flags(df)[list(BLOCKING_RULES)].any(axis=1)
    df = df.loc[~invalid]
    log["dropped_invalid"] = n - len(df)

    n = len(df)
    df = df.drop_duplicates()
    log["dropped_duplicates"] = n - len(df)

    df = df.reset_index(drop=True)
    log["rows_after"] = int(len(df))
    return df, log


def split_data(df: pd.DataFrame):
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
