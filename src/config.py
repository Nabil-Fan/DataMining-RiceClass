from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_ARFF = RAW_DIR / "Rice_Cammeo_Osmancik.arff"
RAW_CSV = RAW_DIR / "Rice_Cammeo_Osmancik.csv"
CLEAN_CSV = PROCESSED_DIR / "rice_clean.csv"
TEST_CSV = PROCESSED_DIR / "rice_test.csv"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
RESULTS_PATH = REPORTS_DIR / "model_results.csv"
CLASS_REPORT_PATH = REPORTS_DIR / "classification_reports.csv"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrices.json"

FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
]
TARGET = "Class"
CLASSES = ["Cammeo", "Osmancik"]
POSITIVE_CLASS = "Cammeo"

UCI_DATASET_ID = 545
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
