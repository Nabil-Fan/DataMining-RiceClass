from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config


def build_candidates() -> dict:
    seed = config.RANDOM_STATE

    return {
        "Decision Tree": {
            "pipeline": Pipeline(
                [("model", DecisionTreeClassifier(random_state=seed))]
            ),
            "param_grid": {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [2, 3, 4, 5, 7, 10, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(
                [("model", RandomForestClassifier(random_state=seed, n_jobs=1))]
            ),
            "param_grid": {
                "model__n_estimators": [100, 300],
                "model__max_depth": [None, 8, 16],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.7],
            },
        },
        "KNN": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier()),
                ]
            ),
            "param_grid": {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
        },
        "Gaussian Naive Bayes": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", GaussianNB()),
                ]
            ),
            "param_grid": {
                "model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 3e-1, 1.0],
            },
        },
    }
