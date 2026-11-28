import numpy as np
import pandas as pd

from src import config

CLASS_PARAMS = {
    "Cammeo": {"major": (224.0, 9.0), "minor": (87.0, 5.0), "share": 0.4278},
    "Osmancik": {"major": (204.0, 8.0), "minor": (76.0, 4.5), "share": 0.5722},
}


def make_rice_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for label, p in CLASS_PARAMS.items():
        m = int(round(n * p["share"]))
        major = rng.normal(*p["major"], m)
        minor = np.minimum(rng.normal(*p["minor"], m), major * 0.6)
        area = np.pi / 4 * major * minor * rng.uniform(0.98, 1.02, m)
        a, b = major / 2, minor / 2
        h = ((a - b) / (a + b)) ** 2
        perimeter = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))) * rng.uniform(1.0, 1.04, m)
        parts.append(
            pd.DataFrame(
                {
                    "Area": np.round(area),
                    "Perimeter": perimeter,
                    "Major_Axis_Length": major,
                    "Minor_Axis_Length": minor,
                    "Eccentricity": np.sqrt(1 - (minor / major) ** 2),
                    "Convex_Area": np.round(area * rng.uniform(1.01, 1.04, m)),
                    "Extent": np.clip(rng.normal(0.66, 0.05, m), 0.45, 0.9),
                    config.TARGET: label,
                }
            )
        )
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def write_arff(df: pd.DataFrame, path) -> None:
    lines = ["@relation Rice_Cammeo_Osmancik", ""]
    for col in config.FEATURES:
        kind = "integer" if col in ("Area", "Convex_Area") else "real"
        lines.append(f"@attribute {col} {kind}")
    lines.append("@attribute Class {Cammeo,Osmancik}")
    lines += ["", "@data"]
    for _, r in df.iterrows():
        vals = [f"{int(r[c])}" if c in ("Area", "Convex_Area") else f"{r[c]:.6f}" for c in config.FEATURES]
        lines.append(",".join(vals + [r[config.TARGET]]))
    path.write_text("\n".join(lines))
