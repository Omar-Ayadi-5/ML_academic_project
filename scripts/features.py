"""Feature definitions used by the notebook and the command-line tools."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "resultats_v2"
HISTORICAL = DATA / "raw_measurements_800_sessions.csv"
NEW_TEST = DATA / "raw_measurements_20261219_192031.csv"
FIELDNAMES = ["session_id", "gesture", "sample_index", "elapsed_s", "distance_cm"]
FEATURES = ["mean_dist", "min_dist", "max_dist", "dist_change", "speed", "variance"]
LABELS = {
    "eloignement": "Éloignement",
    "maintien": "Maintien",
    "rapprochement": "Rapprochement",
    "va_et_vient": "Va-et-vient",
}
N_SAMPLES = 20
MIN_CM, MAX_CM = 5.0, 60.0
GAP_WARNING = 0.200001


def session_features(distances, times):
    """Return the six raw features. The reference CSV stores signed velocity."""
    d = np.asarray(distances, dtype=float)
    t = np.asarray(times, dtype=float)
    if d.shape != (N_SAMPLES,) or t.shape != (N_SAMPLES,):
        raise ValueError("A session must have 20 distances and 20 timestamps.")
    if not np.isfinite(d).all() or not np.isfinite(t).all():
        raise ValueError("Every measurement must be finite.")
    if (np.diff(t) <= 0).any():
        raise ValueError("Timestamps must be strictly increasing.")
    if ((d < MIN_CM) | (d > MAX_CM)).any():
        raise ValueError("Distances must be between 5 and 60 cm.")
    delta = d[-1] - d[0]
    return {
        "mean_dist": d.mean(),
        "min_dist": d.min(),
        "max_dist": d.max(),
        "dist_change": delta,
        "speed": delta / (t[-1] - t[0]),
        "variance": d.var(ddof=0),
    }


def model_input(distances, times):
    """Keep direction in dist_change and use absolute speed at inference."""
    row = session_features(distances, times)
    row["speed"] = abs(row["speed"])
    return pd.DataFrame([row], columns=FEATURES).round(4)


def validate_session(group):
    """Validate one indexed, labelled recording and return samples in time order."""
    g = group.sort_values("sample_index")
    if not np.array_equal(g["sample_index"].to_numpy(), np.arange(1, N_SAMPLES + 1)):
        raise ValueError("Sample indices must be exactly 1 through 20.")
    if g.gesture.isna().any() or g.gesture.nunique() != 1 or g.gesture.iloc[0] not in LABELS:
        raise ValueError("Expected one known gesture label per session.")
    return g.distance_cm.to_numpy(float), g.elapsed_s.to_numpy(float)
