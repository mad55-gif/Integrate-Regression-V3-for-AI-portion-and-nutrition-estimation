"""Reference-based nutrition scaling and error metrics."""
import numpy as np
import pandas as pd
from portion_estimator import positive

CORE = ("calories_kcal", "protein_g", "carbs_g", "fat_g")
EXTRA = ("fibre_g", "sugar_g", "sodium_mg")
NUTRIENTS = CORE + EXTRA
REQUIRED = ("food_key", "food_name", "serving_description", "serving_g") + CORE


def load_database(path):
    db = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(REQUIRED) - set(db.columns)
    if missing:
        raise ValueError(f"Missing database columns: {sorted(missing)}")
    if db.empty or db["food_key"].isna().any() or db["food_key"].duplicated().any():
        raise ValueError("Missing or duplicate food keys.")
    for c in ("serving_g",) + CORE:
        db[c] = pd.to_numeric(db[c], errors="raise")
        if not np.isfinite(db[c]).all() or (db[c] < 0).any():
            raise ValueError(f"Invalid numeric values in {c}.")
    if (db["serving_g"] <= 0).any():
        raise ValueError("Serving weights must be positive.")
    for c in EXTRA:
        if c in db:
            db[c] = pd.to_numeric(db[c], errors="coerce")
            db[c] = db[c].where(np.isfinite(db[c]) & (db[c] >= 0))
    return db


def estimate_nutrition(row, weight_g):
    factor = positive(weight_g) / positive(row["serving_g"], "Standard serving weight")
    values = {}
    for c in NUTRIENTS:
        if c in row and pd.notna(row[c]):
            x = float(row[c])
            if np.isfinite(x) and x >= 0:
                values[c] = x * factor
    return factor, values


def compare(actual, predicted):
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if a.shape != p.shape or a.ndim != 1:
        raise ValueError("Actual and estimated values must have matching one-dimensional shapes.")
    valid = np.isfinite(a) & np.isfinite(p) & (a >= 0) & (p >= 0)
    a, p = a[valid], p[valid]
    if not len(a):
        return None
    errors = p - a
    nonzero = a > 0
    return {"N": len(a), "MAPE N": int(nonzero.sum()),
            "MAE": float(np.mean(np.abs(errors))),
            "RMSE": float(np.sqrt(np.mean(errors**2))),
            "MAPE (%)": float(np.mean(np.abs(errors[nonzero] / a[nonzero])) * 100)
            if nonzero.any() else np.nan}


def evaluate_csv(df):
    results = []
    for label, key in (("Calories (kcal)", "calories"), ("Protein (g)", "protein"),
                       ("Carbohydrates (g)", "carbs"), ("Fat (g)", "fat"),
                       ("Weight (g)", "weight")):
        a, p = "actual_" + key, "estimated_" + key
        if a in df and p in df:
            m = compare(pd.to_numeric(df[a], errors="coerce"), pd.to_numeric(df[p], errors="coerce"))
            if m:
                results.append({"Target": label, **m, "Excluded rows": len(df) - m["N"]})
    return pd.DataFrame(results)
