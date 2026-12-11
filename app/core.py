"""Model core: no web/DB deps. Training pipeline, scoring, local explanations, recommendations.
NOTE: gender is deliberately NOT a model feature; it is stored only for fairness auditing."""
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["age", "job_level", "tenure_years", "monthly_income", "overtime", "satisfaction", "performance",
       "years_since_promotion", "distance_km", "num_prev_companies", "training_hours", "remote_days"]
CAT = ["department"]
FEATURES = CAT + NUM

def build_pipeline(model, cat=None):
    cat = CAT if cat is None else cat
    pre = ColumnTransformer([("n", StandardScaler(), NUM),
                             ("c", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)], sparse_threshold=0)
    return Pipeline([("pre", pre), ("m", model)])

ACTIONS = {  # actionable levers only
    "Reduce overtime": lambda d: d.assign(overtime=0),
    "Promotion / career review": lambda d: d.assign(years_since_promotion=np.minimum(d.years_since_promotion, 1)),
    "+20h training": lambda d: d.assign(training_hours=np.minimum(d.training_hours + 20, 80)),
    "Allow 2+ remote days": lambda d: d.assign(remote_days=np.maximum(d.remote_days, 2)),
}

def load_bundle(path):
    return joblib.load(path)  # only load files you trained yourself (pickle)

def band(risk, cuts):
    return "high" if risk >= cuts[1] else "medium" if risk >= cuts[0] else "low"

def _py(v):
    return v.item() if hasattr(v, "item") else v

def _occlusion(bundle, df, base):
    pipe = bundle["pipeline"]; d = {}
    for f in FEATURES:
        alt = df.copy(); alt[f] = bundle["reference"][f]
        d[f] = base - pipe.predict_proba(alt)[:, 1]
    return np.column_stack([d[f] for f in FEATURES])

def explain(bundle, df, top_k=5, method="occlusion"):
    """Local explanations in probability space. Positive impact = this employee's value pushes risk UP.
    method='occlusion': swap one feature for the population reference (fast).
    method='shapley'  : permutation-sampling Shapley values vs. a stored background sample (efficient, slower).
    Associational, not causal."""
    pipe = bundle["pipeline"]; base = pipe.predict_proba(df)[:, 1]
    if method == "shapley" and bundle.get("background") is not None:
        from app.shapley import shapley_values
        phi = shapley_values(lambda d: pipe.predict_proba(d)[:, 1], df, bundle["background"], FEATURES, n_perm=20)
    else:
        phi = _occlusion(bundle, df, base)
    out = []
    for i in range(len(df)):
        order = np.argsort(-np.abs(phi[i]))[:top_k]
        out.append([{"feature": FEATURES[j], "value": _py(df.iloc[i][FEATURES[j]]), "impact": round(float(phi[i, j]), 4),
                     "direction": "increases" if phi[i, j] > 0 else "decreases"} for j in order])
    return base, out

def recommend(bundle, df, min_gain=0.005):
    pipe = bundle["pipeline"]; base = pipe.predict_proba(df)[:, 1]
    gains = {k: base - pipe.predict_proba(f(df))[:, 1] for k, f in ACTIONS.items()}
    return [sorted(({"action": k, "risk_reduction": round(float(g[i]), 4)} for k, g in gains.items()
                    if g[i] > min_gain), key=lambda r: -r["risk_reduction"]) for i in range(len(df))]

def predict_frame(bundle, df, top_k=5, method="occlusion"):
    risk, drivers = explain(bundle, df, top_k, method); recs = recommend(bundle, df)
    return [{"risk": round(float(r), 4), "band": band(r, bundle["band_cuts"]),
             "flagged": bool(r >= bundle["threshold"]), "model_version": bundle["version"],
             "drivers": drivers[i], "recommendations": recs[i]} for i, r in enumerate(risk)]
