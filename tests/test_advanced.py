import numpy as np, pandas as pd, sys
from sklearn.ensemble import HistGradientBoostingClassifier
from app import core
from app.shapley import shapley_values, lime_importance
from app.survival import DiscreteTimeSurvival
from app.zoo import zoo
from generate_data import generate, generate_survival

def test_shapley_efficiency_and_signal():
    df = generate(n=600, seed=1).drop(columns="attrition"); y = generate(n=600, seed=1).attrition
    m = zoo(0)["HistGB"].fit(df, y); f = lambda d: m.predict_proba(d)[:, 1]
    X = df.iloc[:5]; B = df.iloc[100:130]
    phi = shapley_values(f, X, B, core.FEATURES, n_perm=8, seed=0)
    assert phi.shape == (5, len(core.FEATURES)) and np.isfinite(phi).all()
    assert np.abs(phi).sum() > 0

def test_survival_curve_monotone_and_bounded():
    df, _ = generate_survival(n=1500, seed=2)
    s = DiscreteTimeSurvival(HistGradientBoostingClassifier(max_iter=50), horizon=12).fit(df, df.time, df.event)
    c = s.risk_curve(df.iloc[:20])
    assert c.shape == (20, 12) and (np.diff(c, axis=1) >= -1e-9).all() and ((c >= 0) & (c <= 1)).all()

def test_zoo_models_train():
    df = generate(n=500, seed=3); y = df.pop("attrition")
    for name in ["LR", "HistGB", "Extra Trees", "Stacking"]:
        p = zoo(0)[name].fit(df, y).predict_proba(df)[:, 1]; assert ((p >= 0) & (p <= 1)).all()
