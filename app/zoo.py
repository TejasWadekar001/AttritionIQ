"""Model zoo. All algorithms are scikit-learn (no extra dependencies). Optional XGBoost / LightGBM
adapters are registered only if those libraries are installed (not evaluated in the paper)."""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
                              ExtraTreesClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RandomizedSearchCV
from app.core import build_pipeline

def _hgb(seed): return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)

def _tuned_hgb(seed):
    grid = {"learning_rate": [0.03, 0.05, 0.1], "max_leaf_nodes": [8, 15, 31], "min_samples_leaf": [20, 50, 100],
            "l2_regularization": [0.0, 1.0, 10.0]}
    return RandomizedSearchCV(HistGradientBoostingClassifier(max_iter=200, random_state=seed), grid, n_iter=5, cv=3,
                              scoring="roc_auc", random_state=seed, n_jobs=1)

def _stack(seed):
    return StackingClassifier([("lr", LogisticRegression(max_iter=1000)),
                               ("rf", RandomForestClassifier(100, min_samples_leaf=5, random_state=seed)),
                               ("hgb", _hgb(seed))], final_estimator=LogisticRegression(max_iter=1000), cv=3,
                              stack_method="predict_proba")

def estimators(seed=0):
    z = {
        "LR": LogisticRegression(max_iter=1000),
        "LR (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(100, min_samples_leaf=5, random_state=seed),
        "Extra Trees": ExtraTreesClassifier(100, min_samples_leaf=5, random_state=seed),
        "Grad. Boosting": GradientBoostingClassifier(random_state=seed),
        "HistGB": _hgb(seed),
        "HistGB (tuned)": _tuned_hgb(seed),
        "HistGB (calibrated)": CalibratedClassifierCV(_hgb(seed), method="isotonic", cv=3),
        "MLP": MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed),
        "Stacking": _stack(seed),
    }
    try:
        from xgboost import XGBClassifier; z["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, eval_metric="logloss")
    except Exception: pass
    try:
        from lightgbm import LGBMClassifier; z["LightGBM"] = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1)
    except Exception: pass
    return z

def zoo(seed=0, cat=None):
    return {k: build_pipeline(v, cat) for k, v in estimators(seed).items()}
