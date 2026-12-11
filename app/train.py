"""Train, select best model on a holdout, save a versioned bundle. Run: python -m app.train"""
import sys, os, json, datetime as dt, joblib, numpy as np, pandas as pd
sys.path.insert(0, "src")
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from app.core import FEATURES
from app.zoo import zoo

def main(data="data/hr_synthetic.csv", out_dir="models"):
    if not os.path.exists(data):
        from generate_data import generate
        os.makedirs("data", exist_ok=True); generate().to_csv(data, index=False)
    df = pd.read_csv(data); y = df.pop("attrition"); X = df
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    names = ["LR", "Grad. Boosting", "HistGB", "HistGB (tuned)", "Stacking"]
    best, scores = None, {}
    for n in names:
        p = zoo(42)[n].fit(Xtr, ytr); auc = roc_auc_score(yte, p.predict_proba(Xte)[:, 1]); scores[n] = round(auc, 4)
        print(f"{n}: holdout AUC {auc:.4f}")
        if best is None or auc > best[1]: best = (n, auc)
    pipe = zoo(42)[best[0]].fit(Xtr, ytr); pte = pipe.predict_proba(Xte)[:, 1]
    pr, rc, th = precision_recall_curve(yte, pte); f1 = 2 * pr * rc / (pr + rc + 1e-9)
    ptr = pipe.predict_proba(Xtr)[:, 1]
    ref = {f: (float(X[f].median()) if pd.api.types.is_numeric_dtype(X[f]) else X[f].mode()[0]) for f in FEATURES}
    version = f"{best[0].lower().replace(' ', '').replace('(', '-').replace(')', '').replace('.', '')}-{dt.datetime.now(dt.UTC):%Y%m%d%H%M}"
    metrics = {"holdout_auc": round(best[1], 4), "holdout_pr_auc": round(average_precision_score(yte, pte), 4),
               "base_rate": round(float(y.mean()), 4), "n_train": len(Xtr), "candidates": scores, "selected": best[0]}
    bundle = {"pipeline": pipe, "version": version, "threshold": float(th[np.argmax(f1[:-1])]),
              "band_cuts": [float(np.quantile(ptr, .70)), float(np.quantile(ptr, .90))],
              "reference": ref, "metrics": metrics,
              "background": X[["gender"] + FEATURES].sample(100, random_state=0).reset_index(drop=True)}
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(bundle, f"{out_dir}/model.joblib")
    json.dump({k: v for k, v in bundle.items() if k not in ("pipeline", "background")}, open(f"{out_dir}/model_card.json", "w"), indent=2)
    print("saved", version, metrics)

if __name__ == "__main__":
    main()
