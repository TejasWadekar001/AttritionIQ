"""AttritionIQ experiments: (1) prediction, (2) explanation fidelity,
(3) fairness audit, (4) counterfactual HR recommendations."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_recall_curve
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

SEED = 42; os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/hr_synthetic.csv")
true_coef = json.load(open("data/true_coef.json"))
y = df.pop("attrition"); X = df
cat = ["gender", "department"]; num = [c for c in X if c not in cat]

def make(model):
    pre = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(drop="first"), cat)])
    return Pipeline([("pre", pre), ("m", model)])

models = {
    "LogReg": make(LogisticRegression(max_iter=1000)),
    "RandomForest": make(RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
    "GradBoost": make(GradientBoostingClassifier(random_state=SEED)),
}

def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / (pr + rc + 1e-9); return th[np.argmax(f[:-1])]

# ---- 1. Prediction: 5-fold CV out-of-fold predictions ----
cv = StratifiedKFold(5, shuffle=True, random_state=SEED); rows, oof = [], {}
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]; oof[name] = p
    t = best_f1_threshold(y, p)
    rows.append(dict(model=name, auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                     brier=brier_score_loss(y, p), f1=f1_score(y, p >= t), threshold=t))
perf = pd.DataFrame(rows).round(4); perf.to_csv("results/performance.csv", index=False); print(perf, "\n")

plt.figure(figsize=(4.5, 4)); plt.plot([0, 1], [0, 1], "k--", lw=1)
for n, p in oof.items():
    a, b = calibration_curve(y, p, n_bins=10, strategy="quantile"); plt.plot(b, a, marker="o", label=n)
plt.xlabel("Predicted risk"); plt.ylabel("Observed rate"); plt.legend(); plt.tight_layout()
plt.savefig("results/calibration.png", dpi=200); plt.close()

# ---- 2. Explanation fidelity vs ground truth ----
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=SEED)
truth = pd.Series({k: abs(v) for k, v in true_coef.items()})
fid = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=X.columns)
    shared = list(truth.index)
    rho, pval = spearmanr(imp[shared], truth[shared]); fid[name] = dict(spearman=rho, p=pval)
    imp.sort_values().plot.barh(figsize=(5, 4), title=f"{name}: permutation importance")
    plt.tight_layout(); plt.savefig(f"results/importance_{name}.png", dpi=200); plt.close()
pd.DataFrame(fid).T.round(4).to_csv("results/explanation_fidelity.csv"); print("Explanation fidelity:\n", pd.DataFrame(fid).T.round(3), "\n")

# ---- 3. Fairness audit (best model by AUC, out-of-fold) ----
best = perf.sort_values("auc").iloc[-1]; p = oof[best.model]; flag = p >= best.threshold
aud = X.assign(y=y.values, flag=flag, ageg=pd.cut(X.age, [0, 30, 45, 100], labels=["<30", "30-45", "45+"]))
out = []
for g in ["gender", "ageg", "department"]:
    for k, s in aud.groupby(g, observed=True):
        out.append(dict(attr=g, group=k, n=len(s), flag_rate=s.flag.mean(), tpr=s.flag[s.y == 1].mean(),
                        fpr=s.flag[s.y == 0].mean()))
fair = pd.DataFrame(out).round(4); fair.to_csv("results/fairness.csv", index=False); print("Fairness:\n", fair, "\n")

# ---- 4. Counterfactual recommendations for top-decile risk ----
m = models[best.model]; m.fit(X, y); risk = m.predict_proba(X)[:, 1]
hi = X[risk >= np.quantile(risk, .9)].copy()
actions = {  # actionable levers only (not satisfaction/age/etc.)
    "Cut overtime": lambda d: d.assign(overtime=0),
    "Promotion review": lambda d: d.assign(years_since_promotion=np.minimum(d.years_since_promotion, 1)),
    "+20h training": lambda d: d.assign(training_hours=np.minimum(d.training_hours + 20, 80)),
    "Allow 2+ remote days": lambda d: d.assign(remote_days=np.maximum(d.remote_days, 2)),
}
base = m.predict_proba(hi)[:, 1]; delta = pd.DataFrame({k: base - m.predict_proba(f(hi))[:, 1] for k, f in actions.items()})
delta.to_csv("results/recommendation_deltas.csv", index=False)
summary = pd.DataFrame({"mean_risk_reduction": delta.mean(), "pct_employees_helped_>2pts": (delta > .02).mean()}).round(4)
summary.to_csv("results/recommendations_summary.csv"); print("Recommendations (top-decile risk):\n", summary)
