"""Multi-seed experiments for the paper. Outputs paper/tables/*.tex, paper/figures/*.pdf, paper/results.json"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from scipy.special import expit
from scipy.stats import spearmanr, kendalltau
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from generate_data import generate, TRUE_COEF, DEPT_EFFECT
from app.core import ACTIONS, NUM

SEEDS = range(10)
def make(model, cat):
    pre = ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(drop="first", handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("m", model)])
MODELS = {
    "LogReg": lambda s: make(LogisticRegression(max_iter=1000), ["gender", "department"]),
    "LogReg (no gender)": lambda s: make(LogisticRegression(max_iter=1000), ["department"]),
    "Random Forest": lambda s: make(RandomForestClassifier(200, min_samples_leaf=5, n_jobs=-1, random_state=s), ["gender", "department"]),
    "Grad. Boosting": lambda s: make(GradientBoostingClassifier(random_state=s), ["gender", "department"]),
}
def tlogit(df, st):
    l = df.department.map(DEPT_EFFECT).to_numpy(float)
    for f, b in TRUE_COEF.items(): m, s = st[f]; l = l + b * (df[f] - m) / s
    return l
def solve_b(l, rate=.16):
    lo, hi = -10, 10
    for _ in range(50):
        mid = (lo + hi) / 2
        if expit(l + mid).mean() > rate: hi = mid
        else: lo = mid
    return mid
def p10(y, p):
    k = int(len(y) * .1); return y.to_numpy()[np.argsort(-p)[:k]].mean()
def ageband(a): return pd.cut(a, [0, 29.5, 44.5, 100], labels=["<30", "30-45", "45+"])

perf, fid, fair, rec = [], [], [], []; cal0 = {}
for s in SEEDS:
    df = generate(n=5000, seed=s); y = df.pop("attrition"); X = df
    st = {f: (X[f].mean(), X[f].std() or 1.0) for f in TRUE_COEF}
    l0 = tlogit(X, st); b0 = solve_b(l0); ptrue = expit(l0 + b0)
    perf.append(dict(seed=s, model="Oracle", auc=roc_auc_score(y, ptrue), pr=average_precision_score(y, ptrue), brier=brier_score_loss(y, ptrue), p10=p10(y, ptrue)))
    ab = ageband(X.age)
    fair.append(dict(seed=s, model="True rate", **{f"flag_{g}": y[ab == g].mean() for g in ["<30", "30-45", "45+"]}, tpr_gender=np.nan, tpr_age=np.nan))
    cv = StratifiedKFold(5, shuffle=True, random_state=s)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=s)
    for name, mk in MODELS.items():
        p = cross_val_predict(mk(s), X, y, cv=cv, method="predict_proba")[:, 1]
        perf.append(dict(seed=s, model=name, auc=roc_auc_score(y, p), pr=average_precision_score(y, p), brier=brier_score_loss(y, p), p10=p10(y, p)))
        if s == 0: cal0[name] = calibration_curve(y, p, n_bins=10, strategy="quantile")
        m = mk(s).fit(Xtr, ytr); pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=s)
        imp = pd.Series(pi.importances_mean, index=X.columns); keys = list(TRUE_COEF)
        fid.append(dict(seed=s, model=name, rho=spearmanr(imp[keys], [abs(TRUE_COEF[k]) for k in keys])[0]))
        if name in ("LogReg", "Grad. Boosting"):
            flag = p >= np.quantile(p, .8); g = X.gender.to_numpy(); yy = y.to_numpy()
            tpr = lambda mask: flag[mask & (yy == 1)].mean()
            tp_age = [tpr((ab == k).to_numpy()) for k in ["<30", "30-45", "45+"]]
            fair.append(dict(seed=s, model=name, **{f"flag_{k}": flag[(ab == k).to_numpy()].mean() for k in ["<30", "30-45", "45+"]},
                             tpr_gender=abs(tpr(g == "F") - tpr(g == "M")), tpr_age=max(tp_age) - min(tp_age)))
            # recommendations: deployed-style fit on all data, top decile
            mf = mk(s).fit(X, y); pr_ = mf.predict_proba(X)[:, 1]; top = X[pr_ >= np.quantile(pr_, .9)]
            base_t = expit(tlogit(top, st) + b0)
            for a, fn in ACTIONS.items():
                cf = fn(top)
                rec.append(dict(seed=s, model=name, action=a, est=(mf.predict_proba(top)[:, 1] - mf.predict_proba(cf)[:, 1]).mean(),
                                true=(base_t - expit(tlogit(cf, st) + b0)).mean()))
P = pd.DataFrame(perf); F = pd.DataFrame(fid); R = pd.DataFrame(rec); Fa = pd.DataFrame(fair)
ms = lambda s_, d=3: f"${s_.mean():.{d}f}\\pm{s_.std():.{d}f}$"
order = ["Oracle", "LogReg", "LogReg (no gender)", "Random Forest", "Grad. Boosting"]
rows = []
for m in order:
    a = P[P.model == m]; r = F[F.model == m].rho if m != "Oracle" else None
    rows.append(f"{m} & {ms(a.auc)} & {ms(a.pr)} & {ms(a.brier)} & {ms(a.p10)} & {ms(r) if r is not None else '--'} \\\\")
open("paper/tables/perf.tex", "w").write("\n".join(rows)[:-2].rstrip() + "%\n")
rows = []
for m in ["True rate", "LogReg", "Grad. Boosting"]:
    a = Fa[Fa.model == m]
    t = lambda c: ms(a[c]) if a[c].notna().any() else "--"
    rows.append(f"{m} & {t('flag_<30')} & {t('flag_30-45')} & {t('flag_45+')} & {t('tpr_gender')} & {t('tpr_age')} \\\\")
open("paper/tables/fair.tex", "w").write("\n".join(rows)[:-2].rstrip() + "%\n")
G = R.groupby(["action", "model"])[["est", "true"]].agg(["mean", "std"])
rows = []
for a in ACTIONS:
    t_ = R[(R.action == a) & (R.model == "LogReg")].true; l_ = R[(R.action == a) & (R.model == "LogReg")].est; g_ = R[(R.action == a) & (R.model == "Grad. Boosting")].est
    rows.append(f"{a} & {ms(t_)} & {ms(l_)} & {ms(g_)} \\\\")
open("paper/tables/rec.tex", "w").write("\n".join(rows)[:-2].rstrip() + "%\n")
agree = {}
for m in ["LogReg", "Grad. Boosting"]:
    q = R[R.model == m]; mae = (q.est - q.true).abs().mean()
    tau = np.nanmean([kendalltau(g.est, g.true)[0] for _, g in q.groupby("seed")])
    top1 = np.mean([g.loc[g.est.idxmax(), "action"] == g.loc[g.true.idxmax(), "action"] for _, g in q.groupby("seed")])
    agree[m] = dict(mae=mae, tau=tau, top1=top1)
PA = P.groupby("model")[["auc", "pr", "brier", "p10"]].agg(["mean", "std"]); PA.columns = ["_".join(c) for c in PA.columns]
out = dict(perf=PA.round(4).to_dict("index"),
           fid=F.groupby("model").rho.agg(["mean", "std", "min"]).round(4).to_dict("index"), agree=agree,
           fair=Fa.groupby("model").mean(numeric_only=True).round(4).to_dict("index"),
           rec=R.groupby(["action", "model"])[["est", "true"]].mean().round(4).reset_index().to_dict("records"),
           base_rate=float(y.mean()))
json.dump(out, open("paper/results.json", "w"), indent=1, default=float)
# figures
fig, ax = plt.subplots(figsize=(3.4, 3.0)); ax.plot([0, 1], [0, 1], "k--", lw=.8)
for n in ["LogReg", "Random Forest", "Grad. Boosting"]: a, b = cal0[n]; ax.plot(b, a, marker="o", ms=3, lw=1, label=n)
ax.set_xlabel("Predicted risk"); ax.set_ylabel("Observed attrition rate"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("paper/figures/calibration.pdf"); plt.close()
fig, ax = plt.subplots(figsize=(3.4, 3.0)); w = .27; x = np.arange(len(ACTIONS))
mm = lambda m, c: [R[(R.action == a) & (R.model == m)][c].mean() for a in ACTIONS]
ax.bar(x - w, mm("LogReg", "true"), w, label="True (simulation)"); ax.bar(x, mm("LogReg", "est"), w, label="LogReg est.")
ax.bar(x + w, mm("Grad. Boosting", "est"), w, label="GB est.")
ax.set_xticks(x); ax.set_xticklabels(["Overtime", "Promotion", "Training", "Remote"], fontsize=7); ax.set_ylabel("Mean risk reduction"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("paper/figures/recommendations.pdf"); plt.close()
print(json.dumps(out, indent=1, default=float)[:6000])
for f in ["perf", "fair", "rec"]: print("\n", f); print(open(f"paper/tables/{f}.tex").read())
