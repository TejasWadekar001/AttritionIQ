"""Advanced-algorithm experiments. Usage: python src/paper_experiments_v2.py {zoo|explain|survival|recs|all}
Writes JSONL to paper/results_v2/. Resumable."""
import sys, os, json, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, "src"); sys.path.insert(0, ".")
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from generate_data import generate, generate_survival, oracle_prob
from app.zoo import zoo
from app.core import ACTIONS, FEATURES, NUM, build_pipeline
from app.shapley import shapley_values, lime_importance
from app.survival import DiscreteTimeSurvival

OUT = "paper/results_v2"; SCEN = ["linear", "nonlinear"]
NZ, NE, NS, NR = (int(os.getenv(k, d)) for k, d in [("NZOO", 5), ("NEXPL", 3), ("NSURV", 5), ("NRECS", 5)])

def done(name):
    p = f"{OUT}/{name}.jsonl"
    return {json.dumps(json.loads(l)["key"]) for l in open(p)} if os.path.exists(p) else set()
def write(name, key, **rec):
    with open(f"{OUT}/{name}.jsonl", "a") as f: f.write(json.dumps(dict(key=key, **rec), default=float) + "\n")
def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))
def p10(y, p): k = int(len(y) * .1); return float(y[np.argsort(-p)[:k]].mean())
def metrics(y, p): return dict(auc=roc_auc_score(y, p), pr=average_precision_score(y, p), brier=brier_score_loss(y, p), ece=ece(y, p), p10=p10(y, p))

def run_zoo():
    seen = done("zoo")
    for sc in SCEN:
        for s in range(NZ):
            df, ctx = generate(seed=s, scenario=sc, return_truth=True); y = df.pop("attrition").to_numpy(); X = df
            k = [sc, s, "Oracle"]
            if json.dumps(k) not in seen: write("zoo", k, scenario=sc, seed=s, model="Oracle", time=0, **metrics(y, oracle_prob(X, ctx)))
            cv = StratifiedKFold(3, shuffle=True, random_state=s)
            for name, pipe in zoo(s).items():
                k = [sc, s, name]
                if json.dumps(k) in seen: continue
                t = time.time(); p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
                write("zoo", k, scenario=sc, seed=s, model=name, time=time.time() - t, **metrics(y, p)); print("zoo", k, round(time.time() - t, 1), flush=True)

def run_explain():
    seen = done("explain")
    for sc in SCEN:
        for s in range(NE):
            df, ctx = generate(seed=s, scenario=sc, return_truth=True); y = df.pop("attrition"); X = df
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=s)
            inst = Xte.sample(60, random_state=s).reset_index(drop=True); B = Xtr.sample(25, random_state=s).reset_index(drop=True)
            f_or = lambda d: oracle_prob(d, ctx)
            ref = np.abs(shapley_values(f_or, inst, B, FEATURES, 12, seed=s)).mean(0)
            ref2 = np.abs(shapley_values(f_or, inst, B, FEATURES, 12, seed=s + 100)).mean(0)
            noise_ceiling = spearmanr(ref, ref2)[0]
            sd = {c: float(Xtr[c].std()) for c in NUM}; refv = {c: (float(Xtr[c].median()) if c in NUM else Xtr[c].mode()[0]) for c in FEATURES}
            for name in ["LR", "Random Forest", "HistGB"]:
                k = [sc, s, name]
                if json.dumps(k) in seen: continue
                m = zoo(s)[name].fit(Xtr, ytr); f = lambda d: m.predict_proba(d)[:, 1]
                phi = shapley_values(f, inst, B, FEATURES, 12, seed=s); sh = np.abs(phi).mean(0)
                eff = float(np.abs(phi.sum(1) - (f(inst) - f(B).mean())).mean())
                base = f(inst); occ = []
                for c in FEATURES:
                    alt = inst.copy(); alt[c] = refv[c]; occ.append(np.abs(base - f(alt)).mean())
                lm = np.abs(lime_importance(f, inst, B, FEATURES, NUM, sd, 300, seed=s)).mean(0)
                pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=s)
                perm = pd.Series(pi.importances_mean, index=X.columns)[FEATURES].to_numpy()
                top3 = lambda v: set(np.argsort(-v)[:3]); r = {}
                for lab, v in [("Shapley", sh), ("Occlusion", np.array(occ)), ("LIME-style", lm), ("Permutation", perm)]:
                    r[lab] = dict(rho=float(spearmanr(v, ref)[0]), top3=len(top3(v) & top3(ref)) / 3)
                write("explain", k, scenario=sc, seed=s, model=name, noise_ceiling=float(noise_ceiling), shapley_gap=eff, methods=r)
                print("explain", k, {a: round(b["rho"], 2) for a, b in r.items()}, flush=True)

def known12(d): return ((d.event == 1) & (d.time <= 12)) | (d.time >= 12)
def run_survival():
    seen = done("survival")
    mk = {"LR": lambda: LogisticRegression(max_iter=1000),
          "HistGB": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=0)}
    for sc in SCEN:
        for s in range(NS):
            k = [sc, s]
            if json.dumps(k) in seen: continue
            df, tr_ = generate_survival(seed=s, scenario=sc); idx = np.random.default_rng(s).permutation(len(df)); cut = int(.7 * len(df))
            tr, te = df.iloc[idx[:cut]].reset_index(drop=True), df.iloc[idx[cut:]].reset_index(drop=True); p12 = tr_["p12"][idx[cut:]]
            kn_tr, kn_te = known12(tr).to_numpy(), known12(te).to_numpy(); y12 = lambda d: ((d.event == 1) & (d.time <= 12)).astype(int).to_numpy()
            res = {"Oracle": dict(auc=roc_auc_score(y12(te)[kn_te], p12[kn_te]), brier=brier_score_loss(y12(te)[kn_te], p12[kn_te]), rmse=0.0)}
            def ev(name, risk):
                yt = y12(te)[kn_te]; res[name] = dict(auc=roc_auc_score(yt, risk[kn_te]), brier=brier_score_loss(yt, np.clip(risk[kn_te], 0, 1)), rmse=float(np.sqrt(np.mean((risk - p12) ** 2))))
            for n, f in mk.items():
                b = build_pipeline(f()).fit(tr[kn_tr], y12(tr)[kn_tr]); ev(f"Binary {n}", b.predict_proba(te)[:, 1])
                sv = DiscreteTimeSurvival(f(), 12).fit(tr, tr.time, tr.event); ev(f"Survival {n}", sv.risk_curve(te, 12)[:, 11])
            write("survival", k, scenario=sc, seed=s, censored_dropped=float(1 - kn_tr.mean()), res=res); print("surv", k, {a: round(b["auc"], 3) for a, b in res.items()}, flush=True)

def run_recs():
    seen = done("recs")
    for sc in SCEN:
        for s in range(NR):
            df, ctx = generate(seed=s, scenario=sc, return_truth=True); y = df.pop("attrition"); X = df
            for name in ["LR", "Grad. Boosting", "HistGB (tuned)", "Stacking"]:
                k = [sc, s, name]
                if json.dumps(k) in seen: continue
                m = zoo(s)[name].fit(X, y); risk = m.predict_proba(X)[:, 1]; top = X[risk >= np.quantile(risk, .9)].reset_index(drop=True); b = oracle_prob(top, ctx); m_b = m.predict_proba(top)[:, 1]
                rows = []
                for a, fn in ACTIONS.items():
                    cf = fn(top); te_ = b - oracle_prob(cf, ctx); es_ = m_b - m.predict_proba(cf)[:, 1]
                    r = float(pearsonr(es_, te_)[0]) if te_.std() > 1e-9 and es_.std() > 1e-9 else float("nan")
                    rows.append(dict(action=a, est=float(es_.mean()), true=float(te_.mean()), r_ind=r, mae_ind=float(np.abs(es_ - te_).mean())))
                write("recs", k, scenario=sc, seed=s, model=name, rows=rows); print("recs", k, flush=True)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); w = sys.argv[1] if len(sys.argv) > 1 else "all"
    for n, f in [("survival", run_survival), ("explain", run_explain), ("recs", run_recs), ("zoo", run_zoo)]:
        if w in (n, "all"): f()
    print("DONE", w, flush=True)
