import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import kendalltau
R = "paper/results_v2"; T = "paper/tables2"
rd = lambda n: [json.loads(l) for l in open(f"{R}/{n}.jsonl")]
ms = lambda v, d=3: f"${np.mean(v):.{d}f}\\pm{np.std(v, ddof=1):.{d}f}$"
def out(name, rows): open(f"{T}/{name}.tex", "w").write("\n".join(rows)[:-2].rstrip() + "%\n")
summary = {}

# ---- zoo ----
Z = pd.DataFrame(rd("zoo")); order = ["Oracle", "LR", "LR (balanced)", "Random Forest", "Extra Trees", "Grad. Boosting", "HistGB", "HistGB (tuned)", "HistGB (calibrated)", "MLP", "Stacking"]
for sc in ["linear", "nonlinear"]:
    q = Z[Z.scenario == sc]; best = q[q.model != "Oracle"].groupby("model").auc.mean().idxmax(); rows = []
    for m in [o for o in order if o in set(q.model)]:
        a = q[q.model == m]; cell = lambda c, d=3: ms(a[c], d)
        auc = cell("auc"); auc = f"\\mathbf{{{auc[1:-1]}}}".join(["$", "$"]) if m == best else auc
        rows.append(f"{m} & {auc} & {cell('pr')} & {cell('brier')} & {cell('ece')} & {cell('p10')} \\\\")
    out(f"zoo_{sc}", rows)
    g = q.groupby("model")[["auc", "brier", "ece", "p10", "time"]].mean(); n = q.seed.nunique()
    summary[sc] = dict(best=best, n_seeds=n, table=g.round(4).to_dict("index"))
# figure
fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.6), sharex=True)
for ax, sc, ttl in zip(axs, ["linear", "nonlinear"], ["Linear scenario", "Non-linear scenario"]):
    q = Z[(Z.scenario == sc) & (Z.model != "Oracle")].groupby("model").auc.agg(["mean", "std"]).reindex([o for o in order[1:]]).dropna()
    ax.barh(range(len(q)), q["mean"], xerr=q["std"], color="#4c72b0", height=.65, error_kw=dict(lw=.7))
    ax.axvline(Z[(Z.scenario == sc) & (Z.model == "Oracle")].auc.mean(), color="k", ls="--", lw=.9, label="Oracle")
    ax.set_yticks(range(len(q))); ax.set_yticklabels(q.index, fontsize=6); ax.invert_yaxis(); ax.set_title(ttl, fontsize=8); ax.set_xlim(.70, .87)
axs[1].set_xlabel("Cross-validated AUC", fontsize=8); fig.tight_layout(); fig.savefig("paper/figures/zoo_auc.pdf"); plt.close()

# ---- explanation ----
E = rd("explain"); methods = ["Shapley", "LIME-style", "Occlusion", "Permutation"]; mods = ["LR", "Random Forest", "HistGB"]; rows = []
for me in methods:
    cells = []
    for sc in ["linear", "nonlinear"]:
        for m in mods:
            v = [e["methods"][me]["rho"] for e in E if e["scenario"] == sc and e["model"] == m]; cells.append(f"${np.mean(v):.2f}$")
    rows.append(f"{me} & " + " & ".join(cells) + " \\\\")
nc = [f"${np.mean([e['noise_ceiling'] for e in E if e['scenario'] == sc]):.2f}$" for sc in ["linear", "nonlinear"]]
rows.append(f"Reference noise ceiling & \\multicolumn{{3}}{{c}}{{{nc[0]}}} & \\multicolumn{{3}}{{c}}{{{nc[1]}}} \\\\")
out("explain", rows)
summary["explain"] = {me: {sc: float(np.mean([e["methods"][me]["rho"] for e in E if e["scenario"] == sc])) for sc in ["linear", "nonlinear"]} for me in methods}
summary["explain_top3"] = {me: float(np.mean([e["methods"][me]["top3"] for e in E])) for me in methods}
summary["shapley_gap"] = float(np.mean([e["shapley_gap"] for e in E])); summary["noise_ceiling"] = nc

# ---- survival ----
S = rd("survival"); names = ["Oracle", "Binary LR", "Survival LR", "Binary HistGB", "Survival HistGB"]; rows = []
for n in names:
    cells = []
    for sc in ["linear", "nonlinear"]:
        a = [s["res"][n]["auc"] for s in S if s["scenario"] == sc]; r = [s["res"][n]["rmse"] for s in S if s["scenario"] == sc]
        cells += [ms(a), ms(r) if n != "Oracle" else "--"]
    rows.append(f"{n} & " + " & ".join(cells) + " \\\\")
out("survival", rows); summary["survival_censored_dropped"] = float(np.mean([s["censored_dropped"] for s in S]))
summary["survival"] = {sc: {n: dict(auc=float(np.mean([s["res"][n]["auc"] for s in S if s["scenario"] == sc])), rmse=float(np.mean([s["res"][n]["rmse"] for s in S if s["scenario"] == sc]))) for n in names} for sc in ["linear", "nonlinear"]}

# ---- recommendations ----
C = rd("recs"); mods = ["LR", "Grad. Boosting", "HistGB (tuned)", "Stacking"]; rows = []; sm = {}
for m in mods:
    cells = []
    for sc in ["linear", "nonlinear"]:
        rs = [r for r in C if r["scenario"] == sc and r["model"] == m]
        mae = np.mean([abs(x["est"] - x["true"]) for r in rs for x in r["rows"]])
        tau = np.nanmean([kendalltau([x["est"] for x in r["rows"]], [x["true"] for x in r["rows"]])[0] for r in rs])
        ro = np.nanmean([x["r_ind"] for r in rs for x in r["rows"] if x["action"] == "Reduce overtime"])
        imae = np.mean([x["mae_ind"] for r in rs for x in r["rows"]])
        cells += [f"${mae:.4f}$", f"${imae:.3f}$", f"${ro:.2f}$"]; sm.setdefault(m, {})[sc] = dict(mae=float(mae), tau=float(tau), r_overtime=float(ro), mae_ind=float(imae))
    rows.append(f"{m} & " + " & ".join(cells) + " \\\\")
out("recs2", rows); summary["recs"] = sm
json.dump(summary, open("paper/results_v2/summary.json", "w"), indent=1, default=float); print(json.dumps(summary, indent=1, default=float)[:7000])
