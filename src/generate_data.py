"""Synthetic HR data with KNOWN ground truth. Scenarios:
  linear     - additive logistic structure (Eq. 1 of the paper)
  nonlinear  - adds interaction, U-shaped age, early-tenure spike, stalled-high-performer effect
Also: discrete-time survival generator (monthly hazards, random censoring)."""
import numpy as np, pandas as pd, json
from scipy.special import expit

TRUE_COEF = {
    "satisfaction": -0.8, "overtime": 0.7, "years_since_promotion": 0.5,
    "monthly_income": -0.4, "num_prev_companies": 0.35, "tenure_years": -0.3,
    "distance_km": 0.25, "training_hours": -0.2, "remote_days": -0.2,
    "age": -0.2, "performance": 0.0, "job_level": 0.0,
}
DEPT_EFFECT = {"Sales": 0.3, "Engineering": 0.0, "HR": -0.1, "Support": 0.2}

def stats_of(df):
    out = {}
    for f in TRUE_COEF:
        sd = df[f].std(); out[f] = (float(df[f].mean()), float(sd) if sd == sd and sd > 0 else 1.0)
    return out

def true_logit(df, st, scenario="linear"):
    l = df["department"].map(DEPT_EFFECT).to_numpy(float)
    for f, b in TRUE_COEF.items():
        m, s = st[f]; l = l + b * (df[f].to_numpy(float) - m) / s
    if scenario == "nonlinear":
        zage = (df["age"].to_numpy(float) - st["age"][0]) / st["age"][1]
        l = (l + 0.9 * ((df.overtime == 1) & (df.satisfaction <= 2)).to_numpy(float)
               + 0.5 * (zage ** 2 - 1)
               + 0.8 * (df.tenure_years < 2).to_numpy(float)
               + 0.7 * ((df.performance >= 4) & (df.years_since_promotion >= 4)).to_numpy(float))
    return l

def solve_intercept(l, rate):
    lo, hi = -12, 12
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(l + mid).mean() > rate: hi = mid
        else: lo = mid
    return mid

def oracle_prob(df, ctx):
    return expit(true_logit(df, ctx["st"], ctx["scenario"]) + ctx["b0"])

def _features(n, r):
    age = np.clip(r.normal(38, 9, n), 21, 62).round()
    job_level = np.clip(np.round((age - 21) / 10 + r.normal(0, .8, n)), 1, 5)
    tenure = np.minimum(r.gamma(2, 3, n), age - 21).round(1)
    return pd.DataFrame({
        "age": age, "gender": r.choice(["F", "M"], n, p=[.48, .52]),
        "department": r.choice(list(DEPT_EFFECT), n, p=[.3, .35, .1, .25]),
        "job_level": job_level, "tenure_years": tenure,
        "monthly_income": (2500 + 1800 * job_level + 80 * tenure + r.normal(0, 600, n)).round(),
        "overtime": r.binomial(1, .28, n),
        "satisfaction": np.clip(np.round(r.normal(3, 1, n)), 1, 5),
        "performance": np.clip(np.round(r.normal(3.2, .7, n)), 1, 5),
        "years_since_promotion": np.minimum(tenure, r.integers(0, 8, n)),
        "distance_km": np.clip(r.exponential(10, n), 1, 50).round(1),
        "num_prev_companies": r.poisson(1.8, n),
        "training_hours": np.clip(r.normal(25, 12, n), 0, 80).round(),
        "remote_days": r.integers(0, 6, n),
    })

def generate(n=5000, seed=42, base_rate=0.16, scenario="linear", return_truth=False):
    r = np.random.default_rng(seed); df = _features(n, r)
    st = stats_of(df); l = true_logit(df, st, scenario); b0 = solve_intercept(l, base_rate)
    df["attrition"] = r.binomial(1, expit(l + b0))
    if return_truth:
        ctx = dict(st=st, b0=b0, scenario=scenario); return df, ctx
    return df

def generate_survival(n=5000, seed=42, base_rate12=0.16, scenario="linear", horizon=36):
    """Monthly discrete hazards h_it = sigmoid(l_i + c + 0.6*exp(-t/6)); random censoring in [6, horizon]."""
    r = np.random.default_rng(seed); df = _features(n, r); st = stats_of(df)
    l = true_logit(df, st, scenario); g = 0.6 * np.exp(-np.arange(1, horizon + 1) / 6)
    lo, hi = -12, 12
    for _ in range(50):
        c = (lo + hi) / 2; H = expit(l[:, None] + c + g[None, :])
        if (1 - np.prod(1 - H[:, :12], axis=1)).mean() > base_rate12: hi = c
        else: lo = c
    r2 = np.random.default_rng(seed + 10_000); ev = r2.random((n, horizon)) < H
    T = np.where(ev.any(1), ev.argmax(1) + 1, horizon + 1); C = r2.integers(6, horizon + 1, n)
    df["time"] = np.minimum(T, C); df["event"] = (T <= C).astype(int)
    truth = dict(p12=1 - np.prod(1 - H[:, :12], axis=1), H=H)
    return df, truth

if __name__ == "__main__":
    import os; os.makedirs("data", exist_ok=True)
    d = generate(); d.to_csv("data/hr_synthetic.csv", index=False)
    json.dump(TRUE_COEF, open("data/true_coef.json", "w"), indent=2)
    print(d.shape, "attrition rate:", round(d.attrition.mean(), 3))
