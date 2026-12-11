"""Model-agnostic local explanations implemented with NumPy only (no shap/lime dependency).
 - shapley_values: permutation-sampling Shapley values (Strumbelj & Kononenko style), probability space,
   interventional baseline (background rows). Efficiency holds per sampled permutation.
 - lime_importance: LIME-style weighted ridge surrogate around an instance."""
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

def _frame(arr, cols, num_cols, other, n):
    H = pd.DataFrame(arr, columns=cols)
    for c in num_cols: H[c] = H[c].astype(float)
    for c, v in other.items(): H[c] = v
    return H

def shapley_values(f, X, B, features, n_perm=20, seed=0, chunk=16):
    """f: DataFrame->probs. X: instances (DataFrame), B: background DataFrame. Returns (n, d) array."""
    rng = np.random.default_rng(seed); d = len(features); n = len(X)
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(B[c])]
    others = [c for c in X.columns if c not in features]
    Xa = X[features].to_numpy(dtype=object); Ba = B[features].to_numpy(dtype=object)
    phi = np.zeros((n, d)); steps = np.arange(d + 1)
    for s in range(0, n, chunk):
        e = min(n, s + chunk); m = e - s
        perms = np.argsort(rng.random((m, n_perm, d)), axis=-1); ranks = np.argsort(perms, axis=-1)
        bi = rng.integers(0, len(B), (m, n_perm))
        M = ranks[:, :, None, :] < steps[None, None, :, None]            # (m,p,d+1,d)
        rows = np.where(M, Xa[s:e][:, None, None, :], Ba[bi][:, :, None, :])
        flat = rows.reshape(-1, d)
        oth = {c: np.repeat(X[c].to_numpy()[s:e], n_perm * (d + 1)) for c in others}
        H = _frame(flat, features, num_cols, oth, len(flat))
        pr = np.asarray(f(H)).reshape(m, n_perm, d + 1)
        diffs = pr[..., 1:] - pr[..., :-1]; C = np.zeros((m, n_perm, d))
        np.put_along_axis(C, perms, diffs, axis=2); phi[s:e] = C.mean(1)
    return phi

def lime_importance(f, X, B, features, num_features, sd, n_samples=300, seed=0, kw_scale=0.75, alpha=1.0):
    """Returns (n, d) local coefficients (probability change per +1 SD; for categoricals: effect of keeping vs resampling)."""
    rng = np.random.default_rng(seed); d = len(features); out = np.zeros((len(X), d))
    others = [c for c in X.columns if c not in features]; kw = kw_scale * np.sqrt(d)
    cat_cols = [c for c in features if c not in num_features]
    for i in range(len(X)):
        x = X.iloc[i]; Z = pd.DataFrame({c: np.repeat(x[c], n_samples) for c in X.columns})
        D = np.zeros((n_samples, d))
        for j, c in enumerate(features):
            if c in num_features:
                z = rng.normal(0, 1, n_samples); Z[c] = float(x[c]) + z * sd[c]; D[:, j] = z
            else:
                keep = rng.random(n_samples) < 0.5; Z[c] = np.where(keep, x[c], rng.choice(B[c].to_numpy(), n_samples)); D[:, j] = keep.astype(float) - 0.5
        w = np.exp(-((D ** 2).sum(1)) / (2 * kw ** 2)); y = np.asarray(f(Z))
        out[i] = Ridge(alpha=alpha).fit(D, y, sample_weight=w).coef_
    return out
