"""Discrete-time survival model: person-month logistic hazard. Handles censored employees and returns a
risk curve over the next months (not just a single binary 'leaves within 12 months' label)."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from app.core import NUM, CAT, FEATURES

class DiscreteTimeSurvival:
    def __init__(self, base_estimator, horizon=12):
        self.base, self.horizon = base_estimator, horizon
        pre = ColumnTransformer([("n", StandardScaler(), NUM + ["month", "log_month"]),
                                 ("c", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT)], sparse_threshold=0)
        self.pipe = Pipeline([("pre", pre), ("m", base_estimator)])

    @staticmethod
    def _month_feats(df, month):
        X = df[FEATURES].copy(); X["month"] = month.astype(float); X["log_month"] = np.log(month.astype(float)); return X

    def fit(self, df, time, event):
        time = np.asarray(time).astype(int); event = np.asarray(event).astype(int)
        reps = np.minimum(time, self.horizon); idx = np.repeat(np.arange(len(df)), reps)
        month = np.concatenate([np.arange(1, r + 1) for r in reps])
        y = ((event[idx] == 1) & (month == time[idx])).astype(int)
        self.pipe.fit(self._month_feats(df.iloc[idx].reset_index(drop=True), month), y); return self

    def hazards(self, df, months=None):
        months = months or self.horizon; n = len(df); idx = np.repeat(np.arange(n), months)
        month = np.tile(np.arange(1, months + 1), n)
        h = self.pipe.predict_proba(self._month_feats(df.iloc[idx].reset_index(drop=True), month))[:, 1]
        return h.reshape(n, months)

    def risk_curve(self, df, months=None):
        """Cumulative probability of leaving by month t, t=1..months (n x months)."""
        return 1 - np.cumprod(1 - self.hazards(df, months), axis=1)
