"""Train the survival model on synthetic time-to-exit data. python -m app.train_survival"""
import sys, joblib, os; sys.path.insert(0, "src")
from sklearn.ensemble import HistGradientBoostingClassifier
from generate_data import generate_survival
from app.survival import DiscreteTimeSurvival

def main(out="models/survival.joblib"):
    df, _ = generate_survival(n=5000, seed=42, scenario="nonlinear")
    m = DiscreteTimeSurvival(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0), horizon=12)
    m.fit(df, df.time, df.event); os.makedirs("models", exist_ok=True); joblib.dump(m, out); print("saved", out)
if __name__ == "__main__": main()
