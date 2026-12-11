import pandas as pd
from app import core
from generate_data import generate

def bundle(): return core.load_bundle("models/model.joblib")

def test_predict_frame_shape_and_ranges():
    df = generate(n=50, seed=1).drop(columns="attrition"); res = core.predict_frame(bundle(), df)
    assert len(res) == 50 and all(0 <= r["risk"] <= 1 for r in res)
    assert all(r["band"] in {"low", "medium", "high"} for r in res)

def test_overtime_recommendation_helps_overtime_workers():
    df = generate(n=300, seed=2).drop(columns="attrition"); df["overtime"] = 1
    recs = core.recommend(bundle(), df)
    assert sum(any(a["action"] == "Reduce overtime" for a in r) for r in recs) > 250

def test_gender_not_a_model_feature():
    df = generate(n=20, seed=3).drop(columns="attrition"); a = core.predict_frame(bundle(), df)
    df["gender"] = df["gender"].map({"F": "M", "M": "F"}); b = core.predict_frame(bundle(), df)
    assert [x["risk"] for x in a] == [x["risk"] for x in b]

def test_drivers_sorted_by_abs_impact():
    df = generate(n=5, seed=4).drop(columns="attrition")
    for r in core.predict_frame(bundle(), df):
        imp = [abs(d["impact"]) for d in r["drivers"]]; assert imp == sorted(imp, reverse=True)
