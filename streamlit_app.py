import os, requests, pandas as pd, streamlit as st
API = os.getenv("API_URL", "http://localhost:8000"); KEY = os.getenv("API_KEY", "")
H = {"X-API-Key": KEY, "X-Actor": "dashboard"}
st.set_page_config(page_title="AttritionIQ", page_icon="📉", layout="wide")

def call(method, path, timeout=30, **kw):
    try:
        r = requests.request(method, f"{API}{path}", headers=H, timeout=timeout, **kw)
        if r.status_code >= 400:
            try: detail = r.json().get("detail", r.text)
            except Exception: detail = r.text
            hint = " Import employees first (Import CSV page)." if r.status_code == 404 else ""
            st.error(f"API error {r.status_code}: {detail}.{hint}"); return None
        return r.json() if r.content else None
    except Exception as e:
        st.error(f"Could not reach the API at {API}: {e}"); return None

page = st.sidebar.radio("AttritionIQ", ["Overview", "High-risk list", "Employee", "Import CSV", "Fairness"])
st.sidebar.caption("Predictions are decision support, not decisions. Do not use for discipline or termination.")

if page == "Overview":
    s = call("GET", "/analytics/summary")
    if s and s.get("employees_scored"):
        c = st.columns(3); c[0].metric("Employees scored", s["employees_scored"]); c[1].metric("Avg risk", f"{s['avg_risk']:.1%}")
        c[2].metric("High-risk", s["by_band"].get("high", 0))
        st.subheader("Average risk by department"); st.bar_chart(pd.Series(s["by_department"]))
        st.subheader("Risk bands"); st.bar_chart(pd.Series(s["by_band"]))
    else: st.info("No scored employees yet. Import a CSV or run `python -m app.seed`.")

elif page == "High-risk list":
    top = st.slider("Show top", 5, 100, 20); data = call("GET", "/high-risk", params={"top": top})
    if data: st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)

elif page == "Employee":
    emp_id = st.number_input("Employee DB id", min_value=1, step=1)
    if st.button("Score / refresh"):
        res = call("POST", f"/employees/{emp_id}/predict")
        if res:
            st.metric("Attrition risk", f"{res['risk']:.1%}", res["band"].upper())
            a, b = st.columns(2)
            with a:
                st.subheader("Why (top drivers)"); st.dataframe(pd.DataFrame(res["drivers"]), hide_index=True)
            with b:
                st.subheader("What could help"); st.dataframe(pd.DataFrame(res["recommendations"]), hide_index=True)
            st.session_state["recs"] = res["recommendations"]
    recs = st.session_state.get("recs", [])
    if recs:
        pick = st.selectbox("Create intervention", [r["action"] for r in recs]); owner = st.text_input("Owner"); notes = st.text_area("Notes")
        if st.button("Create"):
            gain = next(r["risk_reduction"] for r in recs if r["action"] == pick)
            if call("POST", "/interventions", json={"employee_id": int(emp_id), "action": pick, "owner": owner, "notes": notes, "expected_reduction": gain}):
                st.success("Intervention created")
    ints = call("GET", f"/employees/{int(emp_id)}/interventions")
    if ints: st.subheader("Interventions"); st.dataframe(pd.DataFrame(ints), hide_index=True)

elif page == "Import CSV":
    st.write("Required columns: age, gender (F/M), department (Sales/Engineering/HR/Support), job_level, tenure_years, monthly_income, "
             "overtime (0/1), satisfaction, performance, years_since_promotion, distance_km, num_prev_companies, training_hours, remote_days. "
             "Optional: external_id (generated automatically if missing). Extra columns such as attrition are ignored.")
    tmpl = pd.DataFrame([{"external_id": "E00001", "age": 41, "gender": "F", "department": "Sales", "job_level": 2, "tenure_years": 5.7,
                          "monthly_income": 6375, "overtime": 0, "satisfaction": 3, "performance": 3, "years_since_promotion": 3,
                          "distance_km": 4.8, "num_prev_companies": 2, "training_hours": 11, "remote_days": 3}])
    st.download_button("Download CSV template", tmpl.to_csv(index=False), "employees_template.csv", "text/csv")
    f = st.file_uploader("Employee CSV", type="csv")
    if f and st.button("Import & score"):
        res = call("POST", "/employees/bulk", timeout=600, files={"file": (f.name, f.getvalue(), "text/csv")})
        if res:
            if res["imported"] > 0: st.success(f"Imported and scored {res['imported']} employees" + (f" ({res['error_count']} rows rejected)" if res["error_count"] else ""))
            else: st.error("0 rows imported. See the errors below.")
            if res.get("auto_generated_external_id"): st.info("No external_id column found: IDs E00001, E00002, ... were generated.")
            if res["error_count"]: st.dataframe(pd.DataFrame(res["errors"]), hide_index=True)

elif page == "Fairness":
    d = call("GET", "/analytics/fairness")
    if d and d["groups"]:
        st.dataframe(pd.DataFrame(d["groups"]), use_container_width=True, hide_index=True); st.caption(d["note"])
