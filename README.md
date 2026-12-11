# AttritionIQ: Explainable Employee Attrition Prediction with Actionable, Fairness-Audited Recommendations

## Research questions
RQ1. How do interpretable vs. ensemble models compare on attrition prediction (discrimination AND calibration)?
RQ2. Do post-hoc explanations recover the true drivers of attrition? (measured against known ground truth)
RQ3. Does the model flag protected/demographic groups at unequal rates, and is the gap explained by base rates?
RQ4. Can counterfactual simulation on *actionable* features rank HR interventions by estimated risk reduction?

## Method
- Data: synthetic generator with known logistic ground truth (src/generate_data.py). Swap in IBM HR Analytics / real HRIS data via the same schema.
- Models: LogReg, RandomForest, GradientBoosting; 5-fold stratified CV; AUC, PR-AUC, Brier, F1@best threshold.
- Explainability: permutation importance, Spearman rank-correlation with true |coefficients|. (Extension: SHAP, LIME.)
- Fairness: flag rate, TPR, FPR by gender, age band, department.
- Recommendations: counterfactual edits to actionable features for top-risk decile.

## Run
pip install -r requirements.txt
python src/generate_data.py && python src/run_experiments.py   # outputs in results/

## Paper outline
1 Intro · 2 Related work · 3 Data & ground-truth design · 4 Methods · 5 Results (RQ1-4) · 6 Fairness & ethics (consent, misuse, adverse-impact) · 7 Limitations · 8 Conclusion

## Limitations to state honestly
- Synthetic data is generated from a logistic model, so LogReg is favored by construction. Validate on real/public data.
- Counterfactual deltas are *predictive*, not causal. Confirm with an A/B or quasi-experimental design.
- Age is a true driver here, so age-group flag gaps partly reflect base rates; report equalized-odds gaps, not only parity.

## Next steps
SHAP + stability analysis, XGBoost/LightGBM, tuning w/ nested CV, DiCE counterfactuals, survival analysis (time-to-exit), real dataset replication, FastAPI + Streamlit deployment.

---
## Deployment (API + Postgres + dashboard)
```
cp .env.example .env      # set POSTGRES_PASSWORD and API_KEY
docker compose up --build -d
docker compose exec api python -m app.seed 500   # optional demo data
```
API docs: http://localhost:8000/docs (send `X-API-Key`) · Dashboard: http://localhost:8501

Local dev (SQLite): `make setup train seed` then `make api` and `make ui`. Tests: `make test`.

**Design notes**: gender is stored for fairness audits only and is not a model feature · every write is recorded in `audit_log` · `DELETE /employees/{id}` supports erasure requests · predictions are versioned by model_version · API-key auth (put behind HTTPS / SSO in production) · schema via `create_all` (add Alembic before schema changes).

---
## Advanced algorithms (v2)
All implemented with scikit-learn + NumPy (no extra installs). Optional XGBoost/LightGBM are auto-registered in `app/zoo.py` if installed (`requirements-extra.txt`).

| Area | What | Where |
|---|---|---|
| Models | LR, LR (balanced), RF, Extra Trees, Gradient Boosting, HistGB (LightGBM-style), tuned HistGB, isotonic-calibrated HistGB, MLP, Stacking | `app/zoo.py` |
| Training | best of 5 candidates by holdout AUC; stores background sample for Shapley | `app/train.py` |
| Explainability | occlusion, permutation-sampling Shapley, LIME-style surrogate | `app/shapley.py`, `app/core.py` |
| Survival | discrete-time hazard model + 12-month risk curve | `app/survival.py`, `app/train_survival.py` |
| API | `POST /employees/{id}/predict?explainer=shapley`, `GET /employees/{id}/risk-curve` | `app/main.py` |
| Scenarios | `linear` and `nonlinear` synthetic generators with oracle + survival generator | `src/generate_data.py` |

Reproduce the paper:
```
python src/paper_experiments.py                  # v1: 10-seed linear study + fairness
NEXPL=5 python src/paper_experiments_v2.py all   # v2: zoo, explanations, survival, recommendations (resumable)
python src/paper_aggregate_v2.py                 # tables + figure -> paper/tables2, paper/figures
cd paper && latexmk -pdf main.tex                # needs IEEEtran (Overleaf / TeX Live)
```
Note: `app/main.py` additions (explainer parameter, `/risk-curve`) and the Docker/DB stack were not executed in the authoring sandbox; run `make test` and `docker compose up --build` to verify.
