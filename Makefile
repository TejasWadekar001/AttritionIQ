setup:   ; pip install -r requirements-dev.txt
train:   ; python src/generate_data.py && python -m app.train
seed:    ; python -m app.seed 500
api:     ; uvicorn app.main:app --reload
ui:      ; streamlit run dashboard/streamlit_app.py
test:    ; pytest -q
up:      ; docker compose up --build -d
