FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# Bake a model into the image (replace with your own trained model/volume in production)
RUN python src/generate_data.py && python -m app.train && python -m app.train_survival
RUN useradd -m appuser && chown -R appuser /srv
USER appuser
EXPOSE 8000 8501
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
