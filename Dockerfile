# Packages the forecasting + ordering API so it runs the same on any machine (closes the Dev-Prod gap)
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn pydantic pandas numpy
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY reports/*.json reports/
COPY data/processed/m5_subset.csv data/processed/forecasts_validation.csv data/processed/batch_scores.csv data/processed/
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
