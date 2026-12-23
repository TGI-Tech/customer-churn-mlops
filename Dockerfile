# Stage 1: train the model from the CSV file.
FROM python:3.12-slim AS train
WORKDIR /work
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY churn/ churn/
COPY data/ data/
RUN python -m churn.train

# Stage 2: only the API and the trained model.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churn/__init__.py churn/api.py churn/
COPY --from=train /work/model model/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
