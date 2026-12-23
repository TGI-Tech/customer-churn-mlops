# Customer Churn: from CSV to Monitored API

[![pipeline](https://github.com/TGI-Tech/customer-churn-mlops/actions/workflows/pipeline.yml/badge.svg)](https://github.com/TGI-Tech/customer-churn-mlops/actions/workflows/pipeline.yml)

Predicts which customers are likely to leave, so a company can contact them in time. The project covers the full path: data, training, API, Kubernetes and monitoring.

```mermaid
flowchart LR
    A[Customer CSV] --> B[Python<br/>data checks]
    B --> C[Model training]
    C --> D[MLflow<br/>results history]
    C --> E[FastAPI<br/>in Docker]
    E --> F[Kubernetes<br/>2 copies]
    F --> G[Prometheus<br/>and Grafana]
```

## Results

| What | Result |
|---|---|
| Customers in the file | 7,043 |
| Model quality on 1,409 unseen customers | AUC 0.84 (0.5 is guessing, 1.0 is perfect) |
| Customers who left that the model finds | 70% |
| Warnings that are correct | 55% |
| One of two copies lost | 0 of 433 calls failed |
| All copies lost | Working again after 8.8 seconds |

Measured in December 2026 on one laptop with a local Kubernetes cluster. Your times will differ.

![Grafana dashboard during a 75-second test](docs/dashboard.png)

## Run it

You need [Docker](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/TGI-Tech/customer-churn-mlops.git
cd customer-churn-mlops
docker compose up --build
```

| Address | What it is |
|---|---|
| http://localhost:8000/docs | Try the API |
| http://localhost:3000/d/churn-api | Grafana dashboard |
| http://localhost:9090/alerts | Prometheus alerts |

Ask for a prediction:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @docs/example.json
```

Answer: `{"probability":0.853,"at_risk":true}`

## Train the model yourself

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m churn.train
pytest
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Training compares logistic regression with a random forest, records both in MLflow and keeps the better one. A model with an AUC below 0.80 is refused.

## Deploy to Kubernetes

With a local [kind](https://kind.sigs.k8s.io/) cluster:

```bash
docker build -t customer-churn:local .
kind create cluster
kind load docker-image customer-churn:local
kubectl --context kind-kind apply -f k8s/
python scripts/recovery_test.py --context kind-kind --rto 60
```

The last command deletes the running copies on purpose, measures the outage and fails if recovery takes longer than the objective (RTO).

## Automatic pipeline

On every change, [GitHub Actions](.github/workflows/pipeline.yml):

1. trains the model and refuses it if the quality is too low
2. runs the tests
3. builds the image and deploys it to a temporary Kubernetes cluster
4. asks for a prediction
5. deletes the running copies and checks that the service recovers within 60 seconds

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `No such file: model/model.joblib` | Train the model first: `python -m churn.train` |
| Answer `422` | A field is missing or has a value the API does not accept. See `/docs`. |
| Pod shows `ErrImagePull` | Load the image into the cluster with `kind load` |
| Dashboard is empty | Send some predictions, then wait a minute |

## Limits

- The data is a sample from IBM about a fictional company. A real company must train on its own customers.
- The API has no login. Add one before using it outside your computer.
- Gender and age group are not used, but other columns can still cause unfair results. Check this before real use.

## Use it in a company

See [Adding AI to a company](docs/ai-in-a-company.md).

## Data

[Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) by IBM, Apache License 2.0. File renamed, content unchanged.

## Author

Guy Roger Tchoffo · [Portfolio](https://tgi-tech.github.io/guytchoffo.github.io/v2/)
