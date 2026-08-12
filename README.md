# Customer Churn API

This project deploys a trained customer churn model as a Flask REST API and provides a batch scoring workflow. The API uses the same preprocessing pipeline saved during training, and the batch script sends each customer to the API and writes the resulting predictions to `scored_customers.csv`.

## Project Structure

```text
customer-churn-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.pkl
│   ├── transformer.pkl
│   └── utils.py
├── test_data/
│   ├── sample_input.json
│   └── all_customers.csv
├── batch.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup and Run

```bash
cd customer-churn-api
pip install -r requirements.txt
python -m app.main
```

The API listens on `http://localhost:8000`.

## Test Real-Time Prediction

```bash
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  --data @test_data/sample_input.json
```

Expected response format:

```json
{
  "churn_probability": 0.83,
  "churn_prediction": "Yes"
}
```

## Batch Scoring

Run the batch pipeline while the Flask server is running:

```bash
python batch.py --input test_data/all_customers.csv
```

The script makes one POST request per customer, creates `scored_customers.csv`, and records monitoring information in `logs/batch_log.txt`.

## Maintenance Plan

### Retraining
Retrain the model every three months as a scheduled baseline, and sooner if monitoring shows meaningful changes in customer behavior or prediction quality. Retraining should use the newest labeled churn data, repeat the approved preprocessing pipeline, evaluate the updated model against the current production model, and only promote it after validation.

### Drift Detection
Monitor the incoming feature distributions, missing-value rates, prediction probability distribution, and batch failure rate. Compare current distributions with the training baseline using simple summary statistics or drift tests. Investigate large shifts in tenure, charges, contract mix, or categorical frequencies before they affect business performance.

### Versioning
Version the model and transformer together because the model depends on the preprocessing schema. Use Git tags or release versions such as `v1.0.0`, `v1.1.0`, and `v2.0.0`. Document training data, feature changes, model parameters, evaluation results, and API changes in the README or release notes before deployment.
