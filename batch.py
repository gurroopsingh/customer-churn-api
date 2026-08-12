import argparse
import logging
from pathlib import Path

import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000/predict"

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "batch_log.txt",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

def score_file(input_path: str) -> None:
    df = pd.read_csv(input_path)
    scored = []
    failures = 0
    probabilities = []

    for _, row in df.iterrows():
        customer = row.drop(labels=["customerID", "Churn", "Unnamed: 0"], errors="ignore").to_dict()

        try:
            response = requests.post(API_URL, json={"customer": customer}, timeout=10)

            if response.status_code != 200:
                failures += 1
                logger.error("Request failed for customer %s: HTTP %s",
                             row.get("customerID", "unknown"), response.status_code)
                scored.append({
                    "customerID": row.get("customerID"),
                    "churn_probability": None,
                    "churn_prediction": None
                })
                continue

            result = response.json()
            probability = result["churn_probability"]
            probabilities.append(probability)
            scored.append({
                "customerID": row.get("customerID"),
                "churn_probability": probability,
                "churn_prediction": result["churn_prediction"]
            })

        except Exception as exc:
            failures += 1
            logger.exception("Prediction exception for customer %s: %s",
                             row.get("customerID", "unknown"), exc)
            scored.append({
                "customerID": row.get("customerID"),
                "churn_probability": None,
                "churn_prediction": None
            })

    output_path = ROOT / "scored_customers.csv"
    pd.DataFrame(scored).to_csv(output_path, index=False)

    avg_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
    logger.info("Total requests: %d", len(df))
    logger.info("Failed predictions: %d", failures)
    logger.info("Average churn probability: %.4f", avg_probability)

    print(f"Scored customers: {len(df)}")
    print(f"Failures: {failures}")
    print(f"Average churn probability: {avg_probability:.4f}")
    print(f"Output: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch score customers through the churn API.")
    parser.add_argument("--input", required=True, help="Input CSV path")
    args = parser.parse_args()
    score_file(args.input)
