from pathlib import Path
import pickle
from flask import Flask, jsonify, request

from .utils import customer_to_dataframe

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "model.pkl", "rb") as f:
    model = pickle.load(f)

with open(BASE_DIR / "transformer.pkl", "rb") as f:
    transformer = pickle.load(f)

app = Flask(__name__)

@app.get("/")
def health():
    return jsonify({"status": "ok", "service": "customer-churn-api"})

@app.post("/predict")
def predict():
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "customer" not in payload:
            return jsonify({"error": "Request body must contain a 'customer' object"}), 400

        df = customer_to_dataframe(payload["customer"])
        transformed = transformer.transform(df)

        probability = float(model.predict_proba(transformed)[0, 1])
        prediction = "Yes" if probability >= 0.5 else "No"

        return jsonify({
            "churn_probability": round(probability, 4),
            "churn_prediction": prediction
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": "Prediction failed", "details": str(exc)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
