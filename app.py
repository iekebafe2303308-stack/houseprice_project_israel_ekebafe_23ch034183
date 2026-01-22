import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "house_price_model.pkl"

FEATURES = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "YearBuilt",
    "Neighborhood",
]

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run model/model_development.py to train and save the model."
        )
    return joblib.load(MODEL_PATH)


model = load_model()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            inputs = {
                "OverallQual": float(request.form.get("OverallQual")),
                "GrLivArea": float(request.form.get("GrLivArea")),
                "TotalBsmtSF": float(request.form.get("TotalBsmtSF")),
                "GarageCars": float(request.form.get("GarageCars")),
                "YearBuilt": float(request.form.get("YearBuilt")),
                "Neighborhood": request.form.get("Neighborhood"),
            }

            input_df = pd.DataFrame([inputs], columns=FEATURES)
            prediction = model.predict(input_df)[0]
            prediction = round(float(prediction), 2)
        except Exception as exc:
            error = str(exc)

    return render_template("index.html", prediction=prediction, error=error)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
