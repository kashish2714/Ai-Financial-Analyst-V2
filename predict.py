import numpy as np
import joblib

# Load model + features ONCE
model = joblib.load("models/model.pkl")
features = joblib.load("models/features.pkl")


def predict_next(data):
    """
    Predict next-day movement using latest available row.
    """

    latest = data.iloc[-1]

    X = np.array([
        latest[feature] for feature in features
    ]).reshape(1, -1)

    pred = model.predict(X)[0]

    # Handle probability safely (some models support predict_proba)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0][pred]
    else:
        prob = 0.0

    return int(pred), float(prob)