"""Flask inference app. Load only model artifacts produced by trusted training."""

from pathlib import Path

from flask import Flask, jsonify, request
import joblib
import pandas as pd
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from common import FEATURES, PROJECT_DIR, prepare_features, validate_session

DEFAULT_MODEL_PATH = PROJECT_DIR / "artifacts" / "model.joblib"


def create_app(model_path=DEFAULT_MODEL_PATH):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    model_path = Path(model_path)
    artifact = joblib.load(model_path) if model_path.is_file() else None
    if artifact is not None:
        if artifact.get("features") != FEATURES or not 0 <= artifact.get("threshold", -1) <= 1:
            raise ValueError("Model artifact has an incompatible feature schema or threshold.")
        if not hasattr(artifact.get("pipeline"), "predict_proba"):
            raise ValueError("Model artifact does not contain a probability classifier.")
    app.config["MODEL_READY"] = artifact is not None

    @app.get("/health")
    def health():
        if artifact is None:
            return jsonify(status="not_ready", error="Model missing. Run python train.py first."), 503
        return jsonify(status="ok", model=artifact["model_name"])

    @app.post("/predict")
    def predict():
        if artifact is None:
            return jsonify(error="Model unavailable. Run python train.py first."), 503
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json."), 415
        try:
            payload = request.get_json()
        except BadRequest:
            return jsonify(error="Body must contain valid JSON."), 400
        try:
            session = validate_session(payload)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        frame = prepare_features(pd.DataFrame([session]))
        try:
            probability = float(artifact["pipeline"].predict_proba(frame)[0, 1])
        except (ValueError, OverflowError):
            return jsonify(error="Input values exceed the model's supported numeric range."), 400
        threshold = float(artifact["threshold"])
        return jsonify(purchase_probability=probability, purchase_prediction=probability >= threshold,
                       threshold=threshold, model=artifact["model_name"])

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(error):
        return jsonify(error="Request body exceeds 16 KiB."), 413

    return app
