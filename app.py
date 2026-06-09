"""
Network Intrusion Detection System - Flask Backend API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import joblib
import os
import traceback
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────
# LOAD SAVED MODEL PIPELINE
# ─────────────────────────────────────────────────────────
# Expects: pipeline.pkl saved via save_pipeline.py
# Contains: { 'model': xgb, 'scaler': scaler, 'pca': pca,
#             'feature_indices': indices, 'feature_names': [...] }

PIPELINE_PATH = os.path.join(os.path.dirname(__file__), "pipeline.pkl")

pipeline = None
if os.path.exists(PIPELINE_PATH):
    with open(PIPELINE_PATH, "rb") as f:
        pipeline = pickle.load(f)
    print("✅ Pipeline loaded from pipeline.pkl")
else:
    print("⚠️  pipeline.pkl not found. Run save_pipeline.py first.")


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """Apply same preprocessing as training."""
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    if pipeline is None:
        raise RuntimeError("Pipeline not loaded.")

    feature_indices = pipeline["feature_indices"]
    scaler         = pipeline["scaler"]
    pca            = pipeline["pca"]

    # Select same top-30 features used in training
    X = df.iloc[:, feature_indices]

    X_scaled = scaler.transform(X)
    X_pca    = pca.transform(X_scaled)
    return X_pca


def predict_batch(X_pca):
    model = pipeline["model"]
    preds  = model.predict(X_pca)
    probas = model.predict_proba(X_pca)
    return preds, probas


# ─────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "pipeline_loaded": pipeline is not None,
        "timestamp": datetime.utcnow().isoformat()
    })


@app.route("/api/predict/csv", methods=["POST"])
def predict_csv():
    """
    Upload a CSV of network traffic.
    Returns per-row predictions + aggregate summary.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use key 'file'."}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Only .csv files are supported."}), 400

    try:
        df = pd.read_csv(file)
        raw_shape = df.shape

        # Drop Label if present (inference mode)
        true_labels = None
        if "Label" in df.columns:
            true_labels = df["Label"].tolist()
            df.drop(columns=["Label"], inplace=True)

        X_pca = preprocess(df.copy())
        preds, probas = predict_batch(X_pca)

        results = []
        for i, (pred, proba) in enumerate(zip(preds, probas)):
            results.append({
                "row": i + 1,
                "prediction": "DDoS Attack" if pred == 1 else "Benign",
                "label": int(pred),
                "confidence": round(float(max(proba)) * 100, 2),
                "attack_probability": round(float(proba[1]) * 100, 2),
                "benign_probability": round(float(proba[0]) * 100, 2),
            })

        total      = len(results)
        attacks    = sum(1 for r in results if r["label"] == 1)
        benign     = total - attacks
        avg_conf   = round(sum(r["confidence"] for r in results) / total, 2) if total else 0

        return jsonify({
            "status": "success",
            "input_shape": {"rows": raw_shape[0], "cols": raw_shape[1]},
            "processed_rows": total,
            "summary": {
                "total": total,
                "attacks": attacks,
                "benign": benign,
                "attack_rate": round(attacks / total * 100, 2) if total else 0,
                "avg_confidence": avg_conf,
            },
            "results": results[:500]   # cap to 500 rows in response
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/json", methods=["POST"])
def predict_json():
    """
    Accept a JSON body with a list of feature dicts (one per flow).
    """
    body = request.get_json(silent=True)
    if not body or "data" not in body:
        return jsonify({"error": "Send JSON: { 'data': [ {feature_dict}, ... ] }"}), 400

    try:
        df = pd.DataFrame(body["data"])
        X_pca = preprocess(df.copy())
        preds, probas = predict_batch(X_pca)

        results = []
        for i, (pred, proba) in enumerate(zip(preds, probas)):
            results.append({
                "row": i + 1,
                "prediction": "DDoS Attack" if pred == 1 else "Benign",
                "label": int(pred),
                "confidence": round(float(max(proba)) * 100, 2),
                "attack_probability": round(float(proba[1]) * 100, 2),
            })

        return jsonify({"status": "success", "results": results})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/model/info", methods=["GET"])
def model_info():
    if pipeline is None:
        return jsonify({"error": "Pipeline not loaded"}), 503

    model = pipeline["model"]
    return jsonify({
        "model_type": type(model).__name__,
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "learning_rate": model.learning_rate,
        "pca_components": pipeline["pca"].n_components_,
        "top_features_selected": len(pipeline["feature_indices"]),
        "feature_names": pipeline.get("feature_names", []),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
