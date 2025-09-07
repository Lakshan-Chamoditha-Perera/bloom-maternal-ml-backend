from flask import Flask, request, jsonify
from pathlib import Path
import pandas as pd
from flask_cors import CORS
import joblib
import os
import uuid
from datetime import datetime

# -----------------------
# Simple print-logger
# -----------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LEVELS = {"DEBUG": 10, "INFO": 20, "ERROR": 40}

def _now():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _lvl_ok(lvl: str) -> bool:
    return LEVELS.get(lvl, 20) >= LEVELS.get(LOG_LEVEL, 20)

def log(lvl: str, msg: str, rid: str = None):
    if _lvl_ok(lvl):
        rid_part = f" [rid={rid}]" if rid else ""
        print(f"[{_now()}] [{lvl}]{rid_part} {msg}", flush=True)

# -----------------------
# Paths
# -----------------------
ARTIFACTS = Path("./artifacts")
MODEL_PATH = ARTIFACTS / "risk_model.pkl"
SCALER_PATH = ARTIFACTS / "scaler.pkl"
RISK_LABELENCODER_PATH = ARTIFACTS / "risk_labelencoder.pkl"
FEATURES_PATH = ARTIFACTS / "features.pkl"

# -----------------------
# Load artifacts
# -----------------------
try:
    log("INFO", f"Loading artifacts from: {ARTIFACTS.resolve()}")
    model = joblib.load(MODEL_PATH)
    log("DEBUG", f"Model loaded: {MODEL_PATH}")
    scaler = joblib.load(SCALER_PATH)
    log("DEBUG", f"Scaler loaded: {SCALER_PATH}")
    y_le = joblib.load(RISK_LABELENCODER_PATH)
    log("DEBUG", f"LabelEncoder loaded. Classes: {list(getattr(y_le, 'classes_', []))}")
    feature_cols = joblib.load(FEATURES_PATH)
    log("DEBUG", f"Feature columns loaded: {feature_cols}")
    print("Artifacts loaded successfully.", flush=True)
except Exception as e:
    log("ERROR", f"Failed to load artifacts: {e}")
    raise

# -----------------------
# Flask app
# -----------------------
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}},
     supports_credentials=False,
     allow_headers=["Content-Type", "Authorization"],
     methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])

# ---------- helpers ----------
def make_response(data=None, code=200, message="OK"):
    """Uniform API response wrapper."""
    return jsonify({"data": data if data is not None else {}, "code": code, "message": message}), code

def bad_request(message="Bad Request", data=None):

    return make_response(data=data, code=400, message=message)

def server_error(message="Internal Server Error", data=None):
    return make_response(data=data, code=500, message=message)

def _new_request_id():
    return uuid.uuid4().hex[:8]

def _safe_truncate(s: str, n: int = 800):
    try:
        ss = str(s)
        return (ss[:n] + "…") if len(ss) > n else ss
    except Exception:
        return "<unprintable>"

# -----------------------
# Root
# -----------------------
@app.route("/")
def home():
    rid = _new_request_id()
    log("INFO", "Health check received.", rid)
    return make_response(
        data={"service": "Maternal Risk Prediction API (Flask)", "artifacts": {
            "model": str(MODEL_PATH), "scaler": str(SCALER_PATH),
            "labelencoder": str(RISK_LABELENCODER_PATH), "features": str(FEATURES_PATH)
        }},
        code=200,
        message="Service is healthy"
    )

# -----------------------
# Prediction endpoint
# -----------------------
@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON:
    {
      "age": 30,
      "height_cm": 160,
      "weight_kg": 70,
      "bp_str": "150/95",
      "sugar_mg_dL": 140
    }
    """
    rid = _new_request_id()
    try:
        log("INFO", "Incoming /predict request", rid)

        if not request.is_json:
            log("ERROR", "Non-JSON request received", rid)
            return bad_request("Content-Type must be application/json")

        payload = request.get_json(silent=True) or {}
        log("DEBUG", f"Raw payload: {_safe_truncate(payload)}", rid)

        required = ["age", "height_cm", "weight_kg", "bp_str", "sugar_mg_dL"]
        missing = [k for k in required if k not in payload]
        if missing:
            msg = f"Missing required fields: {', '.join(missing)}"
            log("ERROR", msg, rid)
            return bad_request(msg)

        # Parse and type-cast
        try:
            age = int(payload["age"])
            height_cm = float(payload["height_cm"])
            weight_kg = float(payload["weight_kg"])
            bp_str = str(payload["bp_str"])
            sugar = float(payload["sugar_mg_dL"])
            log("DEBUG", f"Parsed types -> age:int={age}, height:float={height_cm}, "
                         f"weight:float={weight_kg}, sugar:float={sugar}, bp_str='{bp_str}'", rid)
        except (TypeError, ValueError) as e:
            log("ERROR", f"Type casting error: {e}", rid)
            return bad_request("Invalid types: expected {age:int, height_cm:float, weight_kg:float, bp_str:'SYS/DIA', sugar_mg_dL:float}")

        # Parse BP
        try:
            systolic, diastolic = map(float, bp_str.split("/"))
            log("DEBUG", f"BP parsed -> systolic={systolic}, diastolic={diastolic}", rid)
        except Exception:
            log("ERROR", f"BP parse failed for '{bp_str}'", rid)
            return bad_request("bp_str must be like '120/80'")

        # Sanity checks
        checks = {
            "age_ok": (12 <= age <= 60),
            "height_ok": (100 < height_cm < 220),
            "weight_ok": (30 < weight_kg < 200),
            "sugar_ok": (40 < sugar < 500),
        }
        log("DEBUG", f"Sanity checks: {checks}", rid)
        if not checks["age_ok"]:
            return bad_request("age out of expected range (12–60)")
        if not checks["height_ok"]:
            return bad_request("height_cm out of expected range (100–220)")
        if not checks["weight_ok"]:
            return bad_request("weight_kg out of expected range (30–200)")
        if not checks["sugar_ok"]:
            return bad_request("sugar_mg_dL out of expected range (40–500)")

        # BMI + rule score
        bmi = weight_kg / ((height_cm / 100.0) ** 2)
        score, flags = 0, []
        if systolic >= 140 or diastolic >= 90:
            score += 1; flags.append("Hypertension≥140/90")
        if sugar >= 126:
            score += 1; flags.append("Hyperglycemia≥126")
        if bmi >= 30:
            score += 1; flags.append("Obesity BMI≥30")
        log("DEBUG", f"Derived features -> BMI={bmi:.4f}, RuleRiskScore={score}, Flags={flags}", rid)

        # Hard override
        if (systolic >= 160 or diastolic >= 110) or (sugar >= 200):
            log("INFO", "Critical override path triggered", rid)
            data = {
                "predicted_label": "High",
                "predicted_proba": {c: (1.0 if c == "High" else 0.0) for c in y_le.classes_},
                "override_applied": True,
                "flags": flags + ["Critical override"],
                "feature_vector": {
                    "Age": age, "Height_cm": height_cm, "Weight_kg": weight_kg,
                    "Sugar_mg_dL": sugar, "Systolic": systolic, "Diastolic": diastolic,
                    "BMI": bmi, "RuleRiskScore": score
                }
            }
            log("DEBUG", f"Override response: {_safe_truncate(data)}", rid)
            return make_response(data=data, code=200, message="Predicted with critical override")

        # Build feature row (must match training feature order)
        row = pd.DataFrame([{
            "Age": age,
            "Height_cm": height_cm,
            "Weight_kg": weight_kg,
            "Sugar_mg_dL": sugar,
            "Systolic": systolic,
            "Diastolic": diastolic,
            "BMI": bmi,
            "RuleRiskScore": score
        }])[feature_cols]
        log("DEBUG", f"Feature row (ordered): {_safe_truncate(row.to_dict(orient='records'))}", rid)

        # Scale + predict
        row_sc = scaler.transform(row)
        log("DEBUG", f"Scaled features shape={getattr(row_sc, 'shape', None)}", rid)
        idx = model.predict(row_sc)[0]
        proba = model.predict_proba(row_sc)[0]
        label = y_le.inverse_transform([idx])[0]
        proba_dict = {y_le.classes_[i]: float(round(p, 4)) for i, p in enumerate(proba)}

        log("INFO", f"Prediction -> label={label}, proba={proba_dict}", rid)

        data = {
            "predicted_label": label,
            "predicted_proba": proba_dict,
            "override_applied": False,
            "flags": flags,
            "feature_vector": row.iloc[0].to_dict()
        }
        log("DEBUG", f"Response payload: {_safe_truncate(data)}", rid)
        return make_response(data=data, code=200, message="Predicted successfully")

    except Exception as e:
        # Full error surface to logs; user gets safe message.
        log("ERROR", f"Unhandled exception: {e}", rid)
        return server_error("An unexpected error occurred. See server logs for details.")

# -----------------------
# Run
# -----------------------
if __name__ == "__main__":
    # Use debug=False in production
    port = int(os.getenv("PORT", "5000"))
    log("INFO", f"Starting server on 0.0.0.0:{port} (debug=True). LOG_LEVEL={LOG_LEVEL}")
    app.run(host="0.0.0.0", port=port, debug=True)
