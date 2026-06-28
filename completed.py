import json
import time
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports
from flask import Flask, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "balanced_malabsorption_ml_dataset (1).csv"
SERIAL_PORT = "COM8"
BAUD_RATE = 115200
TOTAL_SAMPLES = 5

app = Flask(__name__)

samples = []
latest_result = {"status": "Waiting for sensor calibration"}
latest_countdown = None
serial_state = {
    "connected": False,
    "port": SERIAL_PORT,
    "available_ports": [],
    "phase": "idle",
    "calibrated": False,
    "start_enabled": False,
    "mq8_r0": None,
    "mq4_r0": None,
}
model_bundle = {}
model_ready = False  # Flag to indicate model is loaded

def normalize_columns(cols):
    return [str(c).strip().lower().replace(" ", "_") for c in cols]

def available_ports():
    return [p.device for p in serial.tools.list_ports.comports()]

def train_model():
    # Train and return model artifacts
    df = pd.read_csv(CSV_PATH)
    df.columns = normalize_columns(df.columns)

    rename_map = {
        "patientid": "patient_id",
        "ageyears": "age_years",
        "h2basal": "h2_basal",
        "h230min": "h2_30min",
        "h260min": "h2_60min",
        "h290min": "h2_90min",
        "h2120min": "h2_120min",
        "h2180min": "h2_180min",
        "ch4basal": "ch4_basal",
        "ch430min": "ch4_30min",
        "ch460min": "ch4_60min",
        "ch490min": "ch4_90min",
        "ch4120min": "ch4_120min",
        "ch4180min": "ch4_180min",
        "h2peak": "h2_peak",
        "ch4peak": "ch4_peak",
        "h2auc": "h2_auc",
        "ch4auc": "ch4_auc",
        "combinedpeak": "combined_peak",
        "combinedrise": "combined_rise",
        "ch4toh2ratio": "ch4_to_h2_ratio",
    }
    df = df.rename(columns=rename_map)

    le = LabelEncoder()
    if "gender" in df.columns:
        df["gender_encoded"] = le.fit_transform(df["gender"].astype(str))
    df = df.drop(columns=[c for c in ["patient_id", "gender"] if c in df.columns], errors="ignore")

    X = df.drop(columns=["malabsorption"])
    y = df["malabsorption"].astype(int)
    feature_cols = list(X.columns)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )

    xgb = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False
    )

    model = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb)],
        voting="soft"
    )
    model.fit(X_train, y_train)

    return {
        "model": model,
        "imputer": imputer,
        "feature_cols": feature_cols,
        "label_encoder": le,
    }


def build_features(age_years=10, gender="F"):
    # Defensive: ensure model is ready and enough samples exist
    if not model_ready or "feature_cols" not in model_bundle or "imputer" not in model_bundle:
        raise RuntimeError("Model is not ready")

    if len(samples) == 0:
        raise RuntimeError("No samples available to build features")

    h2 = [float(s["h2_ppm"]) for s in samples]
    ch4 = [float(s["ch4_ppm"]) for s in samples]

    # pad to 6 points (0,30,60,90,120,180)
    while len(h2) < 6:
        h2.append(h2[-1])
        ch4.append(ch4[-1])

    gender_encoded = 0
    # Only attempt transform if label_encoder was trained on 'gender' values
    try:
        le = model_bundle.get("label_encoder")
        if le is not None and hasattr(le, "classes_") and gender in le.classes_:
            gender_encoded = int(le.transform([gender])[0])
    except Exception:
        gender_encoded = 0

    row = {
        "age_years": float(age_years),
        "h2_basal": h2[0],
        "h2_30min": h2[1],
        "h2_60min": h2[2],
        "h2_90min": h2[3],
        "h2_120min": h2[4],
        "h2_180min": h2[5],
        "ch4_basal": ch4[0],
        "ch4_30min": ch4[1],
        "ch4_60min": ch4[2],
        "ch4_90min": ch4[3],
        "ch4_120min": ch4[4],
        "ch4_180min": ch4[5],
        "h2_peak": max(h2),
        "ch4_peak": max(ch4),
        "h2_auc": float(np.trapezoid(h2)),
        "ch4_auc": float(np.trapezoid(ch4)),
        "combined_peak": max(h2) + max(ch4),
        "combined_rise": (max(h2) - h2[0]) + (max(ch4) - ch4[0]),
        "ch4_to_h2_ratio": max(ch4) / max(max(h2), 1e-6),
        "gender_encoded": gender_encoded
    }

    # Build dataframe with feature order expected by the model
    X = pd.DataFrame([[row.get(c, 0) for c in model_bundle["feature_cols"]]], columns=model_bundle["feature_cols"])
    return model_bundle["imputer"].transform(X)


def run_prediction(age_years=10, gender="F", patient_name="Patient"):
    global latest_result
    try:
        if not model_ready:
            latest_result = {"status": "Model not ready for prediction"}
            return

        X = build_features(age_years, gender)
        prob = float(model_bundle["model"].predict_proba(X)[0, 1])
        latest_result = {
            "status": "Analysis complete",
            "patient_name": patient_name,
            "score_100": round(prob * 100, 2),
            "probability_percent": round(prob * 100, 2),
            "risk_label": "Likely Malabsorption" if prob >= 0.5 else "Low Probability",
            "sample_count": len(samples)
        }
    except Exception as e:
        latest_result = {
            "status": f"Prediction error: {str(e)}",
            "patient_name": patient_name
        }


def serial_reader():
    global latest_result, serial_state, latest_countdown
    ser = None
    while True:
        try:
            serial_state["available_ports"] = available_ports()
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
            time.sleep(2)
            serial_state["connected"] = True
            latest_result = {"status": "Connected. Waiting for ambient-air calibration."}

            while True:
                line = ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue

                if data.get("phase"):
                    serial_state["phase"] = data["phase"]
                    latest_result["status"] = data["phase"]

                if data.get("calibration") == "started":
                    serial_state["calibrated"] = False
                    serial_state["start_enabled"] = False
                    latest_result = {"status": "Calibrating sensors with ambient air..."}

                if data.get("calibration") == "done":
                    serial_state["calibrated"] = True
                    serial_state["start_enabled"] = True
                    serial_state["mq8_r0"] = data.get("mq8_r0")
                    serial_state["mq4_r0"] = data.get("mq4_r0")
                    latest_result = {"status": "Calibration complete. Start button enabled."}

                if data.get("countdown"):
                    latest_countdown = {
                        "sample_no": int(data.get("sample_no", 0)),
                        "seconds_left": int(data.get("seconds_left", 0))
                    }

                if "sample_no" in data and "h2_ppm" in data and "ch4_ppm" in data:
                    sample_no = int(data["sample_no"])
                    point = {
                        "sample_no": sample_no,
                        "h2_ppm": float(data["h2_ppm"]),
                        "ch4_ppm": float(data["ch4_ppm"])
                    }
                    samples[:] = [s for s in samples if s["sample_no"] != sample_no]
                    samples.append(point)
                    samples.sort(key=lambda x: x["sample_no"])
                    latest_result = {
                        "status": f"Received sample {len(samples)} of {TOTAL_SAMPLES}",
                        "sample_count": len(samples)
                    }

                if data.get("session_complete"):
                    latest_result = {
                        "status": "All 5 samples collected. Prediction ready.",
                        "sample_count": len(samples)
                    }

        except Exception as e:
            serial_state["connected"] = False
            serial_state["available_ports"] = available_ports()
            serial_state["start_enabled"] = False
            latest_result = {"status": f"Serial connection failed: {e}"}
            time.sleep(3)
        finally:
            try:
                if ser and ser.is_open:
                    ser.close()
            except Exception:
                pass


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/live")
def api_live():
    return jsonify({
        "samples": samples,
        "result": latest_result,
        "serial_state": serial_state,
        "countdown": latest_countdown
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    samples.clear()
    global latest_result, latest_countdown
    latest_result = {"status": "Session reset. Ready after calibration."}
    latest_countdown = None
    return jsonify({"ok": True})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(silent=True) or {}

    if not model_ready:
        return jsonify({"ok": False, "message": "Model is still loading"}), 503
    if not serial_state["calibrated"]:
        return jsonify({"ok": False, "message": "Sensors are not calibrated yet"}), 400
    if len(samples) < TOTAL_SAMPLES:
        return jsonify({"ok": False, "message": f"Need {TOTAL_SAMPLES} samples before analysis"}), 400

    try:
        run_prediction(
            payload.get("age_years", 10),
            payload.get("gender", "F"),
            payload.get("patient_name", "Patient")
        )
        return jsonify({"ok": True, "result": latest_result})
    except Exception as e:
        return jsonify({"ok": False, "message": f"Prediction failed: {str(e)}"}), 500


HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1.0">
  <title>Malabsorption Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body { font-family: Arial, sans-serif; background:#f5f7fb; margin:0; padding:20px; }
    .card { background:white; padding:18px; border-radius:16px; box-shadow:0 4px 14px rgba(0,0,0,.08); margin-bottom:16px; }
    .top { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; }
    .metric { font-size:2rem; font-weight:bold; }
    .row { display:flex; gap:12px; flex-wrap:wrap; }
    input, select, button { padding:10px 12px; border-radius:10px; border:1px solid #d8dee8; }
    button { background:#0b6bcb; color:white; border:none; cursor:pointer; }
    button:disabled { background:#b9c8db; cursor:not-allowed; }
    button.secondary { background:#eef4ff; color:#0b6bcb; }
  </style>
</head>
<body>
  <div class="top">
    <div class="card"><div>Latest Hydrogen</div><div id="h2val" class="metric">0.00 ppm</div></div>
    <div class="card"><div>Latest Methane</div><div id="ch4val" class="metric">0.00 ppm</div></div>
    <div class="card"><div>Samples Collected</div><div id="sampleCount" class="metric">0 / 5</div></div>
    <div class="card"><div>Status</div><div id="status">Waiting for calibration</div><div id="phase"></div></div>
  </div>

  <div class="card">
    <div class="row">
      <input id="patient_name" placeholder="Patient name" value="Demo Patient">
      <input id="age_years" type="number" value="10">
      <select id="gender"><option value="F">Female</option><option value="M">Male</option></select>
      <button id="analyzeBtn" onclick="analyzeNow()" disabled>Analyze</button>
      <button class="secondary" onclick="resetSession()">Reset</button>
    </div>
    <p id="calStatus">Start button stays disabled until ambient-air calibration is complete.</p>
    <p id="r0vals"></p>
  </div>

  <div class="card"><div id="chart" style="height:420px;"></div></div>

  <div class="card"><h3>Live Countdown</h3><div id="countdown" class="metric">--</div></div>

  <div class="card">
    <h3>Final Result</h3>
    <div id="score" class="metric">-- / 100</div>
    <div id="label">Collect all 5 samples first.</div>
  </div>

<script>
async function poll() {
  const r = await fetch('/api/live');
  const data = await r.json();
  const samples = data.samples || [];
  const result = data.result || {};
  const state = data.serial_state || {};
  const countdown = data.countdown || null;

  document.getElementById('status').textContent = result.status || 'Waiting';
  document.getElementById('phase').textContent = state.phase || '';
  document.getElementById('sampleCount').textContent = samples.length + ' / 5';
  document.getElementById('analyzeBtn').disabled = !(state.start_enabled && samples.length === 5);
  document.getElementById('calStatus').textContent = state.calibrated
    ? 'Calibration complete. Analyze will be enabled after 5 samples.'
    : 'Calibrating sensors with ambient air. Analyze is disabled.';
  document.getElementById('r0vals').textContent = state.calibrated
    ? `MQ8 R0: ${state.mq8_r0} | MQ4 R0: ${state.mq4_r0}`
    : '';

  if (samples.length) {
    const last = samples[samples.length - 1];
    document.getElementById('h2val').textContent = last.h2_ppm.toFixed(2) + ' ppm';
    document.getElementById('ch4val').textContent = last.ch4_ppm.toFixed(2) + ' ppm';
  }

  if (countdown) {
    document.getElementById('countdown').textContent =
      `Sample ${countdown.sample_no} in ${countdown.seconds_left} sec`;
  } else if ((state.phase || '').includes('Blow breath now')) {
    document.getElementById('countdown').textContent = 'Blow now';
  } else if ((state.phase || '').includes('Stop')) {
    document.getElementById('countdown').textContent = 'Stop';
  } else {
    document.getElementById('countdown').textContent = '--';
  }

  if (result.probability_percent !== undefined) {
    document.getElementById('score').textContent = result.probability_percent.toFixed(2) + ' / 100';
    document.getElementById('label').textContent = result.risk_label;
  }

  Plotly.newPlot('chart', [
    {x:samples.map(s=>s.sample_no), y:samples.map(s=>s.h2_ppm), mode:'lines+markers', name:'H2 ppm'},
    {x:samples.map(s=>s.sample_no), y:samples.map(s=>s.ch4_ppm), mode:'lines+markers', name:'CH4 ppm'}
  ], {
    xaxis:{title:'Sample Number', dtick:1},
    yaxis:{title:'ppm'},
    margin:{l:50,r:20,t:20,b:40}
  }, {responsive:true, displayModeBar:false});
}

async function analyzeNow() {
  const payload = {
    patient_name: document.getElementById('patient_name').value,
    age_years: document.getElementById('age_years').value,
    gender: document.getElementById('gender').value
  };
  const r = await fetch('/api/analyze', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await r.json();
  if (!data.ok) alert(data.message || 'Analysis failed');
  poll();
}

async function resetSession() {
  await fetch('/api/reset', {method:'POST'});
  document.getElementById('score').textContent = '-- / 100';
  document.getElementById('label').textContent = 'Collect all 5 samples first.';
  poll();
}

setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    # Train model in main thread before starting server and serial thread
    try:
        model_bundle.update(train_model())
        model_ready = True
        print("Model loaded successfully.")
    except Exception as e:
        model_ready = False
        print(f"Model training/loading failed: {e}")

    # Start serial reader thread
    threading.Thread(target=serial_reader, daemon=True).start()

    # Run Flask app
    app.run(debug=True, port=5000, use_reloader=False)