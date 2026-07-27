from flask import Flask, jsonify, render_template, request
import joblib, json
import numpy as np
import pandas as pd
import time as pytime

app = Flask(__name__)

bundle            = joblib.load("model.pkl")
model             = bundle["model"]
scaler            = bundle["scaler"]
features          = bundle["features"]
model_name        = bundle["model_name"]
optimal_threshold = bundle["optimal_threshold"]

with open("network_data.json") as f:
    NET = json.load(f)

# 10 patient profiles
PATIENT_META = {
    1:  {"label":"P-001","profile":"Baseline",          "color":"#00d4ff","onset":360},
    2:  {"label":"P-002","profile":"Aggressive Early",  "color":"#ff2d55","onset":280},
    3:  {"label":"P-003","profile":"Elderly Delayed",   "color":"#ffb300","onset":430},
    4:  {"label":"P-004","profile":"Young Rapid",       "color":"#00e676","onset":240},
    5:  {"label":"P-005","profile":"Immuno-compromised","color":"#d500f9","onset":500},
    6:  {"label":"P-006","profile":"Post-surgical",     "color":"#ff6d00","onset":320},
    7:  {"label":"P-007","profile":"Diabetic",          "color":"#76ff03","onset":380},
    8:  {"label":"P-008","profile":"Trauma Patient",    "color":"#ff4081","onset":260},
    9:  {"label":"P-009","profile":"Renal Failure",     "color":"#40c4ff","onset":450},
    10: {"label":"P-010","profile":"Pneumonia Co-inf",  "color":"#ffd740","onset":340},
}

FILES = {
    1:  "mrsa_timeseries_10min_2Hz.csv",
    **{i: f"mrsa_timeseries_patient{i}.csv" for i in range(2, 11)}
}

def get_probas(df_rows):
    X_df = df_rows[features]
    if model_name == "Logistic Regression":
        return model.predict_proba(scaler.transform(X_df))[:, 1]
    return model.predict_proba(X_df.values)[:, 1]

print("Loading & pre-computing ML probabilities for 10 patients...")
t0 = pytime.time()
PATIENTS = {}
for pid, fpath in FILES.items():
    df_p = pd.read_csv(fpath)
    df_p["ML_Probability"] = get_probas(df_p)
    PATIENTS[pid] = df_p
    print(f"  P{pid:02d} loaded — peak_prob={df_p['ML_Probability'].max():.3f}")
print(f"All 10 loaded in {pytime.time()-t0:.2f}s  |  threshold={optimal_threshold:.4f}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stream")
def stream_data():
    idx    = int(request.args.get("idx", 0))
    pid    = int(request.args.get("patient", 1))
    window = 400
    df_p   = PATIENTS.get(pid, PATIENTS[1])
    total  = len(df_p)
    start  = max(0, min(idx, total - window))
    end    = start + window
    slice_ = df_p.iloc[start:end]
    row_i  = end - 1
    return jsonify({
        "time":           slice_["Time_sec"].tolist(),
        "risk_score":     slice_["MRSA_Risk_Score"].tolist(),
        "ml_probability": slice_["ML_Probability"].tolist(),
        "total":          total,
        "meta":           PATIENT_META[pid],
        "vitals": {
            "Temperature":      round(float(df_p["Temperature"].iloc[row_i]),      2),
            "Heart_Rate":       round(float(df_p["Heart_Rate"].iloc[row_i]),       1),
            "SpO2":             round(float(df_p["SpO2"].iloc[row_i]),             1),
            "Respiratory_Rate": round(float(df_p["Respiratory_Rate"].iloc[row_i]), 1),
            "WBC_Count":        round(float(df_p["WBC_Count"].iloc[row_i]),        0),
            "CRP_Level":        round(float(df_p["CRP_Level"].iloc[row_i]),        1),
        }
    })


@app.route("/api/all_patients_status")
def all_patients_status():
    """Latest risk score + ML probability for all 10 patients — for the overview grid."""
    idx = int(request.args.get("idx", 0))
    result = []
    for pid, df_p in PATIENTS.items():
        row_i = min(idx, len(df_p)-1)
        risk  = float(df_p["MRSA_Risk_Score"].iloc[row_i])
        prob  = float(df_p["ML_Probability"].iloc[row_i])
        result.append({
            "pid":     pid,
            "meta":    PATIENT_META[pid],
            "risk":    round(risk, 3),
            "prob":    round(prob, 4),
            "status":  "HIGH" if prob >= optimal_threshold else ("RISING" if risk > 0.8 else "STABLE"),
        })
    return jsonify({"patients": result, "threshold": round(optimal_threshold, 4)})


@app.route("/api/complexity")
def complexity():
    """Time complexity data — processing time per patient count for the analysis chart."""
    import time as t
    results = []
    pids = list(PATIENTS.keys())
    for n in range(1, 11):
        subset = {pid: PATIENTS[pid] for pid in pids[:n]}
        t_start = t.perf_counter()
        for df_p in subset.values():
            _ = get_probas(df_p.iloc[:200])   # simulate processing a window
        elapsed = (t.perf_counter() - t_start) * 1000  # ms
        results.append({"n_patients": n, "processing_ms": round(elapsed, 3)})
    return jsonify(results)


@app.route("/api/patients")
def patients():
    p = NET["patients"]; step = 5
    return jsonify({"time":p["time"][::step],"p1":p["p1"][::step],
                    "p2":p["p2"][::step],"p3":p["p3"][::step]})


@app.route("/api/qos")
def qos():
    return jsonify({"basic": NET["qos"], "scheduling": NET["scheduling"]})


@app.route("/api/ml")
def ml_info():
    return jsonify(NET["ml"])


@app.route("/api/network_raw")
def network_raw():
    step = 3
    return jsonify({
        "true_time":  NET["true_time"][::step],
        "true_risk":  NET["true_risk"][::step],
        "recv_time":  NET["received_time"][::step],
        "recv_risk":  NET["received_risk"][::step],
        "threshold":  1.5,
        "true_alert": NET["true_alert_time"],
        "recv_alert": NET["received_alert_time"],
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data   = request.json
    row_df = pd.DataFrame([[data.get(f, 0) for f in features]], columns=features)
    if model_name == "Logistic Regression":
        proba = float(model.predict_proba(scaler.transform(row_df))[0][1])
    else:
        proba = float(model.predict_proba(row_df.values)[0][1])
    return jsonify({
        "prediction":        int(proba >= optimal_threshold),
        "probability":       round(proba, 4),
        "risk_level":        "HIGH" if proba >= optimal_threshold else "STABLE",
        "optimal_threshold": round(optimal_threshold, 4),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)