import numpy as np
import pandas as pd
import joblib
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, f1_score, precision_recall_curve

np.random.seed(42)

# ----------------------------
# Simulation Parameters
# ----------------------------
duration_minutes = 10
sampling_rate    = 2          # 2 Hz
total_seconds    = duration_minutes * 60
total_points     = total_seconds * sampling_rate
time             = np.linspace(0, total_seconds, total_points)

def logistic(x, midpoint, steepness):
    return 1 / (1 + np.exp(-steepness * (x - midpoint)))

# ----------------------------
# Realistic Infection Curve
# Slow sigmoid onset PLUS:
#   - physiological noise (breathing, movement artefact)
#   - early pre-infection micro-spikes (immune response starting)
#   - occasional transient dips (patient coughs, position change)
# ----------------------------
# Base logistic onset — infection tips at ~360s
base_curve = logistic(time, midpoint=360, steepness=0.025)

# Early warning oscillations: small waves before infection peaks
# (represents early immune activation, fever spikes, tachycardia bursts)
early_waves = (
    0.08 * np.sin(2 * np.pi * time / 80)   * logistic(time, 200, 0.01)   # slow wave early
  + 0.06 * np.sin(2 * np.pi * time / 35)   * logistic(time, 280, 0.015)  # faster oscillation pre-onset
  + 0.04 * np.sin(2 * np.pi * time / 18)   * (1 - base_curve)            # high-freq noise only in stable phase
)

# Transient spikes — brief false-alarm events (patient moved, coughing fit)
spike_times  = [60, 140, 220, 310]
spike_heights= [0.12, 0.09, 0.15, 0.18]
transients   = np.zeros(total_points)
for t_s, h in zip(spike_times, spike_heights):
    idx = int(t_s * sampling_rate)
    width = 12
    for j in range(max(0, idx-width), min(total_points, idx+width)):
        transients[j] += h * np.exp(-0.5*((j-idx)/6)**2)

# Combine: base infection + early waves + transients + random noise
infection_curve = np.clip(
    base_curve + early_waves + transients + np.random.normal(0, 0.015, total_points),
    0, 1
)

# Risk score 0–2
mrsa_risk_score = 2 * infection_curve

# ----------------------------
# Vital Signs — each has its own realistic noise profile
# ----------------------------
# Temperature: slow thermal inertia, small oscillations
temp_noise  = (np.cumsum(np.random.normal(0, 0.008, total_points))   # random walk (realistic drift)
               * np.exp(-time / 400))                                  # dampen over time
temperature = (37.0
               + 2.8  * base_curve
               + 0.3  * early_waves
               + 0.15 * transients
               + np.random.normal(0, 0.06, total_points)
               + temp_noise)

# Heart rate: faster oscillation (breathing sinus arrhythmia)
hr_sinus    = 1.5 * np.sin(2 * np.pi * time / 4.5)   # ~13/min breathing cycle
heart_rate  = (74
               + 55   * base_curve
               + 6    * early_waves
               + 4    * transients
               + hr_sinus
               + np.random.normal(0, 2.5, total_points))

# SpO2: relatively stable until infection severe, more noise
spo2_noise  = np.random.normal(0, 0.35, total_points)
spo2        = np.clip(
    98.0 - 5.5 * base_curve - 0.5 * transients + spo2_noise,
    85, 100
)

# Respiratory rate: moderate variability
resp_rate   = (14
               + 11   * base_curve
               + 1.2  * early_waves
               + 0.8  * transients
               + np.random.normal(0, 0.6, total_points))

# WBC: rises faster than temp, with lag
wbc_lag     = logistic(time, midpoint=340, steepness=0.028)
wbc         = (7200
               + 11000 * wbc_lag
               + 300   * transients
               + np.random.normal(0, 220, total_points))

# CRP: slowest responder, peaks after fever
crp_lag     = logistic(time, midpoint=390, steepness=0.022)
crp         = (6
               + 160  * crp_lag
               + 5    * transients
               + np.random.normal(0, 6, total_points))

# Binary symptoms
red_wound = (infection_curve > 0.4).astype(int)
pus       = (infection_curve > 0.6).astype(int)
abscess   = (infection_curve > 0.75).astype(int)

# ----------------------------
# Save Patient 1
# ----------------------------
df = pd.DataFrame({
    "Time_sec": time, "Temperature": temperature, "Heart_Rate": heart_rate,
    "SpO2": spo2, "Respiratory_Rate": resp_rate, "WBC_Count": wbc,
    "CRP_Level": crp, "Red_Wound": red_wound, "Pus_Formation": pus,
    "Skin_Abscess": abscess, "MRSA_Risk_Score": mrsa_risk_score
})
df.to_csv("mrsa_timeseries_10min_2Hz.csv", index=False)
print("Patient 1 dataset saved.")
print(f"  Risk score range: {mrsa_risk_score.min():.3f} → {mrsa_risk_score.max():.3f}")
print(f"  Early peaks (transients visible): {(mrsa_risk_score[:700] > 0.3).sum()} points above 0.3 in first 350s")

# ----------------------------
# Patient 2 — Aggressive, earlier onset, more volatile
# ----------------------------
np.random.seed(7)
base2   = logistic(time, midpoint=280, steepness=0.032)
waves2  = (
    0.12 * np.sin(2 * np.pi * time / 55)  * logistic(time, 150, 0.012)
  + 0.08 * np.sin(2 * np.pi * time / 25)  * logistic(time, 220, 0.018)
  + 0.05 * np.sin(2 * np.pi * time / 12)  * (1 - base2)
)
spikes2     = np.zeros(total_points)
for t_s, h in zip([45, 110, 185, 250], [0.14, 0.11, 0.18, 0.22]):
    idx = int(t_s * sampling_rate)
    for j in range(max(0, idx-12), min(total_points, idx+12)):
        spikes2[j] += h * np.exp(-0.5*((j-idx)/5)**2)
curve2 = np.clip(base2 + waves2 + spikes2 + np.random.normal(0, 0.018, total_points), 0, 1)

df2 = pd.DataFrame({
    "Time_sec": time,
    "Temperature":      37.0 + 3.2*base2 + 0.4*waves2 + 0.2*spikes2 + np.random.normal(0,0.07,total_points),
    "Heart_Rate":       80   + 62*base2  + 8*waves2   + 5*spikes2   + np.random.normal(0,3,total_points),
    "SpO2":   np.clip(97.5 - 6.5*base2 - 0.6*spikes2 + np.random.normal(0,0.4,total_points), 85, 100),
    "Respiratory_Rate": 15   + 13*base2  + 1.5*waves2 + np.random.normal(0,0.7,total_points),
    "WBC_Count":        8000 + 13000*logistic(time,260,0.035) + 350*spikes2 + np.random.normal(0,250,total_points),
    "CRP_Level":        8    + 185*logistic(time,310,0.028)   + 6*spikes2   + np.random.normal(0,7,total_points),
    "Red_Wound":   (curve2 > 0.4).astype(int),
    "Pus_Formation":(curve2 > 0.6).astype(int),
    "Skin_Abscess": (curve2 > 0.75).astype(int),
    "MRSA_Risk_Score": 2*curve2,
})
df2.to_csv("mrsa_timeseries_patient2.csv", index=False)
print("Patient 2 (Aggressive) saved.")

# ----------------------------
# Patient 3 — Elderly, delayed onset, blunted but sustained
# ----------------------------
np.random.seed(13)
base3   = logistic(time, midpoint=430, steepness=0.020)
waves3  = (
    0.07 * np.sin(2 * np.pi * time / 100) * logistic(time, 250, 0.008)
  + 0.05 * np.sin(2 * np.pi * time / 45)  * logistic(time, 330, 0.012)
  + 0.03 * np.sin(2 * np.pi * time / 20)  * (1 - base3)
)
spikes3     = np.zeros(total_points)
for t_s, h in zip([80, 170, 270, 370], [0.10, 0.08, 0.13, 0.16]):
    idx = int(t_s * sampling_rate)
    for j in range(max(0, idx-14), min(total_points, idx+14)):
        spikes3[j] += h * np.exp(-0.5*((j-idx)/7)**2)
curve3 = np.clip(base3 + waves3 + spikes3 + np.random.normal(0, 0.012, total_points), 0, 1)

df3 = pd.DataFrame({
    "Time_sec": time,
    "Temperature":      37.3 + 2.2*base3 + 0.25*waves3 + 0.15*spikes3 + np.random.normal(0,0.06,total_points),
    "Heart_Rate":       72   + 42*base3  + 4*waves3    + 3*spikes3    + np.random.normal(0,2,total_points),
    "SpO2":   np.clip(96.0 - 7.5*base3 - 0.5*spikes3 + np.random.normal(0,0.45,total_points), 82, 100),
    "Respiratory_Rate": 16   + 13*base3  + 1.2*waves3  + np.random.normal(0,0.65,total_points),
    "WBC_Count":        9500 + 9000*logistic(time,415,0.022) + 280*spikes3 + np.random.normal(0,200,total_points),
    "CRP_Level":        15   + 195*logistic(time,460,0.018)  + 5*spikes3   + np.random.normal(0,7,total_points),
    "Red_Wound":   (curve3 > 0.4).astype(int),
    "Pus_Formation":(curve3 > 0.6).astype(int),
    "Skin_Abscess": (curve3 > 0.75).astype(int),
    "MRSA_Risk_Score": 2*curve3,
})
df3.to_csv("mrsa_timeseries_patient3.csv", index=False)
print("Patient 3 (Elderly) saved.")

# ----------------------------
# ML — No data leakage
# ----------------------------
df["High_Risk"] = (df["MRSA_Risk_Score"] > 1.2).astype(int)
features = ["Temperature","Heart_Rate","SpO2","Respiratory_Rate","WBC_Count","CRP_Level"]
X, y = df[features], df["High_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, m in models.items():
    if name == "Logistic Regression":
        m.fit(X_train_sc, y_train)
        preds  = m.predict(X_test_sc)
        probas = m.predict_proba(X_test_sc)[:, 1]
    else:
        m.fit(X_train, y_train)
        preds  = m.predict(X_test)
        probas = m.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probas)
    cv  = cross_val_score(m,
              X_train_sc if name=="Logistic Regression" else X_train,
              y_train, cv=5, scoring="roc_auc").mean()
    results[name] = {"model":m,"preds":preds,"probas":probas,"auc":auc,"cv_auc":cv}
    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds))
    print(f"ROC-AUC: {auc:.4f}  CV-AUC: {cv:.4f}")

best_name  = max(results, key=lambda k: results[k]["auc"])
best_model = results[best_name]["model"]
print(f"\nBest model: {best_name}")

# Optimal threshold from ROC curve (maximise F1)
best_probas = results[best_name]["probas"]
fpr, tpr, roc_thresholds = roc_curve(y_test, best_probas)
f1_scores         = [f1_score(y_test, best_probas >= t) for t in roc_thresholds]
best_thresh_idx   = int(np.argmax(f1_scores))
optimal_threshold = float(roc_thresholds[best_thresh_idx])
optimal_f1        = float(f1_scores[best_thresh_idx])

precision, recall, pr_thresholds = precision_recall_curve(y_test, best_probas)
pr_f1             = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-9)
pr_thresh_optimal = float(pr_thresholds[np.argmax(pr_f1)])

print(f"Optimal threshold: {optimal_threshold:.4f}  F1: {optimal_f1:.4f}")

joblib.dump({
    "model": best_model, "scaler": scaler, "features": features,
    "model_name": best_name, "optimal_threshold": optimal_threshold,
    "pr_threshold": pr_thresh_optimal,
}, "model.pkl")
print("model.pkl saved.")

rf          = results["Random Forest"]["model"]
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

# Compute ML probability for all datasets
def compute_proba(df_in):
    X_in = df_in[features]
    if best_name == "Logistic Regression":
        return best_model.predict_proba(scaler.transform(X_in))[:, 1]
    return best_model.predict_proba(X_in.values)[:, 1]

df["ML_Probability"] = compute_proba(df)
print(f"\nP1 ML prob range: {df['ML_Probability'].min():.4f} → {df['ML_Probability'].max():.4f}")
print(f"P1 interesting range (prob 5–95%): "
      f"t={df.loc[df['ML_Probability']>0.05,'Time_sec'].min():.1f}s → "
      f"{df.loc[df['ML_Probability']>0.95,'Time_sec'].min():.1f}s")

# ----------------------------
# Network Simulation (unchanged)
# ----------------------------
alert_threshold  = 1.5
packet_loss_rate = 0.05
min_delay, max_delay = 0.05, 0.3

true_time  = df["Time_sec"].values
true_risk  = df["MRSA_Risk_Score"].values
true_proba = df["ML_Probability"].values

received_time  = []
received_risk  = []
received_proba = []
original_time  = []

for t, r, p in zip(true_time, true_risk, true_proba):
    if np.random.rand() < packet_loss_rate:
        continue
    delay = np.random.uniform(min_delay, max_delay)
    received_time.append(t + delay)
    received_risk.append(r)
    received_proba.append(p)
    original_time.append(t)

received_time  = np.array(received_time)
received_risk  = np.array(received_risk)
received_proba = np.array(received_proba)
original_time  = np.array(original_time)
sidx           = np.argsort(received_time)
received_time  = received_time[sidx]
received_risk  = received_risk[sidx]
received_proba = received_proba[sidx]
original_time  = original_time[sidx]

true_alert_idx      = np.where(true_proba >= optimal_threshold)[0]
true_alert_time     = float(true_time[true_alert_idx[0]]) if len(true_alert_idx) > 0 else None
recv_alert_idx      = np.where(received_proba >= optimal_threshold)[0]
received_alert_time = float(received_time[recv_alert_idx[0]]) if len(recv_alert_idx) > 0 else None

total_packets          = len(true_time)
received_packets_count = len(received_time)
pdr       = received_packets_count / total_packets
delays    = received_time - original_time
avg_delay = float(np.mean(delays))
jitter    = float(np.std(delays))
throughput= received_packets_count / total_seconds

print(f"\nTrue alert: {true_alert_time:.1f}s | Received alert: {received_alert_time:.1f}s")
print(f"PDR: {pdr:.4f} | Delay: {avg_delay:.4f}s | Jitter: {jitter:.4f}s")

# Multi-patient congestion simulation (Step 4)
def generate_risk(mid_shift, severity):
    c = logistic(time, midpoint=360+mid_shift, steepness=0.02*severity)
    return 2*c

risk_p1 = generate_risk(0, 1.0)
risk_p2 = generate_risk(-40, 1.1)
risk_p3 = generate_risk(30, 1.3)

packet_stream = []
for i in range(len(time)):
    packet_stream.append((time[i], 1, risk_p1[i]))
    packet_stream.append((time[i], 2, risk_p2[i]))
    packet_stream.append((time[i], 3, risk_p3[i]))
packet_stream.sort(key=lambda x: x[0])

# FIFO
processing_rate = 2; buffer_size = 100
queue = []; received_pkts = []; last_pt = 0
for packet in packet_stream:
    at, pid, rv = packet
    queue.append(packet)
    if len(queue) > buffer_size: queue.pop(0)
    while queue and last_pt <= at:
        st, p, r = queue.pop(0)
        last_pt += 1/processing_rate
        received_pkts.append((last_pt, st, p, r))

received_pkts  = np.array(received_pkts, dtype=object)
recv_time_fifo = received_pkts[:,0].astype(float)
orig_time_fifo = received_pkts[:,1].astype(float)
risk_fifo      = received_pkts[:,3].astype(float)
delays_f       = recv_time_fifo - orig_time_fifo
pdr_f          = len(received_pkts) / len(packet_stream)

# Priority
high_pq=[]; normal_q=[]; recv_pkts_p=[]; last_pt=0
for packet in packet_stream:
    at, pid, rv = packet
    if rv > 1.2: high_pq.append(packet)
    else:        normal_q.append(packet)
    if len(high_pq)+len(normal_q) > buffer_size:
        if normal_q: normal_q.pop(0)
        else:        high_pq.pop(0)
    while (high_pq or normal_q) and last_pt <= at:
        src = high_pq if high_pq else normal_q
        st, p, r = src.pop(0)
        last_pt += 1/processing_rate
        recv_pkts_p.append((last_pt, st, p, r))

recv_pkts_p = np.array(recv_pkts_p, dtype=object)
recv_time_p = recv_pkts_p[:,0].astype(float)
orig_time_p = recv_pkts_p[:,1].astype(float)
risk_rcv_p  = recv_pkts_p[:,3].astype(float)
delays_p    = recv_time_p - orig_time_p
total_p     = len(packet_stream)

total_high_risk    = sum(1 for _,_,r in packet_stream if r > 1.2)
high_risk_fifo     = int(np.sum(risk_fifo > 1.2))
high_risk_priority = int(np.sum(risk_rcv_p > 1.2))
drop_rate_fifo     = 1 - high_risk_fifo / total_high_risk
drop_rate_priority = 1 - high_risk_priority / total_high_risk

ai_fifo = np.where(risk_fifo > 1.5)[0]
ai_p    = np.where(risk_rcv_p > 1.5)[0]
alert_time_fifo = float(recv_time_fifo[ai_fifo[0]]) if len(ai_fifo)>0 else None
alert_time_p    = float(recv_time_p[ai_p[0]])       if len(ai_p)>0    else None

# ----------------------------
# Save network_data.json
# ----------------------------
network_data = {
    "true_time":           true_time.tolist(),
    "true_risk":           true_risk.tolist(),
    "true_proba":          true_proba.tolist(),
    "received_time":       received_time.tolist(),
    "received_risk":       received_risk.tolist(),
    "received_proba":      received_proba.tolist(),
    "optimal_threshold":   round(optimal_threshold, 4),
    "pr_threshold":        round(pr_thresh_optimal, 4),
    "true_alert_time":     true_alert_time,
    "received_alert_time": received_alert_time,
    "alert_threshold":     round(optimal_threshold, 4),
    "qos": {
        "total_packets":    int(total_packets),
        "received_packets": int(received_packets_count),
        "pdr":        round(pdr, 4),
        "avg_delay":  round(avg_delay, 4),
        "jitter":     round(jitter, 4),
        "throughput": round(throughput, 4),
    },
    "patients": {
        "time": time.tolist(),
        "p1":   risk_p1.tolist(),
        "p2":   risk_p2.tolist(),
        "p3":   risk_p3.tolist(),
    },
    "scheduling": {
        "fifo": {
            "pdr":                round(pdr_f, 4),
            "avg_delay":          round(float(np.mean(delays_f)), 4),
            "jitter":             round(float(np.std(delays_f)), 4),
            "high_risk_drop_rate":round(drop_rate_fifo, 4),
            "alert_time":         alert_time_fifo,
        },
        "priority": {
            "pdr":                round(len(recv_pkts_p)/total_p, 4),
            "avg_delay":          round(float(np.mean(delays_p)), 4),
            "jitter":             round(float(np.std(delays_p)), 4),
            "high_risk_drop_rate":round(drop_rate_priority, 4),
            "alert_time":         alert_time_p,
        },
        "true_alert_time": true_alert_time,
    },
    "ml": {
        "model_name":          best_name,
        "optimal_threshold":   round(optimal_threshold, 4),
        "pr_threshold":        round(pr_thresh_optimal, 4),
        "optimal_f1":          round(optimal_f1, 4),
        "feature_importances": importances.to_dict(),
        "models_auc":          {k: round(v["auc"], 4) for k, v in results.items()},
        "models_cv_auc":       {k: round(v["cv_auc"], 4) for k, v in results.items()},
    }
}

with open("network_data.json", "w") as f:
    json.dump(network_data, f)

print("\nAll data saved. Run: python app.py")