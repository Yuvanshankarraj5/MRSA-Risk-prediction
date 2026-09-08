# 🦠 Network-Based Predictive Monitoring System for MRSA

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.x-black?style=for-the-badge&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A real-time, ML-powered web dashboard for monitoring and predicting MRSA infection risk across multiple ICU patients using simulated physiological time-series data and network quality-of-service analysis.**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Patient Profiles](#-patient-profiles)
- [ML Pipeline](#-ml-pipeline)
- [Network Simulation](#-network-simulation)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Tech Stack](#-tech-stack)

---

## 🔬 Overview

**MRSA (Methicillin-Resistant Staphylococcus aureus)** is one of the most dangerous hospital-acquired infections. Early detection is critical to patient survival and containment.

This project simulates a **hospital IoT network** where patient biosensors continuously stream vital signs. A trained machine learning model runs in real-time on the incoming data to compute **MRSA infection probability** and raise alerts before clinical symptoms become critical.

The system also evaluates **network Quality-of-Service (QoS)** metrics — including packet delivery ratio, latency, jitter, and scheduling algorithms (FIFO vs. Priority Queuing) — to understand how network conditions affect alert timeliness in a real ICU deployment.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔴 **Live Risk Monitoring** | Real-time streaming dashboard for 10 distinct patient profiles |
| 🤖 **ML Risk Prediction** | Trained ensemble model (Gradient Boosting / Random Forest / Logistic Regression) with optimal F1 threshold |
| 📡 **Network QoS Analysis** | Simulates packet loss (5%), delay (50–300ms), jitter, and throughput |
| 🔀 **Scheduling Comparison** | FIFO vs. Priority Queuing — measures impact on high-risk alert delivery |
| 📊 **Multi-Patient Overview** | Side-by-side status grid: STABLE / RISING / HIGH for all 10 patients |
| 💉 **Manual Prediction API** | POST endpoint to score arbitrary vital-sign readings |
| ⏱️ **Time Complexity Analysis** | Processing time benchmarks as patient count scales from 1→10 |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ICU Patient Layer                        │
│  [P-001] [P-002] [P-003] ... [P-010]  (10 Patient Sensors) │
└────────────────────┬────────────────────────────────────────┘
                     │ Biosensor Data (2 Hz)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Network Transport Layer                    │
│   • 5% Packet Loss  • 50–300ms Delay  • Jitter Simulation  │
│   • FIFO Queue  vs  Priority Queue (High-risk first)        │
└────────────────────┬────────────────────────────────────────┘
                     │ Received Packets
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  ML Inference Engine                        │
│   Features: Temp | HR | SpO2 | RR | WBC | CRP              │
│   Models: Logistic Regression / Random Forest / GBM        │
│   Output: MRSA Probability + Optimal Threshold Alert        │
└────────────────────┬────────────────────────────────────────┘
                     │ REST API (Flask)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                  Real-Time Web Dashboard                    │
│   Live Charts | Patient Grid | QoS Metrics | Alert System  │
└─────────────────────────────────────────────────────────────┘
```

---

## 👤 Patient Profiles

The system simulates **10 clinically distinct patient profiles**, each with unique infection onset timing and physiological characteristics:

| ID | Label | Profile | Onset (s) |
|---|---|---|---|
| 1 | P-001 | Baseline | 360 |
| 2 | P-002 | Aggressive Early | 280 |
| 3 | P-003 | Elderly Delayed | 430 |
| 4 | P-004 | Young Rapid | 240 |
| 5 | P-005 | Immuno-compromised | 500 |
| 6 | P-006 | Post-surgical | 320 |
| 7 | P-007 | Diabetic | 380 |
| 8 | P-008 | Trauma Patient | 260 |
| 9 | P-009 | Renal Failure | 450 |
| 10 | P-010 | Pneumonia Co-infection | 340 |

Each patient''s data is generated with:
- **Logistic infection curve** with custom midpoint and steepness
- **Physiological noise**: breathing sinus arrhythmia, thermal inertia, random drift
- **Transient spikes**: simulating coughing fits, position changes, and movement artefacts
- **Lagged biomarkers**: WBC and CRP respond with realistic physiological delay

---

## 🤖 ML Pipeline

### Features Used

| Feature | Unit | Clinical Significance |
|---|---|---|
| `Temperature` | °C | Primary fever indicator |
| `Heart_Rate` | bpm | Tachycardia signals sepsis |
| `SpO2` | % | Oxygen saturation; drops with infection |
| `Respiratory_Rate` | breaths/min | Tachypnea in sepsis |
| `WBC_Count` | cells/µL | Leukocytosis = immune response |
| `CRP_Level` | mg/L | C-reactive protein; inflammation marker |

### Models Evaluated

| Model | Validation | Notes |
|---|---|---|
| Logistic Regression | ROC-AUC | Baseline, interpretable |
| Random Forest (n=100) | ROC-AUC + 5-fold CV | Feature importance available |
| Gradient Boosting (n=100) | ROC-AUC + 5-fold CV | Typically best performer |

### Threshold Optimization

- Optimal classification threshold is computed by **maximizing F1-score** on the ROC curve
- Precision-Recall curve derives an alternate PR-optimal threshold
- Best model and threshold are serialized to `model.pkl` via `joblib`

### Training Workflow

```
python main.py
  1. Generate Patient 1 time-series (10 min @ 2 Hz = 1200 points)
  2. Label: High_Risk = 1 where MRSA_Risk_Score > 1.2
  3. Train/test split (80/20, stratified)
  4. StandardScaler on train only (no data leakage)
  5. Train 3 models + 5-fold CV
  6. Select best by ROC-AUC → save model.pkl
```

---

## 📡 Network Simulation

### Single-Patient Network (QoS)

| Metric | Simulated Value |
|---|---|
| Packet Loss Rate | 5% |
| Propagation Delay | 50–300 ms (uniform) |
| Throughput | packets / second |

### Multi-Patient Scheduling

Compares two queue disciplines for 3 concurrent patients:

| Queue | Description | High-Risk Drop Rate |
|---|---|---|
| **FIFO** | First-In-First-Out, no prioritization | Higher |
| **Priority** | High-risk packets (risk > 1.2) served first | Lower |

Priority Queuing delivers critical MRSA alerts faster and drops fewer high-risk packets under congestion — directly improving patient outcomes in real ICU deployments.

---

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serve the live dashboard |
| `/api/stream` | GET | Stream vitals + ML probabilities (`?patient=1&idx=0`) |
| `/api/all_patients_status` | GET | Latest risk/status for all 10 patients (`?idx=0`) |
| `/api/predict` | POST | Predict MRSA risk from raw vitals (JSON body) |
| `/api/complexity` | GET | Processing time benchmarks (1–10 patients) |
| `/api/network_raw` | GET | True vs. received risk data for network chart |
| `/api/qos` | GET | QoS metrics + FIFO vs. Priority scheduling results |
| `/api/ml` | GET | Model info, AUC scores, feature importances |
| `/api/patients` | GET | Multi-patient risk traces for network view |

### Example: Manual Prediction

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Temperature": 39.5,
    "Heart_Rate": 118,
    "SpO2": 93.2,
    "Respiratory_Rate": 24,
    "WBC_Count": 16500,
    "CRP_Level": 145
  }'
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.9231,
  "risk_level": "HIGH",
  "optimal_threshold": 0.5123
}
```

---

## 📁 Project Structure

```
MRSA-Risk-prediction/
│
├── main.py                          # Data generation + ML training pipeline
├── generate_patients.py             # Patient 2–10 data generation
├── app.py                           # Flask web server + REST API
│
├── model.pkl                        # Trained ML model (joblib bundle)
├── network_data.json                # Pre-computed network simulation data
│
├── mrsa_timeseries_10min_2Hz.csv    # Patient 1 (Baseline)
├── mrsa_timeseries_patient2.csv     # Patient 2 (Aggressive Early)
├── mrsa_timeseries_patient3.csv     # Patient 3 (Elderly Delayed)
├── mrsa_timeseries_patient4.csv     # Patient 4 (Young Rapid)
├── mrsa_timeseries_patient5.csv     # Patient 5 (Immuno-compromised)
├── mrsa_timeseries_patient6.csv     # Patient 6 (Post-surgical)
├── mrsa_timeseries_patient7.csv     # Patient 7 (Diabetic)
├── mrsa_timeseries_patient8.csv     # Patient 8 (Trauma Patient)
├── mrsa_timeseries_patient9.csv     # Patient 9 (Renal Failure)
├── mrsa_timeseries_patient10.csv    # Patient 10 (Pneumonia Co-infection)
│
├── templates/
│   └── index.html                   # Dashboard frontend
│
├── study.html                       # Full project study report
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Yuvanshankarraj5/MRSA-Risk-prediction.git
cd MRSA-Risk-prediction
```

### 2. Install Dependencies

```bash
pip install flask numpy pandas scikit-learn joblib
```

### 3. (Optional) Regenerate Data & Retrain Model

> Skip this step to use the pre-trained `model.pkl` and existing CSV files.

```bash
# Generate Patient 1 data and train the ML model
python main.py

# Generate Patient 2–10 data
python generate_patients.py
```

### 4. Run the Dashboard

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 📊 Usage

### Live Dashboard
- Select any of the **10 patient profiles** from the dropdown
- Watch real-time vital signs and ML probability stream live
- The alert indicator turns **RED** when `ML_Probability ≥ optimal_threshold`

### Patient Overview Grid
- Shows **STABLE / RISING / HIGH** status for all 10 patients simultaneously

### Network Analysis Tab
- Compare **True** vs **Received** risk signals to visualize network delay effects
- View FIFO vs Priority queue performance side by side

### Complexity Tab
- See processing time as monitored patient count scales 1 → 10

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3, Flask |
| **ML / Data** | scikit-learn, NumPy, pandas, joblib |
| **Frontend** | HTML5, CSS3, JavaScript |
| **Charting** | Chart.js |
| **Data Formats** | CSV (time-series), JSON (network), PKL (model) |

---

## 📄 License

This project is licensed under the **MIT License**.

---

<div align="center">
Made with ❤️ for healthcare IoT research
</div>
