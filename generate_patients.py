import numpy as np
import pandas as pd

np.random.seed(99)

duration_minutes = 10
sampling_rate    = 2
total_seconds    = duration_minutes * 60
total_points     = total_seconds * sampling_rate
time             = np.linspace(0, total_seconds, total_points)

def logistic(x, midpoint, steepness):
    return 1 / (1 + np.exp(-steepness * (x - midpoint)))

def generate_patient(pid, seed, midpoint, steepness,
                     base_temp, base_hr, base_spo2, base_rr, base_wbc, base_crp,
                     temp_rise, hr_rise, spo2_drop, rr_rise, wbc_rise, crp_rise,
                     noise_scale, profile, filename):
    np.random.seed(seed)
    base   = logistic(time, midpoint=midpoint, steepness=steepness)

    # Physiological noise: slow waves + transients + random
    waves = (
        0.07 * np.sin(2*np.pi*time/70)  * logistic(time, midpoint*0.5,  0.010) +
        0.05 * np.sin(2*np.pi*time/30)  * logistic(time, midpoint*0.75, 0.015) +
        0.03 * np.sin(2*np.pi*time/15)  * (1 - base)
    )
    # Random transient spikes (patient movement, cough etc.)
    n_spikes   = np.random.randint(3, 6)
    spike_times= np.random.choice(range(30, int(midpoint*0.9), 30), n_spikes, replace=False)
    spikes     = np.zeros(total_points)
    for t_s in spike_times:
        h   = np.random.uniform(0.08, 0.20)
        idx = int(t_s * sampling_rate)
        w   = np.random.randint(8, 15)
        for j in range(max(0,idx-w), min(total_points,idx+w)):
            spikes[j] += h * np.exp(-0.5*((j-idx)/6)**2)

    curve = np.clip(base + waves + spikes + np.random.normal(0, 0.014, total_points), 0, 1)
    risk  = 2 * curve

    df = pd.DataFrame({
        "Time_sec":         time,
        "Temperature":      base_temp + temp_rise*base + 0.3*waves + 0.15*spikes + np.random.normal(0, 0.06*noise_scale, total_points),
        "Heart_Rate":       base_hr   + hr_rise  *base + 5*waves   + 4*spikes    + np.random.normal(0, 2.5*noise_scale,  total_points),
        "SpO2":    np.clip(base_spo2  - spo2_drop*base - 0.5*spikes + np.random.normal(0, 0.35*noise_scale, total_points), 82, 100),
        "Respiratory_Rate": base_rr   + rr_rise  *base + 1.2*waves  + np.random.normal(0, 0.6*noise_scale,  total_points),
        "WBC_Count":        base_wbc  + wbc_rise *logistic(time, midpoint-20, steepness*1.1) + 300*spikes + np.random.normal(0, 220*noise_scale, total_points),
        "CRP_Level":        base_crp  + crp_rise *logistic(time, midpoint+30, steepness*0.9) + 5*spikes   + np.random.normal(0, 6*noise_scale,   total_points),
        "Red_Wound":        (curve > 0.4).astype(int),
        "Pus_Formation":    (curve > 0.6).astype(int),
        "Skin_Abscess":     (curve > 0.75).astype(int),
        "MRSA_Risk_Score":  risk,
    })
    df.to_csv(filename, index=False)
    print(f"  P{pid:02d} [{profile:20s}] onset={midpoint}s  peak_risk={risk.max():.3f}  saved→{filename}")
    return df

# ─────────────────────────────────────────────────────────────────────
# 10 PATIENTS — distinct clinical profiles
# P1  already exists (main.py) — skip here
# P2  already exists — regenerate with same params for consistency
# ─────────────────────────────────────────────────────────────────────
PATIENTS = [
    # pid  seed  mid    steep  bTemp  bHR   bSPO2  bRR  bWBC  bCRP  tRise hrRise spo2d  rrRise wbcRise crpRise noise  profile
    (2,   7,   280,  0.032, 36.8,  80,   97.5,  15,  8000, 8,    3.2,  62,    6.5,   13,    13000,  185,   1.2,  "Aggressive Early"),
    (3,   13,  430,  0.020, 37.2,  72,   96.0,  16,  9500, 15,   2.2,  42,    7.5,   13,     9000,  195,   0.8,  "Elderly Delayed"),
    (4,   21,  240,  0.038, 36.5,  85,   98.0,  14,  7500, 6,    3.5,  70,    5.0,   14,    14000,  170,   1.5,  "Young Rapid"),
    (5,   33,  500,  0.015, 37.5,  68,   94.5,  18,  11000,20,   1.8,  35,    9.0,   12,     7000,  210,   0.7,  "Immuno-compromised"),
    (6,   42,  320,  0.028, 37.0,  76,   97.0,  15,  8500, 10,   2.8,  52,    6.0,   11,    11500,  160,   1.0,  "Post-surgical"),
    (7,   55,  380,  0.022, 36.9,  82,   97.8,  16,  7800, 7,    3.0,  58,    5.5,   12,    12000,  175,   1.3,  "Diabetic"),
    (8,   67,  260,  0.042, 36.6,  90,   98.5,  13,  7200, 5,    3.8,  75,    4.5,   15,    15000,  155,   1.6,  "Trauma Patient"),
    (9,   78,  450,  0.018, 37.4,  65,   95.0,  17,  10500,18,   2.0,  38,    8.5,   11,     8000,  205,   0.75, "Renal Failure"),
    (10,  89,  340,  0.030, 37.1,  78,   97.2,  15,  8200, 9,    2.6,  55,    6.2,   12,    11000,  168,   1.1,  "Pneumonia Co-inf"),
]

print("Generating 9 patient datasets...")
for params in PATIENTS:
    pid, seed, mid, steep, bt, bhr, bspo2, brr, bwbc, bcrp, tr, hrr, sd, rr, wr, cr, ns, prof = params
    generate_patient(
        pid=pid, seed=seed, midpoint=mid, steepness=steep,
        base_temp=bt, base_hr=bhr, base_spo2=bspo2, base_rr=brr,
        base_wbc=bwbc, base_crp=bcrp,
        temp_rise=tr, hr_rise=hrr, spo2_drop=sd, rr_rise=rr,
        wbc_rise=wr, crp_rise=cr, noise_scale=ns,
        profile=prof,
        filename=f"mrsa_timeseries_patient{pid}.csv"
    )

print(f"\nAll 9 patients generated (P2–P10). P1 already exists from main.py.")