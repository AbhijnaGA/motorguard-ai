"""Generate reproducible synthetic MOTORGUARD AI sensor windows.

All generated records are synthetic. Assumptions are illustrative and must not be
used as calibrated thresholds or proof of real-world motor-fault detection.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET_PATH = DATA_DIR / "motor_sensor_dataset.csv"
METADATA_PATH = DATA_DIR / "dataset_metadata.json"
SEED = 20261029
LABELS = ["normal", "increased_vibration", "imbalance", "misalignment_like", "abnormal_load", "rpm_instability", "combined_anomaly"]
FEATURES = ["vibration_rms", "peak_vibration", "crest_factor", "dominant_frequency_hz", "rpm", "voltage_v", "current_a", "power_w", "rpm_variability_pct", "accel_x_rms", "accel_y_rms", "accel_z_rms"]


def make_sample(label: str, rng: np.random.Generator, t: float = 0.0) -> dict:
    """Create one correlated, non-identical synthetic sensor window."""
    if label not in LABELS:
        label = "normal"
    base_rpm = 200.0 + 5*np.sin(t/9) + rng.normal(0, 2.0)
    voltage = 6.0 + rng.normal(0, 0.08)
    vibration = 0.18 + abs(rng.normal(0, 0.035))
    crest = 2.4 + rng.normal(0, 0.25)
    freq = max(1.0, base_rpm/60 + rng.normal(0, 0.35))
    rpm_var = abs(rng.normal(1.0, 0.5))
    current = max(0.08, 0.35 + rng.normal(0, 0.045))
    ax, ay, az = (vibration*rng.uniform(0.35, 0.8) for _ in range(3))

    if label == "increased_vibration":
        vibration = rng.normal(0.72, 0.10); crest = rng.normal(3.1, 0.45); freq = abs(rng.normal(24, 4)); ax, ay, az = [abs(rng.normal(0.4,0.15)) for _ in range(3)]
    elif label == "imbalance":
        vibration = rng.normal(0.62, 0.08); crest = rng.normal(2.7, 0.3); freq = max(1, base_rpm/60+rng.normal(0,0.6)); ax = abs(rng.normal(0.62,0.09)); ay = abs(rng.normal(0.20,0.07)); az = abs(rng.normal(0.18,0.06))
    elif label == "misalignment_like":
        vibration = rng.normal(0.54,0.08); crest = rng.normal(3.6,0.5); freq = abs(rng.normal(base_rpm/30,1.2)); ax, ay, az = [abs(rng.normal(0.3,0.10)) for _ in range(3)]
    elif label == "abnormal_load":
        current = rng.normal(0.78,0.12); base_rpm = rng.normal(145,12); voltage = rng.normal(5.8,0.10); vibration = abs(rng.normal(0.28,0.06)); crest=rng.normal(2.6,0.25); freq=max(1,base_rpm/60+rng.normal(0,0.4)); rpm_var=abs(rng.normal(3,1))
    elif label == "rpm_instability":
        base_rpm = rng.normal(190,25); rpm_var=abs(rng.normal(13,3)); current=abs(rng.normal(0.48,0.09)); vibration=abs(rng.normal(0.34,0.07)); freq=max(1,base_rpm/60+rng.normal(0,3))
    elif label == "combined_anomaly":
        base_rpm=rng.normal(158,25); voltage=rng.normal(5.75,0.15); current=abs(rng.normal(0.82,0.15)); vibration=abs(rng.normal(0.92,0.14)); crest=rng.normal(4.0,0.55); freq=abs(rng.normal(28,7)); rpm_var=abs(rng.normal(12,4)); ax,ay,az=[abs(rng.normal(0.5,0.18)) for _ in range(3)]

    vibration = float(np.clip(vibration, 0.02, 2.0))
    crest = float(np.clip(crest, 1.1, 8.0))
    rpm = float(max(0, base_rpm + 2*np.sin(t/5)))
    current = float(max(0.01, current))
    voltage = float(max(0.1, voltage))
    power = voltage*current
    peak = vibration*crest*float(rng.uniform(0.94,1.06))
    return {
        "vibration_rms": round(vibration,5), "peak_vibration": round(float(max(vibration,peak)),5),
        "crest_factor": round(crest,5), "dominant_frequency_hz": round(float(freq),5),
        "rpm": round(rpm,4), "voltage_v": round(voltage,5), "current_a": round(current,5),
        "power_w": round(power,5), "rpm_variability_pct": round(float(rpm_var),5),
        "accel_x_rms": round(float(abs(ax)),5), "accel_y_rms": round(float(abs(ay)),5), "accel_z_rms": round(float(abs(az)),5),
    }


def generate_dataset(rows_per_run: int = 100, runs_per_class: int = 15, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows=[]
    start=pd.Timestamp("2026-01-01T00:00:00Z")
    run_num=0
    for label in LABELS:
        for _ in range(runs_per_class):
            run_num += 1
            run_id=f"SYN-RUN-{run_num:04d}"
            offset=rng.uniform(0,100)
            for i in range(rows_per_run):
                sample=make_sample(label, rng, offset+i/10)
                ts=start+pd.Timedelta(seconds=(run_num*rows_per_run+i))
                rows.append({"timestamp":ts.isoformat(),"sample_id":f"SYN-{len(rows)+1:06d}","run_id":run_id,"data_source":"SYNTHETIC_DEMONSTRATION_DATA",**sample,"operating_condition":label,"fault_label":label})
    df=pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True,exist_ok=True)
    df.to_csv(DATASET_PATH,index=False)
    metadata={"dataset_name":"MOTORGUARD AI synthetic motor sensor dataset","source":"SYNTHETIC DEMONSTRATION DATA — not measured from real hardware","seed":seed,"rows":len(df),"runs":run_num,"rows_per_run":rows_per_run,"classes":LABELS,"features":FEATURES,"assumptions":["Features are illustrative distributions designed to exercise the ML pipeline.","Labels are generated from the scenario used to create each synthetic run.","Distributions are not calibrated to a specific motor, sensor mounting, motor driver, or load.","Synthetic metrics must not be interpreted as real-world diagnostic accuracy."],"generated_utc":pd.Timestamp.now(tz="UTC").isoformat()}
    METADATA_PATH.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Generated {len(df):,} rows -> {DATASET_PATH}")
    return df

if __name__ == "__main__":
    generate_dataset()
