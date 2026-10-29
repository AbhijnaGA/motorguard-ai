# MOTORGUARD AI

**Industrial motor monitoring, ML-based anomaly detection, and predictive-maintenance demonstration.** This project contains a React dashboard, a FastAPI service, SQLite persistence, reproducible synthetic data, a trained scikit-learn model, a local-LLM assistant integration (optional), and starter ESP32 firmware.

> **Important engineering limitation:** the included dataset and initial model are synthetic demonstration assets. They demonstrate a working ML pipeline, not validated real-world motor-fault accuracy. Collect labelled measurements from your actual motor and validate the model before relying on any diagnosis. An anomaly is not a confirmed component failure.

## Quick start (Windows 10/11)

### 1) Install prerequisites
- Python 3.11+ (Python 3.12 is a good default for package compatibility).
- Node.js 20+.
- Git is optional.

### 2) Start the backend
Open PowerShell in the `motorguard-ai` folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ml.generate_dataset
python -m ml.train_model
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend API: http://127.0.0.1:8000
Interactive API docs: http://127.0.0.1:8000/docs
Health check: http://127.0.0.1:8000/api/v1/health

The dataset and pre-trained model artifacts are included, but the commands above make it easy to reproduce them.

### 3) Start the website
Open a second PowerShell window in the project folder:

```powershell
cd frontend
npm install
npm run dev -- --host 0.0.0.0
```

Open the local URL printed by Vite (normally http://localhost:5173). Keep the backend running in the first window. The dashboard clearly labels demo readings. Click **Start demo stream** to produce new simulated samples; choose an abnormal scenario in Simulator to explore fault predictions.

### 4) Optional local conversational model (no paid API required)
The assistant has a grounded local fallback and can use a locally running Ollama model when configured. Install Ollama separately, pull a model you have enough RAM to run, and start its local service. Then set these environment variables before starting the backend:

```powershell
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:OLLAMA_MODEL="qwen2.5:3b"
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

The model name must match a model actually installed in your Ollama instance. If Ollama is unavailable, the app says it is using the grounded local diagnostic fallback; it does not pretend an LLM was used.

## Project layout

```text
motorguard-ai/
  frontend/                  React + Vite + TypeScript dashboard
  backend/app/               FastAPI routes, SQLite, schemas, assistant
  backend/data/              SQLite database created at runtime
  ml/generate_dataset.py     Reproducible synthetic data generator
  ml/train_model.py          Group-aware train/test model training
  ml/evaluate_model.py       Evaluation report utility
  ml/inference.py             Shared inference pipeline
  data/                       10,500 synthetic rows + metadata
  artifacts/                  Serialized model and metrics report
  firmware/esp32_motor_monitor/ ESP32 Arduino starter firmware
  tests/                      Backend and ML tests
```

## Data flow

Sensors → ESP32 → Wi-Fi/HTTP → FastAPI validation → SQLite → shared ML inference → alerts and dashboard.

The dashboard can also use the demo simulator. A labelled real-data CSV can be uploaded from Dataset Explorer and selected in Model Training. The CSV must include the 12 sensor feature columns from `ml/generate_dataset.py`, plus `fault_label` and `run_id`; each class (including `normal`) must appear across at least five independent runs. Uploading checks structure only; it cannot verify that labels are true. `source` is stored with each reading (`demo`, `esp32`, or `upload`) so demo data and hardware status are not confused. A simulated reading will never mark the ESP32 as online.

## Model design

- **Random Forest classifier:** predicts one of `normal`, `increased_vibration`, `imbalance`, `misalignment_like`, `abnormal_load`, `rpm_instability`, or `combined_anomaly`.
- **Isolation Forest:** learns the synthetic normal baseline and emits an anomaly score.
- **Evaluation:** a group-aware holdout keeps all rows from a given synthetic motor run together, reducing leakage between correlated windows. Accuracy, weighted precision/recall/F1, per-class metrics, confusion matrix, and feature importances are calculated from held-out predictions.
- **Inference features:** vibration RMS, peak, crest factor, dominant frequency, RPM, voltage, current, power, RPM variability, and X/Y/Z acceleration RMS. Missing optional features are imputed using training data medians.

A displayed model probability is an uncalibrated model score, not a guarantee. Synthetic test metrics do not imply real-world performance. Do not claim a specific mechanical fault based on vibration alone.

## Preparing a real labelled dataset

Download `data/labelled_real_data_template.csv` or use Dataset Explorer → CSV template. Populate real measurements with matching feature units and add `run_id` for each independently collected run. Use the exact `normal` label for verified healthy operation. Each class must occur in at least five distinct runs; the upload requires at least 100 rows. Label abnormal runs using controlled test conditions or defensible inspection records, not the model prediction itself. The uploaded CSV is validated structurally, then you can select it in Model Training. The uploaded model replaces the active model artifact, so back up `artifacts/motor_models.joblib` before retraining if you want a rollback.

## ESP32 connection

1. Wire sensors using their datasheets and confirm operating/current limits before powering the motor.
2. Connect the ESP32 and your PC to the same reachable Wi-Fi network.
3. Find the PC's LAN IPv4 address with `ipconfig` and use `http://PC-LAN-IP:8000/api/v1/sensors/readings` in the firmware. Do not use `localhost` from an ESP32.
4. Allow inbound TCP port 8000 in Windows Firewall on a trusted private network only.
5. Install Arduino libraries: **Adafruit ADXL345**, **Adafruit Unified Sensor**, **Adafruit INA219**, and **ArduinoJson**. Select your ESP32 board and update the Wi-Fi and API URL constants before upload.
6. Verify `/api/v1/device/status`; only fresh readings whose source is `esp32` count as hardware online.

The included firmware is a documented starter and requires wiring, sensor, and motor verification before use. For high-frequency vibration diagnostics, improve the sampling rate/windowing and calculate spectral features consistently with the training pipeline.

## Tests

With the backend virtual environment active:

```powershell
python -m pytest -q
```

## Production hardening before any public deployment

Add authentication, HTTPS, rate limiting, secrets management, retention policies, database migration management, device-specific tokens/signatures, and network segmentation. The starter API is intended for local project development; do not expose it directly to the public internet.
