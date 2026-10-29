
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
from contextlib import asynccontextmanager
import json
import csv
import io
import os
import sys
import subprocess

import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .schemas import ReadingIn, DemoStepIn, AssistantMessageIn, TrainingRequest
from .database import connection, init_db, row_dict
from .assistant import answer as assistant_answer
from ml.inference import MotorInference, ModelNotReady, METRICS_PATH
from ml.generate_dataset import make_sample, LABELS, FEATURES


ROOT = Path(__file__).resolve().parents[2]
UPLOADED_DATASET = ROOT / "data" / "user_training_dataset.csv"
UPLOADED_METADATA = ROOT / "data" / "user_training_metadata.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    with connection() as c:
        n = c.execute("SELECT COUNT(*) AS n FROM readings").fetchone()["n"]

    if n == 0:
        rng = np.random.default_rng(204)
        now = datetime.now(timezone.utc)

        scenarios = [
            "normal",
            "increased_vibration",
            "imbalance",
            "rpm_instability",
        ]

        for i in range(32):
            scenario = "normal" if i < 24 else scenarios[(i - 24) % len(scenarios)]
            sample = make_sample(scenario, rng, float(i))

            payload = {
                **sample,
                "timestamp": (
                    now - timedelta(seconds=(32 - i) * 5)
                ).isoformat(),
                "source": "demo",
                "device_id": "demo-simulator",
                "power_w": sample["voltage_v"] * sample["current_a"],
            }

            _insert_reading(payload)

    yield


app = FastAPI(
    title="MOTORGUARD AI API",
    version="1.0.0",
    description=(
        "Motor sensor monitoring, machine learning inference, "
        "alerts, and local assistant."
    ),
    lifespan=lifespan,
)


# CORS: allow the deployed frontend and local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://hollas.rf.gd",
        "http://hollas.rf.gd",
        "https://www.hollas.rf.gd",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


try:
    model = MotorInference()
except ModelNotReady:
    model = None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _predict(payload: dict) -> dict:
    if model is None:
        return {
            "predicted_condition": "model_unavailable",
            "model_confidence_uncalibrated": 0.0,
            "anomaly_score": 0.0,
            "is_anomaly": False,
            "severity": "SENSOR OFFLINE",
            "explanation": "Train the model with `python -m ml.train_model` first.",
            "model_version": "not-trained",
            "important_features": [],
        }

    return model.predict(payload)


def _insert_reading(payload: dict) -> dict:
    reading = {**payload}

    reading.setdefault("timestamp", _now())
    reading.setdefault("device_id", "motor-esp32-01")
    reading.setdefault("source", "esp32")

    if reading.get("power_w") is None:
        reading["power_w"] = (
            float(reading["voltage_v"]) * float(reading["current_a"])
        )

    for field in [
        "dominant_frequency_hz",
        "rpm_variability_pct",
        "accel_x_rms",
        "accel_y_rms",
        "accel_z_rms",
        "sample_rate_hz",
        "window_seconds",
    ]:
        reading.setdefault(field, None)

    result = _predict(reading)

    with connection() as c:
        cols = [
            "timestamp", "device_id", "source", "vibration_rms",
            "peak_vibration", "crest_factor", "dominant_frequency_hz",
            "rpm", "voltage_v", "current_a", "power_w",
            "rpm_variability_pct", "accel_x_rms", "accel_y_rms",
            "accel_z_rms", "sample_rate_hz", "window_seconds",
            "predicted_condition", "model_confidence_uncalibrated",
            "anomaly_score", "is_anomaly", "severity", "model_version",
        ]

        vals = [
            reading.get(field) for field in cols[:17]
        ] + [
            result["predicted_condition"],
            result["model_confidence_uncalibrated"],
            result["anomaly_score"],
            int(result["is_anomaly"]),
            result["severity"],
            result["model_version"],
        ]

        c.execute(
            f"INSERT INTO readings({','.join(cols)}) "
            f"VALUES({','.join('?' for _ in cols)})",
            vals,
        )

        rid = c.execute("SELECT last_insert_rowid()").fetchone()[0]

        if result["severity"] in ("WARNING", "CRITICAL"):
            previous = c.execute(
                "SELECT timestamp, severity, condition FROM alerts "
                "WHERE acknowledged=0 ORDER BY id DESC LIMIT 1"
            ).fetchone()

            recent_same = False

            if previous:
                try:
                    previous_time = datetime.fromisoformat(
                        previous["timestamp"].replace("Z", "+00:00")
                    )
                    recent_same = (
                        previous["severity"] == result["severity"]
                        and previous["condition"] == result["predicted_condition"]
                        and (
                            datetime.now(timezone.utc) - previous_time
                        ).total_seconds() < 120
                    )
                except Exception:
                    pass

            if not recent_same:
                title = (
                    f"{result['severity']}: "
                    f"{result['predicted_condition'].replace('_', ' ').title()}"
                )

                c.execute(
                    "INSERT INTO alerts"
                    "(timestamp,severity,title,message,condition,reading_id) "
                    "VALUES(?,?,?,?,?,?)",
                    (
                        reading["timestamp"],
                        result["severity"],
                        title,
                        result.get("explanation", ""),
                        result["predicted_condition"],
                        rid,
                    ),
                )

        rec = c.execute(
            "SELECT * FROM readings WHERE id=?", (rid,)
        ).fetchone()

    out = dict(rec)
    out["is_anomaly"] = bool(out["is_anomaly"])
    return out


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "service": "motorguard-ai-api",
        "model_loaded": model is not None,
        "time_utc": _now(),
    }


@app.post("/api/v1/sensors/readings")
def receive_reading(body: ReadingIn):
    payload = body.model_dump()

    if payload.get("timestamp") is not None:
        payload["timestamp"] = payload["timestamp"].astimezone(
            timezone.utc
        ).isoformat()

    try:
        return _insert_reading(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not process sensor reading: {type(exc).__name__}",
        )


@app.get("/api/v1/sensors/latest")
def latest():
    with connection() as c:
        row = c.execute(
            "SELECT * FROM readings ORDER BY timestamp DESC,id DESC LIMIT 1"
        ).fetchone()

    if row is None:
        raise HTTPException(404, "No readings yet")

    out = dict(row)
    out["is_anomaly"] = bool(out["is_anomaly"])
    return out


@app.get("/api/v1/sensors/history")
def history(limit: int = Query(120, ge=1, le=2000), source: str | None = None):
    with connection() as c:
        if source:
            rows = c.execute(
                "SELECT * FROM readings WHERE source=? "
                "ORDER BY timestamp DESC,id DESC LIMIT ?",
                (source, limit),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM readings ORDER BY timestamp DESC,id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    items = []

    for row in reversed(rows):
        item = dict(row)
        item["is_anomaly"] = bool(item["is_anomaly"])
        items.append(item)

    return {"items": items, "count": len(items)}


@app.get("/api/v1/device/status")
def device_status():
    with connection() as c:
        row = c.execute(
            "SELECT timestamp,device_id FROM readings "
            "WHERE source='esp32' ORDER BY timestamp DESC,id DESC LIMIT 1"
        ).fetchone()

    online = False
    age = None

    if row:
        try:
            dt = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            age = max(
                0,
                (
                    datetime.now(timezone.utc) - dt.astimezone(timezone.utc)
                ).total_seconds(),
            )
            online = age < 20
        except Exception:
            pass

    return {
        "device_id": row["device_id"] if row else "motor-esp32-01",
        "online": online,
        "last_seen": row["timestamp"] if row else None,
        "seconds_since_last_seen": age,
        "message": (
            "Hardware connected"
            if online
            else "ESP32 is offline or has not sent a reading. "
                 "Demo data does not count as hardware."
        ),
    }


@app.get("/api/v1/alerts")
def get_alerts(limit: int = Query(100, ge=1, le=500)):
    with connection() as c:
        rows = c.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    return {"items": [dict(row) for row in rows], "count": len(rows)}


@app.post("/api/v1/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int):
    with connection() as c:
        cur = c.execute(
            "UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,)
        )

        if cur.rowcount == 0:
            raise HTTPException(404, "Alert not found")

        row = c.execute(
            "SELECT * FROM alerts WHERE id=?", (alert_id,)
        ).fetchone()

    return dict(row)


@app.post("/api/v1/demo/step")
def demo_step(body: DemoStepIn):
    rng = np.random.default_rng()
    sample = make_sample(
        body.scenario,
        rng,
        float(datetime.now().timestamp() % 1000),
    )

    payload = {
        **sample,
        "source": "demo",
        "device_id": "demo-simulator",
        "timestamp": _now(),
        "power_w": sample["voltage_v"] * sample["current_a"],
        "sample_rate_hz": 50.0,
        "window_seconds": 1.0,
    }

    return _insert_reading(payload)


@app.post("/api/v1/demo/reset")
def demo_reset():
    with connection() as c:
        c.execute(
            "DELETE FROM alerts WHERE reading_id IN "
            "(SELECT id FROM readings WHERE source='demo')"
        )
        c.execute("DELETE FROM readings WHERE source='demo'")

    return {"status": "demo readings cleared; ESP32 data was not changed"}


@app.get("/api/v1/models/metrics")
def model_metrics():
    if not METRICS_PATH.exists():
        return {"available": False, "message": "Train the model first."}

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {"available": True, **metrics}


@app.post("/api/v1/models/retrain")
def retrain_model(body: TrainingRequest):
    global model

    if body.dataset == "uploaded":
        if not UPLOADED_DATASET.exists():
            raise HTTPException(
                400, "Upload a validated labelled dataset first."
            )
        dataset_path = UPLOADED_DATASET
    else:
        dataset_path = ROOT / "data" / "motor_sensor_dataset.csv"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.train_model",
            "--dataset",
            str(dataset_path),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )

    if proc.returncode != 0:
        raise HTTPException(
            500, detail="Training failed: " + proc.stderr[-1500:]
        )

    try:
        model = MotorInference()
    except Exception as exc:
        raise HTTPException(
            500, detail=f"Model reload failed: {type(exc).__name__}"
        )

    return {
        "status": "trained",
        "output": proc.stdout[-1500:],
        "metrics": json.loads(METRICS_PATH.read_text(encoding="utf-8")),
    }


@app.get("/api/v1/dataset/template")
def download_training_template():
    output = io.StringIO()
    columns = ["timestamp", "run_id", *FEATURES, "fault_label"]
    csv.writer(output).writerow(columns)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=motorguard_labelled_data_template.csv"
        },
    )


@app.post("/api/v1/dataset/upload")
async def upload_training_dataset(file: UploadFile = File(...)):
    name = (file.filename or "dataset.csv").lower()

    if not name.endswith(".csv"):
        raise HTTPException(400, "Upload a CSV file.")

    raw = await file.read(15 * 1024 * 1024 + 1)

    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "CSV exceeds the 15 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not parse this file as a CSV.")

    required = set(FEATURES + ["fault_label", "run_id"])
    missing = sorted(required - set(df.columns))

    if missing:
        raise HTTPException(
            400, "Missing required columns: " + ", ".join(missing)
        )

    if len(df) < 100:
        raise HTTPException(
            400,
            "At least 100 labelled rows are required for a meaningful "
            "train/test experiment.",
        )

    df = df.dropna(subset=["fault_label", "run_id"]).copy()
    df["fault_label"] = df["fault_label"].astype(str).str.strip()
    df["run_id"] = df["run_id"].astype(str).str.strip()

    if df["fault_label"].nunique() < 2:
        raise HTTPException(
            400, "Dataset must contain at least two fault_label classes."
        )

    if "normal" not in set(df["fault_label"]):
        raise HTTPException(
            400,
            "Dataset must include a 'normal' class because the Isolation "
            "Forest needs known healthy baseline windows.",
        )

    if df["run_id"].nunique() < 10:
        raise HTTPException(
            400,
            "Provide at least 10 distinct run_id values so model evaluation "
            "can hold out whole runs.",
        )

    for feature in FEATURES:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")

        if df[feature].notna().sum() < 10:
            raise HTTPException(
                400, f"Feature {feature} has fewer than 10 numeric values."
            )

    runs_by_class = df.groupby("fault_label")["run_id"].nunique()
    weak = runs_by_class[runs_by_class < 5]

    if not weak.empty:
        raise HTTPException(
            400,
            "Each fault_label must appear in at least 5 distinct run_id "
            "values for grouped evaluation. Insufficient classes: "
            + ", ".join(weak.index.astype(str)),
        )

    df["data_source"] = "USER_UPLOADED_LABELLED_DATA"
    UPLOADED_DATASET.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(UPLOADED_DATASET, index=False)

    result = {
        "available": True,
        "filename": file.filename,
        "rows": int(len(df)),
        "runs": int(df["run_id"].nunique()),
        "classes": sorted(df["fault_label"].unique().tolist()),
        "features": FEATURES,
        "source": "USER-UPLOADED LABELLED DATA",
        "note": (
            "Labels and measurements are accepted as supplied; verify "
            "provenance and label quality before training."
        ),
    }

    UPLOADED_METADATA.write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


@app.get("/api/v1/dataset/uploaded-metadata")
def uploaded_dataset_metadata():
    if not UPLOADED_METADATA.exists():
        return {
            "available": False,
            "message": "No labelled dataset uploaded yet.",
        }

    return json.loads(UPLOADED_METADATA.read_text(encoding="utf-8"))


@app.get("/api/v1/dataset/metadata")
def dataset_metadata():
    path = ROOT / "data" / "dataset_metadata.json"

    if not path.exists():
        return {"available": False}

    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/v1/dataset/export")
def export_dataset(source: str | None = None):
    with connection() as c:
        if source:
            rows = c.execute(
                "SELECT * FROM readings WHERE source=? ORDER BY id",
                (source,),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM readings ORDER BY id"
            ).fetchall()

    if not rows:
        raise HTTPException(404, "No readings to export")

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()

    for row in rows:
        writer.writerow(dict(row))

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=motorguard_readings.csv"
        },
    )


@app.get("/api/v1/stats")
def stats():
    with connection() as c:
        total = c.execute(
            "SELECT COUNT(*) n FROM readings"
        ).fetchone()["n"]
        demo = c.execute(
            "SELECT COUNT(*) n FROM readings WHERE source='demo'"
        ).fetchone()["n"]
        hardware = c.execute(
            "SELECT COUNT(*) n FROM readings WHERE source='esp32'"
        ).fetchone()["n"]
        alert_count = c.execute(
            "SELECT COUNT(*) n FROM alerts WHERE acknowledged=0"
        ).fetchone()["n"]
        sessions = c.execute(
            "SELECT COUNT(DISTINCT substr(timestamp,1,10)) n FROM readings"
        ).fetchone()["n"]

    return {
        "total_readings": total,
        "demo_readings": demo,
        "hardware_readings": hardware,
        "active_alerts": alert_count,
        "active_days": sessions,
    }


@app.post("/api/v1/assistant/chat")
def chat(body: AssistantMessageIn):
    context = body.context or {}

    try:
        with connection() as c:
            latest_row = c.execute(
                "SELECT timestamp,source,vibration_rms,peak_vibration,"
                "crest_factor,rpm,voltage_v,current_a,power_w,"
                "predicted_condition,model_confidence_uncalibrated,"
                "anomaly_score,severity FROM readings "
                "ORDER BY timestamp DESC,id DESC LIMIT 1"
            ).fetchone()

        if latest_row and not context:
            context = dict(latest_row)

    except Exception:
        pass

    return assistant_answer(body.question, context)
