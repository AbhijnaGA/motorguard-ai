# MOTORGUARD AI API (v1)

- `GET /api/v1/health` — backend and model readiness.
- `POST /api/v1/sensors/readings` — validate, infer and store one reading. Requires at least vibration RMS, peak vibration, crest factor, RPM, voltage and current. Optional features can be null.
- `GET /api/v1/sensors/latest` — most recent reading.
- `GET /api/v1/sensors/history?limit=120&source=demo` — stored history, ordered oldest to newest in response.
- `GET /api/v1/device/status` — physical ESP32 online status based only on fresh `source=esp32` data.
- `POST /api/v1/demo/step` — create one labelled synthetic sample; JSON body `{"scenario":"imbalance"}`.
- `POST /api/v1/demo/reset` — delete demo readings; does not delete ESP32 readings.
- `GET /api/v1/alerts` — alert history.
- `POST /api/v1/alerts/{id}/acknowledge` — acknowledge an alert.
- `GET /api/v1/models/metrics` — actual saved held-out metrics.
- `POST /api/v1/models/retrain` — JSON `{"dataset":"synthetic"}` or `{"dataset":"uploaded"}`.
- `GET /api/v1/dataset/metadata` — source and generation assumptions.
- `GET /api/v1/dataset/template` — download the labelled-data CSV header template.
- `POST /api/v1/dataset/upload` — validate and store a labelled CSV (multipart field `file`).
- `GET /api/v1/dataset/uploaded-metadata` — uploaded dataset summary.
- `GET /api/v1/dataset/export` — download stored sensor readings as CSV.
- `POST /api/v1/assistant/chat` — local Ollama if configured, otherwise grounded local fallback.

Use `http://127.0.0.1:8000/docs` for interactive local API documentation.
