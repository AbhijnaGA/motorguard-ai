from pathlib import Path
import sqlite3
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parents[2]
DB_PATH=ROOT/"backend"/"data"/"motorguard.db"
DB_PATH.parent.mkdir(parents=True,exist_ok=True)

@contextmanager
def connection():
    conn=sqlite3.connect(DB_PATH,timeout=10)
    conn.row_factory=sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback(); raise
    finally: conn.close()

def init_db():
    with connection() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS readings(
          id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp TEXT NOT NULL,device_id TEXT NOT NULL,source TEXT NOT NULL,
          vibration_rms REAL NOT NULL,peak_vibration REAL NOT NULL,crest_factor REAL NOT NULL,dominant_frequency_hz REAL,
          rpm REAL NOT NULL,voltage_v REAL NOT NULL,current_a REAL NOT NULL,power_w REAL NOT NULL,rpm_variability_pct REAL,
          accel_x_rms REAL,accel_y_rms REAL,accel_z_rms REAL,sample_rate_hz REAL,window_seconds REAL,
          predicted_condition TEXT NOT NULL,model_confidence_uncalibrated REAL NOT NULL,anomaly_score REAL NOT NULL,
          is_anomaly INTEGER NOT NULL,severity TEXT NOT NULL,model_version TEXT NOT NULL)""")
        c.execute('CREATE INDEX IF NOT EXISTS ix_readings_timestamp ON readings(timestamp)')
        c.execute('CREATE INDEX IF NOT EXISTS ix_readings_source ON readings(source,timestamp)')
        c.execute("""CREATE TABLE IF NOT EXISTS alerts(
          id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp TEXT NOT NULL,severity TEXT NOT NULL,title TEXT NOT NULL,
          message TEXT NOT NULL,condition TEXT NOT NULL,reading_id INTEGER,acknowledged INTEGER NOT NULL DEFAULT 0,
          FOREIGN KEY(reading_id) REFERENCES readings(id))""")
        c.execute('CREATE INDEX IF NOT EXISTS ix_alerts_timestamp ON alerts(timestamp)')
        c.execute("""CREATE TABLE IF NOT EXISTS sessions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,started_at TEXT NOT NULL,ended_at TEXT,source TEXT NOT NULL,
          label TEXT NOT NULL,reading_count INTEGER NOT NULL DEFAULT 0)""")

def row_dict(row): return dict(row) if row is not None else None
