from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict

class ReadingIn(BaseModel):
    model_config=ConfigDict(extra="forbid")
    timestamp: datetime | None = None
    device_id: str = Field(default="motor-esp32-01",min_length=1,max_length=100)
    source: Literal["demo","esp32","upload"] = "esp32"
    vibration_rms: float = Field(ge=0,le=100)
    peak_vibration: float = Field(ge=0,le=100)
    crest_factor: float = Field(ge=0,le=100)
    dominant_frequency_hz: float | None = Field(default=None,ge=0,le=100000)
    rpm: float = Field(ge=0,le=100000)
    voltage_v: float = Field(ge=0,le=1000)
    current_a: float = Field(ge=0,le=10000)
    power_w: float | None = Field(default=None,ge=0,le=10000000)
    rpm_variability_pct: float | None = Field(default=None,ge=0,le=1000)
    accel_x_rms: float | None = Field(default=None,ge=0,le=100)
    accel_y_rms: float | None = Field(default=None,ge=0,le=100)
    accel_z_rms: float | None = Field(default=None,ge=0,le=100)
    sample_rate_hz: float | None = Field(default=None,gt=0,le=100000)
    window_seconds: float | None = Field(default=None,gt=0,le=600)

class DemoStepIn(BaseModel):
    scenario: Literal["normal","increased_vibration","imbalance","misalignment_like","abnormal_load","rpm_instability","combined_anomaly"] = "normal"

class AssistantMessageIn(BaseModel):
    question: str = Field(min_length=1,max_length=2000)
    context: dict | None = None

class ReadingOut(BaseModel):
    id: int
    timestamp: str
    device_id: str
    source: str
    vibration_rms: float
    peak_vibration: float
    crest_factor: float
    dominant_frequency_hz: float | None
    rpm: float
    voltage_v: float
    current_a: float
    power_w: float
    rpm_variability_pct: float | None
    accel_x_rms: float | None
    accel_y_rms: float | None
    accel_z_rms: float | None
    predicted_condition: str
    model_confidence_uncalibrated: float
    anomaly_score: float
    is_anomaly: bool
    severity: str


class TrainingRequest(BaseModel):
    dataset: Literal["synthetic", "uploaded"] = "synthetic"
