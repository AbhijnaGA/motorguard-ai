"""Shared inference entry point used by the API and tests."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/"artifacts"/"motor_models.joblib"
METRICS_PATH=ROOT/"artifacts"/"model_metrics.json"

class ModelNotReady(RuntimeError): pass

class MotorInference:
    def __init__(self,path:Path=MODEL_PATH):
        if not path.exists(): raise ModelNotReady(f"Model file not found: {path}. Run `python -m ml.train_model` first.")
        self.bundle=joblib.load(path)
    @property
    def features(self): return self.bundle["features"]
    def predict(self,reading:dict)->dict:
        row={f:reading.get(f) for f in self.features}
        X=pd.DataFrame([row],columns=self.features).replace([np.inf,-np.inf],np.nan)
        classifier=self.bundle["classifier"]
        pred=str(classifier.predict(X)[0])
        probs=classifier.predict_proba(X)[0]
        classes=list(classifier.named_steps["model"].classes_)
        raw_conf=float(max(probs))
        iso=self.bundle["isolation_forest"]
        decision=float(iso.decision_function(X)[0])
        ref=self.bundle["score_reference"]
        p05=ref["normal_p05"]; med=ref["normal_median"]
        scale=max(abs(med-p05),0.03)
        anomaly=float(np.clip(0.5+(p05-decision)/scale*0.5,0,1))
        anomaly_flag=decision < p05 or pred != "normal"
        if pred=="normal" and anomaly < 0.65:
            severity="NORMAL"; message="Measurements are within the model's learned demonstration baseline."
        elif anomaly >= 0.85 or pred=="combined_anomaly":
            severity="CRITICAL"; message="Multiple measurements or the anomaly model indicate strongly unusual behaviour. Inspect safely."
        else:
            severity="WARNING"; message="Measurements differ from the learned baseline. Check the trend and inspect the motor safely."
        return {"predicted_condition":pred,"model_confidence_uncalibrated":raw_conf,"anomaly_score":anomaly,"is_anomaly":bool(anomaly_flag),"severity":severity,"explanation":message,"model_version":self.bundle.get("model_version","unknown"),"important_features":[x["feature"] for x in self._feature_importance()[:4]]}
    def _feature_importance(self):
        model=self.bundle["classifier"].named_steps["model"]
        return sorted([{"feature":f,"importance":float(v)} for f,v in zip(self.features,model.feature_importances_)],key=lambda d:d["importance"],reverse=True)
    def feature_importance(self): return self._feature_importance()
