from ml.inference import MotorInference
from ml.generate_dataset import make_sample
import numpy as np

def test_model_loads_and_predicts():
    model=MotorInference()
    sample=make_sample("normal",np.random.default_rng(8),1.5)
    result=model.predict(sample)
    assert result["predicted_condition"] in model.bundle["classes"]
    assert 0 <= result["anomaly_score"] <= 1
    assert 0 <= result["model_confidence_uncalibrated"] <= 1

def test_feature_importance_sums_approximately_one():
    model=MotorInference()
    fi=model.feature_importance()
    assert len(fi)==len(model.features)
    assert abs(sum(x["importance"] for x in fi)-1)<1e-6
