import numpy as np
import pytest
from ml.vibration_features import extract_vibration_features

def test_feature_extraction_sine_wave():
    fs=200.0
    t=np.arange(400)/fs
    x=0.15*np.sin(2*np.pi*20*t)
    z=0.03*np.sin(2*np.pi*20*t)
    y=np.zeros_like(t)
    out=extract_vibration_features(x,y,z,fs)
    assert out['vibration_rms']>0
    assert out['nyquist_frequency_hz']==100
    assert out['frequency_resolution_hz']==0.5
    assert abs(out['dominant_frequency_hz']-20)<1.0

def test_feature_extraction_rejects_bad_shapes():
    with pytest.raises(ValueError):
        extract_vibration_features([1,2], [1,2,3], [2,3], 20)
