"""Loading and saving audio as mono float32 NumPy arrays."""
import librosa
import numpy as np
import soundfile as sf

DEFAULT_SR = 22050


def load(path, sr=DEFAULT_SR):
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32), sr


def save(path, y, sr):
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1.0:                       # avoid clipping after boosting or mixing
        y = y / peak
    sf.write(path, y, sr)
