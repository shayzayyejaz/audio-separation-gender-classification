"""Trimming, bass enhancement and mixing (NumPy/SciPy; the 2023 version used PyDub)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def trim(y, sr, start_s=0.0, end_s=None):
    a = max(0, int(start_s * sr))
    b = len(y) if end_s is None else min(len(y), int(end_s * sr))
    return y[a:b]


def bass_boost(y, sr, cutoff_hz=150.0, gain_db=6.0):
    """Low-pass the signal and add it back, so frequencies below the cutoff get louder.

    The extra gain is scaled down if the low band is already strong
    (judged from its standard deviation relative to the full signal).
    """
    sos = butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    low = sosfiltfilt(sos, y)
    ratio = np.std(low) / (np.std(y) + 1e-9)        # 0 = no bass, 1 = all bass
    gain = (10 ** (gain_db / 20) - 1) * (1 - 0.5 * ratio)
    return (y + gain * low).astype(np.float32)


def mix(tracks, gains=None):
    """Overlay tracks (padding shorter ones with silence), each with a linear gain."""
    tracks = [t for t in tracks if t is not None and len(t)]
    if not tracks:
        return np.zeros(0, dtype=np.float32)
    gains = gains or [1.0] * len(tracks)
    out = np.zeros(max(len(t) for t in tracks), dtype=np.float32)
    for t, g in zip(tracks, gains):
        out[:len(t)] += g * t
    return out
