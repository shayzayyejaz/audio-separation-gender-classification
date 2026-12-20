"""Split a song into vocals and accompaniment.

Uses Deezer's Spleeter (2-stem model) when it is installed, as in the original
project. Otherwise falls back to a lighter librosa method: a soft mask built
from nearest-neighbour filtering of the magnitude spectrogram, which keeps the
repeating background (music) apart from the non-repeating foreground (voice).
"""
import numpy as np
import librosa


def _separate_spleeter(y, sr):
    from spleeter.separator import Separator  # optional, heavy dependency

    sep = Separator("spleeter:2stems")
    out = sep.separate(np.stack([y, y], axis=1))  # Spleeter expects (samples, channels)
    return out["vocals"].mean(axis=1), out["accompaniment"].mean(axis=1)


def _separate_librosa(y, sr):
    S_full, phase = librosa.magphase(librosa.stft(y))
    # Background estimate: median of similar frames a few seconds apart
    width = max(1, int(librosa.time_to_frames(2, sr=sr)))
    width = min(width, max(1, S_full.shape[1] // 2 - 1))
    S_filter = librosa.decompose.nn_filter(
        S_full, aggregate=np.median, metric="cosine", width=width
    )
    S_filter = np.minimum(S_full, S_filter)
    margin_i, margin_v, power = 2, 10, 2
    mask_i = librosa.util.softmask(S_filter, margin_i * (S_full - S_filter), power=power)
    mask_v = librosa.util.softmask(S_full - S_filter, margin_v * S_filter, power=power)
    vocals = librosa.istft(mask_v * S_full * phase, length=len(y))
    music = librosa.istft(mask_i * S_full * phase, length=len(y))
    return vocals.astype(np.float32), music.astype(np.float32)


def separate(y, sr, method="auto"):
    """Return (vocals, music). method: 'auto', 'spleeter' or 'librosa'."""
    if method in ("auto", "spleeter"):
        try:
            return _separate_spleeter(y, sr)
        except ImportError:
            if method == "spleeter":
                raise
    return _separate_librosa(y, sr)
