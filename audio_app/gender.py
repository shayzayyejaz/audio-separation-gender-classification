"""Male / female voice classification with MFCC + chroma features and an SVM.

Training data: put short WAV clips in data/male/ and data/female/.
Labels follow the report: 1 = male, 0 = female.
"""
from pathlib import Path

import joblib
import librosa
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .io import load

SEGMENT_S = 1.0           # classify vocals in 1-second pieces
SILENCE_RMS = 0.01        # pieces quieter than this are treated as silence
PITCH_SPLIT_HZ = 165.0    # typical boundary between adult male and female speaking pitch
UNSURE = 0.15             # SVM probabilities within 0.5 +/- this count as "not sure"


def features(y, sr):
    """Mean and standard deviation of MFCCs 1-12, 12 chroma bins and pitch.

    The clip is scaled to a fixed loudness and MFCC 0 (overall energy) is dropped,
    so quiet separated vocals are judged the same way as clean training clips.
    """
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)[1:]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr)
    parts = [mfcc.mean(1), mfcc.std(1), chroma.mean(1), chroma.std(1),
             [np.median(f0), np.std(f0)]]
    return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)


def _clips(folder, sr):
    for path in sorted(Path(folder).glob("*.wav")):
        y, _ = load(path, sr)
        step = int(SEGMENT_S * sr)
        for start in range(0, max(1, len(y) - step + 1), step):
            piece = y[start:start + step]
            if len(piece) == step and np.sqrt(np.mean(piece ** 2)) > SILENCE_RMS:
                yield piece


def _augment(piece, sr, rng):
    """Copies of a clip with noise and a different tone colour, so the model leans on
    voice pitch and timbre rather than recording conditions. This matters because the
    vocals it will see come out of the separation step, which colours the sound."""
    from scipy.signal import butter, sosfilt
    yield piece
    noise = rng.standard_normal(len(piece)).astype(np.float32)
    yield piece + noise * np.std(piece) * 0.1                      # about 20 dB SNR
    for kind, f in (("high", 300), ("low", 3000)):
        sos = butter(2, f, btype=kind, fs=sr, output="sos")
        yield sosfilt(sos, piece).astype(np.float32)


def train(data_dir="data", sr=22050, model_path="gender_svm.joblib"):
    X, Y = [], []
    rng = np.random.default_rng(0)
    for label, name in ((1, "male"), (0, "female")):
        for piece in _clips(Path(data_dir) / name, sr):
            for aug in _augment(piece, sr, rng):
                X.append(features(aug, sr))
                Y.append(label)
    if len(set(Y)) < 2:
        raise ValueError(f"Need WAV clips in both {data_dir}/male and {data_dir}/female")
    X, Y = np.array(X), np.array(Y)
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True))
    folds = min(5, np.bincount(Y).min())
    if folds >= 2:
        acc = cross_val_score(model, X, Y, cv=folds).mean()
        print(f"Cross-validated accuracy: {acc:.1%} on {len(Y)} one-second clips (incl. augmented copies)")
    model.fit(X, Y)
    joblib.dump({"model": model, "sr": sr}, model_path)
    return model


def load_model(model_path="gender_svm.joblib"):
    return joblib.load(model_path)["model"]


def split_by_gender(vocals, sr, model):
    """Return (male_track, female_track): each keeps only the segments of that gender."""
    male = np.zeros_like(vocals)
    female = np.zeros_like(vocals)
    step = int(SEGMENT_S * sr)
    fade = np.hanning(2 * min(512, step // 4))
    for start in range(0, len(vocals), step):
        piece = vocals[start:start + step]
        if len(piece) < step // 2 or np.sqrt(np.mean(piece ** 2)) < SILENCE_RMS:
            continue
        f = features(piece, sr)
        p_male = model.predict_proba([f])[0][list(model.classes_).index(1)]
        if abs(p_male - 0.5) < UNSURE:
            # The separated vocals can sound unlike the training clips; when the SVM
            # is unsure, fall back to the segment's median pitch.
            is_male = f[-2] < PITCH_SPLIT_HZ
        else:
            is_male = p_male >= 0.5
        target = male if is_male else female
        seg = piece.copy()
        n = len(fade) // 2
        if len(seg) > 2 * n:                         # short fades avoid clicks at the cuts
            seg[:n] *= fade[:n]
            seg[-n:] *= fade[n:]
        target[start:start + len(seg)] += seg
    return male, female
