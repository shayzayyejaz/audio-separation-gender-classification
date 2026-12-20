"""Command-line version of the pipeline.

    python -m audio_app.cli train --data data
    python -m audio_app.cli process song.mp3 --out out/ --bass 6 --start 10 --end 40
"""
import argparse
from pathlib import Path

from . import effects, gender, io
from .separate import separate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train the male/female SVM")
    t.add_argument("--data", default="data")
    t.add_argument("--model", default="gender_svm.joblib")

    p = sub.add_parser("process", help="separate, split by gender, enhance and remix a song")
    p.add_argument("audio")
    p.add_argument("--out", default="out")
    p.add_argument("--model", default="gender_svm.joblib")
    p.add_argument("--method", default="auto", choices=["auto", "spleeter", "librosa"])
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--bass", type=float, default=0.0, help="bass boost in dB (0 = off)")
    p.add_argument("--music-gain", type=float, default=1.0)
    p.add_argument("--male-gain", type=float, default=1.0)
    p.add_argument("--female-gain", type=float, default=1.0)

    a = ap.parse_args()
    if a.cmd == "train":
        gender.train(a.data, model_path=a.model)
        return

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y, sr = io.load(a.audio)
    vocals, music = separate(y, sr, a.method)
    io.save(out / "vocals.wav", vocals, sr)
    io.save(out / "music.wav", music, sr)
    tracks, gains = [music], [a.music_gain]
    if Path(a.model).exists():
        male, female = gender.split_by_gender(vocals, sr, gender.load_model(a.model))
        io.save(out / "male.wav", male, sr)
        io.save(out / "female.wav", female, sr)
        tracks += [male, female]; gains += [a.male_gain, a.female_gain]
    else:
        print(f"No model at {a.model}: skipping gender split (run 'train' first).")
        tracks.append(vocals); gains.append(1.0)
    mixed = effects.trim(effects.mix(tracks, gains), sr, a.start, a.end)
    if a.bass > 0:
        mixed = effects.bass_boost(mixed, sr, gain_db=a.bass)
    io.save(out / "mix.wav", mixed, sr)
    print(f"Wrote stems and mix.wav to {out}/")


if __name__ == "__main__":
    main()
