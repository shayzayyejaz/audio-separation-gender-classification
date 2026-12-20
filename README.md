# Audio Separation, Gender Classification & Enhancement

A Python app that takes a song or recording and:

1. **Separates** the vocals from the background music.
2. **Classifies** each second of the vocals as a male or female voice (MFCC + chroma + pitch features, SVM), and splits them into a male track and a female track.
3. **Edits and remixes**: change the level of each track, trim, add bass boost, and export the new mix.

It has a Tkinter GUI and a command-line version.

> **Note on the code:** this was a team project for *Digital Signal Processing (EE441)* at GIKI, Fall 2023. The original code was lost, so **this code is a 2026 rewrite based on the project report** ([`docs/report.pdf`](docs/report.pdf)), not the code submitted in 2023. It follows the same pipeline: Spleeter for separation, librosa features, an SVM for gender, and trimming, bass boost and mixing. The original used PyDub for editing; this version uses NumPy/SciPy, since PyDub no longer installs cleanly on current Python.

## Pipeline

```
song ─► separate ─┬─► music ───────────────────────────────┐
                  └─► vocals ─► 1-s segments ─► SVM ─┬─ male ─┤─► gains ─► trim ─► bass boost ─► mix.wav
                                                     └─ female┘
```

- **Separation:** uses [Spleeter](https://github.com/deezer/spleeter) (2-stem) if it's installed; otherwise a lighter librosa method that separates the repeating background from the foreground voice with a soft mask.
- **Gender features:** MFCCs 1–12 and 12 chroma bins (mean and std over the segment), plus median pitch (YIN). Each segment is loudness-normalised first.
- **Classifier:** RBF-kernel SVM with standardised features (label 1 = male, 0 = female, as in the report). Training clips are augmented with noise and filtering so the model copes with the coloured sound of separated vocals. If the SVM is unsure (probability within 0.5 ± 0.15), the segment's median pitch decides (boundary 165 Hz).
- **Bass boost:** 4th-order Butterworth low-pass at 150 Hz added back with gain. The gain is reduced if the track is already bass-heavy, based on the standard deviation of the low band.

## Setup

```bash
pip install -r requirements.txt
# optional, for higher-quality separation (needs Python ≤ 3.10 and TensorFlow):
pip install spleeter
```

## Use

1. Put a few WAV clips of male speakers in `data/male/` and female speakers in `data/female/` (a minute or two each is enough to start).
2. Train the gender model:
   ```bash
   python -m audio_app.cli train --data data
   ```
3. Process a song:
   ```bash
   python -m audio_app.cli process song.mp3 --out out --male-gain 1 --female-gain 0 --bass 6
   ```
   This writes `vocals.wav`, `music.wav`, `male.wav`, `female.wav` and `mix.wav` to `out/`.
4. Or use the GUI:
   ```bash
   python -m audio_app.gui
   ```

## Tested

The pipeline was tested end to end on synthetic voices (harmonic tones at male and female pitch over a repeating chord pattern). The male and female segments ended up in the correct tracks. It hasn't yet been tested on a real recorded dataset, so accuracy on real voices depends on your training clips.

**Tools:** Python, librosa, scikit-learn, SciPy, NumPy, Tkinter, Spleeter (optional)
