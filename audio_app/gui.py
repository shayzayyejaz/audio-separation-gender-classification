"""Tkinter GUI: load a song, separate it, split the vocals by gender, edit and remix.

    python -m audio_app.gui
"""
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import effects, gender, io
from .separate import separate


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Audio Separation, Combination & Enhancement")
        self.resizable(False, False)
        self.sr = io.DEFAULT_SR
        self.tracks = {}          # name -> numpy array
        self.model = None

        pad = {"padx": 6, "pady": 4}
        top = ttk.Frame(self); top.grid(row=0, column=0, sticky="ew", **pad)
        ttk.Button(top, text="1. Load audio…", command=self.load).grid(row=0, column=0, **pad)
        ttk.Button(top, text="2. Separate vocals / music", command=self.run_separate).grid(row=0, column=1, **pad)
        ttk.Button(top, text="3. Split vocals by gender", command=self.run_gender).grid(row=0, column=2, **pad)
        ttk.Button(top, text="Train gender model…", command=self.run_train).grid(row=0, column=3, **pad)

        mixf = ttk.LabelFrame(self, text="Mix"); mixf.grid(row=1, column=0, sticky="ew", **pad)
        self.gains = {}
        for i, name in enumerate(["male", "female", "vocals", "music"]):
            ttk.Label(mixf, text=name).grid(row=0, column=i, **pad)
            v = tk.DoubleVar(value=1.0 if name in ("male", "female", "music") else 0.0)
            ttk.Scale(mixf, from_=2.0, to=0.0, orient="vertical", variable=v, length=120).grid(row=1, column=i, **pad)
            self.gains[name] = v

        fx = ttk.LabelFrame(self, text="Edit"); fx.grid(row=2, column=0, sticky="ew", **pad)
        self.start = tk.DoubleVar(value=0.0); self.end = tk.DoubleVar(value=0.0)
        self.bass = tk.DoubleVar(value=0.0)
        ttk.Label(fx, text="Trim start (s)").grid(row=0, column=0); ttk.Entry(fx, textvariable=self.start, width=7).grid(row=0, column=1)
        ttk.Label(fx, text="end (s, 0 = full)").grid(row=0, column=2); ttk.Entry(fx, textvariable=self.end, width=7).grid(row=0, column=3)
        ttk.Label(fx, text="Bass boost (dB)").grid(row=0, column=4); ttk.Scale(fx, from_=0, to=12, variable=self.bass, length=140).grid(row=0, column=5)

        ttk.Button(self, text="4. Export mix…", command=self.export).grid(row=3, column=0, **pad)
        self.status = tk.StringVar(value="Load an audio file to start.")
        ttk.Label(self, textvariable=self.status, foreground="gray").grid(row=4, column=0, sticky="w", **pad)

    # --- helpers -----------------------------------------------------------
    def busy(self, msg, fn):
        self.status.set(msg)
        def work():
            try:
                done = fn()
                self.after(0, lambda: self.status.set(done or "Done."))
            except Exception as e:  # show any error in the GUI instead of crashing
                self.after(0, lambda: (self.status.set("Error."), messagebox.showerror("Error", str(e))))
        threading.Thread(target=work, daemon=True).start()

    # --- actions -----------------------------------------------------------
    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")])
        if path:
            def job():
                y, self.sr = io.load(path)
                self.tracks = {"original": y}
                return f"Loaded {Path(path).name} ({len(y) / self.sr:.1f} s)."
            self.busy("Loading…", job)

    def run_separate(self):
        if "original" not in self.tracks:
            return messagebox.showinfo("Separate", "Load audio first.")
        def job():
            v, m = separate(self.tracks["original"], self.sr)
            self.tracks.update(vocals=v, music=m)
            return "Separated into vocals and music."
        self.busy("Separating (this can take a minute)…", job)

    def run_train(self):
        folder = filedialog.askdirectory(title="Folder containing male/ and female/ WAV clips")
        if folder:
            def job():
                self.model = gender.train(folder, sr=self.sr)
                return "Gender model trained and saved to gender_svm.joblib."
            self.busy("Training SVM…", job)

    def run_gender(self):
        if "vocals" not in self.tracks:
            return messagebox.showinfo("Gender", "Separate the vocals first.")
        if self.model is None:
            try:
                self.model = gender.load_model()
            except FileNotFoundError:
                return messagebox.showinfo("Gender", "Train the gender model first.")
        def job():
            m, f = gender.split_by_gender(self.tracks["vocals"], self.sr, self.model)
            self.tracks.update(male=m, female=f)
            return "Vocals split into male and female tracks."
        self.busy("Classifying vocal segments…", job)

    def export(self):
        names = [n for n in ("male", "female", "vocals", "music") if n in self.tracks]
        if not names:
            names = ["original"] if "original" in self.tracks else []
        if not names:
            return messagebox.showinfo("Export", "Nothing to export yet.")
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if not path:
            return
        gains = [self.gains[n].get() if n in self.gains else 1.0 for n in names]
        out = effects.mix([self.tracks[n] for n in names], gains)
        out = effects.trim(out, self.sr, self.start.get(), self.end.get() or None)
        if self.bass.get() > 0.5:
            out = effects.bass_boost(out, self.sr, gain_db=self.bass.get())
        io.save(path, out, self.sr)
        self.status.set(f"Saved {Path(path).name}.")


if __name__ == "__main__":
    App().mainloop()
