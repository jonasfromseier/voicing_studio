#!/usr/bin/env python3
"""
Inspect energy, low-end guitar presence, local tempo, and key profile across the segment
in 4-second windows so we can accurately identify March / Strathspey / Reel section
boundaries (and exclude speech/applause).
"""

import json
from pathlib import Path
import librosa
import numpy as np
import scipy.signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def main() -> None:
    wav = Path("media/segment.wav")
    y, sr = librosa.load(wav, sr=22050, mono=True)
    dur = len(y) / sr
    nyq = 0.5 * sr
    b, a = scipy.signal.butter(4, [75.0 / nyq, 210.0 / nyq], btype="band")
    y_bass = scipy.signal.filtfilt(b, a, y)

    print(f"Duration: {dur:.2f}s (YT 05:14 to 09:27)")
    print(f"{'t_clip':>7} {'t_yt':>7} {'rms':>7} {'bass_r':>7} {'bpm':>6} {'top_chroma':<16}")
    win = 4.0
    for t0 in np.arange(0, dur - 1.0, win):
        t1 = min(dur, t0 + win)
        s0, s1 = int(t0 * sr), int(t1 * sr)
        seg = y[s0:s1]
        seg_b = y_bass[s0:s1]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        brms = float(np.sqrt(np.mean(seg_b ** 2)))
        onset_env = librosa.onset.onset_strength(y=seg, sr=sr)
        tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset_env, sr=sr))[0])
        chroma = np.mean(librosa.feature.chroma_cqt(y=seg, sr=sr), axis=1)
        top3 = ",".join(NOTE_NAMES[int(i)] for i in np.argsort(chroma)[::-1][:3])
        yt_s = 314.0 + t0
        yt_str = f"{int(yt_s//60):02d}:{yt_s%60:04.1f}"
        print(f"{t0:6.1f}s {yt_str:>7} {rms:7.4f} {brms:7.4f} {tempo:6.1f} {top3:<16}")


if __name__ == "__main__":
    main()
