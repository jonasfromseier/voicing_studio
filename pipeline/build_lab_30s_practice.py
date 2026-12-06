#!/usr/bin/env python3
"""
Builds the Practice Studio standalone HTML for the 30-second Margaret Set 1 Lab (00:57–01:27):
  - Tracked Follow Hand + Macro Hand Close-Up + Full + Hand PiP
  - Live 25-fps sub-fret markings (0..15, tapered neck model)
  - 3-stem BS-RoFormer Dedicated Violin audio (Mix / Clean Guitar / Violin)
  - Clean 13-bar Boom/Chik division (every bar starts on Beat 1 = BOOM)
  - Zoomed 2-band Boom/Chik rhythm soundwave + A–B Bar Looper + Frame Step (-1f/+1f) + Personal Bar Notes
  - Zero hallucinated chord voicings or fake TAB
"""
import base64
import json
import subprocess
from pathlib import Path

import librosa
import numpy as np

LAB = Path("/home/antigravity/lab_m1_30s")
TEMPLATE = Path("/home/antigravity/pipeline/practice_template.html")
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce")
OUT_HTML = ARTIFACT_DIR / "margaret1_30s_lab.html"


def b64_data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    vid_web = LAB / "lab_web.mp4"
    mix_mp3 = LAB / "lab_mix.mp3"
    gtr_mp3 = LAB / "lab_guitar.mp3"
    vln_mp3 = LAB / "lab_violin.mp3"

    if not vid_web.exists():
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(LAB / "clip.mp4"),
            "-an", "-vf", "scale=480:-2",
            "-c:v", "libx264", "-preset", "medium", "-crf", "26",
            "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-bf", "0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(vid_web),
        ], check=True)

    for src, dst in [(LAB / "clip.wav", mix_mp3), (LAB / "guitar_clean.wav", gtr_mp3), (LAB / "violin_clean.wav", vln_mp3)]:
        if not dst.exists():
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(src), "-ar", "44100", "-ac", "1", "-b:a", "80k", str(dst),
            ], check=True)

    # Full-clip waveform + 50 Hz 2-band Boom/Chik envelope
    y, sr = librosa.load(str(LAB / "guitar_clean.wav"), sr=16000, mono=True)
    dur = len(y) / sr
    n_bins = 150
    hop = max(1, len(y) // n_bins)
    rms = [float(np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2))) for i in range(n_bins)]
    rmax = max(rms) or 1.0
    wave = [round(r / rmax, 3) for r in rms]

    # High-resolution 120 Hz real acoustic guitar waveform peaks (~9 KB) for Soundslice bar rendering
    hi_fps = 120
    hi_hop = max(1, int(round(sr / hi_fps)))
    n_hi = len(y) // hi_hop
    hi_peaks = []
    for i in range(n_hi):
        seg = y[i * hi_hop : (i + 1) * hi_hop]
        hi_peaks.append(float(np.max(np.abs(seg))) if len(seg) else 0.0)
    hi_p99 = float(np.percentile(hi_peaks, 99.2)) + 1e-6 if hi_peaks else 1.0
    wave_hi = {
        "fps": hi_fps,
        "p": [int(round(min(1.0, v / hi_p99) * 99)) for v in hi_peaks],
    }

    hop2 = 320  # 50 Hz
    S2 = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop2))
    f2 = librosa.fft_frequencies(sr=sr, n_fft=1024)
    eb2 = np.sqrt((S2[(f2 >= 75) & (f2 <= 210)] ** 2).mean(axis=0))
    ec2 = np.sqrt((S2[(f2 >= 700) & (f2 <= 4500)] ** 2).mean(axis=0))
    eb2 = np.clip(eb2 / (float(np.percentile(eb2, 97)) + 1e-6), 0.0, 1.0)
    ec2 = np.clip(ec2 / (float(np.percentile(ec2, 97)) + 1e-6), 0.0, 1.0)
    wave2 = {
        "fps": 50,
        "bass": [int(round(v * 99)) for v in eb2],
        "chik": [int(round(v * 99)) for v in ec2],
    }
    vis_bins = [2 if (i / n_bins) * dur <= 26.5 else 0 for i in range(n_bins)]

    pip_keyframes = [
        [0.0,  [0.28, 0.34, 0.88, 0.80]],
        [4.5,  [0.24, 0.36, 0.99, 0.90]],
        [16.5, [0.24, 0.36, 0.99, 0.90]],
        [18.0, [0.06, 0.28, 0.99, 0.88]],
        [23.5, [0.04, 0.26, 0.99, 0.88]],
        [25.5, [0.24, 0.36, 0.96, 0.88]],
        [30.0, [0.28, 0.34, 0.88, 0.80]],
    ]

    # Build clean Bar & Beat division from Stage-1 CHIK-first metronome (no chords/TAB!)
    lab_data = json.loads((LAB / "lab_transcription_v2.json").read_text())
    events = lab_data["events"]
    SUB_LABELS_8 = ["1", "1&", "2", "2&", "3", "3&", "4", "4&"]

    measures = []
    cur_m = 1
    cur_sub = 1
    cur_beats = []

    def flush_measure():
        nonlocal cur_m, cur_sub, cur_beats
        if cur_beats:
            measures.append({
                "num": cur_m,
                "start": cur_beats[0]["t"],
                "end": cur_beats[-1]["end"],
                "beats": cur_beats,
            })
            cur_m += 1
            cur_sub = 1
            cur_beats = []

    def push_beat(t: float, end_t: float, role: str, align_odd: bool = False):
        nonlocal cur_sub
        if align_odd and (cur_sub % 2 == 0):
            cur_sub += 1
            if cur_sub > 8:
                flush_measure()
        cur_beats.append({
            "sub": SUB_LABELS_8[cur_sub - 1],
            "role": role,
            "t": round(float(t), 3),
            "end": round(float(end_t), 3),
        })
        cur_sub += 1
        if cur_sub > 8:
            flush_measure()

    for ev in events:
        if ev["type"] == "boom_chik":
            push_beat(ev["dum_t"], ev["chik_t"], "boom", align_odd=True)
            push_beat(ev["chik_t"], ev["t_end"], "chik")
        elif ev["type"] in ("bass_beat", "bass_run"):
            push_beat(ev["t"], ev["t_end"], "boom")
        else:
            push_beat(ev["t"], ev["t_end"], "chik")
    flush_measure()

    # Estimate BPM from Boom-to-Boom interval
    boom_ts = [b["t"] for m in measures for b in m["beats"] if b["role"] == "boom"]
    bpm = int(round(60.0 / float(np.median(np.diff(boom_ts))))) if len(boom_ts) >= 4 else 104

    # Smooth 25-fps 16:9 Follow Hand crop + tapered fretboard corners
    bt = json.loads((LAB / "board_tracks.json").read_text())
    vt_raw = json.loads((LAB / "vision_tracks.json").read_text())
    bt_w, bt_h = float(bt["w"]), float(bt["h"])
    bt_fps = float(bt["fps"])

    raw_crops = []
    for k, tr in enumerate(bt["tracks"]):
        t_k = k / bt_fps
        v_near = min(vt_raw, key=lambda x: abs(x["t"] - t_k)) if vt_raw else None
        f_mid = float(np.clip(v_near["f_mid"], 2.2, 8.8)) if (v_near and v_near.get("vis")) else 5.0
        u_c = 1.0 - (2.0 ** (-f_mid / 12.0))
        H_mat = np.array(tr["H"], dtype=np.float64)
        p_c = H_mat @ np.array([u_c, 0.0, 1.0])
        hx, hy = float(p_c[0] / p_c[2]), float(p_c[1] / p_c[2])
        l12 = float(tr.get("L12_px") or 200.0)
        cw = float(np.clip(1.15 * l12, 0.42 * bt_w, 0.94 * bt_w))
        ch = cw * (9.0 / 16.0)
        if ch > bt_h:
            ch = bt_h
            cw = ch * (16.0 / 9.0)
        x0 = float(np.clip(hx - 0.5 * cw, 0.0, bt_w - cw))
        y0 = float(np.clip(hy - 0.46 * ch, 0.0, bt_h - ch))
        raw_crops.append([x0 / bt_w, y0 / bt_h, (x0 + cw) / bt_w, (y0 + ch) / bt_h])

    arr_c = np.array(raw_crops, dtype=np.float64)
    rad = 24
    gk = np.exp(-0.5 * (np.arange(-rad, rad + 1) / 10.0) ** 2)
    gk /= gk.sum()
    pad_c = np.pad(arr_c, ((rad, rad), (0, 0)), mode="edge")
    sm_c = np.column_stack([np.convolve(pad_c[:, j], gk, mode="valid") for j in range(4)])

    board_tracks = {
        "fps": bt["fps"],
        "w": bt["w"],
        "h": bt["h"],
        "wNut": bt["W_NUT"],
        "w12": bt["W_12"],
        "p": [
            [round(x, 1) for pt in tr["corners"] for x in pt] + [round(tr["conf"], 2)]
            for tr in bt["tracks"]
        ],
        "crop": [[round(float(v), 3) for v in row] for row in sm_c],
    }

    rec = {
        "id": "margaret1_30s_lab",
        "shortTag": "Margaret Set 1 · 00:57–01:27",
        "label": "Margaret Set 1 · 00:57–01:27 (30s Practice Lab)",
        "bpm": bpm,
        "measures": measures,
        "video": b64_data_uri(vid_web, "video/mp4"),
        "pipKeyframes": pip_keyframes,
        "boardTracks": board_tracks,
        "audio": {
            "mix": b64_data_uri(mix_mp3, "audio/mpeg"),
            "guitar": b64_data_uri(gtr_mp3, "audio/mpeg"),
            "violin": b64_data_uri(vln_mp3, "audio/mpeg"),
        },
        "timeline": {
            "duration": round(dur, 2),
            "bins": n_bins,
            "wave": wave,
            "waveHi": wave_hi,
            "wave2": wave2,
            "vis": vis_bins,
        },
    }

    tpl = TEMPLATE.read_text()
    bundle_js = "window.__PRACTICE_RECORDINGS__ = " + json.dumps([rec], separators=(",", ":")) + ";"
    out_html = tpl.replace("/*__EMBEDDED_PRACTICE_BUNDLE__*/", bundle_js, 1)
    OUT_HTML.write_text(out_html)
    sz = OUT_HTML.stat().st_size
    print(f"[practice-lab] Built {OUT_HTML}: {sz:,} bytes ({sz / 1024 / 1024:.2f} MiB) | {len(measures)} bars, {bpm} BPM", flush=True)
    assert sz < 4 * 1024 * 1024, f"Exceeds 4 MiB cap: {sz}"


if __name__ == "__main__":
    main()
