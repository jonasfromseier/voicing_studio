#!/usr/bin/env python3
"""
30-second Lab Acoustic Rhythm Voicing Solver (v5 — Bass-First Two-Stage) for Margaret Set 1 (00:57.0 .. 01:27.0):
  Stage 1 — Dedicated Bass-Line Extractor:
    * Raw 36-bin/octave CQT with smooth monotonic <150 Hz mic rolloff EQ (no per-bin z-score noise!).
    * Harmonic-confirmed bass pitch scoring over MIDI 40..54 (E2..F#3) with clarity/SNR confidence.
    * Visual string/fret placement + HOLD-inherited bass for stationary CHIKs.
  Stage 2 — Bass-Constrained Chord-on-Top-of-Bass Solver:
    * Only voicings physically containing the Stage-1 bass note (primary bass OR in-grip alternating 5th)
      pass the bass gate when bass confidence is high; incompatible grips are penalized.
    * 36-bin/octave local-peak upper-chord confirmation + confirmed/missing color-tone scoring.
    * Direct 2D (fret, string) visual fingertip footprint + 25-fps Hold/Slide/Change Viterbi.
"""
import json
import math
import time
from pathlib import Path

import cv2
import librosa
import numpy as np

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4
STR_NAMES = ["E", "A", "D", "G", "B", "e"]

N_BINS = 48  # MIDI 40 (E2) .. MIDI 87 (D#6)
FMIN_HZ = float(librosa.midi_to_hz(40))

LAB = Path("/home/antigravity/lab_m1_30s")
SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)

PX_PER_FRET = 24
HAND_CW = 12 * PX_PER_FRET  # 288 px covering frets [0.2 .. 12.2]
HAND_CH = 78                # v in [-0.25 .. 1.05]
STR_V = [0.06, 0.23, 0.40, 0.57, 0.74, 0.91]


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def build_acoustic_rhythm_library() -> list[dict]:
    """
    Rebuilt Shetland / acoustic rhythm guitar grip pool:
      - Tier 1 (+0.16): Full & 5-string thumb-over major/minor barres, A-string barres, open/thumb-bass triads.
      - Tier 2 (+0.09): Dominant 7th thumb-over/barre/open grips & 1st-inversion bass grips.
      - Tier 3 (+0.00): Color chords (6, m7, m6, dim7, 6/9, maj7) — only chosen when color tone is present!
    """
    raw = []
    seen = set()

    def add(chord: str, frets: list, thumb: bool, style: str, prior: float, root_pc: int, color_pcs: set[int] | None = None):
        key = (chord, tuple(frets), bool(thumb))
        if key in seen:
            return
        if any(f is not None and (f < 0 or f > 12) for f in frets):
            return
        seen.add(key)
        pos = [f for f in frets if f is not None and f > 0]
        is_open = any(f == 0 for f in frets if f is not None)
        f_min = min(pos) if pos else 0
        f_max = max(pos) if pos else 0
        f_mid = 0.5 * (f_min + f_max) if pos else 0.0
        raw.append({
            "chord": chord,
            "frets": list(frets),
            "thumb_over": bool(thumb),
            "style": style,
            "prior": float(prior),
            "root_pc": root_pc,
            "color_pcs": set(color_pcs or ()),
            "is_open": is_open,
            "f_min": f_min,
            "f_max": f_max,
            "f_mid": f_mid,
        })

    # --- Tier 1: Open / low-position acoustic triads & thumb-bass triads ---
    add("A",    [None, 0, 2, 2, 2, 0],    False, "Open major",         0.16, 9)
    add("A",    [None, 0, 2, 2, 2, None], False, "Open major",         0.15, 9)
    add("D",    [None, None, 0, 2, 3, 2], False, "Open major",         0.16, 2)
    add("D/F#", [2, None, 0, 2, 3, 2],    True,  "Thumb-over D/F#",    0.16, 2)
    add("D/F#", [2, None, 0, 2, 3, None], True,  "Thumb-over D/F#",    0.15, 2)
    add("D/A",  [None, 0, 0, 2, 3, 2],    False, "Open D/A",           0.13, 2)
    add("E",    [0, 2, 2, 1, 0, 0],       False, "Open major",         0.16, 4)
    add("G",    [3, 2, 0, 0, 0, 3],       False, "Open major",         0.14, 7)
    add("G",    [3, None, 0, 0, 0, 3],    True,  "Thumb-over open G",  0.14, 7)
    add("C",    [None, 3, 2, 0, 1, 0],    False, "Open major",         0.13, 0)
    add("Em",   [0, 2, 2, 0, 0, 0],       False, "Open minor",         0.14, 4)
    add("Am",   [None, 0, 2, 2, 1, 0],    False, "Open minor",         0.14, 9)
    add("Dm",   [None, None, 0, 2, 3, 1], False, "Open minor",         0.12, 2)

    # --- Tier 2: Open dominant 7ths & low inversions ---
    add("A7",    [None, 0, 2, 0, 2, 0],    False, "Open 7th",           0.10, 9, {7})
    add("D7",    [None, None, 0, 2, 1, 2], False, "Open 7th",           0.10, 2, {0})
    add("D7/F#", [2, None, 0, 2, 1, 2],    True,  "Thumb-over D7/F#",   0.11, 2, {0})
    add("D7/F#", [2, None, 0, 2, 1, None], True,  "Thumb-over D7/F#",   0.10, 2, {0})
    add("E7",    [0, 2, 0, 1, 0, 0],       False, "Open 7th",           0.10, 4, {2})
    add("E7",    [0, 2, 2, 1, 3, 0],       False, "Open 7th",           0.10, 4, {2})
    add("B7",    [None, 2, 1, 2, 0, 2],    False, "Open 7th",           0.09, 11, {9})
    add("A/C#",  [None, 4, 2, 2, 2, None], False, "A-str 1st-inv",      0.11, 9)
    add("A7/G",  [3, None, 2, 2, 2, None], True,  "Thumb-over A7/G",    0.10, 9, {7})
    add("E/G#",  [4, None, 2, 4, 5, None], True,  "Thumb-over E/G#",    0.10, 4)

    # --- Movable E-string root shapes (f = 1..10) ---
    for f in range(1, 11):
        r_pc = (40 + f) % 12
        rn = NOTE_NAMES[r_pc]
        # Tier 1: Full 6-string, 5-string & compact damped-D thumb-over Major & Minor grips!
        add(rn,        [f, f + 2, f + 2, f + 1, f, f],    True, "Thumb-over major barre", 0.16, r_pc)
        add(rn,        [f, f + 2, f + 2, f + 1, f, None], True, "Thumb-over major barre", 0.15, r_pc)
        add(rn,        [f, None,  f + 2, f + 1, f, None], True, "Thumb-over major",       0.14, r_pc)
        add(rn,        [f, None,  None,  f + 1, f, f],    True, "Thumb-over major (damped D)", 0.15, r_pc)
        add(rn,        [f, None,  None,  f + 1, f, None], True, "Thumb-over major (damped D)", 0.14, r_pc)
        add(f"{rn}m",  [f, f + 2, f + 2, f,     f, f],    True, "Thumb-over minor barre", 0.16, r_pc)
        add(f"{rn}m",  [f, f + 2, f + 2, f,     f, None], True, "Thumb-over minor barre", 0.15, r_pc)
        add(f"{rn}m",  [f, None,  f + 2, f,     f, None], True, "Thumb-over minor",       0.14, r_pc)
        add(f"{rn}m",  [f, None,  None,  f,     f, f],    True, "Thumb-over minor (damped D)", 0.15, r_pc)
        add(f"{rn}m",  [f, None,  None,  f,     f, None], True, "Thumb-over minor (damped D)", 0.14, r_pc)

        # Tier 2: Dominant 7th thumb-over barres & shells
        b7_pc = (r_pc + 10) % 12
        add(f"{rn}7",  [f, f + 2, f,     f + 1, f, f],    True, "Thumb-over 7th barre",   0.09, r_pc, {b7_pc})
        add(f"{rn}7",  [f, None,  f,     f + 1, f, None], True, "Thumb-over 7th",         0.08, r_pc, {b7_pc})
        add(f"{rn}7",  [f, None,  f,     f + 1, None, None], True, "7th shell",           0.05, r_pc, {b7_pc})

        # Tier 2: 1st-inversion thumb-over major (e.g., D/F# at f=2, E/G# at f=4, A/C# at f=9)
        maj_root_pc = (r_pc - 4) % 12
        maj_rn = NOTE_NAMES[maj_root_pc]
        add(f"{maj_rn}/{rn}", [f, None, f + 2, f, f + 1, None], True, "Thumb 1st-inversion", 0.10, maj_root_pc)

        # Tier 2: 2nd-inversion minor (e.g., Bm/F# at f=2, C#m/G# at f=4)
        min_root_pc = (r_pc - 7) % 12
        min_rn = NOTE_NAMES[min_root_pc]
        add(f"{min_rn}m/{rn}", [f, None, f + 2, f + 2, f + 1, None], True, "Thumb 2nd-inv minor", 0.08, min_root_pc)

        # Tier 3: Color chords (6, m7, m6, dim7, 6/9, maj7) — lower prior so color tone must be real!
        six_pc = (r_pc + 9) % 12
        maj7_pc = (r_pc + 11) % 12
        b5_pc = (r_pc + 6) % 12
        add(f"{rn}6",    [f, None, f - 1, f + 1, f, None], True,  "6th grip",    0.00, r_pc, {six_pc})
        add(f"{rn}m7",   [f, f + 2, f,    f,     f, f],    True,  "m7 barre",    0.02, r_pc, {b7_pc})
        add(f"{rn}m7",   [f, None,  f,    f,     f, None], True,  "m7 shell",    0.01, r_pc, {b7_pc})
        add(f"{rn}m6",   [f, None, f - 1, f,     f, None], True,  "m6 grip",    -0.01, r_pc, {six_pc})
        add(f"{rn}dim7", [f, None, f - 1, f, f - 1, None], True,  "dim7 grip",  -0.01, r_pc, {b5_pc, six_pc})
        add(f"{rn}6/9",  [f, f - 1, f - 1, f - 1, f, None], False, "6/9 grip",  -0.02, r_pc, {six_pc})
        add(f"{rn}maj7", [f, None, f + 1, f + 1, f, None], True,  "maj7 grip",  -0.02, r_pc, {maj7_pc})

    # --- Movable A-string root shapes (f = 1..9) ---
    for f in range(1, 10):
        r_pc = (45 + f) % 12
        rn = NOTE_NAMES[r_pc]
        b7_pc = (r_pc + 10) % 12
        six_pc = (r_pc + 9) % 12
        # Tier 1: A-string Major & Minor barres + C-shape major (e.g., D = x 5 4 2 3 x, E = x 7 6 4 5 x)
        add(rn,       [None, f, f + 2, f + 2, f + 2, None], False, "A-string major barre", 0.14, r_pc)
        add(f"{rn}m", [None, f, f + 2, f + 2, f + 1, f],    False, "A-string minor barre", 0.14, r_pc)
        add(f"{rn}m", [None, f, f + 2, f + 2, f + 1, None], False, "A-string minor barre", 0.13, r_pc)
        add(rn,       [None, f, f - 1, f - 3, f - 2, None], False, "C-shape major",        0.11, r_pc)
        # Tier 2: A-string 7th & 2nd-inversion (D/A = T5 5 7 7 7 x)
        add(f"{rn}7", [None, f, f + 2, f,     f + 2, None], False, "A-string 7th barre",   0.08, r_pc, {b7_pc})
        add(f"{rn}7", [None, f, f - 1, f,     f - 2, None], False, "C-shape 7th",          0.08, r_pc, {b7_pc})
        fifth_pc = (r_pc + 7) % 12
        add(f"{rn}/{NOTE_NAMES[fifth_pc]}", [f, f, f + 2, f + 2, f + 2, None], True, "Thumb 2nd-inv major", 0.09, r_pc)
        # Tier 3: A-string m7 & 6
        add(f"{rn}m7", [None, f, f + 2, f, f + 1, None], False, "A-string m7", 0.01, r_pc, {b7_pc})
        add(f"{rn}6",  [None, f, f - 1, f - 1, f - 2, None], False, "C-shape 6th", -0.01, r_pc, {six_pc})

    # Precompute audio harmonic templates + played MIDI notes + bass/alt-bass metadata
    HARMONICS = [(0, 1.00), (12, 0.55), (19, 0.28), (24, 0.14), (28, 0.07)]
    for v in raw:
        frets = v["frets"]
        pairs = [(s, f, OPEN_MIDI[s] + f) for s, f in enumerate(frets) if f is not None]
        pairs.sort(key=lambda x: x[2])
        bs, bf, bm = pairs[0]
        v["bass_string"] = bs
        v["bass_fret"] = bf
        v["bass_midi"] = bm
        v["midis"] = [m for _, _, m in pairs]
        v["pcs"] = {m % 12 for _, _, m in pairs}

        # Full spectrum & upper spectrum
        fspec = np.zeros(N_BINS, dtype=np.float32)
        for _, _, m in pairs:
            for semi, amp in HARMONICS:
                b = (m + semi) - 40
                if 0 <= b < N_BINS:
                    fspec[b] += amp
        fspec = np.log1p(3.0 * fspec)
        fspec /= float(np.linalg.norm(fspec)) + 1e-8
        v["spec"] = fspec

        upper = pairs[1:] if len(pairs) >= 3 else pairs
        uspec = np.zeros(N_BINS, dtype=np.float32)
        for _, _, m in upper:
            for semi, amp in HARMONICS:
                b = (m + semi) - 40
                if 0 <= b < N_BINS:
                    uspec[b] += amp
        uspec = np.log1p(3.0 * uspec)
        uspec /= float(np.linalg.norm(uspec)) + 1e-8
        v["upper_spec"] = uspec

        # Alternating bass notes reachable from the SAME grip (without moving hand):
        #   1) fretted_alt_bass: bass notes (E6/A5/D4, MIDI <= 54) ALREADY fretted in this grip!
        #      (e.g., E3 on A5 f7 of A T5 7 7 6 5 5; F#3 on A5 f9 of Bm T7 9 9 7 7 7)
        #   2) alt_bass_midis: root/5th on adjacent bass string within ±1 fret (or open if low pos)
        fretted_alt = {m for s, f, m in pairs if s in (0, 1, 2) and m != bm and 40 <= m <= 54}
        alt_b = set(fretted_alt)
        root_pc = v["root_pc"]
        fifth_pc = (root_pc + 7) % 12 if root_pc is not None else None
        f_lo, f_hi = v["f_min"], v["f_max"]
        for s_try in (0, 1, 2):
            for f_try in range(0, 13):
                m_try = OPEN_MIDI[s_try] + f_try
                if m_try == bm or m_try > 54:
                    continue
                if (m_try % 12) not in ({root_pc, fifth_pc} - {None}):
                    continue
                if (f_try == 0 and (s_try == 0 or f_lo <= 3)) or (f_lo - 1.0 <= f_try <= f_hi + 1.0):
                    alt_b.add(m_try)
        v["fretted_alt_bass"] = fretted_alt
        v["alt_bass_midis"] = alt_b

    return raw


def build_hand_stream_25fps() -> dict:
    """
    Warp all 750 frames into uniform-semitone (fret, string) space using board_tracks.json.
    Returns both:
      - `maps`: upper-75% cropped maps for crisp hold/slide/recurring-shape correlation
      - `full_maps`: full v in [-0.25..1.05] maps covering all 6 strings + thumb rail for 2D fingertip footprint matching!
    """
    bt = json.loads((LAB / "board_tracks.json").read_text())
    fps = float(bt["fps"])
    w_nut, w_12 = float(bt["W_NUT"]), float(bt["W_12"])
    btracks = bt["tracks"]

    fs = np.linspace(0.2, 12.2, HAND_CW, dtype=np.float64)
    vs = np.linspace(-0.25, 1.05, HAND_CH, dtype=np.float64)
    FG, VG = np.meshgrid(fs, vs)
    UG = 1.0 - 2.0 ** (-FG / 12.0)
    YB = (VG - 0.5) * (w_nut + (w_12 - w_nut) * (UG / 0.5))
    pts_h = np.c_[UG.ravel(), YB.ravel(), np.ones(UG.size)]

    cap = cv2.VideoCapture(str(LAB / "clip.mp4"))
    warps = []
    for tr in btracks:
        ok, fr = cap.read()
        if not ok:
            break
        H = np.array(tr["H"], dtype=np.float64)
        p = pts_h @ H.T
        img_pts = (p[:, :2] / p[:, 2:3]).reshape(HAND_CH, HAND_CW, 2).astype(np.float32)
        warps.append(cv2.remap(fr, img_pts[:, :, 0], img_pts[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    cap.release()

    # Per-frame exposure-invariant bare-wood luminance contrast:
    # Bare rosewood shifts by >60 luminance units when camera auto-exposure/zoom changes
    # AND has Cr=140..146 (which falsely triggers skin detectors). Meanwhile, in every frame
    # >=60% of the 12-fret interior (v in 0..0.75) is bare wood, so per-frame p45 is always
    # the exact bare-wood luminance for that frame, while fingers are +60..+150 brighter!
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    y_fb0 = int(round((0.0 - (-0.25)) / 1.30 * (HAND_CH - 1)))
    y_fb1 = int(round((0.75 - (-0.25)) / 1.30 * (HAND_CH - 1)))
    r0 = 3
    r1 = int(round((0.72 - (-0.25)) / 1.30 * HAND_CH))
    hand_maps = []
    full_maps = []
    for w in warps:
        ycc = cv2.cvtColor(w, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_lum = ycc[:, :, 0]
        fb_wood = float(np.percentile(y_lum[y_fb0:y_fb1, :], 45))
        row_bg = np.percentile(y_lum, 45, axis=1, keepdims=True).astype(np.float32)
        # Clamp fretboard rows to fb_wood + 12 so palm/wrist along lower strings cannot pull baseline up
        row_bg[y_fb0:, :] = np.minimum(row_bg[y_fb0:, :], fb_wood + 12.0)
        # Catches both normal and spotlight-blown-out fingers while keeping bare wood near 0.0
        raw_fg = np.clip((y_lum - row_bg - 28.0) / 52.0, 0.0, 1.0)
        # Morphological opening wipes thin shiny fret wires and small inlay dots while keeping fingers solid
        clean_fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k_open)
        fg_full = np.clip(cv2.GaussianBlur(clean_fg, (5, 5), 0), 0.0, 1.0)
        full_maps.append(fg_full.astype(np.float32))

        fg = fg_full[r0:r1, :].copy()
        fg = np.maximum(0.0, fg - np.percentile(fg, 25))
        fg /= float(np.percentile(fg, 98)) + 1e-6
        hand_maps.append(fg.astype(np.float32))

    return {"fps": fps, "tracks": btracks[: len(warps)], "maps": hand_maps, "full_maps": full_maps}


def get_event_hand_patch(hstream: dict, t0: float, t1: float, full: bool = False):
    fps = hstream["fps"]
    btracks = hstream["tracks"]
    maps = hstream["full_maps"] if full else hstream["maps"]
    ia = max(0, min(len(maps) - 1, int(round(t0 * fps))))
    ib = max(ia, min(len(maps) - 1, int(round(t1 * fps))))
    confs = [btracks[k]["conf"] for k in range(ia, ib + 1)]
    l12s = [btracks[k]["L12_px"] for k in range(ia, ib + 1)]
    if float(np.median(confs)) < 0.55 or float(np.median(l12s)) < 115.0:
        return None
    return np.median(np.stack(maps[ia : ib + 1], axis=0), axis=0).astype(np.float32)


def pair_corr_shift(ha: np.ndarray, hb: np.ndarray, max_f: int = 4) -> tuple[float, float, float]:
    za = ha.ravel() - float(ha.mean())
    zb = hb.ravel() - float(hb.mean())
    c0 = float(np.dot(za, zb) / (math.sqrt(float(np.dot(za, za) * np.dot(zb, zb))) + 1e-8))
    best_c, best_dx = c0, 0
    for dx in range(-max_f * PX_PER_FRET, max_f * PX_PER_FRET + 1, 4):
        if dx == 0:
            continue
        s0 = max(0, -dx)
        s1 = min(HAND_CW, HAND_CW - dx)
        d0 = max(0, dx)
        d1 = min(HAND_CW, HAND_CW + dx)
        a_sl = ha[:, s0:s1].ravel()
        b_sl = hb[:, d0:d1].ravel()
        az = a_sl - float(a_sl.mean())
        bz = b_sl - float(b_sl.mean())
        c = float(np.dot(az, bz) / (math.sqrt(float(np.dot(az, az) * np.dot(bz, bz))) + 1e-8))
        if c > best_c:
            best_c = c
            best_dx = dx
    return c0, best_dx / float(PX_PER_FRET), best_c


def score_2d_footprint(fg_full: np.ndarray, v: dict) -> float:
    """
    Direct 2D (fret, string) visual match of candidate voicing `v` against the event's
    bright-finger foreground map `fg_full` (covering all 6 strings + thumb rail):
      - Rewards every fretted (s, f) landing on actual fingers (f - 0.42 behind fret wire)
      - STRONGLY penalizes any claimed finger sitting on bare dark rosewood (`bare_pen`)
      - Rewards covering the actual fretboard hand mass (`coverage`) + hand center-of-mass (`f_com`)
      - Confirms thumb-over presence at E6 top rail when `v["thumb_over"]` is True
    """
    frets = v["frets"]
    thumb = v["thumb_over"]
    hit_vals = []
    is_thumb_flags = []
    fretted_fs = []
    for s, f in enumerate(frets):
        if f is None or f == 0:
            continue
        fretted_fs.append(f)
        if s == 0 and thumb:
            f_pos = max(0.35, f - 0.35)
            cx = int(np.clip(round((f_pos - 0.2) * PX_PER_FRET), 2, HAND_CW - 3))
            ry0 = 0
            ry1 = int(round((0.04 - (-0.25)) / 1.30 * (HAND_CH - 1)))
            patch = fg_full[ry0 : min(HAND_CH, ry1 + 1), max(0, cx - 8) : min(HAND_CW, cx + 9)]
            val = float(np.percentile(patch, 80)) if patch.size else 0.0
            is_thumb_flags.append(True)
        else:
            f_pos = max(0.35, f - 0.42)
            cx = int(np.clip(round((f_pos - 0.2) * PX_PER_FRET), 2, HAND_CW - 3))
            cy = int(np.clip(round((STR_V[s] - (-0.25)) / 1.30 * (HAND_CH - 1)), 2, HAND_CH - 3))
            val = float(fg_full[max(0, cy - 4) : min(HAND_CH, cy + 5), max(0, cx - 6) : min(HAND_CW, cx + 7)].mean())
            is_thumb_flags.append(False)
        hit_vals.append(val)

    # Use v in [0.0..0.68] for coverage/CoM so palm/wrist along bottom edge doesn't skew fret center
    r_a = int(round((0.0 - (-0.25)) / 1.30 * (HAND_CH - 1)))
    r_b = int(round((0.68 - (-0.25)) / 1.30 * (HAND_CH - 1)))
    col_e = fg_full[r_a:r_b, :].mean(axis=0)
    total_mass = float(col_e.sum()) + 1e-6

    if not hit_vals:
        return 0.0

    mean_hit = float(np.mean(hit_vals))
    min_hit = float(np.min(hit_vals))

    # Hard-soft Bare-Wood Penalty: penalize EVERY claimed finger sitting on empty rosewood
    bare_pen = 0.0
    for hv, is_th in zip(hit_vals, is_thumb_flags):
        thr = 0.22 if is_th else 0.28
        if hv < thr:
            bare_pen -= (0.50 if is_th else 0.78) * ((thr - hv) / thr)
    bare_pen = max(-1.75, bare_pen)

    xa = max(0, int(round((min(fretted_fs) - 1.0 - 0.2) * PX_PER_FRET)))
    xb = min(HAND_CW, int(round((max(fretted_fs) + 0.4 - 0.2) * PX_PER_FRET)))
    coverage = float(col_e[xa:xb].sum() / total_mass)

    # Fretboard hand center-of-mass alignment
    f_axis = np.linspace(0.2, 12.2, HAND_CW, dtype=np.float32)
    f_com = float(np.dot(col_e, f_axis) / total_mass)
    com_pen = -0.22 * max(0.0, abs(v["f_mid"] - f_com) - 0.55)

    # Penalize open chords when almost all hand mass is above fret 3.2
    x_f3 = int(round((3.2 - 0.2) * PX_PER_FRET))
    frac_above_3 = float(col_e[x_f3:].sum() / total_mass)
    open_pen = -2.4 if (v["is_open"] and frac_above_3 > 0.70) else 0.0

    # Thumb-over confirmation on top E6 rail (v in [-0.25 .. +0.04])
    th_bonus = 0.0
    if thumb and frets[0] is not None and frets[0] > 0:
        f_t = max(0.35, frets[0] - 0.35)
        cx_t = int(np.clip(round((f_t - 0.2) * PX_PER_FRET), 2, HAND_CW - 3))
        ry0 = 0
        ry1 = int(round((0.04 - (-0.25)) / 1.30 * (HAND_CH - 1)))
        patch = fg_full[ry0 : min(HAND_CH, ry1 + 1), max(0, cx_t - 8) : min(HAND_CW, cx_t + 9)]
        th_val = float(np.percentile(patch, 80)) if patch.size else 0.0
        th_bonus = 0.28 * (th_val - 0.25)

    return 0.65 * mean_hit + 0.40 * min_hit + 0.75 * coverage + bare_pen + com_pen + th_bonus + open_pen


def detect_dum_and_chik_events(gtr_wav: Path):
    """
    Stage 1 — CHIK-First Metronome Tracker & Bass-Line Extractor (v8):
      1. Tracks the unmistakable high-frequency CHIK strums (700..4500 Hz, blazing broadband
         stripes every ~0.55-0.58s, ~103-109 BPM) with `beat_track` on `flux_chik` ONLY.
         Because BOOM valleys are pitch-black in 700..4500 Hz, phase flips are impossible!
      2. Snaps each CHIK (±55 ms) to the exact peak of `flux_chik`, and places each BOOM
         halfway before its CHIK, snapped (±55 ms) to the exact peak of `flux_bass (75..210 Hz)`.
      3. Emits strict alternating BOOM -> CHIK -> BOOM -> CHIK (4 BOOMs + 4 CHIKs per bar),
         allowing a rare off-beat `CHIK` slot to become a `DUM` bass-run note ONLY if its
         700..4500 Hz energy drops below 30% of local CHIK median while bass is strong.
      4. Extracts raw 36-bin/octave CQT bass notes (MIDI 40..54) + 2nd-harmonic-confirmed
         upper-chord peaks (suppressing the 196 Hz dreadnought body-cavity thump).
    """
    y, sr = librosa.load(str(gtr_wav), sr=22050, mono=True)
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    m_bass = (freqs >= 75) & (freqs <= 210)
    m_chik = (freqs >= 700) & (freqs <= 4500)

    S_bass = np.log1p(18.0 * S[m_bass])
    S_chik = np.log1p(18.0 * S[m_chik])

    flux_bass = np.maximum(0.0, np.diff(S_bass, axis=1, prepend=S_bass[:, :1])).mean(axis=0)
    flux_chik = np.maximum(0.0, np.diff(S_chik, axis=1, prepend=S_chik[:, :1])).mean(axis=0)
    flux_bass /= np.percentile(flux_bass, 98) + 1e-6
    flux_chik /= np.percentile(flux_chik, 98) + 1e-6

    e_bass_f = np.sqrt((S[m_bass] ** 2).mean(axis=0))
    e_chik_f = np.sqrt((S[m_chik] ** 2).mean(axis=0))
    e_bass_f /= np.percentile(e_bass_f, 95) + 1e-6
    e_chik_f /= np.percentile(e_chik_f, 95) + 1e-6

    # Step 1: Track ONLY the CHIK pulse (~108 BPM) using ONLY 700..4500 Hz CHIK flux!
    tempo_c, chik_beats = librosa.beat.beat_track(
        onset_envelope=flux_chik, sr=sr, hop_length=hop, start_bpm=108, tightness=120
    )
    tc_raw = librosa.frames_to_time(chik_beats, sr=sr, hop_length=hop)

    # Step 2: Micro-snap each CHIK (±55 ms) to exact peak of flux_chik
    tc = []
    for tg in tc_raw:
        mw = (times >= tg - 0.055) & (times <= tg + 0.055)
        ts = float(times[mw][np.argmax(flux_chik[mw])]) if np.any(mw) else float(tg)
        tc.append(ts)

    # Step 3: Place each BOOM halfway before its CHIK, snapped (±55 ms) to exact peak of flux_bass!
    med_dt = float(np.median(np.diff(tc))) if len(tc) >= 2 else 0.56
    slot_list = []  # list of (t_start, t_end, kind)
    dur_total = len(y) / sr
    for i in range(len(tc)):
        t_prev_c = tc[i - 1] if i > 0 else (tc[0] - med_dt)
        t_mid = 0.5 * (t_prev_c + tc[i])
        if t_mid < 0.02:
            # First CHIK is near t=0.25s with no full preceding BOOM — skip leading pickup CHIK
            # so Bar 1, Beat 1 ALWAYS starts on a full, clean BOOM!
            continue
        mw = (times >= t_mid - 0.055) & (times <= t_mid + 0.055)
        t_b = float(times[mw][np.argmax(flux_bass[mw])]) if np.any(mw) else float(t_mid)
        t_b = min(t_b, tc[i] - 0.12)
        t_next_b = 0.5 * (tc[i] + tc[i + 1]) if (i + 1 < len(tc)) else min(dur_total, tc[i] + 0.5 * med_dt)
        slot_list.append((t_b, tc[i], "DUM"))
        slot_list.append((tc[i], min(dur_total, t_next_b), "CHIK"))

    # High-resolution 36-bin/octave CQT (3 bins per semitone: center of MIDI 40+b is index 3*b + 1)
    fmin_3 = FMIN_HZ * (2.0 ** (-1.0 / 36.0))
    cqt3 = np.abs(
        librosa.cqt(y, sr=sr, hop_length=hop, n_bins=N_BINS * 3, bins_per_octave=36, fmin=fmin_3)
    )
    cqt_times = librosa.frames_to_time(np.arange(cqt3.shape[1]), sr=sr, hop_length=hop)

    # Smooth monotonic camcorder <150 Hz low-end rolloff EQ (E2 ~2.1x tapering smoothly to 1.0x by D#3)
    freqs_3 = librosa.cqt_frequencies(n_bins=N_BINS * 3, fmin=fmin_3, bins_per_octave=36)
    smooth_eq = np.clip((150.0 / np.maximum(freqs_3, 75.0)) ** 0.9, 1.0, 2.2).astype(np.float32)
    cqt3_eq = cqt3 * smooth_eq[:, None]

    cqt1 = cqt3_eq[1::3, :]
    cqt_log = np.log1p(14.0 * cqt1 / (np.percentile(cqt1, 99) + 1e-6))

    N_BASS = 15  # MIDI 40..54 (E2..F#3)
    reg_w = np.ones(N_BASS, dtype=np.float32)
    reg_w[13] = 0.72  # F3
    reg_w[14] = 0.68  # F#3

    attacks = []
    for k, (t0, t1, kind) in enumerate(slot_list):
        mf = (times >= t0 + 0.005) & (times <= min(t1 - 0.005, t0 + 0.15))
        if not np.any(mf):
            idx_c = int(np.argmin(np.abs(times - t0)))
            mf = np.zeros(len(times), dtype=bool)
            mf[idx_c] = True

        eb = float(e_bass_f[mf].mean())
        ec = float(e_chik_f[mf].mean())

        mc = (cqt_times >= t0 + 0.008) & (cqt_times <= min(t1 - 0.005, t0 + 0.19))
        if not np.any(mc):
            idx_q = int(np.argmin(np.abs(cqt_times - t0)))
            log_vec = cqt_log[:, idx_q]
            s3 = cqt3_eq[:, idx_q]
        else:
            log_vec = cqt_log[:, mc].mean(axis=1)
            s3 = cqt3_eq[:, mc].mean(axis=1)

        # Sharp 36-bin/octave local-peak vector mapped to 48 MIDI bins (sidelobe-free!)
        # WITH 2nd-harmonic confirmation in the 165..311 Hz guitar body-resonance band (b=12..23)
        peak_48 = np.zeros(N_BINS, dtype=np.float32)
        noise_3 = float(np.percentile(s3, 45))
        for i3 in range(1, len(s3) - 1):
            if s3[i3] > s3[i3 - 1] and s3[i3] > s3[i3 + 1] and s3[i3] > noise_3:
                b_m = int(round((i3 - 1) / 3.0))
                if 0 <= b_m < N_BINS:
                    amp = float(s3[i3] - noise_3)
                    if 12 <= b_m <= 23 and (b_m + 12) < N_BINS:
                        h2_i = 3 * (b_m + 12) + 1
                        h2_amp = float(max(s3[max(0, h2_i - 1) : min(len(s3), h2_i + 2)]))
                        amp = min(amp, 2.2 * h2_amp + 0.12 * amp)
                    peak_48[b_m] = max(peak_48[b_m], amp)
        if peak_48.max() > 1e-6:
            peak_48 = peak_48 / float(peak_48.max())

        n_poly = int(np.sum(peak_48[12:39] >= 0.25))

        floor_u = float(np.percentile(log_vec[12:], 38))
        spec_clean = np.zeros(N_BINS, dtype=np.float32)
        spec_clean[:12] = np.clip(0.45 * log_vec[:12] + 0.75 * peak_48[:12], 0.0, 2.0)
        spec_clean[12:] = 0.35 * np.maximum(0.0, log_vec[12:] - floor_u) + 0.95 * peak_48[12:]

        # Stage-1 Dedicated Bass Pitch Scoring over MIDI 40..54 (E2..F#3)
        bass_raw = np.zeros(N_BASS, dtype=np.float32)
        for b in range(N_BASS):
            i0 = 3 * b + 1
            f0 = float(max(s3[max(0, i0 - 1) : i0 + 2]))
            h2 = float(max(s3[3 * (b + 12) : 3 * (b + 12) + 3]))
            h3 = float(max(s3[3 * (b + 19) : 3 * (b + 19) + 3]))
            is_pk = (s3[i0] >= s3[max(0, i0 - 2)]) and (s3[i0] >= s3[min(len(s3) - 1, i0 + 2)])
            bass_raw[b] = reg_w[b] * f0 * (1.30 if is_pk else 0.72) * (0.45 + 0.85 * h2 + 0.35 * h3)

        # Missing-fundamental open low E2 (82.4 Hz) discriminator:
        # On 1999 camcorder mics, E2's 82.4 Hz fundamental is rolled off ~20 dB so its 2nd harmonic E3 (164.8 Hz)
        # dominates; distinguish open E2 from fretted E3 via E2's 3rd harmonic B3 (247 Hz) vs E3's 3rd harmonic B4 (494 Hz)!
        if int(np.argmax(bass_raw)) == 12:  # E3
            b3_amp = float(max(s3[3 * 19 : 3 * 19 + 3]))  # MIDI 59 = B3 (3rd harmonic of E2)
            b4_amp = float(max(s3[3 * 31 : 3 * 31 + 3]))  # MIDI 71 = B4 (3rd harmonic of E3)
            if b3_amp >= 0.22 and b3_amp > 1.35 * b4_amp:
                bass_raw[0] = max(bass_raw[0], 1.18 * bass_raw[12])

        b_order = np.argsort(bass_raw)[::-1]
        top1 = float(bass_raw[b_order[0]])
        top2 = float(bass_raw[b_order[1]])
        r12 = top1 / (top2 + 1e-6)
        bass_conf = float(np.clip((r12 - 1.05) / 1.45, 0.0, 1.0) * np.clip(top1 / 0.35, 0.0, 1.0))
        bass_norm = bass_raw / (top1 + 1e-6)
        bass_midi = 40 + int(b_order[0])

        attacks.append({
            "idx": k,
            "t": round(t0, 3),
            "t_end": round(t1, 3),
            "kind": kind,
            "e_chik": round(ec, 3),
            "e_bass": round(eb, 3),
            "n_poly": n_poly,
            "bass_midi": bass_midi,
            "bass_name": midi_to_name(bass_midi),
            "bass_conf": round(bass_conf, 3),
            "bass_r12": round(r12, 2),
            "bass_norm": bass_norm,
            "spec_clean": spec_clean,
            "peak_48": peak_48,
        })

    b_ec = [a["e_chik"] for a in attacks if a["kind"] == "DUM"]
    c_ec = [a["e_chik"] for a in attacks if a["kind"] == "CHIK"]
    n_brighter = sum(1 for k in range(0, len(attacks) - 1, 2) if attacks[k + 1]["e_chik"] > attacks[k]["e_chik"])
    print(
        f"[lab30-v8] CHIK-First Metronome ({float(np.atleast_1d(tempo_c)[0]):.1f} BPM): "
        f"{len(attacks)//2} strict BOOM-CHIK pairs ({len(attacks)} slots) | "
        f"BOOM e_chik={np.mean(b_ec):.3f} vs CHIK e_chik={np.mean(c_ec):.3f} "
        f"({np.mean(c_ec)/(np.mean(b_ec)+1e-6):.2f}x, CHIK brighter on {n_brighter}/{len(attacks)//2})",
        flush=True,
    )
    return attacks


def get_vis_at(tracks: list[dict], t0: float, t1: float) -> dict:
    sub = [tr for tr in tracks if tr.get("vis") and (t0 - 0.12 <= tr["t"] <= t1 + 0.12)]
    if not sub:
        return {"vis": False, "flux": 0.0}
    f_lo = float(np.median([x["f_lo"] for x in sub]))
    f_mid = float(np.median([x["f_mid"] for x in sub]))
    f_hi = float(np.median([x["f_hi"] for x in sub]))
    th_list = [x["f_thumb"] for x in sub if x.get("thumb_over") and x.get("f_thumb") is not None]
    thumb_over = len(th_list) >= max(1, len(sub) * 0.4)
    f_thumb = round(float(np.median(th_list)), 2) if thumb_over else None
    flux = float(np.max([x.get("flux", 0.0) for x in sub]))
    return {
        "vis": True,
        "f_lo": round(f_lo, 2),
        "f_mid": round(f_mid, 2),
        "f_hi": round(f_hi, 2),
        "thumb_over": thumb_over,
        "f_thumb": f_thumb,
        "flux": round(flux, 2),
    }


def group_boom_chik_and_runs(attacks: list[dict], tracks: list[dict], hstream: dict) -> list[dict]:
    events = []
    i = 0
    n = len(attacks)
    while i < n:
        a = attacks[i]
        if a["kind"] == "DUM" and i + 1 < n and attacks[i + 1]["kind"] == "CHIK":
            b = attacks[i + 1]
            dt = b["t"] - a["t"]
            if 0.10 <= dt <= 0.48:
                events.append({
                    "type": "boom_chik",
                    "start": a["t"],
                    "end": b["t_end"],
                    "dum_t": a["t"],
                    "chik_t": b["t"],
                    "dum_bass_midi": a["bass_midi"],
                    "dum_bass_name": a["bass_name"],
                    "dum_bass_conf": a["bass_conf"],
                    "dum_bass_norm": a["bass_norm"],
                    "bass_inherited": False,
                    "dum_spec": a["spec_clean"],
                    "chik_spec": b["spec_clean"],
                    "peak_48": np.maximum(0.6 * a["peak_48"], b["peak_48"]),
                    "vis": get_vis_at(tracks, a["t"], b["t_end"]),
                })
                i += 2
                continue

        if a["kind"] == "DUM":
            j = i
            while j < n and attacks[j]["kind"] == "DUM":
                if j > i and j + 1 < n and attacks[j + 1]["kind"] == "CHIK" and (attacks[j + 1]["t"] - attacks[j]["t"]) <= 0.48:
                    break
                if j > i and (attacks[j]["t"] - attacks[j - 1]["t"]) > 0.50:
                    break
                j += 1
            run_slice = attacks[i:j]
            midis = [x["bass_midi"] for x in run_slice]
            step_changes = sum(1 for k in range(len(midis) - 1) if 1 <= abs(midis[k + 1] - midis[k]) <= 5)
            is_true_run = (len(run_slice) >= 2) and (len(set(midis)) >= 2) and (step_changes >= 1)

            if is_true_run and hstream is not None:
                r_patches = [get_event_hand_patch(hstream, ar["t"], ar["t_end"]) for ar in run_slice]
                valid_rp = [p for p in r_patches if p is not None]
                if len(valid_rp) >= 2:
                    all_still = all(
                        (pair_corr_shift(valid_rp[kp], valid_rp[kp + 1])[0] >= 0.72 and abs(pair_corr_shift(valid_rp[kp], valid_rp[kp + 1])[1]) < 0.45)
                        for kp in range(len(valid_rp) - 1)
                    )
                    held_prev = False
                    if events:
                        pp = get_event_hand_patch(hstream, events[-1]["start"], events[-1]["end"])
                        if pp is not None:
                            c_p, df_p, _ = pair_corr_shift(pp, valid_rp[0])
                            held_prev = c_p >= 0.72 and abs(df_p) < 0.45
                    held_next = False
                    if j < n:
                        pn = get_event_hand_patch(hstream, attacks[j]["t"], attacks[j]["t_end"])
                        if pn is not None:
                            c_n, df_n, _ = pair_corr_shift(valid_rp[-1], pn)
                            held_next = c_n >= 0.72 and abs(df_n) < 0.45
                    if all_still and (held_prev or held_next):
                        is_true_run = False

            if is_true_run:
                for ar in run_slice:
                    events.append({
                        "type": "bass_run",
                        "start": ar["t"],
                        "end": ar["t_end"],
                        "dum_t": ar["t"],
                        "dum_bass_midi": ar["bass_midi"],
                        "dum_bass_name": ar["bass_name"],
                        "dum_bass_conf": ar["bass_conf"],
                        "dum_bass_norm": ar["bass_norm"],
                        "bass_inherited": False,
                        "peak_48": ar["peak_48"],
                        "vis": get_vis_at(tracks, ar["t"], ar["t_end"]),
                    })
                i = j
                continue
            else:
                for ar in run_slice:
                    events.append({
                        "type": "bass_beat",
                        "start": ar["t"],
                        "end": ar["t_end"],
                        "dum_t": ar["t"],
                        "dum_bass_midi": ar["bass_midi"],
                        "dum_bass_name": ar["bass_name"],
                        "dum_bass_conf": ar["bass_conf"],
                        "dum_bass_norm": ar["bass_norm"],
                        "bass_inherited": False,
                        "dum_spec": ar["spec_clean"],
                        "chik_spec": ar["spec_clean"],
                        "peak_48": ar["peak_48"],
                        "vis": get_vis_at(tracks, ar["t"], ar["t_end"]),
                    })
                i = j
                continue

        events.append({
            "type": "chord_stab",
            "start": a["t"],
            "end": a["t_end"],
            "chik_t": a["t"],
            "dum_bass_midi": None,
            "dum_bass_name": None,
            "dum_bass_conf": 0.0,
            "dum_bass_norm": None,
            "bass_inherited": False,
            "dum_spec": a["spec_clean"],
            "chik_spec": a["spec_clean"],
            "peak_48": a["peak_48"],
            "vis": get_vis_at(tracks, a["t"], a["t_end"]),
        })
        i += 1

    # Stage-1 Bass Inheritance: when a CHIK (chord_stab) follows a DUM while the fretting hand
    # stays HELD on the same grip, inherit the bass note from the preceding bass beat!
    n_inh = 0
    for idx in range(1, len(events)):
        ev = events[idx]
        prev = events[idx - 1]
        if ev["type"] == "chord_stab" and prev["dum_bass_midi"] is not None and (ev["start"] - prev["end"]) <= 0.65:
            held = False
            if hstream is not None:
                pa = get_event_hand_patch(hstream, prev["start"], prev["end"])
                pb = get_event_hand_patch(hstream, ev["start"], ev["end"])
                if pa is not None and pb is not None:
                    c0, df, _ = pair_corr_shift(pa, pb, max_f=3)
                    held = (c0 >= 0.68 and abs(df) < 0.45)
                elif pa is None and pb is None and (ev["start"] - prev["end"]) <= 0.40:
                    held = True
            if held:
                ev["dum_bass_midi"] = prev["dum_bass_midi"]
                ev["dum_bass_name"] = prev["dum_bass_name"]
                ev["dum_bass_conf"] = round(0.85 * float(prev["dum_bass_conf"]), 3)
                ev["dum_bass_norm"] = prev["dum_bass_norm"]
                ev["bass_inherited"] = True
                n_inh += 1

    counts = {}
    for ev in events:
        counts[ev["type"]] = counts.get(ev["type"], 0) + 1
    print(f"[lab30-v5] Grouped into {len(events)} events: {counts} (bass inherited on {n_inh} held CHIKs)", flush=True)
    return events


def place_bass_note_visually(midi_n: int, vis: dict) -> tuple[int, int]:
    cands = []
    for s in (0, 1, 2):
        f = midi_n - OPEN_MIDI[s]
        if 0 <= f <= 12:
            if not vis["vis"]:
                pen = abs(f - 3.0) + 0.35 * s
            elif f == 0:
                pen = 0.5 if vis["f_lo"] <= 3.5 else 1.8
            else:
                out = max(0.0, vis["f_lo"] - 0.6 - f) + max(0.0, f - (vis["f_hi"] + 0.6))
                pen = 2.0 * out + 0.35 * abs(f - vis["f_mid"]) + 0.15 * s
            cands.append((pen, s, f))
    if not cands:
        return (0, max(0, min(12, midi_n - 40)))
    cands.sort()
    return cands[0][1], cands[0][2]


def solve_events(events: list[dict], lib: list[dict], hstream: dict):
    V = len(lib)
    A_MAJ_CORE = {
        "A", "A7", "A/C#", "A/E", "A7/G", "A6",
        "D", "D7", "D/F#", "D7/F#", "D/A",
        "E", "E7", "E/G#", "E/B",
        "F#m", "F#m7", "F#7", "Bm", "Bm7", "B7", "Bm/F#",
        "C#m", "C#m7", "C#7", "G",
    }
    A_MAJ_PASSING = {"Bbdim7", "C#dim7", "G#dim7", "Ebdim7"}
    A_MAJ_SCALE_PCS = {9, 11, 1, 2, 4, 6, 8, 7}

    lib_specs = np.stack([v["spec"] for v in lib], axis=0)
    lib_uspecs = np.stack([v["upper_spec"] for v in lib], axis=0)

    chord_ev_idxs = [idx for idx, ev in enumerate(events) if ev["type"] != "bass_run"]
    M = len(chord_ev_idxs)
    scores = np.full((M, V), -9.0, dtype=np.float32)
    diag_info = [None] * M

    patches = [get_event_hand_patch(hstream, events[idx]["start"], events[idx]["end"], full=False) for idx in chord_ev_idxs]
    full_patches = [get_event_hand_patch(hstream, events[idx]["start"], events[idx]["end"], full=True) for idx in chord_ev_idxs]

    for m_i, ev_idx in enumerate(chord_ev_idxs):
        ev = events[ev_idx]
        vis = ev["vis"]
        fg_full = full_patches[m_i]
        pk48 = ev["peak_48"]

        # Pitch-class peak strength from high-res 36-bin/oct peaks (upper strings MIDI 48..76)
        pc_peak = np.zeros(12, dtype=np.float32)
        for b_i in range(8, 37):
            pc_peak[(40 + b_i) % 12] = max(pc_peak[(40 + b_i) % 12], float(pk48[b_i]))
        pc_max = float(pc_peak.max()) + 1e-6

        cspec = ev["chik_spec"]
        c_unit = cspec / (float(np.linalg.norm(cspec)) + 1e-8)
        cos_upper = lib_uspecs @ c_unit
        cos_full = lib_specs @ c_unit

        if ev["type"] == "boom_chik":
            comb = 0.45 * ev["dum_spec"] + 0.55 * ev["chik_spec"]
            comb_unit = comb / (float(np.linalg.norm(comb)) + 1e-8)
            cos_comb = lib_specs @ comb_unit
        else:
            cos_comb = cos_full

        # High-res exact note match + missing/confirmed color-tone scoring!
        note_sc = np.zeros(V, dtype=np.float32)
        for vi, v in enumerate(lib):
            hits = []
            for m_n in v["midis"]:
                b0 = m_n - 40
                h_val = float(pk48[b0]) if 0 <= b0 < N_BINS else 0.0
                if 0 <= b0 + 12 < N_BINS:
                    h_val = max(h_val, 0.70 * float(pk48[b0 + 12]))
                hits.append(h_val)
            mean_n = float(np.mean(hits)) if hits else 0.0
            col_adj = 0.0
            for c_pc in v["color_pcs"]:
                if pc_peak[c_pc] < 0.38 * pc_max:
                    col_adj -= 0.34
                elif pc_peak[c_pc] >= 0.58 * pc_max:
                    col_adj += 0.05
            note_sc[vi] = 0.48 * mean_n + col_adj

        # STAGE 2 BASS-FIRST CONSTRAINT (MIDI 40..54 = E2..F#3):
        # The Stage-1 bass note decides which grips can possibly be played (same grip for DUM + CHIK).
        bass_sc = np.zeros(V, dtype=np.float32)
        bass_gate = np.zeros(V, dtype=np.float32)
        b_conf = float(ev.get("dum_bass_conf") or 0.0)
        b_midi = ev.get("dum_bass_midi")
        if ev["dum_bass_norm"] is not None:
            bnorm = ev["dum_bass_norm"]
            n_bn = len(bnorm)
            for vi, v in enumerate(lib):
                bm = v["bass_midi"]
                prim = float(bnorm[bm - 40]) if 0 <= (bm - 40) < n_bn else 0.0
                fr_alt = 0.0
                for am in v["fretted_alt_bass"]:
                    if 0 <= (am - 40) < n_bn:
                        fr_alt = max(fr_alt, float(bnorm[am - 40]))
                adj_alt = 0.0
                for am in v["alt_bass_midis"]:
                    if 0 <= (am - 40) < n_bn:
                        adj_alt = max(adj_alt, float(bnorm[am - 40]))
                bs = max(prim, 0.90 * fr_alt, 0.76 * adj_alt)
                bass_sc[vi] = bs
                # Hard-soft bass gate: when Stage 1 is confident about the bass note,
                # heavily penalize any voicing that does NOT contain that bass note in-grip!
                if b_conf >= 0.35 and bs < 0.45:
                    bass_gate[vi] = -2.60 * b_conf

        # Direct 2D (fret, string) visual fingertip footprint score + soft fret-zone guard
        vis_sc = np.zeros(V, dtype=np.float32)
        if fg_full is not None:
            for vi, v in enumerate(lib):
                fp = score_2d_footprint(fg_full, v)
                b_tie = 0.0
                if b_midi is not None and (v["bass_midi"] == b_midi or b_midi in v["fretted_alt_bass"]) and vis["vis"]:
                    bf = v["bass_fret"]
                    if bf > 0 and (vis["f_lo"] - 1.0 <= bf <= vis["f_hi"] + 1.5):
                        b_tie = 0.22
                    elif bf == 0 and vis["f_lo"] <= 3.2:
                        b_tie = 0.16
                vis_sc[vi] = 1.45 * fp + b_tie
        elif vis["vis"]:
            flo, fmid, fhi = vis["f_lo"], vis["f_mid"], vis["f_hi"]
            for vi, v in enumerate(lib):
                out_lo = max(0.0, (flo - 0.8) - v["f_min"])
                out_hi = max(0.0, v["f_max"] - (fhi + 1.0))
                vis_sc[vi] = -0.25 * abs(v["f_mid"] - fmid) - 0.55 * (out_lo + out_hi)

        harm_sc = np.array([
            0.22 if v["chord"] in A_MAJ_CORE else (0.10 if v["chord"] in A_MAJ_PASSING else (0.04 if v["root_pc"] in A_MAJ_SCALE_PCS else -0.24))
            for v in lib
        ], dtype=np.float32)
        prior_sc = np.array([v["prior"] for v in lib], dtype=np.float32)

        if ev["type"] == "boom_chik":
            scores[m_i] = 0.45 * cos_upper + 0.28 * cos_comb + 0.95 * bass_sc + bass_gate + note_sc + vis_sc + harm_sc + prior_sc
        else:
            scores[m_i] = 0.45 * cos_full + 0.25 * cos_upper + 0.75 * bass_sc + bass_gate + note_sc + vis_sc + harm_sc + prior_sc

        diag_info[m_i] = {"cos_u": cos_upper, "cos_c": cos_comb, "bass": bass_sc, "vis": vis_sc, "note": note_sc}

    # 1. Global Recurring-Shape Affinity Pooling (across entire 30s)
    raw_scores = scores.copy()
    flat_z = []
    for p in patches:
        if p is None:
            flat_z.append(None)
        else:
            z = p.ravel() - float(p.mean())
            flat_z.append(z / (float(np.linalg.norm(z)) + 1e-8))
    n_pooled = 0
    for m_i in range(M):
        if flat_z[m_i] is None:
            continue
        w_sum = 0.0
        acc = np.zeros(V, dtype=np.float32)
        for m_j in range(M):
            if m_j == m_i or flat_z[m_j] is None:
                continue
            sim = float(np.dot(flat_z[m_i], flat_z[m_j]))
            if sim >= 0.78:
                w = (sim - 0.74) / 0.26
                acc += w * raw_scores[m_j]
                w_sum += w
        if w_sum > 0.0:
            scores[m_i] = 0.72 * raw_scores[m_i] + 0.28 * (acc / w_sum)
            n_pooled += 1
    print(f"[lab30-v4] Global recurring-shape pooling anchored {n_pooled}/{M} chord events", flush=True)

    # 2. Precompute V x V transposition table for rigid slides k in [-4..+4]
    f_mids = np.array([v["f_mid"] for v in lib], dtype=np.float32)
    f_mid_diff = f_mids[None, :] - f_mids[:, None]
    shift_match = {}
    for k_sh in (-4, -3, -2, -1, 1, 2, 3, 4):
        mat = np.zeros((V, V), dtype=np.bool_)
        for v1_i, v1 in enumerate(lib):
            if v1["is_open"]:
                continue
            f1 = v1["frets"]
            for v2_i, v2 in enumerate(lib):
                if v2["is_open"]:
                    continue
                f2 = v2["frets"]
                exact = True
                n_fr = 0
                for s_i in range(6):
                    a_f, b_f = f1[s_i], f2[s_i]
                    if (a_f is None) != (b_f is None):
                        exact = False
                        break
                    if a_f is not None:
                        if a_f == 0 or b_f == 0 or (b_f - a_f) != k_sh:
                            exact = False
                            break
                        n_fr += 1
                if exact and n_fr >= 3:
                    mat[v1_i, v2_i] = True
                elif (
                    v1["thumb_over"] == v2["thumb_over"]
                    and (v2["f_min"] - v1["f_min"]) == k_sh
                    and abs((v2["f_max"] - v1["f_max"]) - k_sh) <= 1
                ):
                    mat[v1_i, v2_i] = True
        shift_match[k_sh] = mat

    # 3. Full M x V x V Transition-Matrix Viterbi driven by 25-fps Hold / Slide / Change
    dp = np.zeros((M, V), dtype=np.float32)
    back = np.zeros((M, V), dtype=np.int32)
    motion_tags = ["START"] * M
    dp[0] = scores[0]
    eye_v = np.eye(V, dtype=np.bool_)
    n_hold, n_slide, n_chg = 0, 0, 0

    for m in range(1, M):
        ev_p = events[chord_ev_idxs[m - 1]]
        ev_c = events[chord_ev_idxs[m]]
        pa, pb = patches[m - 1], patches[m]
        same_bass = ev_p["dum_bass_midi"] is not None and ev_p["dum_bass_midi"] == ev_c["dum_bass_midi"]

        trans_mat = np.zeros((V, V), dtype=np.float32)
        if pa is not None and pb is not None:
            c0, df, cb = pair_corr_shift(pa, pb, max_f=4)
            k_int = int(round(df))
            if c0 >= 0.70 and abs(df) < 0.45:
                stay_bonus = 0.90 + 0.25 * min(1.0, (c0 - 0.70) / 0.20)
                trans_mat[eye_v] = stay_bonus
                motion_tags[m] = f"HOLD ({int(c0*100)}%)"
                n_hold += 1
            elif cb >= 0.60 and 1 <= abs(k_int) <= 4 and abs(df - k_int) <= 0.35:
                trans_mat[np.abs(f_mid_diff - float(k_int)) <= 0.85] = 0.22
                trans_mat[shift_match[k_int]] = 0.55
                trans_mat[eye_v] = -0.35
                motion_tags[m] = f"SLIDE {k_int:+d}f ({int(cb*100)}%)"
                n_slide += 1
            else:
                if abs(df) >= 0.80:
                    trans_mat[eye_v] = -0.20
                    trans_mat[np.abs(f_mid_diff - float(df)) <= 1.2] = 0.12
                else:
                    trans_mat[eye_v] = 0.08 if c0 >= 0.55 else -0.05
                motion_tags[m] = f"CHANGE ({df:+.1f}f)"
                n_chg += 1
        else:
            trans_mat[eye_v] = 0.26 if same_bass else 0.14
            motion_tags[m] = "WIDE"

        cand = dp[m - 1][:, None] + trans_mat
        best_prev = np.argmax(cand, axis=0).astype(np.int32)
        dp[m] = scores[m] + cand[best_prev, np.arange(V)]
        back[m] = best_prev

    print(f"[lab30-v5] 25fps Viterbi transitions: HOLD={n_hold}, SLIDE={n_slide}, CHANGE={n_chg}", flush=True)

    chosen = np.zeros(M, dtype=np.int32)
    st = int(np.argmax(dp[-1]))
    for m in range(M - 1, -1, -1):
        chosen[m] = st
        st = int(back[m, st])

    out_events = []
    bass_line = []
    m_ptr = 0
    for ev_idx, ev in enumerate(events):
        site_t0 = round(57.0 + ev["start"], 2)
        site_t1 = round(57.0 + ev["end"], 2)
        b_midi = ev.get("dum_bass_midi")
        b_conf = float(ev.get("dum_bass_conf") or 0.0)
        b_inh = bool(ev.get("bass_inherited", False))
        if ev["type"] == "bass_run":
            s_idx, f_val = place_bass_note_visually(b_midi, ev["vis"])
            frets = [None] * 6
            frets[s_idx] = f_val
            bass_line.append({
                "t": ev["start"],
                "site_t": site_t0,
                "note": ev["dum_bass_name"],
                "midi": b_midi,
                "conf": round(b_conf, 2),
                "string": STR_NAMES[s_idx],
                "fret": f_val,
                "role": "walk",
            })
            out_events.append({
                "id": ev_idx + 1,
                "type": "bass_run",
                "t": ev["start"],
                "t_end": ev["end"],
                "site_t": site_t0,
                "site_t_end": site_t1,
                "chord": f"→{NOTE_NAMES[b_midi % 12]}",
                "bass_note": ev["dum_bass_name"],
                "bass_conf": round(b_conf, 2),
                "bass_role": "walk",
                "frets": frets,
                "thumb_over": False,
                "vis": ev["vis"],
                "motion": "RUN",
                "reason": f"Bass run {ev['dum_bass_name']} ({STR_NAMES[s_idx]} fret {f_val})",
            })
        else:
            vi = int(chosen[m_ptr])
            v = lib[vi]
            dg = diag_info[m_ptr]
            order = np.argsort(scores[m_ptr])[::-1]
            alts = []
            for oi in order:
                if int(oi) == vi:
                    continue
                cand = lib[int(oi)]
                if cand["frets"] == v["frets"]:
                    continue
                alts.append({"chord": cand["chord"], "frets": cand["frets"], "thumb_over": cand["thumb_over"], "score": round(float(scores[m_ptr, oi]), 2)})
                if len(alts) >= 2:
                    break
            # Determine exact bass role relative to chosen grip
            b_role = "none"
            if b_midi is not None:
                if b_inh:
                    b_role = "held"
                elif v["bass_midi"] == b_midi:
                    b_role = "root"
                elif b_midi in v["fretted_alt_bass"]:
                    b_role = "alt5-grip"
                elif b_midi in v["alt_bass_midis"]:
                    b_role = "alt5"
                else:
                    b_role = "soft"
                if not b_inh:
                    bs_i, bf_v = place_bass_note_visually(b_midi, ev["vis"])
                    bass_line.append({
                        "t": ev["start"],
                        "site_t": site_t0,
                        "note": ev["dum_bass_name"],
                        "midi": b_midi,
                        "conf": round(b_conf, 2),
                        "string": STR_NAMES[bs_i],
                        "fret": bf_v,
                        "role": b_role,
                        "chord": v["chord"],
                    })
            out_events.append({
                "id": ev_idx + 1,
                "type": ev["type"],
                "t": ev["start"],
                "t_end": ev["end"],
                "site_t": site_t0,
                "site_t_end": site_t1,
                "dum_t": ev.get("dum_t"),
                "chik_t": ev.get("chik_t"),
                "dum_bass": ev.get("dum_bass_name"),
                "bass_conf": round(b_conf, 2),
                "bass_role": b_role,
                "chord": v["chord"],
                "frets": list(v["frets"]),
                "thumb_over": bool(v["thumb_over"]),
                "style": v["style"],
                "motion": motion_tags[m_ptr],
                "scores": {
                    "chik_cos": round(float(dg["cos_u"][vi]), 2),
                    "comb_cos": round(float(dg["cos_c"][vi]), 2),
                    "bass_match": round(float(dg["bass"][vi]), 2),
                    "vis_score": round(float(dg["vis"][vi]), 2),
                    "total": round(float(scores[m_ptr, vi]), 2),
                },
                "alts": alts,
                "vis": ev["vis"],
            })
            m_ptr += 1

    return out_events, bass_line


def fmt_frets(frets, thumb):
    return " ".join("x" if f is None else (f"T{f}" if s == 0 and thumb else str(f)) for s, f in enumerate(frets))


def save_voicings_audit(out_events: list[dict], tracks: list[dict]):
    changes = []
    prev_key = None
    for ev in out_events:
        k = (ev["type"], ev["chord"], tuple(ev["frets"]))
        if k != prev_key:
            changes.append(ev)
            prev_key = k
    if len(changes) > 12:
        idxs = np.linspace(0, len(changes) - 1, 12, dtype=int)
        picked = [changes[i] for i in idxs]
    else:
        picked = changes

    cap = cv2.VideoCapture(str(LAB / "clip.mp4"))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    rows = []
    for ev in picked:
        pt = 0.5 * (ev["t"] + ev["t_end"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(pt * vid_fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        tr = min(tracks, key=lambda x: abs(x["t"] - pt))
        w_nut, w_12 = 0.0670, 0.0830
        u_of = lambda f: 1.0 - (2.0 ** (-f / 12.0))
        pl = lambda u, v: (u, (v - 0.5) * (w_nut + (w_12 - w_nut) * (u / 0.5)))
        corners_uv = np.float32([pl(0.0, 0.0), pl(0.0, 1.0), pl(0.5, 0.0), pl(0.5, 1.0)])
        q = np.array(tr.get("corners") or tr["quad"], dtype=np.float32)
        Hc = cv2.getPerspectiveTransform(corners_uv, q)

        for fn in range(15):
            u = u_of(fn)
            px_t, py_t = pl(u, -0.02)
            px_b, py_b = pl(u, 1.02)
            pT = Hc @ np.array([px_t, py_t, 1.0]); pT /= pT[2]
            pB = Hc @ np.array([px_b, py_b, 1.0]); pB /= pB[2]
            col = (0, 0, 255) if fn == 0 else ((0, 240, 255) if fn in (3, 5, 7, 9, 12) else (220, 200, 120))
            if -15 <= pT[0] <= W + 15:
                cv2.line(fr, (int(round(pT[0])), int(round(pT[1]))), (int(round(pB[0])), int(round(pB[1]))), col, 2 if fn == 0 else 1, cv2.LINE_AA)
                if fn in (0, 3, 5, 7, 9, 12):
                    lx, ly = pl(u, -0.45)
                    pL = Hc @ np.array([lx, ly, 1.0]); pL /= pL[2]
                    cv2.putText(fr, str(fn), (int(round(pL[0])) - 5, max(14, int(round(pL[1])))), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        crop = fr[int(H * 0.24):int(H * 0.92), int(W * 0.16):W]
        left = cv2.resize(crop, (320, 178))

        panel = np.full((178, 430, 3), (16, 20, 28), dtype=np.uint8)
        st = ev["site_t"]
        t_str = f"{int(st)//60:02d}:{st%60:04.1f}"
        fstr = fmt_frets(ev["frets"], ev.get("thumb_over", False))
        tag = ev["type"].upper()
        cv2.putText(panel, f"{t_str} [{tag}]  {ev['chord']}  ({fstr})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (110, 255, 165), 1, cv2.LINE_AA)

        vis = ev["vis"]
        mtag = ev.get("motion", "")
        vtxt = (f"Vision: [{vis['f_lo']:.1f}..{vis['f_hi']:.1f}]" + (f" T@{vis['f_thumb']:.1f}" if vis.get("thumb_over") else "") + f" · {mtag}") if vis.get("vis") else f"Vision: wide-shot · {mtag}"
        cv2.putText(panel, vtxt, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (150, 220, 255), 1, cv2.LINE_AA)

        if ev["type"] != "bass_run":
            sc = ev["scores"]
            brole = ev.get("bass_role", "")
            dum_txt = f"S1 Bass: {ev.get('dum_bass') or '-'} [{brole}] ({int(sc['bass_match']*100)}%) · CHIK: {int(sc['chik_cos']*100)}%"
            cv2.putText(panel, dum_txt, (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 215, 130), 1, cv2.LINE_AA)
            cv2.putText(panel, f"Grip: {ev['style']} (total={sc['total']:.2f})", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 232), 1, cv2.LINE_AA)
            alt_s = "  |  ".join(f"{a['chord']} ({fmt_frets(a['frets'], a['thumb_over'])})" for a in ev.get("alts", []))
            cv2.putText(panel, f"Alts: {alt_s[:58]}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (155, 165, 180), 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, ev.get("reason", ""), (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 200, 120), 1, cv2.LINE_AA)

        rows.append(np.hstack([left, panel]))

    cap.release()
    if rows:
        half = (len(rows) + 1) // 2
        c1 = np.vstack(rows[:half])
        c2 = np.vstack(rows[half:]) if len(rows) > half else np.zeros_like(c1)
        if c2.shape[0] < c1.shape[0]:
            pad = np.zeros((c1.shape[0] - c2.shape[0], c2.shape[1], 3), dtype=np.uint8)
            c2 = np.vstack([c2, pad])
        out_p = SCRATCH / "lab_30s_voicings_audit_v2.jpg"
        cv2.imwrite(str(out_p), np.hstack([c1, c2]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"[lab30-v5] Saved voicings audit sheet: {out_p}", flush=True)


def main():
    t0 = time.time()
    gtr_wav = LAB / "guitar_clean.wav"
    tracks = json.loads((LAB / "vision_tracks.json").read_text())
    (LAB / "vision_tracks_v2.json").write_text(json.dumps(tracks, indent=2))
    hstream = build_hand_stream_25fps()

    lib = build_acoustic_rhythm_library()
    print(f"[lab30-v5] Built acoustic rhythm library: {len(lib)} voicings", flush=True)
    attacks = detect_dum_and_chik_events(gtr_wav)
    events = group_boom_chik_and_runs(attacks, tracks, hstream)
    out_events, bass_line = solve_events(events, lib, hstream)

    (LAB / "lab_transcription_v2.json").write_text(
        json.dumps({"site_start": 57.0, "duration": 30.0, "bass_line": bass_line, "events": out_events}, indent=2)
    )
    save_voicings_audit(out_events, tracks)

    print(f"\n=== 30-Second Lab v5 Bass-First Timeline (00:57.0 .. 01:27.0) [{len(out_events)} events, {len(bass_line)} bass notes, {time.time()-t0:.1f}s] ===")
    for ev in out_events:
        st = ev["site_t"]
        t_str = f"{int(st)//60:02d}:{st%60:04.1f}"
        fstr = fmt_frets(ev["frets"], ev.get("thumb_over", False))
        vis = ev["vis"]
        vstr = f"[{vis['f_lo']:.1f}..{vis['f_hi']:.1f}]" + (f" T@{vis['f_thumb']:.1f}" if vis.get("thumb_over") else "") if vis.get("vis") else "wide"
        mtag = ev.get("motion", "")
        if ev["type"] == "bass_run":
            print(f"  {t_str}  BASS-RUN   {ev['chord']:6s} ({fstr:15s}) | bass={ev['bass_note']:3s} (c={ev['bass_conf']:.2f}) | {mtag:16s} | vis={vstr}")
        else:
            sc = ev["scores"]
            bstr = f"{str(ev.get('dum_bass') or '-'):3s}[{ev.get('bass_role',''):9s}]"
            print(f"  {t_str}  {ev['type']:9s}  {ev['chord']:6s} ({fstr:15s}) | bass={bstr} ({int(sc['bass_match']*100):3d}%) chik={int(sc['chik_cos']*100):2d}% | {mtag:16s} | vis={vstr}")


if __name__ == "__main__":
    main()
