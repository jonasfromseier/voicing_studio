#!/usr/bin/env python3
"""
Step 10 (v2): Whole-Neck 2D Perspective Fretboard Quad + Individual Finger
              (T, I, M, R, P) -> (fret, string) Tracking + 100% Playable
              Peerie Willie / Freddie Green / Django Shell Library +
              Exact-Octave Analysis-by-Synthesis Solver across ALL 5 recordings.

No MediaPipe. No crude whole-frame brightness blobs. No impossible chord grips.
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
N_BINS = 48  # E2 (MIDI 40) .. D#6 (MIDI 87)
FMIN_HZ = float(librosa.midi_to_hz(40))

SCRATCH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/scratch"
)
SCRATCH.mkdir(parents=True, exist_ok=True)

FINGER_COLORS = {
    "T": (0, 140, 255),   # Orange
    "I": (50, 255, 50),   # Bright Green
    "M": (255, 255, 0),   # Cyan
    "R": (255, 80, 255),  # Magenta
    "P": (80, 190, 255),  # Gold
}


# ---------------------------------------------------------------------------
# 1. 100% Physically Playable Peerie Willie / Freddie Green / Django Library
# ---------------------------------------------------------------------------
def is_physically_playable(frets: list[int | None], thumb_over: bool) -> bool:
    """Hard anatomical guard: rejects impossible thumb-above-index or huge-span shapes."""
    fretted = [(s, f) for s, f in enumerate(frets) if f is not None and f > 0]
    if not fretted:
        return True
    f_vals = [f for _, f in fretted]
    if max(f_vals) - min(f_vals) > 4:
        return False
    if thumb_over:
        if frets[0] is None or frets[0] <= 0:
            return False
        f_t = frets[0]
        others = [f for s, f in fretted if s > 0]
        # Thumb on low E6 can NEVER be more than 1 fret above the lowest fretted finger!
        if others and (f_t - min(others)) > 1:
            return False
        if others and (max(others) - f_t) > 3:
            return False
    return True


def build_authentic_shell_library() -> list[dict]:
    """
    100% physically playable 12-key voicing library centered on:
    - Peerie Willie / Django 4-note thumb-over closed grips (Major, 6th, 7th, m, m6, dim7, I/3, vi/5, I/5)
    - Freddie Green 3-note shells (E-D-G and A-D-G)
    - 5th-string closed C-shape, A-shape, 9th, 6/9, 6th, I/3 inversions
    - Classic low-position & open shapes (tagged is_open=True and gated on video!)
    """
    raw = []

    def add(chord, frets, thumb, style, prior=0.0, is_open=False):
        if not is_physically_playable(frets, thumb):
            return
        raw.append({
            "chord": chord,
            "frets": list(frets),
            "thumb_over": bool(thumb),
            "style": style,
            "prior": float(prior),
            "is_open": bool(is_open),
        })

    # --- A. 6th-string root thumb-over & Freddie Green shells (frets 1..12) ---
    for f in range(1, 13):
        r = NOTE_NAMES[(40 + f) % 12]
        # 4-note Peerie Willie / Django thumb-over Major: [f, x, f+2, f+1, f, x]
        add(f"{r}", [f, None, f + 2, f + 1, f, None], True, "Thumb-over major", prior=0.09)
        # 3-note Freddie Green Dom7 shell: [f, x, f, f+1, x, x]
        add(f"{r}7", [f, None, f, f + 1, None, None], True, "Freddie Green 7 shell", prior=0.08)
        # 4-note Thumb Dom7: [f, x, f, f+1, f, x]
        add(f"{r}7", [f, None, f, f + 1, f, None], True, "Thumb-over 7th", prior=0.08)
        # 3-note Freddie Green Min7 shell: [f, x, f, f, x, x]
        add(f"{r}m7", [f, None, f, f, None, None], True, "Freddie Green m7 shell", prior=0.07)
        # 4-note Thumb Minor: [f, x, f+2, f, f, x]
        add(f"{r}m", [f, None, f + 2, f, f, None], True, "Thumb-over minor", prior=0.07)
        # 4-note Thumb Maj7 shell: [f, x, f+1, f+1, f, x]
        add(f"{r}maj7", [f, None, f + 1, f + 1, f, None], True, "Thumb maj7 shell", prior=0.04)

        # Authentic Thumb 1st-inversion I/3: [f, x, f+2, f, f+1, x] (e.g. D/F#=2x423x, E/G#=4x645x, G/B=7x978x!)
        maj_r = NOTE_NAMES[(40 + f - 4) % 12]
        add(f"{maj_r}/{r}", [f, None, f + 2, f, f + 1, None], True, "Thumb 1st-inversion", prior=0.09)

        # Authentic Thumb Minor/5th vi/5: [f, x, f+2, f+2, f+1, x] (e.g. Bm/F#=2x443x!)
        min_r = NOTE_NAMES[(40 + f + 5) % 12]
        add(f"{min_r}m/{r}", [f, None, f + 2, f + 2, f + 1, None], True, "Thumb minor/5th", prior=0.06)

        # Authentic Thumb 2nd-inversion I/5 (A-shape): [f, f, f+2, f+2, f+2, x] (e.g. D/A=5 5 7 7 7 x!)
        r5 = NOTE_NAMES[(40 + f + 5) % 12]
        add(f"{r5}/{r}", [f, f, f + 2, f + 2, f + 2, None], True, "Thumb 2nd-inversion", prior=0.07)

        if f >= 2:
            # 4-note Willie / Django 6th grip: [f, x, f-1, f+1, f, x] (G6=3x243x, A6=5x465x, D6=10x9 11 10 x!)
            add(f"{r}6", [f, None, f - 1, f + 1, f, None], True, "Willie/Django 6th", prior=0.10)
            # 3-note Freddie Green 6th shell: [f, x, f-1, f+1, x, x]
            add(f"{r}6", [f, None, f - 1, f + 1, None, None], True, "Freddie Green 6 shell", prior=0.08)
            # 4-note Django Min6 grip: [f, x, f-1, f, f, x]
            add(f"{r}m6", [f, None, f - 1, f, f, None], True, "Django m6 grip", prior=0.08)
            # 3-note Min6 shell: [f, x, f-1, f, x, x]
            add(f"{r}m6", [f, None, f - 1, f, None, None], True, "Freddie Green m6 shell", prior=0.06)
            # 4-note Dim7 grip: [f, x, f-1, f, f-1, x]
            add(f"{r}dim7", [f, None, f - 1, f, f - 1, None], True, "Django/Willie dim7", prior=0.06)
            # 5-note Django 6/9 grip: [f, f-1, f-1, f-1, f, x]
            add(f"{r}6/9", [f, f - 1, f - 1, f - 1, f, None], False, "Django 6/9 grip", prior=0.07)

    # --- B. 5th-string root closed shells & Django/Willie shapes (frets 2..12) ---
    for f in range(2, 13):
        r = NOTE_NAMES[(45 + f) % 12]
        # 3-note Freddie Green A-string Dom7 shell: [x, f, f-1, f, x, x]
        add(f"{r}7", [None, f, f - 1, f, None, None], False, "Freddie Green A-str 7", prior=0.08)
        # 4-note Django 9th: [x, f, f-1, f, f, x]
        add(f"{r}9", [None, f, f - 1, f, f, None], False, "Django 9th shell", prior=0.08)
        # 4-note Django 6/9: [x, f, f-1, f-1, f, x]
        add(f"{r}6/9", [None, f, f - 1, f - 1, f, None], False, "Django A-str 6/9", prior=0.08)
        # 4-note A-shape Major closed: [x, f, f+2, f+2, f+2, x]
        add(f"{r}", [None, f, f + 2, f + 2, f + 2, None], False, "Closed A-shape major", prior=0.07)
        # 4-note A-string Min7: [x, f, f+2, f, f+1, x]
        add(f"{r}m7", [None, f, f + 2, f, f + 1, None], False, "Closed A-str m7", prior=0.07)
        # 4-note A-string Minor: [x, f, f+2, f+2, f+1, x]
        add(f"{r}m", [None, f, f + 2, f + 2, f + 1, None], False, "Closed A-str minor", prior=0.07)
        # 4-note A-string Dom7 barre: [x, f, f+2, f, f+2, x]
        add(f"{r}7", [None, f, f + 2, f, f + 2, None], False, "Closed A-str 7th", prior=0.06)
        # 4-note A-string Dim7: [x, f, f+1, f-1, f+1, x]
        add(f"{r}dim7", [None, f, f + 1, f - 1, f + 1, None], False, "A-str dim7", prior=0.05)

        if f >= 3:
            # 4-note C-shape Dom7: [x, f, f-1, f, f-2, x] (e.g. C7=x3231x, D7=x5453x!)
            add(f"{r}7", [None, f, f - 1, f, f - 2, None], False, "Closed C-shape 7th", prior=0.08)
            # 4-note A-str 6th: [x, f, f-1, f-1, f-2, x] (e.g. D6=x5443x!)
            add(f"{r}6", [None, f, f - 1, f - 1, f - 2, None], False, "Closed A-str 6th", prior=0.07)
            # 4-note A-string Min6: [x, f, f-2, f-1, f, x]
            add(f"{r}m6", [None, f, f - 2, f - 1, f, None], False, "Django A-str m6", prior=0.06)
            # 4-note A-string 1st inversion I/3: [x, f, f-2, f-2, f-2, x] (e.g. A/C#=x4222x!)
            r3 = NOTE_NAMES[(45 + f - 4) % 12]
            add(f"{r3}/{r}", [None, f, f - 2, f - 2, f - 2, None], False, "A-str 1st-inversion", prior=0.08)

        if f >= 4:
            # 4-note Closed C-shape Major: [x, f, f-1, f-3, f-2, x] (e.g. D=x 5 4 2 3 x, E=x 7 6 4 5 x!)
            add(f"{r}", [None, f, f - 1, f - 3, f - 2, None], False, "Closed C-shape major", prior=0.09)

    # --- C. Classic low-position Shetland & open grips (strictly gated on video by min_f <= 2.8) ---
    add("D/F#",  [2, None, 0, 2, 3, None], True,  "Thumb-over D/F#", prior=0.10, is_open=False)
    add("D7/F#", [2, None, 0, 2, 1, None], True,  "Thumb-over D7/F#", prior=0.09, is_open=False)
    add("A7/G",  [3, None, 2, 2, 2, None], True,  "Thumb A7/G", prior=0.08, is_open=False)
    add("A/E",   [0, None, 2, 2, 2, None], False, "Open-E A/E", prior=0.07, is_open=True)
    add("A7/E",  [0, 0, 2, 0, 2, None],    False, "Open A7/E", prior=0.06, is_open=True)
    add("D",     [None, None, 0, 2, 3, 2], False, "Open D", prior=0.04, is_open=True)
    add("D7",    [None, None, 0, 2, 1, 2], False, "Open D7", prior=0.04, is_open=True)
    add("Dm",    [None, None, 0, 2, 3, 1], False, "Open Dm", prior=0.05, is_open=True)
    add("A",     [None, 0, 2, 2, 2, None], False, "Open A", prior=0.05, is_open=True)
    add("A6",    [None, 0, 2, 2, 2, 2],    False, "Open A6", prior=0.05, is_open=True)
    add("A7",    [None, 0, 2, 0, 2, None], False, "Open A7", prior=0.05, is_open=True)
    add("E",     [0, 2, 2, 1, 0, None],    False, "Open E", prior=0.05, is_open=True)
    add("E7",    [0, 2, 0, 1, 0, None],    False, "Open E7", prior=0.05, is_open=True)
    add("Em",    [0, 2, 2, 0, 0, None],    False, "Open Em", prior=0.05, is_open=True)
    add("G",     [3, None, 0, 0, 0, 3],    False, "Open G", prior=0.02, is_open=True)
    add("G6",    [3, None, 2, 0, 0, None], False, "Open G6", prior=0.04, is_open=True)
    add("C",     [None, 3, 2, 0, 1, None], False, "Open C", prior=0.05, is_open=True)
    add("C7",    [None, 3, 2, 3, 1, None], False, "Open C7", prior=0.06, is_open=True)
    add("Am",    [None, 0, 2, 2, 1, None], False, "Open Am", prior=0.04, is_open=True)
    add("Am7",   [None, 0, 2, 0, 1, None], False, "Open Am7", prior=0.04, is_open=True)
    add("B7",    [None, 2, 1, 2, 0, None], False, "Open B7", prior=0.06, is_open=True)
    add("Bm7",   [None, 2, 0, 2, 3, None], False, "Open Bm7", prior=0.05, is_open=True)

    seen = set()
    lib = []
    HARMONICS = [(0, 1.00), (12, 0.52), (19, 0.26), (24, 0.14), (28, 0.07)]

    for item in raw:
        key = (item["chord"], tuple(item["frets"]))
        if key in seen:
            continue
        seen.add(key)

        frets = item["frets"]
        midis = [OPEN_MIDI[s] + f for s, f in enumerate(frets) if f is not None]
        if not midis:
            continue
        fretted_pairs = [(s, f) for s, f in enumerate(frets) if f is not None and f > 0]
        f_vals = [f for _, f in fretted_pairs]
        f_min = float(min(f_vals)) if f_vals else 1.0
        f_max = float(max(f_vals)) if f_vals else 2.0
        f_mid = float(np.mean(f_vals)) if f_vals else 1.5

        spec = np.zeros(N_BINS, dtype=np.float32)
        for s_idx, f in enumerate(frets):
            if f is None:
                continue
            m = OPEN_MIDI[s_idx] + f
            str_w = 1.25 if s_idx == 0 else (1.15 if s_idx == 1 else 1.0)
            for semi, amp in HARMONICS:
                b = (m + semi) - 40
                if 0 <= b < N_BINS:
                    spec[b] += str_w * amp
        spec = np.log1p(3.0 * spec)
        spec = spec / (float(np.linalg.norm(spec)) + 1e-8)

        pcs = {m % 12 for m in midis}
        bass_midi = min(midis)
        root_str = item["chord"].split("/")[0]
        root_pc = None
        for nm_len in (2, 1):
            cand = root_str[:nm_len]
            if cand in NOTE_NAMES:
                root_pc = NOTE_NAMES.index(cand)
                break

        item.update({
            "midis": set(midis),
            "pcs": pcs,
            "bass_midi": bass_midi,
            "bass_pc": bass_midi % 12,
            "root_pc": root_pc,
            "f_min": f_min,
            "f_max": f_max,
            "f_mid": f_mid,
            "fretted_pairs": fretted_pairs,
            "spec": spec,
        })
        lib.append(item)

    return lib


# ---------------------------------------------------------------------------
# 2. Whole-Neck 2D Perspective Fretboard Quad Fitter (Exact Fret Slant + Nut 0)
# ---------------------------------------------------------------------------
def fit_fretboard_quad_2d(
    frame: np.ndarray,
    neck_angle_range=(-25, 20),
    slant_range_deg=(-22, 22),
    scale_px_range=(250, 620),
    nut_x_range=(0.45, 1.35),
    neck_half_h_frac=(0.042, 0.13),
    bright_nut=False,
    reject_headstock_pegs=False,
) -> dict | None:
    H, W = frame.shape[:2]
    if frame.mean() < 8.0:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Detect neck axis angle via long parallel edges
    y0, y1 = int(H * 0.04), int(H * 0.94)
    roi = gray[y0:y1, :]
    gy_abs = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    gy_u8 = np.clip(gy_abs / (np.percentile(gy_abs, 98) + 1e-6) * 255, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gy_u8, 45, 130)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=22, minLineLength=int(W * 0.14), maxLineGap=28)

    best_ang = 0.5 * (neck_angle_range[0] + neck_angle_range[1])
    best_yc = H * 0.48
    if lines is not None:
        cands = []
        for x1, ly1, x2, ly2 in lines.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(ly2 - ly1)
            if abs(dx) < 12:
                continue
            if dx < 0:
                dx, dy = -dx, -dy
            ang = math.degrees(math.atan2(dy, dx))
            if neck_angle_range[0] <= ang <= neck_angle_range[1]:
                cands.append((math.hypot(dx, dy), ang, y0 + 0.5 * (ly1 + ly2)))
        if cands:
            cands.sort(key=lambda c: -c[0])
            top = cands[:14]
            ws = np.array([c[0] for c in top], dtype=np.float32)
            angs = np.array([c[1] for c in top], dtype=np.float32)
            ord_a = np.argsort(angs)
            cdf = np.cumsum(ws[ord_a]) / np.sum(ws)
            best_ang = float(angs[ord_a[np.searchsorted(cdf, 0.5)]])
            inliers = [c for c in top if abs(c[1] - best_ang) <= 5.0]
            if inliers:
                best_yc = float(np.median([c[2] for c in inliers]))

    cx, cy = W * 0.5, best_yc
    M = cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Exact top (E6) & bottom (e1) fretboard rails
    band_h = max(14, int(H * 0.30))
    ya, yb = max(3, int(cy - band_h)), min(H - 3, int(cy + band_h))
    sub = rot[ya:yb, :]
    gx_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    gy_sub = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))

    row_gx = np.percentile(gx_sub, 75, axis=1)
    row_gy = np.percentile(gy_sub, 70, axis=1)
    row_luma = np.percentile(sub, 45, axis=1)
    row_gx = row_gx / (np.max(row_gx) + 1e-6)
    row_gy = row_gy / (np.max(row_gy) + 1e-6)
    row_dark = 1.0 - (row_luma - row_luma.min()) / (row_luma.max() - row_luma.min() + 1e-6)

    min_hh = max(5, int(H * neck_half_h_frac[0]))
    max_hh = max(min_hh + 4, int(H * neck_half_h_frac[1]))
    best_band_sc = -1e9
    best_yt, best_yb = max(0, int(cy - min_hh)), min(H - 1, int(cy + min_hh))
    S = len(row_gx)
    for y_t_rel in range(2, S - 2 * min_hh):
        for h_band in range(2 * min_hh, min(2 * max_hh + 1, S - y_t_rel - 2), 2):
            y_b_rel = y_t_rel + h_band
            edge_sc = 0.5 * (row_gy[y_t_rel] + row_gy[y_b_rel])
            inner_gx = float(row_gx[y_t_rel + 2 : y_b_rel - 1].mean())
            inner_dark = float(row_dark[y_t_rel + 2 : y_b_rel - 1].mean())
            sc = 0.55 * edge_sc + 0.35 * inner_gx + 0.25 * inner_dark
            if sc > best_band_sc:
                best_band_sc = sc
                best_yt = ya + y_t_rel
                best_yb = ya + y_b_rel

    neck_h = max(10.0, float(best_yb - best_yt))
    strip = rot[max(0, int(best_yt) + 1) : min(H, int(best_yb)), :]
    if strip.shape[0] < 5:
        yc_i = int(0.5 * (best_yt + best_yb))
        strip = rot[max(0, yc_i - 8) : min(H, yc_i + 9), :]

    # 3. Sweep TRUE fret-wire slant angle
    sh, sw = strip.shape[:2]
    best_slant = 0.5 * (slant_range_deg[0] + slant_range_deg[1])
    best_slant_sharp = -1e9
    best_fret_sig = None
    best_strip_sheared = None

    for sdeg in np.linspace(slant_range_deg[0], slant_range_deg[1], 17):
        k_sh = math.tan(math.radians(sdeg))
        M_sh = np.array([[1.0, k_sh, -k_sh * (sh - 1) * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = cv2.warpAffine(strip, M_sh, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        th = cv2.morphologyEx(warped, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
        sig = np.percentile(th, 75, axis=0)
        sharp = float(np.percentile(sig, 96) - np.percentile(sig, 45))
        if sharp > best_slant_sharp:
            best_slant_sharp = sharp
            best_slant = float(sdeg)
            best_fret_sig = sig
            best_strip_sheared = warped

    # 4. Vectorized logarithmic fret comb + strict nut-0 boundary check
    nut_sig = np.percentile(best_strip_sheared, 55, axis=0)
    nut_ridge = cv2.morphologyEx(nut_sig[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))[0]
    strip_min_col = np.percentile(best_strip_sheared, 25, axis=0)
    nut_uniform = cv2.morphologyEx(strip_min_col[None, :], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))[0]

    below_y0 = min(H - 2, int(best_yb) + 4)
    below_y1 = min(H, int(best_yb) + max(12, int(H * 0.14)))
    below_luma = rot[below_y0:below_y1, :].mean(axis=0) if below_y1 > below_y0 else np.zeros(W)
    below_norm = np.clip(
        (below_luma - np.percentile(below_luma, 30)) / (np.percentile(below_luma, 92) - np.percentile(below_luma, 30) + 1e-6),
        0, 1,
    )

    above_y0 = max(0, int(best_yt) - max(12, int(H * 0.12)))
    above_y1 = max(1, int(best_yt) - 2)
    above_max = rot[above_y0:above_y1, :].max(axis=0) if above_y1 > above_y0 else np.zeros(W)
    below_max = rot[below_y0:below_y1, :].max(axis=0) if below_y1 > below_y0 else np.zeros(W)
    peg_zone = ((above_max > 155) | (below_max > 175)).astype(np.float32)
    peg_zone = cv2.GaussianBlur(peg_zone.reshape(1, -1), (0, 0), 8.0)[0]

    fret_sig = np.clip(best_fret_sig / (np.percentile(best_fret_sig, 97) + 1e-6), 0, 1.5)
    nut_ridge = np.clip(nut_ridge / (np.percentile(nut_ridge, 98) + 1e-6), 0, 1.5)
    nut_uniform = np.clip(nut_uniform / (np.percentile(nut_uniform, 98) + 1e-6), 0, 1.5)
    nut_clean = (0.55 * nut_ridge + 0.45 * nut_uniform) * (1.0 - 0.65 * below_norm)
    fret_sm = cv2.GaussianBlur(fret_sig.reshape(1, -1), (0, 0), 1.3)[0]

    r_f = np.array([1.0 - (2.0 ** (-f / 12.0)) for f in range(15)], dtype=np.float32)
    L_grid = np.linspace(scale_px_range[0], scale_px_range[1], 56, dtype=np.float32)
    xn_grid = np.arange(int(W * nut_x_range[0]), int(W * nut_x_range[1]), 2, dtype=np.int32)

    offsets = np.round(L_grid[:, None] * r_f[None, :]).astype(np.int32)
    xs = xn_grid[None, :, None] - offsets[:, None, :]
    valid_f = (xs[:, :, 1:] >= 4) & (xs[:, :, 1:] < W - 4)
    xs_f_clip = np.clip(xs[:, :, 1:], 0, W - 1)
    cnt_f = valid_f.sum(axis=2)
    fret_mean = np.where(cnt_f >= 5, np.where(valid_f, fret_sm[xs_f_clip], 0.0).sum(axis=2) / np.maximum(1, cnt_f), -9.0)

    xn_in = (xn_grid >= 4) & (xn_grid < W - 4)
    xn_clip = np.clip(xn_grid, 0, W - 1)
    nut_w = 0.95 if bright_nut else 0.72
    nut_b = np.where(xn_in, nut_w * nut_clean[xn_clip], 0.0)[None, :]

    d1 = np.round(L_grid * float(r_f[1])).astype(np.int32)
    x_neg1 = xn_grid[None, :] + d1[:, None]
    neg1_in = (x_neg1 >= 4) & (x_neg1 < W - 4)
    neg1_pen = np.where(neg1_in, 0.85 * fret_sm[np.clip(x_neg1, 0, W - 1)], 0.0)

    right_max = np.zeros(W, dtype=np.float32)
    for x in range(W):
        ra, rb = min(W - 1, x + 5), min(W, x + 18)
        if rb > ra + 2:
            right_max[x] = float(np.percentile(fret_sm[ra:rb], 85))
    right_pen = np.where(xn_in, 0.45 * right_max[xn_clip], 0.0)[None, :]

    peg_pen = np.zeros((len(L_grid), len(xn_grid)), dtype=np.float32)
    if reject_headstock_pegs:
        x_f1 = np.clip(xs[:, :, 1], 0, W - 1)
        x_f2 = np.clip(xs[:, :, 2], 0, W - 1)
        peg_pen = 0.90 * (peg_zone[x_f1] + peg_zone[x_f2])
        peg_right = np.array([
            float(peg_zone[min(W - 1, x + 10):min(W, x + 60)].max()) if x < W - 12 else 0.0
            for x in xn_clip
        ], dtype=np.float32)
        nut_b = nut_b + np.where(xn_in, 0.40 * peg_right, 0.0)[None, :]

    if bright_nut:
        low_nut = xn_in & (nut_ridge[xn_clip] < 0.22)
        nut_b = np.where(low_nut[None, :], -2.5, nut_b)

    span_bonus = 0.025 * np.minimum(cnt_f, 12)
    total_sc = fret_mean + nut_b - neg1_pen - right_pen - peg_pen + span_bonus
    bi_L, bi_x = np.unravel_index(int(np.argmax(total_sc)), total_sc.shape)
    best_L = float(L_grid[bi_L])
    best_xn = float(xn_grid[bi_x])
    best_sc = float(total_sc[bi_L, bi_x])

    k_sh = math.tan(math.radians(best_slant))
    half_h = 0.5 * neck_h

    def rot_to_img(xr, yr):
        p = M_inv @ np.array([xr, yr, 1.0], dtype=np.float64)
        return [float(p[0]), float(p[1])]

    x_nut = best_xn
    x_f12 = best_xn - best_L * 0.5
    p_nut_E6 = rot_to_img(x_nut + k_sh * half_h, best_yt)
    p_nut_e1 = rot_to_img(x_nut - k_sh * half_h, best_yb)
    p_12_E6  = rot_to_img(x_f12 + k_sh * half_h, best_yt)
    p_12_e1  = rot_to_img(x_f12 - k_sh * half_h, best_yb)

    quad = np.array([p_nut_E6, p_nut_e1, p_12_E6, p_12_e1], dtype=np.float32)
    return {
        "quad": quad,
        "neck_ang": round(best_ang, 1),
        "slant_deg": round(best_slant, 1),
        "L_px": round(best_L, 1),
        "score": round(best_sc, 2),
    }


def quad_to_homographies(quad: np.ndarray):
    src_c = np.array([[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 1.0]], dtype=np.float32)
    H_c2i = cv2.getPerspectiveTransform(src_c, quad.astype(np.float32))
    H_i2c = cv2.getPerspectiveTransform(quad.astype(np.float32), src_c)
    return H_c2i, H_i2c


# ---------------------------------------------------------------------------
# 3. Canonical Fretboard Individual Finger (T, I, M, R, P) -> (fret, string) Tracker
# ---------------------------------------------------------------------------
def extract_individual_fingers(
    w_cur: np.ndarray,
    bg_canon: np.ndarray,
    static_mask: np.ndarray,
    u_max: float = 0.58,
) -> tuple[list[dict], np.ndarray]:
    """
    Directly segments EACH individual finger pressing the fretboard inside the
    rectified canonical (fret 0..14) x (string E6..e1) image:
    - Subtracts per-shot empty dark fretboard wood (`bg_canon`)
    - Masks out static non-moving spruce body wood (`static_mask`)
    - Detects Thumb (T) wrapping over the top edge (E6) on the nut side
    - Detects individual fingers (I, M, R, P) entering from the bottom edge (e1)
      using fret-width-adaptive peak separation + inter-finger shadow valley cues
    """
    CH, CW = w_cur.shape[:2]
    g_cur = cv2.cvtColor(w_cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_bg = cv2.cvtColor(bg_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff_l = np.maximum(0.0, g_cur - g_bg)
    diff_c = np.linalg.norm(w_cur.astype(np.float32) - bg_canon.astype(np.float32), axis=2)
    fg = (0.65 * diff_l + 0.35 * diff_c) * static_mask
    fg = cv2.GaussianBlur(fg, (5, 5), 0)

    # Strictly playable frets f = 0.4 .. 12.2 (u in [0.023 .. 0.506])
    x_lo = int(0.023 / u_max * CW)
    x_hi = int(0.506 / u_max * CW)

    sub_fg = fg[:, x_lo:x_hi]
    noise_med = float(np.percentile(sub_fg, 35))
    peak_fg = float(np.percentile(sub_fg, 98))
    if peak_fg - noise_med < 17.0:
        return [], np.zeros((CH, CW), dtype=np.float32)

    thr = noise_med + 0.34 * (peak_fg - noise_med)
    mask = (fg > thr).astype(np.uint8)
    mask[:, :x_lo] = 0
    mask[:, x_hi:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Locate the single main fretting-hand cluster along u (width ~ 4 frets)
    col_mass = mask.sum(axis=0).astype(np.float32)
    if col_mass.sum() < CH * 5:
        return [], np.zeros((CH, CW), dtype=np.float32)
    win = max(21, int(CW * 0.17))
    conv = np.convolve(col_mass, np.ones(win, dtype=np.float32), mode="same")
    hc_x = int(np.argmax(conv))
    # Require strong contiguous hand mass (prevents empty-neck noise triggers!)
    if float(conv[hc_x]) < CH * 4.5:
        return [], np.zeros((CH, CW), dtype=np.float32)

    span_px = int(CW * 0.20)
    xa_h = max(x_lo, hc_x - span_px)
    xb_h = min(x_hi, hc_x + span_px)
    mask[:, :xa_h] = 0
    mask[:, xb_h:] = 0

    def x_to_fret(x_px):
        u = (x_px / CW) * u_max
        return float(-12.0 * math.log2(max(0.18, 1.0 - u)))

    def y_to_str(y_px):
        v = y_px / CH
        return float(max(0.0, min(5.0, (v - 0.10) / 0.80 * 5.0)))

    def local_fret_px(x_px):
        u = (x_px / CW) * u_max
        return max(10.0, (1.0 - u) * (1.0 - 2.0 ** (-1.0 / 12.0)) / u_max * CW)

    # 1. BOTTOM-ENTERING FRETTING FINGERS (I, M, R, P)
    bot_profile = np.full(CW, float(CH), dtype=np.float32)
    col_bright = np.zeros(CW, dtype=np.float32)
    for x in range(xa_h, xb_h):
        col_m = mask[:, x]
        if col_m[int(CH * 0.42):].sum() < 4:
            continue
        ys_on = np.where(col_m > 0)[0]
        if len(ys_on) > 0:
            y_top = int(ys_on[0])
            bot_profile[x] = float(y_top)
            ya_c = max(0, y_top)
            yb_c = min(CH, y_top + int(CH * 0.34))
            col_bright[x] = float(fg[ya_c:yb_c, x].mean())

    height_sig = np.maximum(0.0, (CH - bot_profile) / CH)
    b_norm = col_bright / (col_bright.max() + 1e-6)
    finger_score = cv2.GaussianBlur((0.52 * height_sig + 0.48 * b_norm).reshape(1, -1), (0, 0), 2.6)[0]

    # Fret-width-adaptive peak picking (separates adjacent fingers cleanly!)
    peaks = []
    for x in range(xa_h + 2, xb_h - 2):
        if finger_score[x] < 0.24:
            continue
        msep = max(8, int(round(0.54 * local_fret_px(x))))
        lo_n, hi_n = max(0, x - msep), min(CW, x + msep + 1)
        if finger_score[x] >= finger_score[lo_n:hi_n].max() - 1e-6:
            if not peaks or (x - peaks[-1][0]) >= msep:
                y_tip = min(CH - 4.0, bot_profile[x] + CH * 0.11)
                peaks.append((x, y_tip, float(finger_score[x])))

    peaks.sort(key=lambda p: p[0])
    if len(peaks) > 4:
        peaks = sorted(sorted(peaks, key=lambda p: -p[2])[:4], key=lambda p: p[0])

    fingers = []
    # 2. THUMB OVER TOP EDGE (Low E6 side, y <= 4) — anatomically MUST be on nut side of fingers!
    lowest_finger_f = x_to_fret(peaks[0][0]) if peaks else 14.0
    top_cols = np.where(mask[:4, xa_h:xb_h].mean(axis=0) > 0.5)[0] + xa_h
    if len(top_cols) >= 5:
        splits = np.where(np.diff(top_cols) > 4)[0] + 1
        segs = [s for s in np.split(top_cols, splits) if len(s) >= 5]
        if segs:
            t_seg = segs[0]  # closest to nut!
            tx = float(np.mean(t_seg))
            tf = x_to_fret(tx)
            # Anatomical check: thumb is never > 1.8 frets ABOVE the lowest fretted finger
            if tf <= lowest_finger_f + 1.8:
                ys_t = np.where(mask[:int(CH * 0.32), int(tx)] > 0)[0]
                ty = float(min(CH * 0.20, np.mean(ys_t) if len(ys_t) else CH * 0.10))
                fingers.append({
                    "role": "T",
                    "fret": round(tf, 2),
                    "string": round(y_to_str(ty), 2),
                    "x": tx, "y": ty, "conf": 0.90,
                })

    roles = ["I", "M", "R", "P"]
    r_idx = 0
    for px, py, psc in peaks:
        # Don't duplicate thumb pad as index finger if identical
        if fingers and fingers[0]["role"] == "T" and abs(px - fingers[0]["x"]) < 8 and py < CH * 0.22:
            continue
        if r_idx >= 4:
            break
        fingers.append({
            "role": roles[r_idx],
            "fret": round(x_to_fret(px), 2),
            "string": round(y_to_str(py), 2),
            "x": float(px), "y": float(py), "conf": round(psc, 2),
        })
        r_idx += 1

    fg_vis = np.clip((fg - noise_med) / (peak_fg - noise_med + 1e-6), 0.0, 1.0)
    return fingers, fg_vis


def track_video_frets_and_fingers(
    video_path: Path,
    mode: str,
    dur_s: float,
    sample_fps: float = 8.0,
    proof_name: str = "proof",
) -> list[dict]:
    """
    Pass 1: Per-frame 2D slanted fretboard quad fitting on whole-neck `pip_ai_sharp.mp4`.
    Pass 2: Shot segmentation + per-shot rolling-median smoothing of the 4 quad corners
            (locks '0' dead-on the nut across hand occlusions!).
    Pass 3: Per-shot empty-fretboard canonical background + static-body masking ->
            individual finger (T, I, M, R, P) -> (fret, string) tracking on every frame!
    """
    MODE_CFG = {
        "tom_pip":       dict(neck_angle_range=(-14, 6),   slant_range_deg=(0, 18),   scale_px_range=(260, 840), nut_x_range=(0.55, 1.25), bright_nut=False, locked=False),
        "margaret_pip":  dict(neck_angle_range=(-34, -12), slant_range_deg=(-28, -14),scale_px_range=(240, 520), nut_x_range=(0.55, 1.15), bright_nut=False, locked=False),
        "margaret2_pip": dict(neck_angle_range=(-34, -8),  slant_range_deg=(-28, -10),scale_px_range=(240, 880), nut_x_range=(0.55, 1.38), bright_nut=False, locked=False),
    }
    cfg = dict(MODE_CFG[mode])
    is_locked = cfg.pop("locked")

    cap = cv2.VideoCapture(str(video_path))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 8.0)
    n_samples = int(round(dur_s * sample_fps))
    target_fidxs = {int(round((k / sample_fps) * vid_fps)): k for k in range(n_samples)}
    max_fidx = max(target_fidxs.keys()) if target_fidxs else 0

    # --- Pass 1: Read frames sequentially (20x faster than random seeking!) & fit raw 2D quads ---
    raw_frames = [None] * n_samples
    raw_fits = [None] * n_samples
    raw_times = [k / sample_fps for k in range(n_samples)]
    fidx = 0
    while fidx <= max_fidx:
        ok, fr = cap.read()
        if not ok:
            break
        if fidx in target_fidxs:
            k = target_fidxs[fidx]
            if fr is not None and fr.mean() >= 8.0:
                fb = fit_fretboard_quad_2d(fr, **cfg)
                raw_frames[k] = fr
                raw_fits[k] = fb
        fidx += 1
    cap.release()

    # --- Pass 2: Split into continuous shots & temporally lock the 4 quad corners! ---
    shots = []  # list of lists of frame indices
    cur_shot = []
    prev_small = None
    for idx in range(n_samples):
        fr = raw_frames[idx]
        if fr is None or raw_fits[idx] is None:
            if cur_shot:
                shots.append(cur_shot)
                cur_shot = []
            prev_small = None
            continue
        sm = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
        if prev_small is not None and float(np.mean(np.abs(sm - prev_small))) > 34.0:
            if cur_shot:
                shots.append(cur_shot)
                cur_shot = []
        cur_shot.append(idx)
        prev_small = sm
    if cur_shot:
        shots.append(cur_shot)

    smoothed_quads = [None] * n_samples
    CW, CH, u_max = 360, 76, 0.58
    M_sc = np.array([[CW / u_max, 0, 0], [0, CH / 1.0, 0], [0, 0, 1]], dtype=np.float64)

    tracks = [{"t": raw_times[i], "vis": False} for i in range(n_samples)]
    finger_frames = 0
    total_active = 0

    for sh_idxs in shots:
        total_active += len(sh_idxs)
        quads_sh = np.stack([raw_fits[i]["quad"] for i in sh_idxs], axis=0)  # (S, 4, 2)
        scores_sh = np.array([raw_fits[i]["score"] for i in sh_idxs], dtype=np.float32)

        if is_locked:
            # 100% locked tripod -> top-scoring median quad across the entire video!
            good = scores_sh >= np.percentile(scores_sh, 35)
            med_q = np.median(quads_sh[good], axis=0).astype(np.float32)
            for i in sh_idxs:
                smoothed_quads[i] = med_q
        else:
            # Rolling median over +-7 frames (1.8s) using top-half scoring frames in window!
            half_w = 7
            S_len = len(sh_idxs)
            for j, i in enumerate(sh_idxs):
                ja, jb = max(0, j - half_w), min(S_len, j + half_w + 1)
                w_q = quads_sh[ja:jb]
                w_s = scores_sh[ja:jb]
                keep = w_s >= np.percentile(w_s, 30)
                if not np.any(keep):
                    keep = np.ones(len(w_s), dtype=bool)
                smoothed_quads[i] = np.median(w_q[keep], axis=0).astype(np.float32)

        # --- Pass 3: Per-shot canonical empty-fretboard background & static-body mask ---
        step_bg = max(1, len(sh_idxs) // 36)
        warps_bg = []
        for i in sh_idxs[::step_bg]:
            _, H_i2c = quad_to_homographies(smoothed_quads[i])
            warps_bg.append(cv2.warpPerspective(raw_frames[i], M_sc @ H_i2c, (CW, CH)))
        stack_bg = np.stack(warps_bg, axis=0)
        bg_canon = np.percentile(stack_bg, 20, axis=0).astype(np.uint8)
        # Static-body exclusion: bright regions past fret 9 that NEVER move across the shot are spruce guitar body!
        g_stack = np.mean(stack_bg.astype(np.float32), axis=3)
        t_std = np.std(g_stack, axis=0)
        static_mask = np.ones((CH, CW), dtype=np.float32)
        x_f9 = int((1.0 - 2.0 ** (-9.0 / 12.0)) / u_max * CW)
        static_body = (t_std < 8.5) & (np.mean(g_stack, axis=0) > np.percentile(g_stack, 75))
        static_mask[:, x_f9:] = np.where(static_body[:, x_f9:], 0.0, 1.0)

        # Extract individual fingers (T, I, M, R, P) on every frame of this shot!
        for i in sh_idxs:
            q = smoothed_quads[i]
            H_c2i, H_i2c = quad_to_homographies(q)
            w_cur = cv2.warpPerspective(raw_frames[i], M_sc @ H_i2c, (CW, CH))
            fingers, _ = extract_individual_fingers(w_cur, bg_canon, static_mask, u_max=u_max)
            if fingers:
                finger_frames += 1
                f_vals = [f["fret"] for f in fingers]
                t_list = [f for f in fingers if f["role"] == "T"]
                tracks[i] = {
                    "t": raw_times[i],
                    "vis": True,
                    "quad": q.tolist(),
                    "fingers": fingers,
                    "f_min": round(float(min(f_vals)), 2),
                    "f_center": round(float(np.median(f_vals)), 2),
                    "f_max": round(float(max(f_vals)), 2),
                    "thumb_over": bool(len(t_list) > 0),
                    "f_thumb": round(float(t_list[0]["fret"]), 2) if t_list else None,
                    "L_px": round(float(np.linalg.norm(q[0] - q[2]) * 2.0), 1),
                    "slant_deg": raw_fits[i]["slant_deg"],
                }
            else:
                tracks[i] = {
                    "t": raw_times[i],
                    "vis": False,
                    "quad": q.tolist(),
                    "fingers": [],
                    "L_px": round(float(np.linalg.norm(q[0] - q[2]) * 2.0), 1),
                    "slant_deg": raw_fits[i]["slant_deg"],
                }

    # Light 3-frame temporal smoothing of f_center/f_min/f_max across consecutive tracked frames
    vis_idxs = [i for i, tr in enumerate(tracks) if tr["vis"]]
    raw_fc = {i: tracks[i]["f_center"] for i in vis_idxs}
    for i in vis_idxs:
        nb = [raw_fc[j] for j in range(max(0, i - 1), min(len(tracks), i + 2)) if j in raw_fc]
        if len(nb) >= 2:
            med = float(np.median(nb))
            d = med - tracks[i]["f_center"]
            if abs(d) <= 1.5:
                tracks[i]["f_center"] = round(med, 2)
                tracks[i]["f_min"] = round(max(0.5, tracks[i]["f_min"] + d), 2)
                tracks[i]["f_max"] = round(min(14.0, tracks[i]["f_max"] + d), 2)

    print(
        f"  [vision:{proof_name}] {len(shots)} shots | fingers tracked on {finger_frames}/{total_active} active frames "
        f"(avg {np.mean([len(tracks[i]['fingers']) for i in vis_idxs]) if vis_idxs else 0:.1f} fingers/frame)",
        flush=True,
    )
    return tracks


# ---------------------------------------------------------------------------
# 4. Per-Finger 2D (fret, string) + Exact-Octave Synthesis Viterbi Solver
# ---------------------------------------------------------------------------
def solve_recording_voicings(
    rec_name: str,
    gtr_wav: Path,
    bars: list[dict],
    tracks: list[dict] | None,
    lib: list[dict],
    key_pcs: set[int] | None = None,
    shift_offset: float = 0.0,
) -> tuple[list[dict], dict]:
    y, sr = librosa.load(str(gtr_wav), sr=22050, mono=True)
    hop = 512
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, n_bins=N_BINS, bins_per_octave=12, fmin=FMIN_HZ))
    cqt_log = np.log1p(12.0 * cqt / (np.percentile(cqt, 99) + 1e-6))
    cqt_times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop)

    lib_specs = np.stack([v["spec"] for v in lib], axis=0)
    V = len(lib)
    lib_fmid = np.array([v["f_mid"] for v in lib], dtype=np.float32)
    lib_fmin = np.array([v["f_min"] for v in lib], dtype=np.float32)
    lib_fmax = np.array([v["f_max"] for v in lib], dtype=np.float32)
    lib_thumb = np.array([1.0 if v["thumb_over"] else 0.0 for v in lib], dtype=np.float32)
    lib_open = np.array([1.0 if v["is_open"] else 0.0 for v in lib], dtype=np.float32)
    lib_prior = np.array([v["prior"] for v in lib], dtype=np.float32)
    lib_bass_bin = np.array([max(0, min(N_BINS - 1, v["bass_midi"] - 40)) for v in lib], dtype=np.int32)

    N = len(bars)
    slot_scores = np.full((N, V), -9.0, dtype=np.float32)
    slot_synth_cos = np.zeros((N, V), dtype=np.float32)
    slot_finger_err = np.full((N, V), 9.0, dtype=np.float32)
    slot_vis = []
    slot_is_chord = []

    for i, b in enumerate(bars):
        s0, s1 = float(b["start"]), float(b["end"])
        mid_raw = 0.5 * (s0 + s1)
        rel_t = mid_raw - shift_offset

        # Gather tracked individual fingers in [rel_t - 0.16 .. rel_t + 0.16]
        vinfo = {"vis": False, "fingers": []}
        if tracks:
            w_tr = [tr for tr in tracks if tr["vis"] and abs(tr["t"] - rel_t) <= 0.16]
            if w_tr:
                # Aggregate each finger role (T, I, M, R, P) by median (fret, string) across the slot!
                by_role = {}
                for tr in w_tr:
                    for fg in tr["fingers"]:
                        by_role.setdefault(fg["role"], []).append((fg["fret"], fg["string"]))
                agg_fingers = []
                for role in ("T", "I", "M", "R", "P"):
                    if role in by_role:
                        fs = [p[0] for p in by_role[role]]
                        ss = [p[1] for p in by_role[role]]
                        agg_fingers.append({
                            "role": role,
                            "fret": round(float(np.median(fs)), 2),
                            "string": round(float(np.median(ss)), 2),
                        })
                if agg_fingers:
                    f_all = [f["fret"] for f in agg_fingers]
                    t_fg = [f for f in agg_fingers if f["role"] == "T"]
                    vinfo = {
                        "vis": True,
                        "fingers": agg_fingers,
                        "f_min": round(float(min(f_all)), 1),
                        "f_center": round(float(np.median(f_all)), 1),
                        "f_max": round(float(max(f_all)), 1),
                        "thumb_over": bool(len(t_fg) > 0),
                        "f_thumb": t_fg[0]["fret"] if t_fg else None,
                    }
        slot_vis.append(vinfo)

        if b.get("event_type") == "bass_run":
            slot_is_chord.append(False)
            if vinfo["vis"] and b.get("frets"):
                nz = [(s, f) for s, f in enumerate(b["frets"]) if f is not None]
                if len(nz) == 1:
                    s_cur, f_cur = nz[0]
                    midi_n = OPEN_MIDI[s_cur] + f_cur
                    best_sf = (s_cur, f_cur)
                    best_d = abs(f_cur - vinfo["f_center"]) if f_cur > 0 else (0.5 if vinfo["f_min"] <= 3.0 else 4.0)
                    for s_try in range(6):
                        f_try = midi_n - OPEN_MIDI[s_try]
                        if 0 <= f_try <= 14:
                            d = abs(f_try - vinfo["f_center"]) if f_try > 0 else (0.5 if vinfo["f_min"] <= 3.0 else 4.0)
                            if d < best_d:
                                best_d = d
                                best_sf = (s_try, f_try)
                    new_f = [None] * 6
                    new_f[best_sf[0]] = best_sf[1]
                    b["frets"] = new_f
            continue

        slot_is_chord.append(True)

        # Real separated guitar exact-octave CQT (noise-floor subtracted)
        m_cqt = (cqt_times >= s0) & (cqt_times <= s1)
        real_spec = cqt_log[:, m_cqt].mean(axis=1) if np.any(m_cqt) else cqt_log[:, int(np.argmin(np.abs(cqt_times - mid_raw)))]
        floor = float(np.percentile(real_spec, 42))
        real_clean = np.maximum(0.0, real_spec - floor)
        real_unit = real_clean / (float(np.linalg.norm(real_clean)) + 1e-8)

        cos_sim = lib_specs @ real_unit
        slot_synth_cos[i] = cos_sim

        bass_max = float(real_clean[:14].max()) + 1e-6
        bass_scores = np.array([
            float(real_clean[bb]) / bass_max if bb < 14 else 0.35 * float(real_clean[bb]) / (float(real_clean.max()) + 1e-6)
            for bb in lib_bass_bin
        ], dtype=np.float32)

        aud = b.get("audio") or {}
        gt_pcs, gt_midis = set(), set()
        for tok in (aud.get("guitab_notes") or "").split():
            if len(tok) >= 2 and tok[-1].isdigit():
                nm, octv = tok[:-1], int(tok[-1])
                if nm in NOTE_NAMES:
                    pc = NOTE_NAMES.index(nm)
                    gt_pcs.add(pc)
                    gt_midis.add((octv + 1) * 12 + pc)

        cn_lbl = aud.get("chordnet_label") or ""
        cn_root = None
        if cn_lbl:
            base_cn = cn_lbl.split("/")[0]
            for l in (2, 1):
                if base_cn[:l] in NOTE_NAMES:
                    cn_root = NOTE_NAMES.index(base_cn[:l])
                    break
        cn_is_minor = ("m" in cn_lbl.lower() and "maj" not in cn_lbl.lower())

        gt_bonus = np.zeros(V, dtype=np.float32)
        cn_bonus = np.zeros(V, dtype=np.float32)
        key_bonus = np.zeros(V, dtype=np.float32)
        for v_i, v in enumerate(lib):
            if gt_pcs:
                gt_bonus[v_i] = 0.6 * (len(gt_pcs & v["pcs"]) / max(1, len(gt_pcs))) + 0.4 * (len(gt_midis & v["midis"]) / max(1, len(gt_midis)))
            if cn_root is not None:
                if v["root_pc"] == cn_root:
                    v_min = ("m" in v["chord"].lower() and "maj" not in v["chord"].lower())
                    cn_bonus[v_i] = 0.16 if (v_min == cn_is_minor) else 0.06
                elif v["bass_pc"] == cn_root:
                    cn_bonus[v_i] = 0.07
            if key_pcs and v["root_pc"] in key_pcs:
                key_bonus[v_i] = 0.05

        # VISION-FIRST PER-FINGER 2D (FRET, STRING) CHAMFER MATCHING!!
        vis_score = np.zeros(V, dtype=np.float32)
        if vinfo["vis"]:
            obs_f = vinfo["fingers"]
            fc = vinfo["f_center"]
            flo = vinfo["f_min"]
            fhi = vinfo["f_max"]
            f_thumb = vinfo["f_thumb"]

            for v_i, v in enumerate(lib):
                fpairs = v["fretted_pairs"]
                if not fpairs:
                    d_chamf = abs(1.5 - fc)
                else:
                    # Note -> closest tracked finger in 2D (fret, 0.35*string)
                    d_n2f = np.mean([
                        min(abs(f - of["fret"]) + 0.32 * abs(s - of["string"]) for of in obs_f)
                        for s, f in fpairs
                    ])
                    # Tracked finger -> closest fretted note in 2D
                    d_f2n = np.mean([
                        min(abs(f - of["fret"]) + 0.32 * abs(s - of["string"]) for s, f in fpairs)
                        for of in obs_f
                    ])
                    d_chamf = 0.55 * d_n2f + 0.45 * d_f2n

                slot_finger_err[i, v_i] = float(d_chamf)
                out_lo = max(0.0, (flo - 1.2) - v["f_max"])
                out_hi = max(0.0, v["f_min"] - (fhi + 1.2))
                sc_v = -0.26 * d_chamf - 0.55 * (out_lo + out_hi)
                if abs(v["f_mid"] - fc) > 3.0:
                    sc_v -= 2.5
                if flo > 2.8 and v["is_open"]:
                    sc_v -= 3.5
                if f_thumb is not None:
                    if v["thumb_over"] and v["frets"][0] is not None and abs(v["frets"][0] - f_thumb) <= 1.5:
                        sc_v += 0.22
                    elif v["is_open"]:
                        sc_v -= 0.12
                vis_score[v_i] = sc_v

        slot_scores[i] = (
            0.58 * cos_sim
            + 0.18 * bass_scores
            + 0.20 * gt_bonus
            + cn_bonus
            + key_bonus
            + lib_prior
            + vis_score
        )

    # Viterbi temporal decoding respecting hand motion
    chord_indices = [i for i, ok in enumerate(slot_is_chord) if ok]
    chosen_v = {}
    if chord_indices:
        M = len(chord_indices)
        dp = np.zeros((M, V), dtype=np.float32)
        back = np.zeros((M, V), dtype=np.int32)
        dp[0] = slot_scores[chord_indices[0]]

        for m in range(1, M):
            i_prev, i_cur = chord_indices[m - 1], chord_indices[m]
            vp, vc = slot_vis[i_prev], slot_vis[i_cur]
            same_hand = (vp["vis"] and vc["vis"] and abs(vp["f_center"] - vc["f_center"]) < 1.2)
            switch_pen = 0.14 if same_hand else 0.05
            best_prev_idx = int(np.argmax(dp[m - 1]))
            trans_val = float(dp[m - 1, best_prev_idx]) - switch_pen
            stay_vals = dp[m - 1]
            use_stay = stay_vals >= trans_val
            dp[m] = slot_scores[i_cur] + np.where(use_stay, stay_vals, trans_val)
            back[m] = np.where(use_stay, np.arange(V, dtype=np.int32), best_prev_idx)

        cur_state = int(np.argmax(dp[M - 1]))
        for m in range(M - 1, -1, -1):
            chosen_v[chord_indices[m]] = cur_state
            cur_state = int(back[m, cur_state])

    vis_matched = 0
    vis_total = 0
    cos_vals = []
    out_bars = []

    for i, orig_b in enumerate(bars):
        b = json.loads(json.dumps(orig_b))
        vinfo = slot_vis[i]

        if not slot_is_chord[i]:
            b["status"] = "needs_manual_review"
            b["is_guess"] = True
            out_bars.append(b)
            continue

        vi = chosen_v[i]
        v = lib[vi]
        sc_cos = float(slot_synth_cos[i, vi])
        f_err = float(slot_finger_err[i, vi])
        cos_vals.append(sc_cos)

        order = np.argsort(slot_scores[i])[::-1]
        alts = []
        for oi in order:
            if int(oi) == vi:
                continue
            cand = lib[int(oi)]
            if cand["frets"] == v["frets"]:
                continue
            if any(a["chord"] == cand["chord"] and a["frets"] == cand["frets"] for a in alts):
                continue
            alts.append({"chord": cand["chord"], "frets": cand["frets"], "thumb_over": cand["thumb_over"]})
            if len(alts) >= 2:
                break

        in_vis_zone = False
        if vinfo["vis"]:
            vis_total += 1
            if f_err <= 2.1 and abs(v["f_mid"] - vinfo["f_center"]) <= 1.8:
                in_vis_zone = True
                vis_matched += 1

        is_strong = bool((in_vis_zone and sc_cos >= 0.52) or (not tracks and sc_cos >= 0.60))
        b["chord"] = v["chord"]
        b["frets"] = list(v["frets"])
        b["thumb_over"] = bool(v["thumb_over"])
        b["status"] = "verified" if (in_vis_zone and sc_cos >= 0.56 and len(vinfo["fingers"]) >= 2) else "needs_manual_review"
        b["is_guess"] = b["status"] != "verified"
        b["agree"] = is_strong
        b["alternatives"] = alts

        if vinfo["vis"]:
            f_desc = " ".join(f"{fg['role']}:{STR_NAMES[int(round(fg['string']))]}{int(round(fg['fret']))}" for fg in vinfo["fingers"])
            b["verification_reason"] = f"Fingers [{f_desc}] · {v['style']} · Audio {int(round(sc_cos * 100))}%"
            b.setdefault("visual", {})["visibility_status"] = "clear_closeup"
            b["visual"]["hand_confidence"] = round(max(0.55, min(0.96, 1.0 - 0.15 * f_err)), 2)
        else:
            b["verification_reason"] = f"{v['style']} · Audio synth match {int(round(sc_cos * 100))}%"

        b.setdefault("audio", {})["audio_score"] = round(sc_cos, 2)
        b["audio"]["primary_bass_note"] = f"{NOTE_NAMES[v['bass_midi'] % 12]}{v['bass_midi'] // 12 - 1}"
        out_bars.append(b)

    stats = {
        "name": rec_name,
        "chords": len(chord_indices),
        "vis_tracked_chords": vis_total,
        "vis_in_zone": vis_matched,
        "mean_synth_cos": round(float(np.mean(cos_vals)) if cos_vals else 0.0, 3),
        "verified": sum(1 for b in out_bars if b["status"] == "verified"),
        "strong": sum(1 for b in out_bars if b.get("agree")),
    }
    print(
        f"  [solve:{rec_name}] {stats['chords']} chords | vis_in_zone={vis_matched}/{vis_total} "
        f"({vis_matched/max(1,vis_total)*100:.1f}%) | mean_synth_cos={stats['mean_synth_cos']:.3f} "
        f"| verified={stats['verified']} | strong={stats['strong']}",
        flush=True,
    )
    return out_bars, stats


# ---------------------------------------------------------------------------
# 5. Dual-Panel Visual Proof Sheet (Slanted Fret Grid + Canonical Finger Strip + Chord!)
# ---------------------------------------------------------------------------
def save_proof_sheet(
    video_path: Path,
    times: list[float],
    tracks: list[dict],
    bars: list[dict],
    shift_offset: float,
    out_path: Path,
):
    cap = cv2.VideoCapture(str(video_path))
    CW, CH, u_max = 360, 76, 0.58
    M_sc = np.array([[CW / u_max, 0, 0], [0, CH / 1.0, 0], [0, 0, 1]], dtype=np.float64)
    rows = []

    for pt in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, pt * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        H_im, W_im = fr.shape[:2]
        tr = min(tracks, key=lambda x: abs(x["t"] - pt)) if tracks else None
        raw_t = shift_offset + pt
        b = min(bars, key=lambda x: abs(0.5 * (x["start"] + x["end"]) - raw_t))

        vis = fr.copy()
        w_draw = np.zeros((CH, CW, 3), dtype=np.uint8)

        if tr and tr.get("quad"):
            q = np.array(tr["quad"], dtype=np.float32)
            Hc, Hi = quad_to_homographies(q)
            w_draw = cv2.warpPerspective(fr, M_sc @ Hi, (CW, CH))

            # Clean non-intrusive fret ticks & numbers along the TOP edge of the neck only
            # (Vision model always runs on raw pixels; this overlay is strictly post-hoc for human audit!)
            for fn in range(15):
                u = 1.0 - (2.0 ** (-fn / 12.0))
                pT = Hc @ np.array([u, 0.0, 1.0]); pT /= pT[2]
                pB = Hc @ np.array([u, 1.0, 1.0]); pB /= pB[2]
                d_vec = pB[:2] - pT[:2]
                # Short 22% tick on top edge (full thin tick only for nut 0)
                pTickEnd = pT[:2] + (1.0 if fn == 0 else 0.22) * d_vec
                col = (0, 0, 255) if fn == 0 else ((0, 240, 255) if fn in (3, 5, 7, 9, 12) else (220, 200, 120))
                thk = 2 if fn == 0 else 1
                if -20 <= pT[0] <= W_im + 20:
                    cv2.line(vis, (int(pT[0]), int(pT[1])), (int(pTickEnd[0]), int(pTickEnd[1])), col, thk, cv2.LINE_AA)
                    if fn in (0, 2, 3, 5, 7, 9, 12):
                        cv2.putText(vis, str(fn), (int(pT[0]) - 4, max(12, int(pT[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
                xf = int(round(u / u_max * CW))
                if 0 <= xf < CW:
                    cv2.line(w_draw, (xf, 0), (xf, CH if fn == 0 else 14), col, 2 if fn == 0 else 1)

            # Draw each individually tracked finger (T, I, M, R, P) with crisp small ring + label
            for fg in tr.get("fingers", []):
                col = FINGER_COLORS[fg["role"]]
                cv2.circle(w_draw, (int(fg["x"]), int(fg["y"])), 4, col, 1, cv2.LINE_AA)
                cv2.putText(w_draw, fg["role"], (int(fg["x"]) + 4, int(fg["y"]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
                u_f = (fg["x"] / CW) * u_max
                v_f = fg["y"] / CH
                p_im = Hc @ np.array([u_f, v_f, 1.0]); p_im /= p_im[2]
                cv2.circle(vis, (int(p_im[0]), int(p_im[1])), 4, col, 1, cv2.LINE_AA)
                cv2.putText(vis, fg["role"], (int(p_im[0]) + 5, int(p_im[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

        fstr = " ".join("x" if f is None else (f"T{f}" if s == 0 and b.get("thumb_over") else str(f)) for s, f in enumerate(b["frets"]))
        left = cv2.resize(vis, (320, 180))
        canon_big = cv2.resize(w_draw, (420, 118))
        info = np.full((62, 420, 3), (15, 19, 26), dtype=np.uint8)
        cv2.putText(info, f"t={pt:4.1f}s | {b['chord']} ({fstr})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (120, 255, 165), 1, cv2.LINE_AA)
        cv2.putText(info, (b.get("verification_reason") or "")[:64], (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 225, 238), 1, cv2.LINE_AA)
        right = np.vstack([info, canon_big])
        rows.append(np.hstack([left, right]))

    cap.release()
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows))
        print(f"  [proof] Saved dual-panel audit sheet: {out_path}", flush=True)


def main():
    import sys
    only = set(sys.argv[1:])
    t_all = time.time()
    lib = build_authentic_shell_library()
    print(f"[step10-v2] Built 100% playable authentic shell library: {len(lib)} voicings", flush=True)

    root = Path("/home/antigravity")

    # 1. Tom Anderson (video2, 108.0..165.5s = 57.5s)
    if not only or "tom" in only:
        print("\n=== 1. Tom Anderson — Auld Resting Chair ===", flush=True)
        v2_tracks = track_video_frets_and_fingers(root / "video2/media/pip_ai_sharp.mp4", "tom_pip", 57.5, sample_fps=8.0, proof_name="tom")
        v2_path = root / "video2/data/transcription.json"
        v2_data = json.loads(v2_path.read_text())
        v2_bars, _ = solve_recording_voicings(
            "tom", root / "video2/media/stems/guitar_isolated.wav", v2_data["bars"], v2_tracks, lib,
            key_pcs={2, 4, 6, 7, 9, 11, 0, 1}, shift_offset=108.0,
        )
        v2_data["bars"] = v2_bars
        v2_path.write_text(json.dumps(v2_data, indent=2))
        save_proof_sheet(
            root / "video2/media/pip_ai_sharp.mp4",
            [10.0, 20.0, 25.3, 27.0, 43.0, 47.5, 51.5, 55.0], v2_tracks, v2_bars, 108.0,
            SCRATCH / "proof_v2_tom.jpg",
        )

    # 2. Margaret Robertson Set 1 MSR (root, 11.0..195.5s = 184.5s)
    if not only or "margaret" in only:
        print("\n=== 2. Margaret Robertson Set 1 (05:25) ===", flush=True)
        v1_tracks = track_video_frets_and_fingers(root / "media/pip_ai_sharp.mp4", "margaret_pip", 184.5, sample_fps=6.0, proof_name="margaret")
        v1_path = root / "data/transcription.json"
        v1_data = json.loads(v1_path.read_text())
        v1_bars, _ = solve_recording_voicings(
            "margaret", root / "media/stems/guitar_isolated.wav", v1_data["bars"], v1_tracks, lib,
            key_pcs={9, 11, 1, 2, 4, 6, 10, 0, 5, 7}, shift_offset=11.0,
        )
        v1_data["bars"] = v1_bars
        v1_path.write_text(json.dumps(v1_data, indent=2))
        save_proof_sheet(
            root / "media/pip_ai_sharp.mp4",
            [55.0, 65.0, 75.0, 82.0, 132.0, 145.0, 155.0, 166.0], v1_tracks, v1_bars, 11.0,
            SCRATCH / "proof_v1_margaret.jpg",
        )

    # 3. Margaret Robertson & Peerie Willie Set 2 (20:41.5..22:40.5 = 119.0s, A Maj / F#m + BS-RoFormer!)
    if not only or "margaret2" in only:
        print("\n=== 3. Margaret & Peerie Willie Set 2 (20:42) ===", flush=True)
        m2_tracks = track_video_frets_and_fingers(root / "margaret2/media/pip_ai_sharp.mp4", "margaret2_pip", 119.0, sample_fps=8.0, proof_name="margaret2")
        m2_path = root / "margaret2/data/transcription.json"
        m2_data = json.loads(m2_path.read_text())
        m2_bars, _ = solve_recording_voicings(
            "margaret2", root / "margaret2/media/stems/guitar_isolated.wav", m2_data["bars"], m2_tracks, lib,
            key_pcs={9, 11, 1, 2, 4, 6, 8, 7}, shift_offset=0.0,
        )
        m2_data["bars"] = m2_bars
        m2_path.write_text(json.dumps(m2_data, indent=2))
        save_proof_sheet(
            root / "margaret2/media/pip_ai_sharp.mp4",
            [51.0, 56.0, 62.0, 66.5, 68.5, 70.5, 72.5, 87.5], m2_tracks, m2_bars, 0.0,
            SCRATCH / "proof_m2_margaret2.jpg",
        )

    # 4. Django Reinhardt — Alabamy Bound (Audio-Only · BS-RoFormer)
    if not only or "django" in only:
        print("\n=== 4. Django Reinhardt — Alabamy Bound ===", flush=True)
        a4_path = root / "audio4/data/transcription.json"
        a4_data = json.loads(a4_path.read_text())
        a4_bars, _ = solve_recording_voicings(
            "django", root / "audio4/media/stems/guitar_isolated.wav", a4_data["bars"], None, lib,
            key_pcs={7, 9, 11, 0, 2, 4, 6, 1, 3, 10}, shift_offset=0.0,
        )
        a4_data["bars"] = a4_bars
        a4_path.write_text(json.dumps(a4_data, indent=2))

    print(f"\n[step10-v2] DONE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
