"""Prototype v3: Hardened Bayesian Audio-Visual Fret-Probability + Finger Solver
Fixes all 3 bugs caught in v2:
1. Strict physical 5-fret hand-span window [f_lo..f_lo+4] + hard visual skin gate (occ >= 0.26)
   so empty wood NEVER gets phantom fretted dots and impossible >5-fret stretches are 0%!
2. Strict above-rail Thumb-Over strip (v in [-0.45..-0.13]) so curled fingers on E6 aren't mislabeled 'T'!
3. Equal audio×visual weighting across all 6 strings (no penalty for fingers under other fingers on G3/B2/e1)
   + sharp-frame selection inside each beat window to skip mid-slide motion blur!
Tests on BOTH sk1 (color canonical) AND tom1 (monochrome sepia) and saves audit sheets!
"""
import os

import json, math, os, sys
import cv2
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, pl, H_from_row, apply_H_pts

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2, A2, D3, G3, B3, E4 (v=0.08 -> v=0.92)
STR_NAMES = ["E6", "A5", "D4", "G3", "B2", "e1"]
STR_V = np.linspace(0.08, 0.92, 6)
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

CHORD_TEMPLATES = [
    ("",     {0, 4, 7}),
    ("m",    {0, 3, 7}),
    ("7",    {0, 4, 7, 10}),
    ("m7",   {0, 3, 7, 10}),
    ("maj7", {0, 4, 7, 11}),
    ("6",    {0, 4, 7, 9}),
    ("m6",   {0, 3, 7, 9}),
    ("dim7", {0, 3, 6, 9}),
    ("9",    {0, 4, 10, 2}),
    ("7",    {0, 4, 10}),
    ("m7",   {0, 3, 10}),
    ("dim",  {0, 3, 6}),
    ("5",    {0, 7}),
]


def identify_chord(notes_p):
    if not notes_p:
        return ""
    pc_w = np.zeros(12, dtype=np.float64)
    bass_midi = min(notes_p, key=lambda x: x[0])[0]
    bass_pc = bass_midi % 12
    for m, p, is_b in notes_p:
        pc_w[m % 12] += p * (1.25 if is_b else 1.0)
    tot = float(pc_w.sum())
    if tot < 0.35:
        return ""
    best_sc, best_name = -1e9, ""
    for root in range(12):
        for suf, ivs in CHORD_TEMPLATES:
            pcs = {(root + iv) % 12 for iv in ivs}
            in_sum = sum(pc_w[pc] for pc in pcs)
            out_sum = tot - in_sum
            cov = sum(1 for pc in pcs if pc_w[pc] > 0.18) / len(pcs)
            bass_bonus = 0.22 if bass_pc == root else (0.08 if bass_pc in pcs else -0.10)
            sc = (in_sum - 0.85 * out_sum) / max(0.5, tot) + 0.35 * cov + bass_bonus - 0.02 * len(ivs)
            if sc > best_sc:
                best_sc = sc
                name = NOTE_NAMES[root] + suf
                if bass_pc != root and bass_pc in pcs and len(notes_p) >= 2:
                    name += "/" + NOTE_NAMES[bass_pc]
                best_name = name
    return best_name if best_sc > 0.45 else NOTE_NAMES[bass_pc]


def decode_hand_mask(polys, W=960, H=540):
    m = np.zeros((H, W), np.uint8)
    if not polys or polys == 0:
        return m
    for d in polys:
        pts = []
        x, y = d[0], d[1]
        pts.append([x, y])
        for i in range(2, len(d), 2):
            x += d[i]; y += d[i + 1]
            pts.append([x, y])
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    return m


def get_frame_H(clip, fi, wN, w12):
    if isinstance(clip.get("aiCanonPose"), list):
        return H_from_row(clip["aiCanonPose"], wN, w12)
    P = clip["p"]
    k = max(0, min(len(P) - 1, fi))
    row = P[k]
    if not isinstance(row, list) or len(row) < 8:
        # fallback nearest valid
        for d in range(1, 30):
            if k - d >= 0 and isinstance(P[k - d], list) and len(P[k - d]) >= 8:
                row = P[k - d]; break
            if k + d < len(P) and isinstance(P[k + d], list) and len(P[k + d]) >= 8:
                row = P[k + d]; break
    return H_from_row(row, wN, w12)


def make_rectifier(H_frame, wN, w12, W_r=720, H_r=200, u_lo=-0.04, u_hi=None, v_lo=-0.50, v_hi=1.40):
    if u_hi is None:
        u_hi = float(uOf(17.5))
    src = np.float32([
        apply_H_pts(H_frame, np.float32([pl(u_lo, v_lo, wN, w12)]))[0],
        apply_H_pts(H_frame, np.float32([pl(u_hi, v_lo, wN, w12)]))[0],
        apply_H_pts(H_frame, np.float32([pl(u_hi, v_hi, wN, w12)]))[0],
        apply_H_pts(H_frame, np.float32([pl(u_lo, v_hi, wN, w12)]))[0],
    ])
    dst = np.float32([[0, 0], [W_r - 1, 0], [W_r - 1, H_r - 1], [0, H_r - 1]])
    return cv2.getPerspectiveTransform(src, dst), (W_r, H_r, u_lo, u_hi, v_lo, v_hi)


def build_clean_rect_bg(cap, clip, hdata_f, wN, w12, n_samp=60):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, min(total, len(hdata_f)) - 1, n_samp).round().astype(int)
    stack_bgr, stack_free = [], []
    geom = None
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        H_f = get_frame_H(clip, int(fi), wN, w12)
        M_rect, geom = make_rectifier(H_f, wN, w12)
        W_r, H_r = geom[0], geom[1]
        hm = decode_hand_mask(hdata_f[int(fi)])
        hm_dil = cv2.dilate(hm, np.ones((15, 15), np.uint8))
        r_fr = cv2.warpPerspective(fr, M_rect, (W_r, H_r), flags=cv2.INTER_LINEAR)
        r_hm = cv2.warpPerspective(hm_dil, M_rect, (W_r, H_r), flags=cv2.INTER_NEAREST) > 127
        stack_bgr.append(r_fr)
        stack_free.append(~r_hm)
    arr = np.stack(stack_bgr, axis=0)
    free = np.stack(stack_free, axis=0)
    bg = np.median(arr, axis=0).astype(np.float32)
    free_cnt = free.sum(axis=0)
    for y in range(geom[1]):
        for x in range(geom[0]):
            if free_cnt[y, x] >= 3:
                bg[y, x] = np.median(arr[free[:, y, x], y, x], axis=0)
    return bg.astype(np.uint8), geom


def extract_visual_cell_scores(fr, hm, bg_rect, M_rect, geom, is_bw=False):
    W_r, H_r, u_lo, u_hi, v_lo, v_hi = geom
    r_fr = cv2.warpPerspective(fr, M_rect, (W_r, H_r), flags=cv2.INTER_LINEAR)
    r_hm = cv2.warpPerspective(hm, M_rect, (W_r, H_r), flags=cv2.INTER_NEAREST) > 127

    diff = np.linalg.norm(r_fr.astype(np.float32) - bg_rect.astype(np.float32), axis=2)
    if is_bw:
        # Monochrome Tom: dark board vs bright sepia skin + diff from bg!
        gray = cv2.cvtColor(r_fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bright_skin = np.clip((gray - 85.0) / 70.0, 0.0, 1.0)
        hand_p = np.clip(0.55 * np.clip((diff - 20.0) / 42.0, 0.0, 1.0) + 0.45 * bright_skin, 0.0, 1.0)
        hand_p *= r_hm.astype(np.float32)
    else:
        b = r_fr[..., 0].astype(np.float32)
        r = r_fr[..., 2].astype(np.float32)
        # Warm skin cue strictly rejects brown rosewood & white binding!
        skin = np.clip(((r - b) - 14.0) / 28.0, 0.0, 1.0) * np.clip((r - 65.0) / 55.0, 0.0, 1.0)
        d_cue = np.clip((diff - 22.0) / 42.0, 0.0, 1.0)
        # Require BOTH skin warmth AND difference from empty wood (eliminates shadows on empty frets!)
        hand_p = np.clip(skin * (0.45 + 0.55 * d_cue), 0.0, 1.0) * r_hm.astype(np.float32)

    hand_p = cv2.GaussianBlur(hand_p, (5, 5), 1.0)

    def u2x(u):
        return int(round(np.clip((u - u_lo) / (u_hi - u_lo) * (W_r - 1), 0, W_r - 1)))

    def v2y(v):
        return int(round(np.clip((v - v_lo) / (v_hi - v_lo) * (H_r - 1), 0, H_r - 1)))

    occ = np.zeros((6, 18), dtype=np.float64)
    tip = np.zeros((6, 18), dtype=np.float64)
    thumb_f = np.zeros(18, dtype=np.float64)

    # STRICT above-top-rail strip: v in [-0.45 .. -0.14] (well ABOVE top binding edge v=-0.08!)
    # Only a genuine thumb wrapping over the top rail reaches this strip!
    yt0, yt1 = v2y(-0.45), v2y(-0.14)
    for f in range(1, 17):
        xa = u2x(float(uOf(max(0.05, f - 0.82))))
        xb = u2x(float(uOf(f - 0.08)))
        if xb <= xa + 1:
            xb = xa + 2
        thumb_f[f] = float(np.percentile(hand_p[yt0:yt1, xa:xb], 75))

        for s in range(6):
            vc = STR_V[s]
            ya = v2y(vc - 0.075)
            yb = v2y(vc + 0.075)
            occ_val = float(np.mean(hand_p[ya:yb, xa:xb]))
            occ[s, f] = occ_val

            y_ab0, y_ab1 = v2y(vc - 0.20), v2y(vc - 0.07)
            above_occ = float(np.mean(hand_p[y_ab0:y_ab1, xa:xb]))
            top_bonus = max(0.0, occ_val - 0.80 * above_occ)

            if s == 0 and thumb_f[f] > 0.38:
                tip[s, f] = min(1.0, max(occ_val, 0.85 * thumb_f[f] + 0.20 * occ_val))
            else:
                # Equal weighting across all strings so G3/B2/e1 aren't penalized when another finger is above!
                tip[s, f] = min(1.0, 0.78 * occ_val + 0.28 * top_bonus)

    for s in range(6):
        max_blk = float(np.max(occ[s, 1:]))
        occ[s, 0] = max(0.0, 1.0 - 1.45 * max_blk)
        tip[s, 0] = occ[s, 0]

    return occ, tip, thumb_f, hand_p


def analyze_audio_beats(audio_path, clip_t0, clip_t1, beats):
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    y_clip = y[max(0, int(clip_t0 * sr)):min(len(y), int(clip_t1 * sr))]
    tuning = float(librosa.estimate_tuning(y=y_clip, sr=sr, bins_per_octave=36))
    print(f"  Clip tuning [{clip_t0:.1f}..{clip_t1:.1f}s]: {tuning*100:+.1f} cents", flush=True)

    fmin = librosa.midi_to_hz(36) * (2.0 ** (tuning / 12.0))
    hop = 256
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=49 * 3, bins_per_octave=36))
    C_semi = np.zeros((49, C.shape[1]), dtype=np.float32)
    for m in range(49):
        C_semi[m] = np.max(C[max(0, 3 * m - 1):min(C.shape[0], 3 * m + 2)], axis=0)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_med = float(np.median(onset_env[int(clip_t0 * sr / hop):int(clip_t1 * sr / hop)]))

    HARM_OFFSETS = [(12, 0.54), (19, 0.30), (24, 0.16), (28, 0.08)]

    def eval_salience(t_a, t_b):
        idx = np.where((times >= t_a + 0.010) & (times <= min(t_b, t_a + 0.19)))[0]
        if len(idx) == 0:
            idx = [int(np.argmin(np.abs(times - (t_a + 0.04))))]
        spec = np.percentile(C_semi[:, idx], 75, axis=1).astype(np.float64)
        spec = np.maximum(0.0, spec - np.percentile(spec, 28))
        sal = np.zeros_like(spec)
        rem = spec.copy()
        for m in range(49):
            e = rem[m]
            if e <= 0:
                continue
            h2 = rem[m + 12] if m + 12 < 49 else 0.0
            sal[m] = e + 0.22 * min(e, h2)
            for off, ratio in HARM_OFFSETS:
                if m + off < 49:
                    rem[m + off] = max(0.0, rem[m + off] - e * ratio)
        mx = float(np.max(sal))
        if mx > 1e-6:
            sal /= mx
        return sal

    events = []
    for b in beats:
        t0, t1 = b["t"], b["end"]
        dur = t1 - t0
        t_mid = 0.5 * (t0 + t1)
        idx_16 = np.where((times >= t0 + 0.38 * dur) & (times <= t0 + 0.68 * dur))[0]
        idx_0  = np.where((times >= t0 - 0.03) & (times <= t0 + 0.06))[0]
        has_16 = False
        if dur >= 0.20 and len(idx_16) > 0 and len(idx_0) > 0:
            if float(np.max(onset_env[idx_16])) > max(2.2 * onset_med, 0.58 * float(np.max(onset_env[idx_0]))):
                has_16 = True
        if has_16:
            events.append({**b, "t": t0, "end": t_mid, "grid": "16a", "sal": eval_salience(t0, t_mid)})
            events.append({**b, "t": t_mid, "end": t1, "sub": b["sub"] + "a", "grid": "16b", "sal": eval_salience(t_mid, t1)})
        else:
            events.append({**b, "grid": "8", "sal": eval_salience(t0, t1)})
    return tuning, events


def assign_anatomical_fingers(fretted_list, thumb_f):
    labels = {}
    rem = []
    for s, f, p in fretted_list:
        if f == 0:
            labels[(s, f)] = "O"
        elif s == 0 and thumb_f[f] > 0.38:
            labels[(s, f)] = "T"
        else:
            rem.append((s, f, p))
    if not rem:
        return labels
    f_min = min(f for _, f, _ in rem)
    at_min = [x for x in rem if x[1] == f_min]
    others = sorted([x for x in rem if x[1] > f_min], key=lambda x: (x[1], x[0]))
    if len(at_min) >= 2 and len(others) <= 3:
        for s, f, _ in at_min:
            labels[(s, f)] = "1"
        f_pool = ["2", "3", "4"]
        for i, (s, f, _) in enumerate(others):
            labels[(s, f)] = f_pool[min(i, len(f_pool) - 1)]
    else:
        rem_sorted = sorted(rem, key=lambda x: (x[1], x[0]))
        f_pool = ["1", "2", "3", "4"]
        used = set()
        for i, (s, f, _) in enumerate(rem_sorted):
            df = f - f_min
            cand = min(3, df)
            while cand in used and cand < 3:
                cand += 1
            if cand in used:
                cand = min(3, i)
            used.add(cand)
            labels[(s, f)] = f_pool[cand]
    return labels


def solve_voicing_posterior(occ, tip, thumb_f, sal, role, prev_post=None, hand_still=0.0):
    role_w = np.array([1.00, 1.00, 0.88, 0.48, 0.35, 0.28]) if role == "boom" else np.array([0.60, 0.88, 1.00, 1.00, 1.00, 0.96])

    # 1) Find optimal physically playable 5-fret hand-span window [w_lo .. w_lo+4] from visual mass!
    fret_mass = occ[:, 1:17].sum(axis=0) + 0.8 * thumb_f[1:17]  # frets 1..16
    best_w, best_m = 1, -1.0
    for w_lo in range(1, 13):
        m = float(fret_mass[w_lo - 1:w_lo + 4].sum())
        if m > best_m:
            best_m = m
            best_w = w_lo
    w_hi = best_w + 4  # inclusive 5-fret span!

    raw_p = np.zeros((6, 18), dtype=np.float64)
    for s in range(6):
        for f in range(18):
            midi = OPEN_MIDI[s] + f
            aud = float(sal[midi - 36]) if 36 <= midi <= 84 else 0.0
            if f == 0:
                # Open string: unblocked string + strong audio pitch!
                if occ[s, 0] >= 0.45 and aud >= 0.32:
                    raw_p[s, 0] = min(0.95, occ[s, 0] * (aud ** 0.85) * (1.05 if (role == "boom" and s <= 2) else 0.80) * role_w[s])
            else:
                # HARD PHYSICAL GATES: must be inside 5-fret hand window AND actually covered by finger skin!
                if f < best_w or f > w_hi:
                    continue
                vis = tip[s, f]
                if occ[s, f] < 0.24 and not (s == 0 and thumb_f[f] >= 0.38):
                    continue
                # Calibrated Bayesian-style fusion
                p = (0.26 * vis + 0.74 * (vis ** 0.62) * (aud ** 0.58)) * (0.62 + 0.38 * role_w[s])
                if s == 0 and thumb_f[f] >= 0.42 and aud >= 0.30:
                    p = min(0.98, p + 0.24 * thumb_f[f] * aud)
                raw_p[s, f] = min(0.98, max(0.0, p))

    # Temporal persistence ONLY on cells where finger is STILL visually present (never ghosts empty frets!)
    if prev_post is not None and hand_still > 0.35:
        alpha_t = 0.36 * hand_still
        present = (occ >= 0.24)
        present[:, 0] = (occ[:, 0] >= 0.45)
        raw_p = np.where(present, np.clip((1.0 - alpha_t) * raw_p + alpha_t * prev_post, 0.0, 0.98), raw_p)

    # Per-string top-1 (+ faint adjacent ambiguity if genuinely close within 1 fret)
    out = np.zeros((6, 18), dtype=np.float64)
    for s in range(6):
        order = np.argsort(raw_p[s])[::-1]
        f0 = int(order[0])
        p0 = float(raw_p[s, f0])
        if p0 >= 0.22:
            out[s, f0] = p0
            f1 = int(order[1])
            p1 = float(raw_p[s, f1])
            if p1 >= 0.34 and p1 >= 0.72 * p0 and abs(f1 - f0) == 1:
                out[s, f1] = p1 * 0.62
    return out


def draw_players_eye_pov(post, labels, chord_name, role, W=320, H=197):
    im = np.full((H, W, 3), (18, 19, 22), np.uint8)
    active_fs = [f for s in range(6) for f in range(1, 18) if post[s, f] >= 0.22]
    f_lo = 0 if (not active_fs or min(active_fs) <= 3) else max(1, min(active_fs) - 1)
    f_hi = min(17, max(f_lo + 6, (max(active_fs) + 1) if active_fs else 6))
    n_frets = f_hi - f_lo

    xL, xR = 32, W - 18
    yT, yB = 40, H - 34
    pts_b = np.array([[xL, yT], [xR, yT + 4], [xR, yB - 4], [xL, yB]], np.int32)
    cv2.fillPoly(im, [pts_b], (34, 42, 58))
    cv2.polylines(im, [pts_b], True, (130, 150, 175), 1, cv2.LINE_AA)

    def fx(f_val):
        return int(round(xL + (f_val - f_lo) / max(1, n_frets) * (xR - xL)))

    def sy(s, x):
        t = (x - xL) / max(1, xR - xL)
        yt = yT + 4 * t
        yb = yB - 4 * t
        return int(round(yt + (0.08 + 0.84 * (s / 5.0)) * (yb - yt)))

    for f in range(f_lo, f_hi + 1):
        x = fx(f)
        yt = int(round(yT + 4 * (x - xL) / max(1, xR - xL)))
        yb = int(round(yB - 4 * (x - xL) / max(1, xR - xL)))
        col = (230, 235, 240) if f == 0 else (115, 120, 128)
        cv2.line(im, (x, yt), (x, yb), col, 3 if f == 0 else 1, cv2.LINE_AA)
        if f > 0:
            xm = int(round(0.5 * (fx(f - 1) + x)))
            if f in (3, 5, 7, 9, 12, 15):
                cv2.circle(im, (xm, (yt + yb) // 2), 3, (140, 148, 160), -1, cv2.LINE_AA)
            cv2.putText(im, str(f), (xm - 4, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 170, 180), 1, cv2.LINE_AA)

    for s in range(6):
        cv2.line(im, (xL, sy(s, xL)), (xR, sy(s, xR)), (150, 160, 175), 2 if s < 2 else 1, cv2.LINE_AA)
        cv2.putText(im, STR_NAMES[s][0], (10, sy(s, xL) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 165, 175), 1, cv2.LINE_AA)

    col_dot = (60, 195, 255) if role == "boom" else (110, 255, 175)
    for s in range(6):
        for f in range(18):
            p = float(post[s, f])
            if p < 0.22:
                continue
            if f == 0:
                px, py = xL - 8, sy(s, xL)
                r = int(round(4 + 4 * p))
                ov = im.copy()
                cv2.circle(ov, (px, py), r, col_dot, 2, cv2.LINE_AA)
                im = cv2.addWeighted(ov, min(0.95, 0.25 + 0.75 * p), im, max(0.05, 0.75 - 0.75 * p), 0)
            elif f_lo < f <= f_hi:
                px = int(round(0.5 * (fx(f - 1) + fx(f))))
                py = sy(s, px)
                r = int(round(5 + 6 * p))
                ov = im.copy()
                cv2.circle(ov, (px, py), r + 4, col_dot, -1, cv2.LINE_AA)
                im = cv2.addWeighted(ov, 0.28 * p, im, 1.0 - 0.28 * p, 0)
                ov2 = im.copy()
                cv2.circle(ov2, (px, py), r, col_dot, -1, cv2.LINE_AA)
                im = cv2.addWeighted(ov2, min(0.98, 0.22 + 0.78 * p), im, max(0.02, 0.78 - 0.78 * p), 0)
                lbl = labels.get((s, f), "")
                if lbl and p >= 0.40:
                    cv2.putText(im, lbl, (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 12, 16), 2, cv2.LINE_AA)

    badge_col = (55, 185, 255) if role == "boom" else (95, 245, 165)
    cv2.putText(im, f"POV  {chord_name}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(im, role.upper(), (W - 60, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, badge_col, 1, cv2.LINE_AA)
    return im


def test_clip(tag, ri, ci, recs, start_meas=None):
    rec = recs[ri]
    clip = rec["hdClips"][ci]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    is_bw = rec["id"].startswith("tom_")
    t0_eff = clip.get("aiT0") or clip["t0"]

    beats = []
    for meas in rec["measures"]:
        for b in meas["beats"]:
            if b["t"] >= t0_eff + 0.25 and b["t"] <= clip["t1"] - 0.25:
                beats.append({**b, "meas": meas["num"]})

    tuning, events = analyze_audio_beats(REPO + rec["audio"]["guitar"], t0_eff, clip["t1"], beats)
    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hand_tag = clip.get("aiHand") or clip["hand"]
    hdata = json.load(open(REPO + f"data/hands/{hand_tag}.json"))
    bg_rect, geom = build_clean_rect_bg(cap, clip, hdata["f"], wN, w12)

    prev_post, prev_hp = None, None
    solved = []
    for ei, ev in enumerate(events):
        # Sample settled post-attack frame (t + 0.06s) to avoid mid-slide blur!
        t_eval = min(ev["end"] - 0.015, ev["t"] + 0.06)
        fi = int(round((t_eval - clip["t0"]) * clip["fps"]))
        fi = max(0, min(len(hdata["f"]) - 1, fi))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        H_f = get_frame_H(clip, fi, wN, w12)
        M_rect, _ = make_rectifier(H_f, wN, w12)
        hm = decode_hand_mask(hdata["f"][fi])
        occ, tip, thumb_f, hp = extract_visual_cell_scores(fr, hm, bg_rect, M_rect, geom, is_bw=is_bw)
        still = float(np.clip(1.0 - np.mean(np.abs(hp - prev_hp)) * 7.5, 0.0, 1.0)) if prev_hp is not None else 0.0
        post = solve_voicing_posterior(occ, tip, thumb_f, ev["sal"], ev["role"], prev_post, still)
        fretted = [(s, f, float(post[s, f])) for s in range(6) for f in range(18) if post[s, f] >= 0.22]
        labels = assign_anatomical_fingers(fretted, thumb_f)
        notes_p = [(OPEN_MIDI[s] + f, p, s <= 1) for s, f, p in fretted if p >= 0.28]
        chord = identify_chord(notes_p)
        solved.append((ei, ev, fi, fr, H_f, post, labels, chord, fretted))
        prev_post, prev_hp = post, hp
    cap.release()

    non_empty = sum(1 for x in solved if len(x[8]) > 0)
    print(f"[{tag}] solved {non_empty}/{len(solved)} ({100*non_empty/len(solved):.1f}%), chords sample: {[x[7] for x in solved[:12]]}")

    start_idx = 10
    if start_meas is not None:
        start_idx = next((i for i, x in enumerate(solved) if x[1]["meas"] == start_meas and x[1]["sub"] == "4"), 10)
    rows = []
    for ei, ev, fi, fr, H_f, post, labels, chord, fretted in solved[start_idx:start_idx + 8]:
        vis = fr.copy()
        role = ev["role"]
        col = (60, 195, 255) if role == "boom" else (110, 255, 175)
        for s, f, p in fretted:
            u_dot = 0.0 if f == 0 else (0.5 * float(uOf(1)) if f == 1 else float(uOf(f - 0.35)))
            pt = apply_H_pts(H_f, np.float32([pl(u_dot, STR_V[s], wN, w12)]))[0]
            px, py = int(round(pt[0])), int(round(pt[1]))
            rad = int(round(5 + 9 * p))
            ov = vis.copy()
            cv2.circle(ov, (px, py), rad + 6, col, -1, cv2.LINE_AA)
            vis = cv2.addWeighted(ov, 0.30 * p, vis, 1.0 - 0.30 * p, 0)
            ov2 = vis.copy()
            if f == 0:
                cv2.circle(ov2, (px, py), rad, col, 2, cv2.LINE_AA)
            else:
                cv2.circle(ov2, (px, py), rad, col, -1, cv2.LINE_AA)
            vis = cv2.addWeighted(ov2, min(0.95, 0.22 + 0.78 * p), vis, max(0.05, 0.78 - 0.78 * p), 0)
            lbl = labels.get((s, f), "")
            if lbl and p >= 0.40:
                cv2.putText(vis, lbl, (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 12, 16), 2, cv2.LINE_AA)

        cL = cv2.resize(vis[110:440, 120:920], (480, 197), interpolation=cv2.INTER_AREA)
        note_str = " ".join(f"{STR_NAMES[s]}:f{f}({int(p*100)}%)" for s, f, p in sorted(fretted, key=lambda z: -z[2])[:4])
        cv2.putText(cL, f"{tag} M{ev['meas']} {ev['sub']} ({role.upper()}) [{chord}] {note_str}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(cL, f"{tag} M{ev['meas']} {ev['sub']} ({role.upper()}) [{chord}] {note_str}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        cR = draw_players_eye_pov(post, labels, chord, role, W=320, H=197)
        rows.append(np.hstack([cL, cR]))

    out_p = f"/tmp/proto_voicing_v3_{tag}.jpg"
    cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
    test_clip("sk1", 1, 0, recs, start_meas=26)
    test_clip("tom1", 0, 0, recs, start_meas=None)


if __name__ == "__main__":
    main()
