#!/usr/bin/env python3
"""
Builds the full 4-recording Soundslice Practice Studio for GitHub Pages (voicing-studio/):
  1. Tom Anderson & Peerie Willie Johnson — The Auld Resting Chair (57.5s, 720p, 3-stem, tracked frets)
  2. Peerie Willie Johnson & Margaret Robertson — Set 1 (184.5s, 3-stem, tracked frets + 8-keyframe lab lock on 57..87s)
  3. Peerie Willie Johnson & Margaret Robertson — Set 2 (119.0s, 3-stem, tracked frets)
  4. Django Reinhardt & Stéphane Grappelli — Alabamy Bound (173.7s, Audio-Only, 3-stem)

Outputs:
  - /home/antigravity/voicing-studio/index.html
  - /home/antigravity/voicing-studio/data/recordings.js
  - Visual fret-tracking audit sheet across all 3 video clips in scratch/all_clips_frets_audit.jpg
"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import librosa
import numpy as np

# Load fit_fretboard_quad_2d from 10_vision_shell_synthesis.py
spec10 = importlib.util.spec_from_file_location("v10", "/home/antigravity/pipeline/10_vision_shell_synthesis.py")
v10 = importlib.util.module_from_spec(spec10)
spec10.loader.exec_module(v10)

SITE = Path("/home/antigravity/voicing-studio")
MEDIA = SITE / "media"
DATA = SITE / "data"
LAB = Path("/home/antigravity/lab_m1_30s")
TEMPLATE = Path("/home/antigravity/pipeline/practice_template.html")
SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch")

TOM_PIP_KEYFRAMES = [
    [9.5,  [0.56, 0.44, 0.96, 0.74]],
    [28.5, [0.58, 0.44, 0.96, 0.74]],
    [42.8, [0.04, 0.24, 0.96, 0.78]],
    [44.8, [0.04, 0.24, 0.96, 0.78]],
    [46.0, [0.14, 0.40, 0.98, 0.86]],
    [47.2, [0.34, 0.46, 0.98, 0.84]],
    [49.2, [0.58, 0.44, 0.96, 0.74]],
    [57.5, [0.58, 0.44, 0.96, 0.74]],
]
TOM_WINDOWS = [[9.5, 28.5], [42.8, 55.5]]

MARGARET1_PIP_KEYFRAMES = [
    [53.0,  [0.30, 0.34, 0.84, 0.78]],
    [59.0,  [0.30, 0.34, 0.84, 0.78]],
    [61.5,  [0.24, 0.36, 0.99, 0.90]],
    [87.5,  [0.24, 0.36, 0.99, 0.90]],
    [129.5, [0.30, 0.38, 0.90, 0.84]],
    [149.0, [0.30, 0.38, 0.90, 0.84]],
    [151.0, [0.32, 0.44, 0.99, 0.94]],
    [161.0, [0.32, 0.44, 0.99, 0.94]],
    [163.0, [0.26, 0.38, 0.78, 0.80]],
    [170.0, [0.26, 0.38, 0.78, 0.80]],
]
MARGARET1_WINDOWS = [[53.0, 87.5], [129.5, 162.5]]

MARGARET2_PIP_KEYFRAMES = [
    [49.5, [0.30, 0.36, 0.99, 0.88]],
    [56.0, [0.26, 0.36, 0.99, 0.88]],
    [64.5, [0.12, 0.34, 0.99, 0.88]],
    [66.0, [0.00, 0.28, 1.00, 0.86]],
    [73.5, [0.00, 0.28, 1.00, 0.86]],
    [85.5, [0.24, 0.44, 0.99, 0.96]],
    [90.0, [0.36, 0.44, 0.96, 0.88]],
]
MARGARET2_WINDOWS = [[58.0, 73.5]]

MODE_CFG = {
    "tom":       dict(neck_angle_range=(-14, 6),   slant_range_deg=(0, 18),   scale_px_range=(260, 840), nut_x_range=(0.55, 1.25), bright_nut=False),
    "margaret1": dict(neck_angle_range=(-34, -12), slant_range_deg=(-28, -14),scale_px_range=(240, 520), nut_x_range=(0.55, 1.15), bright_nut=False),
    "margaret2": dict(neck_angle_range=(-34, -8),  slant_range_deg=(-28, -10),scale_px_range=(240, 880), nut_x_range=(0.55, 1.38), bright_nut=False),
}


def interp_kfs(t: float, kfs: list) -> list[float]:
    if t <= kfs[0][0]:
        return kfs[0][1]
    for i in range(len(kfs) - 1):
        t0, b0 = kfs[i]
        t1, b1 = kfs[i + 1]
        if t0 <= t <= t1:
            a = (t - t0) / max(1e-6, t1 - t0)
            return [b0[j] * (1 - a) + b1[j] * a for j in range(4)]
    return kfs[-1][1]


def in_windows(t: float, windows: list) -> bool:
    return any(w0 <= t <= w1 for w0, w1 in windows)


def detect_boom_chik_measures(gtr_audio: Path, start_bpm: float = 108.0, sections: list | None = None):
    """
    CHIK-First Metronome Bar Builder:
      - Tracks 700..4500 Hz CHIK strums via librosa.beat.beat_track(..., trim=False)
      - Micro-snaps each CHIK (±55ms) to flux_chik and places each BOOM halfway before CHIK snapped to 75..210 Hz flux_bass
      - Drops any leading pickup CHIK so 100% of bars start on Beat 1 = BOOM
      - Groups every 4 BOOM-CHIK pairs into a 4/4 measure (8 eighth-note slots) independently per section
    """
    y, sr = librosa.load(str(gtr_audio), sr=22050, mono=True)
    dur = len(y) / sr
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

    if not sections:
        sections = [(0.0, dur, start_bpm)]

    SUBS = ["1", "1&", "2", "2&", "3", "3&", "4", "4&"]
    measures = []
    intra_dts = []
    for s_idx, sec in enumerate(sections):
        s0, s1 = float(sec[0]), float(sec[1])
        sec_bpm = float(sec[2]) if len(sec) >= 3 else float(start_bpm)
        i0 = int(np.searchsorted(times, s0))
        i1 = int(np.searchsorted(times, s1))
        if i1 - i0 < 40:
            continue
        fc_seg = flux_chik[i0:i1]
        _, chik_rel = librosa.beat.beat_track(
            onset_envelope=fc_seg, sr=sr, hop_length=hop,
            start_bpm=sec_bpm, tightness=115, trim=False, units="frames"
        )
        chik_frames = [i0 + int(f) for f in chik_rel]
        if len(chik_frames) < 4:
            continue
        chik_ts = []
        win_f = max(2, int(round(0.055 * sr / hop)))
        for f in chik_frames:
            a, b = max(i0, f - win_f), min(i1, f + win_f + 1)
            best_f = a + int(np.argmax(flux_chik[a:b]))
            chik_ts.append(float(times[best_f]))

        med_dt = float(np.median(np.diff(chik_ts)))
        # Ensure we don't start with an orphan pickup CHIK before a valid BOOM
        if chik_ts[0] - 0.5 * med_dt < s0 + 0.05:
            chik_ts = chik_ts[1:]

        sec_pairs = []
        for k, ct in enumerate(chik_ts):
            dt_prev = (ct - chik_ts[k - 1]) if k > 0 else med_dt
            dt_prev = float(np.clip(dt_prev, 0.65 * med_dt, 1.45 * med_dt))
            bt_est = ct - 0.5 * dt_prev
            bf = int(np.searchsorted(times, bt_est))
            a, b = max(i0, bf - win_f), min(i1, bf + win_f + 1)
            best_bf = a + int(np.argmax(flux_bass[a:b])) if b > a else bf
            bt = float(times[best_bf])
            if bt >= ct - 0.05:
                bt = ct - 0.5 * dt_prev
            dt_next = (chik_ts[k + 1] - ct) if (k + 1) < len(chik_ts) else med_dt
            dt_next = float(np.clip(dt_next, 0.65 * med_dt, 1.45 * med_dt))
            end_t = min(s1, ct + 0.5 * dt_next)
            sec_pairs.append((bt, ct, end_t))

        if s_idx == len(sections) - 1:
            while sec_pairs:
                b0, _, b1 = sec_pairs[-1]
                s_a, s_b = max(0, int(b0 * sr)), min(len(y), int(b1 * sr))
                seg_rms = float(np.sqrt(np.mean(y[s_a:s_b] ** 2))) if s_b > s_a else 0.0
                if seg_rms < 0.008:
                    sec_pairs.pop()
                else:
                    break

        if len(sec_pairs) >= 2:
            intra_dts.extend(np.diff([p[0] for p in sec_pairs]).tolist())

        # Group every 4 BOOM-CHIK pairs into a 4/4 measure (8 eighth-note slots) within this section
        for m_idx in range(0, len(sec_pairs), 4):
            chunk = sec_pairs[m_idx : m_idx + 4]
            if not chunk:
                continue
            beats = []
            for bi, (bt, ct, et) in enumerate(chunk):
                next_bt = chunk[bi + 1][0] if (bi + 1) < len(chunk) else et
                beats.append({"sub": SUBS[2 * bi],     "role": "boom", "t": round(bt, 3), "end": round(ct, 3)})
                beats.append({"sub": SUBS[2 * bi + 1], "role": "chik", "t": round(ct, 3), "end": round(max(ct + 0.08, next_bt), 3)})
            measures.append({
                "num": len(measures) + 1,
                "start": beats[0]["t"],
                "end": beats[-1]["end"],
                "beats": beats,
            })

    # Clamp any tiny seam overlap so consecutive measures remain monotonic
    for i in range(len(measures) - 1):
        if measures[i]["end"] > measures[i + 1]["start"]:
            measures[i]["end"] = measures[i + 1]["start"]
            measures[i]["beats"][-1]["end"] = max(
                round(measures[i]["beats"][-1]["t"] + 0.05, 3),
                measures[i + 1]["start"],
            )

    bpm = int(round(60.0 / float(np.median(intra_dts)))) if len(intra_dts) >= 4 else int(round(start_bpm))

    # Compact waveform for timeline scrub bar (180 bins)
    n_bins = 180
    w_hop = max(1, len(y) // n_bins)
    rms = [float(np.sqrt(np.mean(y[i * w_hop : (i + 1) * w_hop] ** 2))) for i in range(n_bins)]
    rmax = max(rms) or 1.0
    wave = [round(r / rmax, 3) for r in rms]
    return measures, bpm, round(dur, 2), wave


def track_video_board(
    name: str,
    vid_path: Path,
    pip_kfs: list,
    windows: list,
    sample_fps: float = 5.0,
    lab_override_range: tuple[float, float] | None = None,
):
    """
    Track 4 tapered fretboard corners [nut_E6, nut_e1, f12_E6, f12_e1] + smooth 16:9 Follow Hand crop
    across all close-up windows of a video clip at 5 fps.
    """
    cap = cv2.VideoCapture(str(vid_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n_vid / vid_fps
    n_samples = int(round(dur * sample_fps)) + 1

    # Load exact 8-keyframe user-labelled board_tracks for Margaret 1 (57..87s) if requested
    lab_bt = None
    if lab_override_range is not None and (LAB / "board_tracks.json").exists():
        lab_bt = json.loads((LAB / "board_tracks.json").read_text())

    cfg = MODE_CFG[name]
    raw_quads = [None] * n_samples
    raw_scores = [0.0] * n_samples
    raw_small = [None] * n_samples
    audit_frames = {}

    # Read sequentially at target frame indices
    target_map = {}
    for k in range(n_samples):
        t = k / sample_fps
        if not in_windows(t, windows):
            continue
        if lab_bt is not None and lab_override_range[0] <= t <= lab_override_range[1]:
            li = max(0, min(len(lab_bt["tracks"]) - 1, int(round((t - lab_override_range[0]) * float(lab_bt["fps"])))))
            tr = lab_bt["tracks"][li]
            sx_l = W / float(lab_bt["w"])
            sy_l = H / float(lab_bt["h"])
            q = np.array([[pt[0] * sx_l, pt[1] * sy_l] for pt in tr["corners"]], dtype=np.float32)
            raw_quads[k] = q
            raw_scores[k] = max(0.85, float(tr.get("conf", 0.9)))
            continue
        fidx = min(n_vid - 1, int(round(t * vid_fps)))
        target_map.setdefault(fidx, []).append(k)

    # Also grab 6 audit frame indices across close-up windows
    win_times = [k / sample_fps for k in range(n_samples) if in_windows(k / sample_fps, windows)]
    audit_ks = set()
    if len(win_times) >= 6:
        for j in range(6):
            tk = win_times[int(round(j * (len(win_times) - 1) / 5))]
            k_aud = int(round(tk * sample_fps))
            audit_ks.add(k_aud)
            fidx = min(n_vid - 1, int(round(tk * vid_fps)))
            target_map.setdefault(fidx, [])

    max_fidx = max(target_map.keys()) if target_map else 0
    fidx = 0
    n_fit = 0
    print(f"[track:{name}] Fitting fretboard quads across {len(target_map)} close-up frames ({W}x{H} @ {sample_fps}fps)...", flush=True)
    while fidx <= max_fidx:
        ok, fr = cap.read()
        if not ok:
            break
        if fidx in target_map:
            for k in target_map[fidx]:
                t = k / sample_fps
                bx0, by0, bx1, by1 = interp_kfs(t, pip_kfs)
                px0, py0 = max(0, int(round(bx0 * W))), max(0, int(round(by0 * H)))
                px1, py1 = min(W, int(round(bx1 * W))), min(H, int(round(by1 * H)))
                if px1 - px0 < 40 or py1 - py0 < 30:
                    continue
                crop = cv2.resize(fr[py0:py1, px0:px1], (640, 360), interpolation=cv2.INTER_LINEAR)
                fb = v10.fit_fretboard_quad_2d(crop, **cfg)
                if fb is not None:
                    q_crop = fb["quad"]  # (4, 2) in 640x360
                    q_full = np.empty((4, 2), dtype=np.float32)
                    q_full[:, 0] = px0 + (q_crop[:, 0] / 640.0) * (px1 - px0)
                    q_full[:, 1] = py0 + (q_crop[:, 1] / 360.0) * (py1 - py0)
                    raw_quads[k] = q_full
                    raw_scores[k] = float(fb["score"])
                    raw_small[k] = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)
                    n_fit += 1
            # Capture audit frame if needed
            for k_aud in list(audit_ks):
                if min(n_vid - 1, int(round((k_aud / sample_fps) * vid_fps))) == fidx:
                    audit_frames[k_aud] = fr.copy()
        fidx += 1
    cap.release()
    print(f"[track:{name}] Fitted {n_fit} quads (+ lab override={lab_bt is not None})", flush=True)

    # Split non-lab fitted frames into continuous shots & apply top-half rolling-median smoothing (±6 frames)
    shots = []
    cur = []
    prev_sm = None
    for k in range(n_samples):
        t = k / sample_fps
        is_lab = (lab_bt is not None and lab_override_range[0] <= t <= lab_override_range[1])
        if raw_quads[k] is None or is_lab:
            if cur:
                shots.append(cur)
                cur = []
            prev_sm = None
            continue
        sm = raw_small[k]
        if prev_sm is not None and sm is not None and float(np.mean(np.abs(sm - prev_sm))) > 32.0:
            if cur:
                shots.append(cur)
                cur = []
        cur.append(k)
        prev_sm = sm
    if cur:
        shots.append(cur)

    sm_quads = [q.copy() if q is not None else None for q in raw_quads]
    half_w = 6
    for sh in shots:
        qs = np.stack([raw_quads[k] for k in sh], axis=0)
        sc = np.array([raw_scores[k] for k in sh], dtype=np.float32)
        for j, k in enumerate(sh):
            ja, jb = max(0, j - half_w), min(len(sh), j + half_w + 1)
            w_sc = sc[ja:jb]
            keep = w_sc >= np.percentile(w_sc, 45)
            sm_quads[k] = np.median(qs[ja:jb][keep], axis=0).astype(np.float32)

    # Build compact p array (9 floats per frame) + smooth 16:9 Follow Hand crop
    p_list = []
    raw_crops = []
    u_f5 = 1.0 - (2.0 ** (-5.0 / 12.0))  # fret 5 center
    for k in range(n_samples):
        q = sm_quads[k]
        if q is not None:
            p_list.append([round(float(pt[0]), 1) for pt in q for _ in (0,)][:0] +
                          [round(float(x), 1) for pt in q for x in pt] + [0.95])
            # Center Follow Hand crop around fret 5 along the neck axis (u=0 -> nut_mid, u=0.5 -> f12_mid)
            nut_mid = 0.5 * (q[0] + q[1])
            f12_mid = 0.5 * (q[2] + q[3])
            l12 = float(np.linalg.norm(f12_mid - nut_mid))
            frac = u_f5 / 0.5  # ~0.502
            hc = nut_mid + frac * (f12_mid - nut_mid)
            cw = float(np.clip(1.25 * l12, 0.42 * W, 0.94 * W))
            ch = cw * (9.0 / 16.0)
            if ch > H:
                ch = float(H)
                cw = ch * (16.0 / 9.0)
            x0 = float(np.clip(hc[0] - 0.5 * cw, 0.0, W - cw))
            y0 = float(np.clip(hc[1] - 0.46 * ch, 0.0, H - ch))
            raw_crops.append([x0 / W, y0 / H, (x0 + cw) / W, (y0 + ch) / H])
        else:
            p_list.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            raw_crops.append([0.0, 0.0, 1.0, 1.0])

    # Silky Gaussian smoothing on crop boxes (sigma=3 frames @ 5fps = 0.6s)
    arr_c = np.array(raw_crops, dtype=np.float64)
    rad = 8
    gk = np.exp(-0.5 * (np.arange(-rad, rad + 1) / 3.0) ** 2)
    gk /= gk.sum()
    pad_c = np.pad(arr_c, ((rad, rad), (0, 0)), mode="edge")
    sm_c = np.column_stack([np.convolve(pad_c[:, j], gk, mode="valid") for j in range(4)])

    board_tracks = {
        "fps": sample_fps,
        "w": W,
        "h": H,
        "wNut": 0.067,
        "w12": 0.083,
        "p": p_list,
        "crop": [[round(float(v), 3) for v in row] for row in sm_c],
    }

    # Render audit row (6 frames with drawn fret lines)
    audit_tiles = []
    for k_aud in sorted(audit_frames.keys()):
        fr = audit_frames[k_aud].copy()
        q = sm_quads[k_aud]
        if q is not None:
            # Draw fret lines 0..12
            wNut, w12 = 0.067, 0.083
            src_pts = np.array([[0.0, -0.5 * wNut], [0.0, 0.5 * wNut], [0.5, -0.5 * w12], [0.5, 0.5 * w12]], dtype=np.float32)
            Hmat = cv2.getPerspectiveTransform(src_pts, q.astype(np.float32))
            for f_i in range(0, 13):
                u = 1.0 - (2.0 ** (-f_i / 12.0))
                hw = 0.5 * (wNut + (w12 - wNut) * (u / 0.5))
                pts = np.array([[[u, -hw]], [[u, hw]]], dtype=np.float32)
                out = cv2.perspectiveTransform(pts, Hmat).reshape(2, 2)
                col = (50, 90, 240) if f_i == 0 else ((70, 225, 250) if f_i in (3, 5, 7, 9, 12) else (220, 220, 220))
                cv2.line(fr, tuple(np.round(out[0]).astype(int)), tuple(np.round(out[1]).astype(int)), col, 2 if f_i in (0, 12) else 1)
        tile = cv2.resize(fr, (320, 180))
        cv2.putText(tile, f"{name} t={k_aud/sample_fps:.1f}s", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        audit_tiles.append(tile)

    return board_tracks, audit_tiles


def main():
    all_audit_rows = []

    # --- 1. Tom Anderson (57.5s) ---
    tom_m, tom_bpm, tom_dur, tom_wave = detect_boom_chik_measures(MEDIA / "tom_guitar.mp3", start_bpm=100.0)
    tom_bt, tom_aud = track_video_board("tom", MEDIA / "tom_video.mp4", TOM_PIP_KEYFRAMES, TOM_WINDOWS, sample_fps=5.0)
    if tom_aud:
        all_audit_rows.append(np.hstack(tom_aud[:6]))
    print(f"[tom] {len(tom_m)} bars, {tom_bpm} BPM, dur={tom_dur}s", flush=True)

    # --- 2. Margaret Set 1 (184.5s, March / Strathspey / Reel) ---
    m1_sections = [(1.65, 78.65, 103.0), (78.60, 144.20, 120.0), (144.00, 184.5, 104.0)]
    sec_file = Path("/home/antigravity/data/sections.json")
    if not m1_sections and sec_file.exists():
        try:
            sd = json.loads(sec_file.read_text())
            secs = sd if isinstance(sd, list) else (sd.get("sections") or [])
            if len(secs) >= 2:
                m1_sections = [
                    (max(0.0, s["start"] - 11.0), min(184.5, s["end"] - 11.0), float(s.get("start_bpm", 105.0)))
                    for s in secs if s["end"] > 11.0
                ]
        except Exception:
            pass
    m1_m, m1_bpm, m1_dur, m1_wave = detect_boom_chik_measures(MEDIA / "margaret1_guitar.mp3", start_bpm=105.0, sections=m1_sections)
    m1_bt, m1_aud = track_video_board(
        "margaret1", MEDIA / "margaret1_video.mp4", MARGARET1_PIP_KEYFRAMES, MARGARET1_WINDOWS,
        sample_fps=5.0, lab_override_range=(57.0, 87.0)
    )
    if m1_aud:
        all_audit_rows.append(np.hstack(m1_aud[:6]))
    print(f"[margaret1] {len(m1_m)} bars, {m1_bpm} BPM, dur={m1_dur}s", flush=True)

    # --- 3. Margaret Set 2 (119.0s) ---
    m2_m, m2_bpm, m2_dur, m2_wave = detect_boom_chik_measures(MEDIA / "margaret2_guitar.mp3", start_bpm=108.0)
    m2_bt, m2_aud = track_video_board("margaret2", MEDIA / "margaret2_video.mp4", MARGARET2_PIP_KEYFRAMES, MARGARET2_WINDOWS, sample_fps=5.0)
    if m2_aud:
        all_audit_rows.append(np.hstack(m2_aud[:6]))
    print(f"[margaret2] {len(m2_m)} bars, {m2_bpm} BPM, dur={m2_dur}s", flush=True)

    # --- 4. Django Reinhardt — Alabamy Bound (173.7s, Audio-Only) ---
    dj_m, dj_bpm, dj_dur, dj_wave = detect_boom_chik_measures(MEDIA / "django_guitar.mp3", start_bpm=165.0)
    print(f"[django] {len(dj_m)} bars, {dj_bpm} BPM, dur={dj_dur}s", flush=True)

    if all_audit_rows:
        grid = np.vstack(all_audit_rows)
        aud_out = SCRATCH / "all_clips_frets_audit.jpg"
        cv2.imwrite(str(aud_out), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"[audit] Saved {aud_out}", flush=True)

    def audio_dict(prefix: str):
        d = {"mix": f"media/{prefix}_mix.mp3", "guitar": f"media/{prefix}_guitar.mp3"}
        if (MEDIA / f"{prefix}_violin.mp3").exists():
            d["violin"] = f"media/{prefix}_violin.mp3"
        return d

    recordings = [
        {
            "id": "tom_anderson_auld_resting_chair",
            "shortTag": "1. Tom Anderson · Auld Resting Chair",
            "label": "Tom Anderson & Peerie Willie — The Auld Resting Chair",
            "bpm": tom_bpm,
            "measures": tom_m,
            "video": "media/tom_video.mp4",
            "pipKeyframes": TOM_PIP_KEYFRAMES,
            "boardTracks": tom_bt,
            "audio": audio_dict("tom"),
            "timeline": {"duration": tom_dur, "wave": tom_wave},
        },
        {
            "id": "margaret_robertson_set1",
            "shortTag": "2. Margaret & Willie · Set 1",
            "label": "Margaret Robertson & Peerie Willie — Set 1 (MSR)",
            "bpm": m1_bpm,
            "measures": m1_m,
            "video": "media/margaret1_video.mp4",
            "pipKeyframes": MARGARET1_PIP_KEYFRAMES,
            "boardTracks": m1_bt,
            "audio": audio_dict("margaret1"),
            "timeline": {"duration": m1_dur, "wave": m1_wave},
        },
        {
            "id": "margaret_robertson_set2",
            "shortTag": "3. Margaret & Willie · Set 2",
            "label": "Margaret Robertson & Peerie Willie — Set 2",
            "bpm": m2_bpm,
            "measures": m2_m,
            "video": "media/margaret2_video.mp4",
            "pipKeyframes": MARGARET2_PIP_KEYFRAMES,
            "boardTracks": m2_bt,
            "audio": audio_dict("margaret2"),
            "timeline": {"duration": m2_dur, "wave": m2_wave},
        },
        {
            "id": "django_reinhardt_alabamy_bound",
            "shortTag": "4. Django · Alabamy Bound (Audio)",
            "label": "Django Reinhardt & Stéphane Grappelli — Alabamy Bound",
            "audioOnly": True,
            "bpm": dj_bpm,
            "measures": dj_m,
            "audio": audio_dict("django"),
            "timeline": {"duration": dj_dur, "wave": dj_wave},
        },
    ]

    DATA.mkdir(parents=True, exist_ok=True)
    rec_js = DATA / "recordings.js"
    rec_js.write_text("window.__PRACTICE_RECORDINGS__ = " + json.dumps(recordings, separators=(",", ":")) + ";\n")

    tpl = TEMPLATE.read_text()
    index_html = tpl.replace(
        "<script>\n    /*__EMBEDDED_PRACTICE_BUNDLE__*/\n  </script>",
        '<script src="data/recordings.js"></script>',
        1,
    )
    (SITE / "index.html").write_text(index_html)
    print(f"[site] Built {SITE / 'index.html'} + {rec_js} ({rec_js.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
